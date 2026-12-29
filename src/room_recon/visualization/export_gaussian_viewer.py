import base64
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement

from room_recon.gaussian import hdr_model
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import shots

DEGREE_FOR_BANDS = {3: 1, 8: 2, 15: 3}


def _is_linear_hdr(meta_or_hdr):
    fn = getattr(hdr_model, "is_linear_hdr", None)
    if fn is not None:
        return bool(fn(meta_or_hdr))
    if not meta_or_hdr:
        return False
    val = meta_or_hdr.get("hdr_linear_space", meta_or_hdr.get("linear_hdr", 0))
    return bool(val.item()) if hasattr(val, "item") else bool(val)


def _render_display_rgb(raw_rgb, hdr=None, shutter_s=None, lens_idx=0, ev_shift=0.0):
    fn = getattr(hdr_model, "render_display_rgb", None)
    if fn is not None:
        return fn(raw_rgb, hdr=hdr, shutter_s=shutter_s, lens_idx=lens_idx, ev_shift=ev_shift)
    if hdr is not None and (shutter_s is not None or abs(float(ev_shift)) > 1e-6):
        t_ref = float(hdr["hdr_t_ref"].item())
        sh = t_ref if shutter_s is None else float(shutter_s)
        return hdr_model.apply_physical_exposure(raw_rgb, sh, lens_idx, hdr, residual=None, ev_shift=ev_shift)
    return raw_rgb


def _hdr_payload_from_meta(meta):
    """Build viewer HDR configuration payload from checkpoint metadata."""
    if meta and "hdr_log_gamma" in meta:
        hdr = hdr_model.init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta)
        info = hdr_model.summarize_hdr(hdr)
        return dict(
            gamma=float(info["gamma"]),
            beta=float(info["beta"]),
            shoulder=float(info["shoulder"]),
            t_ref_ms=float(info["t_ref_ms"]),
            linear_hdr=bool(_is_linear_hdr(meta) or _is_linear_hdr(hdr)),
            enabled=True,
        )
    return dict(gamma=2.2, beta=1.0, shoulder=0.35, t_ref_ms=10.0, linear_hdr=False, enabled=False)


@torch.no_grad()
def _linear_to_canonical_srgb(rgb, sh, hdr):
    """Convert pre-softplus(beta=8.0) linear-radiance Gaussian DC + SH into canonical display sRGB."""
    dev = hdr["hdr_log_gamma"].device if hdr is not None else torch.device("cpu")
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).to(dev).view(-1, 1, 3)
    eps = 1e-3
    rad0 = torch.nn.functional.softplus(rgb_t, beta=8.0)
    rad1 = torch.nn.functional.softplus(rgb_t + eps, beta=8.0)
    c0 = _render_display_rgb(rad0, hdr=hdr, ev_shift=0.0)
    c1 = _render_display_rgb(rad1, hdr=hdr, ev_shift=0.0)
    jac = ((c1 - c0) / eps).clamp(0.0, 3.0).view(-1, 3).cpu().numpy()
    rgb_disp = c0.clamp(0.0, 1.0).view(-1, 3).cpu().numpy().astype(np.float32)
    sh_disp = np.clip(sh * jac[:, :, None], -0.35, 0.35).astype(np.float32)
    return rgb_disp, sh_disp


def _encode_gallery_image(path, max_width=1440, quality=84):
    """Read and downscale an image panel cleanly to a compact JPEG data URI."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is not None:
        h, w = im.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            im = cv2.resize(im, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _find_first_existing(candidates):
    for p in candidates:
        if p is not None and Path(p).is_file():
            return Path(p)
    return None


def _prune_viewer_floaters(x, logs, alpha):
    """Conservatively remove isolated airborne specks, huge low-alpha haze, and needle outliers."""
    scales = np.exp(logs.astype(np.float64))
    max_s = scales.max(1)
    min_s = np.maximum(scales.min(1), 1e-6)
    aspect = max_s / min_s
    drop = ((max_s > 0.045) & (alpha < 0.22)) | ((aspect > 28.0) & (max_s > 0.022) & (alpha < 0.45))
    try:
        from scipy.spatial import cKDTree

        d5 = cKDTree(x.astype(np.float64)).query(x.astype(np.float64), k=6, workers=-1)[0][:, 5]
        drop |= ((d5 > 0.08) & (alpha < 0.50)) | ((d5 > 0.055) & (alpha < 0.22))
    except Exception:
        pass
    return ~drop


def export(tag):
    pars = load(tag)[0]
    assert len(pars) == 6
    meta = load_meta(tag)
    hdr = hdr_model.init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta) if "hdr_log_gamma" in meta else None
    lin = _is_linear_hdr(meta) or (_is_linear_hdr(hdr) if hdr is not None else False)

    x, logs, q, op, rgb, sh = [p.detach().cpu().numpy() for p in pars]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    alpha = 0.995 / (1 + np.exp(-op))
    keep = alpha > 0.012
    x, logs, q, alpha, rgb, sh = [v[keep] for v in (x, logs, q, alpha, rgb, sh)]
    clean_mask = _prune_viewer_floaters(x, logs, alpha)
    x, logs, q, alpha, rgb, sh = [v[clean_mask] for v in (x, logs, q, alpha, rgb, sh)]
    if lin:
        rgb, sh = _linear_to_canonical_srgb(rgb, sh, hdr)

    n = len(x)
    k = sh.shape[2]
    assert k in DEGREE_FOR_BANDS, f"Unsupported SH band count: {k}"
    sh_deg = DEGREE_FOR_BANDS[k]
    dc = (rgb - 0.5) / 0.28209479177387814
    d1 = sh[:, :, [1, 2, 0]] * np.array([-1, 1, -1])[None, None, :] / 0.48860251190292
    if k == 3:
        rest = d1.reshape(n, 9)
    else:
        # Keep exact degree-1 ordering for f_rest_0..8; store degree 2/3 channels afterward.
        rest = np.concatenate([d1, sh[:, :, 3:]], axis=2).reshape(n, 3 * k)
    attrs = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + ["f_dc_" + str(i) for i in range(3)]
        + ["f_rest_" + str(i) for i in range(3 * k)]
        + ["opacity"]
        + ["scale_" + str(i) for i in range(3)]
        + ["rot_" + str(i) for i in range(4)]
    )
    arr = np.column_stack(
        [x, np.zeros_like(x), dc, rest, np.log(alpha / (1 - alpha)), logs, q]
    ).astype("<f4")
    assert np.isfinite(arr).all() and arr.shape[1] == len(attrs)
    data = arr.view([(key, "<f4") for key in attrs]).reshape(-1)
    paths.products.mkdir(parents=True, exist_ok=True)
    (paths.products / "results").mkdir(parents=True, exist_ok=True)
    path = paths.products / "Room_GS.ply"
    PlyData([PlyElement.describe(data, "vertex")], text=False, byte_order="<").write(str(path))
    a = PlyData.read(str(path))["vertex"]
    assert len(a.data) == n
    np.testing.assert_allclose(0.5 + 0.28209479177387814 * a["f_dc_0"], rgb[:, 0], atol=2e-6)
    np.testing.assert_allclose(-0.48860251190292 * a["f_rest_2"], sh[:, 0, 0], atol=2e-6)
    print("gaussians", n, "sh_degree", sh_deg, "linear_hdr", lin, "bounds", x.min(0), x.max(0), flush=True)

    # 26 B per gaussian for viewer.html with dynamic tight bounding box (works for any room/sequence).
    lo = (x.min(0).astype(np.float64) - 0.02)
    hi = (x.max(0).astype(np.float64) + 0.02)
    span = np.maximum(hi - lo, 1e-4)
    pos = np.rint(np.clip((x.astype(np.float64) - lo) / span, 0.0, 1.0) * 65535.0).astype("<u2")

    def byte(v):
        return np.rint(v).clip(0, 255).astype("u1")

    sh_web = sh[:, :, :3]
    values = np.column_stack(
        [
            pos.view("u1"),
            byte((logs + 7) * 54),
            byte(q * 127 + 128),
            byte(alpha * 255),
            byte((rgb + 0.15) * 190),
            byte(sh_web.reshape(n, 9) * 350 + 128),
        ]
    )
    assert values.shape == (n, 26)
    (paths.out / "web.bin").write_bytes(values.tobytes())

    bbox = dict(lo=[round(float(v), 5) for v in lo], hi=[round(float(v), 5) for v in hi])
    hdr_info = _hdr_payload_from_meta(meta)
    save(
        paths.products / "results/model.json",
        dict(
            checkpoint=str(tag),
            trained_count=len(op),
            web_count=n,
            sh_degree=sh_deg,
            bbox=bbox,
            hdr=hdr_info,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


def html(tag, extra_panels=None):
    source = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")

    def img64(p):
        return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()

    scores = read(paths.out / (tag + "_test") / "summary.json")
    cameras = read(paths.holdout / "test_camera.json")
    for r, m in zip(scores["views"], cameras):
        assert r["key"] == "%03d_%d" % (m["index"], m["stream"])
        r["pose"] = m["pose"]
    values = []
    for r in scores["views"]:
        key = r["key"]
        photo_files = [
            paths.out / (tag + "_test") / (key + "_" + name + ".jpg") for name in ("real", "E", "GS")
        ]
        photo_files.append(paths.texture / (key + "projected.jpg"))
        values.append([img64(p) for p in photo_files])
    photos = []
    for j in [10, 1, 13, 14, 3, 7, 5, 6]:
        p = paths.out / tag / ("s%d.jpg" % j)
        photos.append(img64(p))

    # Load dynamic bbox from results/model.json if exported.
    bbox = None
    model_json = paths.products / "results/model.json"
    if model_json.is_file():
        m_doc = read(model_json)
        if isinstance(m_doc, dict) and "bbox" in m_doc:
            bbox = m_doc["bbox"]

    # Embed physical HDR parameters from checkpoint metadata.
    try:
        meta = load_meta(tag)
    except Exception:
        meta = {}
    hdr_cfg = _hdr_payload_from_meta(meta)

    # Optionally include physical-shutter HDR evaluation summary if available.
    hdr_scores = None
    hdr_eval_path = _find_first_existing(
        [
            paths.out / f"hdr_eval_{tag}_test.json",
            paths.products / "results" / f"hdr_eval_{tag}_test.json",
            paths.products / f"hdr_eval_{tag}_test.json",
        ]
    )
    if hdr_eval_path is not None:
        h_doc = read(hdr_eval_path)
        if isinstance(h_doc, dict) and "summary" in h_doc:
            hdr_scores = dict(summary=h_doc["summary"], hdr_params=h_doc.get("hdr_params", {}))

    # Auto-detect geometry, UV-4K mesh, depth, and HDR exposure bracket panels for the 3rd tab.
    gallery = []
    default_specs = [
        (
            "UV-4K 纹理网格对照",
            "Clay 素模 · 高密顶点着色 · 120k UV-4K 烘焙网格 · 3DGS 参考视图四列对照",
            [paths.products / "compare_mesh_vertex_vs_uv4k.jpg", paths.out / "compare_mesh_vertex_vs_uv4k.jpg"],
        ),
        (
            "水密 TSDF 网格（Clay 素模 / 顶点着色）",
            "由留出隔离视角融合的 1.5 cm 封闭水密网格，对比几何法向素模与亚体素纹理着色",
            [paths.products / "mesh_preview.jpg", paths.out / "mesh_preview.jpg"],
        ),
        (
            "物理 HDR 连续曝光序列（-1.2 / 0.0 / +1.2 EV）",
            "基于学习到的 Reinhard 相机响应曲线在连续曝光档位下的重渲染效果",
            [paths.products / f"hdr_brackets_{tag}.jpg", paths.out / f"hdr_brackets_{tag}.jpg"],
        ),
        (
            "离轨压力测试 · 渲染深度图",
            "6 个偏离原始采集轨迹的极端视角渲染深度，用于验证墙面与桌下几何一致性",
            [
                paths.products / "off_traj_depth_grid.jpg",
                paths.out / "off_traj_depth_grid.jpg",
                paths.out / f"off_traj_{tag}" / "off_traj_depth_grid.jpg",
            ],
        ),
    ]
    seen_paths = set()
    for title, desc, candidates in default_specs:
        found = _find_first_existing(candidates)
        if found is not None:
            key_p = str(found.resolve())
            seen_paths.add(key_p)
            gallery.append(dict(title=title, desc=desc, img=_encode_gallery_image(found)))

    if extra_panels:
        for item in extra_panels:
            if isinstance(item, dict):
                p = Path(item["path"])
                title = str(item.get("title", p.stem))
                desc = str(item.get("desc", ""))
            elif isinstance(item, (tuple, list)) and len(item) == 3:
                title, desc, p = str(item[0]), str(item[1]), Path(item[2])
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                title, desc, p = str(item[0]), "", Path(item[1])
            else:
                p = Path(item)
                title, desc = p.stem, ""
            if p.is_file() and str(p.resolve()) not in seen_paths:
                seen_paths.add(str(p.resolve()))
                gallery.append(dict(title=title, desc=desc, img=_encode_gallery_image(p)))

    mesh_stats = {}
    mesh_m_path = _find_first_existing([paths.products / "mesh_metrics.json", paths.out / "mesh_metrics.json"])
    if mesh_m_path is not None:
        m_info = read(mesh_m_path)
        if isinstance(m_info, dict):
            mesh_stats["tsdf"] = {
                k: m_info[k]
                for k in ("vertices", "triangles", "voxel_size_m", "heldout_lidar_3d")
                if k in m_info
            }
            if "uv_mesh" in m_info:
                mesh_stats["uv"] = m_info["uv_mesh"]
    uv_m_path = _find_first_existing([paths.products / "uv_mesh_metrics.json", paths.out / "uv_mesh_metrics.json"])
    if "uv" not in mesh_stats and uv_m_path is not None:
        u_info = read(uv_m_path)
        if isinstance(u_info, dict):
            mesh_stats["uv"] = u_info

    payload_obj = dict(
        poses=[shots[i] for i in [10, 1, 13, 14, 3, 7, 5, 6]],
        photos=photos,
        scores=scores,
        views=values,
        hdr=hdr_cfg,
        gallery=gallery,
    )
    if bbox is not None:
        payload_obj["bbox"] = bbox
    if hdr_scores is not None:
        payload_obj["hdr_scores"] = hdr_scores
    if mesh_stats:
        payload_obj["mesh_stats"] = mesh_stats

    payload = json.dumps(payload_obj, separators=(",", ":"))
    s = source.replace("/*PAYLOAD*/", payload).replace(
        "/*GAUSSIANS*/", base64.b64encode((paths.out / "web.bin").read_bytes()).decode()
    )
    paths.products.mkdir(parents=True, exist_ok=True)
    (paths.products / "01_高斯漫游.html").write_text(s, encoding="utf8")


if __name__ == "__main__":
    (paths.products / "results").mkdir(parents=True, exist_ok=True)
    if "model" in sys.argv:
        export(sys.argv[1])
    if "html" in sys.argv:
        html(sys.argv[1])
