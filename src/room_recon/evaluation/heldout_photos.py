"""Render at camera times excluded from the primary image candidates.
No ICP, exposure alignment, view-specific scene cut or best-of selection.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
from numba import njit

from room_recon.feedforward.holdout_split import MAIN, plan
from room_recon.feedforward.split_views import virtual
from room_recon.sensor.camera_geometry import Kmat, global_shutter
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.sensor.register_camera_poses import roompose
from room_recon.visualization.point_cloud_renderer import loadply

W, H, FOV = 504, 378, 101
F = float(Kmat(W, H, FOV)[0, 0])
RADIUS = 0.015


def collect(part, dir):
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    seq = plan()[int(part == "test")]
    ref = []
    meta = []
    for i in seq:
        for k in (0, 1):
            V = virtual(MAIN, i, k, 0, 0)
            T = roompose(i, k, V)
            im = global_shutter(MAIN, i, k, W, H, FOV, V)
            ref.append(im[:, :, ::-1])
            meta.append(dict(index=i, stream=k, pose=T, V=V))
    save(dir / (part + "_camera.json"), meta)
    np.savez_compressed(dir / (part + "_ref.npz"), rgb=np.stack(ref))
    print("reference images", len(meta), flush=True)


@njit
def render(x, c, T, f, rad):
    # Direct perspective splats, a z-buffer and no EDL shading. Pixel centres at integers.
    z = np.full((H, W), np.float32(1e6))
    color = np.zeros((H, W, 3), np.uint8)
    for j in range(len(x)):
        a, b, d = x[j, 0] - T[0, 3], x[j, 1] - T[1, 3], x[j, 2] - T[2, 3]
        dep = a * T[0, 2] + b * T[1, 2] + d * T[2, 2]
        if dep <= 0.1:
            continue
        m = f / dep
        u = (a * T[0, 0] + b * T[1, 0] + d * T[2, 0]) * m + (W - 1) * 0.5
        if u < -6 or u >= W + 6:
            continue
        v = (a * T[0, 1] + b * T[1, 1] + d * T[2, 1]) * m + (H - 1) * 0.5
        if v < -6 or v >= H + 6:
            continue
        r = max(0.84, min(m * rad, 6.0))
        for y in range(max(0, int(np.ceil(v - r))), min(H, int(np.floor(v + r)) + 1)):
            for p in range(max(0, int(np.ceil(u - r))), min(W, int(np.floor(u + r)) + 1)):
                if (u - p) ** 2 + (v - y) ** 2 <= r * r and dep < z[y, p]:
                    z[y, p] = dep
                    for k in range(3):
                        color[y, p, k] = c[j, k]
    return color, z


def blur(x):
    return cv2.GaussianBlur(x, (11, 11), 1.5)


def gray(x):
    return cv2.cvtColor(x.astype("f"), cv2.COLOR_RGB2GRAY)


def structural(a, b):
    x = gray(a)
    y = gray(b)
    ux = blur(x)
    uy = blur(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return (
        (2 * ux * uy + c1)
        * (2 * (blur(x * y) - ux * uy) + c2)
        / ((ux * ux + uy * uy + c1) * (blur(x * x) - ux * ux + blur(y * y) - uy * uy + c2))
    )


def fixture():
    c = np.array([[240, 0, 0], [0, 232, 0]], "u1")
    z = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]], "f")
    v, dep = render(z, c, np.eye(4, dtype="f"), F, RADIUS)
    assert dep[H // 2, W // 2] == 1.0 and v[H // 2, W // 2, 1] == 232
    assert np.max(abs(structural(v, v) - 1.0)) < 1e-5


def read_models(root, variants):
    root = Path(root)
    a, c = loadply(root / "clouds/A_visual.ply")
    b = loadply(root / "clouds/B_sparse.ply")
    org = np.array(read(CACHE / "survey/lidar_poses.json")["v00"])[:3, 3]
    s = read(root / "evidence/main.json")["results"]["test"]["C"]["post_scale"]
    alt = ((a - org) * s + org).astype("f")
    return {"A": (a, c), "B": b, "C": (alt, c), **{k: loadply(f) for k, f in variants.items()}}


def compare(root, folder, part, variants, save_as=None, posters=None, ray_check=False):
    fixture()
    folder = Path(folder)
    refs = np.load(folder / (part + "_ref.npz"))["rgb"]
    cams = read(folder / (part + "_camera.json"))
    models = read_models(root, variants)
    assert len(cams) == len(refs)
    if ray_check:
        from room_recon.evaluation.visible_depth import RayAudit
        from room_recon.evaluation.visible_depth import fixture as ray_fixture

        ray_fixture()
        assert part == "test" and set(models) == set("ABCE")
        audit = RayAudit(folder, Path(save_as).parent, cams)
    rows = []
    kernel = np.ones((11, 11), "u1")
    for ii, meta in enumerate(cams):
        T = np.asarray(meta["pose"], "f")
        ref = refs[ii]
        rasters = {k: render(p, col, T, F, RADIUS) for k, (p, col) in models.items()}
        if ray_check:
            audit.add(ii, {k: z for k, (im, z) in rasters.items()})
        rendered = {k: (im, z < 1.0e5) for k, (im, z) in rasters.items()}
        common = np.logical_and.reduce([m for v, m in rendered.values()])
        patch = cv2.erode(common.astype("u1"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        assert patch.any()
        if posters:
            out = Path(posters)
            out.mkdir(exist_ok=True, parents=True)
            key = "%03d_%d" % (meta["index"], meta["stream"])
            for method, img in [("ref", ref)] + [(k, v) for k, (v, m) in rendered.items()]:
                cv2.imwrite(
                    str(out / (key + "_" + method + ".jpg")), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97]
                )
        for k, (v, m) in rendered.items():
            err = np.mean(np.abs(v.astype("f") - ref), axis=2)
            rows.append(
                dict(
                    idx=meta["index"],
                    lens=meta["stream"],
                    method=k,
                    visible_px=int(m.sum()),
                    common_px=int(common.sum()),
                    common_ssim_px=int(patch.sum()),
                    coverage=float(m.mean()),
                    mae_rgb=float(err[common].mean()),
                    ssim_gray=float(structural(v, ref)[patch].mean()),
                )
            )
        if ii % 10 == 0:
            print("rendered", ii, len(cams), flush=True)
    summary = {
        k: {
            m: np.mean([r[m] for r in rows if r["method"] == k]) for m in ("coverage", "mae_rgb", "ssim_gray")
        }
        for k in models
    }
    if save_as:
        target = Path(save_as)
        with target.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        save(
            target.with_suffix(".json"),
            dict(
                part=part,
                cameras=len(refs),
                timestamps=len(refs) // 2,
                width=W,
                height=H,
                hfov=FOV,
                splat_radius_m=RADIUS,
                common_fraction=np.mean([r["common_px"] for r in rows]) / (W * H),
                results=summary,
            ),
        )
    for k, v in summary.items():
        print(k, [round(float(a), 6) for a in v.values()], flush=True)
    if ray_check:
        audit.finish(models)
    return summary
