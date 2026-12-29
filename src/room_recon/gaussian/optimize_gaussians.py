import math
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as fn
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from room_recon.evaluation.heldout_photos import structural
from room_recon.gaussian import hdr_model
from room_recon.gaussian.checkpoints import archive, load, load_meta
from room_recon.gaussian.cuda_rasterizer import Rquat, T, splat
from room_recon.gaussian.hdr_model import (
    apply_physical_exposure,
    hdr_reg_loss,
    init_hdr_params,
    learnable_hdr_tensors,
    summarize_hdr,
    view_shutters,
)
from room_recon.hd_geometry.colorize_gaussian_seeds import mask
from room_recon.hd_geometry.prepare_scan_support import img
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat, exposure, frames
from room_recon.sensor.decode_capture import read, save

SH_BANDS = {0: 0, 1: 3, 2: 8, 3: 15}


def init(with_meta=False, linear_radiance=False):
    d = np.load(paths.out / "seed.npz")
    v = d["geo"]
    n = v[:, 3:6]
    n = n / np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    a = np.cross(n, np.eye(3)[np.abs(n).argmin(1)])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    q = Rotation.from_matrix(np.stack([a, np.cross(n, a), n], -1)).as_quat()[:, [3, 0, 1, 2]]
    x = v[:, :3]
    tree = cKDTree(x)
    dist = tree.query(x, k=5, workers=4)[0]
    rad = np.clip(dist[:, 3] * 0.74, 0.009, 0.036)
    sc = np.stack([rad, rad, rad * np.where(v[:, 6] > 0.5, 0.24, 0.63)], 1)
    rgb0 = d["rgb"] / 255.0
    rgb_t = T(hdr_model.srgb_to_linear_init(rgb0)) if linear_radiance else T(rgb0)
    params = [T(x), T(np.log(sc)), T(q), T(np.full(len(q), 0.32)), rgb_t]
    if not with_meta:
        return params
    meta = dict(planar=T((v[:, 6] > 0.5).astype("f")), n_ref=T(n.astype("f")))
    return params, meta


@torch.no_grad()
def dev(params, name, hdr=None):
    a = np.load(paths.holdout / "dev_ref.npz")["rgb"]
    b = read(paths.holdout / "dev_camera.json")
    metrics = []
    hdr_metrics = []
    lin = hdr_model.is_linear_hdr(hdr)
    dev_shutters = view_shutters(b)[0] if hdr is not None else None
    out = paths.out / name
    out.mkdir(exist_ok=True)
    for j, (r, im) in enumerate(zip(b, a)):
        raw_t = splat(
            params,
            T(r["pose"]),
            504,
            378,
            Kmat(504, 378, 101)[0, 0],
            linear_radiance=lin,
        )[0][:, :, :3]
        disp_t = hdr_model.render_display_rgb(raw_t, hdr=hdr)
        c = np.clip(np.rint(disp_t.cpu().numpy() * 255), 0, 255).astype("u1")
        diff = c.astype("f") - im
        metrics.append(
            [np.abs(diff).mean(), structural(c, im).mean(), 10 * np.log10(255**2 / np.mean(diff**2))]
        )
        cv2.imwrite(str(out / ("%03d_%d.jpg" % (r["index"], r["stream"]))), c[..., ::-1])
        if hdr is not None:
            ph = apply_physical_exposure(raw_t, float(dev_shutters[j]), int(r["stream"]), hdr, residual=None)
            ch = np.clip(np.rint(ph.cpu().numpy() * 255), 0, 255).astype("u1")
            dh = ch.astype("f") - im
            hdr_metrics.append(
                [np.abs(dh).mean(), structural(ch, im).mean(), 10 * np.log10(255**2 / np.mean(dh**2))]
            )
    mean = np.mean(metrics, 0)
    print(name, "dev MAE SSIM PSNR", mean, flush=True)
    payload = dict(metrics=np.array(metrics), mean=mean)
    if hdr is not None:
        hmean = np.mean(hdr_metrics, 0)
        print(name, "dev HDR-phys MAE SSIM PSNR", hmean, flush=True)
        payload["hdr_mean"] = hmean
    save(out / "metrics.json", payload)
    return float(mean[1])


def photos(v, w, h, use_hr=False, on_cpu=False):
    hr_dir = paths.out / "hr_1600"
    hr_manifest = None
    if use_hr and w > 1120 and (hr_dir / "manifest.json").is_file():
        hr_manifest = read(hr_dir / "manifest.json")
        print(f"Loading native high-res views from {hr_dir} for {w}x{h} training", flush=True)
    ims = []
    masks = []
    hr_hits = 0
    for j, row in enumerate(v):
        key = row["key"]
        src = None
        if hr_manifest is not None and key in hr_manifest:
            hr_path = hr_dir / hr_manifest[key]["file"]
            if hr_path.is_file():
                src = cv2.imread(str(hr_path))
                if src is not None:
                    hr_hits += 1
        if key.startswith("extra/"):
            if src is None:
                src = cv2.imread(str(paths.out / "extras" / (key.split("/")[1] + ".jpg")))
            m = torch.ones((h, w), dtype=torch.uint8)
        elif key.startswith("pro/"):
            if src is None:
                src = cv2.imread(str(paths.out / "pro_views" / (key.split("/")[1] + ".jpg")))
            m = torch.ones((h, w), dtype=torch.uint8)
            cut = float(row.get("bottom_cut", 1.0))
            if cut < 0.999:
                m[int(cut * h) :, :] = 0
        else:
            if src is None:
                src = img(key)
            m = torch.from_numpy(mask(j, w, h).astype("u1"))
        assert src is not None, f"Missing training photo for view {j}: {key}"
        if src.shape[1] != w or src.shape[0] != h:
            im = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        else:
            im = src
        im_t = torch.from_numpy(im[:, :, ::-1].copy())
        if not on_cpu:
            im_t = im_t.cuda()
            m = m.cuda()
        ims.append(im_t)
        masks.append(m)
    if hr_manifest is not None:
        print(f"Loaded {hr_hits}/{len(v)} views from hr_1600 (on_cpu={on_cpu})", flush=True)
    return ims, masks


def load_depth_targets(n, w, h, on_cpu=False):
    folder = paths.out / "depth_full"
    depths = []
    for j in range(n):
        p = folder / f"{j:03d}.npy"
        if not p.is_file():
            depths.append(None)
            continue
        arr = np.load(p).astype(np.float32)
        if on_cpu:
            # Keep compact native depth on CPU and upsample active view on GPU per step.
            depths.append(torch.from_numpy(arr))
        else:
            if arr.shape != (h, w):
                arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
            depths.append(torch.from_numpy(arr).cuda())
    return depths


def exposure_priors(v):
    """Derive per-view relative log-exposure prior from physical X5 shutter records."""
    try:
        ex = exposure(105440)
        fr = frames(105440)
    except Exception:
        return T(np.zeros(len(v), dtype=np.float32))
    shutters = []
    for r in v:
        idx = int(r["index"])
        raw_frame = int(fr[idx, 0])
        sh = float(ex[raw_frame, 1]) if 0 <= raw_frame < len(ex) else 0.0
        shutters.append(sh if sh > 1e-6 else np.nan)
    arr = np.array(shutters, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return T(np.zeros(len(v), dtype=np.float32))
    med = float(np.median(arr[valid]))
    # sRGB gamma ~2.2 -> luminance scales roughly as (shutter / med)^0.45.
    ratio = np.where(valid, np.log(np.clip(arr / med, 0.5, 2.0)), 0.0) * 0.45
    return T(np.clip(ratio, -0.30, 0.30).astype(np.float32))


def ssim(a, b):
    x = a[:, :, 0] * 0.299 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.114
    y = b[:, :, 0] * 0.299 + b[:, :, 1] * 0.587 + b[:, :, 2] * 0.114
    q = fn.avg_pool2d(torch.stack([x, y, x * x, y * y, x * y], 0), 7, 1, 3, count_include_pad=False)
    a, b, c, d, e = q.unbind()
    return ((2 * a * b + 0.0001) * (2 * (e - a * b) + 0.0009)) / (
        (a * a + b * b + 0.0001) * (c + d - a * a - b * b + 0.0009)
    )


def ssim_rgb(a, b, k=7):
    """Per-channel RGB structural similarity averaged across channels."""
    x = a.permute(2, 0, 1)
    y = b.permute(2, 0, 1)
    pad = k // 2
    mx = fn.avg_pool2d(x, k, 1, pad, count_include_pad=False)
    my = fn.avg_pool2d(y, k, 1, pad, count_include_pad=False)
    vx = (fn.avg_pool2d(x * x, k, 1, pad, count_include_pad=False) - mx * mx).clamp_min(0.0)
    vy = (fn.avg_pool2d(y * y, k, 1, pad, count_include_pad=False) - my * my).clamp_min(0.0)
    cxy = fn.avg_pool2d(x * y, k, 1, pad, count_include_pad=False) - mx * my
    val = ((2 * mx * my + 0.0001) * (2 * cxy + 0.0009)) / (
        (mx * mx + my * my + 0.0001) * (vx + vy + 0.0009)
    )
    return val.mean(0)


def _resize_sh(params, sh_degree):
    target_k = SH_BANDS[sh_degree]
    if target_k == 0:
        return
    if len(params) == 5:
        params.append(torch.zeros((len(params[0]), 3, target_k), device="cuda"))
        return
    cur_k = params[5].shape[-1]
    if cur_k < target_k:
        pad = torch.zeros((len(params[0]), 3, target_k - cur_k), device="cuda")
        params[5] = torch.cat([params[5], pad], dim=-1)


VALID_MODES = {
    "baseline",
    "geolock",
    "pro",
    "hdr",
    "sharp",
    "ablate_depth",
    "ablate_sh2_gated",
    "ablate_hdr_only",
    "linear_hdr",
    "ultra",
}


@torch.no_grad()
def _robust_occluder_weights(rgb_err, keep):
    """SpotLessSplats-style spatial residual weighting to suppress unmasked transient occluders."""
    h, w = rgb_err.shape
    keep_f = (keep > 0).float()
    num = fn.avg_pool2d(
        (rgb_err.detach() * keep_f).view(1, 1, h, w), 15, stride=1, padding=7, count_include_pad=False
    )
    den = fn.avg_pool2d(keep_f.view(1, 1, h, w), 15, stride=1, padding=7, count_include_pad=False).clamp_min(
        1e-4
    )
    err_smooth = (num / den).view(h, w)
    valid_err = err_smooth[keep > 0]
    if valid_err.numel() == 0:
        return torch.ones_like(rgb_err)
    med = valid_err.median()
    mad = (valid_err - med).abs().median()
    thr = (med + 4.5 * mad).clamp_min(0.14)
    return torch.where(
        err_smooth > thr,
        (thr / err_smooth.clamp_min(1e-4)).pow(2),
        torch.ones_like(err_smooth),
    ).detach()


def _depth_normal_consistency_loss(normal_map, z_hat, alpha, keep, z_gt, x_pix, y_pix, fx, R_cam):
    """2DGS-style consistency between rendered world-space surfel normals and rendered depth normals."""
    h, w = z_hat.shape
    pts_c = torch.stack(
        [(x_pix[None, :] / fx) * z_hat, (y_pix[:, None] / fx) * z_hat, z_hat],
        dim=-1,
    )
    dx = pts_c[1:-1, 2:, :] - pts_c[1:-1, :-2, :]
    dy = pts_c[2:, 1:-1, :] - pts_c[:-2, 1:-1, :]
    n_raw_c = torch.linalg.cross(dx, dy, dim=-1)
    n_raw_sq = (n_raw_c * n_raw_c).sum(-1, keepdim=True)
    n_depth_c = n_raw_c / torch.sqrt(n_raw_sq + 1e-12)
    # Rotate camera-space depth normal into world space to match splat()'s world-space normal_map.
    n_depth = n_depth_c @ R_cam.detach().T

    n_mid = normal_map[1:-1, 1:-1, :]
    ren_sq = (n_mid * n_mid).sum(-1, keepdim=True)
    n_ren = n_mid / torch.sqrt(ren_sq + 1e-12)

    with torch.no_grad():
        z_4d = z_hat.detach().view(1, 1, h, w)
        z_max3 = fn.max_pool2d(z_4d, 3, stride=1, padding=1).view(h, w)
        z_min3 = -fn.max_pool2d(-z_4d, 3, stride=1, padding=1).view(h, w)
        smooth_z = (z_max3 - z_min3) < 0.08
        a_ok = (
            (alpha[1:-1, 1:-1] > 0.75)
            & (alpha[1:-1, 2:] > 0.75)
            & (alpha[1:-1, :-2] > 0.75)
            & (alpha[2:, 1:-1] > 0.75)
            & (alpha[:-2, 1:-1] > 0.75)
        )
        valid = (
            (keep[1:-1, 1:-1] > 0)
            & a_ok
            & smooth_z[1:-1, 1:-1]
            & (z_gt[1:-1, 1:-1] > 0.35)
            & (z_gt[1:-1, 1:-1] < 7.8)
            & (n_raw_sq.squeeze(-1) > 1e-10)
            & (ren_sq.squeeze(-1) > 1e-8)
        )
    if not valid.any():
        return None
    return (1.0 - (n_ren[valid] * n_depth[valid]).sum(-1).abs()).mean()


def optimize(tag, N, w, base="none", sh=0, mode="baseline"):
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown training mode: {mode}")
    geolock = mode == "geolock"
    sharp = mode == "sharp"
    ultra = mode == "ultra"
    linear_mode = mode in ("linear_hdr", "ultra")
    ablate_depth = mode == "ablate_depth"
    ablate_sh2_gated = mode == "ablate_sh2_gated"
    ablate_hdr_only = mode == "ablate_hdr_only"
    ablate_mode = ablate_depth or ablate_sh2_gated or ablate_hdr_only
    hdr_mode = mode in ("hdr", "sharp", "ablate_hdr_only", "linear_hdr", "ultra")
    pro = mode in ("pro", "hdr", "sharp", "linear_hdr", "ultra")
    use_geo = geolock or pro or ablate_depth or ablate_sh2_gated
    planar_sh_gate = pro or ablate_sh2_gated
    relaxed_flat = pro or ablate_sh2_gated

    v = read(paths.out / "views.json")
    if sharp:
        # Sharp mode uses only the 327 crisp central-fisheye views (skips softer fisheye-rim proviews).
        if tag != "g1" and (paths.out / "newviews.json").is_file():
            v = v + read(paths.out / "newviews.json")
    elif pro:
        if (paths.out / "newviews.json").is_file():
            v = v + read(paths.out / "newviews.json")
        if tag != "g1" and (paths.out / "proviews.json").is_file():
            v = v + read(paths.out / "proviews.json")
    elif tag == "g4":
        v = v + read(paths.out / "newviews.json")

    n = len(v)
    h = w * 3 // 4
    f = Kmat(w, h, 101)[0, 0]
    meta = {}
    if base == "none":
        if use_geo:
            params, meta = init(with_meta=True, linear_radiance=linear_mode)
        else:
            params = init(with_meta=False, linear_radiance=linear_mode)
        aff = T(np.zeros((n, 6)))
        poses = T(np.zeros((n, 6)))
    else:
        params, aff, poses = load(base)
        if use_geo or hdr_mode:
            meta = load_meta(base)
    if n > len(aff):
        gap = T(np.zeros((n - len(aff), 6)))
        aff = torch.cat([aff, gap])
        poses = torch.cat([poses, gap])
    _resize_sh(params, sh)
    initial = params[0].clone()
    cams = T(np.stack([r["cam"] for r in v]))
    random.seed(574)
    torch.manual_seed(574)

    hdr = None
    shutters = None
    lenses = None
    if hdr_mode:
        sh_arr, t_ref = view_shutters(v)
        shutters = sh_arr
        lenses = [int(r["lens"]) for r in v]
        hdr = init_hdr_params(t_ref, meta=meta, linear_space=linear_mode)

    dev(params, tag + "_start", hdr=hdr)
    cpu_offload = w >= 1280
    ims, masks = photos(v, w, h, use_hr=ultra, on_cpu=cpu_offload)
    depths = load_depth_targets(n, w, h, on_cpu=cpu_offload) if use_geo else None
    ev_prior = exposure_priors(v) if (use_geo and not hdr_mode and not ablate_mode) else None
    planar_mask = (meta["planar"] > 0.5) if (use_geo and "planar" in meta) else None
    n_ref = meta.get("n_ref") if use_geo else None
    x_pix = (torch.arange(w, device="cuda", dtype=torch.float32) - (w - 1) * 0.5) if linear_mode else None
    y_pix = (torch.arange(h, device="cuda", dtype=torch.float32) - (h - 1) * 0.5) if linear_mode else None

    rates = [0.00032, 0.007, 0.0025, 0.035, 0.007, 0.0025][: len(params)] + [0.004, 0.00022]
    if base != "none":
        rates = [a * 0.58 for a in rates]
    if tag == "g4":
        if sharp:
            rates = [0.00012, 0.0028, 0.0010, 0.014, 0.0030, 0.00085, 0.0024, 0.00011]
        elif pro:
            rates = [0.00010, 0.0024, 0.0009, 0.012, 0.0026, 0.00075, 0.0024 if hdr_mode else 0.0028, 0.00010]
        else:
            rates = [0.00012, 0.0028, 0.001, 0.014, 0.003, 0.00085, 0.0024 if hdr_mode else 0.0035, 0.00012]
    groups = [
        dict(params=[x.contiguous().requires_grad_()], lr=lr) for x, lr in zip(params + [aff, poses], rates)
    ]
    n_core_groups = len(groups)
    params = [g["params"][0] for g in groups[:-2]]
    aff, poses = [g["params"][0] for g in groups[-2:]]

    if hdr_mode:
        hdr_lr = 0.004 if tag == "g1" else (0.0025 if tag in ("g2", "g3") else 0.0012)
        for key in ("hdr_log_gamma", "hdr_beta", "hdr_log_shoulder", "hdr_lens_gain", "hdr_lens_bias"):
            hdr[key] = hdr[key].contiguous().requires_grad_()
        groups.append(dict(params=learnable_hdr_tensors(hdr), lr=hdr_lr))
        rates.append(hdr_lr)

    opt = torch.optim.Adam(groups, eps=1e-10, fused=True)
    metrics = []
    buf = []
    t = time.time()
    grad = torch.zeros(len(initial), device="cuda")
    cnt = torch.zeros_like(grad)

    if pro:
        w_depth_base = 0.16 if tag == "g1" else (0.12 if tag == "g2" else (0.08 if tag == "g3" else 0.06))
        save_steps = {N // 2: "_mid", (3 * N) // 4: "_q3", N: ""} if tag == "g4" else {N // 2: "_mid", N: ""}
    else:
        w_depth_base = 0.18 if tag == "g1" else (0.14 if tag in ("g2", "g3") else 0.10)
        save_steps = (
            {N // 2: "_mid", (3 * N) // 4: "_q3", N: ""}
            if (ablate_mode and tag == "g4")
            else {N // 2: "_mid", N: ""}
        )

    for i in range(N):
        frac = i / max(1, N - 1)
        if i % 100 == 0:
            if pro and tag == "g4":
                cos_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for k, g in enumerate(groups):
                    if k >= n_core_groups - 2 and frac >= 0.75:
                        # Freeze per-view affine, pose, and global CRF in the final 25% so canonical Gaussians settle cleanly.
                        g["lr"] = 0.0
                    else:
                        g["lr"] = rates[k] * cos_scale
            else:
                for k, g in enumerate(groups):
                    g["lr"] = rates[k] * math.exp(-(2.5 if k == 0 else 1.65) * i / N)
        if not buf:
            buf = list(range(n))
            random.shuffle(buf)
        j = buf.pop()
        opt.zero_grad(set_to_none=True)
        cam = cams[j]
        p = poses[j]
        rot = Rquat(torch.cat([T([1]), p[:3] * 0.5])[None])[0]
        m = torch.cat([cam[:3, :3] @ rot, (cam[:3, 3] + p[3:])[:, None]], 1)
        fx = Kmat(w, h, v[j]["fov"])[0, 0] if "fov" in v[j] else f
        normal_map = None
        if linear_mode:
            out, alpha, normal_map, ids, q = splat(
                params, m, w, h, fx, debug=True, return_alpha=True, return_normal=True, linear_radiance=True
            )
        elif use_geo:
            out, alpha, ids, q = splat(params, m, w, h, fx, debug=True, return_alpha=True)
        else:
            out, ids, q = splat(params, m, w, h, fx, debug=True)
            alpha = None

        im_j = ims[j].to("cuda", non_blocking=True) if cpu_offload else ims[j]
        gt = im_j.float() / 255
        keep = masks[j].to("cuda", non_blocking=True) if cpu_offload else masks[j]
        s = aff[j]
        if hdr_mode:
            col = apply_physical_exposure(out[:, :, :3], float(shutters[j]), lenses[j], hdr, residual=s)
        else:
            col = out[:, :, :3] * s[:3].exp() + s[3:]

        rgb_abs = (col - gt).abs().mean(2)
        if linear_mode and tag != "g1" and i >= 400:
            eff_keep = keep.float() * _robust_occluder_weights(rgb_abs, keep)
        else:
            eff_keep = keep

        if sharp or ultra:
            # Pure crisp high-frequency L1 + 7x7 RGB SSIM without 15x15 blur or Huber edge softening.
            loss = (eff_keep * (0.78 * rgb_abs + 0.22 * (1.0 - ssim_rgb(col, gt, 7)))).mean()
        elif pro:
            rgb_rob = torch.where(rgb_abs < 0.40, rgb_abs, 0.40 + 0.35 * (rgb_abs - 0.40))
            loss = (
                eff_keep
                * (
                    0.72 * rgb_rob
                    + 0.20 * (1.0 - ssim_rgb(col, gt, 7))
                    + 0.08 * (1.0 - ssim_rgb(col, gt, 15))
                )
            ).mean()
        else:
            loss = (eff_keep * (0.76 * rgb_abs + 0.24 * (1 - ssim(col, gt)))).mean()

        if hdr_mode:
            # Physical HDR model carries the shutter & lens exposure; tightly regularize per-view residual.
            loss = (
                loss
                + 0.035 * s[:3].square().sum()
                + 0.35 * s[3:].square().sum()
                + 0.15 * aff.mean(0).square().sum()
                + hdr_reg_loss(hdr)
                + 0.5 * p[:3].square().sum()
                + 0.07 * p[3:].square().sum()
            )
        elif use_geo and not ablate_mode:
            lum = s[:3].mean()
            tint = (s[:3] - lum).square().mean()
            loss = (
                loss
                + 0.006 * (lum - ev_prior[j]).square()
                + (0.050 if pro else 0.045) * tint
                + 0.20 * s[3:].square().sum()
                + 0.5 * p[:3].square().sum()
                + 0.07 * p[3:].square().sum()
            )
            if pro:
                loss = loss + 0.08 * aff.mean(0).square().sum()
        else:
            loss = (
                loss
                + 0.006 * s[:3].square().sum()
                + 0.20 * s[3:].square().sum()
                + 0.5 * p[:3].square().sum()
                + 0.07 * p[3:].square().sum()
            )

        if use_geo:
            # Differentiable LiDAR depth locking with glass-penetration outlier guard.
            w_depth_min = 0.012 if (sharp or ultra) else 0.018
            w_depth = (
                w_depth_min + (w_depth_base - w_depth_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
                if (pro and tag == "g4")
                else w_depth_base
            )
            z_gt = depths[j]
            if z_gt is not None and cpu_offload:
                z_gt = z_gt.to("cuda", non_blocking=True)
                if z_gt.shape != (h, w):
                    z_gt = fn.interpolate(z_gt[None, None], size=(h, w), mode="nearest")[0, 0]
            z_hat = out[:, :, 3] / alpha.clamp_min(0.75) if (z_gt is not None and (w_depth > 0 or linear_mode)) else None
            if z_gt is not None and w_depth > 0:
                valid_z = (keep > 0) & (z_gt > 0.35) & (z_gt < 7.8) & (alpha > 0.75)
                if i >= 200:
                    with torch.no_grad():
                        diff_z = z_gt - z_hat
                        max_front = 0.38 if pro else 0.45
                        max_abs = 0.80 if pro else 0.85
                        valid_z = valid_z & (diff_z < max_front) & (diff_z.abs() < max_abs)
                if valid_z.any():
                    loss = loss + w_depth * fn.smooth_l1_loss(z_hat[valid_z], z_gt[valid_z], beta=0.06)

            # Differentiable 2DGS-style rendered normal vs geometric depth-normal consistency.
            if linear_mode and normal_map is not None and z_gt is not None and (i >= 200 or base != "none"):
                w_ncons = 0.025 * (1.0 - 0.75 * frac) if tag == "g4" else 0.025
                ncons = _depth_normal_consistency_loss(
                    normal_map, z_hat, alpha, keep, z_gt, x_pix, y_pix, fx, m[:3, :3]
                )
                if ncons is not None:
                    loss = loss + w_ncons * ncons

            # Structural regularization: flatten planar surfels along axis 2, align normals, stop rod blooming.
            if planar_mask is not None and len(ids):
                w_reg = (1.0 - 0.75 * frac) if (pro and tag == "g4") else 1.0
                sc = params[1][ids].exp()
                pl = planar_mask[ids]
                if pl.any():
                    inplane_min = torch.minimum(sc[pl, 0], sc[pl, 1]).clamp_min(1e-4)
                    flat_ratio = sc[pl, 2] / inplane_min
                    target_flat = 0.22 if relaxed_flat else 0.12
                    w_flat = (0.04 if relaxed_flat else 0.08) * w_reg
                    loss = loss + w_flat * (flat_ratio - target_flat).clamp_min(0.0).square().mean()
                    if n_ref is not None:
                        axis_n = Rquat(params[2][ids[pl]])[:, :, 2]
                        cos_sim = (axis_n * n_ref[ids[pl]]).sum(-1).abs().clamp(0.0, 1.0)
                        w_norm = (0.03 if relaxed_flat else 0.04) * w_reg
                        loss = loss + w_norm * (1.0 - cos_sim).mean()
                rods = ~pl
                if rods.any():
                    sc_rods = sc[rods].sort(dim=-1).values
                    rod_cap = 0.020 if relaxed_flat else 0.018
                    w_rod = (0.18 if relaxed_flat else 0.25) * w_reg
                    loss = loss + w_rod * (sc_rods[:, 1] - rod_cap).clamp_min(0.0).square().mean()
                if geolock:
                    op_g = params[3][ids].sigmoid()
                    loss = loss + 0.002 * (op_g * (1.0 - op_g)).mean()

        anchor_w = 0.35 if (pro and tag == "g4") else 0.45
        loss = loss + anchor_w * ((params[0] - initial).square()).mean()
        if len(params) > 5:
            if planar_sh_gate and planar_mask is not None:
                sh_pl = params[5][planar_mask, :, :3]
                sh_np = params[5][~planar_mask]
                if len(sh_pl):
                    loss = loss + 0.030 * sh_pl.square().mean()
                if len(sh_np):
                    loss = loss + 0.015 * sh_np[:, :, :3].square().mean()
                    if sh_np.shape[-1] > 3:
                        loss = loss + 0.035 * sh_np[:, :, 3:].square().mean()
            else:
                loss = loss + 0.015 * params[5][:, :, :3].square().mean()
                if params[5].shape[-1] > 3:
                    loss = loss + 0.035 * params[5][:, :, 3:].square().mean()

        loss.backward()
        with torch.no_grad():
            g = q.grad[:, :2].norm(dim=1)
            grad[ids] += g
            cnt[ids] += g > 0
            opt.step()
            max_log_scale = -2.70 if ultra else (-2.65 if sharp else (-2.55 if pro else -2.38))
            params[1].clamp_(-6.9, max_log_scale)
            params[3].clamp_(-7, 5)
            if linear_mode:
                params[4].clamp_(-0.5, 4.5)
            else:
                params[4].clamp_(-0.12, 1.16)
            poses[:, :3].clamp_(-0.042, 0.042)
            poses[:, 3:].clamp_(-0.065, 0.065)
            if hdr_mode:
                hdr["hdr_log_gamma"].clamp_(math.log(1.5), math.log(3.0))
                hdr["hdr_beta"].clamp_(0.15, 2.5)
                # Keep shoulder <= 0.35 in sharp mode so canonical contrast stays punchy and crisp.
                hdr["hdr_log_shoulder"].clamp_(-6.0, -0.85 if sharp else 1.5)
                hdr["hdr_lens_gain"].clamp_(-0.25, 0.25)
                hdr["hdr_lens_bias"].clamp_(-0.04, 0.04)
            if len(params) > 5:
                if planar_sh_gate and planar_mask is not None:
                    pl3 = planar_mask[:, None, None]
                    if params[5].shape[-1] > 3:
                        params[5][:, :, 3:].clamp_(-0.16, 0.16)
                        params[5][:, :, 3:].masked_fill_(pl3, 0.0)
                    lim1 = torch.where(pl3, 0.18, 0.32)
                    params[5][:, :, :3].clamp_(-lim1, lim1)
                else:
                    params[5][:, :, :3].clamp_(-0.35, 0.35)
                    if params[5].shape[-1] > 3:
                        params[5][:, :, 3:].clamp_(-0.22, 0.22)
            if i % 40 == 0:
                metrics.append(float(loss))
            if i % 200 == 0 or i + 1 == N:
                if cpu_offload:
                    torch.cuda.empty_cache()
                print(
                    tag,
                    i,
                    round(np.mean(metrics[-5:]), 5),
                    "s",
                    round(time.time() - t, 1),
                    "GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    flush=True,
                )
                assert np.isfinite(metrics[-1])
            step_1 = i + 1
            if step_1 in save_steps:
                suffix = tag + save_steps[step_1]
                save_meta = dict(meta) if use_geo else {}
                if hdr_mode:
                    save_meta.update(hdr)
                    print(suffix, "HDR params:", summarize_hdr(hdr), flush=True)
                archive(suffix, params, aff, poses, meta=save_meta or None)
                if cpu_offload:
                    torch.cuda.empty_cache()
                dev(params, suffix, hdr=hdr)
                if cpu_offload:
                    torch.cuda.empty_cache()
    np.save(paths.out / (tag + "_grad.npy"), torch.stack([grad, cnt], 1).cpu().numpy())
    save(paths.out / (tag + "_loss.json"), metrics)


if __name__ == "__main__":
    mode = sys.argv[6] if len(sys.argv) > 6 else "baseline"
    optimize(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), mode)
