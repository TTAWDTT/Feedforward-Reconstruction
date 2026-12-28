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
from room_recon.gaussian.checkpoints import archive, load, load_meta
from room_recon.gaussian.cuda_rasterizer import Rquat, T, splat
from room_recon.hd_geometry.colorize_gaussian_seeds import mask
from room_recon.hd_geometry.prepare_scan_support import img
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat, exposure, frames
from room_recon.sensor.decode_capture import read, save

SH_BANDS = {0: 0, 1: 3, 2: 8, 3: 15}


def init(with_meta=False):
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
    params = [T(x), T(np.log(sc)), T(q), T(np.full(len(q), 0.32)), T(d["rgb"] / 255)]
    if not with_meta:
        return params
    meta = dict(planar=T((v[:, 6] > 0.5).astype("f")), n_ref=T(n.astype("f")))
    return params, meta


@torch.no_grad()
def dev(params, name):
    a = np.load(paths.holdout / "dev_ref.npz")["rgb"]
    b = read(paths.holdout / "dev_camera.json")
    metrics = []
    out = paths.out / name
    out.mkdir(exist_ok=True)
    for r, im in zip(b, a):
        q = splat(params, T(r["pose"]), 504, 378, Kmat(504, 378, 101)[0, 0])[0][:, :, :3].cpu().numpy()
        c = np.clip(np.rint(q * 255), 0, 255).astype("u1")
        diff = c.astype("f") - im
        metrics.append(
            [np.abs(diff).mean(), structural(c, im).mean(), 10 * np.log10(255**2 / np.mean(diff**2))]
        )
        cv2.imwrite(str(out / ("%03d_%d.jpg" % (r["index"], r["stream"]))), c[..., ::-1])
    mean = np.mean(metrics, 0)
    print(name, "dev MAE SSIM PSNR", mean, flush=True)
    save(out / "metrics.json", dict(metrics=np.array(metrics), mean=mean))
    return float(mean[1])


def photos(v, w, h):
    ims = []
    masks = []
    for j, row in enumerate(v):
        more = row["key"].startswith("extra/")
        src = (
            cv2.imread(str(paths.out / "extras" / (row["key"].split("/")[1] + ".jpg")))
            if more
            else img(row["key"])
        )
        im = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        ims.append(torch.from_numpy(im[:, :, ::-1].copy()).cuda())
        masks.append(
            torch.ones((h, w), dtype=torch.uint8, device="cuda")
            if more
            else torch.from_numpy(mask(j, w, h).astype("u1")).cuda()
        )
    return ims, masks


def load_depth_targets(n, w, h):
    folder = paths.out / "depth_full"
    depths = []
    for j in range(n):
        p = folder / f"{j:03d}.npy"
        if not p.is_file():
            depths.append(None)
            continue
        arr = np.load(p).astype(np.float32)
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


def optimize(tag, N, w, base="none", sh=0, mode="baseline"):
    geolock = mode == "geolock"
    v = read(paths.out / "views.json")
    if tag == "g4":
        v += read(paths.out / "newviews.json")
    n = len(v)
    h = w * 3 // 4
    f = Kmat(w, h, 101)[0, 0]
    meta = {}
    if base == "none":
        if geolock:
            params, meta = init(with_meta=True)
        else:
            params = init(with_meta=False)
        aff = T(np.zeros((n, 6)))
        poses = T(np.zeros((n, 6)))
    else:
        params, aff, poses = load(base)
        if geolock:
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
    dev(params, tag + "_start")
    ims, masks = photos(v, w, h)
    depths = load_depth_targets(n, w, h) if geolock else None
    ev_prior = exposure_priors(v) if geolock else None
    planar_mask = (meta["planar"] > 0.5) if (geolock and "planar" in meta) else None
    n_ref = meta.get("n_ref") if geolock else None

    rates = [0.00032, 0.007, 0.0025, 0.035, 0.007, 0.0025][: len(params)] + [0.004, 0.00022]
    if base != "none":
        rates = [a * 0.58 for a in rates]
    if tag == "g4":
        rates = [0.00012, 0.0028, 0.001, 0.014, 0.003, 0.00085, 0.0035, 0.00012]
    groups = [
        dict(params=[x.contiguous().requires_grad_()], lr=lr) for x, lr in zip(params + [aff, poses], rates)
    ]
    params = [g["params"][0] for g in groups[:-2]]
    aff, poses = [g["params"][0] for g in groups[-2:]]
    opt = torch.optim.Adam(groups, eps=1e-10, fused=True)
    metrics = []
    buf = []
    t = time.time()
    grad = torch.zeros(len(initial), device="cuda")
    cnt = torch.zeros_like(grad)
    w_depth = 0.18 if tag == "g1" else (0.14 if tag in ("g2", "g3") else 0.10)

    for i in range(N):
        if i % 100 == 0:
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
        if geolock:
            out, alpha, ids, q = splat(params, m, w, h, fx, debug=True, return_alpha=True)
        else:
            out, ids, q = splat(params, m, w, h, fx, debug=True)
            alpha = None
        gt = ims[j].float() / 255
        s = aff[j]
        col = out[:, :, :3] * s[:3].exp() + s[3:]
        keep = masks[j]
        rgb = (col - gt).abs().mean(2)
        loss = (keep * (0.76 * rgb + 0.24 * (1 - ssim(col, gt)))).mean()

        if geolock:
            # Exposure gain anchored to physical shutter ratio; penalize RGB tint divergence.
            lum = s[:3].mean()
            tint = (s[:3] - lum).square().mean()
            loss = (
                loss
                + 0.006 * (lum - ev_prior[j]).square()
                + 0.045 * tint
                + 0.20 * s[3:].square().sum()
                + 0.5 * p[:3].square().sum()
                + 0.07 * p[3:].square().sum()
            )
            # Differentiable LiDAR depth locking with glass-penetration outlier guard.
            z_gt = depths[j]
            if z_gt is not None:
                z_hat = out[:, :, 3] / alpha.clamp_min(0.75)
                valid_z = (keep > 0) & (z_gt > 0.35) & (z_gt < 7.8) & (alpha > 0.75)
                if i >= 200:
                    with torch.no_grad():
                        diff_z = z_gt - z_hat
                        # Ignore LiDAR rays penetrating glass to distant outdoor surfaces or edge jumps.
                        valid_z = valid_z & (diff_z < 0.45) & (diff_z.abs() < 0.85)
                if valid_z.any():
                    loss = loss + w_depth * fn.smooth_l1_loss(z_hat[valid_z], z_gt[valid_z], beta=0.06)

            # Structural regularization: flatten planar surfels along axis 2, align normals, stop rod blooming.
            if planar_mask is not None and len(ids):
                sc = params[1][ids].exp()
                pl = planar_mask[ids]
                if pl.any():
                    # Push planar local axis 2 thin (2DGS-like discs, aspect <= 0.12) and parallel to n_ref.
                    inplane_min = torch.minimum(sc[pl, 0], sc[pl, 1]).clamp_min(1e-4)
                    flat_ratio = sc[pl, 2] / inplane_min
                    loss = loss + 0.08 * (flat_ratio - 0.12).clamp_min(0.0).square().mean()
                    if n_ref is not None:
                        axis_n = Rquat(params[2][ids[pl]])[:, :, 2]
                        cos_sim = (axis_n * n_ref[ids[pl]]).sum(-1).abs().clamp(0.0, 1.0)
                        loss = loss + 0.04 * (1.0 - cos_sim).mean()
                rods = ~pl
                if rods.any():
                    # Keep chair legs / frames narrow rather than blooming into fuzzy blobs.
                    sc_rods = sc[rods].sort(dim=-1).values
                    loss = loss + 0.25 * (sc_rods[:, 1] - 0.018).clamp_min(0.0).square().mean()
                # Mild opacity polarization to clean wispy mid-air floaters.
                op_g = params[3][ids].sigmoid()
                loss = loss + 0.002 * (op_g * (1.0 - op_g)).mean()
        else:
            loss = (
                loss
                + 0.006 * s[:3].square().sum()
                + 0.20 * s[3:].square().sum()
                + 0.5 * p[:3].square().sum()
                + 0.07 * p[3:].square().sum()
            )

        loss = loss + 0.45 * ((params[0] - initial).square()).mean()
        if len(params) > 5:
            loss = loss + 0.015 * params[5][:, :, :3].square().mean()
            if params[5].shape[-1] > 3:
                loss = loss + 0.035 * params[5][:, :, 3:].square().mean()
        loss.backward()
        with torch.no_grad():
            g = q.grad[:, :2].norm(dim=1)
            grad[ids] += g
            cnt[ids] += g > 0
            opt.step()
            params[1].clamp_(-6.9, -2.38)
            params[3].clamp_(-7, 5)
            params[4].clamp_(-0.12, 1.16)
            poses[:, :3].clamp_(-0.042, 0.042)
            poses[:, 3:].clamp_(-0.065, 0.065)
            if len(params) > 5:
                params[5][:, :, :3].clamp_(-0.35, 0.35)
                if params[5].shape[-1] > 3:
                    params[5][:, :, 3:].clamp_(-0.22, 0.22)
            if i % 40 == 0:
                metrics.append(float(loss))
            if i % 200 == 0 or i + 1 == N:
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
            if i + 1 == N // 2 or i + 1 == N:
                suffix = tag + ("_mid" if i + 1 < N else "")
                archive(suffix, params, aff, poses, meta=meta if geolock else None)
                dev(params, suffix)
    np.save(paths.out / (tag + "_grad.npy"), torch.stack([grad, cnt], 1).cpu().numpy())
    save(paths.out / (tag + "_loss.json"), metrics)


if __name__ == "__main__":
    mode = sys.argv[6] if len(sys.argv) > 6 else "baseline"
    optimize(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), mode)
