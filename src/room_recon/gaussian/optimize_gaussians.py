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
from room_recon.gaussian.checkpoints import archive, load
from room_recon.gaussian.cuda_rasterizer import Rquat, T, splat
from room_recon.hd_geometry.colorize_gaussian_seeds import mask
from room_recon.hd_geometry.prepare_scan_support import img
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save


def init():
    d = np.load(paths.out / "seed.npz")
    v = d["geo"]
    n = v[:, 3:6]
    a = np.cross(n, np.eye(3)[np.abs(n).argmin(1)])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    q = Rotation.from_matrix(np.stack([a, np.cross(n, a), n], -1)).as_quat()[:, [3, 0, 1, 2]]
    x = v[:, :3]
    tree = cKDTree(x)
    dist = tree.query(x, k=5, workers=4)[0]
    rad = np.clip(dist[:, 3] * 0.74, 0.009, 0.036)
    sc = np.stack([rad, rad, rad * np.where(v[:, 6] > 0.5, 0.24, 0.63)], 1)
    return [T(x), T(np.log(sc)), T(q), T(np.full(len(q), 0.32)), T(d["rgb"] / 255)]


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
    print(name, "dev MAE SSIM PSNR", np.mean(metrics, 0), flush=True)
    save(out / "metrics.json", dict(metrics=np.array(metrics), mean=np.mean(metrics, 0)))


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


def ssim(a, b):
    x = a[:, :, 0] * 0.299 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.114
    y = b[:, :, 0] * 0.299 + b[:, :, 1] * 0.587 + b[:, :, 2] * 0.114
    q = fn.avg_pool2d(torch.stack([x, y, x * x, y * y, x * y], 0), 7, 1, 3, count_include_pad=False)
    a, b, c, d, e = q.unbind()
    return ((2 * a * b + 0.0001) * (2 * (e - a * b) + 0.0009)) / (
        (a * a + b * b + 0.0001) * (c + d - a * a - b * b + 0.0009)
    )


def optimize(tag, N, w, base="none", sh=0):
    v = read(paths.out / "views.json")
    if tag == "g4":
        v += read(paths.out / "newviews.json")
    n = len(v)
    h = w * 3 // 4
    f = Kmat(w, h, 101)[0, 0]
    if base == "none":
        params = init()
        aff = T(np.zeros((n, 6)))
        poses = T(np.zeros((n, 6)))
    else:
        params, aff, poses = load(base)
    if n > len(aff):
        gap = T(np.zeros((n - len(aff), 6)))
        aff = torch.cat([aff, gap])
        poses = torch.cat([poses, gap])
    if sh and len(params) == 5:
        params.append(torch.zeros((len(params[0]), 3, 3), device="cuda"))
    initial = params[0].clone()
    cams = T(np.stack([r["cam"] for r in v]))
    random.seed(574)
    torch.manual_seed(574)
    dev(params, tag + "_start")
    ims, masks = photos(v, w, h)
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
        out, ids, q = splat(params, m, w, h, fx, debug=True)
        gt = ims[j].float() / 255
        s = aff[j]
        col = out[:, :, :3] * s[:3].exp() + s[3:]
        keep = masks[j]
        rgb = (col - gt).abs().mean(2)
        loss = (keep * (0.76 * rgb + 0.24 * (1 - ssim(col, gt)))).mean()
        loss = (
            loss
            + 0.006 * s[:3].square().sum()
            + 0.20 * s[3:].square().sum()
            + 0.5 * p[:3].square().sum()
            + 0.07 * p[3:].square().sum()
        )
        loss = loss + 0.45 * ((params[0] - initial).square()).mean()
        if len(params) > 5:
            loss = loss + 0.015 * params[5].square().mean()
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
                params[5].clamp_(-0.35, 0.35)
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
                archive(suffix, params, aff, poses)
                dev(params, suffix)
    np.save(paths.out / (tag + "_grad.npy"), torch.stack([grad, cnt], 1).cpu().numpy())
    save(paths.out / (tag + "_loss.json"), metrics)


if __name__ == "__main__":
    optimize(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
