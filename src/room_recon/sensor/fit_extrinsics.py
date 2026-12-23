"""Natural-edge hand-eye calibration. Fit 104318, check on 104938."""

import functools
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from room_recon.sensor.camera_geometry import (
    R0,
    Kmat,
    central,
    clock,
    frames,
    global_shutter,
    perspective,
    rate,
)
from room_recon.sensor.decode_capture import data, read, save
from room_recon.sensor.lidar_odometry import local, tr, voxel

W, H, FOV = 960, 800, 116
K = Kmat(W, H, FOV)


def edges3(x, amp):
    # Find nearby ray pairs straddling depth steps or reflectance changes.
    # Keep the nearer endpoint for occlusion edges and the pair centre otherwise.
    distances = np.linalg.norm(x, axis=1)
    p = x / distances[:, None]
    dist, idx = cKDTree(p).query(p, k=10, workers=3)
    i, j = np.where((dist < 0.011) & (dist > 0.0004))
    j = idx[i, j]
    f = i < j
    i = i[f]
    j = j[f]
    change = np.abs(distances[i] - distances[j])
    intensity = (abs(amp[i] - amp[j]) > 39) & (change < 0.055)
    ids = np.unique(np.where(distances[i] < distances[j], i, j)[change > 0.18])
    front = x[ids]
    mid = (x[i[intensity]] + x[j[intensity]]) * 0.5
    pts = np.vstack([front, mid])
    _, unique = np.unique(voxel(pts, 0.016), return_index=True)
    return pts[unique], (unique >= len(front)).astype(float)


def img_edges(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0.9), 23, 60, L2gradient=True)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def base(k):
    return np.diag([(-1) ** k, 1, (-1) ** k]) @ R0(104318)


def prepare(id):
    d = data(id)
    rng = np.random.default_rng(17)
    dst = d / "cal"
    dst.mkdir(exist_ok=True)
    for i in range(len(frames(id))):
        if (dst / f"{i:03}.npz").exists():
            continue
        t = central(id, i)
        x, a = local(id, i, 0.135)
        x, inten = edges3(x, a[:, 0])
        R, c = tr(id)(t)
        v = (tr(id)(t + 0.045)[1] - tr(id)(t - 0.045)[1]) @ R / 0.09
        om = np.array(clock(id)["R_imu_to_lidar"]) @ rate(id, i)
        dat = {"w": om, "v": v}
        for k in range(2):
            q = x @ base(k).T + [0, 0.17, -0.016]
            uv = perspective(q, K)
            keep = np.where(
                (q[:, 2] > 0.38) & (abs(uv[:, 0] - W / 2) < W / 2 - 55) & (abs(uv[:, 1] - H / 2) < H / 2 - 60)
            )[0]
            if len(keep) > 1500:
                keep = rng.choice(keep, 1500, replace=False)
            im = global_shutter(id, i, k, W, H, FOV)
            dt = img_edges(im)
            dat.update({f"p{k}": x[keep], f"it{k}": inten[keep], f"d{k}": np.clip(dt, 0, 255).astype("f2")})
        np.savez_compressed(dst / f"{i:03}.npz", **dat)
        if i % 5 == 0:
            print(id, i, len(x), flush=True)


def decode(z):
    # 3x Euler increments per camera, common centre in nominal track 0, time in 10 ms
    B = R0(104318)
    rot = [Rotation.from_rotvec(z[k * 3 : k * 3 + 3] * 0.01).as_matrix() @ base(k) for k in range(2)]
    centre = np.array([0, -0.17, 0]) + z[6:9] * 0.02
    C = [B.T @ centre + r[2] * 0.016 for r in rot]
    return rot, C, z[9] * 0.010


@functools.lru_cache(None)
def calibration():
    return decode(np.array(read(data(104318) / "calibration.json")["z"]))


def dataset(id, ids):
    out = []
    for j, i in enumerate(ids):
        a = np.load(data(id) / "cal" / f"{i:03}.npz")
        for k in range(2):
            if len(a[f"p{k}"]) < 40:
                continue
            x = a[f"p{k}"]
            der = np.cross(x, a["w"]) - a["v"]
            out.append((i, k, x, der, a[f"d{k}"].astype("f"), a[f"it{k}"]))
    return out


def measure(z, ds):
    R, C, ts = decode(z)
    rows = []
    for i, k, x, der, dt, inten in ds:
        p = (x + ts * der - C[k]) @ R[k].T
        uv = perspective(p, K)
        d = map_coordinates(dt, uv.T[::-1], order=1, cval=80)
        rows.append(
            dict(
                i=i,
                k=k,
                n=len(d),
                median=float(np.median(d)),
                mean=float(np.mean(d)),
                edge5=float(np.mean(d <= 5)),
                edge3=float(np.mean(d <= 3)),
            )
        )
    return rows


def optim(ds, z, scales):
    # optimise smooth robust chamfer likelihood, equal weights per view (capped for small samples)
    import torch
    from torch.nn.functional import grid_sample

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def te(a):
        return torch.as_tensor(np.array(a), device=dev, dtype=torch.float32)

    N = max(len(r[2]) for r in ds)

    def pad(x):
        return np.pad(x, ((0, N - len(x)), (0, 0)))

    pts = te([pad(r[2]) for r in ds])
    der = te([pad(r[3]) for r in ds])
    lens = te([r[1] for r in ds]).long()
    dt = te([r[4] for r in ds]).unsqueeze(1)
    weights = te([np.pad(0.8 + 0.2 * r[5], (0, N - len(r[2]))) / max(280, len(r[2])) for r in ds])
    weights /= weights.sum()
    B = te([base(k) for k in range(2)])
    Fl = te([2 * K[0, 0] / (W - 1), 2 * K[1, 1] / (H - 1)])
    pri = te([3, 3, 3, 3, 3, 3, 2.3, 2.5, 2.3, 1.6])

    def fun(z):
        v = te(z).requires_grad_()
        a, b, c = v[:6].view(2, 3).T * 0.01
        o = a * 0
        A = torch.stack([o, -c, b, c, o, -a, -b, a, o], -1).view(2, 3, 3)
        R = torch.matrix_exp(A) @ B
        C = B[0].T @ (te([0, -0.17, 0]) + v[6:9] * 0.02) + R[:, 2] * 0.016
        p = (pts + der * (v[9] * 0.01) - C[lens, None, :]) @ R[lens].transpose(-1, -2)
        uv = p[:, :, :2] / p[:, :, 2:].clamp_min(0.1) * Fl
        d = grid_sample(dt, uv.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=True)[
            :, 0, 0
        ]
        cost = (-(1 / (1 + (d / s) ** 2)) * weights).sum() + 0.00035 * ((v / pri) ** 2).sum()
        cost.backward()
        return cost.item() * 1000, v.grad.cpu().numpy().astype(float) * 1000

    for s in scales:
        res = minimize(
            fun,
            z,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-7, 7)] * 9 + [(-3, 3)],
            options={"ftol": 1e-8, "maxiter": 100},
        )
        z = res.x
        print("scale", s, "cost", res.fun, "params", z.round(3), "iters", res.nit, flush=True)
    return z


def summary(z, ds):
    r = measure(z, ds)
    return np.round(
        [
            np.median([q["median"] for q in r]),
            np.mean([q["edge5"] for q in r]),
            np.mean([q["edge3"] for q in r]),
        ],
        4,
    )


def fit():
    d = data(104318)
    ds = dataset(104318, [i for i in range(len(frames(104318))) if i % 4 != 3])
    val = dataset(104318, list(range(3, len(frames(104318)), 4)))
    q = np.zeros(10)
    print("prior", summary(q, ds), summary(q, val))
    z = optim(ds, q, [26, 13, 7, 3.5, 2])
    print("fitted", summary(z, ds), summary(z, val))
    save(
        d / "calibration.json",
        dict(
            z=z,
            R=decode(z)[0],
            C=decode(z)[1],
            dt=decode(z)[2],
            train=measure(z, ds),
            dev=measure(z, val),
            dev_initial=measure(q, val),
        ),
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "fit":
            fit()
        else:
            prepare(int(arg))
