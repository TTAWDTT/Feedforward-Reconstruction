"""Fuse feed-forward predictions only. No reference point cloud or room dimensions used.
A truncated projective signed distance is evaluated on a grid in first-camera coordinates.
An observed crossing, not a closed mesh or inferred room box, is required for each vertex.
"""

import time

import cv2
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.ndimage import label

from room_recon.evaluation.depth_metrics import POOL, RUNS
from room_recon.sensor.camera_geometry import raygrid
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.point_cloud_renderer import ply

set_num_threads(min(5, get_num_threads()))


@njit(parallel=True)
def integrate(dims, origin, step, z, conf, poses, K, tau, require):
    nx, ny, nz = dims
    vol = np.full((nx, ny, nz), -5.0, dtype=np.float32)
    h, w = z.shape[1:]
    for i in prange(nx):
        x = origin[0] + i * step
        for j in range(ny):
            y = origin[1] + j * step
            for z_index in range(nz):
                zz = origin[2] + z_index * step
                sw = 0.0
                s = 0.0
                free = 0.0
                cnt = 0
                for a in range(len(z)):
                    m = poses[a]
                    px = x - m[0, 3]
                    py = y - m[1, 3]
                    pz = zz - m[2, 3]
                    d = px * m[0, 2] + py * m[1, 2] + pz * m[2, 2]
                    if d < 0.28 or d > 11:
                        continue
                    u = K[0, 0] * (px * m[0, 0] + py * m[1, 0] + pz * m[2, 0]) / d + K[0, 2]
                    if u < 2 or u > w - 3:
                        continue
                    v = K[1, 1] * (px * m[0, 1] + py * m[1, 1] + pz * m[2, 1]) / d + K[1, 2]
                    if v < 2 or v > h - 3:
                        continue
                    iu = int(u + 0.5)
                    iv = int(v + 0.5)
                    wt = conf[a, iv, iu]
                    if wt <= 0:
                        continue
                    trunc = tau * (0.72 + 0.12 * d)
                    dz = z[a, iv, iu] - d
                    if dz < -trunc:
                        continue
                    if dz > trunc:
                        free += wt
                        continue
                    cnt += 1
                    # bilinear interpolation only within a continuous patch
                    ix = int(u)
                    iy = int(v)
                    fx = u - ix
                    fy = v - iy
                    alt = (
                        (1 - fy) * ((1 - fx) * z[a, iy, ix] + fx * z[a, iy, ix + 1])
                        + fy * ((1 - fx) * z[a, iy + 1, ix] + fx * z[a, iy + 1, ix + 1])
                    ) - d
                    if abs(alt - dz) < 0.03:
                        dz = alt
                    wt = wt * (1 - 0.35 * abs(dz / trunc))
                    s += dz / trunc * wt
                    sw += wt
                if cnt >= require and sw > 0.25 * free and sw > 0.08:
                    vol[i, j, z_index] = (s + 0.065 * min(free, sw)) / sw
    return vol


def crossings(vol, org, step, mincomp=70):
    # Extract subvoxel samples only along edges with observations at both ends.
    # Drop isolated scraps by connected components in a coarser voxel grid.
    hits = []
    for j in range(3):
        a = np.moveaxis(vol, j, 0)
        mask = (
            (a[:-1] > -1.1) & (a[1:] > -1.1) & ((a[:-1] >= 0) != (a[1:] >= 0)) & (abs(a[:-1] - a[1:]) < 0.72)
        )
        ii = np.where(mask)
        v0 = a[:-1][ii]
        v1 = a[1:][ii]
        p = np.column_stack(ii).astype("f")
        p[:, 0] += v0 / (v0 - v1)
        hits.append(p[:, np.argsort([j] + [k for k in range(3) if k != j])])
    x = np.vstack(hits)
    if mincomp > 0:
        inds = np.floor(x / 2.6).astype(int)
        cells = np.zeros(inds.max(0) + 1, "u1")
        cells[tuple(inds.T)] = 1
        groups, num = label(cells, structure=np.ones((3, 3, 3), "u1"))
        idx = groups[tuple(inds.T)]
        keep = np.bincount(idx)[idx] >= mincomp
        x = x[keep]
    return x * step + org


def prep(z, valid, q):
    result = []
    for d, m, c in zip(z, valid, q):
        k = np.ones((3, 3), "u1")
        edges = (cv2.dilate(d, k) - cv2.erode(d, k)) > 0.09 * d + 0.045
        # normalise confidence per image; avoid counting uncertain glass/background rays
        weight = np.clip(
            np.log(np.maximum(1.0, c)) / max(0.1, np.percentile(np.log(np.maximum(1.0, c)), 78)), 0.22, 1.7
        )
        weight /= np.maximum(1.0, d * 0.38)
        weight[edges] = 0
        weight[(m < 0.5) | (d < 0.30) | (d > 10.5)] = 0
        result.append(weight)
    return np.array(result, dtype="f")


def box(z, wt, cam, K, pad=0.1):
    h, w = z.shape[1:]
    rays = raygrid(w, h, K)
    cloud = []
    for d, m, g in zip(z, wt, cam):
        x = rays[::6, ::6] * d[::6, ::6, None]
        # Keep the three products and sums separate across MKL and OpenBLAS.
        # A sub-micrometre grid-origin change can move a few surface crossings.
        v = np.einsum("ij,kj->ik", x[m[::6, ::6] > 0], g[:3, :3], optimize=False) + g[:3, 3]
        cloud.append(v)
    a, b = np.percentile(np.vstack(cloud), [0.35, 99.65], axis=0)
    return a - pad, b + pad


@njit(parallel=True)
def retexture(pts, d, conf, poses, K, images, tau, sharp):
    h, w = d.shape[1:]
    H, W = images.shape[1:3]
    color = np.zeros((len(pts), 3), np.uint8)
    cnt = np.zeros(len(pts), np.int32)
    for i in prange(len(pts)):
        x, y, z = pts[i]
        samples = np.zeros((len(d), 4))
        n = 0
        for a in range(len(d)):
            m = poses[a]
            px = x - m[0, 3]
            py = y - m[1, 3]
            pz = z - m[2, 3]
            dep = px * m[0, 2] + py * m[1, 2] + pz * m[2, 2]
            if dep < 0.25:
                continue
            u = K[0, 0] * (px * m[0, 0] + py * m[1, 0] + pz * m[2, 0]) / dep + K[0, 2]
            v = K[1, 1] * (px * m[0, 1] + py * m[1, 1] + pz * m[2, 1]) / dep + K[1, 2]
            if u < 1 or v < 1 or u > w - 2 or v > h - 2:
                continue
            ix = int(u + 0.5)
            iy = int(v + 0.5)
            err = abs(d[a, iy, ix] - dep)
            if err > tau * (0.82 + 0.12 * dep):
                continue
            wt = conf[a, iy, ix]
            if wt == 0:
                continue
            wt = wt * sharp[a] / (1 + (err / (0.025 + 0.008 * dep)) ** 2)
            wt *= min(1.0, min(u, w - u, v, h - v) / 18 + 0.12)
            samples[n, 0] = wt
            qx = min(W - 1, int((u + 0.5) * W / w))
            qy = min(H - 1, int((v + 0.5) * H / h))
            for k in range(3):
                samples[n, k + 1] = images[a, qy, qx, k]
            n += 1
        if n == 0:
            continue
        cnt[i] = n
        rr = gg = bb = 0.0
        for j in range(3):
            tot = ar = ag = ab = 0.0
            for a in range(n):
                weight = samples[a, 0] ** 1.4
                r = samples[a, 1]
                g = samples[a, 2]
                b = samples[a, 3]
                if j > 0:
                    weight /= 1 + ((rr - r) ** 2 + (gg - g) ** 2 + (bb - b) ** 2) / 2110
                tot += weight
                ar += weight * r
                ag += weight * g
                ab += weight * b
            rr = ar / tot
            gg = ag / tot
            bb = ab / tot
        color[i, 0] = round(rr)
        color[i, 1] = round(gg)
        color[i, 2] = round(bb)
    return color, cnt


def fuse(name, step=0.018, tau=0.14, require=1, suffix="_vol", depth=None, poses=None):
    t = time.time()
    f = RUNS / name
    rec = read(f / "run.json")
    a = np.load(f / "result.npz")
    z = a["depth_z"] if depth is None else depth.astype("f")
    cam = a["camera_poses"] if poses is None else poses.astype("f")
    K = a["K"]
    wt = prep(z, a["non_ambiguous_mask"], a["conf"])
    org, end = box(z, wt, cam, K)
    dims = np.ceil((end - org) / step).astype(int)
    assert np.prod(dims) < 250000000, dims
    print(name, "grid", dims, flush=True)
    vol = integrate(dims, org, step, z, wt, cam, K, tau, require)
    print("volume", round(time.time() - t, 2), flush=True)
    pts = crossings(vol, org, step).astype("f")
    del vol
    pool = read(POOL / "views.json")
    rgb = np.stack([cv2.imread(str(POOL / "rgb" / (v["name"] + ".png")))[..., ::-1] for v in rec["views"]])
    sharp = np.array([1 / (1 + pool[j]["gyro_rad_s"] * 0.45) for j in rec["ids"]], dtype="f")
    C, count = retexture(pts, z, wt, cam, K, rgb, tau, sharp)
    ok = count > 0
    print("result", ok.sum(), "seen x2", (count >= 2).sum(), round(time.time() - t, 2), "s", flush=True)
    ply(f / f"cloud{suffix}.ply", pts[ok], C[ok])
    save(
        f / f"filter{suffix}.json",
        dict(
            step=step,
            truncation=tau,
            required=require,
            points=int(ok.sum()),
            observed_2plus=int((count >= 2).sum()),
        ),
    )


def test_volume():
    dims = np.array([40, 40, 20])
    org = np.array([-0.2, -0.2, 0.895])
    d = np.ones((1, 64, 64), "f")
    k = np.array([[64, 0, 31.5], [0, 64, 31.5], [0, 0, 1.0]], "f")
    v = integrate(dims, org, 0.01, d, d, np.eye(4, dtype="f")[None], k, 0.065, 1)
    x = crossings(v, org, 0.01)
    assert len(x) == 1600 and abs(x[:, 2] - 1).max() < 1e-5
    print("plane fixture passed")
