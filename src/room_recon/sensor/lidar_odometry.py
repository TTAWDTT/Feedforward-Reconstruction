"""Auxiliary LiDAR odometry for this capture. Never feed its poses to the A/B runs.
Lidar->world with z up. De-skew a 100 ms scan, register to a voxel map with
robust point-to-plane ICP and weak IMU prior. The output is not ground truth.
"""

import functools
import sys
import time

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from room_recon.sensor.camera_geometry import R0, central, segment
from room_recon.sensor.decode_capture import data, lidar


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def deskew(imu, tm, t, x, R, v):
    # world displacement in instantaneous local coordinates; use 1-ms bins
    grid = np.linspace(t - 0.055, t + 0.055, 111)
    w = imu(grid)
    a = np.cumsum((w[1:] + w[:-1]) * 0.0005, axis=0)
    a = np.vstack((np.zeros(3), a))
    a -= a[55].copy()
    d = Rotation.from_rotvec(a).as_matrix()
    j = np.clip(np.round((tm - t) * 1000).astype(int) + 55, 0, 110)
    x = np.einsum("ijk,ik->ij", d[j], x)
    return x + np.outer(tm - t, v @ R)


def voxel(x, s):
    a = np.floor(x / s).astype(np.int64)
    return (a[:, 0] * 65536 + a[:, 1]) * 65536 + a[:, 2]


def build(x, s=0.055):
    h, ii, n = np.unique(voxel(x, s), return_inverse=True, return_counts=True)
    q = np.stack([np.bincount(ii, weights=y) / n for y in x.T], axis=1)
    tree = cKDTree(q)
    _, idx = tree.query(q, k=10, workers=3)
    nb = q[idx]
    u = nb - nb.mean(1, keepdims=True)
    e, vec = np.linalg.eigh(np.swapaxes(u, 1, 2) @ u)
    ok = (e[:, 0] < 0.16 * e[:, 1]) & (e[:, 1] > 0.0003) & (e[:, 2] < 0.85)
    if ok.sum() < 200:
        ok = e[:, 0] < 0.3 * e[:, 1]
    return cKDTree(q[ok]), vec[ok, :, 0]


def icp(mapdata, x, R0, c0, iters=6, return_stats=False):
    tree, normals = mapdata
    R, c = R0.copy(), c0.copy()
    for k in range(iters):
        y = x @ R.T
        z = y + c
        dist, j = tree.query(z, distance_upper_bound=0.22 if k == 0 else 0.135, workers=1)
        ok = np.isfinite(dist)
        n = normals[j[ok]]
        delta = z[ok] - tree.data[j[ok]]
        residual = np.einsum("ij,ij->i", delta, n)
        J = np.hstack((np.cross(y[ok], n), n))
        weight = 1 / (1 + (residual / (0.055 if k < 2 else 0.025)) ** 2 + (dist[ok] / 0.11) ** 2)
        JW = J.T * weight
        prior = np.r_[Rotation.from_matrix(R0 @ R.T).as_rotvec(), c0 - c]
        reg = np.array([34.0, 34.0, 34.0, 3.0, 3.0, 3.0]) * len(x) / 3500
        dx = np.linalg.solve(JW @ J + np.diag(reg), reg * prior - JW @ residual)
        R = Rotation.from_rotvec(dx[:3]).as_matrix() @ R
        c += dx[3:]
        if np.linalg.norm(dx) < 0.00016:
            break
    return (
        R,
        c,
        np.array(
            [
                ok.mean(),
                np.mean(abs(residual) < 0.035),
                np.median(abs(residual)),
                np.linalg.norm(c - c0),
                np.linalg.norm(R - R0),
            ]
        ),
    )


def test_icp():
    rng = np.random.default_rng(21)
    a = rng.uniform(-1, 1, (4000, 3))
    x = np.vstack([np.roll(np.c_[a[:, :2], a[:, 2] * 0 + 1], i, 1) for i in range(3)])
    r = Rotation.from_rotvec([0.02, -0.012, 0.015]).as_matrix()
    c = np.array([0.025, -0.04, 0.035])
    rr, cc, _ = icp(build(x), ((x - c) @ r)[::2], np.eye(3), np.zeros(3))
    assert np.linalg.norm(rr - r) < 0.005 and np.linalg.norm(cc - c) < 0.003, (rr, cc)
    print("synthetic registration passed")


def track(id):
    d = data(id)
    ft = np.load(d / "scans.npy")
    a = lidar(id)
    imu = np.load(d / "lidarimu.npy")
    bias = imu[:200, 1:4].mean(0)
    gyro = interp1d(imu[:, 0], imu[:, 1:4] - bias, axis=0, fill_value="extrapolate")
    up = unit(imu[:160, 4:].mean(0))
    right = unit(np.cross(-R0(id)[2], up))
    R = np.stack((right, np.cross(up, right), up))
    c = np.zeros(3)
    v = np.zeros(3)
    md = base = None  # Both are initialized after the first scan.
    poses = []
    stats = []
    cache = []
    start = time.time()
    rng = np.random.default_rng(2403)
    for i, row in enumerate(ft):
        t = (row[5] + row[6]) * 0.5
        part = a[int(row[3]) : int(row[3] + row[4])]
        r = np.linalg.norm(part[:, :3], axis=1)
        valid = (r > 0.62) & (r < 9) & (part[:, 5] < 16) & (abs(part[:, 4] - t) < 0.053)
        sub = part[valid]
        sub = sub[rng.choice(len(sub), min(3500, len(sub)), replace=False)]
        if i:
            dt = t - poses[-1][0]
            inc = gyro(np.linspace(t - dt, t, 21))
            A = Rotation.from_rotvec((inc[:20] + inc[1:]) * dt * 0.025).as_matrix()
            Rpred = R @ np.linalg.multi_dot(list(A))
            cpred = c + v * dt
        else:
            Rpred = R
            cpred = c
        x = deskew(gyro, sub[:, 4], t, sub[:, :3], Rpred, v)
        if i:
            R, cnew, stat = icp(md, x, Rpred, cpred)
            vnew = (cnew - c) / dt
            if np.linalg.norm(vnew - v) > 0.15:
                x = deskew(gyro, sub[:, 4], t, sub[:, :3], Rpred, vnew)
                R, cnew, stat = icp(md, x, Rpred, cpred)
                vnew = (cnew - c) / dt
            v = 0.83 * vnew + 0.17 * v
            c = cnew
            if stat[0] < 0.20:
                print("low overlap", i, stat[:3], c)
        else:
            stat = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        poses.append(np.r_[t, c, Rotation.from_matrix(R).as_quat()])
        stats.append(stat)
        if i % 2 == 0 or i < 6:
            cache.append(x @ R.T + c)
        if i == 0 or i == 3 or i % 8 == 7:
            cur = np.vstack(cache)
            if i > 3:
                cur = np.vstack([cur, base])
            # one point per small voxel, keep recent measurements
            ix = np.unique(voxel(cur, 0.032), return_index=True)[1]
            base = cur[ix]
            md = build(base)
            cache = []
        if i % 100 == 0 or i == len(ft) - 1:
            print(
                id,
                i,
                "xyz",
                c.round(3),
                "med",
                np.median(stats[-100:], 0).round(4),
                "map",
                md[0].n,
                "sec",
                round(time.time() - start, 1),
                flush=True,
            )
            np.savez(d / "track.npz", poses=poses, stats=stats)
    np.save(d / "localmap.npy", base)


def traj(id):
    p = np.load(data(id) / "track.npz")["poses"]
    f = interp1d(p[:, 0], p[:, 1:4], axis=0)
    g = Slerp(p[:, 0], Rotation.from_quat(p[:, 4:]))

    def pose(t):
        t = np.clip(t, p[0, 0], p[-1, 0])
        return g(t).as_matrix(), f(t)

    return pose


if __name__ == "__main__":
    test_icp()
    for id in sys.argv[1:]:
        track(int(id))


@functools.lru_cache(None)
def tr(id):
    return traj(id)


def local(id, i, half=0.14):
    f = tr(id)
    t = central(id, i)
    a = segment(id, t, half)
    b = np.round((a[:, 4] - t) * 1000).astype(int)
    step = np.arange(b.min(), b.max() + 1)
    R0, c0 = f(t)
    R, c = f(t + step * 0.001)
    q = b - b.min()
    xyz = (np.einsum("ijk,ik->ij", R[q], a[:, :3]) + c[q] - c0) @ R0
    return xyz, a[:, 3:]
