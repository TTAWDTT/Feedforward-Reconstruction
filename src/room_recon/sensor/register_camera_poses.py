"""Evaluate and align poses. Only the supplemental survey uses metric scan odometry."""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from room_recon.sensor.build_scan_reference import MAIN, REF, axes
from room_recon.sensor.camera_geometry import central
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.sensor.fit_extrinsics import calibration
from room_recon.sensor.lidar_odometry import tr


def roompose(i, k, V=np.eye(3), id=MAIN):
    A, org = axes()
    R, C, dt = calibration()
    Rw, cw = tr(id)(central(id, i) + dt)
    g = np.eye(4)
    g[:3, :3] = A @ Rw @ R[k].T @ V
    g[:3, 3] = A @ (cw + Rw @ C[k]) - org
    return g


def survey_poses():
    return {
        r["name"]: roompose(r["i"], r["stream"], np.array(r["V"])) for r in read(CACHE / "pool/views.json")
    }


def sim3(src, dst, scale=True):
    a = src - src.mean(0)
    b = dst - dst.mean(0)
    u, s, v = np.linalg.svd(b.T @ a)
    refl = np.sign(np.linalg.det(u @ v))
    R = u @ np.diag([1, 1, refl]) @ v
    scale = (s @ [1, 1, refl]) / (a * a).sum() if scale else 1.0
    t = dst.mean(0) - scale * R @ src.mean(0)
    return R, t, scale


def align(a, b, scale=True, names=None):
    if not names:
        names = sorted(set(a) & set(b))
    src = np.array([a[n][:3, 3] for n in names])
    dst = np.array([b[n][:3, 3] for n in names])
    good = np.ones(len(src), bool)
    for _ in range(6):
        R, t, s = sim3(src[good], dst[good], scale)
        err = np.linalg.norm(src @ R.T * s + t - dst, axis=1)
        good = err < max(0.04, np.median(err) * 2.6)
    out = {}
    for n, m in a.items():
        q = np.eye(4)
        q[:3, :3] = R @ m[:3, :3]
        q[:3, 3] = s * R @ m[:3, 3] + t
        out[n] = q
    angle = np.array(
        [np.rad2deg(Rotation.from_matrix(b[n][:3, :3].T @ out[n][:3, :3]).magnitude()) for n in names]
    )
    return out, s, err, angle


def test_align():
    x = np.random.default_rng(12).normal(size=(12, 3))
    m = Rotation.from_rotvec([0.5, 0.3, 0.1]).as_matrix()
    r, t, s = sim3(x, x @ m.T * 1.3 + [2, 3, 4])
    assert np.allclose([s], [1.3]) and np.allclose(r, m) and np.allclose(t, [2, 3, 4])


if __name__ == "__main__":
    test_align()
    p = survey_poses()
    save(REF / "lidar_poses.json", p)
    if not (CACHE / "sfm/model0.json").exists():
        print("Saved trajectory for", len(p), "views. Optional COLMAP comparison skipped.")
        sys.exit(0)
    a = {k: np.array(v) for k, v in read(CACHE / "sfm/model0.json").items()}
    out, s, err, ang = align(a, p)
    print("missing", sorted(set(p) - set(a)))
    print(
        "S",
        s,
        "error m",
        np.percentile(err, [0, 50, 80, 95, 100]),
        "angle",
        np.percentile(ang, [0, 50, 80, 95, 100]),
    )
    print(
        "outliers",
        [
            (n, round(float(e), 2), round(float(w), 1))
            for n, e, w in zip(sorted(a), err, ang)
            if e > 0.25 or w > 5
        ],
    )
