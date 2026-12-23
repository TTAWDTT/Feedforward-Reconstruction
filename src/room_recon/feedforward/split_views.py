"""Produce traceable RGB inputs and isolated sparse laser measurements."""

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from room_recon.sensor.camera_geometry import (
    Kmat,
    central,
    curve_time,
    frames,
    global_shutter,
    imu_camera,
    perspective,
    rate,
    segment,
    test_geo,
    viewrot,
)
from room_recon.sensor.decode_capture import CACHE, data, read, save
from room_recon.sensor.fit_extrinsics import calibration
from room_recon.sensor.lidar_odometry import deskew, unit

MAIN = 105440
# i, stream, yaw correction, extra tilt (deg), usage for sparse measurements
PLAN = [
    (28, 1, 0, 5, "support"),
    (26, 0, 3, 2, "dev"),
    (32, 1, 0, 4, "support"),
    (64, 1, -5, 5, "test"),
    (130, 1, 0, 7, "support"),
    (37, 1, 0, 6, "support"),
    (22, 0, -3, 9, "test"),
    (30, 0, -3, 6, "test"),
    (0, 0, -3, 6, "support"),
    (17, 0, 13, 1, "dev"),
    (114, 1, 0, 0, "support"),
    (102, 1, 0, 2, "test"),
    (113, 1, -4, 1, "support"),
    (83, 0, -4, 1, "support"),
    (80, 0, 6, 2, "support"),
    (12, 1, 0, 4, "support"),
    (16, 0, 0, 2, "test"),
    (14, 1, 4, 5, "support"),
    (0, 1, 0, 6, "support"),
    (142, 1, -6, 7, "dev"),
    (84, 1, 0, 2, "support"),
    (96, 0, 1, 0, "test"),
    (100, 0, 5, 0, "support"),
    (24, 0, 0, 5, "support"),
    (108, 0, 2, 5, "support"),
    (110, 0, -2, 5, "dev"),
    (128, 0, 0, 6, "support"),
    (34, 1, 0, 2, "support"),
    (31, 1, 0, 8, "test"),
    (68, 0, -5, 4, "support"),
    (45, 0, 0, 2, "test"),
    (43, 1, 0, 2, "dev"),
    (54, 0, -8, 4, "support"),
    (65, 0, 3, 2, "support"),
    (61, 1, 0, 8, "test"),
    (64, 0, 0, 5, "test"),
    (41, 0, 0, 10, "support"),
    (47, 1, -4, 4, "support"),
    (49, 0, 0, 5, "dev"),
    (62, 0, -5, 6, "support"),
    (50, 0, 2, 6, "support"),
    (44, 0, -4, 7, "test"),
    (69, 1, 0, 4, "support"),
    (76, 0, 4, 4, "support"),
    (118, 1, 2, 2, "support"),
    (107, 1, 0, -2, "dev"),
    (126, 1, -3, 7, "support"),
    (129, 1, 3, 6, "test"),
    (124, 1, 0, 4, "support"),
    (90, 1, 0, 2, "support"),
    (115, 1, 0, 2, "dev"),
    (9, 1, 0, 7, "support"),
    (8, 0, 0, 6, "support"),
    (20, 0, 3, 4, "support"),
    (66, 0, 5, 5, "support"),
    (73, 0, 0, 8, "support"),
    (40, 0, -3, 7, "test"),
    (111, 0, 3, 5, "support"),
    (63, 0, -6, 6, "support"),
    (39, 0, -6, 6, "dev"),
]


def gravity(id, i):
    m = imu_camera(id)
    t = curve_time(id, i)
    chunk = m[abs(m[:, 0] - t) < 1.2]
    n = (len(chunk) // 5) * 5
    a = chunk[:n].reshape(-1, 5, 7).mean(1)
    R = np.eye(3)
    mats = [R]
    w = a[:, 1:4] - m[:700, 1:4].mean(0)
    for b in Rotation.from_rotvec((w[1:] + w[:-1]) * 0.5 * np.diff(a[:, 0])[:, None]).as_matrix():
        R = R @ b
        mats.append(R)
    u = np.einsum("ijk,ik->ij", mats, a[:, 4:])
    v = np.average(u, 0, weights=np.exp(-(((a[:, 0] - t) / 0.73) ** 2)))
    return unit(mats[np.argmin(abs(a[:, 0] - t))].T @ v)


def virtual(id, i, k, yaw, down):
    u = (np.diag([(-1) ** k, 1, (-1) ** k]) @ np.eye(3)[[2, 0, 1]]) @ gravity(id, i)
    z = np.array([0.0, 0, 1])
    x = unit(np.cross(-u, z))
    y = np.cross(z, x)
    return np.stack((x, y, z), axis=1) @ viewrot(yaw, down)


def sparse(id, i, k, V, w, h, fov, half=0.055, *, parameters=None, window=None):
    # Strict separation: only returns within +/-55ms. No global scan registration
    # or neighbour image pose used. Correct angular motion with synchronized gyro.
    R, C, dt = calibration() if parameters is None else parameters
    t = central(id, i) + dt
    a = segment(id, t, half) if window is None else window[np.abs(window[:, 4] - t) <= half]
    imu = np.load(data(id) / "lidarimu.npy")
    gyro = interp1d(imu[:, 0], imu[:, 1:4] - imu[:200, 1:4].mean(0), axis=0, fill_value="extrapolate")
    x = deskew(gyro, a[:, 4].astype(float), t, a[:, :3], np.eye(3), np.zeros(3))
    p = (x - C[k]) @ R[k].T @ V
    uv = perspective(p, Kmat(w, h, fov))
    ok = (
        (p[:, 2] > 0.45)
        & (p[:, 2] < 9.0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w - 0.5)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h - 0.5)
    )
    return np.c_[uv[ok], p[ok, 2], a[ok, 3:]].astype("f")


def raster(a, w, h, native=(1120, 840)):
    uv = (a[:, :2] + 0.5) * [w / native[0], h / native[1]]
    uv = np.clip(np.floor(uv).astype(int), [0, 0], [w - 1, h - 1])
    out = np.full((h, w), np.inf, np.float32)
    np.minimum.at(out, (uv[:, 1], uv[:, 0]), a[:, 2])
    out[np.isinf(out)] = 0
    return out


def clean_sparse(z):
    """Exclude farther returns near a closer projected return, without filling holes."""
    er = cv2.erode(np.where(z > 0, z, 100.0), np.ones((5, 5), np.uint8))
    z[(z - er) > 0.08 + 0.04 * er] = 0
    return z


def verify_plan(plan, id=MAIN):
    role = {}
    for i, k, y, d, split in plan:
        assert role.setdefault(i, split) == split
    for i, a in role.items():
        for j, b in role.items():
            if a != b:
                assert abs(central(id, i) - central(id, j)) > 0.22


def make(dst, plan=PLAN, id=MAIN, w=1120, h=840, fov=101):
    verify_plan(plan, id)
    for sub in ["rgb", "ranges"]:
        (dst / sub).mkdir(parents=True, exist_ok=True)
    records = []
    for j, (i, k, y, down, split) in enumerate(plan):
        V = virtual(id, i, k, y, down)
        name = f"v{j:02d}"
        im = global_shutter(id, i, k, w, h, fov, V)
        a = sparse(id, i, k, V, w, h, fov)
        assert cv2.imwrite(str(dst / "rgb" / f"{name}.png"), im)
        np.save(dst / "ranges" / f"{name}.npy", a)
        n, t, s = frames(id)[i]
        records.append(
            dict(
                name=name,
                id=id,
                i=i,
                video_frame=int(n),
                time_pts_s=t,
                gyro_rad_s=float(np.linalg.norm(rate(id, i))),
                stream=k,
                t_s_lidar=central(id, i) + calibration()[2],
                K=Kmat(w, h, fov),
                V=V,
                width=w,
                height=h,
                hfov=fov,
                role=split,
                n_laser=len(a),
            )
        )
        if j % 10 == 0:
            print(j, flush=True)
    save(dst / "views.json", records)


def sheet(dst):
    r = read(dst / "views.json")
    thumb = []
    for q in r:
        im = cv2.imread(str(dst / "rgb" / (q["name"] + ".png")))
        a = cv2.resize(im, (208, 156), interpolation=cv2.INTER_AREA)
        cv2.putText(a, q["name"] + " " + q["role"][0], (4, 16), 0, 0.48, (40, 210, 255), 1, 16)
        thumb.append(a)
    for i in range(0, len(thumb), 30):
        seq = thumb[i : i + 30]
        while len(seq) % 5:
            seq.append(np.zeros_like(seq[0]))
        cv2.imwrite(
            str(dst / f"candidates{i}.jpg"),
            np.vstack([np.hstack(seq[j : j + 5]) for j in range(0, len(seq), 5)]),
        )


if __name__ == "__main__":
    test_geo()
    a = np.array([[0.1, 0.1, 2], [0.2, 0.2, 1], [4.5, 4.5, 3]])
    assert np.allclose(raster(a, 2, 2, (6, 6)), [[1, 0], [0, 3]])
    dst = CACHE / "pool"
    make(dst)
    sheet(dst)
