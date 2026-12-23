"""Project-specific conventional camera model, time-aware point projections."""

import functools

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from room_recon.sensor.decode_capture import data, lidar, read

cv2.setNumThreads(3)


@functools.lru_cache(None)
def params(id, k):
    # Field 80=1 -> reverse track order. Parameters in 5376-pixel sensor frame.
    a = np.array(read(data(id) / "camera.json")["planes"][1 - k])
    a[3] -= (1 - k) * 5376
    return a


def project_mei(xyz, par, size):
    p = xyz / np.maximum(1e-9, np.linalg.norm(xyz, axis=-1, keepdims=True))
    x, y, z = np.moveaxis(p, -1, 0)
    x = x / (z + par[0])
    y = y / (z + par[0])
    a, b, c, d, e, px, py, qx, qy, s1, s3, s2, s4 = par[11:24]
    r = x * x + y * y
    f = 1 + r * (a + r * (b + r * (c + r * (d + r * e))))
    tx = px + r * qx
    ty = py + r * qy
    u = f * x + (r + 2 * x * x) * tx + 2 * x * y * ty + r * (s1 + r * s2)
    v = f * y + (r + 2 * y * y) * ty + 2 * x * y * tx + r * (s3 + r * s4)
    return np.stack(
        [(u * par[1] / 5312 + par[3] / 5376) * size - 0.5, (v * par[2] / 5312 + par[4] / 5376) * size - 0.5],
        axis=-1,
    )


def Kmat(w, h, fov):
    f = w * 0.5 / np.tan(np.radians(0.5 * fov))
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])


def raygrid(w, h, K):
    y, x = np.mgrid[:h, :w]
    return (np.stack([x, y, x * 0 + 1], axis=-1) @ np.linalg.inv(K).T).astype(np.float32)


def viewrot(yaw=0, down=0, roll=0):
    return Rotation.from_euler("YXZ", [yaw, -down, roll], degrees=True).as_matrix()


def remap(img, par, w=1024, h=768, fov=108.0, V=np.eye(3)):
    rays = np.einsum("hwk,ik->hwi", raygrid(w, h, Kmat(w, h, fov)), V.astype("f"), optimize=False)
    m = project_mei(rays, par.astype("f"), img.shape[0]).astype("f")
    return cv2.remap(img, m, None, cv2.INTER_LINEAR)


def image(id, i, k):
    a = cv2.imread(str(data(id) / "raw" / f"{i:03d}_{k}.jpg"))
    assert a is not None, (id, i, k)
    return a


def test_geo():
    K = Kmat(640, 480, 90)
    assert np.allclose(K[:2, [0, 1]], np.eye(2) * 320)
    p = raygrid(640, 480, K) @ K.T
    assert np.allclose(p[313, 421], [421, 313, 1])
    par = np.zeros(27)
    par[:5] = [2, 4000, 4000, 2688, 2688]
    assert np.allclose(project_mei(np.array([[0.0, 0, 1]]), par, 100), [49.5, 49.5])
    assert np.allclose(project_mei(np.array([[2.0, 0, 0]]), par, 100), [49.5 + 200000 / 5312, 49.5])
    assert np.allclose(viewrot(90) @ [0, 0, 1], [1, 0, 0])
    print("known projection tests passed")


@functools.lru_cache(None)
def clock(id):
    return read(data(id) / "clock.json")


@functools.lru_cache(None)
def frames(id):
    return np.loadtxt(data(id) / "frames.txt")


def segment(id, t, half=0.05):
    f = np.load(data(id) / "scans.npy")
    pick = f[(f[:, 6] >= t - half) & (f[:, 5] < t + half)]
    a = lidar(id)[int(pick[0, 3]) : int(pick[-1, 3] + pick[-1, 4])]
    r = np.linalg.norm(a[:, :3], axis=1)
    return a[(np.abs(a[:, 4] - t) <= half) & (r > 0.38) & (r < 12) & (a[:, 5] < 16)]


def R0(id):
    return np.eye(3)[[2, 0, 1]] @ np.array(clock(id)["R_imu_to_lidar"]).T


def perspective(x, K):
    return (x[..., :2] / np.maximum(1e-6, x[..., 2:])) * np.diag(K)[:2] + K[:2, 2]


def put(img, uv, c, r=1):
    out = np.zeros_like(img)
    u = np.round(uv).astype(int)
    x, y = u.T
    ok = (x >= 0) & (y >= 0) & (x < img.shape[1]) & (y < img.shape[0])
    out[y[ok], x[ok]] = c[ok]
    if r > 0:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    return out


@functools.lru_cache(None)
def exposure(id):
    ex = np.load(data(id) / "exposure.npy")
    i0 = np.argmin(abs(ex[:, 0]))
    assert ex[i0, 0] == 0
    return ex[i0:]


def central(id, i):
    # use device time for each frame, not constant-rate MP4 timestamps
    ex = exposure(id)[int(frames(id)[i, 0])]
    return (ex[0] - 0.5 * ex[1]) * (1 + clock(id)["skew_ppm"] * 1e-6) + clock(id)["delay_s"]


def curve_time(id, i):
    ex = exposure(id)[int(frames(id)[i, 0])]
    return ex[0] - 0.5 * ex[1]


@functools.lru_cache(None)
def imu_camera(id):
    return np.load(data(id) / "camera.npy")


def rate(id, i):
    imu = imu_camera(id)
    t = curve_time(id, i)
    return imu[np.abs(imu[:, 0] - t) < 0.009, 1:4].mean(0)


def global_shutter(id, i, k, w, h, fov, V=np.eye(3), Rcam=None):
    # local per-row angular correction using X5's own gyro
    if Rcam is None:
        Rcam = np.diag([(-1) ** k, 1, (-1) ** k]) @ np.eye(3)[[2, 0, 1]]
    om = Rcam @ rate(id, i)
    rs = read(data(id) / "camera.json")["rs_ms"] * 0.001
    img = image(id, i, k)
    n = img.shape[0]
    par = params(id, k).astype("f")
    rays = np.einsum("hwk,ik->hwi", raygrid(w, h, Kmat(w, h, fov)), V.astype("f"), optimize=False)
    m = project_mei(rays, par, n)
    first = np.cross(rays, om.astype("f"))
    second = np.cross(first, om.astype("f"))
    for _ in range(2):
        dt = ((m[..., 1:] + 0.5) / n - 0.5) * rs
        m = project_mei(rays + first * dt + 0.5 * second * dt**2, par, n)
    return cv2.remap(img, m.astype("f"), None, cv2.INTER_LINEAR)
