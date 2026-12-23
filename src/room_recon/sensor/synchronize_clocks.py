"""Fit X5 to MID360 IMU clock + orientation for the three captures."""

import json

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from room_recon.sensor.decode_capture import data, encode, save


def solve(cam, liv):
    # t_l (sec relative to recording anchor) = t_cam*(1+skew)+delay
    # downsample after symmetric anti-aliasing; blocks 4,9,... stay out of the fit
    c = gaussian_filter1d(cam[:, 1:4], 9, axis=0)
    lidar_rates = gaussian_filter1d(liv[:, 1:4], 1.8, axis=0)
    ix = np.arange(0, len(lidar_rates), 4)
    ix = ix[(liv[ix, 0] > 3.0) & (liv[ix, 0] < cam[-1, 0] - 2.1)]
    lt = liv[ix, 0]
    lw = lidar_rates[ix]
    train = (lt.astype(int) % 5) != 4
    speed = np.linalg.norm(c, axis=1)
    ls = np.linalg.norm(lw, axis=1)

    def cost(d):
        return np.mean((ls[train] - np.interp(lt[train] - d, cam[:, 0], speed)) ** 2)

    values = np.arange(-1.9, 2.0, 0.01)
    lag = values[np.argmin([cost(d) for d in values])]
    f = interp1d(cam[:, 0], c, axis=0, assume_sorted=True)
    ang = f(lt - lag)
    r = Rotation.align_vectors(lw[train], ang[train])[0]

    def resid(x, sl=train):
        t = (lt[sl] - x[0]) / (1 + x[1] * 1e-4)
        return (Rotation.from_rotvec(x[2:5]).apply(f(t)) * x[5] + x[6:9] - lw[sl]).ravel()

    init = np.r_[lag, 0.0, r.as_rotvec(), 1.0, [0.0] * 3]
    opt = least_squares(resid, init, loss="soft_l1", f_scale=0.015, x_scale="jac", max_nfev=40)
    x = opt.x
    delay, skew = x[0], x[1] * 1e-4
    R = Rotation.from_rotvec(x[2:5]).as_matrix()

    def rms(a):
        return np.sqrt(np.mean(a * a))

    e = resid(x, ~train)
    cc = np.corrcoef(e + lw[~train].ravel(), lw[~train].ravel())[0, 1]
    accel = interp1d(cam[:, 0], cam[:, 4:], axis=0)((lt - delay) / (1 + skew)) @ R.T
    av = liv[ix, 4:]
    return dict(
        delay_s=delay,
        skew_ppm=skew * 1e6,
        R_imu_to_lidar=R,
        scale=x[5],
        bias_rad_s=x[6:],
        rmse_train=rms(resid(x)),
        rmse_hold=rms(e),
        rmse_unaligned_hold=rms(resid(np.r_[0.0, 0.0, x[2:]], ~train)),
        corr_hold=cc,
        mean_acc_trans=accel.mean(0),
        mean_acc_laser=av.mean(0),
        held_samples=int((~train).sum()),
    )


def test_sync():
    def signal(t):
        return np.c_[np.cos(t * 2.8), np.cos(t * 1.3) * np.cos(t * 0.2), np.sin(t * 5.1)]

    tc = np.arange(0, 31, 0.001)
    tl = np.arange(1, 30, 0.005)
    r = Rotation.from_euler("xyz", [0.2, -0.3, 0.6])
    q = solve(
        np.c_[tc, signal(tc), signal(tc)], np.c_[tl, r.apply(signal((tl - 0.423) / 1.000055)), signal(tl)]
    )
    assert (
        abs(q["delay_s"] - 0.423) < 0.0002
        and abs(q["skew_ppm"] - 55) < 5
        and np.max(abs(q["R_imu_to_lidar"] - r.as_matrix())) < 0.001
    )
    print("synthetic clock test passed")


if __name__ == "__main__":
    test_sync()
    for id in (105440, 104318, 104938):
        d = data(id)
        sol = solve(np.load(d / "camera.npy"), np.load(d / "lidarimu.npy"))
        save(d / "clock.json", sol)
        print(id, json.dumps(sol, default=encode))
