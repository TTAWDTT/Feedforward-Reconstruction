"""Independent replay of the 104938 natural-edge check, including time perturbation."""

import sys
from pathlib import Path

import numpy as np

from room_recon.sensor.camera_geometry import frames
from room_recon.sensor.decode_capture import data, read, save
from room_recon.sensor.fit_extrinsics import dataset, decode, measure


def stats(rows):
    values = np.array([v["median"] for v in rows])
    result = dict(views=len(rows), points=sum(q["n"] for q in rows))
    for p in (25, 50, 75, 90, 95):
        result[f"p{p}_view_median_px"] = np.percentile(values, p)
    for k in ("edge3", "edge5"):
        result[k] = np.mean([v[k] for v in rows])
    return result


def check():
    d = data(104318)
    calib = read(d / "calibration.json")
    z = np.array(calib["z"])
    a = z.copy()
    a[-1] += 5.0
    R, C, dt = decode(z)
    for m, c in zip(R, C):
        assert np.max(abs(m @ m.T - np.eye(3))) < 1e-7 and abs(np.linalg.det(m) - 1) < 1e-7
    assert np.allclose(R, calib["R"]) and np.allclose(C, calib["C"]) and abs(dt - calib["dt"]) < 1e-8
    ds = dataset(104938, range(len(frames(104938))))
    result = {name: measure(p, ds) for name, p in [("gyro", np.zeros(10)), ("fit", z), ("shift", a)]}
    for name, rows in result.items():
        print(name, stats(rows))
    return result


if __name__ == "__main__":
    result = check()
    if len(sys.argv) > 1:
        save(Path(sys.argv[1]), result)
