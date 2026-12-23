"""Controlled comparison for the primary and repeat recording. No GPU required."""

import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

from room_recon.evaluation import depth_metrics as ev
from room_recon.feedforward.split_views import raster
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save


def csvsave(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def study(a, b, rich=True):
    ra, rb = [read(ev.RUNS / n / "run.json") for n in (a, b)]
    assert all(not r["pose_file"] for r in [ra, rb])
    assert ra["mode"] == "rgb" and rb["mode"] in ("clean", "raw")
    ab = ev.paired([a, b], "test")
    data = [np.load(ev.RUNS / n / "result.npz") for n in (a, b)]
    pool = read(ev.POOL / "views.json")
    v = [pool[j] for j in ra["ids"]]
    assert len(set(r["id"] for r in v)) == 1
    w, h = ra["width"], ra["height"]
    assert np.array_equal(data[0]["K"], data[1]["K"])
    if rich:
        assert np.array_equal(data[0]["rgb"], data[1]["rgb"])
        rgb = data[0]["rgb"]
    for i, q in enumerate(v):
        assert np.array_equal(data[0]["K"], Kmat(w, h, q["hfov"]).astype("f"))
        if rich:
            img = cv2.imread(str(ev.POOL / "rgb" / (q["name"] + ".png")))
            rgb_ref = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]
            assert np.array_equal(rgb[i], rgb_ref)
            assert hashlib.sha256(rgb_ref.tobytes()).hexdigest() == ra["views"][i]["rgb_sha256"]
        z = raster(np.load(ev.POOL / "ranges" / (q["name"] + ".npy")), w, h)
        if rb["mode"] == "clean":
            near = cv2.erode(np.where(z > 0, z, 100.0), np.ones((5, 5), "u1"))
            z[(z - near) > 0.08 + 0.04 * near] = 0
        expected = int((z > 0).sum()) if q["role"] == "support" else 0
        assert rb["views"][i]["depth_pixels"] == expected
    dt = min(abs(p["t_s_lidar"] - q["t_s_lidar"]) for p in v for q in v if p["role"] != q["role"])
    assert dt > 0.22
    nv = {k: sum(r["role"] == k for r in v) for k in ["support", "dev", "test"]}
    supplied = sum(r["depth_pixels"] for r in rb["views"])
    runs = [("A", a, False), ("B", b, False), ("C", a, True)]
    results = {
        split: {label: ev.measure_run(n, split, s) for label, n, s in runs} for split in ("test", "dev")
    }
    stamp = {p["name"]: p["video_frame"] for p in v if p["role"] == "test"}
    delta = {
        u["name"]: u["medae_m"] - y["medae_m"]
        for u, y in zip(results["test"]["A"]["per_view"], results["test"]["B"]["per_view"])
    }
    averages = {
        str(t): float(np.mean([delta[n] for n in stamp if stamp[n] == t]))
        for t in sorted(set(stamp.values()))
    }
    omit = {
        str(t): float(np.mean([d for key, d in averages.items() if key != str(t)]))
        for t in sorted(set(stamp.values()))
    }
    return dict(
        recording=v[0]["id"],
        resolution=[w, h],
        views=nv,
        timestamps=len(set(q["video_frame"] for q in v)),
        support_pixels=supplied,
        support_density=supplied / (w * h * nv["support"]),
        min_gap_s=dt,
        results=results,
        paired=ab,
        by_test_timestamp_gain_m=averages,
        equal_time_gain_m=np.mean(list(averages.values())),
        leave_one_timestamp_out_m=omit,
    )


def record(out, label, a, b, rich=True):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    s = study(a, b, rich)
    save(out / (label + ".json"), s)
    rows = []
    macro = []
    for role, values in s["results"].items():
        for method, m in values.items():
            rows.extend([dict(split=role, method=method, **r) for r in m["per_view"]])
            macro.append(dict(split=role, method=method, scale_applied=m["post_scale"], **m["macro"]))
    csvsave(out / (label + "_views.csv"), rows)
    csvsave(out / (label + "_summary.csv"), macro)
    print(
        label,
        s["paired"],
        s["timestamps"],
        s["support_pixels"],
        s["min_gap_s"],
        s["equal_time_gain_m"],
        [min(s["leave_one_timestamp_out_m"].values()), max(s["leave_one_timestamp_out_m"].values())],
    )
    return s


if __name__ == "__main__":
    ev.test_eval()
    record(*sys.argv[1:5], rich="--depth-only" not in sys.argv)
