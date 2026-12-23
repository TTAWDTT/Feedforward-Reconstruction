"""Descriptive camera-repetition check. This changes no input, fit, or primary score."""

import csv
from pathlib import Path

import numpy as np

from room_recon.sensor.decode_capture import read


def subset(views):
    kept = []
    removed = []
    for v in views:
        if v["stream"] != 0:
            continue
        P = np.array(v["pose"])
        for i, Q in kept:
            d = float(np.linalg.norm(P[:3, 3] - Q[:3, 3]))
            deg = float(np.degrees(np.arccos(np.clip((np.trace(P[:3, :3].T @ Q[:3, :3]) - 1) * 0.5, -1, 1))))
            if d < 0.10 and deg < 5.0:
                removed.append(dict(index=v["index"], relative_to=i, distance_m=d, angle_degrees=deg))
                break
        else:
            kept.append((v["index"], P))
    return [i for i, _ in kept], removed


def metrics(rows, times):
    names = ["coverage", "mae_rgb", "ssim_gray"]
    out = {}
    for m in "ABCE":
        r = [s for s in rows if s["method"] == m and int(s["idx"]) in times]
        assert [(int(x["idx"]), int(x["lens"])) for x in r] == [(t, j) for t in times for j in [0, 1]]
        out[m] = {n: float(np.mean([float(s[n]) for s in r])) for n in names}
    return out


def check(source, evidence):
    out = {
        "method": "Post-hoc camera sensitivity, no refit. In time order, skip a pair when stream 0 is <0.10 m AND <5 degrees from a previously kept camera. Retain both lenses for every selected time."
    }
    for part in ["dev", "test"]:
        cameras = read(Path(source) / (part + "_camera.json"))
        keep, removed = subset(cameras)
        all_times = [v["index"] for v in cameras if v["stream"] == 0]
        assert all_times == sorted(set(all_times))
        with open(Path(evidence) / ("photo_" + part + ".csv"), encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        out[part] = dict(
            n_times=len(all_times),
            n_retained=len(keep),
            retained=keep,
            removed=removed,
            all_views=metrics(rows, all_times),
            distinct_views=metrics(rows, keep),
        )
    return out
