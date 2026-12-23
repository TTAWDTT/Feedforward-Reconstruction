"""Post-hoc sensitivity to calibration data and repeated timestamps.
Fits use 104318 only. Archived A/B predictions never change. Only the test reference
is regenerated with each set of parameters. No fit or filtering on the test data.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from room_recon.evaluation.depth_metrics import metrics
from room_recon.feedforward.split_views import raster, sparse
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import central, frames, segment
from room_recon.sensor.decode_capture import read, save
from room_recon.sensor.fit_extrinsics import dataset, decode, measure, optim
from room_recon.sensor.validate_extrinsics import stats

RUNS = {"main": ("runs", "a20", "b20", "pool"), "replica": ("runs2", "a2", "b2", "replica")}


def test_views(data, key):
    group, a, b, pool = RUNS[key]
    v = read(data / pool / "views.json")
    run = read(data / group / b / "run.json")
    result = [(j, v[i]) for j, i in enumerate(run["ids"]) if v[i]["role"] == "test"]
    assert len(result) == 8 and all(run["views"][j]["depth_pixels"] == 0 for j, _ in result)
    return result


def collect(root):
    data = paths.cache
    out = data / "perturb"
    out.mkdir(exist_ok=True, parents=True)
    for key in RUNS:
        keep = {}
        for j, v in test_views(data, key):
            rec = v["id"]
            i = v["i"]
            # All fitted corrections are bounded by 30 ms. 88 ms holds every 55-ms window.
            arr = segment(rec, central(rec, i), 0.088)
            keep["i" + str(i)] = arr[:, :5]
        np.savez_compressed(out / (key + ".npz"), **keep)
        print(key, len(keep), sum(len(a) for a in keep.values()), "candidate samples")


def load_tests(data, key):
    group, a, b, pool = RUNS[key]
    out = {}
    for method, n in [("A", a), ("B", b)]:
        with np.load(data / group / n / "result.npz") as pred:
            out[method] = pred["depth_z"], pred["non_ambiguous_mask"]
    with np.load(data / "perturb" / (key + ".npz")) as f:
        obs = {k: f[k] for k in f.files}
    return test_views(data, key), out, obs


def test_fixed(data, record, params, check):
    views, outputs, windows = record
    rows = []
    for j, v in views:
        rec = v["id"]
        i = v["i"]
        obs = sparse(
            rec,
            i,
            v["stream"],
            np.array(v["V"]),
            1120,
            840,
            101,
            parameters=params,
            window=windows["i" + str(i)],
        )
        z = raster(obs, 504, 378)
        if check:
            old = data / ("pool" if rec == 105440 else "replica") / "ranges" / (v["name"] + ".npy")
            assert np.allclose(z, raster(np.load(old), 504, 378), rtol=1.0e-6, atol=1.0e-5)
        row = dict(index=i, view=v["name"], lens=v["stream"], rays=int((z > 0).sum()))
        for name, (d, mask) in outputs.items():
            row[name] = metrics(z, d[j], mask[j] > 0.5)["medae_m"]
        row["gain_m"] = row["A"] - row["B"]
        rows.append(row)
    a, b = [np.mean([q[n] for q in rows]) for n in "AB"]
    return dict(
        A_m=a,
        B_m=b,
        gain_m=a - b,
        gain_fraction=1 - b / a,
        wins=int(sum(q["gain_m"] > 0 for q in rows)),
        rows=rows,
    )


def times(rows):
    ids = sorted(set(q["index"] for q in rows))
    diffs = {i: np.mean([q["gain_m"] for q in rows if q["index"] == i]) for i in ids}
    cuts = [{"omitted": i, "mean_gain_m": np.mean([d for j, d in diffs.items() if j != i])} for i in ids]
    values = [q["mean_gain_m"] for q in cuts]
    return dict(
        n=len(ids),
        mean_gain_m=np.mean(list(diffs.values())),
        min_m=min(values),
        max_m=max(values),
        cases=cuts,
    )


def experiment(root, out, refit=True):
    data = paths.cache
    out.mkdir(exist_ok=True, parents=True)
    z0 = np.array(read(data / "104318/calibration.json")["z"])
    R0, C0, dt0 = decode(z0)
    dev = dataset(104938, range(len(frames(104938))))
    fit = dataset(104318, [i for i in range(len(frames(104318))) if i % 4 != 3])
    tests = {k: load_tests(data, k) for k in RUNS}
    groups = [[]] + [v.tolist() for v in np.array_split(np.arange(len(frames(104318))), 5)]
    stored = None if refit else read(root / "evidence/stability.json")["fits"]
    cases = []
    table = []
    for seq, ids in enumerate(groups):
        remain = [v for v in fit if v[0] not in ids]
        z = z0
        if seq:
            z = (
                optim(remain, np.zeros(10), [26, 13, 7, 3.5, 2])
                if refit
                else np.array(stored[seq]["parameters"])
            )
        R, C, dt = decode(z)
        err = stats(measure(z, dev))
        angles = [np.rad2deg(Rotation.from_matrix(r @ a.T).magnitude()) for r, a in zip(R, R0)]
        shift = np.linalg.norm(np.subtract(C, C0), axis=1) * 1000.0
        result = {k: test_fixed(data, s, (R, C, dt), not seq) for k, s in tests.items()}
        item = dict(
            case=seq,
            omit=ids,
            n_fit=len(remain),
            parameters=z,
            time_ms=dt * 1000.0,
            delta_time_ms=(dt - dt0) * 1000.0,
            delta_angle_deg=angles,
            delta_centre_mm=shift,
            angle_max_deg=max(angles),
            centre_max_mm=max(shift),
            edge_median_px=err["p50_view_median_px"],
            edge5=err["edge5"],
            results=result,
        )
        cases.append(item)
        table.append(
            dict(
                case=seq,
                omit="all kept" if not ids else str(ids[0]) + " to " + str(ids[-1]),
                n_fit=len(remain),
                time_ms=item["time_ms"],
                delta_time_ms=item["delta_time_ms"],
                max_angle_deg=max(angles),
                max_centre_mm=max(shift),
                edge_median_px=item["edge_median_px"],
                edge5=err["edge5"],
                **{
                    k + "_" + name: result[k][name]
                    for k in result
                    for name in ["A_m", "B_m", "gain_m", "gain_fraction", "wins"]
                },
            )
        )
        print(
            "block",
            seq,
            "centre mm",
            round(float(max(shift)), 3),
            "angles",
            np.round(angles, 3),
            "dt ms",
            round(dt * 1000, 3),
            "edge",
            round(item["edge_median_px"], 4),
            "main",
            round(result["main"]["gain_m"] * 100, 3),
            "repeat",
            round(result["replica"]["gain_m"] * 100, 3),
            flush=True,
        )
    report = dict(
        note="Supplemental reference perturbation only. A/B predictions and original measured support are fixed. No uncertainty intervals.",
        fits=cases,
        window_half_s=0.055,
        leave_out_time={k: times(cases[0]["results"][k]["rows"]) for k in tests},
    )
    for k in tests:
        for method in "AB":
            orig = read(root / ("evidence/" + k + ".json"))["results"]["test"][method]["macro"]["medae_m"]
            assert abs(cases[0]["results"][k][method + "_m"] - orig) < 1.0e-6
    save(out / "stability.json", report)
    with open(out / "stability.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(
        "time sensitivity",
        [(k, float(q["min_m"]), float(q["max_m"])) for k, q in report["leave_out_time"].items()],
        flush=True,
    )


def verify(root, out):
    from room_recon.evaluation.verify_feedforward import near

    experiment(root, out, False)
    near(
        read(out / "stability.json"),
        read(root / "evidence/stability.json"),
        "calibration_sensitivity",
        2.0e-5,
    )
    print(
        "PASS: fixed predictions, 5 sets of perturbed calibration, leave-one-time-out diagnostics.",
        flush=True,
    )


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "collect":
        collect(root)
    elif sys.argv[1] == "refit":
        experiment(root, Path(sys.argv[3]))
    elif sys.argv[1] == "verify":
        verify(root, Path(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
