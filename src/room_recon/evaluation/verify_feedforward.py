"""Validation suite for a self-contained room reconstruction submission.
CPU only. All checks read bundled arrays and write to a new scratch directory.
"""

import copy
import csv

import numpy as np

from room_recon.evaluation import depth_metrics as ev
from room_recon.evaluation.compare_rgb_sparse import csvsave, record
from room_recon.evaluation.depth_by_range import ranges
from room_recon.evaluation.measure_dimensions import measure
from room_recon.feedforward.split_views import raster
from room_recon.feedforward.tsdf_fusion import test_volume
from room_recon.runtime import digest
from room_recon.sensor.camera_geometry import test_geo
from room_recon.sensor.decode_capture import CACHE, read, save, test_wire
from room_recon.sensor.lidar_odometry import test_icp
from room_recon.sensor.register_camera_poses import test_align
from room_recon.sensor.synchronize_clocks import solve, test_sync
from room_recon.sensor.validate_extrinsics import check, stats
from room_recon.visualization.point_cloud_renderer import loadply, test_render


def near(a, b, label, atol=3e-6):
    if isinstance(b, dict):
        for k in b:
            assert k in a, (label, k)
            near(a[k], b[k], label + "." + str(k), atol)
    elif isinstance(b, list):
        assert len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            near(x, y, label + "/" + str(i), atol)
    elif isinstance(b, (str, bool)) or b is None:
        assert a == b, (label, a, b)
    else:
        assert np.isclose(a, b, atol=atol, rtol=1e-6), (label, a, b)


def csvread(file):
    with open(file, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify_protocol_failures():
    # Synthetic negative tests: leaked test depth and an overlapping scan window must fail.
    r = read(ev.RUNS / "b20/run.json")
    pool = read(ev.POOL / "views.json")
    t = next(i for i, q in enumerate(r["views"]) if q["role"] == "test")
    s = next(i for i, q in enumerate(r["views"]) if q["role"] == "support")
    for case in (0, 1):
        rec = copy.deepcopy(r)
        fake = copy.deepcopy(pool)
        if case == 0:
            rec["views"][t]["depth_pixels"] = 1
        if case == 1:
            fake[rec["ids"][t]]["t_s_lidar"] = fake[rec["ids"][s]]["t_s_lidar"] + 0.01
        try:
            ev.audit("test", rec, fake)
        except AssertionError:
            continue
        raise AssertionError("Protocol failed to reject negative fixture " + str(case))


def verify_dev(e, out):
    full = []
    for line in csvread(e / "ablation.csv"):
        root = CACHE / "dev" / line["run"]
        rec = read(root / "run.json")
        data = np.load(root / "dev.npz")
        views = []
        for q in rec["views"]:
            n = q["name"]
            if n not in ("v01", "v19", "v25", "v38"):
                continue
            assert q["role"] == "dev" and not q["depth_pixels"]
            z = raster(np.load(ev.POOL / "ranges" / (n + ".npy")), rec["width"], rec["height"])
            views.append(dict(name=n, **ev.metrics(z[z > 0], data[n], data[n + "_mask"] > 0.5)))
        agg = ev.aggregate(views)
        assert len(views) == 4
        near(agg, {k: float(line[k]) for k in agg}, "dev." + line["run"])
        full.append(dict(run=line["run"], **agg))
    csvsave(out / "ablation_replay.csv", full)
    assert len(full) == 28
    base = read(ev.RUNS / "b20/run.json")
    sel = [j for j, k in enumerate(base["views"]) if k["role"] == "dev"]
    org = np.load(ev.RUNS / "b20/result.npz")["depth_z"][sel]
    vals = []
    for line in csvread(e / "sensitivity.csv"):
        n = line["name"]
        if n == "b20":
            agg = ev.measure_run(n, "dev")["macro"]
            changes = [1.0] * 4
        else:
            root = CACHE / "dev" / n
            data = np.load(root / "dev.npz")
            rec = read(root / "run.json")
            assert rec["views"] == base["views"] and rec["support_factor"] == float(line["injected_factor"])
            vals0 = []
            changes = []
            for j, i in enumerate(sel):
                v = rec["views"][i]
                measure = data["depth_z"][j]
                changes.append(np.median(measure / np.maximum(org[j], 1e-5)))
                z = raster(np.load(ev.POOL / "ranges" / (v["name"] + ".npy")), 504, 378)
                vals0.append(ev.metrics(z, measure, data["mask"][j] > 0.5))
            agg = ev.aggregate(vals0)
        near(agg, {k: float(line[k]) for k in agg}, "sensitivity." + n)
        near(np.median(changes), float(line["ratio_to_baseline_on_dev_rgb"]), "response")
        vals.append(dict(run=n, median_to_B=np.median(changes), **agg))
    csvsave(out / "intervention_replay.csv", vals)
    print("Recomputed all", len(full), "development configurations and", len(vals), "depth factors")


def verify(package, out):
    e = package / "evidence"
    test_wire()
    test_sync()
    test_geo()
    test_icp()
    test_align()
    test_render()
    test_volume()
    ev.test_eval()
    verify_protocol_failures()
    for rec in ("104318", "104938", "105440"):
        d = CACHE / rec
        m = solve(np.load(d / "camera.npy"), np.load(d / "lidarimu.npy"))
        # Normalize numpy containers in the same way as in capture.save.
        import json

        from room_recon.sensor.decode_capture import encode

        near(json.loads(json.dumps(m, default=encode)), read(d / "clock.json"), "clock." + rec, 3e-4)
        save(out / (rec + "_clock.json"), m)
    print("Three clocks replayed")
    r = check()
    near(r, read(CACHE / "104938/check.json"), "calibration", 5e-4)
    save(out / "calibration.json", r)
    for k, v in r.items():
        near(stats(v), read(e / "calibration_scores.json")[k], k, 2e-4)
    verify_dev(e, out)
    ranges(out)
    for a, b in zip(csvread(out / "range_bins.csv"), csvread(e / "range_bins.csv")):
        near({k: float(a[k]) for k in a}, {k: float(b[k]) for k in b}, "range_bins")
    for label, a, b in [("main", "a20", "b20"), ("short", "a01", "b01"), ("replica", "a2", "b2")]:
        if label == "replica":
            ev.RUNS = CACHE / "runs2"
            ev.POOL = CACHE / "replica"
        study0 = record(out, label, a, b, rich=label == "main")
        near(study0, read(e / (label + ".json")), label)
    ev.RUNS = CACHE / "runs"
    ev.POOL = CACHE / "pool"
    clouds = package / "clouds"
    pts = {}
    target = read(e / "dimensions.json")
    for name in ("A_visual", "B_sparse", "R_scan", "H_showcase"):
        f = clouds / (name + ".ply")
        x, c = loadply(f)
        assert (
            c.shape == x.shape
            and x.shape[1] == 3
            and np.isfinite(x).all()
            and c.std() > 20
            and c.dtype == np.uint8
        )
        pts[name] = dict(count=len(x), sha256=digest(f))
        if name in target:
            obs = measure(x)
            near(obs, target[name], name + ".dimensions", 1e-5)
        if name == "R_scan":
            ref = x
        elif name == "H_showcase":
            assert np.array_equal(x[: len(ref)], ref)
        key = {"A_visual": "a20", "B_sparse": "b20", "R_scan": "R_scan"}.get(name)
        expected = read(e / "placement.json")[key] if key else read(e / "showcase.json")
        assert len(x) == expected["vertices"]
        print(name, len(x), "RGB vertices verified")
    save(out / "clouds.json", pts)
    print(
        "PASS: paired depth, time alignment, edge scores, negative fixtures, ablations, controls and PLY checks."
    )
