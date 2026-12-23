"""Paired held-out range checks. Evaluate the raw predicted Z, before any PLY cleanup.
No evaluation ranges participate in generation, pose alignment, filtering or scale estimation.
"""

from pathlib import Path

import numpy as np

from room_recon.feedforward.split_views import raster
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read

POOL = Path(paths.pool)
RUNS = Path(paths.runs)


def metrics(z, pred, mask):
    valid = (z > 0) & np.isfinite(z)
    assert valid.sum() > 0 and np.isfinite(pred[valid]).all()
    ratio = pred[valid] / z[valid]
    err = abs(pred[valid] - z[valid])
    return dict(
        n=int(valid.sum()),
        medae_m=float(np.median(err)),
        mae_m=float(err.mean()),
        rmse_m=float(np.sqrt(np.mean(err**2))),
        ratio=float(np.median(ratio)),
        absrel=float(np.mean(abs(ratio - 1))),
        delta1=float(np.mean((ratio > 0.8) & (ratio < 1.25))),
        q90_m=float(np.percentile(err, 90)),
        coverage=float(mask[valid].mean()),
    )


def aggregate(rows):
    ret = {
        k: np.mean([q[k] for q in rows])
        for k in ["medae_m", "mae_m", "rmse_m", "absrel", "delta1", "q90_m", "coverage"]
    }
    ret["median_ratio"] = np.median([q["ratio"] for q in rows])
    ret["scale_mae"] = np.mean([abs(q["ratio"] - 1) for q in rows])
    ret.update(views=len(rows), rays=sum(r["n"] for r in rows), worst_medae_m=max(r["medae_m"] for r in rows))
    return ret


def audit(split, rec, pool):
    # Reject windows that overlap or could intersect the same 100-ms scanner sweep.
    assert len(set(rec["ids"])) == len(rec["ids"])
    for j, a in zip(rec["ids"], rec["views"]):
        v = pool[j]
        assert a["name"] == v["name"] and a["role"] == v["role"]
        if a["role"] != "support" or rec["mode"] == "rgb":
            assert a["depth_pixels"] == 0
        if v["role"] == split:
            for n in rec["ids"]:
                if pool[n]["role"] == "support":
                    assert abs(v["t_s_lidar"] - pool[n]["t_s_lidar"]) > 0.22


def measure_run(name, split="dev", scale_only=False, which=None):
    d = RUNS / name
    rec = read(d / "run.json")
    pool = read(POOL / "views.json")
    audit(split, rec, pool)
    w, h = rec["width"], rec["height"]
    out = np.load(d / "result.npz")
    depth = out["depth_z"]
    mask = out["non_ambiguous_mask"] > 0.5

    def obs(n):
        return raster(np.load(POOL / "ranges" / (n + ".npy")), w, h)

    scale = 1.0
    if scale_only:
        assert rec["mode"] == "rgb"
        per = []
        for j, v in enumerate(rec["views"]):
            if v["role"] != "support":
                continue
            z = obs(v["name"])
            ok = (z > 0) & (depth[j] > 0.1) & mask[j]
            if ok.sum() > 50:
                per.append(float(np.median(z[ok] / depth[j][ok])))
        scale = float(np.median(per))
    rows = []
    for j, v in enumerate(rec["views"]):
        if v["role"] != split or (which is not None and v["name"] not in which):
            continue
        z = obs(v["name"])
        assert v["depth_pixels"] == 0
        rows.append(dict(name=v["name"], **metrics(z, depth[j] * scale, mask[j])))
    assert rows and (which is None or len(which) == len(rows))
    return dict(name=name, post_scale=scale, per_view=rows, macro=aggregate(rows))


def paired(runs, split="dev"):
    # Compare models on the same image set, size and order.
    spec = [read(RUNS / name / "run.json") for name in runs]
    for s in spec[1:]:
        for k in ("ids", "width", "height", "model_sha"):
            assert s[k] == spec[0][k]
        assert [v["rgb_sha256"] for v in s["views"]] == [v["rgb_sha256"] for v in spec[0]["views"]]
    a, b = map(lambda n: measure_run(n, split), runs[:2])
    dif = np.array([u["medae_m"] - v["medae_m"] for u, v in zip(a["per_view"], b["per_view"])])
    return dict(
        wins=int((dif > 0).sum()),
        n=len(dif),
        mean_paired_gain_m=dif.mean(),
        relative_change=1 - b["macro"]["medae_m"] / a["macro"]["medae_m"],
    )


def test_eval():
    z = np.array([0, 1.0, 2, 3])
    p = z * 1.1
    m = metrics(z, p, np.array([1, 1, 0, 1]))
    assert (
        m["n"] == 3
        and abs(m["medae_m"] - 0.2) < 1e-6
        and abs(m["coverage"] - 2 / 3) < 1e-5
        and abs(m["ratio"] - 1.1) < 1e-6
    )
    print("metric fixture passed")
