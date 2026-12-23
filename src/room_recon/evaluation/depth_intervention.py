"""Post-freeze intervention using development views only, never used for model choice.
Hold support coordinates and image tensors fixed; vary only the positive Z values.
"""

import sys
from pathlib import Path

import numpy as np

from room_recon.evaluation.compare_rgb_sparse import csvsave
from room_recon.evaluation.depth_metrics import RUNS, measure_run
from room_recon.sensor.decode_capture import read

EXPERIMENTS = [("factor080", 0.8), ("b20", 1.0), ("factor120", 1.2)]


def run():
    from room_recon.feedforward import mapanything_inference as forward

    model = forward.build_model()
    for name, factor in EXPERIMENTS:
        if name == "b20":
            continue
        forward.infer(model, name, forward.SETS["mid"], 504, "clean", support_factor=factor)


def report(dest):
    rows = []
    ref = read(RUNS / "b20/run.json")
    base = np.load(RUNS / "b20/result.npz")["depth_z"]
    idx = [i for i, v in enumerate(ref["views"]) if v["role"] == "dev"]
    assert len(idx) == 4
    for name, factor in EXPERIMENTS:
        spec = read(RUNS / name / "run.json")
        assert spec.get("support_factor", 1.0) == factor
        for k in ["ids", "width", "height", "views", "model_sha", "mode", "pose_file"]:
            assert spec[k] == ref[k]
        assert spec["pose_file"] is None
        depth = np.load(RUNS / name / "result.npz")["depth_z"]
        changes = [float(np.median(depth[i] / np.maximum(1e-5, base[i]))) for i in idx]
        m = measure_run(name, "dev")["macro"]
        rows.append(
            dict(
                name=name,
                injected_factor=factor,
                ratio_to_baseline_on_dev_rgb=np.median(changes),
                ratios_dev_rgb=" ".join(map(str, changes)),
                **m,
            )
        )
    csvsave(Path(dest) / "sensitivity.csv", rows)
    print(
        [
            (r["injected_factor"], r["ratio_to_baseline_on_dev_rgb"], r["median_ratio"], r["medae_m"])
            for r in rows
        ]
    )


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    report(sys.argv[1])
