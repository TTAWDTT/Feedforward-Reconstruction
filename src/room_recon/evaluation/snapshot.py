"""Snapshot-only workflows. Keep the input archive read-only and the outputs separate."""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

from room_recon.runtime import digest, paths


def run_snapshot(a, layout):
    task = a.task
    if hasattr(a, "hd_snapshot"):
        layout = replace(layout, products=a.hd_snapshot, texture=a.snapshot / "evidence")
    if task == "evaluate-checkpoint":
        return replace(layout, cache=a.cache).run("evaluation.snapshot", task, a.checkpoint)
    if task == "color-ablation":
        return layout.run("evaluation.color_ablation", layout.base, layout.holdout, a.source, a.out)
    if task in ("infer", "extend", "sensitivity", "export", "fit"):
        layout = replace(layout, runs=a.out / "runs")
    layout.run("evaluation.snapshot", task)


def compare_checkpoint(checkpoint):
    import numpy as np

    from room_recon.evaluation.evaluate_checkpoint import scores
    from room_recon.evaluation.verify_feedforward import near
    from room_recon.hd_geometry.prepare_scan_support import held
    from room_recon.sensor.decode_capture import read

    assert len(held()) == 44
    scores(checkpoint.stem, checkpoint=checkpoint, images=False)
    actual = paths.out / (checkpoint.stem + "_test")
    baseline = paths.products / "results"
    measured = read(actual / "summary.json")
    reference = read(baseline / "summary.json")
    near(measured["views"], reference["views"], "held-out scores", 2e-4)
    near(measured["results"], reference["results"], "mean scores", 2e-4)
    with np.load(actual / "raw.npz") as a, np.load(baseline / "raw.npz") as b:
        print("Exact RGB match:", np.array_equal(a["rgb"], b["rgb"]))
    print("PASS: all held-out views and means agree")


def snapshot_task(task):
    root, data, out, runs = paths.base, paths.cache, paths.out, paths.runs
    run = paths.run
    if task == "verify-hd":
        from room_recon.evaluation.verify_hd import verify

        return verify()
    if task == "replay":
        from room_recon.evaluation.replay_gaussian_ply import verify
        from room_recon.sensor.decode_capture import read

        return verify(read(paths.products / "results/summary.json")["results"]["GS_full_ssim"])
    if task == "evaluate-checkpoint":
        return compare_checkpoint(Path(sys.argv[2]))
    if task == "texture":
        from room_recon.evaluation import project_textures
        from room_recon.evaluation.verify_feedforward import near
        from room_recon.sensor.decode_capture import read

        for part in ("dev", "test"):
            project_textures.verify(root, out, part, images=True)
            name = f"projection_{part}.json"
            near(read(out / name), read(root / "evidence" / name), part + ".texture", 5e-4)
        return
    if task == "atlas":
        return run("visualization.build_point_cloud_atlas")
    if task in ("verify", "validate-3d"):
        if task == "verify":
            from room_recon.evaluation import calibration_stability, verify_feedforward

            verify_feedforward.verify(root, out)
            calibration_stability.verify(root, out)
        from room_recon.feedforward.expanded_scene import verify

        return verify(root, out)
    if task == "stability":
        return run("evaluation.calibration_stability", "refit", root, out)
    if task == "fit":
        alt = out / "data"
        for seq, skip in [("104318", "calibration.json"), ("104938", "check.json")]:
            shutil.copytree(data / seq, alt / seq, ignore=shutil.ignore_patterns(skip))
        isolated = replace(paths, cache=alt)
        isolated.run("sensor.fit_extrinsics", "fit")
        return isolated.run("sensor.validate_extrinsics", out / "refit.json")
    for name in {"extend": ["b20"], "sensitivity": ["b20"], "export": ["a20", "b20"]}.get(task, []):
        (runs / name).mkdir(parents=True)
        for file in ("run.json", "result.npz"):
            shutil.copyfile(data / "runs" / name / file, runs / name / file)
    if task == "extend":
        run("feedforward.generate_vertical_crops", "infer")
        run("feedforward.expanded_scene", "build", root, out)
        name = "clouds/E_expanded.ply"
        print("Matches archived E:", digest(out / name) == digest(root / name))
        return
    if task == "sensitivity":
        return run("evaluation.depth_intervention", out, "--run")
    if task == "infer":
        import numpy as np

        run("feedforward.mapanything_inference", "a20:mid:504:rgb", "b20:mid:504:clean")
        for n in ("a20", "b20"):
            with np.load(data / "runs" / n / "result.npz") as ref, np.load(runs / n / "result.npz") as new:
                print(n, "Exact comparisons", {k: np.array_equal(new[k], ref[k]) for k in ref.files})
    if task not in ("export", "infer"):
        raise ValueError(task)
    run("evaluation.compare_rgb_sparse", out / "evidence", "main", "a20", "b20")
    from room_recon.feedforward.pipeline import export_pair

    export_pair(out, root / "evidence/placement.json", False)


if __name__ == "__main__":
    snapshot_task(sys.argv[1])
