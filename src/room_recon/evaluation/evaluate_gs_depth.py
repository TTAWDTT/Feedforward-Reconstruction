"""Evaluate rendered 3DGS depth directly against the 58 held-out LiDAR depth maps.

Uses the exact same 242,559 held-out LiDAR depth observations (test_ranges.npz) as
evaluate_hd_geometry.py, and reports both metric accuracy (within05, mae, medae, p90)
and floater rate (front10: fraction of pixels >10 cm in front of the real LiDAR surface).
"""

import sys
from pathlib import Path

import numpy as np
import torch

from room_recon.evaluation.heldout_photos import F as focal
from room_recon.feedforward.split_views import raster, sparse
from room_recon.gaussian.checkpoints import load
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read, save


def _depth_stats(err):
    valid = err[err < 100.0]
    return dict(
        n=int(len(err)),
        within05=float((np.abs(err) <= 0.05).mean()),
        within10=float((np.abs(err) <= 0.10).mean()),
        front10=float((err < -0.10).mean()),
        mae=float(np.abs(valid).mean()) if len(valid) else 0.0,
        medae=float(np.median(np.abs(valid))) if len(valid) else 0.0,
        p90=float(np.percentile(np.abs(valid), 90)) if len(valid) else 0.0,
    )


@torch.no_grad()
def evaluate_gs_depth(tag, phase="test", *, checkpoint=None, out_file=None):
    params = load(checkpoint or tag)[0]
    cams = read(paths.holdout / f"{phase}_camera.json")
    if phase == "test":
        ranges = np.load(paths.holdout / "test_ranges.npz")["depth"]
    else:
        ranges = np.stack(
            [
                raster(sparse(105440, r["index"], r["stream"], np.array(r["V"]), 1120, 840, 101), 504, 378)
                for r in cams
            ]
        )

    per_view = []
    all_errors = []
    mean_alphas = []
    for row, z_gt in zip(cams, ranges):
        key = "%03d_%d" % (row["index"], row["stream"])
        out, alpha, _, _ = splat(params, T(row["pose"]), 504, 378, focal, return_alpha=True)
        a_np = alpha.cpu().numpy()
        z_raw = out[:, :, 3].cpu().numpy()
        z_pred = np.where(a_np > 0.05, z_raw / np.maximum(a_np, 1e-3), 1e6)
        mean_alphas.append(float(a_np.mean()))
        mask = z_gt > 0
        e = (z_pred - z_gt)[mask]
        if len(e):
            all_errors.append(e)
            per_view.append(dict(view=key, mean_alpha=float(a_np.mean()), **_depth_stats(e)))
        else:
            per_view.append(dict(view=key, mean_alpha=float(a_np.mean()), n=0))

    summary = _depth_stats(np.concatenate(all_errors))
    summary["mean_alpha"] = float(np.mean(mean_alphas))
    result = dict(tag=str(tag), phase=phase, summary=summary, per_view=per_view)
    dest = Path(out_file) if out_file else (paths.out / f"gs_depth_{tag}_{phase}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, result)
    print(f"GS depth {tag} ({phase}):", summary, flush=True)
    return result


if __name__ == "__main__":
    evaluate_gs_depth(*sys.argv[1:])
