"""Full-data optional presentation path, isolated from the official pair."""

import numpy as np

from room_recon.evaluation.depth_metrics import RUNS
from room_recon.sensor.decode_capture import CACHE, read

if __name__ == "__main__":
    import gc

    import torch

    from room_recon.feedforward import mapanything_inference as forward
    from room_recon.feedforward import tsdf_fusion as volume
    from room_recon.feedforward.colorize_scan import paint
    from room_recon.feedforward.fuse_off_axis_views import run

    model = forward.build_model()
    p = CACHE / "survey/lidar_poses.json"
    ids = forward.SETS["mid"]
    forward.infer(model, "d20", ids, 504, "clean", str(p))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    poses = read(p)
    cam = np.stack([poses[q["name"]] for q in read(RUNS / "d20/run.json")["views"]])
    volume.fuse("d20", step=0.012, poses=cam, suffix="_survey")
    paint(0.011, "all_colors")
    run()
