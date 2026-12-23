"""Optional showcase. Run two closer passes with full-trajectory pose priors.
Only well-supported geometry outside the sweep is considered by augment_scan_coverage.py.
"""

import numpy as np

from room_recon.sensor.decode_capture import CACHE, read


def run():
    from room_recon.feedforward import mapanything_inference as forward
    from room_recon.feedforward import tsdf_fusion as volume

    model = forward.build_model()
    for region in ("rear", "front"):
        dst = CACHE / region
        forward.POOL = volume.POOL = dst
        poses = read(dst / "survey.json")
        sequence = list(range(32))
        if not (forward.RUNS / region / "result.npz").exists():
            forward.infer(model, region, sequence, 504, "clean", str(dst / "survey.json"))
        cam = np.stack([poses[r["name"]] for r in read(dst / "views.json")])
        volume.fuse(region, step=0.012, tau=0.105, require=2, poses=cam, suffix="_survey")
