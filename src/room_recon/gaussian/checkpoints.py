"""Read explicit checkpoints or named stages from the current training run."""

from pathlib import Path

import numpy as np

from room_recon.gaussian.cuda_rasterizer import T
from room_recon.runtime import paths


def load(name):
    with np.load(name if isinstance(name, Path) else paths.out / (name + ".npz")) as c:
        return [T(c["p%d" % i]) for i in range(int(c["n"]))], T(c["aff"]), T(c["poses"])


def archive(name, params, aff, poses):
    np.savez(
        paths.out / (name + ".npz"),
        n=len(params),
        aff=aff.detach().cpu().numpy(),
        poses=poses.detach().cpu().numpy(),
        **{"p%d" % i: v.detach().cpu().numpy() for i, v in enumerate(params)},
    )
