"""Read explicit checkpoints or named stages from the current training run."""

from pathlib import Path

import numpy as np

from room_recon.gaussian.cuda_rasterizer import T
from room_recon.runtime import paths


def _resolve(name):
    return name if isinstance(name, Path) else paths.out / (name + ".npz")


def load(name):
    with np.load(_resolve(name)) as c:
        return [T(c["p%d" % i]) for i in range(int(c["n"]))], T(c["aff"]), T(c["poses"])


def load_meta(name):
    """Load optional per-Gaussian and physical HDR metadata if stored."""
    with np.load(_resolve(name)) as c:
        out = {}
        for key in (
            "planar",
            "n_ref",
            "hdr_log_gamma",
            "hdr_beta",
            "hdr_log_shoulder",
            "hdr_lens_gain",
            "hdr_lens_bias",
            "hdr_t_ref",
            "hdr_space",
        ):
            if key in c.files:
                out[key] = T(c[key])
        return out


def archive(name, params, aff, poses, meta=None):
    extra = {}
    if meta:
        for key, val in meta.items():
            if val is not None:
                extra[key] = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
    np.savez(
        paths.out / (name + ".npz"),
        n=len(params),
        aff=aff.detach().cpu().numpy(),
        poses=poses.detach().cpu().numpy(),
        **{"p%d" % i: v.detach().cpu().numpy() for i, v in enumerate(params)},
        **extra,
    )
