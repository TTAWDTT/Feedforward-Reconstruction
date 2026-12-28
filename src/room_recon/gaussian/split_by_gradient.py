import sys

import numpy as np
import torch

from room_recon.gaussian.checkpoints import archive, load, load_meta
from room_recon.gaussian.cuda_rasterizer import Rquat, T
from room_recon.runtime import paths

PER_GAUSSIAN_META = {"planar", "n_ref"}


MAX_ABSGS_GAUSSIANS = 1_600_000


def split(src, dst, add, mode="default"):
    params, aff, poses = load(src)
    meta = load_meta(src)
    g = T(np.load(paths.out / (src + "_grad.npy")))
    w = params[1].exp()
    if mode == "absgs":
        wt = (g[:, 0] / (g[:, 1] + 6.0) ** 0.58) * (
            0.4 + 0.6 * (w.max(-1).values / 0.02).clamp(0.2, 2.5)
        )
        keep = (params[3].sigmoid() > 0.035) & torch.isfinite(wt)
        score = wt * keep * (w.max(-1).values > 0.0035)
        n_keep = int(keep.sum())
        max_add = max(0, MAX_ABSGS_GAUSSIANS - n_keep)
        n_take = min(add, max_add, int((score > 0).sum()))
    else:
        wt = g[:, 0] / (g[:, 1] + 8.0) ** 0.63
        keep = (params[3].sigmoid() > 0.04) & torch.isfinite(wt)
        score = wt * keep * (w.max(-1).values > 0.004)
        n_take = min(add, int((score > 0).sum()))
    if n_take > 0:
        take = torch.topk(score, n_take).indices
        keep[take] = False
        p = Rquat(params[2][take])
        s = w[take]
        k = s.argmax(1)
        shift = (p * s[:, None, :])[torch.arange(len(k)), :, k] * 0.57
        params[1][take, k] -= 0.39
        params[1][take] -= 0.09
        out = [torch.cat([a[keep], a[take], a[take]], 0) for a in params]
        out[0][-len(k) :] += shift
        out[0][-2 * len(k) : -len(k)] -= shift
    else:
        take = torch.empty(0, dtype=torch.long, device=w.device)
        out = [a[keep] for a in params]
    out_meta = {}
    for key, val in meta.items():
        if key in PER_GAUSSIAN_META:
            if len(take) > 0:
                out_meta[key] = torch.cat([val[keep], val[take], val[take]], 0)
            else:
                out_meta[key] = val[keep]
        else:
            out_meta[key] = val
    print(f"prune and split ({mode})", len(w), "to", len(out[0]), flush=True)
    archive(dst, out, aff, poses, meta=out_meta or None)


if __name__ == "__main__":
    mode = sys.argv[4] if len(sys.argv) > 4 else "default"
    split(sys.argv[1], sys.argv[2], int(sys.argv[3]), mode=mode)
