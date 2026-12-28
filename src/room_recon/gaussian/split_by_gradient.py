import sys

import numpy as np
import torch

from room_recon.gaussian.checkpoints import archive, load, load_meta
from room_recon.gaussian.cuda_rasterizer import Rquat, T
from room_recon.runtime import paths

PER_GAUSSIAN_META = {"planar", "n_ref"}


def split(src, dst, add):
    params, aff, poses = load(src)
    meta = load_meta(src)
    g = T(np.load(paths.out / (src + "_grad.npy")))
    wt = g[:, 0] / (g[:, 1] + 8.0) ** 0.63
    keep = (params[3].sigmoid() > 0.04) & torch.isfinite(wt)
    w = params[1].exp()
    score = wt * keep * (w.max(-1).values > 0.004)
    take = torch.topk(score, min(add, int((score > 0).sum()))).indices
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
    out_meta = {}
    for key, val in meta.items():
        if key in PER_GAUSSIAN_META:
            out_meta[key] = torch.cat([val[keep], val[take], val[take]], 0)
        else:
            out_meta[key] = val
    print("prune and split", len(w), "to", len(out[0]), flush=True)
    archive(dst, out, aff, poses, meta=out_meta or None)


if __name__ == "__main__":
    split(sys.argv[1], sys.argv[2], int(sys.argv[3]))
