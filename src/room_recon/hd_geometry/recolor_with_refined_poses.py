import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

from room_recon.gaussian.checkpoints import load
from room_recon.gaussian.cuda_rasterizer import Rquat, T
from room_recon.hd_geometry.colorize_gaussian_seeds import paint
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read
from room_recon.visualization.point_cloud_renderer import loadply, ply


def color(base):
    _, aff, poses = load(base)
    del _
    v = read(paths.out / "views.json")
    for j, r in enumerate(v):
        rot = Rquat(torch.cat([T([1]), poses[j, :3] * 0.5])[None])[0]
        cam = np.array(r["cam"])
        cam[:3, :3] = cam[:3, :3] @ rot.cpu().numpy()
        cam[:3, 3] += poses[j, 3:].cpu().numpy()
        r["cam"] = cam
    s = np.load(paths.out / "surface.npy")
    col, ok = paint(s, v, False, aff)
    print("painted", ok.sum(), flush=True)
    np.savez(paths.out / "scanRGB.npz", c=col.astype("u1"), ok=ok)


def hybrid():
    a = np.load(paths.out / "scanRGB.npz")
    s = np.load(paths.out / "surface.npy")
    x = s[a["ok"], :3]
    c = a["c"][a["ok"]]
    y, rgb = loadply(paths.products / "HD_840.ply")
    ds = cKDTree(x).query(y, workers=4)[0]
    # fill only close to observed geometry and outside saturated scan cells
    keep = (ds > 0.019) & (ds < 0.068)
    print("added", keep.sum(), flush=True)
    ply(paths.products / "HD_fused.ply", np.vstack([x, y[keep]]), np.vstack([c, rgb[keep]]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        color(sys.argv[1])
    hybrid()
