"""Colour ablation. Use identical vertices, projection and visibility."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from room_recon.evaluation.heldout_photos import compare
from room_recon.visualization.point_cloud_renderer import loadply, ply


def detail(x, c):
    tree = cKDTree(x)
    out = c.copy()
    for i in range(0, len(x), 65000):
        ids = slice(i, i + 65000)
        d, idx = tree.query(x[ids], k=28, workers=4)
        luma = np.einsum("ijk,k->ij", c[idx], np.array([0.299, 0.587, 0.114], "f"))
        w = np.exp(-((d / 0.026) ** 2))
        y = np.einsum("ij,j->i", c[ids], np.array([0.299, 0.587, 0.114], "f"))
        delta = y - (w * luma).sum(1) / w.sum(1)
        shift = np.clip(np.sign(delta) * np.maximum(0.0, abs(delta) - 2) * 0.65, -12, 12)
        out[ids] = np.rint(np.clip(c[ids] + shift[:, None], 0, 255))
    return out


if __name__ == "__main__":
    root, folder, source, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    model = root / "clouds/E_expanded.ply"
    x, c = loadply(model)
    u, v = loadply(source)
    assert len(x) == len(u) and np.max(np.linalg.norm(u - x, axis=1)) < 0.09
    ply(out / "raw.ply", x, v)
    ply(out / "sharp.ply", x, detail(x, c))
    del x, c, u, v
    compare(
        root,
        folder,
        "dev",
        dict(E=model, raw=out / "raw.ply", sharp=out / "sharp.ply"),
        out / "colour_dev.json",
        out / "vis",
    )
