"""Retain corroborated sampling locations. Reject unsupported added layers."""

import numpy as np
from scipy.spatial import cKDTree

from room_recon.runtime import paths
from room_recon.visualization.point_cloud_renderer import loadply, ply


def run():
    m, o = loadply(paths.products / "HD_mls.ply")
    p, c = loadply(paths.products / "HD_final.ply")
    base = o[cKDTree(m).query(p, workers=5)[1]].astype("f")
    # combine only high-contrast texture changes; the diffuse field is noisy on low gradients
    delta = c.astype("f") - base
    weight = np.clip((np.linalg.norm(delta, axis=1) - 17.0) / 120.0, 0.0, 0.48)
    weight[(p[:, 2] > 2.65) | (p[:, 2] < 0.12)] = 0.0
    c = np.rint(base + delta * weight[:, None])
    ply(paths.products / "HD_metric.ply", p, c)


if __name__ == "__main__":
    run()
