"""Supplementary point cloud with explicit vertex lineage. No primary metric uses it.
A laser vertex remains exactly at its measured/smoothed coordinate. Extra surfaces
come only from observed depth zero-crossings of the supplementary pose runs.
"""

import numpy as np
from scipy.spatial import cKDTree

from room_recon.evaluation.depth_metrics import RUNS
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import CACHE, save
from room_recon.visualization.point_cloud_renderer import loadply, ply

ROOT = paths.base


def clean_color(x, c):
    # Spatially local bilateral colour smoothing across the surveyed samples.
    tree = cKDTree(x)
    res = []
    for i in range(0, len(x), 60000):
        d, ids = tree.query(x[i : i + 60000], k=22, workers=5)
        y = c[ids].astype("f")
        median = np.median(y, axis=1, keepdims=True)
        residual = np.sum((y - median) ** 2, axis=-1)
        weights = (1 / (1 + (d / 0.025) ** 2) / (1 + residual / 2300)).astype("f")
        mean = np.einsum("ij,ijk->ik", weights, y) / weights.sum(1, keepdims=True)
        # Preserve some high frequency texture outside large plain surfaces.
        q = np.minimum(0.45, 0.18 + np.sqrt(np.median(residual, axis=1, keepdims=True)) * 0.005)
        res.append(np.rint(mean * (1 - q) + q * y[:, 0]).astype("u1"))
    col = np.vstack(res)
    return col


def augment(out):
    x, c = loadply(out / "clouds/R_scan.ply")
    print("R", len(x), flush=True)
    # Include only observed floor and window aperture.
    sources = [dict(start=0, stop=len(x), source="R_scan")]
    arr = np.load(CACHE / "survey/surface.npy", mmap_mode="r")
    valid = np.load(CACHE / "survey/all_colors.npz")["valid"]
    assert np.array_equal(arr[valid, :3], x)
    surface = [arr[valid, :7].copy()]
    ground = np.median(x[abs(x[:, 2]) < 0.027, 2])
    for name in ("rear", "front", "d20"):
        p, rgb = loadply(RUNS / name / "cloud_survey.ply")
        a, b, z = p.T
        keep = (a > 0) & (a < 3.75) & (b > 0) & (b < 9.15)
        floor = (z > -0.070) & (z < 0.070) & (b < 8.4)
        window = (a > 0.63) & (a < 3.58) & (b > 8.45) & (z > 0.60) & (z < 3.28)
        if name == "front":
            window[:] = False
        if name == "rear":
            window[:] = False
        keep &= floor | window
        # Regularize only observed floor samples to the modal scan floor.
        p[floor, 2] = ground
        if name == "rear":
            keep &= b > 5.1
        if name == "front":
            keep &= b < 5.7
        good = np.where(keep)[0]
        tree = cKDTree(x)
        # Reject surfaces already well observed by the scan; floors use a planar overlap test.
        dist, idx = tree.query(p[good], k=1, workers=5)
        keep[good] &= (dist > 0.011) & (
            ~floor[good] | (np.linalg.norm(x[idx, :2] - p[good, :2], axis=1) > 0.008)
        )
        del tree
        q = np.where(keep)[0]
        ds = cKDTree(p[q]).query(p[q], k=[6], workers=5)[0][:, 0]
        q = q[ds < 0.037]
        print(name, "add", len(q), flush=True)
        sources.append(
            dict(
                start=len(x),
                stop=len(x) + len(q),
                source=name,
                floor=int(floor[q].sum()),
                window=int(window[q].sum()),
            )
        )
        surface.append(np.column_stack((p[q], np.zeros((len(q), 2), "f"), window[q], floor[q])).astype("f"))
        x = np.vstack((x, p[q]))
        c = np.vstack((c, rgb[q]))
    from room_recon.feedforward.colorize_scan import paint

    paint(stem="balanced", custom=np.vstack(surface), balance=True)
    r = np.load(CACHE / "survey/balanced.npz")
    valid = r["valid"]
    c[valid] = r["color"][valid]
    c = clean_color(x, c)
    ply(out / "clouds/H_showcase.ply", x, c)
    save(
        out / "evidence/showcase.json",
        dict(
            vertices=len(x),
            slices=sources,
            floor_prior_m=float(ground),
            recoloured=int(valid.sum()),
            smoothing="22-neighbour bilateral",
            reprojected_cameras=136,
        ),
    )


if __name__ == "__main__":
    augment(ROOT)
