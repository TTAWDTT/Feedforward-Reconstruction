import numpy as np
from scipy.spatial import cKDTree

from room_recon.runtime import paths
from room_recon.sensor.lidar_odometry import voxel
from room_recon.visualization.point_cloud_renderer import ply


def smooth():
    a = np.load(paths.out / "scanRGB.npz")
    s = np.load(paths.out / "surface.npy")[a["ok"]]
    x = s[:, :3]
    c = a["c"][a["ok"]]
    # Fit local models on an evenly spaced subset with all neighbouring returns.
    step = 0.012
    pick = np.unique(voxel(x, step), return_index=True)[1]
    query = x[pick]
    print("cells", len(query), flush=True)
    tree = cKDTree(x)
    pts = []
    for j in range(0, len(query), 22000):
        p = query[j : j + 22000]
        d, k = tree.query(p, k=80, workers=5)
        q = x[k]
        w = (np.minimum(s[k, 7], 5.0) ** 0.55).astype("f")

        def mean(m):
            return (m * w[:, :, None]).sum(1) / w.sum(1)[:, None]

        ctr = mean(q)
        delta = q - ctr[:, None]
        e, V = np.linalg.eigh(delta.transpose(0, 2, 1) @ (delta * w[:, :, None]))
        norm = V[:, :, 0]
        flat = e[:, 0] < 0.35 * e[:, 1]
        rod = e[:, 1] < 0.4 * e[:, 2]
        off = np.einsum("ijk,ik->ij", q - p[:, None], norm)
        med = np.median(off, 1)
        # Project near-planar neighborhoods and remove observations from unsupported layers.
        valid = (d[:, 24] < 0.046) & (d[:, -1] < 0.11) & (abs(med) < 0.025) & ((d[:, 7] < 0.023) | rod | flat)
        valid &= flat | rod | (d[:, 15] < 0.021)
        beta = np.where(flat, 1.0, 0.38)[:, None]
        pos = p + beta * norm * med[:, None]
        weight = np.exp(-((d / 0.024) ** 2) - (off / 0.025) ** 2) * w
        col = np.einsum("ij,ijk->ik", weight, c[k]) / weight.sum(1)[:, None]
        pts.append(np.c_[pos, col][valid].astype("f"))
        if j % 550000 == 0:
            print("surface", j, flush=True)
    v = np.vstack(pts)
    ply(paths.products / "HD_mls.ply", v[:, :3], v[:, 3:])
    print("retained", len(v), flush=True)


if __name__ == "__main__":
    smooth()
