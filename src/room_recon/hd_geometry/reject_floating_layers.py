import numpy as np
from scipy.spatial import cKDTree

from room_recon.runtime import paths
from room_recon.sensor.lidar_odometry import voxel
from room_recon.visualization.point_cloud_renderer import loadply, ply


def build():
    a = np.load(paths.out / "scanRGB.npz")
    s = np.load(paths.out / "surface.npy")[a["ok"]]
    x = s[:, :3]
    c = a["c"][a["ok"]]
    y, rgb = loadply(paths.products / "HD_840.ply")
    tree = cKDTree(x)
    ds, i = tree.query(y, workers=5)
    # Reject secondary layers behind and in front of the observed surface.
    normal_error = abs(np.einsum("ij,ij->i", y - x[i], s[i, 3:6]))
    valid = (normal_error < 0.010) & (ds > 0.019) & (ds < 0.076) & (s[i, 6] > 0.5)
    # No surface extrapolation through glass or poorly supported furniture.
    q = y[valid]
    r = rgb[valid]
    ix = np.unique(voxel(q, 0.012), return_index=True)[1]
    print("retained HD", len(ix), "scan", len(x), flush=True)
    ply(paths.products / "HD_detail.ply", np.vstack([x, q[ix]]), np.vstack([c, r[ix]]))


if __name__ == "__main__":
    build()
