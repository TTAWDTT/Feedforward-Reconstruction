"""Additional survey for the room. Keep all products separate from A/B depth tests."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from room_recon.sensor.decode_capture import CACHE, data, lidar, read, save
from room_recon.sensor.lidar_odometry import traj, unit, voxel

MAIN = 105440
REF = CACHE / "survey"


def robust_plane(q, j, init, tol=0.045):
    a = q[abs(q[:, j] - init) < tol]
    for band in [0.045, 0.03, 0.02, 0.018]:
        c = a.mean(0)
        n = np.linalg.svd((a - c).T @ (a - c))[2][-1]
        n *= np.sign(n[j])
        a = a[abs((a - c) @ n) < band]
    return n, c, len(a), np.median(abs((a - c) @ n))


def room_axes():
    x = np.load(data(MAIN) / "localmap.npy")
    # Initial normals from occupancy peaks in this room, refined by robust plane fits
    A = Rotation.from_euler("z", 0.2023).as_matrix()
    q = x @ A.T
    left = robust_plane(q, 0, -2.0)
    right = robust_plane(q, 0, 1.75)
    floor = robust_plane(q, 2, -1.15)
    ceil = robust_plane(q, 2, 2.73)
    u = unit(floor[0] + ceil[0])
    y = unit(np.cross(u, left[0] + right[0]))
    A = np.stack([np.cross(y, u), y, u]) @ A
    q = x @ A.T
    bounds = []
    for j, values in enumerate([[-2, 1.75], [-2.12, 6.13], [-1.15, 2.73]]):
        row = []
        for v in values:
            p = q[abs(q[:, j] - v) < 0.055, j]
            mid = np.median(p)
            p = p[abs(p - mid) < 0.026]
            row.append([float(np.median(p)), len(p), float(np.median(abs(p - np.median(p))))])
        bounds.append(row)
    trans = np.array([q[0] for q in np.array(bounds)[:, 0]])
    dims = np.array(bounds)[:, 1, 0] - trans
    print("bounds", bounds, "span", dims, flush=True)
    save(REF / "frame.json", dict(A=A, origin=trans, planes=bounds, span=dims))
    return A, trans


def axes():
    r = read(REF / "frame.json")
    return np.array(r["A"]), np.array(r["origin"])


def gather():
    d = data(MAIN)
    A, ori = room_axes()
    f = traj(MAIN)
    a = lidar(MAIN)
    scans = np.load(d / "scans.npy")
    batches = []
    for group in range(0, len(scans), 20):
        ff = scans[group : group + 20]
        b = a[int(ff[0, 3]) : int(ff[-1, 3] + ff[-1, 4])]
        r = np.linalg.norm(b[:, :3], axis=1)
        b = b[(r > 0.57) & (r < 10) & (b[:, 5] < 16)]
        t = ff[0, 1]
        tm = np.rint((b[:, 4] - t) * 1000).astype(int)
        R, c = f(np.arange(tm.min(), tm.max() + 1) * 0.001 + t)
        idx = tm - tm.min()
        xyz = (np.einsum("ijk,ik->ij", R[idx], b[:, :3]) + c[idx]) @ A.T - ori
        good = np.all((xyz > [-0.05, -0.06, -0.05]) & (xyz < [3.81, 8.69, 3.94]), 1)
        xyz = xyz[good]
        b = b[good]
        # observed surface samples, at most one per 9 mm cell per 2 s
        ii = np.unique(voxel(xyz, 0.009), return_index=True)[1]
        batches.append(np.c_[xyz[ii], b[ii, 3:5]].astype("f"))
        if group % 200 == 0:
            print("accumulate", group, flush=True)
    c = np.vstack(batches)
    del batches
    print("return sample", c.shape, flush=True)
    np.save(REF / "hits.npy", c)


def static(step=0.011):
    x = np.load(REF / "hits.npy", mmap_mode="r")
    h = voxel(x[:, :3], step)
    k, ix, inv, n = np.unique(h, return_index=True, return_inverse=True, return_counts=True)
    v = np.column_stack([np.bincount(inv, weights=b) / n for b in x[:, :4].T]).astype("f")
    later = np.full(len(v), 0, np.float32)
    np.maximum.at(later, inv, x[:, 4])
    span = later - x[ix, 4]
    del h, k, ix, inv
    # Require spatial corroboration, with looser support at high surface detail
    print("voxels", len(v), np.percentile(n, [25, 50, 75, 90]), flush=True)
    tree = cKDTree(v[:, :3])
    out = []
    for j in range(0, len(v), 80000):
        y = v[j : j + 80000]
        ds, ii = tree.query(y[:, :3], k=15, workers=4)
        neighbours = v[ii, :3]
        valid = (ds[:, -1] < 0.063) & (((span[ii] > 0.75).sum(1) >= 2) | (n[ii].sum(1) >= 27))
        nb = neighbours[valid]
        idx = ii[valid]
        if not len(nb):
            continue
        c = nb.mean(1)
        delta = nb - c[:, None, :]
        eig, vec = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        normal = vec[:, :, 0]
        smooth = eig[:, 0] < 0.14 * eig[:, 1]
        points = y[valid, :3].copy()
        dd = np.einsum("ij,ij->i", c - points, normal)
        points[smooth] += (0.8 * dd[smooth])[:, None] * normal[smooth]
        out.append(np.c_[points, y[valid, 3], normal, smooth, n[idx[:, 0]]].astype("f"))
    m = np.vstack(out)
    np.save(REF / "surface.npy", m)
    print("static surface", m.shape, flush=True)


if __name__ == "__main__":
    REF.mkdir(exist_ok=True)
    if not (REF / "hits.npy").exists():
        gather()
    static()
