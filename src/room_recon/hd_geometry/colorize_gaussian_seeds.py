import cv2
import numpy as np
import torch
from torch.nn.functional import max_pool2d

from room_recon.gaussian.cuda_rasterizer import T
from room_recon.hd_geometry.prepare_scan_support import img
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read
from room_recon.sensor.lidar_odometry import voxel


def mask(i, w, h):
    row = read(paths.out / "views.json")[i]
    a, b = row["key"].split("/")
    if a == "vertical_trim":
        from room_recon.feedforward.lens_edge_mask import exclude

        return (~exclude(b, w, h, 6)).astype("f")
    cut = {
        89: 0.70,
        97: 0.77,
        108: 0.64,
        113: 0.69,
        114: 0.68,
        115: 0.73,
        116: 0.74,
        118: 0.76,
        119: 0.73,
        123: 0.80,
        127: 0.65,
        128: 0.68,
        129: 0.8,
        130: 0.62,
        131: 0.69,
        132: 0.74,
        133: 0.70,
        141: 0.64,
        142: 0.82,
        147: 0.75,
        148: 0.75,
        151: 0.76,
        152: 0.78,
        155: 0.71,
        158: 0.76,
        159: 0.75,
        163: 0.7,
    }
    a = np.ones((h, w), "f")
    a[int(cut.get(i, 0.93 if i < 174 else 0.99) * h) :] = 0
    return a


def seeds(s):
    x = s[:, :3]
    a = (
        (x[:, 0] > 0.12)
        & (x[:, 0] < 3.66)
        & (x[:, 1] > 0.15)
        & (x[:, 1] < 8.15)
        & (x[:, 2] > 0.066)
        & (x[:, 2] < 2.5)
    )
    ii = []
    for sel, step in [(a, 0.021), (~a, 0.038)]:
        ids = np.where(sel)[0]
        ix = np.unique(voxel(x[ids], step), return_index=True)[1]
        ii.append(ids[ix])
    ids = np.concatenate(ii)
    return ids


def paint(s, views, depth=False, aff=None):
    xyz = T(s[:, :3])
    norm = T(s[:, 3:6])
    n = len(s)
    total = torch.zeros((n, 4), device="cuda")
    best = torch.zeros((n, 4), device="cuda")
    if depth:
        (paths.out / "depth").mkdir(exist_ok=True)
    for j, r in enumerate(views):
        cam = T(r["cam"])
        R = cam[:3, :3]
        o = cam[:3, 3]
        p = (xyz - o) @ R
        z = p[:, 2]
        good = (z > 0.32) & (p[:, 0].abs() < 1.212 * z) & (p[:, 1].abs() < 0.905 * z)
        idx = good.nonzero().flatten()
        if not len(idx):
            continue
        size = 840 if depth else (1120 if aff is not None else 560)
        pix = (((p[idx, :2] / z[idx, None]) * 0.4121682 + T([0.5, 0.375])) * size).long()
        ids = pix[:, 0] + size * pix[:, 1]
        d = z[idx]
        m = torch.full((size * size * 3 // 4,), 90.0, device="cuda")
        m.scatter_reduce_(0, ids, d, reduce="amin")

        def minp(a, k):
            return -max_pool2d(-a.view(1, 1, size * 3 // 4, size), k, stride=1, padding=k // 2).view(-1)

        near = minp(m, 5)
        if depth:
            zz = torch.where(m < 80, m, near)
            np.save(
                paths.out / "depth" / ("%03d.npy" % j),
                torch.where(zz < 80, zz, 0).view(size * 3 // 4, size).half().cpu().numpy(),
            )
        residual = d - near[ids]
        v = mask(j, size, size * 3 // 4)
        valid = (residual < 0.055 + 0.008 * d) & (T(v).ravel()[ids] > 0)
        idx = idx[valid]
        pix = pix[valid]
        d = d[valid]
        inc = abs(((xyz[idx] - o) * norm[idx]).sum(1)) / torch.linalg.vector_norm(xyz[idx] - o, dim=1)
        score = (0.25 + 0.75 * inc) / (1 + 0.25 * d) ** 2 / (1 + r["gyro"] * 0.8)
        score *= 1 / (1 + ((pix[:, 0] / size - 0.5) ** 2 + (pix[:, 1] / size - 0.375) ** 2) * 2.0)
        score *= 1 / (1 + (residual[valid] / 0.04) ** 2)
        col = T(
            cv2.resize(img(r["key"]), (size, size * 3 // 4), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        )[pix[:, 1], pix[:, 0]]
        if aff is not None:
            col = ((col - aff[j, 3:] * 255) * (-aff[j, :3]).exp()).clamp(0, 255)
        w = score**2.2
        total[idx] += torch.cat([col * w[:, None], w[:, None]], 1)
        better = score > best[idx, 3]
        best[idx[better]] = torch.cat([col[better], score[better, None]], 1)
        if j % 40 == 0:
            print("paint", j, n, flush=True)
    rgb = total[:, :3] / total[:, 3:4].clamp_min(0.000001)
    return (0.67 * rgb + 0.33 * best[:, :3]).cpu().numpy(), (best[:, 3] > 0).cpu().numpy()


def run():
    s = np.load(paths.out / "surface.npy")
    ids = seeds(s)
    np.save(paths.out / "ids.npy", ids)
    v = read(paths.out / "views.json")
    c, ok = paint(s[ids], v, True)
    print("seeds", len(ids), ok.mean())
    np.savez(paths.out / "seed.npz", geo=s[ids[ok]], rgb=c[ok], indices=ids[ok])


if __name__ == "__main__":
    run()
