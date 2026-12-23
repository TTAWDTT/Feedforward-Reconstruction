"""Color the supplemental scan surface from real raw X5 tracks. No synthesized textures."""

import time

import numpy as np
import torch
from torch.nn.functional import max_pool2d

from room_recon.sensor.build_scan_reference import MAIN, REF
from room_recon.sensor.camera_geometry import image, params, project_mei, rate
from room_recon.sensor.decode_capture import data, read
from room_recon.sensor.lidar_odometry import voxel
from room_recon.sensor.register_camera_poses import roompose


def lens(x, par):
    a = x[:, 0] / (x[:, 2] + par[0])
    b = x[:, 1] / (x[:, 2] + par[0])
    d, e, f, g, h, px, py, qx, qy, s1, s3, s2, s4 = par[11:24]
    r = a * a + b * b
    mult = 1 + r * (d + r * (e + r * (f + r * (g + r * h))))
    tx = px + r * qx
    ty = py + r * qy
    u = mult * a + (r + 2 * a * a) * tx + 2 * a * b * ty + r * (s1 + r * s2)
    v = mult * b + (r + 2 * b * b) * ty + 2 * a * b * tx + r * (s3 + r * s4)
    return torch.stack([u * par[1] / 5312 + par[3] / 5376, v * par[2] / 5312 + par[4] / 5376], 1)


def T(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


def paint(step=0.017, stem="painted", custom=None, balance=False):
    id = MAIN
    arr = np.load(REF / "surface.npy") if custom is None else custom
    if step > 0.011 and custom is None:
        ix = np.unique(voxel(arr[:, :3], step), return_index=True)[1]
        arr = arr[ix]
    print("points", arr.shape, flush=True)
    p = T(arr[:, :3])
    normals = T(arr[:, 4:7])
    N = len(p)
    scores = torch.zeros((N, 5), device="cuda")
    rgb = torch.zeros((N, 5, 3), device="cuda")
    if balance:
        source = torch.zeros((N, 5), device="cuda", dtype=torch.int16)
    start = time.time()
    # Every available camera position excluding near-duplicate stationary frames
    sequence = [0, 5] + list(range(8, 138, 2)) + [143]
    for j, i in enumerate(sequence):
        for k in range(2):
            pose = roompose(i, k)
            R = T(pose[:3, :3])
            c = T(pose[:3, 3])
            par = params(id, k).tolist()
            y = (p - c) @ R
            theta = torch.linalg.vector_norm(y, dim=1)
            good = (y[:, 2] > 0.26 * theta) & (theta > 0.55) & (theta < 7.3) & (y[:, 1] < 0.78 * theta)
            ix = good.nonzero().ravel()
            dist = theta[ix]
            ray = y[ix] / dist[:, None]
            uv = lens(ray, par)
            w = rate(id, i)[[2, 0, 1]] * [(-1) ** k, 1, (-1) ** k]
            rs = read(data(id) / "camera.json")["rs_ms"] * 0.001
            ray = ray + torch.linalg.cross(ray, T(w)[None].expand_as(ray)) * (uv[:, 1:2] - 0.5) * rs
            uv = lens(ray, par)
            # Range buffer near surface silhouette, followed by angular and distance weights
            n = 768
            pix = torch.clamp((uv * n).long(), 0, n - 1)
            index = pix[:, 1] * n + pix[:, 0]
            z = torch.full((n * n,), 99.0, device="cuda")
            z.scatter_reduce_(0, index, dist, reduce="amin")
            z = -max_pool2d(-z.reshape(1, 1, n, n), 5, stride=1, padding=2).ravel()
            dz = dist - z[index]
            r = ray[:, 2].clamp(0.05, 1)
            seen = (dz < 0.035 + 0.012 * dist) & (uv[:, 1] < 0.927)
            weight = r**1.25 / (0.65 + dist * 0.38) / (1.0 + np.linalg.norm(w) * 0.65)
            incidence = abs(((p[ix] - c) * normals[ix]).sum(1) / dist)
            weight *= 0.28 + 0.72 * incidence
            weight *= 1 - dz.clamp(0, 0.2) * 2
            lowest, slot = torch.min(scores[ix], dim=1)
            ok = seen & (weight > lowest)
            key = ix[ok]
            slot = slot[ok]
            xy = uv[ok]
            if len(key) == 0:
                continue
            im = image(id, i, k)[..., ::-1].copy()
            n = im.shape[0]
            sample = torch.as_tensor(im, device="cuda")
            px = (xy * n).long().clamp(0, n - 1)
            rgb[key, slot] = sample[px[:, 1], px[:, 0]].float()
            scores[key, slot] = weight[ok]
            if balance:
                source[key, slot] = j * 2 + k
            del sample
        if j % 10 == 0:
            print(i, round(time.time() - start, 2), "s", float((scores[:, 0] > 0).float().mean()), flush=True)
    if balance:
        # Estimate one log gain per view from mutually visible samples.
        # Ignore saturated and near-black pixels, keep mean log exposure unchanged.
        nframes = len(sequence) * 2
        y = rgb[::9].mean(2).cpu().numpy()
        seen = (scores[::9].cpu().numpy() > 0.06) & (y > 36) & (y < 227)
        src = source[::9].long().cpu().numpy()
        A = np.zeros((nframes, nframes))
        B = A.copy()
        for a in range(4):
            for b in range(a + 1, 5):
                valid = seen[:, a] & seen[:, b]
                i = src[valid, a]
                j = src[valid, b]
                err = np.clip(np.log(y[valid, b] / y[valid, a]), -0.55, 0.55)
                q = np.minimum(1, 0.24 / (1e-5 + abs(err)))
                np.add.at(A, (i, j), q)
                np.add.at(B, (i, j), q * err)
        W = A + A.T
        g = np.linalg.solve(np.diag(W.sum(1) + 1000) - W, (B - B.T).sum(1))
        gain = np.exp(np.clip(g, -0.33, 0.33)).astype("f")
        print("brightness gains", np.percentile(gain, [0, 10, 50, 90, 100]), flush=True)
        rgb *= T(gain)[source.long()][..., None]
        np.save(REF / (stem + "_gain.npy"), gain)
    # Weighted robust mean around colour medoid to suppress partial occlusion
    w = scores**2
    est = (w[:, :, None] * rgb).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-8)
    for i in range(3):
        q = w / (1 + ((rgb - est[:, None]) ** 2).sum(2) / 1900.0)
        est = (q[:, :, None] * rgb).sum(1) / q.sum(1, keepdim=True).clamp_min(1e-8)
    ok = scores.max(1).values.cpu().numpy() > 0.01
    c = est.cpu().numpy()
    np.savez(
        REF / (stem + ".npz"),
        xyz=arr[:, :3],
        color=np.clip(c, 0, 255).astype("u1"),
        valid=ok,
        score=scores.cpu().numpy(),
        intensity=arr[:, 3],
    )
    print("visible", ok.sum(), "of", len(ok))


if __name__ == "__main__":
    ray = np.array([[0.0, 0.0, 1.0], [0.6, 0, 0.8], [0, 0.8, 0.6]])
    a = lens(T(ray), params(MAIN, 1).tolist()).cpu().numpy()
    assert np.allclose(a, (project_mei(ray, params(MAIN, 1), 3840) + 0.5) / 3840, atol=1e-6)
    paint()
