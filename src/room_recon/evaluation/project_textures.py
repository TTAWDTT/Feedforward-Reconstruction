"""Supplemental view-dependent texture experiment on the fixed E surface."""

import base64
import csv
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

from room_recon.evaluation.heldout_photos import RADIUS, F, H, W, render, structural
from room_recon.feedforward.tsdf_fusion import prep
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.point_cloud_renderer import loadply


def inputs(root):
    base = paths.cache
    run = base / "runs/b20"
    a = np.load(run / "result.npz")
    T = np.array(read(root / "evidence/placement.json")["b20"]["rigid"], "f")
    cams = T @ a["camera_poses"]
    z = a["depth_z"]
    valid = prep(z, a["non_ambiguous_mask"], a["conf"]) > 0
    depth = np.where(valid, np.rint(z * 1000), 0).astype("<u2")
    photos = []
    x, c = loadply(root / "clouds/E_expanded.ply")
    for j, row in enumerate(read(run / "run.json")["views"]):
        im = cv2.imread(str(base / "pool/rgb" / (row["name"] + ".png")))
        fixed, zz = render(x, c, cams[j], F, RADIUS)
        ok = (zz < 15).astype("f")
        diff = (fixed.astype("f") - cv2.resize(im[..., ::-1], (W, H), interpolation=cv2.INTER_AREA)).clip(
            -45, 45
        )

        def low(a):
            return cv2.GaussianBlur(a, (0, 0), 13.0)

        correction = low(diff * ok[:, :, None]) / np.maximum(low(ok)[:, :, None], 0.05)
        im = np.rint(im + 0.32 * cv2.resize(correction[..., ::-1], (1120, 840))).clip(0, 255).astype("u1")
        im = cv2.GaussianBlur(im, (5, 5), 0.85)
        photos.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])[1])
    return cams, depth, photos


def b64(b):
    return base64.b64encode(b).decode()


def pack(root, dest):
    cams, d, photos = inputs(root)
    soft = np.stack(
        [np.clip(cv2.distanceTransform((v > 0).astype("u1"), cv2.DIST_L2, 3) / 5.0, 0, 1) ** 2 for v in d]
    )
    raw = np.stack([d % 256, d // 256, np.rint(soft * 255)], -1).astype("u1")
    save(dest, dict(cams=cams, f=F, z=b64(zlib.compress(raw.tobytes(), 1)), images=[b64(p) for p in photos]))


def reproject(eye, forward, rays, z, base, cams, dep, photos):
    dist = np.linalg.norm(cams[:, :3, 3] - eye, axis=1)
    order = np.argsort(dist + 1.6 * (1 - cams[:, :3, 2] @ forward))[:6]
    p = rays * z[..., None] + eye
    weight = np.zeros((H, W), "f")
    rgb = np.zeros((H, W, 3), "f")
    for j in order:
        G = cams[j]
        q = (p - G[:3, 3]) @ G[:3, :3]
        uv = q[:, :, :2] * (F / np.maximum(q[:, :, 2:], 0.10)) + np.array([(W - 1) / 2, (H - 1) / 2], "f")
        xy = np.rint(uv).astype(int)
        u, v = xy.transpose(2, 0, 1)
        inside = (u > 2) & (v > 2) & (u < W - 3) & (v < H - 3) & (q[:, :, 2] > 0.15) & (z < 15.0)
        measure = dep[j, np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)] * 0.001
        delta = abs(measure - q[:, :, 2]) / (0.04 + 0.014 * q[:, :, 2].clip(0, 12))
        take = inside & (delta < 1.6)
        a = (1.0 - np.minimum(delta / 1.6, 1.0) ** 2) ** 2
        feather = np.clip(cv2.distanceTransform((dep[j] > 0).astype("u1"), cv2.DIST_L2, 3) / 5.0, 0, 1)
        a *= feather[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)] ** 2
        a *= np.clip(np.minimum.reduce([u, v, W - u, H - v]) / 25.0, 0, 1)
        a *= np.exp(-dist[j] * 1.9) * take
        image = cv2.remap(photos[j], (uv + 0.5) * (1120 / W) - 0.5, None, cv2.INTER_LINEAR)
        weight += a
        rgb += image * a[:, :, None]
    return rgb / np.maximum(0.00001, weight[:, :, None]), weight


def verify(root, out, part, *, images=False):
    cams, dep, photos = inputs(root)
    photos = [cv2.imdecode(p, 1)[..., ::-1].copy() for p in photos]
    base = (paths.cache) / "holdout"
    q = read(base / (part + "_camera.json"))
    refs = np.load(base / (part + "_ref.npz"))["rgb"]
    x, c = loadply(root / "clouds/E_expanded.ply")
    r, s = np.meshgrid((np.arange(W) - (W - 1) / 2) / F, (np.arange(H) - (H - 1) / 2) / F)
    rays = np.stack([r, s, np.ones_like(r)], -1).astype("f")
    rows = []
    out.mkdir(exist_ok=True, parents=True)
    for j, (meta, ref) in enumerate(zip(q, refs)):
        T = np.array(meta["pose"], "f")
        base, z = render(x, c, T, F, RADIUS)
        col, wt = reproject(T[:3, 3], T[:3, 2], rays @ T[:3, :3].T, z, base, cams, dep, photos)
        key = "%03d_%d" % (meta["index"], meta["stream"])
        mask = z < 1e5
        interior = (
            cv2.erode(
                mask.astype("u1"), np.ones((11, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            > 0
        )
        for name, beta in [("fixed", 0), ("projected", 0.82)]:
            alpha = (beta * wt / (wt + 0.06))[:, :, None]
            img = np.rint((1 - alpha) * base + alpha * col).clip(0, 255).astype("u1")
            rows.append(
                dict(
                    view=key,
                    mode=name,
                    mae=float(np.abs(img.astype("f") - ref).mean(-1)[mask].mean()),
                    ssim=float(structural(img, ref)[interior].mean()),
                    alpha=float(alpha.mean()),
                )
            )
            if images:
                cv2.imwrite(str(out / (key + name + ".jpg")), img[..., ::-1])
    with (out / ("projection_" + part + ".csv")).open("w", newline="", encoding="utf-8-sig") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = {
        mode: {
            m: float(np.mean([row[m] for row in rows if row["mode"] == mode]))
            for m in ("mae", "ssim", "alpha")
        }
        for mode in ("fixed", "projected")
    }
    print(part, values, flush=True)
    save(
        out / ("projection_" + part + ".json"),
        dict(images=len(refs), part=part, mask="E-only", results=values),
    )


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    if sys.argv[3] == "pack":
        pack(root, out)
    else:
        assert sys.argv[3] in ["dev", "test"]
        verify(root, out, sys.argv[3], images="--images" in sys.argv)
