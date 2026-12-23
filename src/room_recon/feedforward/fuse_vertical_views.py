"""Fuse the 96 perspective predictions for a supplemental reconstruction.
Only the primary 32-view model run has any measured-depth input. The pose
priors used for the rotated crops are predictions, never scanner trajectories.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from room_recon.evaluation.depth_metrics import RUNS
from room_recon.feedforward import tsdf_fusion as volume
from room_recon.sensor.camera_geometry import perspective, raygrid
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.visualization.point_cloud_renderer import ply


def global_scales(cam0, orig, cam, z, wt, K):
    """Estimate a multiplicative scale from overlapping rays of a single optical centre.
    No depth or pose from a second sensor is used here. Reject depth discontinuities.
    """
    ray = raygrid(504, 378, K)[::2, ::2]
    raw = []
    for j, p in enumerate(cam):
        # Keep the order of the float32 sums stable across different BLAS
        # implementations. A single rounded ratio can shift the TSDF origin.
        rot = np.einsum("ij,ik->jk", cam0[j, :3, :3], p[:3, :3], optimize=False)
        x = np.einsum("hwk,kp->hwp", ray, rot, optimize=False)
        u, v = perspective(x, K).round().astype(int).transpose(2, 0, 1)
        ok = (x[..., 2] > 0.15) & (u > 4) & (u < 499) & (v > 4) & (v < 373)
        a = orig[j, ::2, ::2][ok] * x[..., 2][ok]
        b = z[j, v[ok], u[ok]]
        keep = (a > 0.55) & (b > 0.55) & (wt[j, v[ok], u[ok]] > 0)
        assert np.sum(keep) > 500
        raw.append(float(np.median(a[keep] / b[keep])))
    med = np.median(raw)
    return np.clip(0.6 * med + 0.4 * np.array(raw), med - 0.016, med + 0.016).astype("f")


def bundle(balanced=True, hinted=False, masked=False):
    ds = []
    cams = []
    ws = []
    sharp = []
    rgb = []
    k0 = None
    names = []
    for name in ("b20", "vertical_up", "vertical_trim" if masked else "vertical_down"):
        group = RUNS / (name.replace("vertical_", "hint_") if hinted else name)
        src = CACHE / ("pool" if name == "b20" else name)
        run = read(group / "run.json")
        views = read(src / "views.json")
        data = np.load(group / "result.npz")
        K = data["K"]
        if k0 is None:
            k0 = K
        assert np.array_equal(k0, K)
        keys = [v["name"] for v in run["views"]]
        if name == "b20":
            ps = data["camera_poses"]
            names = keys
        else:
            assert keys == names and sum(v["depth_pixels"] for v in run["views"]) == 0
            pred = read(src / "predicted.json")
            ps = np.stack([pred[n] for n in keys]).astype("f")
        z = data["depth_z"]
        w = volume.prep(z, data["non_ambiguous_mask"], data["conf"])
        if name == "vertical_trim":
            from room_recon.feedforward.lens_edge_mask import exclude

            for j, v in enumerate(views):
                w[j][exclude(v["name"], 504, 378, 4)] = 0
            w[z < 0.70] = 0
        if balanced and name != "b20":
            sc = global_scales(cams[0], ds[0], ps, z, w, K)
            print(name, "predicted overlap", np.percentile(sc, [0, 50, 100]), flush=True)
            z *= sc[:, None, None]
            w *= 0.55
        if name == "vertical_down":
            # The lower lens edge can see the operator's hands and rig.
            w[z < 0.70] = 0
            w[:, 300:] = 0
            for j, n in enumerate(keys):
                if n in ["v08", "v106"]:
                    w[j, 222:] = 0
        for key, i in zip(keys, run["ids"]):
            v = views[i]
            assert v["name"] == key
            path = src / "rgb" / (key + ".png")
            rgb.append(cv2.imread(str(path))[..., ::-1].copy())
            sharp.append(1 / (1 + v["gyro_rad_s"] * 0.45))
        ds.append(z)
        cams.append(ps)
        ws.append(w)
    return np.vstack(ds), np.vstack(ws), np.vstack(cams), k0, np.stack(rgb), np.array(sharp, "f")


def fuse(out, pose, params=(0.012, 0.14, 2), style="joint", balanced=True, hinted=False, masked=False):
    t = time.time()
    step, tau, n = params
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z, wt, cam, K, images, sharp = bundle(balanced, hinted, masked)
    org, end = volume.box(z, wt, cam, K)
    dims = np.ceil((end - org) / step).astype(int)
    print("joint", dims, len(z), flush=True)
    assert np.prod(dims) < 350000000
    vol = volume.integrate(dims, org, step, z, wt, cam, K, tau, n)
    print("integrated", round(time.time() - t, 2), flush=True)
    x = volume.crossings(vol, org, step).astype("f")
    del vol
    print("samples", len(x), flush=True)
    c, count = volume.retexture(x, z, wt, cam, K, images, tau, sharp)
    good = count >= n
    x = x[good]
    c = c[good]
    T = np.array(pose, dtype="f")
    y = np.einsum("ij,kj->ik", x, T[:3, :3], optimize=False) + T[:3, 3]
    ply(out / (style + ".ply"), y, c)
    save(
        out / (style + ".json"),
        dict(
            name=style,
            step_m=step,
            truncation_m=tau,
            min_observations=n,
            vertices=len(x),
            grid=dims,
            grid_origin=org,
            views={"b20": 32, "vertical_up": 32, "vertical_down": 32},
            model_frame_to_exported_frame=T,
            extra_lidar_inputs=0,
            extra_camera_centres=0,
            masked=masked,
        ),
    )
    print("saved", len(x), round(time.time() - t, 2), flush=True)


if __name__ == "__main__":
    out, root, style = sys.argv[1:4]
    T = read(Path(root) / "evidence/placement.json")["b20"]["rigid"]
    fuse(
        out,
        T,
        style=style,
        hinted="--hint" in sys.argv,
        masked="--masked" in sys.argv,
        params=(0.010 if "--fine" in sys.argv else 0.012, 0.14, 2),
    )
