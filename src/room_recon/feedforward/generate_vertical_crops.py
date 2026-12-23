"""Optional pitch extension. Only original X5 frames and B predictions are read.
The two new sets contain no new camera centres, laser measurements or measured poses.
All computations are in the network's first-camera frame until the final export.
"""

import sys

import cv2
import numpy as np

from room_recon.evaluation.depth_metrics import RUNS
from room_recon.feedforward.split_views import sheet, virtual
from room_recon.sensor.camera_geometry import global_shutter
from room_recon.sensor.decode_capture import CACHE, read, save

FOLD = {"up": -33, "down": 35, "safe": 35, "trim": 35}


def edge_row(n):
    # Lens-edge masks at 504x378. No content is reconstructed in the excluded area.
    if n == "v08":
        return 181
    if n in ("v106", "v01", "v05", "v37", "v93", "v101", "v03"):
        return 232
    return 266


def crop(tag):
    src = CACHE / "pool"
    dst = CACHE / ("vertical_" + tag)
    (dst / "rgb").mkdir(parents=True, exist_ok=True)
    inputs = read(src / "views.json")
    meta = read(RUNS / "b20/run.json")
    assert len(meta["ids"]) == 32 and meta["pose_file"] is None
    c = np.load(RUNS / "b20/result.npz")["camera_poses"].astype("d")
    views = []
    outputs = {}
    for ii, j in enumerate(meta["ids"]):
        v = inputs[j]
        orig = np.array(v["V"])
        # Roll from the X5 IMU only, through the same leveling method as the primary inputs.
        V = virtual(v["id"], v["i"], v["stream"], 0, FOLD[tag])
        T = c[ii].copy()
        T[:3, :3] = T[:3, :3] @ orig.T @ V
        assert np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5)
        image = global_shutter(v["id"], v["i"], v["stream"], v["width"], v["height"], v["hfov"], V)
        if tag == "safe":
            image[int(edge_row(v["name"]) * 840 / 378) :] = (104, 116, 124)
        if tag == "trim":
            from room_recon.feedforward.lens_edge_mask import exclude

            image[exclude(v["name"], 1120, 840)] = (104, 116, 124)
        out = dst / "rgb" / (v["name"] + ".png")
        assert cv2.imwrite(str(out), image)
        views.append(
            dict(
                v,
                V=V,
                n_laser=0,
                role="rgb",
                source_role=v["role"],
                occlusion_mask="lens_edge_mask.py" if tag == "trim" else None,
            )
        )
        outputs[v["name"]] = T
    save(dst / "views.json", views)
    save(dst / "predicted.json", outputs)
    sheet(dst)
    print("prepared", tag, len(views), flush=True)


def hints(dst):
    from room_recon.feedforward.tsdf_fusion import prep
    from room_recon.sensor.camera_geometry import perspective, raygrid

    r = np.load(RUNS / "b20/result.npz")
    K = r["K"]
    c = r["camera_poses"]
    z = r["depth_z"]
    weights = prep(z, r["non_ambiguous_mask"], r["conf"])
    grid = raygrid(504, 378, K) * z[..., None]
    cams = read(dst / "predicted.json")
    result = []
    for j, v in enumerate(read(dst / "views.json")):
        good = weights[j] > 0.26
        p = grid[j, 1::4, 1::4][good[1::4, 1::4]]
        q = p @ (c[j, :3, :3].T @ np.asarray(cams[v["name"]])[:3, :3])
        uv = perspective(q, K)
        ok = (uv[:, 0] > 1) & (uv[:, 0] < 502) & (uv[:, 1] > 1) & (uv[:, 1] < 376) & (q[:, 2] > 0.42)
        out = np.full((378, 504), np.inf, "f")
        x, y = np.round(uv[ok]).astype(int).T
        np.minimum.at(out, (y, x), q[ok, 2])
        out[~np.isfinite(out)] = 0
        result.append(out)
    return np.stack(result)


def infer(tags, conditioned=False):
    from room_recon.feedforward import mapanything_inference as forward

    model = forward.build_model()
    for tag in tags:
        dst = CACHE / ("vertical_" + tag)
        forward.POOL = dst
        name = ("hint_" if conditioned else "vertical_") + tag
        if (RUNS / name / "result.npz").exists():
            raise FileExistsError(RUNS / name)
        forward.infer(
            model,
            name,
            list(range(32)),
            504,
            "rgb",
            str(dst / "predicted.json"),
            predicted_hints=hints(dst) if conditioned else None,
        )
        rec = read(RUNS / name / "run.json")
        assert sum(q["depth_pixels"] for q in rec["views"]) == 0


def reconstruct(tag, tau=0.12, n=2, suffix="_surface"):
    from room_recon.feedforward import tsdf_fusion as volume

    dst = CACHE / ("vertical_" + tag)
    volume.POOL = dst
    views = read(dst / "views.json")
    pre = read(dst / "predicted.json")
    cam = np.stack([pre[v["name"]] for v in views])
    volume.fuse("vertical_" + tag, step=0.012, tau=tau, poses=cam, suffix=suffix, require=n)


if __name__ == "__main__":
    tasks = sys.argv[1:]
    use = ["trim"] if "maskonly" in tasks else (["up", "down"] if "legacy" in tasks else ["up", "trim"])
    if "crop" in tasks:
        for t in use:
            crop(t)
    if "infer" in tasks:
        infer(use)
    if "hint" in tasks:
        infer(use, True)
    if "fuse" in tasks:
        for t in use:
            reconstruct(t)
