"""Post-freeze audit of scan-to-cloud coverage at new timestamps.

Nearest-neighbour distances are directional. This is not a false-positive test.
The scanner trajectory locates the reference samples in the shared display frame.
No cloud or pose alignment is fitted here.
"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from room_recon.feedforward.holdout_split import MAIN, plan
from room_recon.sensor.build_scan_reference import axes
from room_recon.sensor.camera_geometry import central, segment
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.sensor.lidar_odometry import tr, voxel
from room_recon.visualization.point_cloud_renderer import loadply


def build(part, folder):
    inds = plan()[int(part == "test")]
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    A, origin = axes()
    f = tr(MAIN)
    xyz = []
    counts = []
    ts = []
    for i in inds:
        t = central(MAIN, i)
        a = segment(MAIN, t, 0.055)
        a = a[np.linalg.norm(a[:, :3], axis=1) > 0.57]
        ticks = np.rint((a[:, 4] - t) * 1000).astype(int)
        R, translations = f(t + 0.001 * np.arange(ticks.min(), ticks.max() + 1))
        k = ticks - ticks.min()
        p = (np.einsum("ijk,ik->ij", R[k], a[:, :3]) + translations[k]) @ A.T - origin
        keep = np.all((p > [-0.05, -0.06, -0.05]) & (p < [3.81, 8.69, 3.94]), axis=1)
        p = p[keep]
        counts.append(len(p))
        ts.append(t)
        xyz.append(p.astype("f"))
    points = np.vstack(xyz)
    source = np.repeat(np.array(inds, dtype="i2"), counts)
    # One actual sample per cell. A cell visited several times does not get extra votes.
    ix = np.unique(voxel(points, 0.03), return_index=True)[1]
    np.savez_compressed(folder / (part + ".npz"), xyz=points[ix], idx=source[ix])
    report = dict(
        recording=MAIN,
        part=part,
        selection="indices in frames.txt, starting at 0",
        indices=inds,
        times_s=ts,
        returns_in_room=counts,
        count=len(ix),
        window_halfwidth_s=0.055,
        voxel_m=0.03,
    )
    save(folder / (part + ".json"), report)
    print("wrote", part, len(ix), len(inds), flush=True)


def score(ref, x):
    tree = cKDTree(x)
    dist = tree.query(ref, k=1, workers=5)[0]
    return dist


def stats(dist):
    return dict(
        n=len(dist),
        within_05=float(np.mean(dist <= 0.05)),
        within_10=float(np.mean(dist <= 0.10)),
        within_20=float(np.mean(dist <= 0.20)),
        median_m=float(np.median(dist)),
        p90_m=float(np.quantile(dist, 0.90)),
    )


def tabulate(points, dist):
    z = points[:, 2]
    return {
        k: stats(dist[b])
        for k, b in [
            ("all", np.ones(len(z), bool)),
            ("floor", z < 0.1),
            ("middle", (z >= 0.1) & (z <= 3.65)),
            ("ceiling", z > 3.65),
        ]
    }


def bench(part, folder, root, extra=None, save_as=None):
    folder = Path(folder)
    root = Path(root)
    ref = np.load(folder / (part + ".npz"))
    xyz = ref["xyz"]
    indices = ref["idx"]
    meta = read(folder / (part + ".json"))
    assert (
        np.isfinite(xyz).all()
        and len(xyz) == meta["count"]
        and set(np.unique(indices)) == set(meta["indices"])
    )
    print("reference", part, len(xyz), flush=True)
    scale = read(root / "evidence/main.json")["results"]["test"]["C"]["post_scale"]
    # C rescales the visual point cloud about the original camera, not the room origin.
    cam = np.array(read(CACHE / "survey/lidar_poses.json")["v00"])[:3, 3]
    a, _ = loadply(root / "clouds/A_visual.ply")
    b, _ = loadply(root / "clouds/B_sparse.ply")
    poses = {"A": a, "B": b, "C": (a - cam) * scale + cam}
    del a, b
    if extra:
        poses.update({"E": loadply(extra)[0]})
    summaries = {}
    for k, cloud in poses.items():
        dist = score(xyz, cloud)
        summaries[k] = tabulate(xyz, dist)
        print(
            k,
            len(cloud),
            *[round(100 * v["within_10"], 3) for v in summaries[k].values()],
            "med",
            round(100 * summaries[k]["all"]["median_m"], 3),
            "90",
            round(100 * summaries[k]["all"]["p90_m"], 3),
            flush=True,
        )
    if save_as:
        save(save_as, dict(part=part, indices=meta["indices"], scale_C=scale, results=summaries))
    return summaries


def fixture():
    t = np.array([[0, 0, 0], [1, 2, 0], [2, 0, 1]], dtype=float)
    q = np.array([[0.04, 0, 0], [1, 2, 0.08], [1, 0, 1]], dtype=float)
    a = stats(score(t, q))
    assert abs(a["median_m"] - 0.08) < 1e-9 and a["within_05"] == 1 / 3 and a["within_10"] == 2 / 3
    print("nearest-neighbour fixture passed", flush=True)
