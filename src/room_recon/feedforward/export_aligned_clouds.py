"""Export without rescaling. Rigid placement only for presentation, using camera 0.
Use the compact stored transform (or derive it in the full pipeline).
"""

from pathlib import Path

import numpy as np

from room_recon.evaluation.depth_metrics import RUNS
from room_recon.evaluation.measure_dimensions import measure
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.visualization.point_cloud_renderer import loadply, ply


def anchor(name, idx=0):
    d = RUNS / name
    r = read(d / "run.json")
    p = np.array(read(CACHE / "survey/lidar_poses.json")[r["views"][idx]["name"]])
    cam = np.load(d / "result.npz")["camera_poses"][idx]
    return p @ np.linalg.inv(cam)


def clouds(dest, poses=None, scan=True):
    dest = Path(dest)
    clouds = dest / "clouds"
    evi = dest / "evidence"
    for f in [clouds, evi]:
        f.mkdir(exist_ok=True, parents=True)
    placements = {}
    measured = {}
    for name, label in [("a20", "A_visual"), ("b20", "B_sparse")]:
        d = RUNS / name
        T = anchor(name) if not poses else np.array(read(poses)[name]["rigid"])
        assert abs(np.linalg.det(T[:3, :3]) - 1) < 1e-5
        x, c = loadply(d / "cloud_fine.ply")
        B = T.astype("f")
        # Fixed multiply / accumulate order also on OpenBLAS builds.
        x = np.einsum("ij,kj->ik", x, B[:3, :3], optimize=False) + B[:3, 3]
        places = read(d / "filter_fine.json")
        placements[name] = dict(rigid=T, vertices=len(x), filter=places, anchor="v00", scale=1.0)
        ply(clouds / (label + ".ply"), x, c)
        measured[label] = measure(x)
        print(label, len(x), measured[label]["spans_m"])
    if scan:
        r = np.load(CACHE / "survey/all_colors.npz")
        ok = r["valid"]
        x = r["xyz"][ok]
        c = r["color"][ok]
        ply(clouds / "R_scan.ply", x, c)
        measured["R_scan"] = measure(x)
        placements["R_scan"] = dict(
            vertices=len(x), source="All-scan registration with X5 colouring, auxiliary only"
        )
        print("R_scan", len(x), measured["R_scan"]["spans_m"])
    save(evi / "placement.json", placements)
    save(evi / "dimensions.json", measured)
