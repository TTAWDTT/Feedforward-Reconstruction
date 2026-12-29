"""Re-render a standard Gaussian PLY (SH degree 1, 2 or 3). Fixed model, no checkpoint needed."""

import numpy as np
import torch
from plyfile import PlyData

from room_recon.evaluation.heldout_photos import structural
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read


def decode(path):
    a = PlyData.read(str(path))["vertex"]
    names = set(a.data.dtype.names)

    def col(group):
        return np.stack([a[key] for key in group], 1)

    dc = 0.5 + 0.28209479177387814 * col(["f_dc_" + str(j) for j in range(3)])
    n_rest = sum(1 for key in names if key.startswith("f_rest_"))
    assert n_rest in (9, 24, 45), f"Unsupported f_rest count: {n_rest}"
    k = n_rest // 3
    raw = col(["f_rest_" + str(j) for j in range(n_rest)]).reshape(-1, 3, k)
    d1 = raw[:, :, [2, 0, 1]] * np.array([-0.48860251190292, -0.48860251190292, 0.48860251190292])
    sh = d1 if k == 3 else np.concatenate([d1, raw[:, :, 3:]], axis=2)
    alpha = 1 / (1 + np.exp(-a["opacity"])) / 0.995
    return [
        T(z)
        for z in [
            col("xyz"),
            col(["scale_" + str(j) for j in range(3)]),
            col(["rot_" + str(j) for j in range(4)]),
            np.log(alpha / (1.0 - alpha)),
            dc,
            sh,
        ]
    ]


def verify(expected):
    params = decode(paths.products / "Room_GS.ply")
    cams = read(paths.holdout / "test_camera.json")
    refs = np.load(paths.holdout / "test_ref.npz")["rgb"]
    assert len(cams) == len(refs) == 58
    from room_recon.evaluation.heldout_photos import F as focal

    s = []
    for j, (row, im) in enumerate(zip(cams, refs)):
        rgb = splat(params, T(row["pose"]), 504, 378, focal)[0][:, :, :3]
        est = torch.clamp(rgb * 255 + 0.5, 0, 255).byte().cpu().numpy()
        s.append(float(structural(est, im).mean()))
    print("PLY replay full frame mean SSIM", float(np.mean(s)), flush=True)
    assert abs(np.mean(s) - expected) < 0.0002
