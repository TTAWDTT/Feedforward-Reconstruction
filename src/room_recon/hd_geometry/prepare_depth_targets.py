"""Project holdout-excluded LiDAR scan surface into all training views for depth supervision.

Uses surface.npy produced by prepare_scan_support.py, which already removes +/-0.24 s around
all 44 held-out timestamps. Filters out low-support and far outdoor returns (>7.8 m) so
glass-penetrating returns do not pull window Gaussians behind the room envelope.
"""

import sys

import numpy as np
import torch
from torch.nn.functional import max_pool2d

from room_recon.gaussian.cuda_rasterizer import T
from room_recon.hd_geometry.colorize_gaussian_seeds import mask
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read


def build_depth_targets(w=560, edge_clean=False):
    h = w * 3 // 4
    s = np.load(paths.out / "surface.npy")
    # Columns: xyz (0:3), normal (3:6), is_planar (6), support_count (7), d6 (8)
    reliable = s[:, 7] >= 2.0
    xyz = T(s[reliable, :3])
    views = read(paths.out / "views.json")
    n_base = len(views)
    for extra_name in ("newviews.json", "proviews.json"):
        extra_path = paths.out / extra_name
        if extra_path.is_file():
            views = views + read(extra_path)
    out_dir = paths.out / "depth_full"
    out_dir.mkdir(exist_ok=True)
    valid_fracs = []
    for j, r in enumerate(views):
        cam = T(r["cam"])
        R = cam[:3, :3]
        o = cam[:3, 3]
        fov = float(r.get("fov", 101.0))
        K = Kmat(w, h, fov)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        p = (xyz - o) @ R
        z = p[:, 2]
        u = p[:, 0] / z.clamp_min(1e-6) * fx + cx
        v = p[:, 1] / z.clamp_min(1e-6) * fy + cy
        good = (z > 0.35) & (z < 7.8) & (u >= 0) & (u < w - 0.5) & (v >= 0) & (v < h - 0.5)
        idx = good.nonzero().flatten()
        depth_map = torch.zeros((h, w), dtype=torch.float32, device="cuda")
        if len(idx):
            ui = torch.round(u[idx]).long().clamp(0, w - 1)
            vi = torch.round(v[idx]).long().clamp(0, h - 1)
            pix = vi * w + ui
            d = z[idx]
            zbuf = torch.full((h * w,), 90.0, device="cuda")
            zbuf.scatter_reduce_(0, pix, d, reduce="amin")
            near = -max_pool2d(-zbuf.view(1, 1, h, w), 5, stride=1, padding=2).view(-1)
            # Reject background points peeking through foreground silhouettes.
            fg = (zbuf < 80.0) & ((zbuf - near) < (0.045 + 0.008 * near))
            depth_map = torch.where(fg, zbuf, torch.zeros_like(zbuf)).view(h, w)
            if edge_clean:
                # Zero out 1-px sharp depth discontinuity boundaries so thin chair legs
                # and plant silhouettes are never blurred by coarse depth quantization.
                dm = depth_map.view(1, 1, h, w)
                valid_m = dm > 0
                z_max = max_pool2d(dm, 3, stride=1, padding=1)
                z_min = -max_pool2d(-torch.where(valid_m, dm, torch.full_like(dm, 90.0)), 3, stride=1, padding=1)
                edge = valid_m & ((z_max - z_min) > 0.14)
                depth_map = torch.where(edge.view(h, w), torch.zeros_like(depth_map), depth_map)
        if j < n_base:
            m = T(mask(j, w, h))
            depth_map = depth_map * (m > 0).float()
        elif "bottom_cut" in r and float(r["bottom_cut"]) < 0.999:
            cut_row = int(float(r["bottom_cut"]) * h)
            depth_map[cut_row:, :] = 0.0
        valid_fracs.append(float((depth_map > 0).float().mean()))
        np.save(out_dir / f"{j:03d}.npy", depth_map.half().cpu().numpy())
    print(
        f"depth_full built for {len(views)} views at {w}x{h} (edge_clean={edge_clean}), "
        f"mean coverage {np.mean(valid_fracs):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    edge_clean = "--edge-clean" in sys.argv[1:]
    build_depth_targets(edge_clean=edge_clean)
