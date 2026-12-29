"""Fixed off-trajectory stress-test views and Baseline-vs-GeoLock visual comparisons."""

import math
import subprocess as sp
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from room_recon.gaussian import hdr_model
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.runtime import paths
from room_recon.visualization.camera_paths import camera, image, shots, unit
from room_recon.visualization.render_tour import FPS, H, L, W, _video_encoder_args, pose, sequence

# Six deliberately off-trajectory camera poses (low under-desk, oblique white wall,
# high ceiling corner, oblique glass window, behind-shelf sofa, far corner wide sweep).
OFF_TRAJ_SHOTS = [
    ("under_desk_low", [0.42, 2.15, 0.58], [2.05, 3.65, 0.52], 96),
    ("white_wall_oblique", [0.35, 5.20, 1.85], [3.10, 2.30, 1.35], 90),
    ("high_corner_wide", [3.35, 0.65, 2.22], [1.40, 4.90, 0.95], 94),
    ("window_glass_oblique", [0.45, 3.40, 1.55], [3.35, 5.20, 1.25], 92),
    ("sofa_shelf_side", [3.25, 6.95, 1.32], [1.05, 5.10, 0.92], 92),
    ("far_low_chair_legs", [2.95, 2.25, 0.64], [1.20, 4.40, 0.58], 96),
]


def _load_hdr(ckpt):
    meta = load_meta(ckpt)
    if "hdr_log_gamma" in meta:
        return hdr_model.init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta)
    return None


@torch.no_grad()
def _render_rgb_depth(params, shot, w=960, h=540, blur=0.32, hdr=None, ev_shift=0.0):
    _, a, b, fov = shot
    m = camera(a, b)
    fx = w * 0.5 / np.tan(np.radians(fov / 2))
    lin = hdr_model.is_linear_hdr(hdr)
    out, alpha, _, _ = splat(params, m, w, h, fx, blur=blur, return_alpha=True, linear_radiance=lin)
    col = hdr_model.render_display_rgb(out[:, :, :3], hdr=hdr, ev_shift=ev_shift)
    rgb = torch.clamp(col * 255 + 0.5, 0, 255).byte().cpu().numpy()[:, :, ::-1].copy()
    a_np = alpha.cpu().numpy()
    z = np.where(a_np > 0.05, out[:, :, 3].cpu().numpy() / np.maximum(a_np, 1e-3), 0.0)
    zn = np.clip((z - 0.5) / 6.5, 0.0, 1.0)
    dvis = cv2.applyColorMap(np.rint(zn * 255).astype("u1"), cv2.COLORMAP_TURBO)
    dvis[a_np <= 0.05] = (20, 20, 20)
    return rgb, dvis, float(a_np.mean())


def render_sheet(tag, *, checkpoint=None, out_dir=None, ev_shift=0.0):
    ckpt = checkpoint or tag
    params = load(ckpt)[0]
    hdr = _load_hdr(ckpt)
    dest = Path(out_dir) if out_dir else (paths.out / f"off_traj_{tag}")
    dest.mkdir(parents=True, exist_ok=True)
    rgb_tiles = []
    dep_tiles = []
    for name, a, b, fov in OFF_TRAJ_SHOTS:
        rgb, dvis, cov = _render_rgb_depth(params, (name, a, b, fov), hdr=hdr, ev_shift=ev_shift)
        cv2.imwrite(str(dest / f"{name}_rgb.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 96])
        cv2.imwrite(str(dest / f"{name}_depth.jpg"), dvis, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t_rgb = cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA)
        t_dep = cv2.resize(dvis, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(t_rgb, f"{name} cov={cov:.2f}", (8, 22), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(t_rgb, f"{name} cov={cov:.2f}", (8, 22), 0, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        rgb_tiles.append(t_rgb)
        dep_tiles.append(t_dep)
    grid_rgb = np.vstack([np.hstack(rgb_tiles[:3]), np.hstack(rgb_tiles[3:])])
    grid_dep = np.vstack([np.hstack(dep_tiles[:3]), np.hstack(dep_tiles[3:])])
    cv2.imwrite(str(dest / "off_traj_rgb_grid.jpg"), grid_rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(dest / "off_traj_depth_grid.jpg"), grid_dep, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("Saved off-trajectory stress test to", dest, flush=True)


def compare_models(
    left_ckpt,
    right_ckpt,
    out_dir,
    *,
    left_label="Baseline",
    right_label="GeoLock",
    ss=1,
    blur=0.32,
    left_ev=0.0,
    right_ev=0.0,
):
    """Generate side-by-side off-trajectory comparison grids and a split-screen 1080p tour MP4."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_left = load(Path(left_ckpt))[0]
    p_right = load(Path(right_ckpt))[0]
    l_hdr = _load_hdr(Path(left_ckpt))
    r_hdr = _load_hdr(Path(right_ckpt))

    rows = []
    for shot in OFF_TRAJ_SHOTS:
        name = shot[0]
        l_rgb, l_dep, _ = _render_rgb_depth(p_left, shot, 640, 360, blur=blur, hdr=l_hdr, ev_shift=left_ev)
        r_rgb, r_dep, _ = _render_rgb_depth(p_right, shot, 640, 360, blur=blur, hdr=r_hdr, ev_shift=right_ev)
        for im, lbl in [
            (l_rgb, f"{left_label} | {name}"),
            (r_rgb, f"{right_label} | {name}"),
            (l_dep, f"{left_label} depth"),
            (r_dep, f"{right_label} depth"),
        ]:
            cv2.putText(im, lbl, (10, 26), 0, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, lbl, (10, 26), 0, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        pair = np.vstack([np.hstack([l_rgb, r_rgb]), np.hstack([l_dep, r_dep])])
        cv2.imwrite(str(out / f"compare_{name}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(cv2.resize(np.hstack([l_rgb, r_rgb]), (960, 270), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out / "compare_off_traj_all.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])

    mp4 = out / "compare_tour_split.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        *_video_encoder_args(),
        "-movflags",
        "+faststart",
        str(mp4),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        with enc.stdin as stream:
            for j in range(len(sequence)):
                for k in range(L):
                    t = k / (L - 1)
                    s = pose(j, t)
                    left_im = image(p_left, s, W, H, ss=ss, blur=blur, hdr=l_hdr, ev_shift=left_ev)
                    right_im = image(p_right, s, W, H, ss=ss, blur=blur, hdr=r_hdr, ev_shift=right_ev)
                    # Smooth oscillating vertical divider between 30% and 70% width.
                    frac = 0.5 + 0.2 * math.sin(2.0 * math.pi * t)
                    split = int(W * frac)
                    frame = right_im.copy()
                    frame[:, :split] = left_im[:, :split]
                    frame[:, max(0, split - 2) : min(W, split + 2)] = (240, 240, 240)
                    cv2.putText(frame, left_label, (24, 46), 0, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, left_label, (24, 46), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                    (tw, _), _ = cv2.getTextSize(right_label, 0, 1.0, 2)
                    cv2.putText(frame, right_label, (W - tw - 24, 46), 0, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, right_label, (W - tw - 24, 46), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                    stream.write(frame.tobytes())
        code = enc.wait()
        if code:
            raise sp.CalledProcessError(code, cmd)
    print("Wrote split comparison video:", mp4, flush=True)


def compare_grid(checkpoints, labels, out_dir, *, ev_shift=0.0):
    """Render an N-column side-by-side RGB and Turbo-depth ablation grid across all 6 off-trajectory shots."""
    assert len(checkpoints) == len(labels) and len(checkpoints) >= 2
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [(load(Path(c))[0], _load_hdr(Path(c))) for c in checkpoints]
    if isinstance(ev_shift, (list, tuple)):
        assert len(ev_shift) == len(checkpoints)
        ev_shifts = [float(v) for v in ev_shift]
    else:
        ev_shifts = [float(ev_shift)] * len(checkpoints)
    tile_w, tile_h = 480, 270
    rgb_rows = []
    dep_rows = []
    for shot in OFF_TRAJ_SHOTS:
        name = shot[0]
        r_tiles = []
        d_tiles = []
        for (params, hdr), lbl, ev in zip(loaded, labels, ev_shifts):
            rgb, dep, cov = _render_rgb_depth(params, shot, tile_w, tile_h, hdr=hdr, ev_shift=ev)
            tag_rgb = f"{lbl} | {name} (cov={cov:.2f})"
            tag_dep = f"{lbl} depth | {name}"
            cv2.putText(rgb, tag_rgb, (8, 22), 0, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(rgb, tag_rgb, (8, 22), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(dep, tag_dep, (8, 22), 0, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(dep, tag_dep, (8, 22), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            r_tiles.append(rgb)
            d_tiles.append(dep)
        rgb_rows.append(np.hstack(r_tiles))
        dep_rows.append(np.hstack(d_tiles))
    cv2.imwrite(str(out / "compare_grid_rgb.jpg"), np.vstack(rgb_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "compare_grid_depth.jpg"), np.vstack(dep_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved {len(checkpoints)}-way off-trajectory RGB & depth grids to", out, flush=True)


if __name__ == "__main__":
    render_sheet(sys.argv[1])
