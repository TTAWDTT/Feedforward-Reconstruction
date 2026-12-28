import math
import subprocess as sp
import time

import numpy as np

from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.hdr_model import init_hdr_params
from room_recon.visualization.camera_paths import camera, image, shots, unit
from room_recon.visualization.point_cloud_renderer import loadply
from room_recon.visualization.point_cloud_renderer import splat as drawpoints

W, H, FPS, L = 1920, 1080, 30, 150
# Meeting area, desk, door, window, sofa, shelves, reverse view and wide shot.
sequence = (10, 13, 1, 14, 3, 7, 5, 6)


def pose(j, t):
    k = sequence[j]
    a, b, f = shots[k]
    a = np.array(a)
    b = np.array(b)
    rt = unit(np.cross(b - a, [0, 0, 1]))
    fw = unit(b - a)
    v = -0.5 * math.cos(np.pi * t)
    if j % 2:
        v = -v
    return a + v * (rt * 0.33 + fw * 0.13), b - v * 0.14 * rt, f - 4 * v


def opening_coordinates(x, camera_to_world):
    return np.einsum("ij,jk->ik", x - camera_to_world[:3, 3], camera_to_world[:3, :3], optimize=False)


def _video_encoder_args():
    """Use h264_nvenc when supported by FFmpeg + GPU, else fall back cleanly to libx264."""
    try:
        encoders = sp.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, stderr=sp.DEVNULL)
        if "h264_nvenc" in encoders:
            probe = sp.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=0.04",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "null",
                    "-",
                ],
                stdout=sp.DEVNULL,
                stderr=sp.DEVNULL,
            )
            if probe.returncode == 0:
                return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0"]
    except (OSError, sp.SubprocessError):
        pass
    return ["-c:v", "libx264", "-preset", "slow", "-crf", "16"]


def movie(checkpoint, cloud, output, ss=1, blur=0.32, ev_shift=0.0):
    output.parent.mkdir(exist_ok=True, parents=True)
    params = load(checkpoint)[0]
    hdr = None
    if abs(ev_shift) > 1e-6:
        meta = load_meta(checkpoint)
        if "hdr_log_gamma" in meta:
            hdr = init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta)
    x, c = loadply(cloud)
    cmd = [
        "ffmpeg",
        "-n",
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
        str(output),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        with enc.stdin as stream:
            write_frames(stream, params, x, c, ss=ss, blur=blur, hdr=hdr, ev_shift=ev_shift)
        code = enc.wait()
        if code:
            raise sp.CalledProcessError(code, cmd)


def write_frames(stream, params, x, c, ss=1, blur=0.32, hdr=None, ev_shift=0.0):
    t = time.time()
    for j in range(len(sequence)):
        old = None
        for k in range(L):
            progress = k / (L - 1)
            if not j:
                progress = max(0.0, (progress - 0.58) / 0.42)
            shot = pose(j, progress)
            if j or progress > 0 or k == 0:
                master = image(params, shot, W, H, ss=ss, blur=blur, hdr=hdr, ev_shift=ev_shift)
            frame = master.copy()
            if j == 0 and k < 84:
                if old is None:
                    a, b, f = shot
                    corners = camera(a, b).cpu().numpy()
                    # Match the original FP32 reduction order on both MKL and OpenBLAS.
                    # Fused products can change the winning point at an occlusion boundary.
                    q = opening_coordinates(x, corners)
                    old = drawpoints(
                        q,
                        c,
                        W,
                        H,
                        W / 2 / np.tan(np.deg2rad(f / 2)),
                        False,
                        0.015,
                        np.array([13, 23, 28], "u1"),
                    )[0][:, :, ::-1].copy()
                split = int(np.clip((k - 12) / 62, 0, 1) * W)
                frame[:, split:] = old[:, split:]
            stream.write(frame.tobytes())
        print(j, round(time.time() - t, 1), flush=True)
