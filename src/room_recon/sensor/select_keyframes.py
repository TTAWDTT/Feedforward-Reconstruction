"""Choose low-motion frames independently of LiDAR and preserve exact PTS."""

import json
import subprocess as sp
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from room_recon.sensor.decode_capture import data, insv


def pts(path):
    v = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_packets",
                "-show_entries",
                "packet=stream_index,pts_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    p = [np.sort([float(q["pts_time"]) for q in v["packets"] if q["stream_index"] == k]) for k in (0, 1)]
    assert np.array_equal(*p) and np.max(abs(p[0] - np.arange(len(p[0])) * 1001 / 30000)) < 1e-4
    return p[0]


def choose(id, interval):
    d = data(id)
    cam = np.load(d / "camera.npy")
    times = np.load(d / "pts.npy") if (d / "pts.npy").exists() else pts(insv(id))
    w = np.linalg.norm(cam[:, 1:4], axis=1)
    a = np.linalg.norm(cam[:, 4:], axis=1)
    score = gaussian_filter1d(w + 0.65 * abs(a - 1), 48)
    s = np.interp(times, cam[:, 0], score)
    # Find the best within each interval, modest preference for the centre.
    ix = []
    for t in np.arange(1.4, times[-1] - 0.8, interval):
        cost = s + 0.024 * ((times - t) / interval) ** 2
        cost[abs(times - t) > 0.48 * interval] = np.inf
        ix.append(np.argmin(cost))
    assert len(ix) == len(set(ix))
    np.save(d / "pts.npy", times)
    return np.c_[ix, times[ix], s[ix]]


def _vfr_args():
    """Use -fps_mode vfr on FFmpeg >= 5.1 and -vsync vfr on FFmpeg 4.x (e.g. Ubuntu 22.04 / Colab)."""
    try:
        out = sp.check_output(["ffmpeg", "-hide_banner", "-h"], text=True, stderr=sp.DEVNULL)
        if "-fps_mode" in out:
            return ["-fps_mode", "vfr"]
    except (OSError, sp.SubprocessError):
        pass
    return ["-vsync", "vfr"]


def extract(id, interval=1.0, width=2560):
    d = data(id)
    out = d / "raw"
    out.mkdir(exist_ok=True)
    frames = choose(id, interval)
    np.savetxt(d / "frames.txt", frames, fmt="%d %.6f %.6f")
    terms = ["eq(n\\,%d)" % n for n in frames[:, 0]]
    sel = "+".join("(" + "+".join(terms[i : i + 12]) + ")" for i in range(0, len(terms), 12))
    vfr = _vfr_args()
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(insv(id)),
    ]
    for k in range(2):
        cmd += [
            "-map",
            f"0:v:{k}",
            "-vf",
            f"select={sel},scale_cuda={width}:{width},hwdownload,format=nv12,format=yuvj420p",
            "-q:v",
            "2",
            "-threads",
            "3",
            *vfr,
            "-start_number",
            "0",
            str(out / f"%03d_{k}.jpg"),
        ]
    print("extract", id, len(frames))
    res = sp.run(cmd)
    if res.returncode:
        cmd = cmd[:5] + cmd[9:]
        cmd = [
            p.replace(f"scale_cuda={width}:{width},hwdownload,format=nv12", f"scale={width}:{width}")
            for p in cmd
        ]
        sp.run(cmd, check=True)
    for j in range(len(frames)):
        for k in range(2):
            assert (out / f"{j:03}_{k}.jpg").stat().st_size > 10000
    print("OK", id)


if __name__ == "__main__":
    for id in sys.argv[1:]:
        extract(id, 1.0 if id == "105440" else 2.5)
