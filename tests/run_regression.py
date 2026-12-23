"""Opt-in Windows GPU regression against external archives. No fixture is copied into Git."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from room_recon.runtime import digest


def run(*args):
    print("room-recon", *args, flush=True)
    subprocess.run([sys.executable, "-I", "-B", "-m", "room_recon", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["snapshot", "hd-snapshot", "cache", "checkpoint", "video", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    for root in (a.snapshot, a.hd_snapshot, a.cache, a.checkpoint.parent):
        if out.is_relative_to(root.resolve()):
            parser.error("Keep outputs outside the inputs")
    out.mkdir(parents=True, exist_ok=False)
    primary = ["--snapshot", a.snapshot]
    both = [*primary, "--hd-snapshot", a.hd_snapshot]
    run("hashes", *primary)
    run("hashes", "--snapshot", a.hd_snapshot)
    run("build-cuda")
    run("verify", *primary, "--out", out / "main")
    run("verify-hd", *both, "--out", out / "hd")
    run("replay", *both)
    run(
        "evaluate-checkpoint",
        *both,
        "--cache",
        a.cache,
        "--checkpoint",
        a.checkpoint,
        "--out",
        out / "checkpoint",
    )
    import numpy as np

    result = out / "checkpoint" / (a.checkpoint.stem + "_test")
    with np.load(result / "raw.npz") as observed, np.load(a.hd_snapshot / "results/raw.npz") as expected:
        np.testing.assert_array_equal(observed["rgb"], expected["rgb"])
    for name in ("metric", "mls", "consensus"):
        path = Path("geo_test") / (name + ".json")
        actual = json.loads((out / "hd" / path).read_text())["summary"]
        expected = json.loads((a.hd_snapshot / "results" / path).read_text())["summary"]
        if actual != expected:
            raise ValueError(f"Depth summary changed for {name}: {actual}")
        print(name, actual, flush=True)
    video = out / "tour.mp4"
    run(
        "render-tour",
        "--cloud",
        a.snapshot / "clouds/E_expanded.ply",
        "--checkpoint",
        a.checkpoint,
        "--out",
        video,
    )
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(video)]
    )
    (stream,) = json.loads(probe)["streams"]
    keys = ["codec_name", "width", "height", "avg_frame_rate", "nb_read_frames"]
    if [stream[k] for k in keys] != ["h264", 1920, 1080, "30/1", "1200"] or float(stream["duration"]) != 40:
        raise ValueError("Unexpected stream format")
    if digest(video) != digest(a.video):
        raise ValueError("Video differs from the archived MP4. Check frames, driver and encoder versions.")
    print("PASS: 58 exact RGB arrays, three exact depth summaries and 1200-frame silent video", digest(video))


if __name__ == "__main__":
    main()
