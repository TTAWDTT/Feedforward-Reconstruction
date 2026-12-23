"""Command-line interface. Parsing and file checks require only the standard library."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from room_recon.runtime import CONFIGS, Paths, digest

SNAPSHOT_TASKS = {
    "verify": "Recompute paired A/B, calibration, stability and expanded-scene checks (CPU).",
    "verify-hd": "Recompute 58 held-out image scores and three depth evaluations (CPU).",
    "replay": "Re-render 58 views from the exported Gaussian PLY (CUDA).",
    "evaluate-checkpoint": "Check the cached training split and re-render a Gaussian checkpoint (CUDA).",
    "validate-3d": "Verify E coverage, visible depth and held-out photographs.",
    "texture": "Repeat the fixed-geometry texture comparison.",
    "atlas": "Rebuild the point-cloud viewer from an archive including figures.",
    "fit": "Refit extrinsics and validate on the second sequence.",
    "stability": "Repeat calibration block deletion fits.",
    "export": "Fuse archived A/B predictions and export both clouds.",
    "infer": "Re-run A/B inference and compare archived arrays (CUDA).",
    "extend": "Reconstruct E from archived B and vertical views (CUDA).",
    "sensitivity": "Intervene on input depth scale (CUDA).",
    "color-ablation": "Compare raw and sharpened colors on fixed geometry.",
}
HD_TASKS = {"verify-hd", "replay", "evaluate-checkpoint"}
MODEL_TASKS = {"infer", "extend", "sensitivity", "from-raw", "from-cache", "train"}
GPU_TASKS = {"render-tour", "train", "replay", "evaluate-checkpoint", "check-cuda"}
SNAPSHOT_HELP = "External main snapshot with reproduce/data, evidence and clouds. Not included in Git."
HD_HELP = "External HD snapshot with results and PLY files. Not included in Git."


def parser():
    root = argparse.ArgumentParser(
        prog="room-recon",
        description="X5 + MID-360 reconstruction and Gaussian splatting. Snapshot commands require external archives.",
    )
    groups = root.add_subparsers(dest="task", required=True, metavar="COMMAND")

    def sub(name, description):
        return groups.add_parser(name, help=description, description=description)

    def path(p, flag, help):
        p.add_argument(
            "--" + flag,
            required=True,
            type=lambda value: Path(value).expanduser().resolve(),
            help=help,
            metavar="PATH",
        )

    def output(p):
        path(p, "out", "New or empty output directory.")

    def model(p):
        path(p, "model", "Directory with the pinned model.safetensors.")

    p = sub("download", "Download and verify the pinned MapAnything weights.")
    output(p)
    p = sub("build-cuda", "Compile splat.cu with MSVC and nvcc, then check forward and backward on CUDA.")
    p.add_argument("--arch", default="sm_89", help="CUDA architecture, default sm_89 for RTX 4060.")
    sub("check-cuda", "Compare CUDA rasterization and gradients to PyTorch.")
    for name, flag, desc in [
        ("from-raw", "raw", "Decode three original capture directories"),
        ("from-cache", "cache", "Reuse decoded sensor bytes and selected JPEGs"),
    ]:
        p = sub(name, desc + ", then run calibration, A/B reconstruction and the repeat sequence.")
        path(
            p,
            flag,
            "Parent of the three 20261205_*_multi captures."
            if flag == "raw"
            else "Full decoded data directory, not a compact snapshot.",
        )
        p.add_argument(
            "--showcase",
            action="store_true",
            help="Also build off-axis views, E, holdouts and HD training inputs.",
        )
        model(p)
        output(p)
    p = sub("train", "Run 840px geometry, four Gaussian rounds, evaluation, viewer and silent video.")
    path(p, "run", "Completed --showcase run containing data, evidence and clouds.")
    model(p)
    output(p)
    p = sub("render-tour", "Render the 40 s silent 1080p tour with CUDA and FFmpeg h264_nvenc.")
    path(p, "checkpoint", "Gaussian training checkpoint, e.g. g4_mid.npz.")
    path(p, "cloud", "E_expanded.ply for the opening wipe.")
    path(p, "out", "New .mp4 file. Existing files are not overwritten.")
    p = sub("hashes", "Verify an external snapshot against its SHA256SUMS.txt. The manifest is not in Git.")
    path(p, "snapshot", "Directory containing SHA256SUMS.txt and the files it lists.")
    for name, desc in SNAPSHOT_TASKS.items():
        p = sub(name, desc)
        path(p, "snapshot", SNAPSHOT_HELP)
        if name in HD_TASKS:
            path(p, "hd-snapshot", HD_HELP)
        if name in MODEL_TASKS:
            model(p)
        if name == "evaluate-checkpoint":
            path(p, "cache", "Full decoded cache with pool, front and rear view lists.")
            path(p, "checkpoint", "Saved g4_mid.npz from the training run.")
        if name == "color-ablation":
            path(p, "source", "Unfiltered joint10.ply with matching vertex order.")
        if name != "replay":
            output(p)
    return root


def require(*files):
    for f in files:
        if not f.exists():
            raise ValueError(f"Missing input: {f}")


def check_hashes(root):
    manifest = root / "SHA256SUMS.txt"
    require(manifest)
    lines = manifest.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError("Empty manifest")
    for line in lines:
        expected, name = line.split("  ", 1)
        f = (root / name).resolve()
        if not f.is_relative_to(root) or not f.is_file() or digest(f) != expected:
            raise ValueError(f"Missing or modified file: {name}")
    print(f"PASS: {len(lines)} SHA-256 checks")


def weights(folder):
    spec = json.loads((CONFIGS / "manifest.json").read_text())
    for f, key in [(folder / "model.safetensors", "sha256"), (CONFIGS / "config.json", "config_sha256")]:
        require(f)
        if digest(f) != spec[key]:
            raise ValueError(f"SHA-256 mismatch: {f}")


def execute(a):
    task = a.task
    if task == "hashes":
        return check_hashes(a.snapshot)
    cuda = Path(__file__).parent / "gaussian"
    if task == "build-cuda":
        if os.name != "nt" or not re.fullmatch(r"sm_[0-9]{2,3}[a-z]?", a.arch):
            raise ValueError("Use Windows and a CUDA architecture such as sm_89.")
        subprocess.run([str(cuda / "build_cuda.cmd"), a.arch], check=True)
        task = "check-cuda"
    if task in GPU_TASKS and not (cuda / "splat.dll").is_file():
        raise ValueError("Compile first with room-recon build-cuda.")
    if task == "check-cuda":
        from room_recon.gaussian.cuda_rasterizer import test

        return test()
    if task == "render-tour":
        require(a.checkpoint, a.cloud)
        if a.out.suffix.lower() != ".mp4" or a.out.exists():
            raise ValueError("--out must name a new .mp4 file")
        from room_recon.visualization.render_tour import movie

        return movie(a.checkpoint, a.cloud, a.out)
    if task in SNAPSHOT_TASKS:
        b = a.snapshot
        cache = b / "reproduce/data"
        require(cache, b / "evidence", b / "clouds")
        if task in HD_TASKS:
            require(
                b / "clouds/E_expanded.ply",
                cache / "holdout/test_ref.npz",
                a.hd_snapshot / "results/summary.json",
            )
            if task == "verify-hd":
                require(
                    a.hd_snapshot / "results/raw.npz",
                    *(a.hd_snapshot / f"HD_{k}.ply" for k in ("metric", "mls", "consensus")),
                )
            if task == "evaluate-checkpoint":
                require(a.cache / "pool/views.json", a.checkpoint, b / "evidence/projection_test.csv")
            else:
                require(a.hd_snapshot / "Room_GS.ply")
        if task == "atlas":
            require(b / "figures/renders", b / "figures/novel")
        if task == "color-ablation":
            require(a.source)
    if task == "train":
        require(
            a.run / "data/survey/hits.npy",
            a.run / "data/vertical_trim/views.json",
            a.run / "clouds/E_expanded.ply",
            a.run / "data/holdout/test_ref.npz",
            a.run / "evidence/placement.json",
        )
    if task in ("from-cache", "from-raw"):
        for seq in ("105440", "104318", "104938"):
            require(a.cache / seq / "laser.bin" if task == "from-cache" else a.raw / f"20261205_{seq}_multi")
    if task in MODEL_TASKS:
        weights(a.model)
    if task != "replay":
        if task in SNAPSHOT_TASKS and any(a.out.is_relative_to(x) for x in [b, getattr(a, "hd_snapshot", b)]):
            raise ValueError("Choose an output directory outside the input snapshots.")
        a.out.mkdir(exist_ok=True, parents=True)
        if any(a.out.iterdir()):
            raise ValueError("--out must be empty")
    if task == "download":
        import shutil

        from huggingface_hub import hf_hub_download

        spec = json.loads((CONFIGS / "manifest.json").read_text())
        hf_hub_download(spec["repository"], "model.safetensors", revision=spec["revision"], local_dir=a.out)
        weights(a.out)
        shutil.copyfile(CONFIGS / "config.json", a.out / "config.json")
        return
    if task in ("from-raw", "from-cache"):
        from room_recon.feedforward.pipeline import reconstruct

        return reconstruct(a)
    if task == "train":
        from room_recon.gaussian.pipeline import train

        return train(a.run, a.model, a.out)
    layout = Paths.for_data(
        cache, b, getattr(a, "out", Path.cwd()), model=getattr(a, "model", Path("weights"))
    )
    from room_recon.evaluation.snapshot import run_snapshot

    run_snapshot(a, layout)


def main(argv=None):
    p = parser()
    if not __debug__:
        p.error("Do not use -O. Numerical tests require assertions.")
    args = p.parse_args(argv)
    try:
        execute(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
