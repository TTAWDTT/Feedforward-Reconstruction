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
GPU_TASKS = {
    "render-tour",
    "train",
    "replay",
    "evaluate-checkpoint",
    "evaluate-gs-depth",
    "evaluate-hdr",
    "evaluate-lpips",
    "extract-mesh",
    "bake-uv-mesh",
    "benchmark-104938",
    "closed-loop-ab",
    "compare-tours",
    "compare-grid",
    "check-cuda",
}
SNAPSHOT_HELP = "External main snapshot with reproduce/data, evidence and clouds. Not included in Git."
HD_HELP = "External HD snapshot with results and PLY files. Not included in Git."


def _cuda_lib_name():
    return "splat.dll" if os.name == "nt" else "libsplat.so"


def _detect_cuda_arch():
    import torch

    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU not available for --arch auto. Specify e.g. --arch sm_80.")
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm_{major}{minor}"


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
    p = sub("build-cuda", "Compile splat.cu with nvcc (Windows or Linux), then check forward and backward on CUDA.")
    p.add_argument(
        "--arch",
        default="auto",
        help="CUDA architecture such as sm_80 (A100), sm_89 (4060/L4), sm_75 (T4), or auto.",
    )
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
    p.add_argument(
        "--mode",
        choices=(
            "baseline",
            "geolock",
            "pro",
            "hdr",
            "sharp",
            "ablate_depth",
            "ablate_sh2_gated",
            "ablate_hdr_only",
            "linear_hdr",
            "ultra",
        ),
        default="baseline",
        help="Training mode: baseline, geolock, pro, hdr, sharp, single-factor ablations (ablate_*), linear_hdr, or ultra (1600px AbsGS).",
    )
    p.add_argument(
        "--prep-from",
        type=Path,
        default=None,
        help="Optional prior training directory (e.g. hd_pro) to reuse precomputed seeds, views, and depth_full.",
    )
    p.add_argument(
        "--sync-dir",
        type=Path,
        default=None,
        help="Optional persistent directory (e.g. on Google Drive) for per-round checkpoint sync and auto-resume.",
    )
    p = sub("render-tour", "Render the 40 s silent 1080p tour with CUDA and FFmpeg (NVENC or libx264).")
    path(p, "checkpoint", "Gaussian training checkpoint, e.g. g4_mid.npz.")
    path(p, "cloud", "E_expanded.ply for the opening wipe.")
    path(p, "out", "New .mp4 file. Existing files are not overwritten.")
    p.add_argument("--ss", type=int, default=1, help="Supersampling factor (e.g. 2 for 4K-to-1080p AA).")
    p.add_argument("--blur", type=float, default=0.32, help="2D Gaussian low-pass filter variance (default 0.32).")
    p.add_argument("--ev", type=float, default=0.0, help="Physical HDR EV exposure shift if checkpoint has HDR metadata.")
    p = sub("evaluate-gs-depth", "Evaluate rendered 3DGS depth against the 58 held-out LiDAR depth maps (CUDA).")
    path(p, "run", "Completed --showcase run containing data/holdout/test_ranges.npz.")
    path(p, "checkpoint", "Gaussian checkpoint .npz to evaluate.")
    path(p, "out", "Output JSON file for rendered 3DGS depth metrics.")
    p = sub("evaluate-hdr", "Evaluate fixed-exposure and physical-shutter HDR accuracy on 58 held-out views (CUDA).")
    path(p, "run", "Completed --showcase run containing data/holdout and clouds/E_expanded.ply.")
    path(p, "checkpoint", "HDR Gaussian checkpoint .npz containing learned physical CRF metadata.")
    path(p, "out", "Output JSON file for dual HDR evaluation metrics.")
    p = sub("evaluate-lpips", "Evaluate full RGB, LPIPS, sharpness, LiDAR depth, and off-trajectory depth consistency (CUDA).")
    path(p, "run", "Completed --showcase run containing data/holdout and clouds/E_expanded.ply.")
    path(p, "checkpoint", "Gaussian checkpoint .npz to evaluate.")
    path(p, "out", "Output JSON file for full perceptual and geometry metrics.")
    p.add_argument("--seq-id", type=int, default=105440, help="Capture sequence ID (default 105440).")
    p = sub("extract-mesh", "Extract a watertight textured triangle mesh (PLY + OBJ, optional UV-4K bake) from a 3DGS checkpoint (CUDA).")
    path(p, "run", "Completed --showcase run containing data/holdout.")
    path(p, "checkpoint", "Gaussian checkpoint .npz inside a training directory with views.json.")
    p.add_argument("--voxel-size", type=float, default=0.015, help="TSDF voxel size in meters (default 0.015).")
    p.add_argument("--ev", type=float, default=0.0, help="Physical HDR EV exposure shift for texture baking.")
    p.add_argument("--bake-uv", action="store_true", help="Also decimate, UV-unwrap, and bake a 4K texture atlas.")
    p.add_argument("--uv-tris", type=int, default=250000, help="Target triangle count for UV mesh decimation.")
    p.add_argument("--uv-tex-size", type=int, default=4096, help="UV atlas resolution in pixels (default 4096).")
    output(p)
    p = sub("bake-uv-mesh", "Decimate an extracted watertight mesh, UV-unwrap, and bake a 4K texture atlas from 3DGS (CUDA).")
    path(p, "mesh", "Extracted watertight Room_Mesh.ply.")
    path(p, "checkpoint", "Gaussian checkpoint .npz.")
    p.add_argument("--views-dir", type=Path, default=None, help="Directory with views.json (defaults to checkpoint parent).")
    p.add_argument("--target-tris", type=int, default=250000, help="Target decimated triangle count.")
    p.add_argument("--tex-size", type=int, default=4096, help="UV texture atlas size in pixels.")
    p.add_argument("--ev", type=float, default=0.25, help="Physical HDR EV shift when rendering baking views.")
    output(p)
    p = sub("benchmark-104938", "Run the zero-leakage multi-sequence generalization benchmark on sequence 104938 (CUDA).")
    path(p, "run", "Completed --showcase run containing data/104938 and data/calib.")
    p.add_argument("--seq-id", type=int, default=104938, help="Target sequence ID (default 104938).")
    p.add_argument("--steps-scale", type=float, default=1.0, help="Optional multiplier for training steps.")
    output(p)
    p = sub("closed-loop-ab", "Run the closed-loop MapAnything A vs B -> 3DGS initialization benchmark (CUDA).")
    path(p, "run", "Completed --showcase run containing clouds/A_visual.ply, clouds/B_sparse.ply, and data/holdout.")
    path(p, "prep-from", "Prior training directory containing seed.npz and views.json.")
    p.add_argument("--steps-scale", type=float, default=1.0, help="Optional multiplier for training steps.")
    output(p)
    p = sub("compare-tours", "Render side-by-side off-trajectory images and a split-screen comparison tour (CUDA).")
    path(p, "left", "Left Gaussian checkpoint .npz (e.g. baseline).")
    path(p, "right", "Right Gaussian checkpoint .npz (e.g. geolock).")
    p.add_argument("--left-label", default="Baseline")
    p.add_argument("--right-label", default="GeoLock")
    p.add_argument("--ss", type=int, default=1, help="Supersampling factor (e.g. 2 for 4K-to-1080p AA).")
    p.add_argument("--blur", type=float, default=0.32, help="2D Gaussian low-pass filter variance.")
    p.add_argument("--left-ev", type=float, default=0.0, help="Physical HDR EV exposure shift for the left checkpoint.")
    p.add_argument("--right-ev", type=float, default=0.0, help="Physical HDR EV exposure shift for the right checkpoint.")
    output(p)
    p = sub("compare-grid", "Render an N-column off-trajectory RGB and depth ablation grid across multiple checkpoints (CUDA).")
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="Two or more checkpoint .npz paths.")
    p.add_argument("--labels", nargs="+", required=True, help="Matching labels for each checkpoint.")
    p.add_argument("--ev-shift", type=float, default=0.0, help="Optional physical HDR EV shift for HDR checkpoints.")
    output(p)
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
        arch = _detect_cuda_arch() if a.arch == "auto" else a.arch
        if not re.fullmatch(r"sm_[0-9]{2,3}[a-z]?", arch):
            raise ValueError("Use a CUDA architecture such as sm_80, sm_89 or auto.")
        if os.name == "nt":
            subprocess.run([str(cuda / "build_cuda.cmd"), arch], check=True)
        else:
            subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    f"-arch={arch}",
                    "--use_fast_math",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    str(cuda / "splat.cu"),
                    "-o",
                    str(cuda / "libsplat.so"),
                ],
                check=True,
            )
        task = "check-cuda"
    if task in GPU_TASKS and not (cuda / _cuda_lib_name()).is_file():
        raise ValueError("Compile first with room-recon build-cuda.")
    if task == "check-cuda":
        from room_recon.gaussian.cuda_rasterizer import test

        return test()
    if task == "render-tour":
        require(a.checkpoint, a.cloud)
        if a.out.suffix.lower() != ".mp4" or a.out.exists():
            raise ValueError("--out must name a new .mp4 file")
        from room_recon.visualization.render_tour import movie

        return movie(a.checkpoint, a.cloud, a.out, ss=a.ss, blur=a.blur, ev_shift=a.ev)
    if task == "evaluate-gs-depth":
        require(a.run / "data/holdout/test_ranges.npz", a.checkpoint)
        layout = Paths.for_data(a.run / "data", a.run, a.out.parent)
        import room_recon.runtime as rt

        rt.paths = layout
        import room_recon.evaluation.evaluate_gs_depth as mod

        mod.paths = layout
        return mod.evaluate_gs_depth(a.checkpoint.stem, "test", checkpoint=a.checkpoint, out_file=a.out)
    if task == "evaluate-hdr":
        require(a.run / "data/holdout/test_camera.json", a.run / "clouds/E_expanded.ply", a.checkpoint)
        layout = Paths.for_data(a.run / "data", a.run, a.out.parent)
        import room_recon.runtime as rt

        rt.paths = layout
        import room_recon.evaluation.evaluate_hdr as mod

        mod.paths = layout
        return mod.evaluate_hdr(a.checkpoint.stem, "test", checkpoint=a.checkpoint, out_file=a.out)
    if task == "evaluate-lpips":
        require(a.run / "data/holdout/test_camera.json", a.checkpoint)
        from room_recon.evaluation.evaluate_lpips import evaluate_full

        return evaluate_full(a.checkpoint, a.run, out_file=a.out, phase="test", seq_id=a.seq_id)
    if task == "extract-mesh":
        require(a.run / "data/holdout/test.npz", a.checkpoint, a.checkpoint.parent / "views.json")
        a.out.mkdir(exist_ok=True, parents=True)
        layout = Paths.for_data(a.run / "data", a.run, a.checkpoint.parent)
        import room_recon.runtime as rt

        rt.paths = layout
        import room_recon.hd_geometry.extract_mesh as mod

        mod.paths = layout
        return mod.extract_mesh(
            a.checkpoint.stem,
            checkpoint=a.checkpoint,
            out_dir=a.out,
            voxel_size=a.voxel_size,
            ev_shift=a.ev,
            bake_uv=a.bake_uv,
            uv_tris=a.uv_tris,
            uv_tex_size=a.uv_tex_size,
        )
    if task == "bake-uv-mesh":
        require(a.mesh, a.checkpoint)
        a.out.mkdir(exist_ok=True, parents=True)
        views_dir = a.views_dir.expanduser().resolve() if a.views_dir else a.checkpoint.parent
        from room_recon.hd_geometry.bake_uv_mesh import bake_uv_mesh

        return bake_uv_mesh(
            a.mesh,
            a.checkpoint,
            a.out,
            target_tris=a.target_tris,
            tex_size=a.tex_size,
            ev_shift=a.ev,
            views_dir=views_dir,
        )
    if task == "benchmark-104938":
        require(a.run / "data" / str(a.seq_id) / "localmap.npy")
        a.out.mkdir(exist_ok=True, parents=True)
        from room_recon.experiments.seq104938_benchmark import run_seq104938_benchmark

        return run_seq104938_benchmark(a.run, a.out, seq_id=a.seq_id, steps_scale=a.steps_scale)
    if task == "closed-loop-ab":
        require(a.run / "clouds/B_sparse.ply", a.prep_from / "seed.npz")
        a.out.mkdir(exist_ok=True, parents=True)
        from room_recon.experiments.closed_loop_ab import run_closed_loop_ab

        return run_closed_loop_ab(a.run, a.prep_from, a.out, steps_scale=a.steps_scale)
    if task == "compare-tours":
        require(a.left, a.right)
        a.out.mkdir(exist_ok=True, parents=True)
        if any(a.out.iterdir()):
            raise ValueError("--out must be empty")
        from room_recon.visualization.render_off_trajectory import compare_models

        return compare_models(
            a.left,
            a.right,
            a.out,
            left_label=a.left_label,
            right_label=a.right_label,
            ss=a.ss,
            blur=a.blur,
            left_ev=a.left_ev,
            right_ev=a.right_ev,
        )
    if task == "compare-grid":
        require(*a.checkpoints)
        if len(a.checkpoints) != len(a.labels) or len(a.checkpoints) < 2:
            raise ValueError("Provide at least two checkpoints and an equal number of labels.")
        a.out.mkdir(exist_ok=True, parents=True)
        from room_recon.visualization.render_off_trajectory import compare_grid

        return compare_grid(a.checkpoints, a.labels, a.out, ev_shift=a.ev_shift)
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

        return train(a.run, a.model, a.out, mode=a.mode, prep_from=a.prep_from, sync_dir=a.sync_dir)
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
