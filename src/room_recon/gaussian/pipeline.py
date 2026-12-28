"""Run scan-assisted geometry, four optimization rounds and presentation exports."""

import shutil
from pathlib import Path

from room_recon.runtime import Paths
from room_recon.sensor.decode_capture import read


def _pick_dev_best(out, candidates, prefer_hdr=False):
    """Select checkpoint strictly on the development split (never on test)."""
    best_tag, best_ssim, metric_key = candidates[0], -1.0, "mean"
    for tag in candidates:
        p = out / tag / "metrics.json"
        if p.is_file():
            data = read(p)
            if prefer_hdr and "hdr_mean" in data:
                score = float(data["hdr_mean"][1])
                used_key = "hdr_mean"
            else:
                score = float(data["mean"][1])
                used_key = "mean"
            if score > best_ssim:
                best_tag, best_ssim, metric_key = tag, score, used_key
    print(f"Selected dev-best checkpoint: {best_tag} (dev {metric_key} SSIM={best_ssim:.6f})", flush=True)
    return best_tag


def _copy_prep_from(src, dst, products):
    """Reuse precomputed geometry seeds, depth targets, and multi-angle views from a prior run."""
    src = Path(src)
    for name in ("surface.npy", "seed.npz", "ids.npy", "views.json", "newviews.json", "proviews.json"):
        p = src / name
        if p.is_file():
            shutil.copy2(p, dst / name)
    for folder in ("extras", "pro_views", "depth_full", "hr_1600"):
        p = src / folder
        if p.is_dir():
            shutil.copytree(p, dst / folder, dirs_exist_ok=True)
    gen_src = src / "generated"
    for ply_name in ("HD_840.ply", "HD_mls.ply", "HD_metric.ply", "HD_consensus.ply"):
        p = gen_src / ply_name
        if p.is_file():
            shutil.copy2(p, products / ply_name)
    print(f"Reused precomputed geometry, views, and depth_full from {src}", flush=True)


def _sync_round(out, sync_dir, filenames):
    if sync_dir is None:
        return
    dst = Path(sync_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        src_p = out / name
        dst_p = dst / name
        if src_p.is_file():
            shutil.copy2(src_p, dst_p)
        elif src_p.is_dir():
            shutil.copytree(src_p, dst_p, dirs_exist_ok=True)


def _restore_sync(out, sync_dir):
    if sync_dir is None:
        return
    src = Path(sync_dir)
    if not src.is_dir():
        return
    for item in src.iterdir():
        if item.name == "generated":
            continue
        dst = out / item.name
        if item.is_file() and not dst.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir() and not dst.exists():
            shutil.copytree(item, dst)
    print(f"Restored prior checkpoints from {src}", flush=True)


def train(base, model, out, mode="baseline", prep_from=None, sync_dir=None):
    layout = Paths.for_data(base / "data", base, out, model=model)
    layout.products.mkdir(parents=True, exist_ok=True)
    run = layout.run
    run("gaussian.cuda_rasterizer")
    _restore_sync(out, sync_dir)
    if prep_from is not None:
        _copy_prep_from(prep_from, out, layout.products)
    else:
        run("hd_geometry.prepare_scan_support")
        run("gaussian.augment_training_views")
        if mode in ("pro", "hdr", "linear_hdr", "ultra"):
            run("gaussian.expand_multiview_bank")
            run("hd_geometry.prepare_depth_targets", "--edge-clean")
        elif mode in ("sharp", "ablate_depth", "ablate_sh2_gated"):
            run("hd_geometry.prepare_depth_targets", "--edge-clean")
        elif mode == "geolock":
            run("hd_geometry.prepare_depth_targets")
        run("hd_geometry.infer_840px_groups", 840, 22)
        run("hd_geometry.fuse_840px_depth")
        run("hd_geometry.colorize_gaussian_seeds")

    # Fill any mode-specific prep artifacts missing when reusing --prep-from an earlier mode.
    if mode in ("pro", "hdr", "linear_hdr", "ultra") and not (out / "proviews.json").is_file():
        run("gaussian.expand_multiview_bank")
        run("hd_geometry.prepare_depth_targets", "--edge-clean")
    elif mode in ("sharp", "ablate_depth", "ablate_sh2_gated") and not (out / "depth_full").is_dir():
        run("hd_geometry.prepare_depth_targets", "--edge-clean")
    elif mode == "geolock" and not (out / "depth_full").is_dir():
        run("hd_geometry.prepare_depth_targets")
    if mode == "ultra":
        run("gaussian.highres_views")

    prefer_hdr = mode in ("hdr", "sharp", "ablate_hdr_only", "linear_hdr", "ultra")

    if mode == "ultra":
        # Visual-ceiling native 1600x1200 linear-radiance schedule with AbsGS densification (~1.5M).
        if not (out / "g1.npz").is_file() or not (out / "g1_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g1", 2600, 560, "none", 0, "ultra")
            _sync_round(out, sync_dir, ("g1.npz", "g1_grad.npy", "g1_loss.json", "g1"))
        if prep_from is None:
            run("hd_geometry.recolor_with_refined_poses", "g1")
            run("hd_geometry.reject_floating_layers")
            run("hd_geometry.fit_mls_surface")
        if not (out / "seed2.npz").is_file():
            run("gaussian.split_by_gradient", "g1", "seed2", 250000, "absgs")
            _sync_round(out, sync_dir, ("seed2.npz",))
        if not (out / "g2.npz").is_file() or not (out / "g2_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g2", 4800, 896, "seed2", 2, "ultra")
            _sync_round(out, sync_dir, ("g2.npz", "g2_grad.npy", "g2_loss.json", "g2"))
        if not (out / "seed3.npz").is_file():
            run("gaussian.split_by_gradient", "g2", "seed3", 400000, "absgs")
            _sync_round(out, sync_dir, ("seed3.npz",))
        if not (out / "g3.npz").is_file() or not (out / "g3_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g3", 6200, 1280, "seed3", 2, "ultra")
            _sync_round(out, sync_dir, ("g3.npz", "g3_grad.npy", "g3_loss.json", "g3"))
        if prep_from is None:
            run("hd_geometry.transfer_gaussian_colors")
            run("hd_geometry.select_metric_detail")
            run("hd_geometry.multiscale_consensus")
        if not (out / "seed4.npz").is_file():
            run("gaussian.split_by_gradient", "g3", "seed4", 550000, "absgs")
            _sync_round(out, sync_dir, ("seed4.npz",))
        if not (out / "g4.npz").is_file():
            run("gaussian.optimize_gaussians", "g4", 7200, 1600, "seed4", 2, "ultra")
            _sync_round(
                out,
                sync_dir,
                ("g4_mid.npz", "g4_q3.npz", "g4.npz", "g4_loss.json", "g4_mid", "g4_q3", "g4"),
            )
        tag = _pick_dev_best(out, ("g4_mid", "g4_q3", "g4"), prefer_hdr=True)
    elif mode in ("ablate_depth", "ablate_hdr_only", "ablate_sh2_gated"):
        sh_ablate = 2 if mode == "ablate_sh2_gated" else 1
        if not (out / "g1.npz").is_file() or not (out / "g1_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g1", 2400, 560, "none", 0, mode)
            _sync_round(out, sync_dir, ("g1.npz", "g1_grad.npy", "g1_loss.json", "g1"))
        if prep_from is None:
            run("hd_geometry.recolor_with_refined_poses", "g1")
            run("hd_geometry.reject_floating_layers")
            run("hd_geometry.fit_mls_surface")
        if not (out / "seed2.npz").is_file():
            run("gaussian.split_by_gradient", "g1", "seed2", 140000)
            _sync_round(out, sync_dir, ("seed2.npz",))
        if not (out / "g2.npz").is_file() or not (out / "g2_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g2", 4000, 896, "seed2", sh_ablate, mode)
            _sync_round(out, sync_dir, ("g2.npz", "g2_grad.npy", "g2_loss.json", "g2"))
        if not (out / "seed3.npz").is_file():
            run("gaussian.split_by_gradient", "g2", "seed3", 180000)
            _sync_round(out, sync_dir, ("seed3.npz",))
        if not (out / "g3.npz").is_file() or not (out / "g3_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g3", 5200, 1120, "seed3", sh_ablate, mode)
            _sync_round(out, sync_dir, ("g3.npz", "g3_grad.npy", "g3_loss.json", "g3"))
        if prep_from is None:
            run("hd_geometry.transfer_gaussian_colors")
            run("hd_geometry.select_metric_detail")
            run("hd_geometry.multiscale_consensus")
        if not (out / "g4.npz").is_file():
            run("gaussian.optimize_gaussians", "g4", 5000, 1120, "g3", sh_ablate, mode)
            _sync_round(
                out,
                sync_dir,
                ("g4_mid.npz", "g4_q3.npz", "g4.npz", "g4_loss.json", "g4_mid", "g4_q3", "g4"),
            )
        tag = _pick_dev_best(out, ("g4_mid", "g4_q3", "g4"), prefer_hdr=prefer_hdr)
    elif mode == "sharp":
        # Two-split high-convergence sharp HDR schedule: no 3rd split before g4 so g4 polishes converged Gaussians.
        if not (out / "g1.npz").is_file() or not (out / "g1_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g1", 2400, 560, "none", 0, "sharp")
            _sync_round(out, sync_dir, ("g1.npz", "g1_grad.npy", "g1_loss.json", "g1"))
        if prep_from is None:
            run("hd_geometry.recolor_with_refined_poses", "g1")
            run("hd_geometry.reject_floating_layers")
            run("hd_geometry.fit_mls_surface")
        if not (out / "seed2.npz").is_file():
            run("gaussian.split_by_gradient", "g1", "seed2", 140000)
            _sync_round(out, sync_dir, ("seed2.npz",))
        if not (out / "g2.npz").is_file() or not (out / "g2_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g2", 4400, 896, "seed2", 2, "sharp")
            _sync_round(out, sync_dir, ("g2.npz", "g2_grad.npy", "g2_loss.json", "g2"))
        if not (out / "seed3.npz").is_file():
            run("gaussian.split_by_gradient", "g2", "seed3", 180000)
            _sync_round(out, sync_dir, ("seed3.npz",))
        if not (out / "g3.npz").is_file() or not (out / "g3_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g3", 5600, 1120, "seed3", 2, "sharp")
            _sync_round(out, sync_dir, ("g3.npz", "g3_grad.npy", "g3_loss.json", "g3"))
        if prep_from is None:
            run("hd_geometry.transfer_gaussian_colors")
            run("hd_geometry.select_metric_detail")
            run("hd_geometry.multiscale_consensus")
        if not (out / "g4.npz").is_file():
            run("gaussian.optimize_gaussians", "g4", 5200, 1120, "g3", 2, "sharp")
            _sync_round(
                out,
                sync_dir,
                ("g4_mid.npz", "g4_q3.npz", "g4.npz", "g4_loss.json", "g4_mid", "g4_q3", "g4"),
            )
        tag = _pick_dev_best(out, ("g4_mid", "g4_q3", "g4"), prefer_hdr=True)
    elif mode in ("pro", "hdr", "linear_hdr"):
        if not (out / "g1.npz").is_file() or not (out / "g1_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g1", 2600, 560, "none", 0, mode)
            _sync_round(out, sync_dir, ("g1.npz", "g1_grad.npy", "g1_loss.json", "g1"))
        if prep_from is None:
            run("hd_geometry.recolor_with_refined_poses", "g1")
            run("hd_geometry.reject_floating_layers")
            run("hd_geometry.fit_mls_surface")
        if not (out / "seed2.npz").is_file():
            run("gaussian.split_by_gradient", "g1", "seed2", 160000)
            _sync_round(out, sync_dir, ("seed2.npz",))
        if not (out / "g2.npz").is_file() or not (out / "g2_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g2", 4800, 896, "seed2", 2, mode)
            _sync_round(out, sync_dir, ("g2.npz", "g2_grad.npy", "g2_loss.json", "g2"))
        if not (out / "seed3.npz").is_file():
            run("gaussian.split_by_gradient", "g2", "seed3", 200000)
            _sync_round(out, sync_dir, ("seed3.npz",))
        if not (out / "g3.npz").is_file() or not (out / "g3_grad.npy").is_file():
            run("gaussian.optimize_gaussians", "g3", 6000, 1120, "seed3", 2, mode)
            _sync_round(out, sync_dir, ("g3.npz", "g3_grad.npy", "g3_loss.json", "g3"))
        if prep_from is None:
            run("hd_geometry.transfer_gaussian_colors")
            run("hd_geometry.select_metric_detail")
            run("hd_geometry.multiscale_consensus")
        if not (out / "seed4.npz").is_file():
            run("gaussian.split_by_gradient", "g3", "seed4", 180000)
            _sync_round(out, sync_dir, ("seed4.npz",))
        if not (out / "g4.npz").is_file():
            run("gaussian.optimize_gaussians", "g4", 5600, 1120, "seed4", 2, mode)
            _sync_round(
                out,
                sync_dir,
                ("g4_mid.npz", "g4_q3.npz", "g4.npz", "g4_loss.json", "g4_mid", "g4_q3", "g4"),
            )
        tag = _pick_dev_best(out, ("g4_mid", "g4_q3", "g4"), prefer_hdr=prefer_hdr)
    elif mode == "geolock":
        run("gaussian.optimize_gaussians", "g1", 2600, 512, "none", 0, "geolock")
        run("hd_geometry.recolor_with_refined_poses", "g1")
        run("hd_geometry.reject_floating_layers")
        run("hd_geometry.fit_mls_surface")
        run("gaussian.split_by_gradient", "g1", "seed2", 132000)
        run("gaussian.optimize_gaussians", "g2", 4200, 832, "seed2", 2, "geolock")
        run("gaussian.split_by_gradient", "g2", "seed3", 168000)
        run("gaussian.optimize_gaussians", "g3", 5000, 1120, "seed3", 2, "geolock")
        run("hd_geometry.transfer_gaussian_colors")
        run("hd_geometry.select_metric_detail")
        run("hd_geometry.multiscale_consensus")
        run("gaussian.optimize_gaussians", "g4", 4000, 1120, "g3", 2, "geolock")
        tag = _pick_dev_best(out, ("g4_mid", "g4"))
    else:
        run("gaussian.optimize_gaussians", "g1", 2400, 512, "none", 0, "baseline")
        run("hd_geometry.recolor_with_refined_poses", "g1")
        run("hd_geometry.reject_floating_layers")
        run("hd_geometry.fit_mls_surface")
        run("gaussian.split_by_gradient", "g1", "seed2", 132000)
        run("gaussian.optimize_gaussians", "g2", 3800, 832, "seed2", 1, "baseline")
        run("gaussian.split_by_gradient", "g2", "seed3", 168000)
        run("gaussian.optimize_gaussians", "g3", 4500, 1120, "seed3", 1, "baseline")
        run("hd_geometry.transfer_gaussian_colors")
        run("hd_geometry.select_metric_detail")
        run("hd_geometry.multiscale_consensus")
        run("gaussian.optimize_gaussians", "g4", 3250, 832, "g3", 1, "baseline")
        # Fixed using the original development split. No test-time checkpoint selection.
        tag = "g4_mid"

    run("evaluation.evaluate_hd_geometry", "test", "metric", "mls", "consensus", "E")
    run("evaluation.project_textures", base, layout.texture, "test", "--images")
    run("evaluation.evaluate_checkpoint", tag, "test")
    run("evaluation.evaluate_gs_depth", tag, "test")
    if mode in ("hdr", "sharp", "ablate_hdr_only", "linear_hdr", "ultra"):
        run("evaluation.evaluate_hdr", tag, "test")
    run("visualization.camera_paths", tag)
    run("visualization.render_off_trajectory", tag)
    if mode in ("pro", "hdr", "sharp", "linear_hdr", "ultra"):
        run("hd_geometry.extract_mesh", tag)
    run("visualization.export_gaussian_viewer", tag, "model", "html")
    from room_recon.visualization.render_tour import movie

    movie(out / (tag + ".npz"), base / "clouds/E_expanded.ply", layout.products / "room-tour.mp4")
