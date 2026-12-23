"""Run scan-assisted geometry, four optimization rounds and presentation exports."""

from room_recon.runtime import Paths


def train(base, model, out):
    layout = Paths.for_data(base / "data", base, out, model=model)
    layout.products.mkdir()
    run = layout.run
    run("gaussian.cuda_rasterizer")
    run("hd_geometry.prepare_scan_support")
    run("gaussian.augment_training_views")
    run("hd_geometry.infer_840px_groups", 840, 22)
    run("hd_geometry.fuse_840px_depth")
    run("hd_geometry.colorize_gaussian_seeds")
    run("gaussian.optimize_gaussians", "g1", 2400, 512, "none", 0)
    run("hd_geometry.recolor_with_refined_poses", "g1")
    run("hd_geometry.reject_floating_layers")
    run("hd_geometry.fit_mls_surface")
    run("gaussian.split_by_gradient", "g1", "seed2", 132000)
    run("gaussian.optimize_gaussians", "g2", 3800, 832, "seed2", 1)
    run("gaussian.split_by_gradient", "g2", "seed3", 168000)
    run("gaussian.optimize_gaussians", "g3", 4500, 1120, "seed3", 1)
    run("hd_geometry.transfer_gaussian_colors")
    run("hd_geometry.select_metric_detail")
    run("hd_geometry.multiscale_consensus")
    run("gaussian.optimize_gaussians", "g4", 3250, 832, "g3", 1)

    # Fixed using the original development split. No test-time checkpoint selection.
    tag = "g4_mid"
    run("evaluation.evaluate_hd_geometry", "test", "metric", "mls", "consensus", "E")
    run("evaluation.project_textures", base, layout.texture, "test", "--images")
    run("evaluation.evaluate_checkpoint", tag, "test")
    run("visualization.camera_paths", tag)
    run("visualization.export_gaussian_viewer", tag, "model", "html")
    from room_recon.visualization.render_tour import movie

    movie(out / f"{tag}.npz", base / "clouds/E_expanded.ply", layout.products / "room-tour.mp4")
