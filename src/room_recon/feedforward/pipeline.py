"""Run the forward-only A/B pair, optional auxiliary scans and independent repeat."""

from dataclasses import replace

from room_recon.runtime import Paths, paths

SEQUENCES = ("105440", "104318", "104938")


def reconstruct(args):
    out = args.out
    layout = Paths.for_data(out / "data", out, out, model=args.model)
    if args.task == "from-cache":
        layout.run("sensor.reuse_decoded_cache", args.cache)
    else:
        layout = replace(layout, raw=args.raw)
        layout.run("sensor.decode_capture", *SEQUENCES)
    run = layout.run
    run("sensor.synchronize_clocks")
    if args.task == "from-raw":
        run("sensor.select_keyframes", *SEQUENCES)
    run("sensor.lidar_odometry", *SEQUENCES)
    run("sensor.fit_extrinsics", "104318", "fit", "104938")
    run("sensor.validate_extrinsics", layout.cache / "104938/check.json")

    run("feedforward.split_views")
    run("feedforward.add_lower_views")
    run("feedforward.repeat_sequence_views")
    run("sensor.build_scan_reference")
    run("sensor.register_camera_poses")
    run(
        "feedforward.mapanything_inference",
        "a20:mid:504:rgb",
        "b20:mid:504:clean",
        "a01:core:448:rgb",
        "b01:core:448:raw",
    )
    run("evaluation.compare_rgb_sparse", out / "evidence", "main", "a20", "b20")
    run("evaluation.compare_rgb_sparse", out / "evidence", "short", "a01", "b01")
    if args.showcase:
        run("feedforward.sample_off_axis_views", "rear", "front")
        run("feedforward.reconstruct_scan_guided")
    run("feedforward.pipeline", "with-scan" if args.showcase else "pair")
    if args.showcase:
        run("feedforward.augment_scan_coverage")
        run("feedforward.generate_vertical_crops", "crop", "infer")
        run("feedforward.expanded_scene", "build", out, out)
        run("feedforward.expanded_scene", "collect", out)
    repeat = replace(layout, pool=layout.cache / "replica", runs=layout.cache / "runs2")
    views = ",".join(map(str, range(32)))
    repeat.run("feedforward.mapanything_inference", f"a2:{views}:504:rgb", f"b2:{views}:504:clean")
    repeat.run("evaluation.compare_rgb_sparse", out / "evidence", "replica", "a2", "b2", "--depth-only")


def export_pair(out, placement, scan):
    from room_recon.feedforward.export_aligned_clouds import clouds
    from room_recon.feedforward.tsdf_fusion import fuse

    for name in ("a20", "b20"):
        fuse(name, step=0.012, tau=0.14, suffix="_fine")
    clouds(out, placement, scan)


if __name__ == "__main__":
    import sys

    export_pair(paths.out, None, sys.argv[1] == "with-scan")
