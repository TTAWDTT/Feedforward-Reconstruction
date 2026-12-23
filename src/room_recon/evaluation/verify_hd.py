"""Compare archived RGB arrays and reconstructed depth from three PLY exports."""


def verify():
    import cv2
    import numpy as np

    from room_recon.evaluation.evaluate_hd_geometry import validate
    from room_recon.evaluation.heldout_photos import RADIUS, render, structural
    from room_recon.evaluation.heldout_photos import F as focal
    from room_recon.evaluation.verify_feedforward import near
    from room_recon.runtime import digest, paths
    from room_recon.sensor.decode_capture import read
    from room_recon.visualization.point_cloud_renderer import loadply

    e = paths.products / "results"
    cams = read(paths.holdout / "test_camera.json")
    refs = np.load(paths.holdout / "test_ref.npz")["rgb"]
    m = read(e / "training_views.json")
    forbidden = set(
        read(paths.holdout / "test.json")["indices"] + read(paths.holdout / "dev.json")["indices"]
    )
    assert len(m) == 327 and not forbidden.intersection(v["index"] for v in m)
    assert len(forbidden) == 44 and len(set(v["index"] for v in m)) == 104
    assert len({(r["index"], r["lens"]) for r in m}) == 161
    result = read(e / "summary.json")
    predicted = np.load(e / "raw.npz")["rgb"]
    assert refs.shape == predicted.shape == (58, 378, 504, 3)
    tri = read(paths.products / "results/model.json")
    assert tri["sha256"] == digest(paths.products / "Room_GS.ply")
    x, c = loadply(paths.base / "clouds/E_expanded.ply")
    for meta, r, ref, img in zip(cams, result["views"], refs, predicted):
        assert r["key"] == "%03d_%d" % (meta["index"], meta["stream"])
        _, z = render(x, c, np.asarray(meta["pose"], "f"), focal, RADIUS)
        mask = z < 1.0e5
        inside = (
            cv2.erode(
                mask.astype("u1"), np.ones((11, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            > 0
        )
        d = img.astype("f") - ref
        near(
            r,
            dict(
                GS_ssim=structural(img, ref)[inside].mean(),
                GS_mae=abs(d).mean(-1)[mask].mean(),
                GS_psnr=10 * np.log10(255**2 / (d[mask] ** 2).mean()),
            ),
            r["key"],
            2.0e-4,
        )
    for k in result["views"][0]:
        if k != "key":
            near(np.mean([r[k] for r in result["views"]]), result["results"][k], k)
    print("PASS: disjoint training views, Gaussian metrics on 58 frames")
    del x, c, predicted, refs
    validate("test", ["metric", "mls", "consensus"], images=False)
    for group in ("metric", "mls", "consensus"):
        near(
            read(paths.out / "geo_test" / (group + ".json")),
            read(e / "geo_test" / (group + ".json")),
            group,
            2.0e-4,
        )
    print("PASS: all three geometry exports")
