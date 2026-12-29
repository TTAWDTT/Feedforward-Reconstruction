import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from room_recon.evaluation.heldout_photos import RADIUS, render, structural
from room_recon.evaluation.heldout_photos import F as focal
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.gaussian.hdr_model import init_hdr_params, is_linear_hdr, render_display_rgb
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.point_cloud_renderer import loadply


def scores(tag, phase="test", *, images=True, checkpoint=None):
    ckpt_ref = checkpoint or tag
    params = load(ckpt_ref)[0]
    meta = load_meta(ckpt_ref)
    hdr = init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta) if "hdr_log_gamma" in meta else None
    lin = is_linear_hdr(meta)
    x, c = loadply(paths.base / "clouds/E_expanded.ply")
    cams = read(paths.holdout / (phase + "_camera.json"))
    refs = np.load(paths.holdout / (phase + "_ref.npz"))["rgb"]
    a = list(
        csv.DictReader((Path(paths.texture) / ("projection_" + phase + ".csv")).open(encoding="utf-8-sig"))
    )
    out = paths.out / (tag + "_" + phase)
    out.mkdir(exist_ok=True)
    rec = []
    raw = []
    for j, (meta, ref) in enumerate(zip(cams, refs)):
        key = "%03d_%d" % (meta["index"], meta["stream"])
        assert a[2 * j]["view"] == a[2 * j + 1]["view"] == key
        cam = np.asarray(meta["pose"], "f")
        old, z = render(x, c, cam, focal, RADIUS)
        mask = z < 1.0e5
        inside = (
            cv2.erode(
                mask.astype("u1"), np.ones((11, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            > 0
        )
        record = dict(
            key=key,
            area=float(mask.mean()),
            projected_mae=float(a[2 * j + 1]["mae"]),
            projected_ssim=float(a[2 * j + 1]["ssim"]),
        )
        frame = splat(params, T(cam), 504, 378, focal, linear_radiance=lin)[0][:, :, :3]
        frame = render_display_rgb(frame, hdr=hdr)
        actual = torch.clamp(frame * 255 + 0.5, 0, 255).byte().cpu().numpy()
        raw.append(actual)
        for im, k in [(old, "E"), (actual, "GS")]:
            diff = im.astype("f") - ref
            record[k + "_ssim"] = float(structural(im, ref)[inside].mean())
            record[k + "_mae"] = float(abs(diff).mean(-1)[mask].mean())
            record[k + "_psnr"] = float(10 * np.log10(255**2 / np.mean(diff[mask] ** 2)))
            record[k + "_full_ssim"] = float(structural(im, ref).mean())
            if images:
                cv2.imwrite(
                    str(out / (key + "_" + k + ".jpg")), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97]
                )
        assert abs(record["E_ssim"] - float(a[2 * j]["ssim"])) < 1e-4
        if images:
            cv2.imwrite(str(out / (key + "_real.jpg")), ref[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
        rec.append(record)
    res = {k: float(np.mean([r[k] for r in rec])) for k in rec[0] if k != "key"}
    for k in ["projected", "E"]:
        res["wins_ssim_" + k] = sum(r["GS_ssim"] > r[k + "_ssim"] for r in rec)
        res["wins_mae_" + k] = sum(r["GS_mae"] < r[k + "_mae"] for r in rec)
    save(out / "summary.json", dict(tag=tag, phase=phase, results=res, views=rec))
    np.savez_compressed(out / "raw.npz", rgb=np.stack(raw))
    with (out / "scores.csv").open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rec[0])
        w.writeheader()
        w.writerows(rec)
    print(tag, phase, res)


if __name__ == "__main__":
    scores(*sys.argv[1:])
