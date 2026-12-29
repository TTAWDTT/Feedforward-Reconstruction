"""Dual fixed-exposure and physical-shutter HDR evaluation on the 58 held-out views.

Evaluates both:
  1. canonical: canonical reference-exposure rendering at t = t_ref (apple-to-apple with Baseline/M2/M3).
  2. physical_hdr: forward physical sensor prediction using ONLY the test frame's recorded X5 shutter
     duration (exposure.npy) + lens stream (0 or 1) and the training-learned global CRF.
     Zero test-pixel optimization and zero data leakage.

Transparently supports both legacy canonical-sRGB HDR checkpoints and native linear-radiance HDR
checkpoints. Also renders a 3-bracket virtual EV strip (-1.2 EV | 0.0 EV | +1.2 EV) demonstrating
continuous HDR exposure control and highlight recovery.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from room_recon.evaluation.heldout_photos import RADIUS, render, structural
from room_recon.evaluation.heldout_photos import F as focal
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.gaussian.hdr_model import (
    apply_physical_exposure,
    init_hdr_params,
    is_linear_hdr,
    render_display_rgb,
    summarize_hdr,
    view_shutters,
)
from room_recon.runtime import paths
from room_recon.sensor import camera_geometry, decode_capture
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import camera, shots
from room_recon.visualization.point_cloud_renderer import loadply


def _load_meta_full(ckpt_ref):
    meta = load_meta(ckpt_ref)
    if "hdr_space" not in meta:
        p = ckpt_ref if isinstance(ckpt_ref, Path) else (paths.out / f"{ckpt_ref}.npz")
        if p.is_file():
            with np.load(p) as c:
                if "hdr_space" in c.files:
                    meta["hdr_space"] = T(c["hdr_space"])
    return meta


@torch.no_grad()
def evaluate_hdr(tag, phase="test", *, checkpoint=None, out_file=None, save_images=True, seq_id=None):
    ckpt_ref = Path(checkpoint) if checkpoint is not None else tag
    params = load(ckpt_ref)[0]
    meta = _load_meta_full(ckpt_ref)
    if "hdr_log_gamma" not in meta:
        raise ValueError(f"Checkpoint {ckpt_ref} does not contain trained physical HDR parameters.")
    lin = is_linear_hdr(meta)
    hdr = init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta)
    hdr_info = summarize_hdr(hdr)

    if decode_capture.CACHE != paths.cache:
        decode_capture.CACHE = paths.cache
        camera_geometry.exposure.cache_clear()
        camera_geometry.frames.cache_clear()

    e_ply = paths.base / "clouds/E_expanded.ply"
    x, c = loadply(e_ply) if e_ply.is_file() else (None, None)
    cams = read(paths.holdout / f"{phase}_camera.json")
    refs = np.load(paths.holdout / f"{phase}_ref.npz")["rgb"]
    effective_seq_id = int(seq_id) if seq_id is not None else (cams[0].get("id", 105440) if cams else 105440)
    shutters, _ = view_shutters(cams, seq_id=effective_seq_id)

    dest = Path(out_file) if out_file else (paths.out / f"hdr_eval_{tag}_{phase}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    img_dir = dest.parent / f"hdr_views_{tag}_{phase}"
    if save_images:
        img_dir.mkdir(exist_ok=True)

    rec = []
    for j, (row, ref, sh_s) in enumerate(zip(cams, refs, shutters)):
        key = "%03d_%d" % (row["index"], row["stream"])
        cam = np.asarray(row["pose"], "f")
        if x is not None:
            _, z = render(x, c, cam, focal, RADIUS)
            mask = z < 1.0e5
            inside = (
                cv2.erode(
                    mask.astype("u1"), np.ones((11, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
                )
                > 0
            )
        else:
            mask = np.ones(ref.shape[:2], dtype=bool)
            inside = mask

        raw_t = splat(params, T(cam), 504, 378, focal, linear_radiance=lin)[0][:, :, :3]
        canon_t = render_display_rgb(raw_t, hdr=hdr, shutter_s=None, lens_idx=0)
        phys_t = apply_physical_exposure(raw_t, float(sh_s), int(row["stream"]), hdr, residual=None)

        im_canon = torch.clamp(canon_t * 255 + 0.5, 0, 255).byte().cpu().numpy()
        im_phys = torch.clamp(phys_t * 255 + 0.5, 0, 255).byte().cpu().numpy()

        row_rec = dict(key=key, shutter_ms=float(sh_s * 1000.0), lens=int(row["stream"]))
        for im, prefix in ((im_canon, "canon"), (im_phys, "hdr")):
            diff = im.astype("f") - ref
            row_rec[f"{prefix}_ssim"] = float(structural(im, ref)[inside].mean())
            row_rec[f"{prefix}_full_ssim"] = float(structural(im, ref).mean())
            row_rec[f"{prefix}_mae"] = float(abs(diff).mean(-1)[mask].mean())
            row_rec[f"{prefix}_psnr"] = float(10 * np.log10(255**2 / max(float(np.mean(diff[mask] ** 2)), 1e-12)))
        rec.append(row_rec)

        if save_images and key in ("125_0", "121_0", "027_0", "089_0", "098_0"):
            panel = np.hstack([ref, im_canon, im_phys])[:, :, ::-1].copy()
            for idx_lbl, lbl in enumerate(
                [
                    f"Real {key} ({sh_s*1000:.2f}ms)",
                    f"Canonical PSNR={row_rec['canon_psnr']:.2f}",
                    f"Physical HDR PSNR={row_rec['hdr_psnr']:.2f}",
                ]
            ):
                x0 = idx_lbl * 504 + 10
                cv2.putText(panel, lbl, (x0, 26), 0, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(panel, lbl, (x0, 26), 0, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(img_dir / f"compare_{key}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 96])

    keys_avg = [
        "canon_ssim",
        "canon_full_ssim",
        "canon_mae",
        "canon_psnr",
        "hdr_ssim",
        "hdr_full_ssim",
        "hdr_mae",
        "hdr_psnr",
    ]
    summary = {k: float(np.mean([r[k] for r in rec])) for k in keys_avg}
    summary["wins_psnr_hdr_vs_canon"] = int(sum(r["hdr_psnr"] > r["canon_psnr"] for r in rec))
    summary["wins_mae_hdr_vs_canon"] = int(sum(r["hdr_mae"] < r["canon_mae"] for r in rec))
    summary["wins_ssim_hdr_vs_canon"] = int(sum(r["hdr_ssim"] > r["canon_ssim"] for r in rec))

    # Render a 3-bracket virtual HDR exposure showcase strip (-1.2 EV | 0.0 EV | +1.2 EV) on window & wide shots.
    if save_images:
        bracket_rows = []
        t_ref = float(hdr["hdr_t_ref"].item())
        for s_idx, title in ((14, "window"), (6, "wide")):
            a, b, fov = shots[s_idx]
            m = camera(a, b)
            fx = 640 * 0.5 / np.tan(np.radians(fov / 2))
            base_t = splat(params, m, 640, 360, fx, blur=0.32, linear_radiance=lin)[0][:, :, :3]
            tiles = []
            for ev in (-1.2, 0.0, 1.2):
                adj = apply_physical_exposure(base_t, t_ref, 0, hdr, residual=None, ev_shift=ev)
                im = torch.clamp(adj * 255 + 0.5, 0, 255).byte().cpu().numpy()[:, :, ::-1].copy()
                lbl = f"{title} | {ev:+.1f} EV"
                cv2.putText(im, lbl, (12, 28), 0, 0.72, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(im, lbl, (12, 28), 0, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(im)
            bracket_rows.append(np.hstack(tiles))
        cv2.imwrite(
            str(dest.parent / f"hdr_brackets_{tag}.jpg"),
            np.vstack(bracket_rows),
            [cv2.IMWRITE_JPEG_QUALITY, 96],
        )

    result = dict(tag=str(tag), phase=phase, linear_hdr=bool(lin), hdr_params=hdr_info, summary=summary, views=rec)
    save(dest, result)
    print(f"HDR eval {tag} ({phase}, space={hdr_info['space']}):", summary, flush=True)
    print("Learned physical HDR sensor params:", hdr_info, flush=True)
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) >= 3:
        evaluate_hdr(args[0], args[1], seq_id=int(args[2]))
    else:
        evaluate_hdr(*args)
