"""Paper-grade photometric, perceptual (LPIPS), sharpness, depth, and multi-view geometry evaluation.

Evaluates a 3DGS checkpoint on held-out views (both canonical and physical-HDR if HDR metadata is
present) using:
  - SSIM, Full-SSIM, MAE, PSNR, LPIPS (AlexNet via lpips, or torchvision VGG16/AlexNet cosine fallback),
    and Laplacian sharpness variance.
  - Rendered 3DGS depth accuracy against held-out LiDAR depth maps (within05, within10, front10,
    mae, medae, p90, mean_alpha).
  - Multi-view depth consistency across 6 off-trajectory stereo baseline pairs (+0.25 m lateral shift).
"""

import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as fn

from room_recon.evaluation.evaluate_gs_depth import _depth_stats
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
from room_recon.runtime import Paths
from room_recon.sensor import camera_geometry, decode_capture
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import camera, unit
from room_recon.visualization.point_cloud_renderer import loadply
from room_recon.visualization.render_off_trajectory import OFF_TRAJ_SHOTS


class _LPIPSScorer:
    """Perceptual LPIPS scorer preferring lpips(net='alex') with clean torchvision cosine fallback."""

    def __init__(self, device=None):
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backend = "unavailable"
        self.model = None
        self._slices = None
        self._mean = None
        self._std = None

        try:
            import lpips  # type: ignore

            net = lpips.LPIPS(net="alex").to(self.device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.model = net
            self.backend = "lpips_alex"
            return
        except Exception:
            pass

        try:
            import torchvision.models as tv_models  # type: ignore

            net = None
            tap_layers = None
            backend_name = None
            try:
                weights = getattr(tv_models, "VGG16_Weights", None)
                net = (
                    tv_models.vgg16(weights=weights.DEFAULT).features
                    if weights is not None
                    else tv_models.vgg16(pretrained=True).features
                )
                tap_layers = (3, 8, 15, 22, 29)
                backend_name = "torchvision_vgg16_cosine"
            except Exception:
                weights = getattr(tv_models, "AlexNet_Weights", None)
                net = (
                    tv_models.alexnet(weights=weights.DEFAULT).features
                    if weights is not None
                    else tv_models.alexnet(pretrained=True).features
                )
                tap_layers = (1, 4, 7, 9, 11)
                backend_name = "torchvision_alexnet_cosine"

            net = net.to(self.device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            slices = []
            prev = 0
            for idx in tap_layers:
                slices.append(torch.nn.Sequential(*list(net.children())[prev : idx + 1]))
                prev = idx + 1
            self._slices = torch.nn.ModuleList(slices).to(self.device).eval()
            self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            self.backend = backend_name
            return
        except Exception as exc:
            warnings.warn(
                f"Neither lpips nor pretrained torchvision VGG16/AlexNet is available ({exc}); LPIPS will be None.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _to_tensor_01(self, img):
        if isinstance(img, torch.Tensor):
            t = img.to(self.device, dtype=torch.float32)
            if t.ndim == 3 and t.shape[-1] == 3:
                t = t.permute(2, 0, 1).unsqueeze(0)
            elif t.ndim == 3:
                t = t.unsqueeze(0)
            if t.max() > 1.5:
                t = t / 255.0
            return t.clamp(0.0, 1.0)
        arr = np.asarray(img)
        t = torch.from_numpy(arr.copy()).to(self.device, dtype=torch.float32)
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        if arr.dtype == np.uint8 or t.max() > 1.5:
            t = t / 255.0
        return t.clamp(0.0, 1.0)

    @torch.no_grad()
    def score(self, pred_rgb, ref_rgb):
        """Return scalar perceptual distance (lower is better), or None if unavailable."""
        if self.backend == "unavailable":
            return None
        t_pred = self._to_tensor_01(pred_rgb)
        t_ref = self._to_tensor_01(ref_rgb)
        if self.model is not None:
            val = self.model(t_pred * 2.0 - 1.0, t_ref * 2.0 - 1.0)
            return float(val.mean().item())
        x = (t_pred - self._mean) / self._std
        y = (t_ref - self._mean) / self._std
        dist = 0.0
        for block in self._slices:
            x = block(x)
            y = block(y)
            xn = fn.normalize(x, dim=1, eps=1e-8)
            yn = fn.normalize(y, dim=1, eps=1e-8)
            dist += float((1.0 - (xn * yn).sum(dim=1)).mean().item())
        return dist / len(self._slices)


def laplacian_sharpness(rgb_uint8) -> float:
    """Measure edge sharpness via the variance of the 2D grayscale Laplacian."""
    arr = np.asarray(rgb_uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@torch.no_grad()
def multiview_depth_consistency(params, linear_radiance=False, hdr=None):
    """Evaluate 3D depth consistency across 6 off-trajectory +0.25m lateral stereo pairs."""
    lin = bool(linear_radiance) or is_linear_hdr(hdr)
    w, h = 640, 360
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    yy, xx = torch.meshgrid(
        torch.arange(h, device="cuda", dtype=torch.float32),
        torch.arange(w, device="cuda", dtype=torch.float32),
        indexing="ij",
    )

    all_errors = []
    for _name, a, b, fov in OFF_TRAJ_SHOTS:
        a_np = np.asarray(a, dtype=np.float64)
        b_np = np.asarray(b, dtype=np.float64)
        fwd = unit(b_np - a_np)
        right = unit(np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64)))
        a_b = a_np + 0.25 * right

        cam_a = camera(a_np, b_np)
        cam_b = camera(a_b, b_np)
        fx = float(w * 0.5 / np.tan(np.radians(fov / 2.0)))

        out_a, alpha_a, _, _ = splat(params, cam_a, w, h, fx, blur=0.32, return_alpha=True, linear_radiance=lin)
        out_b, alpha_b, _, _ = splat(params, cam_b, w, h, fx, blur=0.32, return_alpha=True, linear_radiance=lin)

        z_a = out_a[:, :, 3] / alpha_a.clamp_min(1e-3)
        z_b = out_b[:, :, 3] / alpha_b.clamp_min(1e-3)

        valid_a = (alpha_a > 0.75) & (z_a > 0.35) & (z_a < 7.8)
        if not bool(valid_a.any()):
            continue

        z_va = z_a[valid_a]
        x_ca = (xx[valid_a] - cx) * z_va / fx
        y_ca = (yy[valid_a] - cy) * z_va / fx
        p_cam_a = torch.stack([x_ca, y_ca, z_va], dim=-1)

        r_a = cam_a[:3, :3]
        t_a = cam_a[:3, 3]
        p_world = t_a + p_cam_a @ r_a.T

        r_b = cam_b[:3, :3]
        t_b = cam_b[:3, 3]
        p_cam_b = (p_world - t_b) @ r_b
        z_a_in_b = p_cam_b[:, 2]

        in_front = z_a_in_b > 0.35
        if not bool(in_front.any()):
            continue
        p_cam_b = p_cam_b[in_front]
        z_a_in_b = z_a_in_b[in_front]

        u_b = torch.round(p_cam_b[:, 0] * (fx / z_a_in_b) + cx).long()
        v_b = torch.round(p_cam_b[:, 1] * (fx / z_a_in_b) + cy).long()
        in_bounds = (u_b >= 0) & (u_b < w) & (v_b >= 0) & (v_b < h)
        if not bool(in_bounds.any()):
            continue

        u_b = u_b[in_bounds]
        v_b = v_b[in_bounds]
        z_a_in_b = z_a_in_b[in_bounds]

        ab_samp = alpha_b[v_b, u_b]
        zb_samp = z_b[v_b, u_b]
        covis = (ab_samp > 0.75) & (zb_samp > 0.35) & (zb_samp < 7.8)
        if bool(covis.any()):
            err = (z_a_in_b[covis] - zb_samp[covis]).abs().cpu().numpy()
            all_errors.append(err)

    if not all_errors:
        return dict(
            pairs=len(OFF_TRAJ_SHOTS),
            n_covisible=0,
            within_2cm=0.0,
            within_5cm=0.0,
            medae_cm=0.0,
            mae_cm=0.0,
        )

    cat = np.concatenate(all_errors)
    return dict(
        pairs=len(OFF_TRAJ_SHOTS),
        n_covisible=int(len(cat)),
        within_2cm=float((cat <= 0.02).mean()),
        within_5cm=float((cat <= 0.05).mean()),
        medae_cm=float(np.median(cat) * 100.0),
        mae_cm=float(np.mean(cat) * 100.0),
    )


def _load_meta_full(ckpt_path):
    meta = load_meta(ckpt_path)
    if "hdr_space" not in meta and isinstance(ckpt_path, Path) and ckpt_path.is_file():
        with np.load(ckpt_path) as c:
            if "hdr_space" in c.files:
                meta["hdr_space"] = T(c["hdr_space"])
    return meta


def _image_metrics(im, ref, mask, inside, scorer):
    diff = im.astype(np.float32) - ref.astype(np.float32)
    mse = float(np.mean(diff[mask] ** 2))
    return dict(
        ssim=float(structural(im, ref)[inside].mean()),
        full_ssim=float(structural(im, ref).mean()),
        mae=float(np.abs(diff).mean(-1)[mask].mean()),
        psnr=float(10.0 * np.log10(255.0**2 / max(mse, 1e-12))),
        lpips=scorer.score(im, ref),
        laplacian=laplacian_sharpness(im),
    )


def _aggregate_photo(rows, prefix):
    out = {}
    for metric in ("ssim", "full_ssim", "mae", "psnr", "laplacian"):
        out[metric] = float(np.mean([r[f"{prefix}_{metric}"] for r in rows]))
    lp_vals = [r[f"{prefix}_lpips"] for r in rows if r[f"{prefix}_lpips"] is not None]
    out["lpips"] = float(np.mean(lp_vals)) if lp_vals else None
    return out


@torch.no_grad()
def evaluate_full(checkpoint, run_dir, out_file=None, phase="test", seq_id=105440):
    """Run full photometric, LPIPS, sharpness, LiDAR depth, and multi-view consistency evaluation."""
    import room_recon.runtime as rt

    ckpt_path = Path(checkpoint).expanduser().resolve()
    run_path = Path(run_dir).expanduser().resolve()
    cache_dir = (run_path / "data") if (run_path / "data").is_dir() else (run_path / "reproduce/data")
    holdout_dir = cache_dir / "holdout"
    out_parent = Path(out_file).expanduser().resolve().parent if out_file else ckpt_path.parent

    layout = Paths.for_data(cache_dir, run_path, out_parent)
    rt.paths = layout
    if decode_capture.CACHE != cache_dir:
        decode_capture.CACHE = cache_dir
        camera_geometry.exposure.cache_clear()
        camera_geometry.frames.cache_clear()

    params = load(ckpt_path)[0]
    meta = _load_meta_full(ckpt_path)
    lin = is_linear_hdr(meta)
    hdr = init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta) if "hdr_log_gamma" in meta else None

    cams = read(holdout_dir / f"{phase}_camera.json")
    refs = np.load(holdout_dir / f"{phase}_ref.npz")["rgb"]
    ranges_file = holdout_dir / f"{phase}_ranges.npz"
    ranges = np.load(ranges_file)["depth"] if ranges_file.is_file() else None

    e_ply = run_path / "clouds/E_expanded.ply"
    x_ply, c_ply = loadply(e_ply) if e_ply.is_file() else (None, None)

    effective_seq_id = cams[0].get("id", seq_id) if (cams and seq_id == 105440) else seq_id
    shutters, _ = view_shutters(cams, seq_id=effective_seq_id)
    scorer = _LPIPSScorer()

    per_view = []
    all_depth_errors = []
    mean_alphas = []
    ref_laps = []

    for j, (row, ref, sh_s) in enumerate(zip(cams, refs, shutters)):
        key = "%03d_%d" % (row["index"], row["stream"])
        cam = np.asarray(row["pose"], dtype=np.float32)
        h_img, w_img = ref.shape[:2]
        fx = float(focal) if (w_img, h_img) == (504, 378) else float(Kmat(w_img, h_img, 101)[0, 0])

        if x_ply is not None and (w_img, h_img) == (504, 378):
            _, z_ply = render(x_ply, c_ply, cam, focal, RADIUS)
            mask = z_ply < 1.0e5
            inside = (
                cv2.erode(
                    mask.astype("u1"), np.ones((11, 11), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
                )
                > 0
            )
        else:
            mask = np.ones((h_img, w_img), dtype=bool)
            inside = mask

        out, alpha, _, _ = splat(params, T(cam), w_img, h_img, fx, return_alpha=True, linear_radiance=lin)
        raw_t = out[:, :, :3]
        canon_t = render_display_rgb(raw_t, hdr=hdr, shutter_s=None, lens_idx=0)
        im_canon = torch.clamp(canon_t * 255.0 + 0.5, 0.0, 255.0).byte().cpu().numpy()

        ref_lap = laplacian_sharpness(ref)
        ref_laps.append(ref_lap)
        canon_m = _image_metrics(im_canon, ref, mask, inside, scorer)

        rec = dict(
            key=key,
            shutter_ms=float(sh_s * 1000.0),
            lens=int(row["stream"]),
            ref_laplacian=ref_lap,
            **{f"canon_{k}": v for k, v in canon_m.items()},
        )

        if hdr is not None:
            phys_t = apply_physical_exposure(raw_t, float(sh_s), int(row["stream"]), hdr, residual=None)
            im_phys = torch.clamp(phys_t * 255.0 + 0.5, 0.0, 255.0).byte().cpu().numpy()
            phys_m = _image_metrics(im_phys, ref, mask, inside, scorer)
            for k, v in phys_m.items():
                rec[f"hdr_{k}"] = v

        a_np = alpha.cpu().numpy()
        z_raw = out[:, :, 3].cpu().numpy()
        z_pred = np.where(a_np > 0.05, z_raw / np.maximum(a_np, 1e-3), 1e6)
        mean_alpha = float(a_np.mean())
        mean_alphas.append(mean_alpha)
        rec["mean_alpha"] = mean_alpha

        if ranges is not None:
            z_gt = ranges[j]
            dmask = z_gt > 0
            err = (z_pred - z_gt)[dmask]
            if len(err):
                all_depth_errors.append(err)
                rec["depth"] = _depth_stats(err)
            else:
                rec["depth"] = dict(n=0)

        per_view.append(rec)

    canon_summary = _aggregate_photo(per_view, "canon")
    canon_summary["ref_laplacian"] = float(np.mean(ref_laps)) if ref_laps else 0.0
    phys_summary = _aggregate_photo(per_view, "hdr") if hdr is not None else None

    if all_depth_errors:
        depth_summary = _depth_stats(np.concatenate(all_depth_errors))
        depth_summary["mean_alpha"] = float(np.mean(mean_alphas))
    else:
        depth_summary = dict(mean_alpha=float(np.mean(mean_alphas)) if mean_alphas else 0.0)

    mv_depth = multiview_depth_consistency(params, linear_radiance=lin, hdr=hdr)

    result = dict(
        checkpoint=str(ckpt_path),
        run_dir=str(run_path),
        phase=phase,
        seq_id=effective_seq_id,
        n_views=len(cams),
        linear_hdr=bool(lin),
        lpips_backend=scorer.backend,
        hdr_params=summarize_hdr(hdr) if hdr is not None else None,
        canonical=canon_summary,
        physical_hdr=phys_summary,
        depth=depth_summary,
        mv_depth_consistency=mv_depth,
        views=per_view,
    )

    if out_file is not None:
        dest = Path(out_file).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        save(dest, result)

    print(
        f"Full eval {ckpt_path.stem} ({phase}, lin_hdr={lin}, lpips={scorer.backend}):\n"
        f"  canonical: {canon_summary}\n"
        f"  physical_hdr: {phys_summary}\n"
        f"  depth: {depth_summary}\n"
        f"  mv_depth_consistency: {mv_depth}",
        flush=True,
    )
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2:
        raise SystemExit(
            "Usage: python -m room_recon.evaluation.evaluate_lpips <checkpoint> <run_dir> [out_json] [seq_id]"
        )
    ckpt_arg = args[0]
    run_arg = args[1]
    out_arg = args[2] if len(args) >= 3 and args[2] else None
    seq_arg = int(args[3]) if len(args) >= 4 else 105440
    evaluate_full(ckpt_arg, run_arg, out_file=out_arg, seq_id=seq_arg)
