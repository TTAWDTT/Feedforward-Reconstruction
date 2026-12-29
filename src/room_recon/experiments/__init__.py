"""Self-contained benchmark and ablation experiment modules for room_recon.

Provides two publishable experiment suites:
  - ``room_recon.experiments.seq104938_benchmark``: strict zero-leakage multi-sequence
    generalization benchmark on Sequence 104938 (Baseline vs GeoLock-LinearHDR + TSDF mesh).
  - ``room_recon.experiments.closed_loop_ab``: closed-loop Feed-Forward A vs B -> 3DGS
    initialization experiment across convergence speed and sparse-view regimes.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = [
    "colorize_depth",
    "compute_laplacian_sharpness",
    "configure_runtime",
    "depth_stats",
    "depth_to_normals",
    "draw_label",
    "init_hdr_compat",
    "is_linear_hdr_compat",
    "load_checkpoint",
    "make_lpips_scorer",
    "photometric_metrics",
    "render_display_rgb_compat",
    "save_checkpoint",
    "score_lpips",
    "splat_full",
    "srgb_to_linear_init_compat",
]

_SPLAT_HAS_NORMAL: bool | None = None
_SPLAT_HAS_LINEAR: bool | None = None


def configure_runtime(run_dir: Path, out_dir: Path):
    """Point room_recon runtime/cache globals to ``run_dir/data`` and clear cached lookups."""
    import room_recon.gaussian.checkpoints as ckpt_mod
    import room_recon.runtime as rt
    import room_recon.sensor.camera_geometry as cam_geo
    import room_recon.sensor.decode_capture as dec
    import room_recon.sensor.fit_extrinsics as fit_ext
    import room_recon.sensor.lidar_odometry as lo

    run_dir = Path(run_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = rt.Paths.for_data(run_dir / "data", run_dir, out_dir)
    rt.paths = layout
    dec.CACHE = Path(layout.cache)
    dec.ROOT = Path(layout.raw)
    ckpt_mod.paths = layout

    for fn in (
        cam_geo.params,
        cam_geo.clock,
        cam_geo.frames,
        cam_geo.exposure,
        cam_geo.imu_camera,
        lo.tr,
        fit_ext.calibration,
    ):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    return layout


def splat_full(
    params,
    cam,
    w: int,
    h: int,
    f: float,
    *,
    blur: float = 0.25,
    debug: bool = False,
    return_alpha: bool = False,
    return_normal: bool = False,
    linear_radiance: bool = False,
):
    """Call ``cuda_rasterizer.splat`` and unpack ``(out, alpha, normal, ids, g)`` safely."""
    global _SPLAT_HAS_NORMAL, _SPLAT_HAS_LINEAR
    from room_recon.gaussian.cuda_rasterizer import splat

    if _SPLAT_HAS_NORMAL is None or _SPLAT_HAS_LINEAR is None:
        sig = inspect.signature(splat)
        _SPLAT_HAS_NORMAL = "return_normal" in sig.parameters
        _SPLAT_HAS_LINEAR = "linear_radiance" in sig.parameters

    kwargs: dict[str, Any] = dict(blur=blur, debug=debug, return_alpha=return_alpha)
    if _SPLAT_HAS_NORMAL:
        kwargs["return_normal"] = return_normal
    if _SPLAT_HAS_LINEAR:
        kwargs["linear_radiance"] = linear_radiance

    res = splat(params, cam, w, h, f, **kwargs)
    out = res[0]
    alpha = None
    normal = None
    ids = None
    g = None
    for item in res[1:]:
        if item is None:
            continue
        if item.ndim == 2 and item.shape == (h, w):
            alpha = item
        elif item.ndim == 3 and item.shape == (h, w, 3):
            normal = item
        elif item.ndim == 1:
            ids = item
        elif item.ndim == 2 and item.shape[1] >= 10:
            g = item
    return out, alpha, normal, ids, g


def init_hdr_compat(t_ref: float, meta=None, linear_space: bool = False) -> dict[str, Any]:
    """Initialize physical HDR parameters using ``hdr_model.init_hdr_params``."""
    from room_recon.gaussian import hdr_model

    hdr = hdr_model.init_hdr_params(t_ref, meta=meta, linear_space=linear_space)
    return {k: (v.detach().clone().contiguous() if hasattr(v, "detach") else v) for k, v in hdr.items()}


def is_linear_hdr_compat(meta_or_hdr) -> bool:
    """Return True if metadata or HDR parameter dict represents native linear-radiance HDR."""
    if not meta_or_hdr:
        return False
    from room_recon.gaussian import hdr_model

    return bool(hdr_model.is_linear_hdr(meta_or_hdr))


def srgb_to_linear_init_compat(rgb_srgb):
    """Convert initial Gaussian sRGB colors in [0, 1] to pre-softplus linear HDR parameters."""
    from room_recon.gaussian import hdr_model
    from room_recon.gaussian.cuda_rasterizer import T

    return T(hdr_model.srgb_to_linear_init(rgb_srgb))


def render_display_rgb_compat(raw_rgb, hdr=None, shutter_s=None, lens_idx: int = 0, ev_shift: float = 0.0):
    """Map raw rasterized RGB/radiance to display sRGB in [0, 1]."""
    from room_recon.gaussian import hdr_model

    return hdr_model.render_display_rgb(
        raw_rgb, hdr=hdr, shutter_s=shutter_s, lens_idx=int(lens_idx), ev_shift=float(ev_shift)
    ).clamp(0.0, 1.0)


def make_lpips_scorer():
    """Instantiate ``evaluate_lpips._LPIPSScorer`` if available, else return None gracefully."""
    try:
        from room_recon.evaluation.evaluate_lpips import _LPIPSScorer

        return _LPIPSScorer()
    except Exception as exc:
        print(f"[warn] _LPIPSScorer unavailable ({exc}); LPIPS will be skipped.", flush=True)
        return None


def score_lpips(scorer, pred_rgb_u8: np.ndarray, ref_rgb_u8: np.ndarray) -> float | None:
    """Evaluate perceptual LPIPS distance between two uint8 RGB images."""
    if scorer is None:
        return None
    for method_name in ("score", "__call__", "compute", "distance"):
        fn = getattr(scorer, method_name, None)
        if not callable(fn):
            continue
        try:
            val = fn(pred_rgb_u8, ref_rgb_u8)
            return float(val.item() if hasattr(val, "item") else val)
        except TypeError:
            try:
                import torch

                p_t = torch.from_numpy(pred_rgb_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
                r_t = torch.from_numpy(ref_rgb_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
                if torch.cuda.is_available():
                    p_t, r_t = p_t.cuda(), r_t.cuda()
                val = fn(p_t, r_t)
                return float(val.item() if hasattr(val, "item") else val)
            except Exception:
                continue
        except Exception:
            continue
    return None


def compute_laplacian_sharpness(img_rgb_u8: np.ndarray) -> float:
    """Compute Laplacian variance sharpness via ``evaluate_lpips.laplacian_sharpness``."""
    try:
        from room_recon.evaluation.evaluate_lpips import laplacian_sharpness

        return float(laplacian_sharpness(img_rgb_u8))
    except Exception:
        gray = cv2.cvtColor(img_rgb_u8, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_checkpoint(path: Path, params, aff, poses, meta: dict[str, Any] | None = None) -> Path:
    """Save a Gaussian checkpoint in the exact ``room_recon.gaussian.checkpoints`` NPZ schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra: dict[str, np.ndarray] = {}
    if meta:
        for key, val in meta.items():
            if val is not None:
                extra[key] = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
    np.savez(
        path,
        n=len(params),
        aff=aff.detach().cpu().numpy(),
        poses=poses.detach().cpu().numpy(),
        **{f"p{i}": v.detach().cpu().numpy() for i, v in enumerate(params)},
        **extra,
    )
    return path


def load_checkpoint(path: Path):
    """Load ``(params, aff, poses, meta)`` from an explicit NPZ checkpoint path."""
    from room_recon.gaussian.cuda_rasterizer import T

    with np.load(Path(path)) as c:
        n = int(c["n"])
        params = [T(c[f"p{i}"]) for i in range(n)]
        aff = T(c["aff"])
        poses = T(c["poses"])
        core = {"n", "aff", "poses", *{f"p{i}" for i in range(n)}}
        meta = {key: T(c[key]) for key in c.files if key not in core}
    return params, aff, poses, meta


def depth_stats(err: np.ndarray) -> dict[str, float | int]:
    """Compute depth accuracy metrics matching ``evaluate_gs_depth.py``."""
    err = np.asarray(err, dtype=np.float64)
    if len(err) == 0:
        return dict(n=0, within05=0.0, within10=0.0, front10=0.0, mae=0.0, medae=0.0, p90=0.0)
    valid = err[err < 100.0]
    return dict(
        n=int(len(err)),
        within05=float((np.abs(err) <= 0.05).mean()),
        within10=float((np.abs(err) <= 0.10).mean()),
        front10=float((err < -0.10).mean()),
        mae=float(np.abs(valid).mean()) if len(valid) else 0.0,
        medae=float(np.median(np.abs(valid))) if len(valid) else 0.0,
        p90=float(np.percentile(np.abs(valid), 90)) if len(valid) else 0.0,
    )


def photometric_metrics(
    pred_rgb_u8: np.ndarray,
    ref_rgb_u8: np.ndarray,
    *,
    scorer=None,
    mask: np.ndarray | None = None,
    inside: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute full-frame (and optionally visibility-masked) PSNR, SSIM, MAE, LPIPS, sharpness."""
    from room_recon.evaluation.heldout_photos import structural

    diff = pred_rgb_u8.astype(np.float32) - ref_rgb_u8.astype(np.float32)
    ssim_map = structural(pred_rgb_u8, ref_rgb_u8)
    full_mse = float(np.mean(diff**2))
    out: dict[str, float | None] = dict(
        psnr=float(10.0 * np.log10(255.0**2 / max(full_mse, 1e-8))),
        ssim=float(ssim_map.mean()),
        mae=float(np.abs(diff).mean()),
        lpips=score_lpips(scorer, pred_rgb_u8, ref_rgb_u8),
        sharpness=compute_laplacian_sharpness(pred_rgb_u8),
    )
    if mask is not None and np.any(mask):
        m_mse = float(np.mean(diff[mask] ** 2))
        out["masked_psnr"] = float(10.0 * np.log10(255.0**2 / max(m_mse, 1e-8)))
        out["masked_mae"] = float(np.abs(diff).mean(-1)[mask].mean())
        if inside is not None and np.any(inside):
            out["masked_ssim"] = float(ssim_map[inside].mean())
        else:
            out["masked_ssim"] = float(ssim_map[mask].mean())
    return out


def depth_to_normals(z_map, fx: float, cam_R=None):
    """Estimate smooth surface normals from a depth map via central differences (NaN-safe).

    Returns ``(normals_cam, normals_world_or_none, valid_mask)`` with shape ``(H, W, 3)`` / ``(H, W)``.
    """
    import torch
    import torch.nn.functional as fn

    h, w = z_map.shape
    device = z_map.device
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=z_map.dtype),
        torch.arange(w, device=device, dtype=z_map.dtype),
        indexing="ij",
    )
    px = (xx - cx) / float(fx) * z_map
    py = (yy - cy) / float(fx) * z_map
    pts = torch.stack([px, py, z_map], dim=-1)

    dp_du = torch.zeros_like(pts)
    dp_dv = torch.zeros_like(pts)
    dp_du[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dp_dv[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n_raw = torch.linalg.cross(dp_du, dp_dv, dim=-1)
    n_sq = (n_raw * n_raw).sum(-1, keepdim=True)
    n_cam = n_raw / torch.sqrt(n_sq + 1e-12)

    with torch.no_grad():
        z_4d = z_map.detach().view(1, 1, h, w)
        z_max3 = fn.max_pool2d(z_4d, 3, stride=1, padding=1).view(h, w)
        z_min3 = -fn.max_pool2d(-z_4d, 3, stride=1, padding=1).view(h, w)
        valid = (z_map > 0.35) & (z_map < 7.8) & ((z_max3 - z_min3) < 0.08) & (n_sq.squeeze(-1) > 1e-10)
        valid[0, :] = False
        valid[-1, :] = False
        valid[:, 0] = False
        valid[:, -1] = False

    n_world = None
    if cam_R is not None:
        n_world = n_cam @ cam_R.detach().T
    return n_cam, n_world, valid


def colorize_depth(z_np: np.ndarray, alpha_np: np.ndarray, z_min: float = 0.4, z_max: float = 7.2) -> np.ndarray:
    """Render a Turbo-colormapped BGR depth visualization with dark unobserved pixels."""
    zn = np.clip((z_np - z_min) / max(1e-6, z_max - z_min), 0.0, 1.0)
    vis = cv2.applyColorMap(np.rint(zn * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[alpha_np <= 0.05] = (20, 20, 20)
    return vis


def draw_label(img_bgr: np.ndarray, text: str, pos: tuple[int, int] = (8, 22), scale: float = 0.50) -> np.ndarray:
    """Draw a high-contrast shadowed label in-place on a BGR uint8 image."""
    cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img_bgr
