"""Physical-shutter linear radiance exposure and global CRF transfer model for Insta360 X5.

Supports both:
  1. Legacy canonical sRGB mode (hdr_space == 0 or absent): maps canonical reference-exposure sRGB
     (at t = t_ref) into linear physical radiance space, scales by the camera's exact recorded
     shutter ratio (t / t_ref)^beta and calibrated per-lens gain, applies a smooth Filmic/Reinhard
     highlight shoulder, and maps back to sRGB. At t = t_ref with zero lens offset/residual, the
     transform is an exact mathematical identity on [0, 1].
  2. Native linear-radiance HDR mode (hdr_space > 0.5): Gaussians radiate strictly non-negative
     unbounded linear HDR radiance directly inside splat.cu (via softplus(beta=8.0)), scaled by
     physical shutter exposure and tone-mapped to display sRGB without round-tripping through sRGB.
"""

import numpy as np
import torch
import torch.nn.functional as fn

from room_recon.gaussian.cuda_rasterizer import T
from room_recon.sensor.camera_geometry import exposure, frames

HDR_KEYS = (
    "hdr_log_gamma",
    "hdr_beta",
    "hdr_log_shoulder",
    "hdr_lens_gain",
    "hdr_lens_bias",
    "hdr_t_ref",
    "hdr_space",
)


def is_linear_hdr(meta_or_hdr) -> bool:
    """Return True iff metadata or HDR parameter dict uses native linear-radiance HDR space."""
    if not meta_or_hdr or "hdr_space" not in meta_or_hdr:
        return False
    val = meta_or_hdr["hdr_space"]
    if hasattr(val, "reshape"):
        return float(val.reshape(-1)[0].item()) > 0.5
    return float(val) > 0.5


def view_shutters(views, seq_id=105440):
    """Return physical X5 shutter duration in seconds for each view dict (using row['index'])."""
    if not views:
        return np.zeros(0, dtype=np.float32), 1.0
    cache = {}
    out = []
    for r in views:
        sid = r.get("id", seq_id)
        if sid is None:
            sid = seq_id
        if sid not in cache:
            try:
                cache[sid] = (exposure(sid), frames(sid))
            except Exception:
                cache[sid] = None
        pair = cache[sid]
        if pair is None:
            out.append(np.nan)
            continue
        ex, fr = pair
        idx = int(r["index"])
        if 0 <= idx < len(fr):
            raw_frame = int(fr[idx, 0])
            sh = float(ex[raw_frame, 1]) if 0 <= raw_frame < len(ex) else 0.0
        else:
            sh = 0.0
        out.append(sh if sh > 1e-6 else np.nan)
    arr = np.array(out, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.ones(len(views), dtype=np.float32), 1.0
    t_ref = float(np.median(arr[valid]))
    arr = np.where(valid, arr, t_ref)
    return arr.astype(np.float32), t_ref


def init_hdr_params(t_ref, meta=None, linear_space=False):
    """Create or restore the global learnable physical camera response parameters."""
    if meta and "hdr_log_gamma" in meta:
        if "hdr_space" in meta:
            hdr_space = meta["hdr_space"].clone().detach()
        else:
            ref_t = meta["hdr_log_gamma"]
            hdr_space = torch.tensor([0.0], dtype=ref_t.dtype, device=ref_t.device)
        return dict(
            hdr_log_gamma=meta["hdr_log_gamma"].clone().detach(),
            hdr_beta=meta["hdr_beta"].clone().detach(),
            hdr_log_shoulder=meta["hdr_log_shoulder"].clone().detach(),
            hdr_lens_gain=meta["hdr_lens_gain"].clone().detach(),
            hdr_lens_bias=meta["hdr_lens_bias"].clone().detach(),
            hdr_t_ref=meta["hdr_t_ref"].clone().detach(),
            hdr_space=hdr_space,
        )
    return dict(
        hdr_log_gamma=T([np.log(2.2)]),
        hdr_beta=T([1.0]),
        hdr_log_shoulder=T([-2.0]),  # softplus(-2.0) ~= 0.127 highlight shoulder
        hdr_lens_gain=T(np.zeros((2, 3), dtype=np.float32)),
        hdr_lens_bias=T(np.zeros((2, 3), dtype=np.float32)),
        hdr_t_ref=T([float(t_ref)]),
        hdr_space=T([1.0 if linear_space else 0.0]),
    )


def learnable_hdr_tensors(hdr):
    return [
        hdr["hdr_log_gamma"],
        hdr["hdr_beta"],
        hdr["hdr_log_shoulder"],
        hdr["hdr_lens_gain"],
        hdr["hdr_lens_bias"],
    ]


def srgb_to_linear_init(rgb_srgb, gamma=2.2, shoulder=0.127, beta=8.0):
    """Convert sRGB [0, 1] (numpy or torch) into pre-softplus(beta=8.0) initial linear HDR parameters.

    Applies exact inverse Reinhard (lin = c^gamma; rad = lin / clamp_min(1 + s * (1 - lin), 0.12))
    followed by numerically stable inverse softplus so step 0 matches the sRGB seed immediately.
    """
    if isinstance(rgb_srgb, torch.Tensor):
        c = rgb_srgb.clamp(1e-4, 1.0)
        lin = c.pow(gamma)
        denom = (1.0 + shoulder * (1.0 - lin)).clamp_min(0.12)
        rad = (lin / denom).clamp_min(1e-5)
        return rad + torch.log((-torch.expm1(-beta * rad)).clamp_min(1e-12)) / beta
    c = np.clip(np.asarray(rgb_srgb, dtype=np.float32), 1e-4, 1.0)
    lin = np.power(c, np.float32(gamma))
    denom = np.maximum(1.0 + np.float32(shoulder) * (1.0 - lin), np.float32(0.12))
    rad = np.maximum(lin / denom, np.float32(1e-5))
    b = np.float32(beta)
    out = rad + np.log(np.maximum(-np.expm1(-b * rad), np.float32(1e-12))) / b
    return out.astype(np.float32)


def apply_physical_exposure(col_canon, shutter_s, lens_idx, hdr, residual=None, ev_shift=0.0):
    """Map canonical sRGB or native linear HDR rendering to physical shutter exposure + lens calibration."""
    gamma = hdr["hdr_log_gamma"].exp().clamp(1.5, 3.0)
    beta = hdr["hdr_beta"].clamp(0.15, 2.5)
    shld = fn.softplus(hdr["hdr_log_shoulder"]).clamp(0.0, 2.0)
    t_ref = hdr["hdr_t_ref"].clamp_min(1e-6)

    # Zero-mean constrain per-lens gain and bias across the two X5 lenses so canonical stays unbiased.
    lg = hdr["hdr_lens_gain"] - hdr["hdr_lens_gain"].mean(0, keepdim=True)
    lb = hdr["hdr_lens_bias"] - hdr["hdr_lens_bias"].mean(0, keepdim=True)

    if is_linear_hdr(hdr):
        rad = col_canon.clamp_min(1e-5)
    else:
        c_pos = col_canon.clamp(1e-4, 1.15)
        lin_base = c_pos.pow(gamma)
        # Exact inverse of normalized Reinhard tm(y) = y * (1 + s) / (1 + s * y) on [0, 1].
        denom = (1.0 + shld * (1.0 - lin_base.clamp_max(1.0))).clamp_min(0.12)
        rad = lin_base / denom

    ratio = torch.as_tensor(shutter_s, dtype=col_canon.dtype, device=col_canon.device) / t_ref
    ratio = ratio.clamp(0.15, 6.0)
    ev_mul = 2.0 ** float(ev_shift)
    gain = ratio.pow(beta) * ev_mul * lg[int(lens_idx)].clamp(-0.25, 0.25).exp()
    if residual is not None:
        gain = gain * residual[:3].exp()

    exposed = (rad * gain).clamp_min(1e-5)
    tm = exposed * (1.0 + shld) / (1.0 + shld * exposed)
    out = tm.clamp(1e-5, 1.5).pow(1.0 / gamma) + lb[int(lens_idx)].clamp(-0.04, 0.04)
    if residual is not None:
        out = out + residual[3:]
    return out


def render_display_rgb(raw_rgb, hdr=None, shutter_s=None, lens_idx=0, ev_shift=0.0):
    """Convert raw splat RGB (sRGB or linear HDR radiance) into display sRGB."""
    if hdr is None:
        return raw_rgb
    t_s = float(hdr["hdr_t_ref"].item()) if shutter_s is None else float(shutter_s)
    if is_linear_hdr(hdr):
        return apply_physical_exposure(raw_rgb, t_s, lens_idx, hdr, residual=None, ev_shift=ev_shift)
    if shutter_s is not None or abs(ev_shift) > 1e-6:
        return apply_physical_exposure(raw_rgb, t_s, lens_idx, hdr, residual=None, ev_shift=ev_shift)
    return raw_rgb


def hdr_reg_loss(hdr):
    """Gentle physical prior keeping CRF smooth and lens calibration tightly bounded."""
    lg = hdr["hdr_lens_gain"] - hdr["hdr_lens_gain"].mean(0, keepdim=True)
    lb = hdr["hdr_lens_bias"] - hdr["hdr_lens_bias"].mean(0, keepdim=True)
    return (
        0.02 * (hdr["hdr_log_gamma"] - np.log(2.2)).square().sum()
        + 0.005 * (hdr["hdr_beta"] - 1.0).square().sum()
        + 0.05 * lg.square().sum()
        + 0.50 * lb.square().sum()
    )


def summarize_hdr(hdr):
    lg = hdr["hdr_lens_gain"] - hdr["hdr_lens_gain"].mean(0, keepdim=True)
    lb = hdr["hdr_lens_bias"] - hdr["hdr_lens_bias"].mean(0, keepdim=True)
    return dict(
        space="linear" if is_linear_hdr(hdr) else "srgb_canonical",
        gamma=float(hdr["hdr_log_gamma"].exp().clamp(1.5, 3.0).item()),
        beta=float(hdr["hdr_beta"].clamp(0.15, 2.5).item()),
        shoulder=float(fn.softplus(hdr["hdr_log_shoulder"]).item()),
        t_ref_ms=float(hdr["hdr_t_ref"].item() * 1000.0),
        lens_gain_exp=lg.exp().detach().cpu().numpy().tolist(),
        lens_bias=lb.detach().cpu().numpy().tolist(),
    )
