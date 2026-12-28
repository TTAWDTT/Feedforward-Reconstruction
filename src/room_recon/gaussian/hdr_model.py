"""Physical-shutter linear radiance exposure and global CRF transfer model for Insta360 X5.

Maps canonical reference-exposure sRGB (at t = t_ref) into linear physical radiance space,
scales by the camera's exact recorded shutter ratio (t / t_ref)^beta and calibrated per-lens
gain (front vs rear fisheye), applies a smooth monotonic Filmic/Reinhard highlight shoulder,
and maps back to sRGB. At t = t_ref with zero lens offset/residual, the transform is an exact
mathematical identity on [0, 1], keeping canonical 3DGS checkpoints 100% compatible with
existing renderers and fixed-exposure benchmarks.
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
)


def view_shutters(views, seq_id=105440):
    """Return physical X5 shutter duration in seconds for each view dict (using row['index'])."""
    try:
        ex = exposure(seq_id)
        fr = frames(seq_id)
    except Exception:
        return np.ones(len(views), dtype=np.float32), 1.0
    out = []
    for r in views:
        idx = int(r["index"])
        raw_frame = int(fr[idx, 0])
        sh = float(ex[raw_frame, 1]) if 0 <= raw_frame < len(ex) else 0.0
        out.append(sh if sh > 1e-6 else np.nan)
    arr = np.array(out, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.ones(len(views), dtype=np.float32), 1.0
    t_ref = float(np.median(arr[valid]))
    arr = np.where(valid, arr, t_ref)
    return arr.astype(np.float32), t_ref


def init_hdr_params(t_ref, meta=None):
    """Create or restore the 11 global learnable physical camera response parameters."""
    if meta and "hdr_log_gamma" in meta:
        return dict(
            hdr_log_gamma=meta["hdr_log_gamma"].clone().detach(),
            hdr_beta=meta["hdr_beta"].clone().detach(),
            hdr_log_shoulder=meta["hdr_log_shoulder"].clone().detach(),
            hdr_lens_gain=meta["hdr_lens_gain"].clone().detach(),
            hdr_lens_bias=meta["hdr_lens_bias"].clone().detach(),
            hdr_t_ref=meta["hdr_t_ref"].clone().detach(),
        )
    return dict(
        hdr_log_gamma=T([np.log(2.2)]),
        hdr_beta=T([1.0]),
        hdr_log_shoulder=T([-2.0]),  # softplus(-2.0) ~= 0.127 highlight shoulder
        hdr_lens_gain=T(np.zeros((2, 3), dtype=np.float32)),
        hdr_lens_bias=T(np.zeros((2, 3), dtype=np.float32)),
        hdr_t_ref=T([float(t_ref)]),
    )


def learnable_hdr_tensors(hdr):
    return [
        hdr["hdr_log_gamma"],
        hdr["hdr_beta"],
        hdr["hdr_log_shoulder"],
        hdr["hdr_lens_gain"],
        hdr["hdr_lens_bias"],
    ]


def apply_physical_exposure(col_canon, shutter_s, lens_idx, hdr, residual=None, ev_shift=0.0):
    """Map canonical sRGB rendering to physical shutter exposure + lens calibration."""
    gamma = hdr["hdr_log_gamma"].exp().clamp(1.5, 3.0)
    beta = hdr["hdr_beta"].clamp(0.15, 2.5)
    shld = fn.softplus(hdr["hdr_log_shoulder"]).clamp(0.0, 2.0)
    t_ref = hdr["hdr_t_ref"].clamp_min(1e-6)

    # Zero-mean constrain per-lens gain and bias across the two X5 lenses so canonical stays unbiased.
    lg = hdr["hdr_lens_gain"] - hdr["hdr_lens_gain"].mean(0, keepdim=True)
    lb = hdr["hdr_lens_bias"] - hdr["hdr_lens_bias"].mean(0, keepdim=True)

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
        gamma=float(hdr["hdr_log_gamma"].exp().clamp(1.5, 3.0).item()),
        beta=float(hdr["hdr_beta"].clamp(0.15, 2.5).item()),
        shoulder=float(fn.softplus(hdr["hdr_log_shoulder"]).item()),
        t_ref_ms=float(hdr["hdr_t_ref"].item() * 1000.0),
        lens_gain_exp=lg.exp().detach().cpu().numpy().tolist(),
        lens_bias=lb.detach().cpu().numpy().tolist(),
    )
