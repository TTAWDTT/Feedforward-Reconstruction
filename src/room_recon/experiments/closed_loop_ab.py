"""Closed-Loop Feed-Forward A vs B -> 3DGS Initialization Experiment.

Quantitatively connects MapAnything feed-forward reconstructions (``A_visual.ply`` RGB-only
vs ``B_sparse.ply`` sparse-LiDAR) and scan-assisted ``HD_metric`` (``seed.npz``) directly to
3DGS optimization on the ``105440`` benchmark:

  - Builds 3 density-matched initial Gaussian seed clouds (``Init-A``, ``Init-B``, ``Init-HD``)
    with identical PCA normal / planar-flag / scale initialization so the ONLY variable is
    geometric seed quality.
  - Axis 1 (Convergence Speed Curve, 174 base views @ 896px, checkpoints at 0, 500, 1500, 3000):
    compares ``Init-A``, ``Init-B``, and ``Init-HD`` under pure photometric + physical-HDR 3DGS
    with ZERO dense survey depth supervision leaking into A/B.
  - Axis 2 (Sparse-View Regime, 24 and 48 views @ 896px, 2500 steps):
    compares ``Init-A`` vs ``Init-B`` when training imagery is scarce.
  - Evaluates EVERY checkpoint on all 58 held-out test views (PSNR, SSIM, MAE, LPIPS, sharpness)
    and all ~242,550 held-out LiDAR depth returns (within05, within10, MedAE, front10, mean_alpha).
  - Writes ``closed_loop_ab_results.json``, publication-ready ``closed_loop_ab_curves.png``,
    and qualitative strip ``closed_loop_ab_visual.jpg``.

CLI:
    python -m room_recon.experiments.closed_loop_ab \\
        --run <main_run_dir> --prep-from <hd_hdr_dir> --out <out_dir>
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from room_recon.evaluation.heldout_coverage import stats as cloud_distance_stats
from room_recon.evaluation.heldout_photos import F as EVAL_FOCAL
from room_recon.evaluation.heldout_photos import H as EVAL_H
from room_recon.evaluation.heldout_photos import RADIUS as EVAL_RADIUS
from room_recon.evaluation.heldout_photos import W as EVAL_W
from room_recon.evaluation.heldout_photos import render as render_cloud_mask
from room_recon.experiments import (
    colorize_depth,
    configure_runtime,
    depth_stats,
    draw_label,
    init_hdr_compat,
    is_linear_hdr_compat,
    make_lpips_scorer,
    photometric_metrics,
    render_display_rgb_compat,
    save_checkpoint,
    splat_full,
    srgb_to_linear_init_compat,
)
from room_recon.feedforward.lens_edge_mask import exclude as lens_edge_exclude
from room_recon.gaussian.cuda_rasterizer import Rquat, T
from room_recon.gaussian.hdr_model import (
    apply_physical_exposure,
    hdr_reg_loss,
    learnable_hdr_tensors,
    summarize_hdr,
    view_shutters,
)
from room_recon.gaussian.optimize_gaussians import _resize_sh, ssim_rgb
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save
from room_recon.sensor.lidar_odometry import voxel
from room_recon.visualization.point_cloud_renderer import loadply

SEQ_MAIN = 105440
# Exact bottom operator trim table matching room_recon.hd_geometry.colorize_gaussian_seeds.mask.
_BASE_BOTTOM_CUT = {
    89: 0.70,
    97: 0.77,
    108: 0.64,
    113: 0.69,
    114: 0.68,
    115: 0.73,
    116: 0.74,
    118: 0.76,
    119: 0.73,
    123: 0.80,
    127: 0.65,
    128: 0.68,
    129: 0.80,
    130: 0.62,
    131: 0.69,
    132: 0.74,
    133: 0.70,
    141: 0.64,
    142: 0.82,
    147: 0.75,
    148: 0.75,
    151: 0.76,
    152: 0.78,
    155: 0.71,
    158: 0.76,
    159: 0.75,
    163: 0.70,
}


def _find_cloud(run_dir: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        p = run_dir / "clouds" / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"None of {candidates} found under {run_dir / 'clouds'}")


def _voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    h = voxel(xyz, step)
    _, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    out_xyz = np.column_stack([np.bincount(inv, weights=c) / cnt for c in xyz.T]).astype(np.float32)
    out_rgb = np.column_stack([np.bincount(inv, weights=c) / cnt for c in rgb.astype(np.float64).T]).astype(
        np.float32
    )
    return out_xyz, np.clip(out_rgb, 0.0, 255.0)


def _match_seed_count(xyz: np.ndarray, rgb: np.ndarray, target_n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Voxel-downsample ``(xyz, rgb)`` via binary search on voxel step to match ``target_n`` cleanly."""
    if len(xyz) <= int(target_n * 1.04):
        return xyz.astype(np.float32), np.clip(rgb.astype(np.float32), 0.0, 255.0), 0.0
    lo, hi = 0.004, 0.090
    while len(np.unique(voxel(xyz, hi))) > target_n and hi < 2.0:
        hi *= 2.0
    best_step = 0.020
    best_diff = abs(len(xyz) - target_n)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        n_mid = len(np.unique(voxel(xyz, mid)))
        diff = abs(n_mid - target_n)
        if diff < best_diff:
            best_diff = diff
            best_step = mid
        if n_mid > target_n:
            lo = mid
        else:
            hi = mid
    ds_xyz, ds_rgb = _voxel_downsample(xyz, rgb, best_step)
    return ds_xyz, ds_rgb, float(best_step)


def build_matched_seed(
    label: str,
    raw_xyz: np.ndarray,
    raw_rgb: np.ndarray,
    target_n: int,
    ref_3d_xyz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct a standardized Gaussian seed dictionary with identical PCA normals and planar flags."""
    xyz = np.asarray(raw_xyz, dtype=np.float32)
    rgb = np.asarray(raw_rgb, dtype=np.float32)
    finite = np.all(np.isfinite(xyz), axis=1) & np.all(np.isfinite(rgb), axis=1)
    xyz = xyz[finite]
    rgb = np.clip(rgb[finite], 0.0, 255.0)

    # Reject only extreme numerical outliers (>25 m from median), preserving true metric scale of A/B.
    med = np.median(xyz, axis=0)
    in_bounds = np.linalg.norm(xyz - med, axis=1) < 25.0
    xyz, rgb = xyz[in_bounds], rgb[in_bounds]

    ds_xyz, ds_rgb, vox_step = _match_seed_count(xyz, rgb, target_n)

    # Identical k=13 PCA normals and planar flag across all three seed clouds.
    tree = cKDTree(ds_xyz)
    k_nb = min(13, len(ds_xyz))
    dist, nbrs = tree.query(ds_xyz, k=k_nb, workers=4)
    nb = ds_xyz[nbrs]
    delta = nb - nb.mean(axis=1, keepdims=True)
    eig, vec = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    normals = vec[:, :, 0]
    normals = normals / np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    planar = (eig[:, 0] < 0.24 * np.maximum(eig[:, 1], 1e-9)).astype(np.float32)

    rad = np.clip(dist[:, min(3, k_nb - 1)] * 0.74, 0.009, 0.036).astype(np.float32)
    scales = np.stack([rad, rad, rad * np.where(planar > 0.5, 0.24, 0.63)], axis=1).astype(np.float32)
    a_axis = np.cross(normals, np.eye(3, dtype=np.float32)[np.abs(normals).argmin(1)])
    a_axis /= np.maximum(1e-8, np.linalg.norm(a_axis, axis=1, keepdims=True))
    quat = (
        Rotation.from_matrix(np.stack([a_axis, np.cross(normals, a_axis), normals], axis=-1))
        .as_quat()[:, [3, 0, 1, 2]]
        .astype(np.float32)
    )

    audit: dict[str, Any] = dict(
        label=label,
        n_raw=int(len(raw_xyz)),
        n_seeds=int(len(ds_xyz)),
        voxel_step_m=round(vox_step, 5),
        planar_frac=float(planar.mean()),
        bbox_min=[round(float(v), 4) for v in ds_xyz.min(0)],
        bbox_max=[round(float(v), 4) for v in ds_xyz.max(0)],
        bbox_span=[round(float(v), 4) for v in (ds_xyz.max(0) - ds_xyz.min(0))],
    )
    if ref_3d_xyz is not None and len(ref_3d_xyz):
        audit["initial_3d_lidar"] = cloud_distance_stats(tree.query(ref_3d_xyz, workers=4)[0])
        print(
            f"Seed {label:8s}: {len(raw_xyz):,} -> {len(ds_xyz):,} pts (vox={vox_step*100:.2f} cm) | "
            f"init 3D LiDAR <5cm={audit['initial_3d_lidar']['within_05']*100:.1f}%, "
            f"med={audit['initial_3d_lidar']['median_m']*100:.2f} cm",
            flush=True,
        )
    else:
        print(f"Seed {label:8s}: {len(raw_xyz):,} -> {len(ds_xyz):,} pts (vox={vox_step*100:.2f} cm)", flush=True)

    return dict(
        label=label,
        xyz=ds_xyz,
        log_scales=np.log(scales).astype(np.float32),
        quat=quat,
        rgb=ds_rgb,
        normals=normals.astype(np.float32),
        planar=planar,
        audit=audit,
    )


def _seed_to_cuda_params(seed: dict[str, Any], *, linear_hdr: bool = True):
    rgb01 = np.clip(seed["rgb"] / 255.0, 0.0, 1.0).astype(np.float32)
    col_init = srgb_to_linear_init_compat(rgb01) if linear_hdr else T(rgb01)
    params = [
        T(seed["xyz"]),
        T(seed["log_scales"]),
        T(seed["quat"]),
        T(np.full(len(seed["xyz"]), 0.32, dtype=np.float32)),
        col_init,
    ]
    meta = dict(planar=T(seed["planar"]), n_ref=T(seed["normals"]))
    return params, meta


def _view_mask_105440(base_idx: int, row: dict[str, Any], w: int, h: int) -> np.ndarray:
    group, name = row["key"].split("/")
    if group == "vertical_trim":
        return (~lens_edge_exclude(name, w, h, 6)).astype(np.float32)
    arr = np.ones((h, w), dtype=np.float32)
    cut = _BASE_BOTTOM_CUT.get(base_idx, 0.93 if base_idx < 174 else 0.99)
    arr[int(cut * h) :, :] = 0.0
    return arr


def _load_base_views_and_tensors(run_dir: Path, prep_from: Path, w: int, h: int):
    views = read(prep_from / "views.json")
    data_dir = run_dir / "data"
    ims = []
    masks = []
    for base_idx, r in enumerate(views):
        group, name = r["key"].split("/")
        img_path = data_dir / group / "rgb" / f"{name}.png"
        src = cv2.imread(str(img_path))
        assert src is not None, f"Missing base training image: {img_path}"
        im = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        ims.append(torch.from_numpy(im[:, :, ::-1].copy()).cuda())
        masks.append(torch.from_numpy(_view_mask_105440(base_idx, r, w, h)).cuda())
    return views, ims, masks


def select_sparse_subset_fps(views: list[dict[str, Any]], k: int) -> list[int]:
    """Deterministically pick ``k`` spatially and directionally diverse views via Farthest-Point Sampling.

    Guarantees nested subsets (``select_sparse_subset_fps(views, 24)`` is a prefix of ``48``)
    and uniform room + 360-degree angular coverage.
    """
    n = len(views)
    if k >= n:
        return list(range(n))
    pos = np.array([np.asarray(r["cam"], dtype=np.float64)[:3, 3] for r in views])
    fwd = np.array([np.asarray(r["cam"], dtype=np.float64)[:3, 2] for r in views])
    diag = max(1.0, float(np.linalg.norm(pos.max(0) - pos.min(0))))
    feat = np.hstack([pos / diag, 0.35 * fwd])

    selected = [0]
    min_d2 = np.sum((feat - feat[0]) ** 2, axis=1)
    min_d2[0] = -1.0
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        selected.append(nxt)
        d2 = np.sum((feat - feat[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[selected] = -1.0
    return selected


def _prepare_holdout_context(run_dir: Path) -> dict[str, Any]:
    """Load the 58 held-out test views, LiDAR depth maps, shutters, and optional E visibility masks once."""
    holdout_dir = run_dir / "data/holdout"
    cams = read(holdout_dir / "test_camera.json")
    refs = np.load(holdout_dir / "test_ref.npz")["rgb"]
    ranges = np.load(holdout_dir / "test_ranges.npz")["depth"]
    shutters, _ = view_shutters(cams, seq_id=SEQ_MAIN)

    masks = None
    insides = None
    e_path = run_dir / "clouds/E_expanded.ply"
    if e_path.is_file():
        ex, ec = loadply(e_path)
        kernel = np.ones((11, 11), dtype=np.uint8)
        masks = []
        insides = []
        for row in cams:
            _, z_e = render_cloud_mask(ex, ec, np.asarray(row["pose"], np.float32), EVAL_FOCAL, EVAL_RADIUS)
            m = z_e < 1.0e5
            ins = cv2.erode(m.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            masks.append(m)
            insides.append(ins)
        del ex, ec
        print(f"Precomputed E_expanded common visibility masks for {len(cams)} held-out test views", flush=True)

    return dict(
        cams=cams,
        refs=refs,
        ranges=ranges,
        shutters=shutters,
        masks=masks,
        insides=insides,
        n_depth_obs=int(np.count_nonzero(ranges)),
    )


@torch.no_grad()
def evaluate_state_58(
    params,
    hdr,
    linear_hdr: bool,
    holdout: dict[str, Any],
    *,
    scorer=None,
    capture_keys: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate a live Gaussian state on all 58 held-out views and ~242,550 held-out LiDAR depths."""
    cams = holdout["cams"]
    refs = holdout["refs"]
    ranges = holdout["ranges"]
    shutters = holdout["shutters"]
    masks = holdout["masks"]
    insides = holdout["insides"]

    canon_rows = []
    phys_rows = []
    depth_errs = []
    mean_alphas = []
    captured: dict[str, dict[str, Any]] = {}

    for j, (row, ref, z_gt, sh_s) in enumerate(zip(cams, refs, ranges, shutters)):
        key = f"{int(row['index']):03d}_{int(row['stream'])}"
        out, alpha, _, _, _ = splat_full(
            params,
            T(row["pose"]),
            EVAL_W,
            EVAL_H,
            EVAL_FOCAL,
            return_alpha=True,
            linear_radiance=linear_hdr,
        )
        m_vis = masks[j] if masks is not None else None
        m_in = insides[j] if insides is not None else None

        c_t = render_display_rgb_compat(out[:, :, :3], hdr=hdr, shutter_s=None, lens_idx=0)
        im_c = torch.clamp(c_t * 255.0 + 0.5, 0, 255).byte().cpu().numpy()
        mc = photometric_metrics(im_c, ref, scorer=scorer, mask=m_vis, inside=m_in)
        canon_rows.append(mc)

        if hdr is not None:
            p_t = render_display_rgb_compat(
                out[:, :, :3], hdr=hdr, shutter_s=float(sh_s), lens_idx=int(row["stream"])
            )
            im_p = torch.clamp(p_t * 255.0 + 0.5, 0, 255).byte().cpu().numpy()
            mp = photometric_metrics(im_p, ref, scorer=scorer, mask=m_vis, inside=m_in)
        else:
            im_p = im_c
            mp = dict(mc)
        phys_rows.append(mp)

        a_np = alpha.cpu().numpy()
        z_raw = out[:, :, 3].cpu().numpy()
        z_pred = np.where(a_np > 0.05, z_raw / np.maximum(a_np, 1e-3), 1e6)
        mean_alphas.append(float(a_np.mean()))
        valid_z = z_gt > 0
        e = (z_pred - z_gt)[valid_z]
        if len(e):
            depth_errs.append(e)

        if capture_keys and key in capture_keys:
            captured[key] = dict(
                ref=ref,
                canon=im_c,
                phys=im_p,
                z_pred=z_pred,
                alpha=a_np,
                shutter_ms=float(sh_s * 1000.0),
                psnr=float(mp["psnr"]),
                ssim=float(mp["ssim"]),
                lpips=mp["lpips"],
                depth=depth_stats(e),
            )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float | None]:
        out_d: dict[str, float | None] = {}
        keys = ("psnr", "ssim", "mae", "lpips", "sharpness", "masked_psnr", "masked_ssim", "masked_mae")
        for k in keys:
            vals = [r[k] for r in rows if k in r and r[k] is not None]
            if vals:
                out_d[k] = float(np.mean(vals))
            elif k in ("psnr", "ssim", "mae", "lpips", "sharpness"):
                out_d[k] = None
        return out_d

    d_sum = depth_stats(np.concatenate(depth_errs)) if depth_errs else depth_stats(np.array([]))
    d_sum["mean_alpha"] = float(np.mean(mean_alphas)) if mean_alphas else 0.0
    summary = dict(
        n_gaussians=int(len(params[0])),
        n_views=len(cams),
        canonical=_agg(canon_rows),
        physical_hdr=_agg(phys_rows),
        depth=d_sum,
    )
    return summary, captured


def _prune_and_split_ab(params, meta, grad_accum, grad_cnt, add: int):
    wt = grad_accum / (grad_cnt + 8.0) ** 0.63
    keep = (params[3].sigmoid() > 0.04) & torch.isfinite(wt)
    w = params[1].exp()
    score = wt * keep * (w.max(-1).values > 0.004)
    n_pos = int((score > 0).sum())
    if n_pos == 0 or add <= 0:
        return [p.detach().clone() for p in params], {k: v.detach().clone() for k, v in meta.items()}
    take = torch.topk(score, min(add, n_pos)).indices
    keep[take] = False
    rot_m = Rquat(params[2][take])
    sc_t = w[take]
    k_axis = sc_t.argmax(1)
    shift = (rot_m * sc_t[:, None, :])[torch.arange(len(k_axis), device=sc_t.device), :, k_axis] * 0.57
    p_mod = [p.detach().clone() for p in params]
    p_mod[1][take, k_axis] -= 0.39
    p_mod[1][take] -= 0.09
    out_p = [torch.cat([a[keep], a[take], a[take]], 0) for a in p_mod]
    out_p[0][-len(k_axis) :] += shift
    out_p[0][-2 * len(k_axis) : -len(k_axis)] -= shift
    out_meta = {
        k: (torch.cat([v[keep], v[take], v[take]], 0).detach().clone() if k in ("planar", "n_ref") else v)
        for k, v in meta.items()
    }
    return out_p, out_meta


def run_ab_training(
    run_name: str,
    seed: dict[str, Any],
    view_indices: list[int],
    all_views: list[dict[str, Any]],
    all_ims: list[torch.Tensor],
    all_masks: list[torch.Tensor],
    holdout: dict[str, Any],
    out_dir: Path,
    *,
    w: int = 896,
    total_steps: int = 3000,
    eval_steps: tuple[int, ...] = (500, 1500, 3000),
    split_steps: tuple[int, ...] = (1000, 2000),
    split_add: int = 35_000,
    scorer=None,
    capture_keys: set[str] | None = None,
    capture_at_steps: set[int] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, dict[str, Any]]]]:
    """Run standardized pure-photometric + physical-HDR 3DGS from a given seed cloud."""
    t0 = time.time()
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    run_out = out_dir / "runs" / run_name
    run_out.mkdir(parents=True, exist_ok=True)
    h = w * 3 // 4
    views = [all_views[i] for i in view_indices]
    ims = [all_ims[i] for i in view_indices]
    masks = [all_masks[i] for i in view_indices]
    n = len(views)

    cams = T(np.stack([r["cam"] for r in views]))
    fx_list = [float(Kmat(w, h, float(r.get("fov", 101.0)))[0, 0]) for r in views]
    lenses = [int(r["lens"]) for r in views]
    shutters, t_ref = view_shutters(views, seq_id=SEQ_MAIN)

    hdr = init_hdr_compat(t_ref, meta=None, linear_space=True)
    linear_active = is_linear_hdr_compat(hdr)
    params, meta = _seed_to_cuda_params(seed, linear_hdr=linear_active)
    _resize_sh(params, 1)  # Identical SH-1 across all A/B/HD runs.
    aff = T(np.zeros((n, 6), dtype=np.float32))
    poses = T(np.zeros((n, 6), dtype=np.float32))  # Fixed room-frame poses (no pose drift).

    captured_by_step: dict[int, dict[str, dict[str, Any]]] = {}
    checkpoints_log: dict[str, Any] = {}

    # Evaluate Step 0 (raw seed cloud before any optimization step).
    eval0, cap0 = evaluate_state_58(
        params,
        hdr,
        linear_active,
        holdout,
        scorer=scorer,
        capture_keys=capture_keys if (capture_at_steps and 0 in capture_at_steps) else None,
    )
    checkpoints_log["0"] = dict(step=0, elapsed_s=0.0, **eval0)
    if cap0:
        captured_by_step[0] = cap0
    print(
        f"[{run_name}] step=0    | PSNR={eval0['physical_hdr']['psnr']:.2f} "
        f"SSIM={eval0['physical_hdr']['ssim']:.4f} LPIPS={eval0['physical_hdr']['lpips']} | "
        f"Depth <5cm={eval0['depth']['within05']*100:.1f}% MedAE={eval0['depth']['medae']*100:.2f}cm",
        flush=True,
    )

    # Identical optimizer builder (rebuilt cleanly after prune-and-split).
    # Unanchored xyz (no anchor_w) with standard 3DGS lr so Init-A is completely free to move.
    base_rates = [0.00055, 0.0055, 0.0020, 0.030, 0.0060, 0.0018, 0.0030, 0.0025]

    def _make_optimizer(cur_params, cur_aff, cur_hdr):
        p_list = [x.detach().clone().contiguous().requires_grad_() for x in cur_params]
        a_t = cur_aff.detach().clone().contiguous().requires_grad_()
        h_dict = {k: (v.detach().clone().contiguous() if hasattr(v, "detach") else v) for k, v in cur_hdr.items()}
        h_tensors = learnable_hdr_tensors(h_dict)
        for ht in h_tensors:
            ht.requires_grad_(True)
        grps = [dict(params=[x], lr=lr) for x, lr in zip(p_list + [a_t], base_rates[:-1])]
        grps.append(dict(params=h_tensors, lr=base_rates[-1]))
        optimizer = torch.optim.Adam(grps, eps=1e-10, fused=torch.cuda.is_available())
        return p_list, a_t, h_dict, grps, optimizer

    params, aff, hdr, groups, opt = _make_optimizer(params, aff, hdr)
    grad_accum = torch.zeros(len(params[0]), device="cuda")
    grad_cnt = torch.zeros_like(grad_accum)
    buf: list[int] = []
    eval_set = set(eval_steps)
    split_set = set(split_steps)

    for step in range(1, total_steps + 1):
        frac = (step - 1) / max(1, total_steps - 1)
        if (step - 1) % 50 == 0:
            cos_s = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for k_g, g in enumerate(groups):
                # Decay xyz slightly faster, keep standard cosine schedule on all other params.
                decay = (0.08 + 0.92 * math.exp(-2.4 * frac)) if k_g == 0 else cos_s
                if k_g >= len(groups) - 2 and frac >= 0.80:
                    g["lr"] = 0.0
                else:
                    g["lr"] = base_rates[k_g] * decay

        if not buf:
            buf = list(range(n))
            random.shuffle(buf)
        j = buf.pop()
        opt.zero_grad(set_to_none=True)

        out, _, _, ids, q_2d = splat_full(
            params,
            cams[j],
            w,
            h,
            fx_list[j],
            debug=True,
            return_alpha=False,
            return_normal=False,
            linear_radiance=linear_active,
        )
        gt = ims[j].float() / 255.0
        s_v = aff[j]
        col = apply_physical_exposure(out[:, :, :3], float(shutters[j]), lenses[j], hdr, residual=s_v)
        keep = masks[j]

        # Pure photometric loss + standard exposure/scale/SH regularization (ZERO survey depth loss!).
        rgb_abs = (col - gt).abs().mean(2)
        loss = (keep * (0.78 * rgb_abs + 0.22 * (1.0 - ssim_rgb(col, gt, 7)))).mean()
        loss = (
            loss
            + 0.035 * s_v[:3].square().sum()
            + 0.35 * s_v[3:].square().sum()
            + 0.15 * aff.mean(0).square().sum()
            + hdr_reg_loss(hdr)
            + 0.015 * params[5].square().mean()
        )
        # Gentle standard scale/anisotropy guard to prevent exploding splats without pinning positions.
        if ids is not None and len(ids):
            sc = params[1][ids].exp()
            sc_sorted = sc.sort(dim=-1).values
            loss = loss + 0.05 * (sc_sorted[:, 2] - 0.06).clamp_min(0.0).square().mean()

        loss.backward()
        with torch.no_grad():
            if q_2d is not None and q_2d.grad is not None and ids is not None:
                g_norm = q_2d.grad[:, :2].norm(dim=1)
                grad_accum[ids] += g_norm
                grad_cnt[ids] += g_norm > 0
            opt.step()
            params[1].clamp_(-6.9, -2.45)
            params[3].clamp_(-7.0, 5.0)
            if linear_active:
                # Pre-softplus(beta=8.0) linear radiance: negative values encode true deep blacks.
                params[4].clamp_(-0.5, 4.5)
            else:
                params[4].clamp_(-0.12, 1.16)
            params[5].clamp_(-0.35, 0.35)
            if "hdr_log_gamma" in hdr:
                hdr["hdr_log_gamma"].clamp_(math.log(1.5), math.log(3.0))
            if "hdr_beta" in hdr:
                hdr["hdr_beta"].clamp_(0.15, 2.5)
            if "hdr_log_shoulder" in hdr:
                hdr["hdr_log_shoulder"].clamp_(-6.0, 1.5)
            if "hdr_lens_gain" in hdr:
                hdr["hdr_lens_gain"].clamp_(-0.25, 0.25)
            if "hdr_lens_bias" in hdr:
                hdr["hdr_lens_bias"].clamp_(-0.04, 0.04)

        if step in split_set and step < total_steps:
            params, meta = _prune_and_split_ab(params, meta, grad_accum, grad_cnt, split_add)
            del opt, groups, grad_accum, grad_cnt
            params, aff, hdr, groups, opt = _make_optimizer(params, aff, hdr)
            grad_accum = torch.zeros(len(params[0]), device="cuda")
            grad_cnt = torch.zeros_like(grad_accum)

        if step in eval_set:
            elapsed = round(time.time() - t0, 1)
            need_cap = bool(capture_keys and capture_at_steps and step in capture_at_steps)
            ev, cap = evaluate_state_58(
                params,
                hdr,
                linear_active,
                holdout,
                scorer=scorer,
                capture_keys=capture_keys if need_cap else None,
            )
            save_meta = dict(meta)
            save_meta.update(hdr)
            ckpt_p = save_checkpoint(run_out / f"step_{step:04d}.npz", params, aff, poses, meta=save_meta)
            checkpoints_log[str(step)] = dict(step=int(step), elapsed_s=elapsed, checkpoint=str(ckpt_p), **ev)
            if cap:
                captured_by_step[step] = cap
            print(
                f"[{run_name}] step={step:<4d} ({elapsed:5.1f}s) | "
                f"PSNR={ev['physical_hdr']['psnr']:.2f} SSIM={ev['physical_hdr']['ssim']:.4f} "
                f"LPIPS={ev['physical_hdr']['lpips']} | "
                f"Depth <5cm={ev['depth']['within05']*100:.1f}% MedAE={ev['depth']['medae']*100:.2f}cm "
                f"front10={ev['depth']['front10']*100:.1f}%",
                flush=True,
            )

    hdr_sum = summarize_hdr(hdr)
    result = dict(
        run_name=run_name,
        seed_label=seed["label"],
        n_views=n,
        width=w,
        height=h,
        total_steps=int(total_steps),
        elapsed_s=round(time.time() - t0, 1),
        linear_radiance=linear_active,
        hdr_params=hdr_sum,
        checkpoints=checkpoints_log,
    )
    del params, aff, poses, hdr, opt, groups, grad_accum, grad_cnt
    gc.collect()
    torch.cuda.empty_cache()
    return result, captured_by_step


def plot_closed_loop_curves(results: dict[str, Any], out_path: Path) -> Path | None:
    """Render publication-ready 2x2 summary figure (convergence curves + sparse-view bar charts)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable ({exc}); skipping {out_path.name}", flush=True)
        return None

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    palette = {
        "Init-A": "#D55E00",  # Colorblind-safe vermilion (MapAnything RGB-only)
        "Init-B": "#0072B2",  # Colorblind-safe blue (MapAnything Sparse-LiDAR)
        "Init-HD": "#009E73",  # Colorblind-safe teal-green (Scan-Assisted Survey)
    }
    display_names = {
        "Init-A": "Init-A (MapAnything RGB-only)",
        "Init-B": "Init-B (MapAnything Sparse-LiDAR)",
        "Init-HD": "Init-HD (Scan-Assisted Survey)",
    }
    markers = {"Init-A": "s", "Init-B": "o", "Init-HD": "^"}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=260)
    axis1 = results["axis1_convergence"]
    axis2 = results["axis2_sparse_view"]

    # Panel (a): Held-out PSNR vs Optimization Steps (174 views).
    ax = axes[0, 0]
    for key in ("Init-A", "Init-B", "Init-HD"):
        ckpts = axis1[key]["checkpoints"]
        xs = sorted(int(s) for s in ckpts)
        ys = [float(ckpts[str(s)]["physical_hdr"]["psnr"]) for s in xs]
        ax.plot(
            xs,
            ys,
            color=palette[key],
            marker=markers[key],
            linewidth=2.3,
            markersize=6.5,
            label=display_names[key],
        )
        y_off = {"Init-HD": 4, "Init-B": -2, "Init-A": -9}.get(key, -3)
        ax.annotate(
            f"{ys[-1]:.2f}",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, y_off),
            fontsize=8.5,
            color=palette[key],
            fontweight="bold",
        )
    ax.set_title("(a) Photometric Convergence (174 Base Views @ 896px)")
    ax.set_xlabel("3DGS Optimization Steps")
    ax.set_ylabel("58 Held-Out Views PSNR (dB) ↑")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.margins(x=0.10)

    # Panel (b): Held-out LiDAR Depth within 5 cm (%) vs Steps (174 views).
    ax = axes[0, 1]
    for key in ("Init-A", "Init-B", "Init-HD"):
        ckpts = axis1[key]["checkpoints"]
        xs = sorted(int(s) for s in ckpts)
        ys = [float(ckpts[str(s)]["depth"]["within05"]) * 100.0 for s in xs]
        meds = [float(ckpts[str(s)]["depth"]["medae"]) * 100.0 for s in xs]
        ax.plot(
            xs,
            ys,
            color=palette[key],
            marker=markers[key],
            linewidth=2.3,
            markersize=6.5,
            label=f"{key} (final MedAE={meds[-1]:.1f} cm)",
        )
        ax.annotate(
            f"{ys[-1]:.1f}%",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, -3),
            fontsize=8.5,
            color=palette[key],
            fontweight="bold",
        )
    ax.set_title("(b) Geometric Convergence (242k Held-Out LiDAR Depths)")
    ax.set_xlabel("3DGS Optimization Steps")
    ax.set_ylabel("Depth Accuracy Within 5 cm (%) ↑")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.margins(x=0.10)

    # Prepare regime data across 24, 48, and 174 views (final step of each).
    regimes = ["24 Views", "48 Views", "174 Views"]

    def _final_ckpt(run_dict):
        last_k = str(max(int(s) for s in run_dict["checkpoints"]))
        return run_dict["checkpoints"][last_k]

    a_final = [
        _final_ckpt(axis2["views_24"]["Init-A"]),
        _final_ckpt(axis2["views_48"]["Init-A"]),
        _final_ckpt(axis1["Init-A"]),
    ]
    b_final = [
        _final_ckpt(axis2["views_24"]["Init-B"]),
        _final_ckpt(axis2["views_48"]["Init-B"]),
        _final_ckpt(axis1["Init-B"]),
    ]
    x_pos = np.arange(len(regimes)) * 1.15
    bar_w = 0.42

    # Panel (c): Sparse-view Novel-View PSNR (+ LPIPS annotation).
    ax = axes[1, 0]
    a_psnr = [float(r["physical_hdr"]["psnr"]) for r in a_final]
    b_psnr = [float(r["physical_hdr"]["psnr"]) for r in b_final]
    bars_a = ax.bar(x_pos - bar_w / 2, a_psnr, bar_w, color=palette["Init-A"], label="Init-A (RGB-only)")
    bars_b = ax.bar(x_pos + bar_w / 2, b_psnr, bar_w, color=palette["Init-B"], label="Init-B (Sparse-LiDAR)")
    for bars, recs in ((bars_a, a_final), (bars_b, b_final)):
        for bar, rec in zip(bars, recs):
            val = bar.get_height()
            lp = rec["physical_hdr"].get("lpips")
            txt = f"{val:.2f} dB\nLPIPS {lp:.3f}" if lp is not None else f"{val:.2f} dB"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.35,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )
    ax.set_title("(c) Sparse-View Novel-View Quality (58 Held-Out Views)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Held-Out PSNR (dB) ↑")
    ax.set_ylim(0, max(max(a_psnr), max(b_psnr)) + 5.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (d): Sparse-view LiDAR Depth within 5 cm (%) + front10 floater rate annotation.
    ax = axes[1, 1]
    a_w5 = [float(r["depth"]["within05"]) * 100.0 for r in a_final]
    b_w5 = [float(r["depth"]["within05"]) * 100.0 for r in b_final]
    bars_a = ax.bar(x_pos - bar_w / 2, a_w5, bar_w, color=palette["Init-A"], label="Init-A (RGB-only)")
    bars_b = ax.bar(x_pos + bar_w / 2, b_w5, bar_w, color=palette["Init-B"], label="Init-B (Sparse-LiDAR)")
    for bars, recs in ((bars_a, a_final), (bars_b, b_final)):
        for bar, rec in zip(bars, recs):
            val = bar.get_height()
            f10 = float(rec["depth"]["front10"]) * 100.0
            med = float(rec["depth"]["medae"]) * 100.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                f"{val:.1f}%\n(Med {med:.1f}cm\nflt {f10:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax.set_title("(d) Sparse-View Geometric Accuracy & Floaters")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Held-Out LiDAR Within 5 cm (%) ↑")
    ax.set_ylim(0, 114)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Closed-Loop Feed-Forward Geometry -> 3DGS Initialization (Pure Photometric + Physical-HDR)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(out_path), dpi=260)
    plt.close(fig)
    print(f"Saved publication summary figure: {out_path}", flush=True)
    return out_path


def save_closed_loop_visual(
    sparse24_a: dict[str, dict[str, Any]],
    sparse24_b: dict[str, dict[str, Any]],
    conv500_a: dict[str, dict[str, Any]],
    conv500_b: dict[str, dict[str, Any]],
    conv500_hd: dict[str, dict[str, Any]],
    conv3000_b: dict[str, dict[str, Any]],
    view_keys: list[str],
    out_path: Path,
) -> Path:
    """Save qualitative side-by-side comparison strip covering sparse 24-view & early 500-step convergence."""
    tile_w, tile_h = 360, 270
    rows = []

    # Section 1: 24-view Sparse Regime (Real | 24v Init-A | 24v Init-B | 24v A Depth | 24v B Depth).
    for key in view_keys:
        if key not in sparse24_a or key not in sparse24_b:
            continue
        ra = sparse24_a[key]
        rb = sparse24_b[key]
        t_real = cv2.resize(rb["ref"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_a = cv2.resize(ra["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_b = cv2.resize(rb["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_da = cv2.resize(colorize_depth(ra["z_pred"], ra["alpha"]), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_db = cv2.resize(colorize_depth(rb["z_pred"], rb["alpha"]), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        draw_label(t_real, f"Real {key} ({rb['shutter_ms']:.1f}ms)", (8, 22), 0.46)
        draw_label(t_a, f"24v Init-A | {ra['psnr']:.2f}dB / {ra['ssim']:.3f}", (8, 22), 0.44)
        draw_label(t_b, f"24v Init-B | {rb['psnr']:.2f}dB / {rb['ssim']:.3f}", (8, 22), 0.44)
        draw_label(
            t_da,
            f"24v A Depth | <5cm {ra['depth']['within05']*100:.0f}% Med {ra['depth']['medae']*100:.1f}cm",
            (8, 22),
            0.39,
        )
        draw_label(
            t_db,
            f"24v B Depth | <5cm {rb['depth']['within05']*100:.0f}% Med {rb['depth']['medae']*100:.1f}cm",
            (8, 22),
            0.39,
        )
        rows.append(np.hstack([t_real, t_a, t_b, t_da, t_db]))

    # Thin visual separator bar between Sparse-24 and Convergence-@500 sections.
    if rows:
        rows.append(np.full((10, tile_w * 5, 3), 235, dtype=np.uint8))

    # Section 2: 174-view Early Convergence @500 steps vs @3000 steps.
    for key in view_keys[:2]:
        if not (key in conv500_a and key in conv500_b and key in conv500_hd and key in conv3000_b):
            continue
        r0 = conv500_b[key]
        ra5 = conv500_a[key]
        rb5 = conv500_b[key]
        rh5 = conv500_hd[key]
        rb3 = conv3000_b[key]
        t_real = cv2.resize(r0["ref"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_a5 = cv2.resize(ra5["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_b5 = cv2.resize(rb5["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_h5 = cv2.resize(rh5["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_b3 = cv2.resize(rb3["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        draw_label(t_real, f"Real {key} (174v Conv)", (8, 22), 0.46)
        draw_label(t_a5, f"Init-A @500 | {ra5['psnr']:.2f}dB (<5cm {ra5['depth']['within05']*100:.0f}%)", (8, 22), 0.40)
        draw_label(t_b5, f"Init-B @500 | {rb5['psnr']:.2f}dB (<5cm {rb5['depth']['within05']*100:.0f}%)", (8, 22), 0.40)
        draw_label(
            t_h5, f"Init-HD @500 | {rh5['psnr']:.2f}dB (<5cm {rh5['depth']['within05']*100:.0f}%)", (8, 22), 0.40
        )
        draw_label(
            t_b3, f"Init-B @3000 | {rb3['psnr']:.2f}dB (<5cm {rb3['depth']['within05']*100:.0f}%)", (8, 22), 0.40
        )
        rows.append(np.hstack([t_real, t_a5, t_b5, t_h5, t_b3]))

    if rows:
        strip = np.vstack(rows)
        cv2.imwrite(str(out_path), strip, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"Saved qualitative strip: {out_path} ({strip.shape[1]}x{strip.shape[0]})", flush=True)
    return out_path


def run_closed_loop_ab(
    run_dir: Path,
    prep_from: Path,
    out_dir: Path,
    *,
    target_seeds: int = 180_000,
    width: int = 896,
    steps_scale: float = 1.0,
) -> dict[str, Any]:
    """Run the complete Closed-Loop Feed-Forward A vs B -> 3DGS initialization benchmark."""
    t_all = time.time()
    run_dir = Path(run_dir).expanduser().resolve()
    prep_from = Path(prep_from).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    configure_runtime(run_dir, out_dir)

    # 1. Load source clouds (A_visual/A_rgb, B_sparse, HD_metric seed.npz) — already in room coordinates!
    a_path = _find_cloud(run_dir, ("A_visual.ply", "A_rgb.ply"))
    b_path = _find_cloud(run_dir, ("B_sparse.ply",))
    hd_seed_path = prep_from / "seed.npz"
    if not hd_seed_path.is_file():
        raise FileNotFoundError(f"Missing HD_metric seed.npz in --prep-from: {hd_seed_path}")
    views_path = prep_from / "views.json"
    if not views_path.is_file():
        raise FileNotFoundError(f"Missing views.json in --prep-from: {views_path}")

    a_xyz, a_rgb = loadply(a_path)
    b_xyz, b_rgb = loadply(b_path)
    with np.load(hd_seed_path) as hd_npz:
        hd_xyz = hd_npz["geo"][:, :3].astype(np.float32)
        hd_rgb = hd_npz["rgb"].astype(np.float32)

    placement_path = run_dir / "evidence/placement.json"
    placement_meta = read(placement_path) if placement_path.is_file() else None

    ref_3d_path = run_dir / "data/holdout/test.npz"
    ref_3d_xyz = np.load(ref_3d_path)["xyz"] if ref_3d_path.is_file() else None

    # Match seed density across A, B, HD cleanly (within [120k, 250k], bounded by HD seed count).
    matched_n = int(min(max(120_000, target_seeds), max(120_000, len(hd_xyz))))
    print(f"Building 3 density-matched Gaussian seeds (~{matched_n:,} points, identical PCA normals):", flush=True)
    seed_a = build_matched_seed("Init-A", a_xyz, a_rgb, matched_n, ref_3d_xyz)
    seed_b = build_matched_seed("Init-B", b_xyz, b_rgb, matched_n, ref_3d_xyz)
    seed_hd = build_matched_seed("Init-HD", hd_xyz, hd_rgb, matched_n, ref_3d_xyz)
    del a_xyz, a_rgb, b_xyz, b_rgb, hd_xyz, hd_rgb

    # 2. Load 174 base views + holdout test context (58 views + 242,550 LiDAR depth points).
    h = width * 3 // 4
    all_views, all_ims, all_masks = _load_base_views_and_tensors(run_dir, prep_from, width, h)
    holdout = _prepare_holdout_context(run_dir)
    held_idx = {int(r["index"]) for r in holdout["cams"]}
    assert not held_idx.intersection(int(r["index"]) for r in all_views), "Holdout leakage detected in views.json!"

    # Choose 4 diverse held-out views for qualitative strip.
    all_keys = [f"{int(r['index']):03d}_{int(r['stream'])}" for r in holdout["cams"]]
    preferred = ["125_0", "027_0", "089_0", "098_0"]
    visual_keys = [k for k in preferred if k in all_keys]
    if len(visual_keys) < 4:
        picks = np.linspace(0, len(all_keys) - 1, min(4, len(all_keys))).round().astype(int)
        visual_keys = [all_keys[i] for i in picks]
    capture_set = set(visual_keys)

    scorer = make_lpips_scorer()

    # Step schedules (cleanly scaled if --steps-scale != 1.0).
    s_a1 = tuple(max(50, int(round(s * steps_scale))) for s in (500, 1500, 3000))
    sp_a1 = tuple(max(40, int(round(s * steps_scale))) for s in (1000, 2000))
    n_a1 = s_a1[-1]

    s_a2 = max(100, int(round(2500 * steps_scale)))
    sp_a2 = (max(50, int(round(1000 * steps_scale))),)

    # 3. Axis 1 — Convergence Speed Curve (Full 174 base views, checkpoints at 500, 1500, 3000 @ 896px).
    print("\n=== Axis 1: Convergence Speed Curve (174 Base Views) ===", flush=True)
    full_idx = list(range(len(all_views)))
    axis1_res = {}
    axis1_caps = {}
    for seed in (seed_a, seed_b, seed_hd):
        res, caps = run_ab_training(
            f"axis1_{seed['label'].replace('-', '')}",
            seed,
            full_idx,
            all_views,
            all_ims,
            all_masks,
            holdout,
            out_dir,
            w=width,
            total_steps=n_a1,
            eval_steps=s_a1,
            split_steps=sp_a1,
            split_add=35_000,
            scorer=scorer,
            capture_keys=capture_set,
            capture_at_steps={s_a1[0], s_a1[-1]},
        )
        axis1_res[seed["label"]] = res
        axis1_caps[seed["label"]] = caps

    # 4. Axis 2 — Sparse-View Regime (24 views and 48 views, 2500 steps @ 896px).
    print("\n=== Axis 2: Sparse-View Regime (24 and 48 Views) ===", flush=True)
    sub_24 = select_sparse_subset_fps(all_views, 24)
    sub_48 = select_sparse_subset_fps(all_views, 48)
    assert sub_24 == sub_48[: len(sub_24)], "Expected nested FPS sparse subsets (24 subset of 48)."

    axis2_res: dict[str, dict[str, Any]] = {"views_24": {}, "views_48": {}}
    sparse24_caps: dict[str, dict[str, dict[str, Any]]] = {}
    for tag, subset in (("views_24", sub_24), ("views_48", sub_48)):
        for seed in (seed_a, seed_b):
            res, caps = run_ab_training(
                f"axis2_{tag}_{seed['label'].replace('-', '')}",
                seed,
                subset,
                all_views,
                all_ims,
                all_masks,
                holdout,
                out_dir,
                w=width,
                total_steps=s_a2,
                eval_steps=(s_a2,),
                split_steps=sp_a2,
                split_add=35_000,
                scorer=scorer,
                capture_keys=capture_set if tag == "views_24" else None,
                capture_at_steps={s_a2} if tag == "views_24" else None,
            )
            axis2_res[tag][seed["label"]] = res
            if tag == "views_24" and s_a2 in caps:
                sparse24_caps[seed["label"]] = caps[s_a2]

    # 5. Summarize quantitative B-minus-A deltas across all regimes.
    def _delta(b_val, a_val):
        return None if (a_val is None or b_val is None) else float(b_val - a_val)

    def _pair_delta(b_ckpt, a_ckpt):
        return dict(
            phys_psnr_db=_delta(b_ckpt["physical_hdr"]["psnr"], a_ckpt["physical_hdr"]["psnr"]),
            canon_psnr_db=_delta(b_ckpt["canonical"]["psnr"], a_ckpt["canonical"]["psnr"]),
            phys_ssim=_delta(b_ckpt["physical_hdr"]["ssim"], a_ckpt["physical_hdr"]["ssim"]),
            phys_lpips=_delta(b_ckpt["physical_hdr"]["lpips"], a_ckpt["physical_hdr"]["lpips"]),
            depth_within05=_delta(b_ckpt["depth"]["within05"], a_ckpt["depth"]["within05"]),
            depth_medae_m=_delta(b_ckpt["depth"]["medae"], a_ckpt["depth"]["medae"]),
            depth_front10=_delta(b_ckpt["depth"]["front10"], a_ckpt["depth"]["front10"]),
        )

    deltas = {
        "axis1_step_500": _pair_delta(
            axis1_res["Init-B"]["checkpoints"][str(s_a1[0])],
            axis1_res["Init-A"]["checkpoints"][str(s_a1[0])],
        ),
        "axis1_step_3000": _pair_delta(
            axis1_res["Init-B"]["checkpoints"][str(s_a1[-1])],
            axis1_res["Init-A"]["checkpoints"][str(s_a1[-1])],
        ),
        "axis2_views_24": _pair_delta(
            axis2_res["views_24"]["Init-B"]["checkpoints"][str(s_a2)],
            axis2_res["views_24"]["Init-A"]["checkpoints"][str(s_a2)],
        ),
        "axis2_views_48": _pair_delta(
            axis2_res["views_48"]["Init-B"]["checkpoints"][str(s_a2)],
            axis2_res["views_48"]["Init-A"]["checkpoints"][str(s_a2)],
        ),
    }

    report = dict(
        experiment="closed_loop_feedforward_ab_to_3dgs",
        run_dir=str(run_dir),
        prep_from=str(prep_from),
        out_dir=str(out_dir),
        elapsed_total_s=round(time.time() - t_all, 1),
        source_clouds=dict(
            A=str(a_path),
            B=str(b_path),
            HD=str(hd_seed_path),
            already_in_room_coordinates=True,
            alignment_note=(
                "Verified via export_aligned_clouds.py: A_visual.ply and B_sparse.ply are rigidly "
                "placed in room coordinates (scale=1.0, det=1.0, anchored at v00) without rescaling A."
            ),
            placement_evidence=placement_meta,
        ),
        seed_audits={
            "Init-A": seed_a["audit"],
            "Init-B": seed_b["audit"],
            "Init-HD": seed_hd["audit"],
        },
        protocol=dict(
            width=width,
            height=h,
            n_base_views=len(all_views),
            n_heldout_views=len(holdout["cams"]),
            n_heldout_depth_obs=holdout["n_depth_obs"],
            lpips_backend=getattr(scorer, "backend", None),
            depth_supervision_used=False,
            position_anchor_weight=0.0,
            pose_optimization=False,
            sh_degree=1,
            axis1_eval_steps=list(s_a1),
            axis2_steps=s_a2,
            sparse_24_view_indices=sub_24,
            sparse_48_view_indices=sub_48,
        ),
        axis1_convergence=axis1_res,
        axis2_sparse_view=axis2_res,
        deltas_B_minus_A=deltas,
    )

    # 6. Save publication-ready matplotlib curves, qualitative visual strip, and JSON report.
    curves_path = plot_closed_loop_curves(report, out_dir / "closed_loop_ab_curves.png")
    visual_path = save_closed_loop_visual(
        sparse24_caps.get("Init-A", {}),
        sparse24_caps.get("Init-B", {}),
        axis1_caps["Init-A"].get(s_a1[0], {}),
        axis1_caps["Init-B"].get(s_a1[0], {}),
        axis1_caps["Init-HD"].get(s_a1[0], {}),
        axis1_caps["Init-B"].get(s_a1[-1], {}),
        visual_keys,
        out_dir / "closed_loop_ab_visual.jpg",
    )
    report["artifacts"] = dict(
        results_json=str(out_dir / "closed_loop_ab_results.json"),
        curves_png=str(curves_path) if curves_path else None,
        visual_jpg=str(visual_path),
    )
    save(out_dir / "closed_loop_ab_results.json", report)

    print("\n=== Closed-Loop A vs B -> 3DGS Summary ===", flush=True)
    for name, d in deltas.items():
        print(
            f"Delta (B - A) {name:16s}: dPSNR={d['phys_psnr_db']:+.2f} dB, "
            f"dSSIM={d['phys_ssim']:+.4f}, dWithin05={d['depth_within05']*100:+.1f}%, "
            f"dMedAE={d['depth_medae_m']*100:+.2f} cm, dFront10={d['depth_front10']*100:+.1f}%",
            flush=True,
        )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m room_recon.experiments.closed_loop_ab",
        description="Closed-loop Feed-Forward A vs B -> 3DGS initialization convergence & sparse-view study.",
    )
    p.add_argument("--run", required=True, type=Path, help="Completed --showcase main_run directory.")
    p.add_argument(
        "--prep-from",
        required=True,
        type=Path,
        help="Prepared training directory (e.g. hd_hdr or hd_pro) containing seed.npz and views.json.",
    )
    p.add_argument("--out", required=True, type=Path, help="Output directory for closed-loop A/B results.")
    p.add_argument("--target-seeds", type=int, default=180_000, help="Matched initial seed count (default: 180000).")
    p.add_argument("--width", type=int, default=896, help="Training width in pixels (default: 896).")
    p.add_argument("--steps-scale", type=float, default=1.0, help="Multiplier on step counts (default: 1.0).")
    args = p.parse_args(argv)
    run_closed_loop_ab(
        args.run,
        args.prep_from,
        args.out,
        target_seeds=args.target_seeds,
        width=args.width,
        steps_scale=args.steps_scale,
    )


if __name__ == "__main__":
    main()
