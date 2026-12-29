"""Zero-leakage Multi-Sequence Generalization Benchmark on Sequence 104938.

Builds a completely self-contained room coordinate frame, disjoint holdout split,
holdout-excluded static LiDAR surface, held-out 3D LiDAR + RGB + depth benchmarks,
multi-angle training views, edge-clean LiDAR depth targets, and colored Gaussian seeds
strictly from ``main_run/data/104938`` (plus global hand-eye extrinsics from ``104318``)
with zero hardcoded ``105440`` constants.

Trains and evaluates two controlled 3DGS models on the exact same seeds and views:
  1. ``104938 Baseline`` (SH-1, per-view affine exposure, no depth lock)
  2. ``104938 GeoLock-LinearHDR`` (native linear-radiance CUDA HDR, edge-clean depth lock,
     planar-gated SH-2, rendered normal consistency, structural surfel reg, robust occluder mask)

Also extracts a watertight TSDF mesh from ``104938 GeoLock-LinearHDR``, evaluates it against
disjoint held-out 3D LiDAR (``test_104938.npz``), and writes a 5-column visual comparison
contact sheet (``seq104938_compare.jpg``) and full JSON report (``seq104938_results.json``).

CLI:
    python -m room_recon.experiments.seq104938_benchmark --run <main_run_dir> --out <out_dir>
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
import torch.nn.functional as fn
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from torch.nn.functional import max_pool2d

from room_recon.evaluation.heldout_coverage import stats as cloud_distance_stats
from room_recon.evaluation.heldout_photos import F as EVAL_FOCAL
from room_recon.evaluation.heldout_photos import FOV as EVAL_FOV
from room_recon.evaluation.heldout_photos import H as EVAL_H
from room_recon.evaluation.heldout_photos import W as EVAL_W
from room_recon.experiments import (
    colorize_depth,
    compute_laplacian_sharpness,
    configure_runtime,
    depth_stats,
    depth_to_normals,
    draw_label,
    init_hdr_compat,
    is_linear_hdr_compat,
    load_checkpoint,
    make_lpips_scorer,
    photometric_metrics,
    render_display_rgb_compat,
    save_checkpoint,
    splat_full,
    srgb_to_linear_init_compat,
)
from room_recon.feedforward.split_views import raster, sparse, virtual
from room_recon.gaussian.cuda_rasterizer import Rquat, T
from room_recon.gaussian.hdr_model import (
    apply_physical_exposure,
    hdr_reg_loss,
    learnable_hdr_tensors,
    summarize_hdr,
    view_shutters,
)
from room_recon.gaussian.optimize_gaussians import _resize_sh, ssim, ssim_rgb
from room_recon.hd_geometry.extract_mesh import (
    _color_vertices,
    _fill_pinholes,
    _filter_mesh_components,
    _integrate_tsdf,
    _write_mesh_obj,
    _write_mesh_ply,
)
from room_recon.sensor.camera_geometry import Kmat, central, frames, global_shutter, rate, segment
from room_recon.sensor.decode_capture import data, lidar, read, save
from room_recon.sensor.fit_extrinsics import calibration
from room_recon.sensor.lidar_odometry import tr, traj, unit, voxel

SEQ_DEFAULT = 104938
PER_GAUSSIAN_META = {"planar", "n_ref"}


def _rodrigues_align(src_vec: np.ndarray, dst_vec: np.ndarray) -> np.ndarray:
    """Return minimal-angle 3x3 rotation matrix mapping unit vector ``src_vec`` to ``dst_vec``."""
    a = unit(np.asarray(src_vec, dtype=np.float64))
    b = unit(np.asarray(dst_vec, dtype=np.float64))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = unit(np.cross(a, ortho))
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def _fit_axis_plane(pts: np.ndarray, axis: int, init_val: float, bands=(0.065, 0.045, 0.030, 0.020)):
    """Iteratively fit a plane near ``pts[:, axis] == init_val`` via SVD."""
    sub = pts[np.abs(pts[:, axis] - init_val) < bands[0]]
    if len(sub) < 120:
        return None
    n = np.eye(3, dtype=np.float64)[axis]
    c = sub.mean(0)
    for band in bands:
        if len(sub) < 80:
            return None
        c = sub.mean(0)
        delta = sub - c
        n = np.linalg.svd(delta.T @ delta)[2][-1]
        if n[axis] < 0:
            n = -n
        sub = sub[np.abs(delta @ n) < band]
    if len(sub) < 80:
        return None
    mad = float(np.median(np.abs((sub - c) @ n)))
    return dict(normal=n, center=c, count=int(len(sub)), mad=mad)


def _modal_bound(vals: np.ndarray, side: str) -> float:
    """Find robust modal room boundary on lower ('lo') or upper ('hi') side of a 1D axis."""
    p_lo, p_hi = np.percentile(vals, [1.0, 99.0])
    span = max(0.5, float(p_hi - p_lo))
    if side == "lo":
        band = vals[(vals >= p_lo - 0.15) & (vals <= p_lo + 0.18 * span)]
        fallback = float(np.percentile(vals, 1.5))
    else:
        band = vals[(vals <= p_hi + 0.15) & (vals >= p_hi - 0.18 * span)]
        fallback = float(np.percentile(vals, 98.5))
    if len(band) < 200:
        return fallback
    b_lo, b_hi = float(band.min()), float(band.max())
    if b_hi - b_lo < 0.03:
        return float(np.median(band))
    edges = np.arange(b_lo, b_hi + 0.015, 0.015)
    if len(edges) < 3:
        return float(np.median(band))
    hist, _ = np.histogram(band, bins=edges)
    smooth = gaussian_filter1d(hist.astype(np.float64), sigma=2.0)
    peak_val = float(edges[int(np.argmax(smooth))] + 0.0075)
    for tol in (0.06, 0.035, 0.025):
        near = band[np.abs(band - peak_val) < tol]
        if len(near) < 80:
            return fallback
        peak_val = float(np.median(near))
    return peak_val


def compute_room_frame(seq_id: int, out_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Derive a clean orthogonal room frame ``(A, origin, span)`` automatically from ``localmap.npy``.

    Uses local PCA surface normals on 4 cm voxels to recover the true gravity/floor-ceiling axis
    (robust to arbitrary initial tilt up to ~20 deg) and the dominant Manhattan wall yaw angle,
    then places the origin at the modal lower walls/floor so coordinates start cleanly near [0, 0, 0].
    """
    frame_path = out_dir / f"frame_{seq_id}.json"
    if frame_path.is_file() and not force:
        info = read(frame_path)
        print(f"Loaded cached room frame for {seq_id}: span={np.round(info['span'], 3)}", flush=True)
        return info

    raw_pts = np.load(data(seq_id) / "localmap.npy").astype(np.float64)
    finite = np.all(np.isfinite(raw_pts), axis=1)
    raw_pts = raw_pts[finite]
    lo_clip = np.percentile(raw_pts, 0.5, axis=0)
    hi_clip = np.percentile(raw_pts, 99.5, axis=0)
    pts = raw_pts[np.all((raw_pts >= lo_clip) & (raw_pts <= hi_clip), axis=1)]

    # 1. Compute local PCA normals once on a 4 cm voxelized cloud (immune to global tilt & yaw).
    ix = np.unique(voxel(pts, 0.04), return_index=True)[1]
    vp = pts[ix]
    tree = cKDTree(vp)
    k_nb = min(13, len(vp))
    _, nbrs = tree.query(vp, k=k_nb, workers=4)
    nb = vp[nbrs]
    delta = nb - nb.mean(axis=1, keepdims=True)
    eig, vec = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    normals = vec[:, :, 0]
    planar = eig[:, 0] < 0.14 * np.maximum(eig[:, 1], 1e-9)

    # 2. Level Z-axis from horizontal planar floor/ceiling patches (oriented +Z).
    horiz = planar & (np.abs(normals[:, 2]) > np.cos(np.deg2rad(22.0)))
    if horiz.sum() >= 60:
        hn = normals[horiz].copy()
        hn[hn[:, 2] < 0] *= -1.0
        u0 = unit(np.median(hn, axis=0))
        inliers_h = hn[(hn @ u0) > np.cos(np.deg2rad(6.0))]
        u_up = unit(inliers_h.mean(axis=0)) if len(inliers_h) >= 30 else u0
    else:
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_level = _rodrigues_align(u_up, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    # Refine Z-leveling with full-cloud robust floor/ceiling plane fits now that tilt is <0.5 deg.
    q0 = pts @ R_level.T
    z0_lo, z0_hi = float(np.percentile(q0[:, 2], 1.5)), float(np.percentile(q0[:, 2], 98.5))
    floor_fit = _fit_axis_plane(q0, 2, z0_lo)
    ceil_fit = _fit_axis_plane(q0, 2, z0_hi)
    fine_up = []
    for fit in (floor_fit, ceil_fit):
        if fit is not None and fit["count"] >= 200 and fit["normal"][2] > np.cos(np.deg2rad(6.0)):
            fine_up.append(fit["normal"] * fit["count"])
    if fine_up:
        R_fine = _rodrigues_align(unit(np.sum(fine_up, axis=0)), np.array([0.0, 0.0, 1.0], dtype=np.float64))
        R_level = R_fine @ R_level

    # 3. Detect dominant Manhattan room wall yaw from leveled vertical planar wall normals.
    n_lev = normals @ R_level.T
    vp_lev = vp @ R_level.T
    z_l0, z_l1 = float(np.percentile(vp_lev[:, 2], 2.0)), float(np.percentile(vp_lev[:, 2], 98.0))
    vert = (
        planar
        & (np.abs(n_lev[:, 2]) < 0.20)
        & (vp_lev[:, 2] > z_l0 + 0.30)
        & (vp_lev[:, 2] < z_l1 - 0.25)
    )
    wall_n = n_lev[vert]

    if len(wall_n) >= 60:
        theta = np.arctan2(wall_n[:, 1], wall_n[:, 0]) % (0.5 * np.pi)
        n_bins = 180
        hist, edges = np.histogram(theta, bins=n_bins, range=(0.0, 0.5 * np.pi))
        smooth = gaussian_filter1d(hist.astype(np.float64), sigma=2.5, mode="wrap")
        phi0 = float(edges[int(np.argmax(smooth))] + (0.25 * np.pi / n_bins))
        ang_diff = np.abs(np.angle(np.exp(1j * 4.0 * (theta - phi0)))) / 4.0
        inliers_w = theta[ang_diff < np.deg2rad(6.5)]
        if len(inliers_w) >= 20:
            phi = float(
                (np.arctan2(np.sin(4.0 * inliers_w).mean(), np.cos(4.0 * inliers_w).mean()) % (2 * np.pi)) / 4.0
            )
        else:
            phi = phi0
    else:
        cov_xy = np.cov(vp_lev[:, :2].T)
        _, vec_xy = np.linalg.eigh(cov_xy)
        phi = float(np.arctan2(vec_xy[1, 0], vec_xy[0, 0]) % (0.5 * np.pi))

    A = Rotation.from_euler("z", -phi).as_matrix() @ R_level
    q1 = pts @ A.T
    span_xy = np.percentile(q1[:, :2], 98.0, axis=0) - np.percentile(q1[:, :2], 2.0, axis=0)
    if span_xy[0] > span_xy[1]:
        # Standardize convention: shorter horizontal span along X, longer along Y.
        A = Rotation.from_euler("z", 0.5 * np.pi).as_matrix() @ A
        q1 = pts @ A.T

    # 4. Modal origin and room dimensions.
    lo = np.array([_modal_bound(q1[:, j], "lo") for j in range(3)], dtype=np.float64)
    hi = np.array([_modal_bound(q1[:, j], "hi") for j in range(3)], dtype=np.float64)
    span = hi - lo

    assert abs(np.linalg.det(A) - 1.0) < 1e-5, f"Non-orthogonal A: det={np.linalg.det(A)}"
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-5)
    assert (1.8 <= span[0] <= 12.0) and (1.8 <= span[1] <= 16.0) and (1.8 <= span[2] <= 6.5), (
        f"Unexpected automatic room span for {seq_id}: {span.tolist()}"
    )

    box_lo = np.array([-0.10, -0.10, -0.08], dtype=np.float64)
    box_hi = span + np.array([0.18, 0.35, 0.25], dtype=np.float64)
    info = dict(
        seq_id=int(seq_id),
        A=A.tolist(),
        origin=lo.tolist(),
        span=span.tolist(),
        box_lo=box_lo.tolist(),
        box_hi=box_hi.tolist(),
        wall_yaw_deg=float(np.rad2deg(phi)),
        level_tilt_deg=float(np.rad2deg(np.arccos(np.clip(R_level[2, 2], -1.0, 1.0)))),
        n_localmap_pts=int(len(pts)),
        n_wall_patches=int(len(wall_n)),
    )
    save(frame_path, info)
    print(
        f"Auto room frame {seq_id}: span={np.round(span, 3)} m, "
        f"tilt={info['level_tilt_deg']:.2f} deg, yaw={info['wall_yaw_deg']:.2f} deg",
        flush=True,
    )
    return info


def roompose_seq(seq_id: int, i: int, k: int, V: np.ndarray, A: np.ndarray, ori: np.ndarray) -> np.ndarray:
    """Compute 4x4 camera-to-room pose for sequence ``seq_id``, frame ``i``, lens ``k``."""
    R, C, dt = calibration()
    Rw, cw = tr(seq_id)(central(seq_id, i) + dt)
    g = np.eye(4, dtype=np.float64)
    g[:3, :3] = A @ Rw @ R[k].T @ V
    g[:3, 3] = A @ (cw + Rw @ C[k]) - ori
    return g


def build_holdout_split(seq_id: int, out_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Construct a strict zero-leakage train/dev/test timestamp split for sequence ``seq_id``."""
    split_path = out_dir / f"split_{seq_id}.json"
    if split_path.is_file() and not force:
        info = read(split_path)
        print(
            f"Loaded cached split {seq_id}: train={len(info['train_indices'])}, "
            f"dev={len(info['dev_indices'])}, test={len(info['test_indices'])}, "
            f"min_gap={info['min_time_gap_s']:.2f}s",
            flush=True,
        )
        return info

    fr = frames(seq_id)
    scans = np.load(data(seq_id) / "scans.npy")
    track = np.load(data(seq_id) / "track.npz")["poses"]
    _, _, dt = calibration()
    t_lo = max(float(scans[0, 5]) + 0.08, float(track[0, 0]) + 0.05)
    t_hi = min(float(scans[-1, 6]) - 0.08, float(track[-1, 0]) - 0.05)
    raw_dir = data(seq_id) / "raw"

    valid: list[int] = []
    for i in range(len(fr)):
        if not ((raw_dir / f"{i:03d}_0.jpg").is_file() and (raw_dir / f"{i:03d}_1.jpg").is_file()):
            continue
        t_lid = float(central(seq_id, i) + dt)
        if t_lo <= t_lid <= t_hi:
            valid.append(int(i))
    assert len(valid) >= 15, f"Too few valid frames in {seq_id}: {len(valid)}"

    # Every 5th frame (avoiding first and last valid frames) is held out; 1/3 dev, 2/3 test.
    step = 5 if len(valid) >= 25 else 4
    held_all = [valid[pos] for pos in range(step - 1, len(valid) - 1, step)]
    dev_indices = held_all[::3]
    dev_set = set(dev_indices)
    test_indices = [i for i in held_all if i not in dev_set]
    held_set = set(held_all)
    held_times = np.array([central(seq_id, i) for i in held_all], dtype=np.float64)

    train_indices = [
        i
        for i in valid
        if i not in held_set and float(np.min(np.abs(central(seq_id, i) - held_times))) > 0.5
    ]
    assert not (set(train_indices) & held_set)
    assert not (set(dev_indices) & set(test_indices))
    train_times = np.array([central(seq_id, i) for i in train_indices], dtype=np.float64)
    min_gap = float(np.min(np.abs(train_times[:, None] - held_times[None, :])))
    assert min_gap > 0.5, f"Holdout temporal gap violation: {min_gap:.3f}s"

    info = dict(
        seq_id=int(seq_id),
        n_valid_frames=int(len(valid)),
        train_indices=train_indices,
        dev_indices=dev_indices,
        test_indices=test_indices,
        held_indices=held_all,
        min_time_gap_s=min_gap,
        exclusion_half_s=0.25,
    )
    save(split_path, info)
    print(
        f"Split {seq_id}: train={len(train_indices)} frames, dev={len(dev_indices)} ({2*len(dev_indices)} views), "
        f"test={len(test_indices)} ({2*len(test_indices)} views), min_gap={min_gap:.2f}s",
        flush=True,
    )
    return info


def build_hits_and_surface(
    seq_id: int, frame_info: dict[str, Any], split_info: dict[str, Any], out_dir: Path, *, force: bool = False
) -> np.ndarray:
    """Build holdout-excluded ``hits_104938.npy`` and 9 mm PCA ``surface_104938.npy``."""
    hits_path = out_dir / f"hits_{seq_id}.npy"
    surf_path = out_dir / f"surface_{seq_id}.npy"
    if surf_path.is_file() and hits_path.is_file() and not force:
        surf = np.load(surf_path)
        print(f"Loaded cached surface {surf_path.name}: {surf.shape}", flush=True)
        return surf

    A = np.asarray(frame_info["A"], dtype=np.float64)
    ori = np.asarray(frame_info["origin"], dtype=np.float64)
    box_lo = np.asarray(frame_info["box_lo"], dtype=np.float64)
    box_hi = np.asarray(frame_info["box_hi"], dtype=np.float64)
    _, _, dt = calibration()
    held_idx = split_info["held_indices"]
    excl = float(split_info["exclusion_half_s"])
    # Exclude +/-0.25 s around BOTH central(i) and central(i)+dt (strictly covers +/-0.24 s).
    held_t_raw = np.sort(np.array([central(seq_id, i) for i in held_idx], dtype=np.float64))
    held_t_lid = np.sort(np.array([central(seq_id, i) + dt for i in held_idx], dtype=np.float64))
    pad_raw = np.r_[-1e4, held_t_raw, 1e6]
    pad_lid = np.r_[-1e4, held_t_lid, 1e6]

    f = traj(seq_id)
    a = lidar(seq_id)
    scans = np.load(data(seq_id) / "scans.npy")

    batches = []
    for group in range(0, len(scans), 20):
        ff = scans[group : group + 20]
        b = a[int(ff[0, 3]) : int(ff[-1, 3] + ff[-1, 4])]
        r = np.linalg.norm(b[:, :3], axis=1)
        t_pts = b[:, 4].astype(np.float64)
        ix_r = np.searchsorted(pad_raw, t_pts)
        ix_l = np.searchsorted(pad_lid, t_pts)
        ok_t = (
            (np.minimum(t_pts - pad_raw[ix_r - 1], pad_raw[ix_r] - t_pts) > excl)
            & (np.minimum(t_pts - pad_lid[ix_l - 1], pad_lid[ix_l] - t_pts) > excl)
        )
        b = b[(r > 0.57) & (r < 10.0) & (b[:, 5] < 16) & ok_t]
        if not len(b):
            continue
        t0 = float(ff[0, 1])
        tm = np.rint((b[:, 4] - t0) * 1000.0).astype(int)
        R_m, c_m = f(np.arange(tm.min(), tm.max() + 1) * 0.001 + t0)
        idx = tm - tm.min()
        xyz = (np.einsum("ijk,ik->ij", R_m[idx], b[:, :3]) + c_m[idx]) @ A.T - ori
        good = np.all((xyz > box_lo) & (xyz < box_hi), axis=1)
        xyz = xyz[good]
        b = b[good]
        if not len(xyz):
            continue
        ii = np.unique(voxel(xyz, 0.009), return_index=True)[1]
        batches.append(np.c_[xyz[ii], b[ii, 3:5]].astype(np.float32))
        if group % 200 == 0:
            print(f"accumulate {seq_id} scan {group}/{len(scans)}", flush=True)

    hits = np.vstack(batches)
    del batches
    np.save(hits_path, hits)
    print(f"Saved {hits_path.name}: {hits.shape} (zero-leakage exclusion +/-{excl:.2f}s)", flush=True)

    # 9 mm voxel averaging + spatial corroboration + PCA normals and planar flag.
    h = voxel(hits[:, :3], 0.009)
    _, inv, n_cnt = np.unique(h, return_inverse=True, return_counts=True)
    del h
    y = np.column_stack([np.bincount(inv, weights=col) / n_cnt for col in hits[:, :3].T]).astype(np.float32)
    lo_t = np.full(len(n_cnt), 1e5, dtype=np.float32)
    hi_t = np.full(len(n_cnt), -1e5, dtype=np.float32)
    np.minimum.at(lo_t, inv, hits[:, 4])
    np.maximum.at(hi_t, inv, hits[:, 4])
    del hits, inv

    tree = cKDTree(y)
    out = []
    for j in range(0, len(y), 95000):
        chunk = y[j : j + 95000]
        d, k = tree.query(chunk, k=13, workers=4)
        spread = hi_t[k].max(1) - lo_t[k].min(1)
        valid = (d[:, -1] < 0.065) & (((spread > 0.50) & (n_cnt[k].sum(1) >= 12)) | (n_cnt[k].sum(1) >= 22))
        if not valid.any():
            continue
        nb = y[k[valid]]
        ctr = nb.mean(1)
        delta = nb - ctr[:, None]
        eig, vec = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        normal = vec[:, :, 0]
        planar = eig[:, 0] < 0.24 * np.maximum(eig[:, 1], 1e-9)
        q = chunk[valid].copy()
        dist_p = np.einsum("ij,ij->i", ctr - q, normal)
        q[planar] += (0.7 * dist_p[planar])[:, None] * normal[planar]
        out.append(np.c_[q, normal, planar.astype(np.float32), n_cnt[k[valid, 0]], d[valid, 6]].astype(np.float32))
    surf = np.vstack(out)
    np.save(surf_path, surf)
    print(f"Saved {surf_path.name}: {surf.shape} (planar={float((surf[:, 6] > 0.5).mean()):.3f})", flush=True)
    return surf


def build_holdout_benchmarks(
    seq_id: int, frame_info: dict[str, Any], split_info: dict[str, Any], out_dir: Path, *, force: bool = False
) -> dict[str, Any]:
    """Build disjoint held-out 3D LiDAR (``test_104938.npz``) and dev/test RGB + range benchmarks."""
    test_3d_path = out_dir / f"test_{seq_id}.npz"
    test_cam_path = out_dir / "test_camera.json"
    test_ref_path = out_dir / "test_ref.npz"
    test_rng_path = out_dir / "test_ranges.npz"
    dev_cam_path = out_dir / "dev_camera.json"
    dev_ref_path = out_dir / "dev_ref.npz"
    dev_rng_path = out_dir / "dev_ranges.npz"

    if (
        not force
        and test_3d_path.is_file()
        and test_cam_path.is_file()
        and test_ref_path.is_file()
        and test_rng_path.is_file()
        and dev_cam_path.is_file()
        and dev_ref_path.is_file()
        and dev_rng_path.is_file()
    ):
        print(f"Loaded cached holdout benchmarks for {seq_id}", flush=True)
        return dict(
            n_test_3d=int(len(np.load(test_3d_path)["xyz"])),
            n_test_views=len(read(test_cam_path)),
            n_dev_views=len(read(dev_cam_path)),
        )

    A = np.asarray(frame_info["A"], dtype=np.float64)
    ori = np.asarray(frame_info["origin"], dtype=np.float64)
    box_lo = np.asarray(frame_info["box_lo"], dtype=np.float64)
    box_hi = np.asarray(frame_info["box_hi"], dtype=np.float64)
    _, _, dt = calibration()
    f = tr(seq_id)

    # 1. Held-out 3D LiDAR ground truth strictly from +/-55 ms windows around held-out test timestamps.
    xyz_parts = []
    idx_parts = []
    for i in split_info["test_indices"]:
        t = float(central(seq_id, i) + dt)
        a = segment(seq_id, t, 0.055)
        a = a[np.linalg.norm(a[:, :3], axis=1) > 0.57]
        if not len(a):
            continue
        ticks = np.rint((a[:, 4] - t) * 1000.0).astype(int)
        R_m, c_m = f(t + 0.001 * np.arange(ticks.min(), ticks.max() + 1))
        k_off = ticks - ticks.min()
        p = (np.einsum("ijk,ik->ij", R_m[k_off], a[:, :3]) + c_m[k_off]) @ A.T - ori
        keep = np.all((p > box_lo) & (p < box_hi), axis=1)
        p = p[keep]
        if len(p):
            xyz_parts.append(p.astype(np.float32))
            idx_parts.append(np.full(len(p), i, dtype=np.int16))
    pts_all = np.vstack(xyz_parts)
    src_all = np.concatenate(idx_parts)
    ix = np.unique(voxel(pts_all, 0.03), return_index=True)[1]
    np.savez_compressed(test_3d_path, xyz=pts_all[ix], idx=src_all[ix])
    print(f"Saved held-out 3D LiDAR {test_3d_path.name}: {len(ix):,} unique 3cm points", flush=True)

    # 2. Held-out RGB + sparse LiDAR depth maps at 504x378 (FOV=101, both lenses 0 & 1).
    counts = {}
    for part, indices in (("dev", split_info["dev_indices"]), ("test", split_info["test_indices"])):
        meta = []
        refs = []
        depths = []
        for i in indices:
            for k in (0, 1):
                V = virtual(seq_id, i, k, 0.0, 0.0)
                pose = roompose_seq(seq_id, i, k, V, A, ori)
                im_bgr = global_shutter(seq_id, i, k, EVAL_W, EVAL_H, EVAL_FOV, V)
                sp = sparse(seq_id, i, k, V, 1120, 840, EVAL_FOV)
                z_map = raster(sp, EVAL_W, EVAL_H)
                refs.append(im_bgr[:, :, ::-1])
                depths.append(z_map)
                meta.append(dict(id=int(seq_id), index=int(i), stream=int(k), lens=int(k), pose=pose, V=V))
        save(out_dir / f"{part}_camera.json", meta)
        np.savez_compressed(out_dir / f"{part}_ref.npz", rgb=np.stack(refs))
        np.savez_compressed(out_dir / f"{part}_ranges.npz", depth=np.stack(depths))
        n_depth_obs = int(sum(np.count_nonzero(d) for d in depths))
        counts[f"n_{part}_views"] = len(meta)
        counts[f"n_{part}_depth_obs"] = n_depth_obs
        print(
            f"Built {seq_id} {part} holdout: {len(meta)} views (504x378), {n_depth_obs:,} sparse LiDAR depths",
            flush=True,
        )
    counts["n_test_3d"] = int(len(ix))
    return counts


def _pick_spaced(items: list[Any], limit: int) -> list[Any]:
    if len(items) <= limit:
        return list(items)
    idx = np.linspace(0, len(items) - 1, limit).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]


def build_training_views(
    seq_id: int, frame_info: dict[str, Any], split_info: dict[str, Any], out_dir: Path, *, force: bool = False
) -> list[dict[str, Any]]:
    """Generate holdout-disjoint 1120x840 base + upward (-18 deg) + oblique (+/-22 deg) training views."""
    views_path = out_dir / "views.json"
    img_dir = out_dir / "train_views"
    if views_path.is_file() and img_dir.is_dir() and not force:
        views = read(views_path)
        if views and (img_dir / f"{len(views) - 1:03d}.jpg").is_file():
            print(f"Loaded cached training views: {len(views)}", flush=True)
            return views

    img_dir.mkdir(parents=True, exist_ok=True)
    A = np.asarray(frame_info["A"], dtype=np.float64)
    ori = np.asarray(frame_info["origin"], dtype=np.float64)
    held_set = set(split_info["held_indices"])
    train_indices = list(split_info["train_indices"])

    specs: list[tuple[int, int, float, float, float, float, str, float]] = []
    clean_pairs: list[tuple[int, int, float]] = []
    for i in train_indices:
        gyro = float(np.linalg.norm(rate(seq_id, i)))
        for k in (0, 1):
            specs.append((i, k, 0.0, 2.0, 101.0, 0.90, "base", gyro))
            if gyro < 0.95:
                clean_pairs.append((i, k, gyro))

    # Upward (-18 deg) ceiling / upper-wall sweep from non-held-out frames.
    for i, k, gyro in _pick_spaced(clean_pairs, 28):
        specs.append((i, k, 0.0, -18.0, 92.0, 1.0, "upward", gyro))

    # Oblique (+/-22 deg) grazing-angle sweep from non-held-out frames.
    for i, k, gyro in _pick_spaced(clean_pairs, 18):
        specs.append((i, k, -22.0, 3.0, 90.0, 0.88, "oblique_left", gyro))
        specs.append((i, k, 22.0, 3.0, 90.0, 0.88, "oblique_right", gyro))

    rows = []
    for j, (i, k, yaw, down, fov, bottom_cut, sweep, gyro) in enumerate(specs):
        assert i not in held_set, f"Holdout leakage blocked on frame {i}"
        V = virtual(seq_id, i, k, yaw, down)
        im_bgr = global_shutter(seq_id, i, k, 1120, 840, fov, V)
        cam = roompose_seq(seq_id, i, k, V, A, ori)
        cv2.imwrite(str(img_dir / f"{j:03d}.jpg"), im_bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        rows.append(
            dict(
                id=int(seq_id),
                key=f"train_views/{j:03d}",
                index=int(i),
                lens=int(k),
                gyro=float(gyro),
                cam=cam,
                fov=float(fov),
                bottom_cut=float(bottom_cut),
                sweep=sweep,
            )
        )
        if j % 30 == 0:
            print(f"training views {seq_id}: {j}/{len(specs)}", flush=True)

    assert not held_set.intersection(r["index"] for r in rows)
    save(views_path, rows)
    print(f"Built {len(rows)} zero-leakage training views at 1120x840 for {seq_id}", flush=True)
    return rows


def build_depth_targets(
    surface: np.ndarray, views: list[dict[str, Any]], out_dir: Path, *, w: int = 560, force: bool = False
) -> Path:
    """Project holdout-excluded surface_104938 into all training views with edge-clean masking."""
    depth_dir = out_dir / "depth_full"
    if depth_dir.is_dir() and not force and (depth_dir / f"{len(views) - 1:03d}.npy").is_file():
        print(f"Loaded cached edge-clean depth_full for {len(views)} views", flush=True)
        return depth_dir

    depth_dir.mkdir(parents=True, exist_ok=True)
    h = w * 3 // 4
    reliable = surface[:, 7] >= 2.0
    xyz = T(surface[reliable, :3])
    valid_fracs = []
    for j, r in enumerate(views):
        cam = T(r["cam"])
        R_m = cam[:3, :3]
        o_m = cam[:3, 3]
        fov = float(r.get("fov", 101.0))
        K = Kmat(w, h, fov)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        p = (xyz - o_m) @ R_m
        z = p[:, 2]
        u = p[:, 0] / z.clamp_min(1e-6) * fx + cx
        v = p[:, 1] / z.clamp_min(1e-6) * fy + cy
        good = (z > 0.35) & (z < 7.8) & (u >= 0) & (u < w - 0.5) & (v >= 0) & (v < h - 0.5)
        idx = good.nonzero().flatten()
        depth_map = torch.zeros((h, w), dtype=torch.float32, device="cuda")
        if len(idx):
            ui = torch.round(u[idx]).long().clamp(0, w - 1)
            vi = torch.round(v[idx]).long().clamp(0, h - 1)
            pix = vi * w + ui
            d = z[idx]
            zbuf = torch.full((h * w,), 90.0, device="cuda")
            zbuf.scatter_reduce_(0, pix, d, reduce="amin")
            near = -max_pool2d(-zbuf.view(1, 1, h, w), 5, stride=1, padding=2).view(-1)
            fg = (zbuf < 80.0) & ((zbuf - near) < (0.045 + 0.008 * near))
            depth_map = torch.where(fg, zbuf, torch.zeros_like(zbuf)).view(h, w)
            # Edge-clean discontinuity rejection (1 px).
            dm = depth_map.view(1, 1, h, w)
            vm = dm > 0
            z_max = max_pool2d(dm, 3, stride=1, padding=1)
            z_min = -max_pool2d(-torch.where(vm, dm, torch.full_like(dm, 90.0)), 3, stride=1, padding=1)
            edge = vm & ((z_max - z_min) > 0.14)
            depth_map = torch.where(edge.view(h, w), torch.zeros_like(depth_map), depth_map)
        cut = float(r.get("bottom_cut", 1.0))
        if cut < 0.999:
            depth_map[int(cut * h) :, :] = 0.0
        valid_fracs.append(float((depth_map > 0).float().mean()))
        np.save(depth_dir / f"{j:03d}.npy", depth_map.half().cpu().numpy())

    print(
        f"Built edge-clean depth_full for {len(views)} views at {w}x{h}, "
        f"mean coverage={np.mean(valid_fracs):.3f}",
        flush=True,
    )
    return depth_dir


def build_colored_seeds(
    surface: np.ndarray,
    views: list[dict[str, Any]],
    frame_info: dict[str, Any],
    out_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """Subsample ``surface_104938.npy`` into Gaussian seeds and colorize from ``104938`` training views."""
    seed_path = out_dir / "seed.npz"
    if seed_path.is_file() and not force:
        d = np.load(seed_path)
        print(f"Loaded cached seed.npz: {len(d['geo']):,} seeds", flush=True)
        return seed_path

    span = np.asarray(frame_info["span"], dtype=np.float64)
    x = surface[:, :3]
    # Interior core gets finer 2.1 cm seeds, outer perimeter gets 3.6 cm seeds (derived purely from span).
    core = (
        (x[:, 0] > 0.12)
        & (x[:, 0] < span[0] - 0.12)
        & (x[:, 1] > 0.15)
        & (x[:, 1] < span[1] - 0.15)
        & (x[:, 2] > 0.07)
        & (x[:, 2] < min(2.6, span[2] - 0.35))
    )
    picks = []
    for sel, step in ((core, 0.021), (~core, 0.036)):
        ids = np.where(sel)[0]
        if len(ids):
            ix = np.unique(voxel(x[ids], step), return_index=True)[1]
            picks.append(ids[ix])
    ids = np.concatenate(picks)
    sub = surface[ids]

    # Multi-view GPU seed colorization.
    xyz = T(sub[:, :3])
    norm = T(sub[:, 3:6])
    n = len(sub)
    total = torch.zeros((n, 4), device="cuda")
    best = torch.zeros((n, 4), device="cuda")
    size = 560
    h = size * 3 // 4
    for j, r in enumerate(views):
        cam = T(r["cam"])
        R_m = cam[:3, :3]
        o_m = cam[:3, 3]
        fov = float(r.get("fov", 101.0))
        K = Kmat(size, h, fov)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        p = (xyz - o_m) @ R_m
        z = p[:, 2]
        u = p[:, 0] / z.clamp_min(1e-6) * fx + cx
        v = p[:, 1] / z.clamp_min(1e-6) * fy + cy
        good = (z > 0.32) & (u >= 0) & (u < size - 0.5) & (v >= 0) & (v < h - 0.5)
        idx = good.nonzero().flatten()
        if not len(idx):
            continue
        ui = torch.round(u[idx]).long().clamp(0, size - 1)
        vi = torch.round(v[idx]).long().clamp(0, h - 1)
        pix = vi * size + ui
        d = z[idx]
        zbuf = torch.full((size * h,), 90.0, device="cuda")
        zbuf.scatter_reduce_(0, pix, d, reduce="amin")
        near = -max_pool2d(-zbuf.view(1, 1, h, size), 5, stride=1, padding=2).view(-1)
        residual = d - near[pix]
        cut_row = int(float(r.get("bottom_cut", 1.0)) * h)
        valid = (residual < 0.055 + 0.008 * d) & (vi < cut_row)
        idx = idx[valid]
        ui = ui[valid]
        vi = vi[valid]
        d = d[valid]
        if not len(idx):
            continue
        inc = ((xyz[idx] - o_m) * norm[idx]).sum(1).abs() / torch.linalg.vector_norm(xyz[idx] - o_m, dim=1).clamp_min(
            1e-5
        )
        score = (0.25 + 0.75 * inc) / (1.0 + 0.25 * d) ** 2 / (1.0 + float(r["gyro"]) * 0.8)
        score *= 1.0 / (1.0 + ((ui.float() / size - 0.5) ** 2 + (vi.float() / size - 0.375) ** 2) * 2.0)
        score *= 1.0 / (1.0 + (residual[valid] / 0.04) ** 2)
        src = cv2.imread(str(out_dir / (r["key"] + ".jpg")))
        assert src is not None, f"Missing training image: {r['key']}"
        im_rgb = cv2.resize(src, (size, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        col = T(im_rgb)[vi, ui]
        w_s = score**2.2
        total[idx] += torch.cat([col * w_s[:, None], w_s[:, None]], 1)
        better = score > best[idx, 3]
        best[idx[better]] = torch.cat([col[better], score[better, None]], 1)

    rgb = total[:, :3] / total[:, 3:4].clamp_min(1e-6)
    out_rgb = (0.67 * rgb + 0.33 * best[:, :3]).cpu().numpy()
    ok = (best[:, 3] > 0).cpu().numpy()
    np.savez(seed_path, geo=sub[ok], rgb=out_rgb[ok], indices=ids[ok])
    print(f"Saved seed.npz: {int(ok.sum()):,} colored seeds ({float(ok.mean())*100:.1f}% visible)", flush=True)
    return seed_path


def _init_gaussians_from_seed(seed_path: Path, *, linear_hdr: bool = False):
    d = np.load(seed_path)
    v = d["geo"]
    n = v[:, 3:6]
    n = n / np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    a = np.cross(n, np.eye(3)[np.abs(n).argmin(1)])
    a /= np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))
    q = Rotation.from_matrix(np.stack([a, np.cross(n, a), n], -1)).as_quat()[:, [3, 0, 1, 2]]
    x = v[:, :3]
    tree = cKDTree(x)
    dist = tree.query(x, k=5, workers=4)[0]
    rad = np.clip(dist[:, 3] * 0.74, 0.009, 0.036)
    sc = np.stack([rad, rad, rad * np.where(v[:, 6] > 0.5, 0.24, 0.63)], 1)
    rgb01 = np.clip(d["rgb"] / 255.0, 0.0, 1.0).astype(np.float32)
    col_init = srgb_to_linear_init_compat(rgb01) if linear_hdr else T(rgb01)
    params = [T(x), T(np.log(sc)), T(q), T(np.full(len(q), 0.32)), col_init]
    meta = dict(planar=T((v[:, 6] > 0.5).astype(np.float32)), n_ref=T(n.astype(np.float32)))
    return params, meta


def _prune_and_split(params, meta, grad_accum, grad_cnt, add: int):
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
    out_meta = {}
    for key, val in meta.items():
        if key in PER_GAUSSIAN_META:
            out_meta[key] = torch.cat([val[keep], val[take], val[take]], 0).detach().clone()
        else:
            out_meta[key] = val.detach().clone() if hasattr(val, "detach") else val
    print(f"prune & split: {len(w):,} -> {len(out_p[0]):,}", flush=True)
    return out_p, out_meta


def _load_train_tensors(views: list[dict[str, Any]], out_dir: Path, w: int, h: int, load_depth: bool):
    ims = []
    masks = []
    depths = [] if load_depth else None
    depth_dir = out_dir / "depth_full"
    for j, r in enumerate(views):
        src = cv2.imread(str(out_dir / (r["key"] + ".jpg")))
        assert src is not None, f"Missing {r['key']}"
        im = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        ims.append(torch.from_numpy(im[:, :, ::-1].copy()).cuda())
        m = torch.ones((h, w), dtype=torch.float32, device="cuda")
        cut = float(r.get("bottom_cut", 1.0))
        if cut < 0.999:
            m[int(cut * h) :, :] = 0.0
        masks.append(m)
        if load_depth:
            dp = depth_dir / f"{j:03d}.npy"
            if dp.is_file():
                arr = np.load(dp).astype(np.float32)
                if arr.shape != (h, w):
                    arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
                depths.append(torch.from_numpy(arr).cuda())
            else:
                depths.append(None)
    return ims, masks, depths


@torch.no_grad()
def _eval_dev_ssim(params, out_dir: Path, seq_id: int, hdr=None, linear_hdr: bool = False) -> tuple[float, float]:
    cams = read(out_dir / "dev_camera.json")
    refs = np.load(out_dir / "dev_ref.npz")["rgb"]
    shutters = view_shutters(cams, seq_id=seq_id)[0] if hdr is not None else None
    ssims = []
    psnrs = []
    for j, (row, ref) in enumerate(zip(cams, refs)):
        out, _, _, _, _ = splat_full(
            params, T(row["pose"]), EVAL_W, EVAL_H, EVAL_FOCAL, linear_radiance=linear_hdr
        )
        sh_s = float(shutters[j]) if shutters is not None else None
        disp = render_display_rgb_compat(out[:, :, :3], hdr=hdr, shutter_s=sh_s, lens_idx=int(row["stream"]))
        im = torch.clamp(disp * 255.0 + 0.5, 0, 255).byte().cpu().numpy()
        m = photometric_metrics(im, ref, scorer=None)
        ssims.append(float(m["ssim"]))
        psnrs.append(float(m["psnr"]))
    return float(np.mean(ssims)), float(np.mean(psnrs))


def train_model_104938(
    model_name: str,
    mode: str,
    seq_id: int,
    views: list[dict[str, Any]],
    seed_path: Path,
    out_dir: Path,
    *,
    steps_scale: float = 1.0,
) -> dict[str, Any]:
    """Train either 'baseline' or 'geolock_linear_hdr' on Sequence 104938 using a fast 3-round schedule."""
    assert mode in ("baseline", "geolock_linear_hdr")
    is_geo = mode == "geolock_linear_hdr"
    model_dir = out_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    random.seed(104938)
    np.random.seed(104938)
    torch.manual_seed(104938)

    n = len(views)
    cams = T(np.stack([r["cam"] for r in views]))
    lenses = [int(r["lens"]) for r in views]
    shutters, t_ref = view_shutters(views, seq_id=seq_id)

    params, meta = _init_gaussians_from_seed(seed_path, linear_hdr=is_geo)
    hdr = init_hdr_compat(t_ref, meta=None, linear_space=True) if is_geo else None
    linear_active = bool(is_geo and is_linear_hdr_compat(hdr))
    aff = T(np.zeros((n, 6), dtype=np.float32))
    poses = T(np.zeros((n, 6), dtype=np.float32))

    # 3-round schedule (~5-7 min per model on L4/A100 -> ~12-15 min total for both models).
    rounds = [
        dict(tag="r1", steps=max(200, int(round(1600 * steps_scale))), w=560, sh=0, split_after=90_000, w_depth=0.16),
        dict(
            tag="r2",
            steps=max(200, int(round(2400 * steps_scale))),
            w=896,
            sh=2 if is_geo else 1,
            split_after=110_000,
            w_depth=0.10,
        ),
        dict(
            tag="r3",
            steps=max(200, int(round(3000 * steps_scale))),
            w=1120,
            sh=2 if is_geo else 1,
            split_after=0,
            w_depth=0.055,
        ),
    ]

    normal_frame: str | None = None
    best_dev_ssim = -1.0
    best_ckpt = model_dir / "r3.npz"
    round_logs = []

    for r_idx, cfg in enumerate(rounds):
        tag = cfg["tag"]
        N = int(cfg["steps"])
        w = int(cfg["w"])
        h = w * 3 // 4
        _resize_sh(params, int(cfg["sh"]))
        initial = params[0].detach().clone()
        planar_mask = (meta["planar"] > 0.5) if (is_geo and "planar" in meta) else None
        n_ref = meta.get("n_ref") if is_geo else None

        ims, masks, depths = _load_train_tensors(views, out_dir, w, h, load_depth=is_geo)
        fx_list = [float(Kmat(w, h, float(r.get("fov", 101.0)))[0, 0]) for r in views]

        if tag == "r1":
            rates = [0.00032, 0.007, 0.0025, 0.035, 0.007, 0.0025][: len(params)] + [0.004, 0.00022]
        elif tag == "r2":
            rates = [0.00018, 0.0042, 0.0015, 0.020, 0.0042, 0.0014][: len(params)] + [0.0024, 0.00014]
        else:
            rates = [0.00011, 0.0025, 0.0009, 0.013, 0.0028, 0.00080][: len(params)] + [0.0020, 0.00010]

        groups = [
            dict(params=[x.detach().clone().contiguous().requires_grad_()], lr=lr)
            for x, lr in zip(params + [aff, poses], rates)
        ]
        n_core_groups = len(groups)
        params = [g["params"][0] for g in groups[:-2]]
        aff, poses = [g["params"][0] for g in groups[-2:]]

        if is_geo and hdr is not None:
            hdr_lr = 0.004 if tag == "r1" else (0.0022 if tag == "r2" else 0.0012)
            hdr = {k: (v.detach().clone().contiguous() if hasattr(v, "detach") else v) for k, v in hdr.items()}
            hdr_tensors = learnable_hdr_tensors(hdr)
            for ht in hdr_tensors:
                ht.requires_grad_(True)
            groups.append(dict(params=hdr_tensors, lr=hdr_lr))
            rates.append(hdr_lr)

        opt = torch.optim.Adam(groups, eps=1e-10, fused=torch.cuda.is_available())
        grad_accum = torch.zeros(len(initial), device="cuda")
        grad_cnt = torch.zeros_like(grad_accum)
        buf: list[int] = []
        losses: list[float] = []
        t_round = time.time()
        save_steps = {N // 2: "_mid", N: ""} if tag == "r3" else {N: ""}

        for i in range(N):
            frac = i / max(1, N - 1)
            if i % 100 == 0:
                if tag == "r3" and is_geo:
                    cos_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
                    for k_g, g in enumerate(groups):
                        if k_g >= n_core_groups - 2 and frac >= 0.75:
                            g["lr"] = 0.0
                        else:
                            g["lr"] = rates[k_g] * cos_scale
                else:
                    for k_g, g in enumerate(groups):
                        g["lr"] = rates[k_g] * math.exp(-(2.4 if k_g == 0 else 1.65) * frac)

            if not buf:
                buf = list(range(n))
                random.shuffle(buf)
            j = buf.pop()
            opt.zero_grad(set_to_none=True)

            cam = cams[j]
            p_v = poses[j]
            rot = Rquat(torch.cat([T([1.0]), p_v[:3] * 0.5])[None])[0]
            m_cam = torch.cat([cam[:3, :3] @ rot, (cam[:3, 3] + p_v[3:])[:, None]], 1)
            fx = fx_list[j]

            out, alpha, n_ren, ids, q_2d = splat_full(
                params,
                m_cam,
                w,
                h,
                fx,
                debug=True,
                return_alpha=is_geo,
                return_normal=is_geo,
                linear_radiance=linear_active,
            )

            gt = ims[j].float() / 255.0
            s_v = aff[j]
            if is_geo and hdr is not None:
                col = apply_physical_exposure(out[:, :, :3], float(shutters[j]), lenses[j], hdr, residual=s_v)
            else:
                col = out[:, :, :3] * s_v[:3].exp() + s_v[3:]

            keep = masks[j]
            if is_geo:
                rgb_abs = (col - gt).abs().mean(2)
                # Mask-normalized SpotLessSplats-style occluder downweighting after brief warmup.
                if r_idx >= 1 or i >= 300:
                    with torch.no_grad():
                        kf = (keep > 0.5).float()
                        num = fn.avg_pool2d(
                            (rgb_abs.detach() * kf).view(1, 1, h, w), 15, stride=1, padding=7, count_include_pad=False
                        )
                        den = fn.avg_pool2d(
                            kf.view(1, 1, h, w), 15, stride=1, padding=7, count_include_pad=False
                        ).clamp_min(1e-4)
                        err_sm = (num / den).view(h, w)
                        valid_err = err_sm[keep > 0.5]
                        if valid_err.numel():
                            med_err = valid_err.median()
                            mad_err = (valid_err - med_err).abs().median()
                            thr = (med_err + 4.5 * mad_err).clamp_min(0.14)
                            w_occ = torch.where(
                                err_sm > thr,
                                (thr / err_sm.clamp_min(1e-4)).pow(2),
                                torch.ones_like(err_sm),
                            ).clamp_min(0.05)
                            eff_keep = keep * w_occ
                        else:
                            eff_keep = keep
                else:
                    eff_keep = keep
                loss = (eff_keep * (0.78 * rgb_abs + 0.22 * (1.0 - ssim_rgb(col, gt, 7)))).mean()
                loss = (
                    loss
                    + 0.035 * s_v[:3].square().sum()
                    + 0.35 * s_v[3:].square().sum()
                    + 0.15 * aff.mean(0).square().sum()
                    + hdr_reg_loss(hdr)
                    + 0.5 * p_v[:3].square().sum()
                    + 0.07 * p_v[3:].square().sum()
                )

                # Differentiable edge-clean LiDAR depth lock with glass-penetration outlier guard.
                w_depth = (
                    0.015 + (cfg["w_depth"] - 0.015) * 0.5 * (1.0 + math.cos(math.pi * frac))
                    if tag == "r3"
                    else cfg["w_depth"]
                )
                z_gt = depths[j] if depths is not None else None
                z_hat = out[:, :, 3] / alpha.clamp_min(0.75) if alpha is not None else None
                if z_gt is not None and z_hat is not None and w_depth > 0:
                    valid_z = (keep > 0.5) & (z_gt > 0.35) & (z_gt < 7.8) & (alpha > 0.75)
                    if i >= 200 or r_idx >= 1:
                        with torch.no_grad():
                            diff_z = z_gt - z_hat
                            valid_z = valid_z & (diff_z < 0.38) & (diff_z.abs() < 0.80)
                    if valid_z.any():
                        loss = loss + w_depth * fn.smooth_l1_loss(z_hat[valid_z], z_gt[valid_z], beta=0.06)

                # Differentiable 2DGS-style rendered world-space normal vs geometric depth-normal consistency.
                if n_ren is not None and z_hat is not None and alpha is not None and (i >= 200 or r_idx >= 1):
                    n_cam, n_world, n_valid = depth_to_normals(z_hat, fx, cam_R=m_cam[:3, :3].detach())
                    ren_sq = (n_ren * n_ren).sum(-1, keepdim=True)
                    n_ren_u = n_ren / torch.sqrt(ren_sq + 1e-12)
                    a_ok = torch.zeros_like(n_valid)
                    a_ok[1:-1, 1:-1] = (
                        (alpha[1:-1, 1:-1] > 0.75)
                        & (alpha[1:-1, 2:] > 0.75)
                        & (alpha[1:-1, :-2] > 0.75)
                        & (alpha[2:, 1:-1] > 0.75)
                        & (alpha[:-2, 1:-1] > 0.75)
                    )
                    n_valid = n_valid & (keep > 0.5) & a_ok & (ren_sq.squeeze(-1) > 1e-8)
                    if z_gt is not None:
                        n_valid = n_valid & (z_gt > 0.35) & (z_gt < 7.8)
                    if n_valid.sum() > 256:
                        if normal_frame is None:
                            with torch.no_grad():
                                c_cam = float((n_ren_u[n_valid] * n_cam[n_valid]).sum(-1).abs().mean().item())
                                c_wld = float((n_ren_u[n_valid] * n_world[n_valid]).sum(-1).abs().mean().item())
                                normal_frame = "world" if c_wld >= c_cam else "camera"
                                print(
                                    f"[{model_name}] Verified splat normal frame='{normal_frame}' "
                                    f"(cos_world={c_wld:.3f}, cos_cam={c_cam:.3f})",
                                    flush=True,
                                )
                        n_tgt = n_world if normal_frame == "world" else n_cam
                        w_nc = 0.025 * (1.0 - 0.75 * frac if tag == "r3" else 1.0)
                        cos_n = (n_ren_u[n_valid] * n_tgt[n_valid]).sum(-1).abs().clamp(0.0, 1.0)
                        loss = loss + w_nc * (1.0 - cos_n).mean()

                # Structural surfel regularization (planar flatness, PCA normal align, rod cap).
                if planar_mask is not None and ids is not None and len(ids):
                    w_reg = (1.0 - 0.75 * frac) if tag == "r3" else 1.0
                    sc = params[1][ids].exp()
                    pl = planar_mask[ids]
                    if pl.any():
                        inplane_min = torch.minimum(sc[pl, 0], sc[pl, 1]).clamp_min(1e-4)
                        flat_ratio = sc[pl, 2] / inplane_min
                        loss = loss + 0.04 * w_reg * (flat_ratio - 0.22).clamp_min(0.0).square().mean()
                        if n_ref is not None:
                            axis_n = Rquat(params[2][ids[pl]])[:, :, 2]
                            cos_sim = (axis_n * n_ref[ids[pl]]).sum(-1).abs().clamp(0.0, 1.0)
                            loss = loss + 0.03 * w_reg * (1.0 - cos_sim).mean()
                    rods = ~pl
                    if rods.any():
                        sc_rods = sc[rods].sort(dim=-1).values
                        loss = loss + 0.18 * w_reg * (sc_rods[:, 1] - 0.020).clamp_min(0.0).square().mean()
            else:
                rgb_abs = (col - gt).abs().mean(2)
                loss = (keep * (0.76 * rgb_abs + 0.24 * (1.0 - ssim(col, gt)))).mean()
                loss = (
                    loss
                    + 0.006 * s_v[:3].square().sum()
                    + 0.20 * s_v[3:].square().sum()
                    + 0.5 * p_v[:3].square().sum()
                    + 0.07 * p_v[3:].square().sum()
                )

            anchor_w = 0.35 if (is_geo and tag == "r3") else 0.45
            loss = loss + anchor_w * ((params[0] - initial).square()).mean()
            if len(params) > 5:
                if is_geo and planar_mask is not None:
                    sh_pl = params[5][planar_mask, :, :3]
                    sh_np = params[5][~planar_mask]
                    if len(sh_pl):
                        loss = loss + 0.030 * sh_pl.square().mean()
                    if len(sh_np):
                        loss = loss + 0.015 * sh_np[:, :, :3].square().mean()
                        if sh_np.shape[-1] > 3:
                            loss = loss + 0.035 * sh_np[:, :, 3:].square().mean()
                else:
                    loss = loss + 0.015 * params[5][:, :, :3].square().mean()
                    if params[5].shape[-1] > 3:
                        loss = loss + 0.035 * params[5][:, :, 3:].square().mean()

            loss.backward()
            with torch.no_grad():
                if q_2d is not None and q_2d.grad is not None and ids is not None:
                    g_norm = q_2d.grad[:, :2].norm(dim=1)
                    grad_accum[ids] += g_norm
                    grad_cnt[ids] += g_norm > 0
                opt.step()
                params[1].clamp_(-6.9, -2.60 if is_geo else -2.38)
                params[3].clamp_(-7.0, 5.0)
                if linear_active:
                    # Pre-softplus(beta=8.0) linear radiance: negative values encode true deep blacks.
                    params[4].clamp_(-0.5, 4.5)
                else:
                    params[4].clamp_(-0.12, 1.16)
                poses[:, :3].clamp_(-0.042, 0.042)
                poses[:, 3:].clamp_(-0.065, 0.065)
                if is_geo and hdr is not None:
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
                if len(params) > 5:
                    if is_geo and planar_mask is not None:
                        pl3 = planar_mask[:, None, None]
                        if params[5].shape[-1] > 3:
                            params[5][:, :, 3:].clamp_(-0.16, 0.16)
                            params[5][:, :, 3:].masked_fill_(pl3, 0.0)
                        lim1 = torch.where(pl3, 0.18, 0.32)
                        params[5][:, :, :3].clamp_(-lim1, lim1)
                    else:
                        params[5][:, :, :3].clamp_(-0.35, 0.35)
                        if params[5].shape[-1] > 3:
                            params[5][:, :, 3:].clamp_(-0.22, 0.22)

                if i % 40 == 0:
                    losses.append(float(loss.item()))
                if i % 300 == 0 or i + 1 == N:
                    print(
                        f"[{model_name}:{tag}] step {i+1}/{N} loss={np.mean(losses[-5:]):.5f} "
                        f"s={time.time() - t_round:.1f} n_g={len(params[0]):,}",
                        flush=True,
                    )
                    assert np.isfinite(losses[-1]), f"Non-finite loss in {model_name}:{tag}"

                step_1 = i + 1
                if step_1 in save_steps:
                    ckpt_name = tag + save_steps[step_1]
                    ckpt_path = model_dir / f"{ckpt_name}.npz"
                    save_meta = dict(meta) if is_geo else {}
                    if is_geo and hdr is not None:
                        save_meta.update(hdr)
                    save_checkpoint(ckpt_path, params, aff, poses, meta=save_meta or None)
                    dev_ssim, dev_psnr = _eval_dev_ssim(params, out_dir, seq_id, hdr=hdr, linear_hdr=linear_active)
                    print(
                        f"[{model_name}:{ckpt_name}] dev SSIM={dev_ssim:.5f} PSNR={dev_psnr:.2f}",
                        flush=True,
                    )
                    if tag == "r3" and dev_ssim > best_dev_ssim:
                        best_dev_ssim = dev_ssim
                        best_ckpt = ckpt_path

        round_logs.append(
            dict(
                tag=tag,
                steps=N,
                width=w,
                sh=cfg["sh"],
                n_gaussians=int(len(params[0])),
                elapsed_s=round(time.time() - t_round, 1),
            )
        )
        del ims, masks, depths, opt, groups
        if cfg["split_after"] > 0:
            params, meta = _prune_and_split(params, meta, grad_accum, grad_cnt, int(cfg["split_after"]))
        del grad_accum, grad_cnt
        gc.collect()
        torch.cuda.empty_cache()

    elapsed_total = round(time.time() - t_start, 1)
    hdr_summary = summarize_hdr(hdr) if (is_geo and hdr is not None) else None
    print(
        f"Finished {model_name} in {elapsed_total:.1f}s; dev-selected ckpt={best_ckpt.name} "
        f"(dev SSIM={best_dev_ssim:.5f})",
        flush=True,
    )
    return dict(
        model_name=model_name,
        mode=mode,
        best_checkpoint=str(best_ckpt),
        best_dev_ssim=float(best_dev_ssim),
        elapsed_s=elapsed_total,
        linear_radiance=linear_active,
        hdr_params=hdr_summary,
        rounds=round_logs,
    )


@torch.no_grad()
def evaluate_model_104938(
    ckpt_path: Path, out_dir: Path, seq_id: int, scorer=None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a 104938 checkpoint on all held-out test views (Canonical + Physical-HDR + Depth)."""
    params, _, _, meta = load_checkpoint(ckpt_path)
    has_hdr = "hdr_log_gamma" in meta and "hdr_t_ref" in meta
    linear_hdr = is_linear_hdr_compat(meta)
    hdr = init_hdr_compat(float(meta["hdr_t_ref"].item()), meta=meta, linear_space=linear_hdr) if has_hdr else None

    cams = read(out_dir / "test_camera.json")
    refs = np.load(out_dir / "test_ref.npz")["rgb"]
    ranges = np.load(out_dir / "test_ranges.npz")["depth"]
    shutters, _ = view_shutters(cams, seq_id=seq_id)

    per_view = []
    depth_errs = []
    mean_alphas = []
    renders_cache = []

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
        # Canonical exposure display RGB.
        canon_t = render_display_rgb_compat(out[:, :, :3], hdr=hdr, shutter_s=None, lens_idx=0)
        im_canon = torch.clamp(canon_t * 255.0 + 0.5, 0, 255).byte().cpu().numpy()
        m_canon = photometric_metrics(im_canon, ref, scorer=scorer)

        # Physical-shutter HDR display RGB (uses ONLY recorded test shutter & lens; zero test optimization).
        if hdr is not None:
            phys_t = render_display_rgb_compat(
                out[:, :, :3], hdr=hdr, shutter_s=float(sh_s), lens_idx=int(row["stream"])
            )
            im_phys = torch.clamp(phys_t * 255.0 + 0.5, 0, 255).byte().cpu().numpy()
            m_phys = photometric_metrics(im_phys, ref, scorer=scorer)
        else:
            im_phys = im_canon
            m_phys = dict(m_canon)

        a_np = alpha.cpu().numpy()
        z_raw = out[:, :, 3].cpu().numpy()
        z_pred = np.where(a_np > 0.05, z_raw / np.maximum(a_np, 1e-3), 1e6)
        mean_alphas.append(float(a_np.mean()))
        valid_z = z_gt > 0
        e = (z_pred - z_gt)[valid_z]
        if len(e):
            depth_errs.append(e)
        d_view = depth_stats(e)

        per_view.append(
            dict(
                view=key,
                shutter_ms=float(sh_s * 1000.0),
                lens=int(row["stream"]),
                ref_sharpness=compute_laplacian_sharpness(ref),
                canon=m_canon,
                physical_hdr=m_phys,
                depth=dict(mean_alpha=float(a_np.mean()), **d_view),
            )
        )
        renders_cache.append(
            dict(
                view=key,
                shutter_ms=float(sh_s * 1000.0),
                ref=ref,
                canon=im_canon,
                phys=im_phys,
                z_pred=z_pred,
                alpha=a_np,
                metrics=per_view[-1],
            )
        )

    def _agg_photo(branch: str) -> dict[str, float | None]:
        out_p: dict[str, float | None] = {}
        for k in ("psnr", "ssim", "mae", "lpips", "sharpness"):
            vals = [v[branch][k] for v in per_view if v[branch][k] is not None]
            out_p[k] = float(np.mean(vals)) if vals else None
        ref_sh = float(np.mean([v["ref_sharpness"] for v in per_view]))
        out_p["ref_sharpness"] = ref_sh
        if out_p["sharpness"] is not None and ref_sh > 1e-6:
            out_p["sharpness_ratio_vs_real"] = float(out_p["sharpness"] / ref_sh)
        return out_p

    d_summary = depth_stats(np.concatenate(depth_errs)) if depth_errs else depth_stats(np.array([]))
    d_summary["mean_alpha"] = float(np.mean(mean_alphas)) if mean_alphas else 0.0

    summary = dict(
        checkpoint=str(ckpt_path),
        n_gaussians=int(len(params[0])),
        n_views=len(per_view),
        linear_radiance=linear_hdr,
        has_hdr=has_hdr,
        canonical=_agg_photo("canon"),
        physical_hdr=_agg_photo("physical_hdr"),
        depth=d_summary,
        per_view=per_view,
    )
    return summary, renders_cache


@torch.no_grad()
def extract_mesh_104938(
    ckpt_path: Path,
    views: list[dict[str, Any]],
    frame_info: dict[str, Any],
    out_dir: Path,
    seq_id: int,
    *,
    voxel_size: float = 0.015,
    max_views: int = 180,
) -> dict[str, Any]:
    """Extract a watertight TSDF mesh from ``104938 GeoLock-LinearHDR`` and evaluate vs ``test_104938.npz``."""
    t0 = time.time()
    params, _, _, meta = load_checkpoint(ckpt_path)
    linear_hdr = is_linear_hdr_compat(meta)
    has_hdr = "hdr_log_gamma" in meta and "hdr_t_ref" in meta
    hdr = init_hdr_compat(float(meta["hdr_t_ref"].item()), meta=meta, linear_space=linear_hdr) if has_hdr else None

    mesh_dir = out_dir / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    use_views = _pick_spaced(views, max_views)

    w, h = 480, 360
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    depths = np.zeros((len(use_views), h, w), dtype=np.float32)
    weights = np.zeros((len(use_views), h, w), dtype=np.float32)
    rgbs = np.zeros((len(use_views), h, w, 3), dtype=np.uint8)
    poses = np.zeros((len(use_views), 3, 4), dtype=np.float32)
    fx_arr = np.zeros(len(use_views), dtype=np.float32)

    for j, r in enumerate(use_views):
        cam_np = np.asarray(r["cam"], dtype=np.float32)[:3, :4]
        poses[j] = cam_np
        fx = float(Kmat(w, h, float(r.get("fov", 101.0)))[0, 0])
        fx_arr[j] = fx
        out, alpha, _, _, _ = splat_full(
            params, T(cam_np), w, h, fx, blur=0.25, return_alpha=True, linear_radiance=linear_hdr
        )
        z = torch.where(alpha > 0.78, out[:, :, 3] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
        z = torch.where((z > 0.35) & (z < 7.8), z, torch.zeros_like(z))
        zm = z.view(1, 1, h, w)
        vm = zm > 0
        z_max = max_pool2d(zm, 3, stride=1, padding=1)
        z_min = -max_pool2d(-torch.where(vm, zm, torch.full_like(zm, 90.0)), 3, stride=1, padding=1)
        clean = (vm & ((z_max - z_min) <= 0.10)).view(h, w)
        z_clean = torch.where(clean, z, torch.zeros_like(z))
        wt = torch.where(clean, (alpha * alpha) / (1.0 + 0.35 * z_clean), torch.zeros_like(z))
        depths[j] = z_clean.cpu().numpy()
        weights[j] = wt.cpu().numpy()
        disp = render_display_rgb_compat(out[:, :, :3], hdr=hdr, shutter_s=None, lens_idx=0)
        rgbs[j] = torch.clamp(disp * 255.0 + 0.5, 0, 255).byte().cpu().numpy()

    xyz_np = params[0].detach().cpu().numpy()
    box_lo = np.asarray(frame_info["box_lo"], dtype=np.float32) - 0.10
    box_hi = np.asarray(frame_info["box_hi"], dtype=np.float32) + 0.10
    lo = np.maximum(np.percentile(xyz_np, 0.5, axis=0) - 0.12, box_lo).astype(np.float32)
    hi = np.minimum(np.percentile(xyz_np, 99.5, axis=0) + 0.12, box_hi).astype(np.float32)
    dims = np.ceil((hi - lo) / voxel_size).astype(np.int32)
    print(
        f"Integrating {seq_id} TSDF mesh from {len(use_views)} views on grid {dims.tolist()} "
        f"({voxel_size*100:.1f} cm)",
        flush=True,
    )

    trunc = float(voxel_size * 4.0)
    tsdf, wvol = _integrate_tsdf(dims, lo, float(voxel_size), depths, weights, poses, fx_arr, cx, cy, trunc)
    min_w = 0.45
    tsdf, wvol = _fill_pinholes(tsdf, wvol, min_w)
    valid_mask = wvol >= min_w

    from skimage.measure import marching_cubes

    verts, faces, normals, _ = marching_cubes(
        tsdf, level=0.0, spacing=(voxel_size, voxel_size, voxel_size), mask=valid_mask
    )
    verts = (verts + lo).astype(np.float32)
    normals = (-normals / np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))).astype(np.float32)
    faces = faces.astype(np.int32)
    verts, faces, normals = _filter_mesh_components(verts, faces, normals, min_faces=250)
    colors = _color_vertices(verts, normals, depths, rgbs, poses, fx_arr, cx, cy)

    ply_path = mesh_dir / f"Room_{seq_id}_Mesh.ply"
    obj_path = mesh_dir / f"Room_{seq_id}_Mesh.obj"
    _write_mesh_ply(ply_path, verts, faces, normals, colors)
    _write_mesh_obj(obj_path, verts, faces, normals, colors)

    ref_xyz = np.load(out_dir / f"test_{seq_id}.npz")["xyz"]
    heldout_3d = cloud_distance_stats(cKDTree(verts).query(ref_xyz, workers=4)[0])
    metrics = dict(
        seq_id=int(seq_id),
        checkpoint=str(ckpt_path),
        voxel_size_m=float(voxel_size),
        views_fused=int(len(use_views)),
        vertices=int(len(verts)),
        triangles=int(len(faces)),
        elapsed_s=round(time.time() - t0, 1),
        bbox_m=[round(float(v), 4) for v in (verts.max(0) - verts.min(0))],
        ply=str(ply_path),
        obj=str(obj_path),
        heldout_lidar_3d=heldout_3d,
    )
    save(mesh_dir / f"mesh_metrics_{seq_id}.json", metrics)
    print(
        f"Extracted {seq_id} TSDF mesh: {len(verts):,} verts, {len(faces):,} tris in {metrics['elapsed_s']}s | "
        f"held-out 3D LiDAR within_05={heldout_3d['within_05']*100:.2f}%, med={heldout_3d['median_m']*100:.2f} cm",
        flush=True,
    )
    return metrics


def save_comparison_sheet(
    base_renders: list[dict[str, Any]], hdr_renders: list[dict[str, Any]], out_path: Path, max_rows: int = 5
) -> Path:
    """Save 5-column visual comparison sheet: Real | Baseline | GeoLock-LinearHDR | Base Depth | HDR Depth."""
    n = min(len(base_renders), len(hdr_renders))
    picks = _pick_spaced(list(range(n)), min(max_rows, n))
    tile_w, tile_h = 400, 300
    rows = []
    for idx in picks:
        br = base_renders[idx]
        hr = hdr_renders[idx]
        key = hr["view"]
        sh_ms = hr["shutter_ms"]

        t_real = cv2.resize(hr["ref"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_base = cv2.resize(br["canon"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_hdr = cv2.resize(hr["phys"][:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_bdep = cv2.resize(colorize_depth(br["z_pred"], br["alpha"]), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        t_hdep = cv2.resize(colorize_depth(hr["z_pred"], hr["alpha"]), (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        bm = br["metrics"]
        hm = hr["metrics"]
        draw_label(t_real, f"Real {key} ({sh_ms:.1f}ms)", (8, 22), 0.48)
        draw_label(
            t_base,
            f"104938 Baseline | {bm['canon']['psnr']:.2f}dB / {bm['canon']['ssim']:.3f}",
            (8, 22),
            0.44,
        )
        draw_label(
            t_hdr,
            f"104938 GeoLock-LinHDR | {hm['physical_hdr']['psnr']:.2f}dB / {hm['physical_hdr']['ssim']:.3f}",
            (8, 22),
            0.44,
        )
        draw_label(
            t_bdep,
            f"Baseline Depth | MedAE={bm['depth']['medae']*100:.1f}cm (<5cm {bm['depth']['within05']*100:.0f}%)",
            (8, 22),
            0.41,
        )
        draw_label(
            t_hdep,
            f"LinearHDR Depth | MedAE={hm['depth']['medae']*100:.1f}cm (<5cm {hm['depth']['within05']*100:.0f}%)",
            (8, 22),
            0.41,
        )
        rows.append(np.hstack([t_real, t_base, t_hdr, t_bdep, t_hdep]))

    sheet = np.vstack(rows)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"Saved comparison sheet: {out_path} ({sheet.shape[1]}x{sheet.shape[0]})", flush=True)
    return out_path


def run_seq104938_benchmark(
    run_dir: Path,
    out_dir: Path,
    *,
    seq_id: int = SEQ_DEFAULT,
    steps_scale: float = 1.0,
    voxel_size: float = 0.015,
    force_prep: bool = False,
) -> dict[str, Any]:
    """Run the complete end-to-end Sequence 104938 generalization benchmark."""
    t_all = time.time()
    out_dir = Path(out_dir).expanduser().resolve()
    configure_runtime(run_dir, out_dir)

    # Verify required decoded inputs in run_dir/data/<seq_id> and 104318 calibration.
    seq_dir = data(seq_id)
    for req in ("laser.bin", "scans.npy", "localmap.npy", "lidarimu.npy", "camera.npy", "exposure.npy", "frames.txt"):
        p = seq_dir / req
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {seq_id} file: {p}")
    cal_path = data(104318) / "calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"Missing global calibration: {cal_path}")

    # Stage 1: Automatic room coordinate frame + strict zero-leakage holdout split + surfaces + views.
    frame_info = compute_room_frame(seq_id, out_dir, force=force_prep)
    split_info = build_holdout_split(seq_id, out_dir, force=force_prep)
    surface = build_hits_and_surface(seq_id, frame_info, split_info, out_dir, force=force_prep)
    holdout_info = build_holdout_benchmarks(seq_id, frame_info, split_info, out_dir, force=force_prep)
    views = build_training_views(seq_id, frame_info, split_info, out_dir, force=force_prep)
    build_depth_targets(surface, views, out_dir, w=560, force=force_prep)
    seed_path = build_colored_seeds(surface, views, frame_info, out_dir, force=force_prep)

    # Stage 2: Controlled training — Baseline vs GeoLock-LinearHDR on identical seeds and views.
    base_train = train_model_104938(
        "baseline", "baseline", seq_id, views, seed_path, out_dir, steps_scale=steps_scale
    )
    hdr_train = train_model_104938(
        "linear_hdr", "geolock_linear_hdr", seq_id, views, seed_path, out_dir, steps_scale=steps_scale
    )

    # Stage 3: Full held-out evaluation (PSNR, SSIM, MAE, LPIPS, sharpness + 3DGS LiDAR depth).
    scorer = make_lpips_scorer()
    base_eval, base_renders = evaluate_model_104938(Path(base_train["best_checkpoint"]), out_dir, seq_id, scorer=scorer)
    hdr_eval, hdr_renders = evaluate_model_104938(Path(hdr_train["best_checkpoint"]), out_dir, seq_id, scorer=scorer)

    # Stage 4: Watertight TSDF mesh extraction + held-out 3D LiDAR evaluation on GeoLock-LinearHDR.
    mesh_metrics = extract_mesh_104938(
        Path(hdr_train["best_checkpoint"]), views, frame_info, out_dir, seq_id, voxel_size=voxel_size
    )

    # Stage 5: Visual contact sheet + full structured JSON report.
    sheet_path = save_comparison_sheet(base_renders, hdr_renders, out_dir / "seq104938_compare.jpg")

    def _delta(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else float(a - b)

    deltas = dict(
        canon_psnr_db=_delta(hdr_eval["canonical"]["psnr"], base_eval["canonical"]["psnr"]),
        phys_hdr_psnr_db=_delta(hdr_eval["physical_hdr"]["psnr"], base_eval["canonical"]["psnr"]),
        canon_ssim=_delta(hdr_eval["canonical"]["ssim"], base_eval["canonical"]["ssim"]),
        phys_hdr_ssim=_delta(hdr_eval["physical_hdr"]["ssim"], base_eval["canonical"]["ssim"]),
        canon_lpips=_delta(hdr_eval["canonical"]["lpips"], base_eval["canonical"]["lpips"]),
        phys_hdr_lpips=_delta(hdr_eval["physical_hdr"]["lpips"], base_eval["canonical"]["lpips"]),
        depth_within05=_delta(hdr_eval["depth"]["within05"], base_eval["depth"]["within05"]),
        depth_within10=_delta(hdr_eval["depth"]["within10"], base_eval["depth"]["within10"]),
        depth_medae_m=_delta(hdr_eval["depth"]["medae"], base_eval["depth"]["medae"]),
        depth_front10=_delta(hdr_eval["depth"]["front10"], base_eval["depth"]["front10"]),
    )

    report = dict(
        experiment="seq104938_multi_sequence_generalization",
        seq_id=int(seq_id),
        run_dir=str(Path(run_dir).expanduser().resolve()),
        out_dir=str(out_dir),
        elapsed_total_s=round(time.time() - t_all, 1),
        room_frame=frame_info,
        holdout_split=split_info,
        holdout_counts=holdout_info,
        n_train_views=len(views),
        n_seeds=int(len(np.load(seed_path)["geo"])),
        lpips_backend=getattr(scorer, "backend", None),
        training=dict(baseline=base_train, geolock_linear_hdr=hdr_train),
        evaluation=dict(baseline=base_eval, geolock_linear_hdr=hdr_eval),
        deltas_hdr_minus_baseline=deltas,
        tsdf_mesh=mesh_metrics,
        artifacts=dict(
            comparison_sheet=str(sheet_path),
            results_json=str(out_dir / "seq104938_results.json"),
        ),
    )
    save(out_dir / "seq104938_results.json", report)

    print("\n=== Sequence 104938 Generalization Summary ===", flush=True)
    print(
        f"Baseline          : PSNR={base_eval['canonical']['psnr']:.2f} dB, "
        f"SSIM={base_eval['canonical']['ssim']:.4f}, MAE={base_eval['canonical']['mae']:.2f}, "
        f"LPIPS={base_eval['canonical']['lpips']} | "
        f"Depth <5cm={base_eval['depth']['within05']*100:.2f}%, "
        f"MedAE={base_eval['depth']['medae']*100:.2f} cm, front10={base_eval['depth']['front10']*100:.2f}%",
        flush=True,
    )
    print(
        f"GeoLock-LinHDR(C) : PSNR={hdr_eval['canonical']['psnr']:.2f} dB, "
        f"SSIM={hdr_eval['canonical']['ssim']:.4f}, MAE={hdr_eval['canonical']['mae']:.2f}, "
        f"LPIPS={hdr_eval['canonical']['lpips']}",
        flush=True,
    )
    print(
        f"GeoLock-LinHDR(P) : PSNR={hdr_eval['physical_hdr']['psnr']:.2f} dB, "
        f"SSIM={hdr_eval['physical_hdr']['ssim']:.4f}, MAE={hdr_eval['physical_hdr']['mae']:.2f}, "
        f"LPIPS={hdr_eval['physical_hdr']['lpips']} | "
        f"Depth <5cm={hdr_eval['depth']['within05']*100:.2f}%, "
        f"MedAE={hdr_eval['depth']['medae']*100:.2f} cm, front10={hdr_eval['depth']['front10']*100:.2f}%",
        flush=True,
    )
    print(
        f"TSDF Mesh (3D GT) : within_05={mesh_metrics['heldout_lidar_3d']['within_05']*100:.2f}%, "
        f"median={mesh_metrics['heldout_lidar_3d']['median_m']*100:.2f} cm",
        flush=True,
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m room_recon.experiments.seq104938_benchmark",
        description="Strict zero-leakage multi-sequence generalization benchmark on Sequence 104938.",
    )
    p.add_argument("--run", required=True, type=Path, help="Completed main_run directory containing data/104938 and data/104318.")
    p.add_argument("--out", required=True, type=Path, help="Output directory for 104938 benchmark artifacts.")
    p.add_argument("--seq-id", type=int, default=SEQ_DEFAULT, help="Sequence ID (default: 104938).")
    p.add_argument("--steps-scale", type=float, default=1.0, help="Multiplier on training step counts (default: 1.0).")
    p.add_argument("--voxel-size", type=float, default=0.015, help="TSDF mesh voxel size in meters (default: 0.015).")
    p.add_argument("--force-prep", action="store_true", help="Recompute cached room frame, surface, and views.")
    args = p.parse_args(argv)
    run_seq104938_benchmark(
        args.run,
        args.out,
        seq_id=args.seq_id,
        steps_scale=args.steps_scale,
        voxel_size=args.voxel_size,
        force_prep=args.force_prep,
    )


if __name__ == "__main__":
    main()
