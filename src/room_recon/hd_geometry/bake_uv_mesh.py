"""Bake a UV-unwrapped 4K textured mesh (OBJ + MTL + PNG + GLB) from a watertight TSDF mesh and 3DGS checkpoint.

Pipeline:
  1. Load high-res watertight vertex-colored mesh PLY via plyfile.
  2. Quadric Edge Collapse simplification to target_tris (fast_simplification -> open3d -> trimesh -> Numba clustering).
  3. Clean area-weighted normals & inward winding consistency, followed by xatlas UV parametrization.
  4. Render holdout-disjoint high-res 3DGS views with depth silhouette masking and exposure-corrected display RGB.
  5. Numba parallel UV texel geometry rasterizer (OpenGL/OBJ UV convention: v=0 bottom, v=1 top).
  6. Numba parallel multi-view occlusion-checked 4K texture baker with bilinear sampling + 6px gutter dilation.
  7. Export Room_Mesh_UV_4k.png, Room_Mesh_UV.mtl, Room_Mesh_UV.obj, and Room_Mesh_UV.glb.
  8. Render 4-column visual comparison sheet (Clay | Vertex-Color | UV-4K | 3DGS) via perspective-correct Numba rasterizer.
  9. Evaluate held-out 3D LiDAR accuracy and save uv_mesh_metrics.json.
"""

import inspect
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from numba import get_num_threads, njit, prange, set_num_threads
from plyfile import PlyData
from scipy.spatial import cKDTree
from torch.nn.functional import max_pool2d

from room_recon.evaluation.heldout_coverage import stats
from room_recon.gaussian import hdr_model
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.hd_geometry.extract_mesh import _rasterize_mesh_preview
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import camera, shots

set_num_threads(min(8, get_num_threads()))


def _is_linear_hdr(meta_or_hdr):
    fn = getattr(hdr_model, "is_linear_hdr", None)
    if fn is not None:
        return bool(fn(meta_or_hdr))
    if not meta_or_hdr:
        return False
    val = meta_or_hdr.get("hdr_linear_space", meta_or_hdr.get("linear_hdr", 0))
    return bool(val.item()) if hasattr(val, "item") else bool(val)


def _render_display_rgb(raw_rgb, hdr=None, shutter_s=None, lens_idx=0, ev_shift=0.0):
    fn = getattr(hdr_model, "render_display_rgb", None)
    if fn is not None:
        return fn(raw_rgb, hdr=hdr, shutter_s=shutter_s, lens_idx=lens_idx, ev_shift=ev_shift)
    if hdr is not None and (shutter_s is not None or abs(float(ev_shift)) > 1e-6):
        t_ref = float(hdr["hdr_t_ref"].item())
        sh = t_ref if shutter_s is None else float(shutter_s)
        return hdr_model.apply_physical_exposure(raw_rgb, sh, lens_idx, hdr, residual=None, ev_shift=ev_shift)
    return raw_rgb


def _splat_rgba(params, cam, w, h, fx, blur=0.22, linear_radiance=False, _has_linear=None):
    if _has_linear is None:
        _has_linear = "linear_radiance" in inspect.signature(splat).parameters
    if linear_radiance or _has_linear:
        return splat(params, cam, w, h, fx, blur=blur, return_alpha=True, linear_radiance=linear_radiance)
    return splat(params, cam, w, h, fx, blur=blur, return_alpha=True)


def _resolve_checkpoint(checkpoint):
    if isinstance(checkpoint, Path):
        return checkpoint
    p = Path(checkpoint)
    if p.suffix.lower() == ".npz" or p.is_file():
        return p
    return str(checkpoint)


@njit
def _compute_vertex_normals(verts, faces):
    """Compute unit-length area-weighted per-vertex normals."""
    n_v = len(verts)
    acc = np.zeros((n_v, 3), dtype=np.float64)
    for fi in range(len(faces)):
        i0, i1, i2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        e1x = verts[i1, 0] - verts[i0, 0]
        e1y = verts[i1, 1] - verts[i0, 1]
        e1z = verts[i1, 2] - verts[i0, 2]
        e2x = verts[i2, 0] - verts[i0, 0]
        e2y = verts[i2, 1] - verts[i0, 1]
        e2z = verts[i2, 2] - verts[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        acc[i0, 0] += nx
        acc[i0, 1] += ny
        acc[i0, 2] += nz
        acc[i1, 0] += nx
        acc[i1, 1] += ny
        acc[i1, 2] += nz
        acc[i2, 0] += nx
        acc[i2, 1] += ny
        acc[i2, 2] += nz
    out = np.empty((n_v, 3), dtype=np.float32)
    for i in range(n_v):
        nx, ny, nz = acc[i, 0], acc[i, 1], acc[i, 2]
        ln = (nx * nx + ny * ny + nz * nz) ** 0.5
        if ln > 1e-12:
            inv = 1.0 / ln
            out[i, 0] = nx * inv
            out[i, 1] = ny * inv
            out[i, 2] = nz * inv
        else:
            out[i, 0] = 0.0
            out[i, 1] = 0.0
            out[i, 2] = 1.0
    return out


def _clean_mesh(verts, faces):
    """Remove degenerate triangles and compact unused vertices."""
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    if len(faces) == 0:
        return verts, faces
    valid_idx = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid_idx]
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    faces = faces[area2 > 1e-12]
    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return np.ascontiguousarray(verts[used], dtype=np.float32), np.ascontiguousarray(remap[faces], dtype=np.int32)


@njit
def _cluster_remap_vertices(verts, lo, inv_cell):
    """Assign each vertex an integer 3D grid hash key for fast spatial clustering."""
    n = len(verts)
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        ix = int(np.floor((verts[i, 0] - lo[0]) * inv_cell))
        iy = int(np.floor((verts[i, 1] - lo[1]) * inv_cell))
        iz = int(np.floor((verts[i, 2] - lo[2]) * inv_cell))
        if ix < 0:
            ix = 0
        if iy < 0:
            iy = 0
        if iz < 0:
            iz = 0
        keys[i] = (np.int64(ix) << 40) | (np.int64(iy) << 20) | np.int64(iz)
    return keys


@njit
def _average_clustered_verts(verts, inv_idx, n_clusters):
    acc = np.zeros((n_clusters, 3), dtype=np.float64)
    cnt = np.zeros(n_clusters, dtype=np.int32)
    for i in range(len(verts)):
        c = inv_idx[i]
        acc[c, 0] += verts[i, 0]
        acc[c, 1] += verts[i, 1]
        acc[c, 2] += verts[i, 2]
        cnt[c] += 1
    out = np.empty((n_clusters, 3), dtype=np.float32)
    for c in range(n_clusters):
        inv = 1.0 / max(1, cnt[c])
        out[c, 0] = acc[c, 0] * inv
        out[c, 1] = acc[c, 1] * inv
        out[c, 2] = acc[c, 2] * inv
    return out


def _decimate_vertex_cluster_once(verts, faces, cell_size):
    lo = verts.min(axis=0).astype(np.float32)
    keys = _cluster_remap_vertices(verts, lo, float(1.0 / max(cell_size, 1e-6)))
    uniq, inv_idx = np.unique(keys, return_inverse=True)
    new_verts = _average_clustered_verts(verts, inv_idx.astype(np.int32), len(uniq))
    new_faces = inv_idx[faces].astype(np.int32)
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[keep]
    if len(new_faces) > 0:
        canon = np.sort(new_faces, axis=1)
        _, first_idx = np.unique(canon, axis=0, return_index=True)
        new_faces = new_faces[np.sort(first_idx)]
    return _clean_mesh(new_verts, new_faces)


def _decimate_vertex_cluster(verts, faces, target_tris):
    """Numba-accelerated voxel vertex-clustering fallback decimator."""
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    total_area = float(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1).sum())
    # Roughly 2 triangles per surface voxel cell -> cell ~ sqrt(2 * area / target_tris)
    cell = float(np.sqrt(max(1e-8, 2.0 * total_area / max(100, target_tris))))
    best_v, best_f = verts, faces
    best_err = abs(len(faces) - target_tris)
    for _ in range(5):
        v_c, f_c = _decimate_vertex_cluster_once(verts, faces, cell)
        if len(f_c) < 100:
            cell *= 0.5
            continue
        err = abs(len(f_c) - target_tris)
        if err < best_err:
            best_v, best_f, best_err = v_c, f_c, err
        ratio = len(f_c) / float(max(1, target_tris))
        if 0.85 <= ratio <= 1.15:
            break
        cell *= float(np.clip(np.sqrt(ratio), 0.55, 1.85))
    return best_v, best_f


def _simplify_mesh(verts, faces, target_tris):
    """Quadric Edge Collapse decimation with tiered fallbacks so simplification never fails."""
    target_tris = int(target_tris)
    if len(faces) <= target_tris:
        v_c, f_c = _clean_mesh(verts, faces)
        return v_c, f_c, "none"

    reduction = float(np.clip(1.0 - target_tris / float(len(faces)), 0.0, 0.995))

    # 1. fast-simplification (Garland-Heckbert C++ QEM)
    try:
        import fast_simplification

        v_out, f_out = fast_simplification.simplify(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.int32),
            target_reduction=reduction,
        )
        v_c, f_c = _clean_mesh(v_out, f_out)
        if len(f_c) > 0:
            return v_c, f_c, "fast_simplification"
    except Exception as exc:
        print(f"fast_simplification unavailable/failed ({exc}); trying open3d fallback", flush=True)

    # 2. Open3D quadric decimation
    try:
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.ascontiguousarray(verts, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.ascontiguousarray(faces, dtype=np.int32)),
        )
        mesh_dec = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
        v_c, f_c = _clean_mesh(np.asarray(mesh_dec.vertices), np.asarray(mesh_dec.triangles))
        if len(f_c) > 0:
            return v_c, f_c, "open3d"
    except Exception as exc:
        print(f"open3d unavailable/failed ({exc}); trying trimesh fallback", flush=True)

    # 3. trimesh quadric decimation
    try:
        import trimesh

        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        try:
            tm_dec = tm.simplify_quadric_decimation(face_count=target_tris)
        except TypeError:
            tm_dec = tm.simplify_quadric_decimation(target_tris)
        v_c, f_c = _clean_mesh(np.asarray(tm_dec.vertices), np.asarray(tm_dec.faces))
        if len(f_c) > 0:
            return v_c, f_c, "trimesh"
    except Exception as exc:
        print(f"trimesh quadric decimation unavailable/failed ({exc}); using Numba vertex clustering", flush=True)

    # 4. Numba vertex-clustering fallback
    v_c, f_c = _decimate_vertex_cluster(verts, faces, target_tris)
    return v_c, f_c, "numba_vertex_cluster"


def _orient_faces_and_normals(verts_dec, faces_dec, orig_verts, orig_normals):
    """Compute area-weighted vertex normals and match face winding to original inward room normals."""
    norms_dec = _compute_vertex_normals(verts_dec, faces_dec)
    if orig_normals is not None and len(orig_verts) > 0 and len(verts_dec) > 0:
        step = max(1, len(verts_dec) // 4096)
        sample_v = verts_dec[::step]
        sample_n = norms_dec[::step]
        _, nn = cKDTree(orig_verts).query(sample_v, workers=4)
        dots = np.sum(sample_n * orig_normals[nn], axis=1)
        if float(np.median(dots)) < 0.0:
            faces_dec = np.ascontiguousarray(faces_dec[:, [0, 2, 1]], dtype=np.int32)
            norms_dec = _compute_vertex_normals(verts_dec, faces_dec)
    return faces_dec, norms_dec


@njit(parallel=True)
def _rasterize_uv_geometry(verts_uv, norms_uv, vcols_uv, faces_uv, uvs, tex_size):
    """Rasterize world-space xyz, normal, fallback RGB, and valid mask into UV atlas space.

    Uses OpenGL/OBJ UV convention: u=0 left, v=0 bottom of PNG -> ty = (1 - v) * (tex_size - 1).
    Parallelized over disjoint horizontal row strips for zero write races.
    """
    tex_xyz = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    tex_norm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    tex_fallback = np.full((tex_size, tex_size, 3), 180, dtype=np.uint8)
    valid = np.zeros((tex_size, tex_size), dtype=np.uint8)

    n_f = len(faces_uv)
    scale = float(tex_size - 1)
    # Precompute pixel-space triangle bounds so strip threads skip non-overlapping triangles in O(1).
    tri_x0 = np.empty(n_f, dtype=np.float32)
    tri_y0 = np.empty(n_f, dtype=np.float32)
    tri_x1 = np.empty(n_f, dtype=np.float32)
    tri_y1 = np.empty(n_f, dtype=np.float32)
    tri_x2 = np.empty(n_f, dtype=np.float32)
    tri_y2 = np.empty(n_f, dtype=np.float32)
    tri_miny = np.empty(n_f, dtype=np.int32)
    tri_maxy = np.empty(n_f, dtype=np.int32)

    for fi in prange(n_f):
        i0, i1, i2 = faces_uv[fi, 0], faces_uv[fi, 1], faces_uv[fi, 2]
        x0 = uvs[i0, 0] * scale
        y0 = (1.0 - uvs[i0, 1]) * scale
        x1 = uvs[i1, 0] * scale
        y1 = (1.0 - uvs[i1, 1]) * scale
        x2 = uvs[i2, 0] * scale
        y2 = (1.0 - uvs[i2, 1]) * scale
        tri_x0[fi], tri_y0[fi] = x0, y0
        tri_x1[fi], tri_y1[fi] = x1, y1
        tri_x2[fi], tri_y2[fi] = x2, y2
        y_lo = int(np.floor(min(y0, min(y1, y2))))
        y_hi = int(np.ceil(max(y0, max(y1, y2))))
        tri_miny[fi] = max(0, y_lo)
        tri_maxy[fi] = min(tex_size - 1, y_hi)

    n_strips = 64
    strip_h = (tex_size + n_strips - 1) // n_strips
    for s in prange(n_strips):
        y_start = s * strip_h
        y_end = min(tex_size, y_start + strip_h)
        if y_start >= y_end:
            continue
        for fi in range(n_f):
            my0 = tri_miny[fi]
            my1 = tri_maxy[fi]
            if my1 < y_start or my0 >= y_end:
                continue
            i0, i1, i2 = faces_uv[fi, 0], faces_uv[fi, 1], faces_uv[fi, 2]
            x0, y0 = tri_x0[fi], tri_y0[fi]
            x1, y1 = tri_x1[fi], tri_y1[fi]
            x2, y2 = tri_x2[fi], tri_y2[fi]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-8:
                # Stamp centroid pixel for micro-sliver triangles so no island gets holes.
                cy_p = int((y0 + y1 + y2) / 3.0 + 0.5)
                cx_p = int((x0 + x1 + x2) / 3.0 + 0.5)
                if y_start <= cy_p < y_end and 0 <= cx_p < tex_size and valid[cy_p, cx_p] == 0:
                    for c in range(3):
                        tex_xyz[cy_p, cx_p, c] = (verts_uv[i0, c] + verts_uv[i1, c] + verts_uv[i2, c]) / 3.0
                        tex_fallback[cy_p, cx_p, c] = np.uint8(
                            (int(vcols_uv[i0, c]) + int(vcols_uv[i1, c]) + int(vcols_uv[i2, c])) // 3
                        )
                    nx = norms_uv[i0, 0] + norms_uv[i1, 0] + norms_uv[i2, 0]
                    ny = norms_uv[i0, 1] + norms_uv[i1, 1] + norms_uv[i2, 1]
                    nz = norms_uv[i0, 2] + norms_uv[i1, 2] + norms_uv[i2, 2]
                    ln = (nx * nx + ny * ny + nz * nz) ** 0.5 + 1e-8
                    tex_norm[cy_p, cx_p, 0] = nx / ln
                    tex_norm[cy_p, cx_p, 1] = ny / ln
                    tex_norm[cy_p, cx_p, 2] = nz / ln
                    valid[cy_p, cx_p] = 1
                continue

            inv_a = 1.0 / area
            minx = max(0, int(np.floor(min(x0, min(x1, x2)))))
            maxx = min(tex_size - 1, int(np.ceil(max(x0, max(x1, x2)))))
            ry0 = max(y_start, my0)
            ry1 = min(y_end - 1, my1)
            for ty in range(ry0, ry1 + 1):
                py = float(ty)
                for tx in range(minx, maxx + 1):
                    px = float(tx)
                    w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_a
                    w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_a
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-3 or w1 < -1e-3 or w2 < -1e-3:
                        continue
                    # Clamp tiny negative boundary epsilons for clean interpolation.
                    cw0 = 0.0 if w0 < 0.0 else w0
                    cw1 = 0.0 if w1 < 0.0 else w1
                    cw2 = 0.0 if w2 < 0.0 else w2
                    ws = cw0 + cw1 + cw2
                    if ws <= 0.0:
                        continue
                    inv_ws = 1.0 / ws
                    cw0 *= inv_ws
                    cw1 *= inv_ws
                    cw2 *= inv_ws

                    tex_xyz[ty, tx, 0] = cw0 * verts_uv[i0, 0] + cw1 * verts_uv[i1, 0] + cw2 * verts_uv[i2, 0]
                    tex_xyz[ty, tx, 1] = cw0 * verts_uv[i0, 1] + cw1 * verts_uv[i1, 1] + cw2 * verts_uv[i2, 1]
                    tex_xyz[ty, tx, 2] = cw0 * verts_uv[i0, 2] + cw1 * verts_uv[i1, 2] + cw2 * verts_uv[i2, 2]

                    nx = cw0 * norms_uv[i0, 0] + cw1 * norms_uv[i1, 0] + cw2 * norms_uv[i2, 0]
                    ny = cw0 * norms_uv[i0, 1] + cw1 * norms_uv[i1, 1] + cw2 * norms_uv[i2, 1]
                    nz = cw0 * norms_uv[i0, 2] + cw1 * norms_uv[i1, 2] + cw2 * norms_uv[i2, 2]
                    ln = (nx * nx + ny * ny + nz * nz) ** 0.5 + 1e-8
                    tex_norm[ty, tx, 0] = nx / ln
                    tex_norm[ty, tx, 1] = ny / ln
                    tex_norm[ty, tx, 2] = nz / ln

                    r_fb = cw0 * vcols_uv[i0, 0] + cw1 * vcols_uv[i1, 0] + cw2 * vcols_uv[i2, 0]
                    g_fb = cw0 * vcols_uv[i0, 1] + cw1 * vcols_uv[i1, 1] + cw2 * vcols_uv[i2, 1]
                    b_fb = cw0 * vcols_uv[i0, 2] + cw1 * vcols_uv[i1, 2] + cw2 * vcols_uv[i2, 2]
                    tex_fallback[ty, tx, 0] = min(255, max(0, int(r_fb + 0.5)))
                    tex_fallback[ty, tx, 1] = min(255, max(0, int(g_fb + 0.5)))
                    tex_fallback[ty, tx, 2] = min(255, max(0, int(b_fb + 0.5)))
                    valid[ty, tx] = 1

    return tex_xyz, tex_norm, tex_fallback, valid


@njit(parallel=True)
def _bake_uv_texels(tex_xyz, tex_norm, tex_fallback, valid, depths, rgbs, poses, fx_arr, cx, cy):
    """Project every valid UV texel into multi-view 3DGS renders with occlusion checks & bilinear RGB."""
    tex_size = valid.shape[0]
    n_views, h, w = depths.shape
    atlas = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    baked_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)

    for ty in prange(tex_size):
        for tx in range(tex_size):
            if valid[ty, tx] == 0:
                continue
            x = tex_xyz[ty, tx, 0]
            y = tex_xyz[ty, tx, 1]
            z = tex_xyz[ty, tx, 2]
            nx = tex_norm[ty, tx, 0]
            ny = tex_norm[ty, tx, 1]
            nz = tex_norm[ty, tx, 2]

            r_acc = 0.0
            g_acc = 0.0
            b_acc = 0.0
            w_acc = 0.0

            for a in range(n_views):
                m = poses[a]
                px = x - m[0, 3]
                py = y - m[1, 3]
                pz = z - m[2, 3]
                d = px * m[0, 2] + py * m[1, 2] + pz * m[2, 2]
                if d < 0.30 or d > 8.5:
                    continue
                fx = fx_arr[a]
                u = fx * (px * m[0, 0] + py * m[1, 0] + pz * m[2, 0]) / d + cx
                if u < 1.0 or u >= w - 2.0:
                    continue
                v = fx * (px * m[0, 1] + py * m[1, 1] + pz * m[2, 1]) / d + cy
                if v < 1.0 or v >= h - 2.0:
                    continue
                iu = int(u + 0.5)
                iv = int(v + 0.5)
                zd = depths[a, iv, iu]
                if zd <= 0.0:
                    continue
                err = abs(zd - d)
                if err > 0.05 + 0.012 * d:
                    continue
                dist = (px * px + py * py + pz * pz) ** 0.5 + 1e-6
                cos_inc = abs((px * nx + py * ny + pz * nz) / dist)
                wt = (0.20 + 0.80 * cos_inc) / ((1.0 + 0.25 * d) ** 2) / (1.0 + (err / 0.02) ** 2)

                # Bilinear RGB interpolation
                u0 = int(u)
                v0 = int(v)
                fu = u - u0
                fv = v - v0
                w00 = (1.0 - fu) * (1.0 - fv)
                w10 = fu * (1.0 - fv)
                w01 = (1.0 - fu) * fv
                w11 = fu * fv
                r = (
                    w00 * rgbs[a, v0, u0, 0]
                    + w10 * rgbs[a, v0, u0 + 1, 0]
                    + w01 * rgbs[a, v0 + 1, u0, 0]
                    + w11 * rgbs[a, v0 + 1, u0 + 1, 0]
                )
                g = (
                    w00 * rgbs[a, v0, u0, 1]
                    + w10 * rgbs[a, v0, u0 + 1, 1]
                    + w01 * rgbs[a, v0 + 1, u0, 1]
                    + w11 * rgbs[a, v0 + 1, u0 + 1, 1]
                )
                b = (
                    w00 * rgbs[a, v0, u0, 2]
                    + w10 * rgbs[a, v0, u0 + 1, 2]
                    + w01 * rgbs[a, v0 + 1, u0, 2]
                    + w11 * rgbs[a, v0 + 1, u0 + 1, 2]
                )
                r_acc += wt * r
                g_acc += wt * g
                b_acc += wt * b
                w_acc += wt

            if w_acc > 0.0:
                inv_w = 1.0 / w_acc
                atlas[ty, tx, 0] = min(255, max(0, int(r_acc * inv_w + 0.5)))
                atlas[ty, tx, 1] = min(255, max(0, int(g_acc * inv_w + 0.5)))
                atlas[ty, tx, 2] = min(255, max(0, int(b_acc * inv_w + 0.5)))
                baked_mask[ty, tx] = 1
            else:
                atlas[ty, tx, 0] = tex_fallback[ty, tx, 0]
                atlas[ty, tx, 1] = tex_fallback[ty, tx, 1]
                atlas[ty, tx, 2] = tex_fallback[ty, tx, 2]

    return atlas, baked_mask


@njit(parallel=True)
def _dilate_uv_gutters_step(src_atlas, src_mask):
    """Single 8-connected dilation step into empty UV gutter pixels."""
    h, w = src_mask.shape
    dst_atlas = src_atlas.copy()
    dst_mask = src_mask.copy()
    for y in prange(h):
        y0 = 0 if y == 0 else y - 1
        y1 = h - 1 if y == h - 1 else y + 1
        for x in range(w):
            if src_mask[y, x] != 0:
                continue
            x0 = 0 if x == 0 else x - 1
            x1 = w - 1 if x == w - 1 else x + 1
            r_sum = 0
            g_sum = 0
            b_sum = 0
            cnt = 0
            for ny in range(y0, y1 + 1):
                for nx in range(x0, x1 + 1):
                    if src_mask[ny, nx] != 0:
                        r_sum += int(src_atlas[ny, nx, 0])
                        g_sum += int(src_atlas[ny, nx, 1])
                        b_sum += int(src_atlas[ny, nx, 2])
                        cnt += 1
            if cnt > 0:
                dst_atlas[y, x, 0] = r_sum // cnt
                dst_atlas[y, x, 1] = g_sum // cnt
                dst_atlas[y, x, 2] = b_sum // cnt
                dst_mask[y, x] = 1
    return dst_atlas, dst_mask


def _dilate_uv_gutters(atlas, valid, iters=6):
    """Iteratively dilate UV island border colors into gutter padding to prevent mipmap seams."""
    cur_atlas = atlas
    cur_mask = valid.copy()
    for _ in range(int(iters)):
        cur_atlas, cur_mask = _dilate_uv_gutters_step(cur_atlas, cur_mask)
    # Fill remaining far background padding with mean valid atlas color to eliminate dark mipmap bleeding.
    valid_bool = valid > 0
    if valid_bool.any():
        mean_rgb = np.rint(atlas[valid_bool].mean(axis=0)).clip(0, 255).astype(np.uint8)
        cur_atlas[cur_mask == 0] = mean_rgb
    return cur_atlas


@njit
def _rasterize_clipped_uv_tri(
    c0x, c0y, c0z, u0, v0, c1x, c1y, c1z, u1, v1, c2x, c2y, c2z, u2, v2, fx, cx, cy, w, h, atlas, zbuf, out_bgr
):
    """Rasterize one near-plane-clipped triangle with perspective-correct bilinear UV sampling."""
    tex_h, tex_w, _ = atlas.shape
    scale_u = float(tex_w - 1)
    scale_v = float(tex_h - 1)

    inv_z0 = 1.0 / c0z
    inv_z1 = 1.0 / c1z
    inv_z2 = 1.0 / c2z
    x0 = fx * c0x * inv_z0 + cx
    y0 = fx * c0y * inv_z0 + cy
    x1 = fx * c1x * inv_z1 + cx
    y1 = fx * c1y * inv_z1 + cy
    x2 = fx * c2x * inv_z2 + cx
    y2 = fx * c2y * inv_z2 + cy

    minx = max(0, int(np.floor(min(x0, min(x1, x2)))))
    maxx = min(w - 1, int(np.ceil(max(x0, max(x1, x2)))))
    miny = max(0, int(np.floor(min(y0, min(y1, y2)))))
    maxy = min(h - 1, int(np.ceil(max(y0, max(y1, y2)))))
    if minx > maxx or miny > maxy:
        return
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if abs(area) < 1e-5:
        return
    inv_a = 1.0 / area
    u0z, v0z = u0 * inv_z0, v0 * inv_z0
    u1z, v1z = u1 * inv_z1, v1 * inv_z1
    u2z, v2z = u2 * inv_z2, v2 * inv_z2

    for py in range(miny, maxy + 1):
        fy = float(py)
        for px in range(minx, maxx + 1):
            fxp = float(px)
            w0 = ((x1 - fxp) * (y2 - fy) - (y1 - fy) * (x2 - fxp)) * inv_a
            w1 = ((x2 - fxp) * (y0 - fy) - (y2 - fy) * (x0 - fxp)) * inv_a
            w2 = 1.0 - w0 - w1
            if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                continue
            iz = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2
            if iz <= 1e-8:
                continue
            z_val = 1.0 / iz
            if z_val < zbuf[py, px]:
                zbuf[py, px] = z_val
                u_val = (w0 * u0z + w1 * u1z + w2 * u2z) * z_val
                v_val = (w0 * v0z + w1 * v1z + w2 * v2z) * z_val
                if u_val < 0.0:
                    u_val = 0.0
                elif u_val > 1.0:
                    u_val = 1.0
                if v_val < 0.0:
                    v_val = 0.0
                elif v_val > 1.0:
                    v_val = 1.0
                tu = u_val * scale_u
                tv = (1.0 - v_val) * scale_v
                iu0 = int(tu)
                iv0 = int(tv)
                iu1 = iu0 + 1 if iu0 + 1 < tex_w else tex_w - 1
                iv1 = iv0 + 1 if iv0 + 1 < tex_h else tex_h - 1
                fu = tu - iu0
                fv = tv - iv0
                b00 = (1.0 - fu) * (1.0 - fv)
                b10 = fu * (1.0 - fv)
                b01 = (1.0 - fu) * fv
                b11 = fu * fv
                r = (
                    b00 * atlas[iv0, iu0, 0]
                    + b10 * atlas[iv0, iu1, 0]
                    + b01 * atlas[iv1, iu0, 0]
                    + b11 * atlas[iv1, iu1, 0]
                )
                g = (
                    b00 * atlas[iv0, iu0, 1]
                    + b10 * atlas[iv0, iu1, 1]
                    + b01 * atlas[iv1, iu0, 1]
                    + b11 * atlas[iv1, iu1, 1]
                )
                b = (
                    b00 * atlas[iv0, iu0, 2]
                    + b10 * atlas[iv0, iu1, 2]
                    + b01 * atlas[iv1, iu0, 2]
                    + b11 * atlas[iv1, iu1, 2]
                )
                out_bgr[py, px, 0] = min(255, max(0, int(b + 0.5)))
                out_bgr[py, px, 1] = min(255, max(0, int(g + 0.5)))
                out_bgr[py, px, 2] = min(255, max(0, int(r + 0.5)))


@njit
def _rasterize_uv_mesh_preview(verts_uv, faces_uv, uvs, atlas, cam_np, fx, w, h):
    """Headless Numba UV-textured z-buffer rasterizer with near-plane clipping and bilinear UV lookup."""
    zbuf = np.full((h, w), 1e9, dtype=np.float32)
    out_bgr = np.full((h, w, 3), 24, dtype=np.uint8)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    z_near = 0.15

    n_v = len(verts_uv)
    cam_x = np.empty(n_v, dtype=np.float32)
    cam_y = np.empty(n_v, dtype=np.float32)
    cam_z = np.empty(n_v, dtype=np.float32)
    ox, oy, oz = cam_np[0, 3], cam_np[1, 3], cam_np[2, 3]
    for i in range(n_v):
        dx = verts_uv[i, 0] - ox
        dy = verts_uv[i, 1] - oy
        dz = verts_uv[i, 2] - oz
        cam_x[i] = dx * cam_np[0, 0] + dy * cam_np[1, 0] + dz * cam_np[2, 0]
        cam_y[i] = dx * cam_np[0, 1] + dy * cam_np[1, 1] + dz * cam_np[2, 1]
        cam_z[i] = dx * cam_np[0, 2] + dy * cam_np[1, 2] + dz * cam_np[2, 2]

    for fi in range(len(faces_uv)):
        i0, i1, i2 = faces_uv[fi, 0], faces_uv[fi, 1], faces_uv[fi, 2]
        z0, z1, z2 = cam_z[i0], cam_z[i1], cam_z[i2]
        in0 = z0 >= z_near
        in1 = z1 >= z_near
        in2 = z2 >= z_near
        n_in = int(in0) + int(in1) + int(in2)
        if n_in == 0:
            continue
        if n_in == 3:
            _rasterize_clipped_uv_tri(
                cam_x[i0],
                cam_y[i0],
                z0,
                uvs[i0, 0],
                uvs[i0, 1],
                cam_x[i1],
                cam_y[i1],
                z1,
                uvs[i1, 0],
                uvs[i1, 1],
                cam_x[i2],
                cam_y[i2],
                z2,
                uvs[i2, 0],
                uvs[i2, 1],
                fx,
                cx,
                cy,
                w,
                h,
                atlas,
                zbuf,
                out_bgr,
            )
        elif n_in == 1:
            # Rotate so a is the sole vertex in front of z_near.
            if in0:
                a, b, c = i0, i1, i2
            elif in1:
                a, b, c = i1, i2, i0
            else:
                a, b, c = i2, i0, i1
            za, zb, zc = cam_z[a], cam_z[b], cam_z[c]
            tab = (z_near - za) / (zb - za)
            tac = (z_near - za) / (zc - za)
            abx = cam_x[a] + tab * (cam_x[b] - cam_x[a])
            aby = cam_y[a] + tab * (cam_y[b] - cam_y[a])
            abu = uvs[a, 0] + tab * (uvs[b, 0] - uvs[a, 0])
            abv = uvs[a, 1] + tab * (uvs[b, 1] - uvs[a, 1])
            acx = cam_x[a] + tac * (cam_x[c] - cam_x[a])
            acy = cam_y[a] + tac * (cam_y[c] - cam_y[a])
            acu = uvs[a, 0] + tac * (uvs[c, 0] - uvs[a, 0])
            acv = uvs[a, 1] + tac * (uvs[c, 1] - uvs[a, 1])
            _rasterize_clipped_uv_tri(
                cam_x[a],
                cam_y[a],
                za,
                uvs[a, 0],
                uvs[a, 1],
                abx,
                aby,
                z_near,
                abu,
                abv,
                acx,
                acy,
                z_near,
                acu,
                acv,
                fx,
                cx,
                cy,
                w,
                h,
                atlas,
                zbuf,
                out_bgr,
            )
        else:
            # Two vertices in front, one behind: rotate so c is the sole vertex behind z_near.
            if not in0:
                a, b, c = i1, i2, i0
            elif not in1:
                a, b, c = i2, i0, i1
            else:
                a, b, c = i0, i1, i2
            za, zb, zc = cam_z[a], cam_z[b], cam_z[c]
            tac = (z_near - za) / (zc - za)
            tbc = (z_near - zb) / (zc - zb)
            acx = cam_x[a] + tac * (cam_x[c] - cam_x[a])
            acy = cam_y[a] + tac * (cam_y[c] - cam_y[a])
            acu = uvs[a, 0] + tac * (uvs[c, 0] - uvs[a, 0])
            acv = uvs[a, 1] + tac * (uvs[c, 1] - uvs[a, 1])
            bcx = cam_x[b] + tbc * (cam_x[c] - cam_x[b])
            bcy = cam_y[b] + tbc * (cam_y[c] - cam_y[b])
            bcu = uvs[b, 0] + tbc * (uvs[c, 0] - uvs[b, 0])
            bcv = uvs[b, 1] + tbc * (uvs[c, 1] - uvs[b, 1])
            _rasterize_clipped_uv_tri(
                cam_x[a],
                cam_y[a],
                za,
                uvs[a, 0],
                uvs[a, 1],
                cam_x[b],
                cam_y[b],
                zb,
                uvs[b, 0],
                uvs[b, 1],
                bcx,
                bcy,
                z_near,
                bcu,
                bcv,
                fx,
                cx,
                cy,
                w,
                h,
                atlas,
                zbuf,
                out_bgr,
            )
            _rasterize_clipped_uv_tri(
                cam_x[a],
                cam_y[a],
                za,
                uvs[a, 0],
                uvs[a, 1],
                bcx,
                bcy,
                z_near,
                bcu,
                bcv,
                acx,
                acy,
                z_near,
                acu,
                acv,
                fx,
                cx,
                cy,
                w,
                h,
                atlas,
                zbuf,
                out_bgr,
            )
    return out_bgr


def _write_uv_mtl(path, tex_filename):
    text = (
        "# GeoLock-HDR 4K UV-Textured Mesh Material\n"
        "newmtl room_atlas\n"
        "Ka 1.000 1.000 1.000\n"
        "Kd 1.000 1.000 1.000\n"
        "Ks 0.000 0.000 0.000\n"
        "d 1.0\n"
        "illum 1\n"
        f"map_Kd {tex_filename}\n"
    )
    Path(path).write_text(text, encoding="utf-8")


def _write_uv_obj(path, verts_uv, norms_uv, uvs, faces_uv, mtl_filename):
    with Path(path).open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        f.write("# GeoLock-HDR UV-Unwrapped 4K Textured Mesh\n")
        f.write(f"mtllib {mtl_filename}\n")
        f.write("usemtl room_atlas\n")
        for v in verts_uv:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for n in norms_uv:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        for tri in faces_uv + 1:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")


def _export_uv_glb(glb_path, verts_uv, norms_uv, uvs, faces_uv, atlas):
    import trimesh
    from PIL import Image

    pil_img = Image.fromarray(atlas, mode="RGB")
    material = trimesh.visual.material.PBRMaterial(
        name="room_atlas",
        baseColorTexture=pil_img,
        metallicFactor=0.0,
        roughnessFactor=0.92,
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    tm = trimesh.Trimesh(
        vertices=verts_uv,
        faces=faces_uv,
        vertex_normals=norms_uv,
        visual=visual,
        process=False,
    )
    tm.export(str(glb_path))


def _load_mesh_ply(mesh_ply):
    ply = PlyData.read(str(mesh_ply))
    v_el = ply["vertex"]
    f_el = ply["face"]
    v_names = set(v_el.data.dtype.names)
    verts = np.column_stack([v_el["x"], v_el["y"], v_el["z"]]).astype(np.float32)
    f_raw = f_el["vertex_indices"]
    faces = np.vstack(f_raw).astype(np.int32)
    if {"nx", "ny", "nz"}.issubset(v_names):
        normals = np.column_stack([v_el["nx"], v_el["ny"], v_el["nz"]]).astype(np.float32)
    else:
        normals = _compute_vertex_normals(verts, faces)
    if {"red", "green", "blue"}.issubset(v_names):
        colors = np.column_stack([v_el["red"], v_el["green"], v_el["blue"]]).astype(np.uint8)
    else:
        colors = np.full((len(verts), 3), 180, dtype=np.uint8)
    return (
        np.ascontiguousarray(verts, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.int32),
        np.ascontiguousarray(normals, dtype=np.float32),
        np.ascontiguousarray(colors, dtype=np.uint8),
    )


def _box_project_uv_atlas(verts, faces, tex_size=4096, padding_px=4):
    """Fast deterministic non-overlapping 6-axis planar-slab UV atlas packer (<3s fallback)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(1e-12, np.linalg.norm(fn, axis=1, keepdims=True))
    fn = fn / fn_len
    centers = (v0 + v1 + v2) / 3.0

    # Assign each face to one of 6 dominant normal directions (+X,-X,+Y,-Y,+Z,-Z) and 18 cm plane slabs
    # so disconnected overlapping layers (e.g. chair back vs wall behind it) separate cleanly into charts.
    dom_axis = np.argmax(np.abs(fn), axis=1)
    dom_sign = (fn[np.arange(len(fn)), dom_axis] >= 0).astype(np.int32)
    bucket = dom_axis * 2 + dom_sign
    slab = np.floor(centers[np.arange(len(fn)), dom_axis] / 0.18).astype(np.int32)
    key = bucket.astype(np.int64) * 100000 + (slab.astype(np.int64) + 50000)

    # Split faces sharing same (bucket, slab) into connected vertex-sharing components.
    n_f = len(faces)
    n_v = len(verts)
    f_idx = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    v_idx = faces.reshape(-1)
    # Build face-face adjacency only between faces with identical key by encoding (vertex, key).
    _, key_inv = np.unique(key, return_inverse=True)
    vk = v_idx.astype(np.int64) * (int(key_inv.max()) + 1) + key_inv[f_idx]
    order = np.argsort(vk)
    vk_s = vk[order]
    f_s = f_idx[order]
    same = vk_s[1:] == vk_s[:-1]
    u_e = f_s[:-1][same]
    v_e = f_s[1:][same]
    adj = coo_matrix((np.ones(len(u_e), dtype=np.int8), (u_e, v_e)), shape=(n_f, n_f))
    n_comp, comp_id = connected_components(adj, directed=False)

    # Tangent projection axes for each dominant normal axis 0(X)->(Y,Z), 1(Y)->(X,Z), 2(Z)->(X,Y).
    proj_axes = ((1, 2), (0, 2), (0, 1))
    comp_order = np.argsort(comp_id)
    comp_sorted = comp_id[comp_order]
    splits = np.flatnonzero(np.diff(comp_sorted)) + 1
    groups = np.split(comp_order, splits)

    charts = []
    for f_ids in groups:
        ax = int(dom_axis[f_ids[0]])
        a0, a1 = proj_axes[ax]
        tri_v = verts[faces[f_ids]]  # (k, 3, 3)
        pu = tri_v[:, :, a0]
        pv = tri_v[:, :, a1]
        u0, u1 = float(pu.min()), float(pu.max())
        v0m, v1m = float(pv.min()), float(pv.max())
        cw = max(1e-4, u1 - u0)
        ch = max(1e-4, v1m - v0m)
        charts.append((f_ids, (pu - u0).astype(np.float32), (pv - v0m).astype(np.float32), cw, ch))

    # Sort charts by height descending and binary-search global metric scale to pack into [0, tex_size]^2.
    charts.sort(key=lambda c: c[4], reverse=True)
    pad = 4.0 if len(charts) <= 6000 else (2.0 if len(charts) <= 20000 else 1.0)

    def _try_pack(scale, cur_pad):
        x, y, row_h = cur_pad, cur_pad, 0.0
        placed = []
        for _, _, _, cw, ch in charts:
            pw = max(1.0, cw * scale)
            ph = max(1.0, ch * scale)
            if pw + 2 * cur_pad > tex_size or ph + 2 * cur_pad > tex_size:
                return None
            if x + pw + cur_pad > tex_size:
                x = cur_pad
                y += row_h + cur_pad
                row_h = 0.0
            if y + ph + cur_pad > tex_size:
                return None
            placed.append((x, y))
            x += pw + cur_pad
            if ph > row_h:
                row_h = ph
        return placed

    total_area = sum(c[3] * c[4] for c in charts)
    hi_s = float(np.sqrt((tex_size * tex_size * 0.85) / max(1e-6, total_area)))
    best_s, best_placed = None, None
    for try_pad in (pad, 1.0, 0.0):
        lo_s = hi_s * 0.05
        while _try_pack(lo_s, try_pad) is None and lo_s > 0.25:
            lo_s *= 0.5
        res0 = _try_pack(lo_s, try_pad)
        if res0 is None:
            continue
        best_s, best_placed = lo_s, res0
        cur_hi = hi_s
        for _ in range(18):
            mid = 0.5 * (lo_s + cur_hi)
            res = _try_pack(mid, try_pad)
            if res is not None:
                best_s, best_placed = mid, res
                lo_s = mid
            else:
                cur_hi = mid
        break
    assert best_placed is not None, f"Failed to pack {len(charts)} UV charts into {tex_size}x{tex_size}"

    # Build per-chart deduplicated UV vertices (sharing vertices inside each chart, split across chart seams).
    vmapping_parts = []
    faces_parts = []
    uv_parts = []
    v_offset = 0
    inv_tex = 1.0 / float(tex_size)
    for (f_ids, loc_u, loc_v, _, _), (ox, oy) in zip(charts, best_placed):
        sub_f = faces[f_ids]
        uniq_v, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
        # First occurrence UV per unique vertex inside this chart.
        first_pos = np.empty(len(uniq_v), dtype=np.int32)
        first_pos[inv] = np.arange(len(inv), dtype=np.int32)
        fu = loc_u.reshape(-1)[first_pos] * best_s + ox
        fv = loc_v.reshape(-1)[first_pos] * best_s + oy
        vmapping_parts.append(uniq_v.astype(np.int32))
        faces_parts.append(inv.reshape(-1, 3).astype(np.int32) + v_offset)
        uv_parts.append(np.column_stack([fu * inv_tex, fv * inv_tex]).astype(np.float32))
        v_offset += len(uniq_v)

    return (
        np.concatenate(vmapping_parts),
        np.vstack(faces_parts),
        np.vstack(uv_parts),
        f"box_atlas({len(charts)}_charts,scale={best_s:.1f}px/m)",
    )


def _set_opt(obj, val, *names):
    for name in names:
        if hasattr(obj, name):
            setattr(obj, name, val)
            return


def _xatlas_worker(verts_dec, faces_dec, tex_size, out_file):
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(verts_dec, faces_dec)
    chart_opts = xatlas.ChartOptions()
    _set_opt(chart_opts, 1, "max_iterations", "maxIterations")
    _set_opt(chart_opts, 6.0, "max_cost", "maxCost")
    _set_opt(chart_opts, 1.0, "normal_deviation_weight", "normalDeviationWeight")
    _set_opt(chart_opts, 0.01, "roundness_weight", "roundnessWeight")
    _set_opt(chart_opts, 4.0, "straightness_weight", "straightnessWeight")
    _set_opt(chart_opts, True, "fix_winding", "fixWinding")
    pack_opts = xatlas.PackOptions()
    _set_opt(pack_opts, int(tex_size), "resolution")
    _set_opt(pack_opts, 4, "padding")
    _set_opt(pack_opts, True, "bilinear")
    _set_opt(pack_opts, True, "block_align", "blockAlign")
    _set_opt(pack_opts, False, "brute_force", "bruteForce")
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    vmapping, indices, uvs = atlas[0]
    np.savez(out_file, vmapping=vmapping, indices=indices, uvs=uvs)


def _unwrap_uvs(verts_dec, faces_dec, tex_size=4096, xatlas_timeout_s=150):
    """Run tuned xatlas with hard timeout, falling back to fast planar-slab UV atlas if xatlas stalls."""
    try:
        import xatlas  # noqa: F401
        has_xatlas = True
    except ImportError:
        has_xatlas = False

    if has_xatlas and xatlas_timeout_s > 0:
        import multiprocessing
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            out_npz = str(Path(tmpdir) / "uv.npz")
            ctx = multiprocessing.get_context("spawn")
            proc = ctx.Process(target=_xatlas_worker, args=(verts_dec, faces_dec, int(tex_size), out_npz))
            proc.start()
            proc.join(timeout=float(xatlas_timeout_s))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
                print(
                    f"[UV Bake] xatlas exceeded {xatlas_timeout_s}s on {len(faces_dec):,} tris; "
                    f"falling back to fast 6-axis planar-slab UV atlas.",
                    flush=True,
                )
            elif proc.exitcode == 0 and Path(out_npz).is_file():
                d = np.load(out_npz)
                return (
                    np.asarray(d["vmapping"], dtype=np.int32),
                    np.asarray(d["indices"], dtype=np.int32),
                    np.asarray(d["uvs"], dtype=np.float32),
                    "xatlas",
                )
    return _box_project_uv_atlas(verts_dec, faces_dec, tex_size=int(tex_size), padding_px=4)


@torch.no_grad()
def bake_uv_mesh(
    mesh_ply,
    checkpoint,
    out_dir,
    *,
    target_tris=120000,
    tex_size=4096,
    max_views=160,
    render_w=960,
    render_h=720,
    ev_shift=0.25,
    views_dir=None,
    xatlas_timeout_s=150,
):
    """Simplify a high-res TSDF mesh, unwrap UVs (xatlas with fast fallback), bake a 4K 3DGS texture atlas, and export OBJ+MTL+PNG+GLB."""
    t0 = time.time()
    mesh_ply = Path(mesh_ply)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    ckpt_ref = _resolve_checkpoint(checkpoint)

    # 1. Load high-res watertight mesh
    verts_hi, faces_hi, norms_hi, vcols_hi = _load_mesh_ply(mesh_ply)
    print(
        f"[UV Bake] Loaded {mesh_ply.name}: {len(verts_hi):,} verts, {len(faces_hi):,} tris",
        flush=True,
    )

    # 2. Quadric Edge Collapse simplification
    verts_dec, faces_dec, simplifier = _simplify_mesh(verts_hi, faces_hi, target_tris=int(target_tris))
    faces_dec, norms_dec = _orient_faces_and_normals(verts_dec, faces_dec, verts_hi, norms_hi)
    # Transfer fallback vertex colors from the high-res mesh to decimated vertices.
    _, nn_hi = cKDTree(verts_hi).query(verts_dec, workers=4)
    vcols_dec = np.ascontiguousarray(vcols_hi[nn_hi], dtype=np.uint8)
    print(
        f"[UV Bake] Simplified via {simplifier}: {len(verts_dec):,} verts, {len(faces_dec):,} tris "
        f"({len(faces_dec) / max(1, len(faces_hi)) * 100:.1f}%)",
        flush=True,
    )

    # 3. UV unwrapping (tuned xatlas with deterministic 150s timeout fallback to planar-slab atlas)
    vmapping, indices, uvs, unwrapper = _unwrap_uvs(
        verts_dec, faces_dec, tex_size=int(tex_size), xatlas_timeout_s=int(xatlas_timeout_s)
    )
    vmapping = np.asarray(vmapping, dtype=np.int32)
    verts_uv = np.ascontiguousarray(verts_dec[vmapping], dtype=np.float32)
    norms_uv = np.ascontiguousarray(norms_dec[vmapping], dtype=np.float32)
    vcols_uv = np.ascontiguousarray(vcols_dec[vmapping], dtype=np.uint8)
    faces_uv = np.ascontiguousarray(indices, dtype=np.int32)
    uvs = np.ascontiguousarray(uvs, dtype=np.float32)
    print(
        f"[UV Bake] Unwrapped via {unwrapper}: {len(verts_uv):,} UV verts, {len(faces_uv):,} tris",
        flush=True,
    )

    # 4. Multi-view high-res 3DGS rendering
    params = load(ckpt_ref)[0]
    meta = load_meta(ckpt_ref)
    hdr = hdr_model.init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta) if "hdr_log_gamma" in meta else None
    lin = _is_linear_hdr(meta) or (_is_linear_hdr(hdr) if hdr is not None else False)
    has_linear = "linear_radiance" in inspect.signature(splat).parameters

    if views_dir is not None:
        v_root = Path(views_dir)
    elif isinstance(ckpt_ref, Path) and (ckpt_ref.parent / "views.json").is_file():
        v_root = ckpt_ref.parent
    else:
        v_root = paths.out

    views = read(v_root / "views.json")
    for extra_name in ("newviews.json", "proviews.json"):
        p = v_root / extra_name
        if p.is_file():
            views = views + read(p)
    if len(views) > int(max_views):
        pick = np.linspace(0, len(views) - 1, int(max_views)).round().astype(int)
        views = [views[i] for i in sorted(set(pick.tolist()))]

    w, h = int(render_w), int(render_h)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    depths = np.zeros((len(views), h, w), dtype=np.float32)
    rgbs = np.zeros((len(views), h, w, 3), dtype=np.uint8)
    poses = np.zeros((len(views), 3, 4), dtype=np.float32)
    fx_arr = np.zeros(len(views), dtype=np.float32)

    for j, r in enumerate(views):
        cam_np = np.asarray(r["cam"], dtype=np.float32)[:3, :4]
        poses[j] = cam_np
        fov = float(r.get("fov", 101.0))
        fx = float(Kmat(w, h, fov)[0, 0])
        fx_arr[j] = fx
        out, alpha, _, _ = _splat_rgba(
            params, T(cam_np), w, h, fx, blur=0.22, linear_radiance=lin, _has_linear=has_linear
        )
        z = torch.where(alpha > 0.72, out[:, :, 3] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
        z = torch.where((z > 0.30) & (z < 8.5), z, torch.zeros_like(z))
        zm = z.view(1, 1, h, w)
        vm = zm > 0
        z_max = max_pool2d(zm, 3, stride=1, padding=1)
        z_min = -max_pool2d(-torch.where(vm, zm, torch.full_like(zm, 90.0)), 3, stride=1, padding=1)
        clean = (vm & ((z_max - z_min) <= 0.12)).view(h, w)
        depths[j] = torch.where(clean, z, torch.zeros_like(z)).cpu().numpy()
        disp = _render_display_rgb(out[:, :, :3], hdr=hdr, ev_shift=ev_shift)
        rgbs[j] = torch.clamp(disp * 255.0 + 0.5, 0, 255).byte().cpu().numpy()

    # 5. Rasterize UV texel world geometry
    tex_size = int(tex_size)
    print(f"[UV Bake] Rasterizing {tex_size}x{tex_size} UV geometry and baking {len(views)} views...", flush=True)
    tex_xyz, tex_norm, tex_fallback, valid = _rasterize_uv_geometry(
        verts_uv, norms_uv, vcols_uv, faces_uv, uvs, tex_size
    )

    # 6. Bake multi-view occlusion-checked 4K texture atlas + 6px gutter dilation
    atlas_raw, baked_mask = _bake_uv_texels(
        tex_xyz, tex_norm, tex_fallback, valid, depths, rgbs, poses, fx_arr, cx, cy
    )
    valid_cnt = int(valid.sum())
    baked_cnt = int(baked_mask.sum())
    valid_pct = 100.0 * valid_cnt / float(tex_size * tex_size)
    baked_of_valid_pct = 100.0 * baked_cnt / float(max(1, valid_cnt))
    atlas = _dilate_uv_gutters(atlas_raw, valid, iters=6)

    # 7. Export PNG + MTL + OBJ + GLB
    tex_path = dest / "Room_Mesh_UV_4k.png"
    mtl_path = dest / "Room_Mesh_UV.mtl"
    obj_path = dest / "Room_Mesh_UV.obj"
    glb_path = dest / "Room_Mesh_UV.glb"

    cv2.imwrite(str(tex_path), atlas[:, :, ::-1])
    _write_uv_mtl(mtl_path, tex_path.name)
    _write_uv_obj(obj_path, verts_uv, norms_uv, uvs, faces_uv, mtl_path.name)

    glb_ok = False
    glb_err = None
    try:
        _export_uv_glb(glb_path, verts_uv, norms_uv, uvs, faces_uv, atlas)
        glb_ok = glb_path.is_file()
    except Exception as exc:
        glb_err = str(exc)
        print(f"[UV Bake] Skipping GLB export ({exc}); OBJ+MTL+PNG succeeded.", flush=True)

    # 8. Visual verification comparison sheet: Clay | Vertex-Color | UV-4K | 3DGS Reference
    pw, ph = 512, 288
    rows = []
    hi_lbl = f"Vertex-Color ({len(faces_hi) / 1e6:.2f}M tris)"
    uv_lbl = f"UV-4K ({len(faces_uv) / 1e3:.0f}k tris)"
    for s_idx, title in ((10, "meeting"), (13, "desk"), (14, "window"), (6, "wide")):
        a, b, fov = shots[s_idx]
        cam_t = camera(a, b)
        cam_np = cam_t.cpu().numpy().astype(np.float32)
        fx = float(pw * 0.5 / np.tan(np.radians(fov / 2)))
        clay, vtex = _rasterize_mesh_preview(verts_hi, faces_hi, norms_hi, vcols_hi, cam_np, fx, pw, ph)
        uv_im = _rasterize_uv_mesh_preview(verts_uv, faces_uv, uvs, atlas, cam_np, fx, pw, ph)
        gs_out = _splat_rgba(
            params, cam_t, pw, ph, fx, blur=0.25, linear_radiance=lin, _has_linear=has_linear
        )[0][:, :, :3]
        gs_disp = _render_display_rgb(gs_out, hdr=hdr, ev_shift=ev_shift)
        gs_im = torch.clamp(gs_disp * 255.0 + 0.5, 0, 255).byte().cpu().numpy()[:, :, ::-1].copy()

        cols = [
            (clay, f"Clay Mesh | {title}"),
            (vtex, f"{hi_lbl} | {title}"),
            (uv_im, f"{uv_lbl} | {title}"),
            (gs_im, f"3DGS Reference | {title}"),
        ]
        for im, lbl in cols:
            cv2.putText(im, lbl, (8, 24), 0, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, lbl, (8, 24), 0, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([im for im, _ in cols]))

    cmp_path = dest / "compare_mesh_vertex_vs_uv4k.jpg"
    cv2.imwrite(str(cmp_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 9. Metric evaluation & uv_mesh_metrics.json
    file_sizes_mb = {}
    for key, p in (("png", tex_path), ("mtl", mtl_path), ("obj", obj_path), ("glb", glb_path)):
        if p.is_file():
            file_sizes_mb[key] = round(p.stat().st_size / (1024.0 * 1024.0), 3)

    metrics = dict(
        source_mesh=str(mesh_ply),
        checkpoint=str(checkpoint),
        simplifier=simplifier,
        unwrapper=unwrapper,
        orig_vertices=int(len(verts_hi)),
        orig_triangles=int(len(faces_hi)),
        decimated_vertices=int(len(verts_dec)),
        decimated_triangles=int(len(faces_dec)),
        uv_vertices=int(len(verts_uv)),
        triangle_reduction_ratio=round(1.0 - len(faces_dec) / float(max(1, len(faces_hi))), 4),
        tex_size=int(tex_size),
        views_baked=int(len(views)),
        ev_shift=float(ev_shift),
        valid_texel_pct=round(valid_pct, 2),
        baked_texel_pct=round(baked_of_valid_pct, 2),
        file_sizes_mb=file_sizes_mb,
        glb_exported=bool(glb_ok),
        elapsed_s=round(time.time() - t0, 1),
    )
    if glb_err is not None:
        metrics["glb_error"] = glb_err

    ref_path = paths.holdout / "test.npz"
    if ref_path.is_file():
        ref_xyz = np.load(ref_path)["xyz"]
        metrics["heldout_lidar_3d"] = stats(cKDTree(verts_dec).query(ref_xyz, workers=4)[0])

    save(dest / "uv_mesh_metrics.json", metrics)
    print(
        f"[UV Bake] Done in {metrics['elapsed_s']}s -> {obj_path} "
        f"(valid texels {valid_pct:.1f}%, baked {baked_of_valid_pct:.1f}%, sizes MB={file_sizes_mb})",
        flush=True,
    )
    if "heldout_lidar_3d" in metrics:
        print("[UV Bake] Decimated mesh held-out 3D LiDAR accuracy:", metrics["heldout_lidar_3d"], flush=True)
    return metrics


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(
            "Usage: python -m room_recon.hd_geometry.bake_uv_mesh "
            "<mesh_ply> <checkpoint> <out_dir> [target_tris] [tex_size]"
        )
    _t_tris = int(sys.argv[4]) if len(sys.argv) > 4 else 250000
    _t_size = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
    bake_uv_mesh(sys.argv[1], sys.argv[2], sys.argv[3], target_tris=_t_tris, tex_size=_t_size)
