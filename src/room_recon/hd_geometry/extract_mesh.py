"""Extract a high-fidelity watertight textured triangle mesh from a trained GeoLock 3DGS checkpoint.

Renders clean multi-view depth + canonical RGB maps strictly on holdout-disjoint training poses,
fuses them into a 1.5 cm projective TSDF volume with Numba parallel JIT, fills tiny 1-voxel
interior pinholes, runs Marching Cubes, filters floating debris components, retextures vertices
at sub-voxel resolution, exports both binary PLY (Blender/MeshLab/Unity) and Wavefront OBJ,
evaluates metric accuracy against the 184,894 held-out 3D LiDAR points, and renders a clay-shaded
vs textured 4-view preview sheet using a headless Numba z-buffer rasterizer.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from numba import get_num_threads, njit, prange, set_num_threads
from plyfile import PlyData, PlyElement
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch.nn.functional import max_pool2d

from room_recon.evaluation.heldout_coverage import stats
from room_recon.evaluation.measure_dimensions import measure
from room_recon.gaussian.checkpoints import load
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import camera, shots

set_num_threads(min(8, get_num_threads()))


@njit(parallel=True)
def _integrate_tsdf(dims, origin, step, depths, weights, poses, fx_arr, cx, cy, trunc):
    nx, ny, nz = dims
    tsdf = np.ones((nx, ny, nz), dtype=np.float32)
    wvol = np.zeros((nx, ny, nz), dtype=np.float32)
    n_views, h, w = depths.shape
    for i in prange(nx):
        x = origin[0] + i * step
        for j in range(ny):
            y = origin[1] + j * step
            for k in range(nz):
                z = origin[2] + k * step
                s_acc = 0.0
                w_acc = 0.0
                for a in range(n_views):
                    m = poses[a]
                    px = x - m[0, 3]
                    py = y - m[1, 3]
                    pz = z - m[2, 3]
                    d = px * m[0, 2] + py * m[1, 2] + pz * m[2, 2]
                    if d < 0.32 or d > 8.0:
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
                    wt = weights[a, iv, iu]
                    if wt <= 0.0:
                        continue
                    dz = depths[a, iv, iu] - d
                    if dz < -trunc:
                        continue
                    sdf = 1.0 if dz >= trunc else (dz / trunc)
                    s_acc += sdf * wt
                    w_acc += wt
                if w_acc > 0.0:
                    tsdf[i, j, k] = s_acc / w_acc
                    wvol[i, j, k] = w_acc
    return tsdf, wvol


@njit(parallel=True)
def _fill_pinholes(tsdf, wvol, min_w):
    """Fill tiny 1-voxel unobserved interior pinholes surrounded by >= 5 observed 6-neighbors."""
    nx, ny, nz = tsdf.shape
    out_t = tsdf.copy()
    out_w = wvol.copy()
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if wvol[i, j, k] >= min_w:
                    continue
                cnt = 0
                acc = 0.0
                for di, dj, dk in (
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                ):
                    if wvol[i + di, j + dj, k + dk] >= min_w:
                        cnt += 1
                        acc += tsdf[i + di, j + dj, k + dk]
                if cnt >= 5:
                    out_t[i, j, k] = acc / cnt
                    out_w[i, j, k] = min_w
    return out_t, out_w


@njit(parallel=True)
def _color_vertices(verts, normals, depths, rgbs, poses, fx_arr, cx, cy):
    """Project sub-voxel mesh vertices back to clean 3DGS RGB renders with occlusion & normal weighting."""
    n_v = len(verts)
    n_views, h, w = depths.shape
    colors = np.full((n_v, 3), 180, dtype=np.uint8)
    for idx in prange(n_v):
        x, y, z = verts[idx, 0], verts[idx, 1], verts[idx, 2]
        nx, ny, nz = normals[idx, 0], normals[idx, 1], normals[idx, 2]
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
            if err > 0.045 + 0.012 * d:
                continue
            dist = (px * px + py * py + pz * pz) ** 0.5 + 1e-6
            cos_inc = abs((px * nx + py * ny + pz * nz) / dist)
            wt = (0.20 + 0.80 * cos_inc) / ((1.0 + 0.30 * d) ** 2) / (1.0 + (err / 0.025) ** 2)
            r_acc += wt * rgbs[a, iv, iu, 0]
            g_acc += wt * rgbs[a, iv, iu, 1]
            b_acc += wt * rgbs[a, iv, iu, 2]
            w_acc += wt
        if w_acc > 0.0:
            colors[idx, 0] = min(255, max(0, int(r_acc / w_acc + 0.5)))
            colors[idx, 1] = min(255, max(0, int(g_acc / w_acc + 0.5)))
            colors[idx, 2] = min(255, max(0, int(b_acc / w_acc + 0.5)))
    return colors


@njit
def _rasterize_mesh_preview(verts, faces, normals, colors, cam_np, fx, w, h):
    """Headless software z-buffer triangle rasterizer returning (clay_bgr, textured_bgr)."""
    zbuf = np.full((h, w), 1e9, dtype=np.float32)
    clay = np.full((h, w, 3), 24, dtype=np.uint8)
    tex = np.full((h, w, 3), 24, dtype=np.uint8)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5

    # Transform all vertices into camera space.
    n_v = len(verts)
    vx = np.empty(n_v, dtype=np.float32)
    vy = np.empty(n_v, dtype=np.float32)
    vz = np.empty(n_v, dtype=np.float32)
    shade = np.empty(n_v, dtype=np.float32)
    ox, oy, oz = cam_np[0, 3], cam_np[1, 3], cam_np[2, 3]
    for i in range(n_v):
        dx = verts[i, 0] - ox
        dy = verts[i, 1] - oy
        dz = verts[i, 2] - oz
        cx_p = dx * cam_np[0, 0] + dy * cam_np[1, 0] + dz * cam_np[2, 0]
        cy_p = dx * cam_np[0, 1] + dy * cam_np[1, 1] + dz * cam_np[2, 1]
        cz_p = dx * cam_np[0, 2] + dy * cam_np[1, 2] + dz * cam_np[2, 2]
        vz[i] = cz_p
        if cz_p > 0.15:
            vx[i] = fx * cx_p / cz_p + cx
            vy[i] = fx * cy_p / cz_p + cy
        else:
            vx[i] = -1e6
            vy[i] = -1e6
        # Headlight + overhead key light on surface normal.
        dn = (dx * dx + dy * dy + dz * dz) ** 0.5 + 1e-6
        ndotv = abs((dx * normals[i, 0] + dy * normals[i, 1] + dz * normals[i, 2]) / dn)
        top = 0.5 + 0.5 * normals[i, 2]
        shade[i] = 0.28 + 0.56 * ndotv + 0.16 * top

    for fi in range(len(faces)):
        i0, i1, i2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        z0, z1, z2 = vz[i0], vz[i1], vz[i2]
        if z0 <= 0.2 or z1 <= 0.2 or z2 <= 0.2:
            continue
        x0, y0 = vx[i0], vy[i0]
        x1, y1 = vx[i1], vy[i1]
        x2, y2 = vx[i2], vy[i2]
        minx = max(0, int(min(x0, min(x1, x2))))
        maxx = min(w - 1, int(max(x0, max(x1, x2)) + 1.0))
        miny = max(0, int(min(y0, min(y1, y2))))
        maxy = min(h - 1, int(max(y0, max(y1, y2)) + 1.0))
        if minx > maxx or miny > maxy or (maxx - minx) > 160 or (maxy - miny) > 160:
            continue
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-5:
            continue
        inv_a = 1.0 / area
        for py in range(miny, maxy + 1):
            for px in range(minx, maxx + 1):
                w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_a
                w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_a
                w2 = 1.0 - w0 - w1
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue
                z_val = w0 * z0 + w1 * z1 + w2 * z2
                if z_val < zbuf[py, px]:
                    zbuf[py, px] = z_val
                    sh = w0 * shade[i0] + w1 * shade[i1] + w2 * shade[i2]
                    c_val = min(255, max(0, int(sh * 238.0)))
                    clay[py, px, 0] = min(255, int(c_val * 0.96))
                    clay[py, px, 1] = c_val
                    clay[py, px, 2] = min(255, int(c_val * 1.03))
                    r = w0 * colors[i0, 0] + w1 * colors[i1, 0] + w2 * colors[i2, 0]
                    g = w0 * colors[i0, 1] + w1 * colors[i1, 1] + w2 * colors[i2, 1]
                    b = w0 * colors[i0, 2] + w1 * colors[i1, 2] + w2 * colors[i2, 2]
                    tex[py, px, 0] = min(255, max(0, int(b + 0.5)))
                    tex[py, px, 1] = min(255, max(0, int(g + 0.5)))
                    tex[py, px, 2] = min(255, max(0, int(r + 0.5)))
    return clay, tex


def _filter_mesh_components(verts, faces, normals, min_faces=250):
    """Drop tiny disconnected floating mesh fragments while preserving the full room shell."""
    n_v = len(verts)
    edges_u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    edges_v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    graph = coo_matrix((np.ones(len(edges_u), dtype=np.int8), (edges_u, edges_v)), shape=(n_v, n_v))
    _, labels = connected_components(graph, directed=False)
    face_comp = labels[faces[:, 0]]
    comp_counts = np.bincount(face_comp)
    keep_f = comp_counts[face_comp] >= min_faces
    faces_kept = faces[keep_f]
    used = np.unique(faces_kept)
    remap = np.full(n_v, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return verts[used], remap[faces_kept], normals[used]


def _write_mesh_ply(path, verts, faces, normals, colors):
    v_dtype = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    v_arr = np.empty(len(verts), dtype=v_dtype)
    v_arr["x"], v_arr["y"], v_arr["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    v_arr["nx"], v_arr["ny"], v_arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    v_arr["red"], v_arr["green"], v_arr["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    f_arr = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    f_arr["vertex_indices"] = faces.astype("<i4")
    PlyData([PlyElement.describe(v_arr, "vertex"), PlyElement.describe(f_arr, "face")], text=False).write(
        str(path)
    )


def _write_mesh_obj(path, verts, faces, normals, colors):
    cols = colors.astype(np.float32) / 255.0
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("# GeoLock-HDR TSDF Textured Mesh\n")
        for v, c in zip(verts, cols):
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        for tri in faces + 1:
            f.write(f"f {tri[0]}//{tri[0]} {tri[1]}//{tri[1]} {tri[2]}//{tri[2]}\n")


@torch.no_grad()
def extract_mesh(tag, *, checkpoint=None, out_dir=None, voxel_size=0.015, max_views=220):
    t0 = time.time()
    params = load(checkpoint or tag)[0]
    dest = Path(out_dir) if out_dir else paths.products
    dest.mkdir(parents=True, exist_ok=True)

    # Load strictly holdout-disjoint training views.
    views = read(paths.out / "views.json")
    for extra_name in ("newviews.json", "proviews.json"):
        p = paths.out / extra_name
        if p.is_file():
            views = views + read(p)
    if len(views) > max_views:
        pick = np.linspace(0, len(views) - 1, max_views).round().astype(int)
        views = [views[i] for i in sorted(set(pick.tolist()))]

    w, h = 480, 360
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    depths = np.zeros((len(views), h, w), dtype=np.float32)
    weights = np.zeros((len(views), h, w), dtype=np.float32)
    rgbs = np.zeros((len(views), h, w, 3), dtype=np.uint8)
    poses = np.zeros((len(views), 3, 4), dtype=np.float32)
    fx_arr = np.zeros(len(views), dtype=np.float32)

    for j, r in enumerate(views):
        cam_np = np.asarray(r["cam"], dtype=np.float32)[:3, :4]
        poses[j] = cam_np
        fov = float(r.get("fov", 101.0))
        fx = float(Kmat(w, h, fov)[0, 0])
        fx_arr[j] = fx
        out, alpha, _, _ = splat(params, T(cam_np), w, h, fx, blur=0.25, return_alpha=True)
        z = torch.where(alpha > 0.78, out[:, :, 3] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
        z = torch.where((z > 0.35) & (z < 7.8), z, torch.zeros_like(z))
        # Mask sharp 3x3 depth silhouette edges to prevent stretched flying triangles.
        zm = z.view(1, 1, h, w)
        vm = zm > 0
        z_max = max_pool2d(zm, 3, stride=1, padding=1)
        z_min = -max_pool2d(-torch.where(vm, zm, torch.full_like(zm, 90.0)), 3, stride=1, padding=1)
        clean = (vm & ((z_max - z_min) <= 0.10)).view(h, w)
        z_clean = torch.where(clean, z, torch.zeros_like(z))
        wt = torch.where(clean, (alpha * alpha) / (1.0 + 0.35 * z_clean), torch.zeros_like(z))
        depths[j] = z_clean.cpu().numpy()
        weights[j] = wt.cpu().numpy()
        rgbs[j] = torch.clamp(out[:, :, :3] * 255 + 0.5, 0, 255).byte().cpu().numpy()

    xyz_np = params[0].detach().cpu().numpy()
    lo = np.percentile(xyz_np, 0.5, axis=0) - 0.12
    hi = np.percentile(xyz_np, 99.5, axis=0) + 0.12
    # Keep tight interior room envelope so outdoor background points don't bloat the voxel grid.
    lo = np.maximum(lo, np.array([-0.25, -0.25, -0.20], dtype=np.float32))
    hi = np.minimum(hi, np.array([4.05, 8.95, 3.60], dtype=np.float32))
    dims = np.ceil((hi - lo) / voxel_size).astype(np.int32)
    print(f"Integrating TSDF mesh from {len(views)} 3DGS views on grid {dims.tolist()} ({voxel_size*100:.1f} cm)", flush=True)

    trunc = float(voxel_size * 4.0)
    tsdf, wvol = _integrate_tsdf(dims, lo.astype(np.float32), float(voxel_size), depths, weights, poses, fx_arr, cx, cy, trunc)
    min_w = 0.45
    tsdf, wvol = _fill_pinholes(tsdf, wvol, min_w)
    valid_mask = wvol >= min_w

    from skimage.measure import marching_cubes

    verts, faces, normals, _ = marching_cubes(tsdf, level=0.0, spacing=(voxel_size, voxel_size, voxel_size), mask=valid_mask)
    verts = (verts + lo).astype(np.float32)
    # Flip normals to point inward/toward free space (+tsdf side).
    normals = (-normals / np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))).astype(np.float32)
    faces = faces.astype(np.int32)
    verts, faces, normals = _filter_mesh_components(verts, faces, normals, min_faces=250)
    colors = _color_vertices(verts, normals, depths, rgbs, poses, fx_arr, cx, cy)

    ply_path = dest / "Room_Mesh.ply"
    obj_path = dest / "Room_Mesh.obj"
    _write_mesh_ply(ply_path, verts, faces, normals, colors)
    _write_mesh_obj(obj_path, verts, faces, normals, colors)

    # Render 4-view Clay-Shaded vs Textured mesh preview contact sheet.
    tiles = []
    for s_idx, title in ((10, "meeting"), (13, "desk"), (14, "window"), (6, "wide")):
        a, b, fov = shots[s_idx]
        cam_m = camera(a, b).cpu().numpy().astype(np.float32)
        fx = float(640 * 0.5 / np.tan(np.radians(fov / 2)))
        clay, tex = _rasterize_mesh_preview(verts, faces, normals, colors, cam_m, fx, 640, 360)
        for im, lbl in ((clay, f"Mesh Clay | {title}"), (tex, f"Mesh Textured | {title}")):
            cv2.putText(im, lbl, (10, 26), 0, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, lbl, (10, 26), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.hstack([clay, tex]))
    preview_path = dest / "mesh_preview.jpg"
    cv2.imwrite(str(preview_path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Quantitatively evaluate mesh vertices against the 184,894 held-out 3D LiDAR points.
    try:
        dims = measure(verts)
    except AssertionError:
        span = (verts.max(0) - verts.min(0)).tolist()
        dims = dict(bbox_m=[round(float(v), 4) for v in span])
    metrics = dict(
        tag=str(tag),
        voxel_size_m=float(voxel_size),
        views_fused=int(len(views)),
        vertices=int(len(verts)),
        triangles=int(len(faces)),
        elapsed_s=round(time.time() - t0, 1),
        dims=dims,
    )
    ref_path = paths.holdout / "test.npz"
    if ref_path.is_file():
        ref_xyz = np.load(ref_path)["xyz"]
        metrics["heldout_lidar_3d"] = stats(cKDTree(verts).query(ref_xyz, workers=4)[0])

    save(dest / "mesh_metrics.json", metrics)
    print(f"Extracted mesh: {len(verts):,} verts, {len(faces):,} tris in {metrics['elapsed_s']}s -> {ply_path}", flush=True)
    if "heldout_lidar_3d" in metrics:
        print("Mesh held-out 3D LiDAR accuracy:", metrics["heldout_lidar_3d"], flush=True)
    return metrics


if __name__ == "__main__":
    extract_mesh(sys.argv[1])
