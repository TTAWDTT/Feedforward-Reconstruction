"""Build native 1600x1200 rectilinear views directly from 2560x2560 raw Insta360 X5 fisheyes.

Recovers the exact virtual camera rotation V for every view in views.json, newviews.json,
and proviews.json by inverting register_camera_poses.roompose:
    cam[:3, :3] = A @ Rw @ R[k].T @ V  ==>  V = R[k] @ Rw.T @ A.T @ cam[:3, :3]
"""

import sys

import cv2
import numpy as np

from room_recon.hd_geometry.prepare_scan_support import img
from room_recon.runtime import paths
from room_recon.sensor.build_scan_reference import MAIN, axes
from room_recon.sensor.camera_geometry import central, global_shutter
from room_recon.sensor.decode_capture import read, save
from room_recon.sensor.fit_extrinsics import calibration
from room_recon.sensor.lidar_odometry import tr


def _collect_all_views():
    rows = read(paths.out / "views.json")
    for extra_name in ("newviews.json", "proviews.json"):
        p = paths.out / extra_name
        if p.is_file():
            rows = rows + read(p)
    return rows


def recover_virtual_rotation(cam, i, k, *, A, R, dt, traj_fn, seq_id=MAIN):
    """Recover exact virtual rotation matrix V from a saved room-frame camera pose."""
    Rw, _ = traj_fn(central(seq_id, i) + dt)
    V = R[k] @ Rw.T @ A.T @ np.asarray(cam, dtype=np.float64)[:3, :3]
    return V


def build_highres_views(w=1600, h=1200, seq_id=MAIN, quality=96):
    """Extract native high-resolution rectilinear images for all training views."""
    rows = _collect_all_views()
    dest = paths.out / f"hr_{w}"
    manifest_path = dest / "manifest.json"
    if manifest_path.is_file():
        existing = read(manifest_path)
        if (
            isinstance(existing, dict)
            and len(existing) == len(rows)
            and all(
                r["key"] in existing
                and int(existing[r["key"]].get("width", 0)) == int(w)
                and int(existing[r["key"]].get("height", 0)) == int(h)
                and (dest / existing[r["key"]]["file"]).is_file()
                for r in rows
            )
        ):
            print(
                f"Reusing existing {dest.name}/manifest.json ({len(existing)} views at {w}x{h}).",
                flush=True,
            )
            return existing

    dest.mkdir(parents=True, exist_ok=True)
    A, _ = axes()
    R, _, dt = calibration()
    traj_fn = tr(seq_id)

    manifest = {}
    for j, r in enumerate(rows):
        i = int(r["index"])
        k = int(r["lens"])
        fov = float(r.get("fov", 101.0))
        V = recover_virtual_rotation(r["cam"], i, k, A=A, R=R, dt=dt, traj_fn=traj_fn, seq_id=seq_id)
        assert np.allclose(V.T @ V, np.eye(3), atol=1e-4), f"Non-orthogonal recovered V for view {j}: {r['key']}"
        im = global_shutter(seq_id, i, k, w, h, fov, V)

        if j == 0:
            ref = img(r["key"])
            assert ref is not None, f"Missing reference view for sanity check: {r['key']}"
            down = cv2.resize(im, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
            mean_diff = float(np.abs(down.astype(np.float32) - ref.astype(np.float32)).mean())
            print(
                f"highres_views geometry sanity check on view 0 ({r['key']}): mean pixel diff = {mean_diff:.3f}",
                flush=True,
            )
            assert mean_diff < 5.0, (
                f"Recovered V geometry mismatch on view 0 ({r['key']}): mean diff {mean_diff:.3f} >= 5.0"
            )

        fname = f"{j:04d}.jpg"
        ok = cv2.imwrite(str(dest / fname), im, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        assert ok, f"Failed writing {dest / fname}"
        manifest[r["key"]] = dict(
            file=fname,
            width=int(w),
            height=int(h),
            index=i,
            lens=k,
            fov=fov,
        )
        if j % 50 == 0 or j + 1 == len(rows):
            print(f"highres_views ({w}x{h}): {j + 1}/{len(rows)}", flush=True)

    save(manifest_path, manifest)
    print(f"Saved {len(manifest)} native {w}x{h} views to {dest}", flush=True)
    return manifest


if __name__ == "__main__":
    width = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
    height = int(sys.argv[2]) if len(sys.argv) > 2 else (width * 3 // 4)
    build_highres_views(width, height)
