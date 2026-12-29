"""Generate additional holdout-disjoint multi-angle training views from verified operator-free lenses.

Uses only timestamps outside held() with >0.25 s separation from every held-out dev/test timestamp.
Extracts three complementary perspective sweeps directly from the 2560x2560 raw X5 fisheyes:
  1. Upward / ceiling & upper-wall views (down=-20 deg, fov=88 deg)
  2. Oblique grazing-angle wall/window views (yaw=+/-26 deg, down=+4 deg, fov=88 deg)
  3. Additional low / under-desk oblique views from verified low-view lenses (down=+24 deg, fov=84 deg)
"""

import cv2
import numpy as np

from room_recon.feedforward.split_views import virtual
from room_recon.hd_geometry.prepare_scan_support import held
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import central, global_shutter
from room_recon.sensor.decode_capture import read, save
from room_recon.sensor.register_camera_poses import roompose

MAIN = 105440


def _pick_spaced(items, limit):
    if len(items) <= limit:
        return items
    idx = np.linspace(0, len(items) - 1, limit).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]


def build_pro_views():
    held_set = held()
    held_times = np.array([central(MAIN, h) for h in sorted(held_set)], dtype=np.float64)

    def is_clean(index):
        if index in held_set:
            return False
        t = central(MAIN, index)
        return bool(np.min(np.abs(held_times - t)) > 0.25)

    base = read(paths.out / "views.json")
    extra_path = paths.out / "newviews.json"
    extra = read(extra_path) if extra_path.is_file() else []

    # Deduplicate verified operator-free (index, lens) pairs from views.json and opposite-lens newviews.
    clean_lenses = {}
    for r in base:
        key = (int(r["index"]), int(r["lens"]))
        if is_clean(key[0]) and float(r["gyro"]) < 0.72:
            clean_lenses.setdefault(key, r)
    for r in extra:
        if float(r.get("fov", 101)) >= 95:
            key = (int(r["index"]), int(r["lens"]))
            if is_clean(key[0]) and float(r["gyro"]) < 0.72:
                clean_lenses.setdefault(key, r)

    ordered = [clean_lenses[k] for k in sorted(clean_lenses)]
    low_sources = {}
    for r in extra:
        if float(r.get("fov", 101)) < 85:
            key = (int(r["index"]), int(r["lens"]))
            if is_clean(key[0]) and float(r["gyro"]) < 0.80:
                low_sources.setdefault(key, r)
    low_ordered = [low_sources[k] for k in sorted(low_sources)]

    specs = []
    # 1. Ceiling and upper-wall sweep (never sees camera operator).
    for r in _pick_spaced(ordered, 36):
        specs.append((r, 0.0, -20.0, 88.0, 1.0))
    # 2. Oblique grazing-angle sweep (+/-26 deg yaw) with conservative bottom trim.
    for r in _pick_spaced(ordered, 24):
        specs.append((r, -26.0, 4.0, 88.0, 0.88))
        specs.append((r, 26.0, 4.0, 88.0, 0.88))
    # 3. Low / under-desk oblique sweep from verified operator-free low lenses.
    for idx_l, r in enumerate(_pick_spaced(low_ordered, 32)):
        yaw = -18.0 if (idx_l % 2 == 0) else 18.0
        specs.append((r, yaw, 24.0, 84.0, 0.94))

    dest = paths.out / "pro_views"
    dest.mkdir(exist_ok=True)
    rows = []
    for j, (r, yaw, down, fov, bottom_cut) in enumerate(specs):
        i = int(r["index"])
        k = int(r["lens"])
        assert is_clean(i), f"Holdout leakage blocked on frame {i}"
        V = virtual(MAIN, i, k, yaw, down)
        im = global_shutter(MAIN, i, k, 1120, 840, fov, V)
        cam = roompose(i, k, V)
        cv2.imwrite(str(dest / f"{j:03d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 96])
        rows.append(
            dict(
                index=i,
                lens=k,
                cam=cam,
                gyro=float(r["gyro"]),
                fov=float(fov),
                bottom_cut=float(bottom_cut),
                key=f"pro/{j:03d}",
            )
        )
        if j % 30 == 0:
            print("pro_views", j, len(specs), flush=True)

    assert not held_set.intersection(r["index"] for r in rows)
    save(paths.out / "proviews.json", rows)
    print(
        f"Built {len(rows)} holdout-disjoint pro views from {len(ordered)} clean lenses "
        f"(min gap > 0.25s verified).",
        flush=True,
    )


if __name__ == "__main__":
    build_pro_views()
