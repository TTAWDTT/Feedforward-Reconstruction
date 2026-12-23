"""Reserve disjoint development and test times outside the RGB capture windows."""

from room_recon.sensor.camera_geometry import frames
from room_recon.sensor.decode_capture import CACHE, read

MAIN = 105440


def plan():
    pts = frames(MAIN)[:, 1]
    reserved = set(r["i"] for r in read(CACHE / "pool/views.json"))
    extras = set(r["i"] for key in ("front", "rear") for r in read(CACHE / key / "views.json"))
    eligible = [
        i
        for i in range(1, len(pts) - 1)
        if i not in extras and min(abs(pts[i] - pts[j]) for j in reserved) > 0.45
    ]
    assert len(eligible) == 44
    return eligible[::3], [i for i in eligible if i not in eligible[::3]]
