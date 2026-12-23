"""Supplementary same-room recording. Fix selection from camera data only."""

import cv2
import numpy as np

from room_recon.feedforward.split_views import make, sheet, virtual
from room_recon.sensor.camera_geometry import frames, global_shutter
from room_recon.sensor.decode_capture import CACHE, save


def choose_views(id):
    plan = []
    # Use one low-motion frame near each of 32 times, with no repeated timestamps.
    pool = frames(id)
    used = set()
    for j, t in enumerate(np.linspace(2.0, pool[-1, 1] - 0.8, 32)):
        cost = pool[:, 2] + 0.12 * (pool[:, 1] - t) ** 2
        candidates = [
            int(q)
            for q in cost.argsort()
            if q not in used and all(abs(pool[q, 1] - pool[n, 1]) > 0.4 for n in used)
        ]
        i = candidates[0]
        used.add(i)
        # Every four frames include one lower perspective, balanced across roles.
        tilt = 18 if j in (1, 6, 8, 15, 17, 20, 26, 31) else 4
        role = "test" if j % 4 == 2 else ("dev" if j % 8 == 7 else "support")
        scores = []
        for k in (0, 1):
            V = virtual(id, i, k, 0, tilt)
            im = global_shutter(id, i, k, 360, 270, 101, V)
            e = cv2.Canny(cv2.GaussianBlur(im, (3, 3), 1), 30, 80)
            # Prefer distributed texture over a blank wall or an isolated near object
            s = cv2.resize(e[12:-42, 12:-12], (6, 4), interpolation=cv2.INTER_AREA)
            scores.append(float(np.sqrt(s).mean()))
        plan.append((i, int(np.argmax(scores)), 0, tilt, role))
    return plan


if __name__ == "__main__":
    dst = CACHE / "replica"
    id = 104938
    plan = choose_views(id)
    print(plan)
    make(dst, plan, id)
    sheet(dst)
    save(dst / "selection.json", plan)
