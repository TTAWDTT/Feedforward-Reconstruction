"""Additional perspective crops to investigate missing chair legs and floor."""

import shutil

from room_recon.feedforward.split_views import PLAN, make, sheet, verify_plan
from room_recon.sensor.decode_capture import CACHE, read, save

EXTRA_PLAN = [
    (12, 1, 3, 24, "support"),
    (14, 1, 6, 26, "support"),
    (15, 0, 0, 27, "test"),
    (18, 1, 0, 25, "support"),
    (22, 0, 0, 24, "test"),
    (24, 0, 4, 21, "support"),
    (26, 0, 0, 21, "dev"),
    (28, 1, 3, 20, "support"),
    (32, 1, -4, 21, "support"),
    (37, 1, 8, 23, "support"),
    (41, 0, 4, 23, "support"),
    (44, 0, 0, 22, "test"),
    (46, 1, -1, 20, "support"),
    (48, 1, 0, 19, "support"),
    (50, 0, 0, 22, "support"),
    (54, 0, -5, 23, "support"),
    (58, 0, 0, 19, "support"),
    (62, 0, 0, 20, "support"),
    (64, 0, 1, 23, "test"),
    (64, 1, 0, 23, "test"),
    (66, 0, -10, 23, "support"),
    (68, 0, 0, 23, "support"),
    (69, 1, -3, 21, "support"),
    (73, 0, 3, 24, "support"),
    (76, 0, 3, 25, "support"),
    (79, 1, 0, 24, "support"),
    (82, 1, 1, 24, "support"),
    (86, 1, 0, 21, "support"),
    (88, 1, 0, 18, "support"),
    (93, 1, 1, 21, "support"),
    (96, 0, 1, 18, "test"),
    (99, 1, -4, 18, "support"),
    (101, 1, 0, 18, "support"),
    (106, 1, 0, 18, "support"),
    (108, 0, 0, 20, "support"),
    (109, 0, 0, 20, "support"),
    (111, 1, 0, 19, "support"),
    (113, 1, 0, 21, "support"),
    (116, 0, 0, 19, "support"),
    (118, 1, 0, 19, "support"),
    (120, 1, 0, 15, "support"),
    (124, 1, 0, 25, "support"),
    (126, 1, 3, 23, "support"),
    (128, 0, 0, 20, "support"),
    (130, 1, 0, 23, "support"),
    (132, 1, -4, 24, "support"),
    (135, 1, 2, 20, "support"),
    (143, 1, 0, 22, "dev"),
    (0, 0, 0, 24, "support"),
    (6, 1, 0, 20, "support"),
]


def extend():
    verify_plan(PLAN + EXTRA_PLAN)
    ref = CACHE / "pool"
    orig = read(ref / "views.json")[: len(PLAN)]
    for q in read(CACHE / "pitch/views.json"):
        dest = "v%02d" % len(orig)
        for sub, ext in [("rgb", ".png"), ("ranges", ".npy")]:
            shutil.copyfile(CACHE / "pitch" / sub / (q["name"] + ext), ref / sub / (dest + ext))
        orig.append(dict(q, name=dest))
    save(ref / "views.json", orig)


if __name__ == "__main__":
    dst = CACHE / "pitch"
    make(dst, EXTRA_PLAN)
    sheet(dst)

    extend()
