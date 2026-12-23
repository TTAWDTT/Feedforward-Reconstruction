"""Optional showcase only. Use the scan trajectory and additional real X5 viewpoints.
No model selection, test measurement or global scale claim is made with these images.
"""

import sys

import numpy as np

from room_recon.feedforward.split_views import make, sheet
from room_recon.sensor.decode_capture import CACHE, read, save
from room_recon.sensor.register_camera_poses import roompose

# Downward and off-axis directions to see under the table and behind the shelving.
SHOTS = {
    "rear": [
        (35, 1, 15, 12),
        (36, 1, 5, 13),
        (37, 1, 0, 23),
        (38, 0, -5, 18),
        (39, 1, 4, 23),
        (40, 0, 0, 29),
        (41, 0, 4, 33),
        (42, 1, 0, 26),
        (43, 1, 0, 25),
        (44, 0, -3, 33),
        (45, 0, 0, 25),
        (46, 1, 2, 24),
        (47, 1, 0, 30),
        (48, 0, 0, 31),
        (49, 0, -5, 25),
        (50, 0, -5, 35),
        (51, 0, 0, 24),
        (53, 0, -4, 30),
        (54, 0, 0, 23),
        (55, 0, 3, 24),
        (56, 1, 2, 27),
        (57, 0, 0, 32),
        (58, 0, 2, 28),
        (59, 1, 0, 19),
        (60, 1, 0, 27),
        (61, 1, -5, 23),
        (62, 0, 4, 27),
        (63, 0, 0, 29),
        (64, 0, 0, 20),
        (65, 0, 0, 15),
        (66, 1, 0, 16),
        (67, 1, 0, 15),
    ],
    "front": [
        (10, 0, 0, 24),
        (14, 1, 0, 24),
        (17, 0, 0, 28),
        (21, 0, 0, 33),
        (23, 0, 0, 35),
        (25, 0, 0, 37),
        (28, 1, 0, 29),
        (32, 1, 0, 29),
        (65, 0, 0, 29),
        (68, 0, 0, 32),
        (77, 1, 0, 34),
        (80, 1, 0, 32),
        (87, 1, 0, 24),
        (91, 1, 0, 16),
        (94, 0, 0, 18),
        (96, 0, 0, 22),
        (97, 0, 0, 18),
        (99, 0, 0, 26),
        (101, 0, 3, 23),
        (103, 1, 0, 25),
        (105, 1, 0, 29),
        (107, 1, 0, 25),
        (110, 1, 0, 26),
        (113, 1, 0, 19),
        (115, 1, 0, 25),
        (117, 1, 0, 26),
        (119, 1, 0, 22),
        (120, 1, 0, 21),
        (122, 1, 0, 20),
        (126, 1, 0, 28),
        (132, 1, 0, 28),
        (135, 1, 0, 29),
    ],
}


def generate(name):
    dst = CACHE / name
    make(dst, [tuple(r) + ("support",) for r in SHOTS[name]])
    vals = read(dst / "views.json")
    save(dst / "survey.json", {r["name"]: roompose(r["i"], r["stream"], np.array(r["V"])) for r in vals})
    sheet(dst)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        generate(n)
