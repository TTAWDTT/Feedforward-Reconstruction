import cv2
import numpy as np

from room_recon.feedforward.split_views import virtual
from room_recon.hd_geometry.prepare_scan_support import held
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import global_shutter
from room_recon.sensor.decode_capture import read, save
from room_recon.sensor.register_camera_poses import roompose


def candidates():
    v = read(paths.out / "views.json")
    seen = set((r["index"], r["lens"]) for r in v)
    avail = []
    for r in v:
        i = r["index"]
        k = 1 - r["lens"]
        if (i, k) in seen:
            continue
        seen.add((i, k))
        V = virtual(105440, i, k, 0, 0)
        g = roompose(i, k, V)
        a = global_shutter(105440, i, k, 180, 135, 101, V)
        cv2.putText(a, str(len(avail)), (3, 16), 0, 0.54, (0, 235, 255), 1, 16)
        avail.append((dict(index=i, lens=k, gyro=r["gyro"], cam=g, V=V), a))
    save(paths.out / "extra.json", [r for r, a in avail])
    b = [a for r, a in avail]
    while len(b) % 8:
        b.append(np.zeros_like(b[0]))
    cv2.imwrite(
        str(paths.out / "opposite.jpg"), np.vstack([np.hstack(b[i : i + 8]) for i in range(0, len(b), 8)])
    )


def generate():
    extra = read(paths.out / "extra.json")
    base = read(paths.out / "views.json")
    selected = [
        0,
        1,
        2,
        3,
        6,
        8,
        9,
        10,
        12,
        15,
        16,
        17,
        18,
        20,
        22,
        23,
        24,
        25,
        26,
        28,
        30,
        33,
        37,
        38,
        40,
        41,
        44,
        45,
        46,
        48,
        53,
        56,
        57,
        62,
        65,
        67,
        70,
        72,
        75,
        76,
        79,
        82,
        83,
        84,
        85,
        88,
        93,
    ]
    dest = paths.out / "extras"
    dest.mkdir(exist_ok=True)
    new = []
    for j in selected:
        r = extra[j]
        new.append((r, np.asarray(r["V"]), 101))
    for j in [
        10,
        11,
        12,
        21,
        22,
        24,
        25,
        30,
        41,
        44,
        45,
        48,
        49,
        50,
        57,
        71,
        87,
        88,
        90,
        93,
        97,
        99,
        100,
        101,
        104,
        109,
        130,
        133,
        134,
        135,
        136,
        137,
        138,
        139,
        140,
        62,
        80,
        81,
        82,
        83,
        84,
        85,
    ]:
        r = base[j]
        new.append((r, virtual(105440, r["index"], r["lens"], 0, 20), 79))
    thumbs = []
    rows = []
    for j, (r, V, f) in enumerate(new):
        i = r["index"]
        k = r["lens"]
        im = global_shutter(105440, i, k, 1120, 840, f, V)
        cam = roompose(i, k, V)
        rows.append(dict(index=i, lens=k, cam=cam, gyro=r["gyro"], fov=f, key="extra/%03d" % j))
        cv2.imwrite(str(dest / ("%03d.jpg" % j)), im, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if f == 79:
            a = cv2.resize(im, (180, 135))
            cv2.putText(a, str(j), (3, 16), 0, 0.54, (0, 235, 255), 1, 16)
            thumbs.append(a)
    assert not held().intersection(r["index"] for r in rows)
    cv2.imwrite(
        str(paths.out / "low.jpg"),
        np.vstack([np.hstack(thumbs[i : i + 7]) for i in range(0, len(thumbs), 7)]),
    )
    save(paths.out / "newviews.json", rows)
    print("new views", len(rows))


if __name__ == "__main__":
    candidates()
    generate()
