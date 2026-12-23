"""Reader for the three 20261205 X5 + MID360 captures (project-specific).
Trailer conventions: Schabo/orbis-reframe docs/formats/insta360-x5.md,
AdrianEddy/telemetry-parser src/insta360. Never transcode the source INSV.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

from room_recon.runtime import paths

ROOT = Path(paths.raw)
CACHE = Path(paths.cache)


def raw(id):
    return ROOT / f"20261205_{id}_multi"


def data(id):
    d = CACHE / str(id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def insv(id):
    return next((raw(id) / "camera").glob("*.insv"))


def encode(obj):
    return obj.tolist() if hasattr(obj, "tolist") else str(obj)


def save(path, obj):
    Path(path).write_text(json.dumps(obj, default=encode, indent=2, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(path):
    with path.open("rb") as f:
        f.seek(-78, 2)
        foot = f.read()
        assert foot[-32:] == b"8db42d694ccc418790edff439fe026bf"
        n = struct.unpack_from("<I", foot, 2)[0]
        size = struct.unpack_from("<I", foot, 38)[0]
        f.seek(-size, 2)
        s = f.read()
    assert n % 10 == 0
    index = struct.iter_unpack("<BBII", s[-78 - n : -78])
    return {t: s[p : p + m] for t, fmt, m, p in index if m and t}


def proto(b):
    i = 0
    out = {}

    def var():
        nonlocal i
        a = 0
        for j in range(10):
            q = b[i]
            i += 1
            a |= (q & 127) << (7 * j)
            if not q & 128:
                return a
        raise ValueError("Invalid protobuf varint")

    while i < len(b):
        k = var()
        t = k & 7
        if t == 0:
            v = var()
        elif t == 2:
            n = var()
            v = b[i : i + n]
            i += n
        elif t == 1:
            v = struct.unpack_from("<d", b, i)[0]
            i += 8
        elif t == 5:
            v = struct.unpack_from("<f", b, i)[0]
            i += 4
        else:
            raise ValueError(k)
        out[k >> 3] = v
    return out


def test_wire():
    assert proto(bytes([8, 150, 1, 18, 2, 97, 98])) == {1: 150, 2: b"ab"}
    assert struct.calcsize("<BBII") == 10
    assert np.dtype([("ts", "<u8"), ("values", "<u2", (6,))]).itemsize == 20


def camera(id):
    d = data(id)
    r = records(insv(id))
    m = proto(r[1])
    assert m[62] == 1 and m[80] == 1
    ranges = proto(m[65])
    n = np.frombuffer(r[3], dtype=[("t", "<u8"), ("v", "<u2", (6,))])
    t = (n["t"].astype("i8") - m[24]) * 1e-6 - m[28] * 1e-3
    v = n["v"].astype(float) / 32768 - 1
    cam = np.column_stack([t, v[:, 3:] * np.deg2rad(ranges[2]), v[:, :3] * ranges[1]])
    assert np.all(np.diff(t) > 0)
    exp = np.frombuffer(r[4], dtype=[("t", "<u8"), ("s", "<f8")])
    ex = np.c_[(exp["t"].astype("i8") - m[24]) * 1e-6, exp["s"]]
    np.save(d / "camera.npy", cam)
    np.save(d / "exposure.npy", ex)
    pars = np.array(m[111].decode().split("_")[1:-1], float).reshape(2, 27)
    meta = dict(
        planes=pars,
        rs_ms=m[25],
        t0_us=m[24],
        gyro_latency_ms=m[28],
        nimu=len(t),
        nexp=len(ex),
        crop=proto(m[27]),
        anchor_ns=int((raw(id) / "camera/first_frame_ros_ns.txt").read_text()),
        video=insv(id).name,
    )
    save(d / "camera.json", meta)
    print(
        id,
        "camera",
        cam.shape,
        cam[[0, -1], 0],
        ex[[0, -1]],
        "mean |a|",
        np.linalg.norm(cam[:, 4:], axis=1).mean(),
    )


def bag(id):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    types = get_typestore(Stores.ROS1_NOETIC)
    d = data(id)
    anchor = read(d / "camera.json")["anchor_ns"]
    imu = []
    frames = []
    count = 0
    dtype = np.dtype(
        [("xyz", "<f4", (3,)), ("intensity", "<f4"), ("tag", "u1"), ("line", "u1"), ("time", "<f8")]
    )
    assert dtype.itemsize == 26
    with (d / "laser.bin").open("wb") as out:
        for p in sorted((raw(id) / "lidar/bag").glob("*.bag")):
            with Reader(p) as reader:
                for conn, ts, b in reader.messages():
                    msg = types.deserialize_ros1(b, conn.msgtype)
                    stamp = msg.header.stamp
                    sec = (stamp.sec * 10**9 + stamp.nanosec - anchor) * 1e-9
                    if conn.topic == "/livox/imu":
                        w = msg.angular_velocity
                        a = msg.linear_acceleration
                        imu.append([sec, w.x, w.y, w.z, a.x, a.y, a.z])
                    elif conn.topic == "/livox/lidar":
                        assert msg.point_step == 26 and not msg.is_bigendian
                        assert [(f.name, f.offset) for f in msg.fields] == [
                            ("x", 0),
                            ("y", 4),
                            ("z", 8),
                            ("intensity", 12),
                            ("tag", 16),
                            ("line", 17),
                            ("timestamp", 18),
                        ]
                        pt = np.frombuffer(msg.data, dtype=dtype)
                        tm = (pt["time"] - float(anchor)) * 1e-9
                        assert abs(tm[0] - sec) < 0.01
                        arr = np.column_stack([pt["xyz"], pt["intensity"], tm, pt["tag"], pt["line"]]).astype(
                            "<f4"
                        )
                        arr.tofile(out)
                        frames.append(
                            [msg.header.seq, sec, (ts - anchor) * 1e-9, count, len(pt), tm.min(), tm.max()]
                        )
                        count += len(pt)
    f = np.array(frames)
    imu = np.array(imu)
    assert np.all(np.diff(imu[:, 0]) > 0) and np.all(np.diff(f[:, 1]) > 0)
    np.save(d / "lidarimu.npy", imu)
    np.save(d / "scans.npy", f)
    print(id, "bag", len(imu), len(f), count, "timing", f[[0, -1]], "max spacing", np.diff(f[:, 1]).max())


def lidar(id):
    return np.memmap(data(id) / "laser.bin", dtype="<f4", mode="r").reshape(-1, 7)


if __name__ == "__main__":
    test_wire()
    for id in sys.argv[1:]:
        camera(id)
        bag(id)
