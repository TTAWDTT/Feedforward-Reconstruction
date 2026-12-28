import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from room_recon.gaussian.checkpoints import load
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import read, save
from room_recon.visualization.camera_paths import shots

DEGREE_FOR_BANDS = {3: 1, 8: 2, 15: 3}


def export(tag):
    pars = load(tag)[0]
    assert len(pars) == 6
    x, logs, q, op, rgb, sh = [p.cpu().numpy() for p in pars]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    alpha = 0.995 / (1 + np.exp(-op))
    keep = alpha > 0.012
    x, logs, q, alpha, rgb, sh = [v[keep] for v in (x, logs, q, alpha, rgb, sh)]
    n = len(x)
    k = sh.shape[2]
    assert k in DEGREE_FOR_BANDS, f"Unsupported SH band count: {k}"
    sh_deg = DEGREE_FOR_BANDS[k]
    dc = (rgb - 0.5) / 0.28209479177387814
    d1 = sh[:, :, [1, 2, 0]] * np.array([-1, 1, -1])[None, None, :] / 0.48860251190292
    if k == 3:
        rest = d1.reshape(n, 9)
    else:
        # Keep exact degree-1 ordering for f_rest_0..8; store degree 2/3 channels afterward.
        rest = np.concatenate([d1, sh[:, :, 3:]], axis=2).reshape(n, 3 * k)
    attrs = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + ["f_dc_" + str(i) for i in range(3)]
        + ["f_rest_" + str(i) for i in range(3 * k)]
        + ["opacity"]
        + ["scale_" + str(i) for i in range(3)]
        + ["rot_" + str(i) for i in range(4)]
    )
    arr = np.column_stack(
        [x, np.zeros_like(x), dc, rest, np.log(alpha / (1 - alpha)), logs, q]
    ).astype("<f4")
    assert np.isfinite(arr).all() and arr.shape[1] == len(attrs)
    data = arr.view([(key, "<f4") for key in attrs]).reshape(-1)
    path = paths.products / "Room_GS.ply"
    PlyData([PlyElement.describe(data, "vertex")], text=False, byte_order="<").write(str(path))
    a = PlyData.read(str(path))["vertex"]
    assert len(a.data) == n
    np.testing.assert_allclose(0.5 + 0.28209479177387814 * a["f_dc_0"], rgb[:, 0], atol=2e-6)
    np.testing.assert_allclose(-0.48860251190292 * a["f_rest_2"], sh[:, 0, 0], atol=2e-6)
    print("gaussians", n, "sh_degree", sh_deg, "bounds", x.min(0), x.max(0), flush=True)
    # 26 B per gaussian for viewer.html (stores degree-1 SH slice for browser speed).
    assert x.min() > -0.5 and np.all(x.max(0) < [4.5, 9.5, 4.5])
    pos = np.rint((x + 0.5) * np.array([13107.0, 6553.5, 13107.0])).astype("<u2")

    def byte(v):
        return np.rint(v).clip(0, 255).astype("u1")

    sh_web = sh[:, :, :3]
    values = np.column_stack(
        [
            pos.view("u1"),
            byte((logs + 7) * 54),
            byte(q * 127 + 128),
            byte(alpha * 255),
            byte((rgb + 0.15) * 190),
            byte(sh_web.reshape(n, 9) * 350 + 128),
        ]
    )
    assert values.shape == (n, 26)
    (paths.out / "web.bin").write_bytes(values.tobytes())
    save(
        paths.products / "results/model.json",
        dict(
            checkpoint=tag,
            trained_count=len(op),
            web_count=n,
            sh_degree=sh_deg,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


def html(tag):
    source = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")

    def img64(p):
        return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()

    scores = read(paths.out / (tag + "_test") / "summary.json")
    cameras = read(paths.holdout / "test_camera.json")
    for r, m in zip(scores["views"], cameras):
        assert r["key"] == "%03d_%d" % (m["index"], m["stream"])
        r["pose"] = m["pose"]
    values = []
    for r in scores["views"]:
        key = r["key"]
        photo_files = [
            paths.out / (tag + "_test") / (key + "_" + name + ".jpg") for name in ("real", "E", "GS")
        ]
        photo_files.append(paths.texture / (key + "projected.jpg"))
        values.append([img64(p) for p in photo_files])
    photos = []
    for j in [10, 1, 13, 14, 3, 7, 5, 6]:
        p = paths.out / tag / ("s%d.jpg" % j)
        photos.append(img64(p))
    payload = json.dumps(
        dict(
            poses=[shots[i] for i in [10, 1, 13, 14, 3, 7, 5, 6]], photos=photos, scores=scores, views=values
        ),
        separators=(",", ":"),
    )
    s = source.replace("/*PAYLOAD*/", payload).replace(
        "/*GAUSSIANS*/", base64.b64encode((paths.out / "web.bin").read_bytes()).decode()
    )
    (paths.products / "01_高斯漫游.html").write_text(s, encoding="utf8")


if __name__ == "__main__":
    (paths.products / "results").mkdir(exist_ok=True)
    if "model" in sys.argv:
        export(sys.argv[1])
    if "html" in sys.argv:
        html(sys.argv[1])
