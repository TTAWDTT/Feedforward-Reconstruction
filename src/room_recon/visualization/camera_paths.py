import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as fn

from room_recon.gaussian import hdr_model
from room_recon.gaussian.checkpoints import load, load_meta
from room_recon.gaussian.cuda_rasterizer import T, splat
from room_recon.runtime import paths

shots = [
    ([1.38, 0.97, 1.65], [1.81, 4.23, 1.16], 85),
    ([2.97, 4.59, 1.69], [1.83, 1.27, 1.10], 87),
    ([0.64, 4.53, 1.67], [2.21, 6.42, 1.04], 87),
    ([1.0, 6.95, 1.55], [3.2, 7.01, 1.01], 98),
    ([0.84, 2.45, 0.90], [2.17, 3.85, 0.66], 99),
    ([1.15, 6.0, 1.59], [1.71, 2.52, 1.05], 88),
    ([3.19, 1.12, 1.65], [1.70, 4.14, 1.10], 87),
    ([1.42, 7.26, 1.28], [1.91, 3.14, 0.97], 97),
    ([1.52, 4.81, 1.38], [2.23, 6.48, 1.31], 88),
    ([1.18, 6.24, 1.52], [2.32, 8.26, 1.55], 88),
    ([0.66, 0.89, 1.49], [1.73, 4.61, 1.17], 82),
    ([2.2, 0.83, 1.61], [1.91, 4.67, 1.16], 86),
    ([0.67, 2.03, 0.91], [2.25, 2.97, 0.65], 92),
    ([1.12, 5.43, 1.69], [2.51, 3.51, 0.85], 82),
    ([1.18, 5.45, 1.67], [2.23, 6.84, 1.08], 83),
    ([2.80, 1.10, 1.27], [1.74, 3.34, 0.82], 96),
]


def unit(a):
    return a / np.linalg.norm(a)


def camera(a, b):
    f = unit(np.array(b) - a)
    r = unit(np.cross(f, [0.0, 0.0, 1.0]))
    u = np.cross(f, r)
    return T(np.stack([r, u, f, a], 1))


def image(params, shot, w, h, ss=1, blur=0.32, hdr=None, ev_shift=0.0):
    a, b, fov = shot
    m = camera(a, b)
    lin = hdr_model.is_linear_hdr(hdr)
    s = splat(
        params,
        m,
        w * ss,
        h * ss,
        w * ss * 0.5 / np.tan(np.radians(fov / 2)),
        blur,
        linear_radiance=lin,
    )[0][..., :3]
    s = hdr_model.render_display_rgb(s, hdr=hdr, ev_shift=ev_shift)
    if ss > 1:
        s = fn.avg_pool2d(s.permute(2, 0, 1), ss, ss).permute(1, 2, 0)
    return torch.clamp(s * 255 + 0.5, 0, 255).byte().cpu().numpy()[:, :, ::-1].copy()


def sheet(name):
    params = load(name)[0]
    meta = load_meta(name)
    hdr = (
        hdr_model.init_hdr_params(float(meta["hdr_t_ref"].item()), meta=meta)
        if "hdr_log_gamma" in meta
        else None
    )
    out_dir = paths.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ims = []
    for j, s in enumerate(shots):
        im = image(params, s, 1152, 672, hdr=hdr)
        cv2.imwrite(str(out_dir / ("s%d.jpg" % j)), im, [cv2.IMWRITE_JPEG_QUALITY, 96])
        a = cv2.resize(im, (360, 210), interpolation=cv2.INTER_AREA)
        cv2.putText(a, str(j), (5, 22), 0, 0.65, (10, 190, 245), 2)
        ims.append(a)
    cv2.imwrite(
        str(paths.out / (name + ".jpg")),
        np.vstack([np.hstack(ims[j : j + 4]) for j in range(0, len(ims), 4)]),
    )


if __name__ == "__main__":
    sheet(sys.argv[1])
