"""Torch projection + custom tile rasterizer. CUDA contiguous arrays only."""

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path

import torch


def T(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def library_path():
    name = "splat.dll" if os.name == "nt" else "libsplat.so"
    return Path(__file__).with_name(name)


@lru_cache(maxsize=1)
def library():
    path = library_path()
    if not path.is_file():
        raise RuntimeError("Run room-recon build-cuda first.")
    return C.CDLL(str(path))


def sh_basis(direction, k):
    """Evaluate real directional basis functions matching existing degree-1 convention.

    k=3: degree 1 [x, y, z] (exact match with baseline).
    k=8: degrees 1 + 2.
    k=15: degrees 1 + 2 + 3.
    """
    if k == 3:
        return direction
    x, y, z = direction.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    d2 = torch.stack(
        [
            xy * 1.0925484,
            yz * 1.0925484,
            (3.0 * zz - 1.0) * 0.31539157,
            xz * 1.0925484,
            (xx - yy) * 0.5462742,
        ],
        dim=-1,
    )
    if k == 8:
        return torch.cat([direction, d2], dim=-1)
    if k == 15:
        d3 = torch.stack(
            [
                y * (3.0 * xx - yy) * 0.5900436,
                xy * z * 2.8906114,
                y * (5.0 * zz - 1.0) * 0.4570458,
                z * (5.0 * zz - 3.0) * 0.3731763,
                x * (5.0 * zz - 1.0) * 0.4570458,
                z * (xx - yy) * 1.4453057,
                x * (xx - 3.0 * yy) * 0.5900436,
            ],
            dim=-1,
        )
        return torch.cat([direction, d2, d3], dim=-1)
    raise ValueError(f"Unsupported SH band count: {k}")


def call(fn, n, w, h, *args):
    pointers = [C.c_void_p(v.data_ptr()) if v is not None else None for v in args]
    code = fn(n, w, h, *pointers, C.c_void_p(torch.cuda.current_stream().cuda_stream))
    if code:
        raise RuntimeError("CUDA error %d" % code)


class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, w, h):
        assert g.is_cuda and g.is_contiguous() and g.dtype == torch.float32 and g.shape[1] == 10
        n = len(g)
        counts = torch.empty(n, device=g.device, dtype=torch.int32)
        call(library().bins, n, w, h, g, counts, None, None)
        offset = torch.cumsum(counts, 0, dtype=torch.int32)
        m = int(offset[-1]) if n else 0
        assert 0 <= m < 120000000
        keys = torch.empty(m, device=g.device, dtype=torch.int64)
        ids = torch.empty(m, device=g.device, dtype=torch.int32)
        if m:
            call(library().bins, n, w, h, g, offset, keys, ids)
        keys, perm = keys.sort()
        ids = ids[perm]
        span = torch.zeros((((w + 15) // 16) * ((h + 15) // 16), 2), dtype=torch.int32, device=g.device)
        out = torch.empty((h, w, 4), device=g.device, dtype=g.dtype)
        call(library().mix, m, w, h, g, keys, ids, span, out, None, None)
        ctx.save_for_backward(g, ids, span, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        g, ids, span, out = ctx.saved_tensors
        h, w, _ = out.shape
        dg = torch.zeros_like(g)
        call(library().mix, len(ids), w, h, g, None, ids, span, out, grad.contiguous(), dg)
        return dg, None, None


class RasterAlpha(torch.autograd.Function):
    """Forward rasterization also returning accumulated opacity (1 - T).
    Backward differentiates cleanly through (r, g, b, z) with respect to g.
    """

    @staticmethod
    def forward(ctx, g, w, h):
        assert g.is_cuda and g.is_contiguous() and g.dtype == torch.float32 and g.shape[1] == 10
        n = len(g)
        counts = torch.empty(n, device=g.device, dtype=torch.int32)
        call(library().bins, n, w, h, g, counts, None, None)
        offset = torch.cumsum(counts, 0, dtype=torch.int32)
        m = int(offset[-1]) if n else 0
        assert 0 <= m < 120000000
        keys = torch.empty(m, device=g.device, dtype=torch.int64)
        ids = torch.empty(m, device=g.device, dtype=torch.int32)
        if m:
            call(library().bins, n, w, h, g, offset, keys, ids)
        keys, perm = keys.sort()
        ids = ids[perm]
        span = torch.zeros((((w + 15) // 16) * ((h + 15) // 16), 2), dtype=torch.int32, device=g.device)
        out = torch.empty((h, w, 4), device=g.device, dtype=g.dtype)
        alpha = torch.zeros((h, w), device=g.device, dtype=g.dtype)
        call(library().mix_alpha, m, w, h, g, keys, ids, span, out, alpha)
        ctx.save_for_backward(g, ids, span, out)
        ctx.mark_non_differentiable(alpha)
        return out, alpha

    @staticmethod
    def backward(ctx, grad, _grad_alpha):
        g, ids, span, out = ctx.saved_tensors
        h, w, _ = out.shape
        dg = torch.zeros_like(g)
        call(library().mix, len(ids), w, h, g, None, ids, span, out, grad.contiguous(), dg)
        return dg, None, None


def Rquat(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    a = 2 * x
    b = 2 * y
    c = 2 * z
    return torch.stack(
        (
            1 - b * y - c * z,
            a * y - c * w,
            a * z + b * w,
            a * y + c * w,
            1 - a * x - c * z,
            b * z - a * w,
            a * z - b * w,
            b * z + a * w,
            1 - a * x - b * y,
        ),
        -1,
    ).reshape(-1, 3, 3)


def splat(params, cam, w, h, f, blur=0.25, debug=False, return_alpha=False):
    xyz, logs, quat, opacity, rgb = params[:5]
    R = cam[:3, :3]
    p = (xyz - cam[:3, 3]) @ R
    with torch.no_grad():
        d = p[:, 2]
        id = torch.where(
            (d > 0.18)
            & (p[:, 0].abs() < d * (0.5 * w / f) + 0.14)
            & (p[:, 1].abs() < d * (0.5 * h / f) + 0.14)
        )[0]
    x, y, z = p[id].unbind(-1)
    k = f / z
    L = (R.T @ Rquat(quat[id])) * logs[id, None, :].exp()
    a = (L[:, 0] - L[:, 2] * (x / z)[:, None]) * k[:, None]
    b = (L[:, 1] - L[:, 2] * (y / z)[:, None]) * k[:, None]
    xx = (a * a).sum(-1) + blur
    xy = (a * b).sum(-1)
    yy = (b * b).sum(-1) + blur
    inv = 1.0 / (xx * yy - xy * xy).clamp_min(0.00001)
    color = rgb[id]
    if len(params) > 5:
        direction = torch.nn.functional.normalize((xyz[id] - cam[:3, 3]).detach(), dim=-1)
        basis = sh_basis(direction, params[5].shape[-1])
        color = color + (params[5][id] * basis[:, None]).sum(-1)
    g = torch.cat(
        (
            torch.stack(
                [
                    x * k + (w - 1) / 2,
                    y * k + (h - 1) / 2,
                    yy * inv,
                    -xy * inv,
                    xx * inv,
                    opacity[id].sigmoid() * 0.995,
                ],
                1,
            ),
            color,
            z[:, None],
        ),
        1,
    )
    if debug:
        g.retain_grad()
    if return_alpha:
        out, alpha = RasterAlpha.apply(g, w, h)
        return out, alpha, id, g
    return Raster.apply(g, w, h), id, g


def test():
    g = torch.tensor(
        [
            [14.4, 15.3, 0.5, 0.1, 0.4, 0.5, 0.3, 0.7, 0.8, 1.3],
            [15.2, 15.1, 0.3, -0.04, 0.38, 0.73, 0.95, 0.64, 0.22, 1.5],
        ],
        device="cuda",
        requires_grad=True,
    )
    out = Raster.apply(g, 32, 32)
    out_a, alpha = RasterAlpha.apply(g, 32, 32)
    y, x = torch.meshgrid(torch.arange(32, device="cuda"), torch.arange(32, device="cuda"), indexing="ij")
    ref = 0
    tr = 1
    for q in g:
        u, v, a, b, c, o = q[:6]
        dx = x - u
        dy = y - v
        wt = o * torch.exp(-0.5 * (a * dx**2 + 2 * b * dx * dy + c * dy**2))
        wt = torch.where(wt >= 0.0039215686, wt, 0.0)
        ref = ref + (tr * wt)[:, :, None] * q[6:]
        tr = tr * (1 - wt)
    ref_alpha = 1.0 - tr
    torch.manual_seed(15)
    up = torch.randn_like(ref)
    err = (ref - out).abs().max().item()
    aerr = (ref_alpha - alpha).abs().max().item()
    dr = torch.autograd.grad(ref, g, up)[0]
    dg = torch.autograd.grad(out, g, up)[0]
    dg_a = torch.autograd.grad(out_a, g, up)[0]
    print("forward", err, "alpha", aerr, "backward", float((dr - dg).abs().max()))
    torch.testing.assert_close(ref, out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ref, out_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ref_alpha, alpha, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dr, dg, rtol=5e-5, atol=5e-5)
    torch.testing.assert_close(dr, dg_a, rtol=5e-5, atol=5e-5)


if __name__ == "__main__":
    test()
