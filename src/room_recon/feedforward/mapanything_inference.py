"""MapAnything inference for this project. Same fixed RGB and K for all conditions.
This script does not read laser odometry unless explicitly running the extra pose experiment.
"""

import hashlib
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from accelerate import init_empty_weights
from mapanything.models import MapAnything
from mapanything.models.external.dinov2.hub import backbones
from safetensors import safe_open

from room_recon.feedforward.split_views import clean_sparse, raster
from room_recon.runtime import paths
from room_recon.sensor.camera_geometry import Kmat
from room_recon.sensor.decode_capture import read, save

WEIGHTS = Path(paths.model)
CHECKPOINT = Path(WEIGHTS / "model.safetensors")
CONFIG_PATH = Path(paths.config)
SHA = "981f060c64664dff3272b5f5a823d350abe71a2f144444db4cfc325f3ed5a3a0"
POOL = Path(paths.pool)
RUNS = Path(paths.runs)
SMALL = [0, 2, 3, 1, 6, 8]
CORE = [0, 1, 2, 3, 5, 6, 8, 10, 11, 13, 15, 16, 18, 19, 21, 23, 25, 28, 29, 35, 37, 38, 40, 41]
EXTRA = [4, 14, 22, 24, 26, 27, 30, 34, 36, 39, 43, 45]
LOW = [63, 72, 73, 76, 81, 82, 93, 99, 100, 101, 102, 106]
BAL = [
    0,
    1,
    68,
    3,
    5,
    6,
    8,
    10,
    11,
    42,
    63,
    15,
    16,
    18,
    19,
    21,
    23,
    25,
    28,
    29,
    35,
    37,
    38,
    40,
    41,
    72,
    73,
    81,
    93,
    99,
    101,
    106,
]
SETS = dict(
    small=SMALL,
    core=CORE,
    wide=CORE + EXTRA,
    table=[0, 1, 2, 3, 4, 6, 8, 10, 11, 13, 14, 15, 16, 18, 19, 21, 22, 23, 25, 26],
    compact=[0, 1, 3, 6, 8, 10, 11, 15, 16, 18, 19, 21, 23, 25, 28, 35, 37, 38, 40, 41],
)
SETS.update(low=CORE + LOW, bal=BAL, mid=CORE + [63, 72, 73, 81, 93, 99, 101, 106])


def check_weight():
    with CHECKPOINT.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    assert h == SHA, (h, "weight digest mismatch")
    print("verified checkpoint", h, flush=True)


def build_model():
    # MapAnything includes a matching DINOv2 implementation. Avoid loading an extra 4 GB
    # pretrained network or contacting torch.hub. Only load from the complete checkpoint.
    def local(repo, name, *args, **kwargs):
        assert repo == "facebookresearch/dinov2" and name == "dinov2_vitg14" and not kwargs["pretrained"]
        return getattr(backbones, name)(pretrained=False)

    conf = read(CONFIG_PATH)
    conf["encoder_config"]["torch_hub_pretrained"] = False
    with init_empty_weights(), patch.object(torch.hub, "load", local):
        model = MapAnything(**conf)
    # Keep the branches that run outside autocast in FP32. Stream large tensors
    # to the GPU in BF16 one by one to avoid redundant host and device copies.
    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as f:
        states = {}
        for key in f.keys():
            a = f.get_tensor(key)
            dtype = (
                torch.bfloat16
                if key.startswith(("encoder.", "info_sharing."))
                and a.dtype == torch.float32
                and a.ndim >= 2
                and key.endswith(".weight")
                else a.dtype
            )
            states[key] = a.to("cuda", dtype)
    status = model.load_state_dict(states, strict=False, assign=True)
    named = dict(model.named_parameters(remove_duplicate=False))
    # tied head parameters can be stored once in safetensors
    bad = [k for k in status.missing_keys if k in named and named[k].is_meta]
    print(
        "state keys",
        len(states),
        "missing",
        len(status.missing_keys),
        "unexpected",
        status.unexpected_keys[:6],
        "meta",
        bad[:6],
        flush=True,
    )
    assert not bad and not status.unexpected_keys
    tied = {x.data_ptr() for x in states.values()}
    non_alias = [k for k in status.missing_keys if model.state_dict()[k].data_ptr() not in tied]
    print("unmatched nonaliases", non_alias[:6])
    assert not non_alias
    assert not any(p.is_meta for p in model.parameters())
    model = model.to("cuda").eval()
    base = model._encode_n_views

    def chunks(views):
        encoded = [base(views[j : j + 3]) for j in range(0, len(views), 3)]
        return tuple(
            None if v[0] is None else tuple(item.float() for batch in v for item in batch)
            for v in zip(*encoded)
        )

    model._encode_n_views = chunks
    print("GPU model memory GiB", round(torch.cuda.memory_allocated() / 2**30, 3), flush=True)
    return model


def depth_input(a, w, h, mode):
    z = raster(a, w, h)
    if mode == "raw":
        return z
    if mode == "thin":
        q = z.nonzero()
        z[q[0][1::2], q[1][1::2]] = 0
        return z
    if mode in ("clean", "spread", "near"):
        # Reject isolated/far returns at silhouettes and inconsistent outliers.
        z = clean_sparse(z)
        if mode == "clean":
            return z
        # expand support only in a 1- or 2-pixel neighbourhood
        k = 3 if mode == "spread" else 5
        d = cv2.erode(np.where(z > 0, z, 100.0), np.ones((k, k), np.uint8))
        return np.where((z == 0) & (d < 99), d, z)
    raise ValueError(mode)


def prepare(ids, w, h, mode, pose_file=None, support_factor=1.0):
    pool = read(POOL / "views.json")
    norm = np.array([0.485, 0.456, 0.406], dtype="f")
    std = np.array([0.229, 0.224, 0.225], dtype="f")
    views = []
    rgb = []
    meta = []
    for j in ids:
        r = pool[j]
        n = r["name"]
        im = cv2.imread(str(POOL / "rgb" / f"{n}.png"))
        assert im is not None
        arr = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        rgb.append(arr)
        a = torch.from_numpy((arr.astype("f") / 255 - norm) / std)
        K = Kmat(w, h, r["hfov"]).astype("f")
        u = {
            "img": a.permute(2, 0, 1).contiguous()[None],
            "intrinsics": torch.from_numpy(K)[None],
            "data_norm_type": ["dinov2"],
        }
        count = 0
        if mode != "rgb" and r["role"] == "support":
            pts = np.load(POOL / "ranges" / f"{n}.npy")
            depth = depth_input(pts, w, h, mode)
            if support_factor != 1.0:
                assert np.isfinite(support_factor) and support_factor > 0
                depth = depth * np.float32(support_factor)
            assert np.isfinite(depth).all() and depth.max() > 0
            u["depth_z"] = torch.from_numpy(depth[None])
            u["is_metric_scale"] = torch.tensor([True])
            count = int((depth > 0).sum())
        if pose_file:
            poses = read(pose_file)
            if n in poses:
                u["camera_poses"] = torch.tensor(poses[n], dtype=torch.float32)[None]
                u["is_metric_scale"] = torch.tensor([True])
        views.append(u)
        meta.append(
            dict(
                name=n,
                role=r["role"],
                depth_pixels=count,
                rgb_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
            )
        )
    return views, np.stack(rgb), meta, K


@torch.inference_mode()
def infer(model, name, ids, w, mode, pose_file=None, support_factor=1.0, predicted_hints=None):
    h = w * 3 // 4
    assert w % 14 == 0 and h % 14 == 0
    d = RUNS / name
    d.mkdir(exist_ok=False, parents=True)
    assert len(set(ids)) == len(ids)
    v, rgb, meta, K = prepare(ids, w, h, mode, pose_file, support_factor)
    if predicted_hints is not None:
        assert mode == "rgb" and name.startswith("hint_") and pose_file
        assert predicted_hints.shape == (len(v), h, w)
        assert np.isfinite(predicted_hints).all() and predicted_hints.min() >= 0
        for item, m, z in zip(v, meta, predicted_hints):
            assert "depth_z" not in item and m["depth_pixels"] == 0
            item["depth_z"] = torch.from_numpy(z[None].astype("f"))
            item["is_metric_scale"] = torch.tensor([True])
            m["predicted_depth_pixels"] = int((z > 0).sum())
        print("predicted hints only", sum(m["predicted_depth_pixels"] for m in meta), flush=True)
    print(name, "N", len(ids), "shape", w, h, "pixels", sum(q["depth_pixels"] for q in meta), flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(104318)
    np.random.seed(104318)
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = model.infer(
        v,
        memory_efficient_inference=True,
        minibatch_size=1,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=False,
        mask_edges=False,
        apply_confidence_mask=False,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    print("seconds %.2f peak %.3f GiB" % (elapsed, peak), list(output[0].keys()), flush=True)
    pred = {}
    for k in ["camera_poses", "intrinsics", "depth_z", "conf", "non_ambiguous_mask", "metric_scaling_factor"]:
        if k in output[0]:
            pred[k] = np.stack([q[k].detach().float().cpu().numpy().squeeze() for q in output])
    for k, a in pred.items():
        assert np.all(np.isfinite(a)), k
    assert pred["depth_z"].shape == (len(ids), h, w)
    print(
        "depth quantiles",
        np.percentile(pred["depth_z"], [2, 25, 50, 75, 98]),
        "conf",
        np.percentile(pred["conf"], [1, 50, 99]),
        flush=True,
    )
    np.savez(d / "result.npz", K=K, rgb=rgb, **pred)
    save(
        d / "run.json",
        dict(
            run=name,
            ids=ids,
            mode=mode,
            views=meta,
            pose_file=pose_file,
            support_factor=support_factor,
            width=w,
            height=h,
            seconds=elapsed,
            peak_GiB=peak,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            model_sha=SHA,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_weight()
        sys.exit(0)
    model = build_model()
    for spec in sys.argv[1:]:
        name, group, w, mode, *extra = spec.split(":")
        ids = SETS[group] if group in SETS else list(map(int, group.split(",")))
        infer(model, name, ids, int(w), mode, *extra)
