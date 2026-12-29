"""Installed package tests, including offline behavior before CUDA is compiled."""

import argparse
import contextlib
import importlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import room_recon
from room_recon import cli
from room_recon.runtime import CONFIGS, digest


class PackageTests(unittest.TestCase):
    def test_import_every_project_module(self):
        root = Path(room_recon.__file__).parent
        names = set()
        for path in root.rglob("*.py"):
            parts = path.relative_to(root).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            names.add(".".join(("room_recon", *parts)))
        names.add("room_recon.configs")
        for name in sorted(names):
            with self.subTest(module=name):
                importlib.import_module(name)
        import mapanything.models

        print(f"{len(names)} project modules/packages imported, including CLI and configuration")
        self.assertTrue(mapanything.models.MapAnything)

    def test_cli_help(self):
        commands = next(a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
        for name in ["", *commands]:
            with self.subTest(command=name):
                args = [sys.executable, "-I", "-B", "-m", "room_recon"]
                if name:
                    args.append(name)
                result = subprocess.run([*args, "--help"], capture_output=True, text=True, check=True)
                self.assertIn("usage: room-recon", result.stdout)
                if name in cli.SNAPSHOT_TASKS or name == "hashes":
                    self.assertIn("--snapshot", result.stdout)
        print(f"Root help and {len(commands)} command help pages passed")

    def test_snapshot_requires_explicit_input(self):
        for name in [*cli.SNAPSHOT_TASKS, "hashes"]:
            with self.subTest(command=name), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as exc:
                    cli.main([name])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--snapshot", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())

    def test_manifest_containment(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            folder = parent / "snapshot"
            folder.mkdir()
            other = parent / "outside"
            other.write_bytes(b"unrelated")
            (folder / "SHA256SUMS.txt").write_text(f"{digest(other)}  ../outside\n")
            with self.assertRaises(ValueError):
                cli.check_hashes(folder)

    def test_packaged_resources(self):
        manifest = json.loads((CONFIGS / "manifest.json").read_text())
        self.assertEqual(digest(CONFIGS / "config.json"), manifest["config_sha256"])
        for name in [
            "gaussian/splat.cu",
            "gaussian/build_cuda.cmd",
            "visualization/atlas.html",
            "visualization/viewer.html",
        ]:
            self.assertTrue((Path(room_recon.__file__).parent / name).is_file(), name)

    def test_opening_projection_order(self):
        import numpy as np

        from room_recon.visualization.render_tour import opening_coordinates

        rng = np.random.default_rng(42)
        pts = rng.normal(size=(2048, 3)).astype("f")
        cam = rng.normal(size=(3, 4)).astype("f")
        offset = pts - cam[:, 3]
        reference = sum(offset[:, i : i + 1] * cam[i, :3] for i in range(3))
        np.testing.assert_array_equal(opening_coordinates(pts, cam), reference)

    def test_sh_basis_and_modes(self):
        import torch

        from room_recon.gaussian.cuda_rasterizer import sh_basis

        d = torch.nn.functional.normalize(torch.randn(16, 3), dim=-1)
        torch.testing.assert_close(sh_basis(d, 3), d)
        b2 = sh_basis(d, 8)
        self.assertEqual(tuple(b2.shape), (16, 8))
        torch.testing.assert_close(b2[:, :3], d)
        b3 = sh_basis(d, 15)
        self.assertEqual(tuple(b3.shape), (16, 15))
        torch.testing.assert_close(b3[:, :8], b2)

    def test_train_mode_and_new_commands_parse(self):
        p = cli.parser()
        a1 = p.parse_args(["train", "--run", "r", "--model", "m", "--out", "o"])
        self.assertEqual(a1.mode, "baseline")
        for mode in (
            "geolock",
            "pro",
            "hdr",
            "sharp",
            "ablate_depth",
            "ablate_sh2_gated",
            "ablate_hdr_only",
            "linear_hdr",
            "ultra",
        ):
            parsed = p.parse_args(["train", "--run", "r", "--model", "m", "--out", "o", "--mode", mode])
            self.assertEqual(parsed.mode, mode)
        a3 = p.parse_args(["build-cuda"])
        self.assertEqual(a3.arch, "auto")
        a4 = p.parse_args(["evaluate-gs-depth", "--run", "r", "--checkpoint", "c.npz", "--out", "o.json"])
        self.assertEqual(a4.task, "evaluate-gs-depth")
        a4b = p.parse_args(["evaluate-hdr", "--run", "r", "--checkpoint", "c.npz", "--out", "o.json"])
        self.assertEqual(a4b.task, "evaluate-hdr")
        a4c = p.parse_args(["evaluate-lpips", "--run", "r", "--checkpoint", "c.npz", "--out", "o.json"])
        self.assertEqual(a4c.task, "evaluate-lpips")
        a4d = p.parse_args(["extract-mesh", "--run", "r", "--checkpoint", "c.npz", "--out", "mesh", "--bake-uv"])
        self.assertEqual(a4d.task, "extract-mesh")
        self.assertTrue(a4d.bake_uv)
        a4e = p.parse_args(["bake-uv-mesh", "--mesh", "m.ply", "--checkpoint", "c.npz", "--out", "uv"])
        self.assertEqual(a4e.task, "bake-uv-mesh")
        a4f = p.parse_args(["benchmark-104938", "--run", "r", "--out", "b104938"])
        self.assertEqual(a4f.task, "benchmark-104938")
        a4g = p.parse_args(["closed-loop-ab", "--run", "r", "--prep-from", "p", "--out", "cl"])
        self.assertEqual(a4g.task, "closed-loop-ab")
        a5 = p.parse_args(["compare-tours", "--left", "a.npz", "--right", "b.npz", "--out", "cmp"])
        self.assertEqual(a5.task, "compare-tours")
        a6 = p.parse_args(["compare-grid", "--checkpoints", "a.npz", "b.npz", "--labels", "A", "B", "--out", "g"])
        self.assertEqual(a6.task, "compare-grid")

    def test_hdr_physical_exposure_identity_and_monotonicity(self):
        import math
        import torch
        import torch.nn.functional as fn

        from room_recon.gaussian.hdr_model import (
            apply_physical_exposure,
            is_linear_hdr,
            render_display_rgb,
            srgb_to_linear_init,
        )

        hdr = dict(
            hdr_log_gamma=torch.tensor([math.log(2.2)]),
            hdr_beta=torch.tensor([1.0]),
            hdr_log_shoulder=torch.tensor([-2.0]),
            hdr_lens_gain=torch.zeros((2, 3)),
            hdr_lens_bias=torch.zeros((2, 3)),
            hdr_t_ref=torch.tensor([0.01]),
        )
        self.assertFalse(is_linear_hdr(hdr))
        col = torch.linspace(0.05, 0.95, 18).reshape(2, 3, 3)
        same = apply_physical_exposure(col, 0.01, 0, hdr, residual=None)
        torch.testing.assert_close(same, col, rtol=1e-4, atol=1e-4)
        darker = apply_physical_exposure(col, 0.005, 0, hdr, residual=None)
        brighter = apply_physical_exposure(col, 0.02, 0, hdr, residual=None)
        self.assertTrue(bool((darker < same).all()))
        self.assertTrue(bool((brighter > same).all()))

        # Native linear-radiance HDR round-trip and monotonicity.
        hdr_lin = dict(hdr, hdr_space=torch.tensor([1.0]))
        self.assertTrue(is_linear_hdr(hdr_lin))
        shld = float(fn.softplus(hdr_lin["hdr_log_shoulder"]).item())
        raw_lin = srgb_to_linear_init(col, gamma=2.2, shoulder=shld)
        rad = fn.softplus(raw_lin, beta=8.0)
        rt = render_display_rgb(rad, hdr=hdr_lin)
        torch.testing.assert_close(rt, col, rtol=2e-3, atol=2e-3)
        dark_lin = apply_physical_exposure(rad, 0.005, 0, hdr_lin)
        bright_lin = apply_physical_exposure(rad, 0.02, 0, hdr_lin)
        self.assertTrue(bool((dark_lin < rt).all()))
        self.assertTrue(bool((bright_lin > rt).all()))


if __name__ == "__main__":
    unittest.main()
