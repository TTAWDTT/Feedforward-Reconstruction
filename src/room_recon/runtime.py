"""One immutable layout per process. Only the CLI handles user-supplied paths."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from room_recon import configs

CONFIGS = Path(configs.__file__).parent


@dataclass(frozen=True)
class Paths:
    out: Path = Path(".")
    raw: Path = Path("raw")
    cache: Path = Path("data")
    base: Path = Path(".")
    products: Path = Path("generated")
    model: Path = Path("weights")
    pool: Path = Path("data/pool")
    runs: Path = Path("data/runs")
    holdout: Path = Path("data/holdout")
    texture: Path = Path("texture")

    @property
    def config(self):
        return CONFIGS / "config.json"

    @classmethod
    def for_data(cls, cache, base, out, **overrides):
        layout = cls(
            cache=cache,
            base=base,
            out=out,
            products=out / "generated",
            pool=cache / "pool",
            runs=cache / "runs",
            holdout=cache / "holdout",
            texture=out / "texture",
        )
        return replace(layout, **overrides)

    def run(self, module: str, *args):
        # Each stage owns its GPU allocations and per-run calibration caches.
        env = dict(
            os.environ,
            ROOM_RECON_LAYOUT=json.dumps(asdict(self), default=str),
            PYTHONUTF8="1",
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="2",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            HF_HUB_OFFLINE="1",
            TORCH_HOME=str(self.out / "torch"),
        )
        print(f"Running {module}", *args, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", "-m", "room_recon." + module, *map(str, args)], env=env, check=True
        )


paths = Paths(**{key: Path(value) for key, value in json.loads(os.getenv("ROOM_RECON_LAYOUT", "{}")).items()})


def digest(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
