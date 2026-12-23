"""Copy only decoded sensor data into a fresh run. Recompute and validate keyframes."""

import shutil
import sys
from pathlib import Path

from room_recon.runtime import paths


def stage_cache(path, out):
    """Re-use only decoded sensor bytes. Recompute timestamps, trajectory, calibration and all downstream products."""
    import numpy as np

    from room_recon.sensor.select_keyframes import choose

    for key in ("105440", "104318", "104938"):
        src = path / key
        dst = out / "data" / key
        dst.mkdir(parents=True, exist_ok=True)
        for name in (
            "camera.json",
            "camera.npy",
            "lidarimu.npy",
            "scans.npy",
            "exposure.npy",
            "pts.npy",
            "laser.bin",
        ):
            shutil.copyfile(src / name, dst / name)
        arr = np.load(dst / "scans.npy")
        assert (dst / "laser.bin").stat().st_size == int(arr[:, 4].sum()) * 28
        assert np.all(arr[:, 3] == np.r_[0, np.cumsum(arr[:-1, 4])])
        chosen = choose(key, 1.0 if key == "105440" else 2.5)
        original = np.loadtxt(src / "frames.txt")
        assert chosen.shape == original.shape and np.array_equal(chosen[:, 0], original[:, 0])
        assert np.max(np.abs(chosen - original)) < 0.000001
        np.savetxt(dst / "frames.txt", chosen, fmt="%d %.6f %.6f")
        (dst / "raw").mkdir()
        for i in range(len(chosen)):
            for k in (0, 1):
                name = f"{i:03}_{k}.jpg"
                shutil.copyfile(src / "raw" / name, dst / "raw" / name)
        print("Decoded inputs verified", key, len(chosen), int(arr[:, 4].sum()), flush=True)


if __name__ == "__main__":
    stage_cache(Path(sys.argv[1]), paths.out)
