import sys

import numpy as np

from room_recon.feedforward import mapanything_inference as forward
from room_recon.feedforward.holdout_split import plan
from room_recon.runtime import paths
from room_recon.sensor.decode_capture import CACHE, read


def infer_groups(width, group_count):
    forward.RUNS = paths.out / "runs"
    v = read(CACHE / "pool/views.json")
    forbid = set(sum(plan(), []))
    assert not forbid.intersection(r["i"] for r in v)
    assert len(v) == 110
    G = read(CACHE / "survey/lidar_poses.json")
    assert all(q["name"] in G for q in v)
    cams = np.array([G[q["name"]] for q in v])
    # Partition by object-space proximity with diverse support priors.
    p = cams[:, :3, 3] + cams[:, :3, 2] * 1.55
    order = np.argsort(p[:, 1])

    def groups():
        remain = set(range(len(v)))
        while remain:
            a = next(i for i in order if i in remain)
            costs = np.linalg.norm(p - p[a], axis=1) - 0.35 * np.linalg.norm(
                cams[:, :3, 3] - cams[a, :3, 3], axis=1
            )
            ids = [int(j) for j in np.argsort(costs) if j in remain][:5]
            remain -= set(ids)
            for j in np.argsort(costs):
                if len(ids) >= 6:
                    break
                if j not in ids and v[j]["role"] == "support":
                    ids.append(int(j))
            ids.sort(key=lambda j: v[j]["role"] != "support")
            yield ids

    model = forward.build_model()
    for j, ids in enumerate(groups()):
        name = "micro%d_%02d" % (width, j)
        if (forward.RUNS / name / "run.json").exists():
            continue
        forward.infer(model, name, ids, width, "clean", str(CACHE / "survey/lidar_poses.json"))
        folder = forward.RUNS / name
        with np.load(folder / "result.npz") as d:
            print(
                "pose deltas (first-camera frame restored)",
                np.max(abs(cams[ids] - cams[ids[0]] @ d["camera_poses"])),
                flush=True,
            )
            np.savez(
                folder / "compact.npz",
                z=d["depth_z"],
                ok=d["non_ambiguous_mask"].astype("u1"),
                conf=d["conf"].astype("f2"),
                K=d["K"],
                cam=d["camera_poses"],
            )
        if j + 1 >= group_count:
            break


if __name__ == "__main__":
    infer_groups(int(sys.argv[1]), int(sys.argv[2]))
