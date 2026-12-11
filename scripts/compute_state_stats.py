"""Standardisation statistics for the dual-stream state, from the training split."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np

from donk.data.dataset import RocketScienceDataset
from donk.data.physics import N_CARS
from donk.data.physics_tensor import RIGID_BODY_DIM, frame_to_vector

logger = logging.getLogger("compute_state_stats")


STD_FLOOR = 1e-3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--shard-root", default=None)
    ap.add_argument("--clips", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    ds = RocketScienceDataset.from_local(args.index, shard_root=args.shard_root)
    ball, cars, jumps, pairs = [], [], 0, 0
    n = 0
    for clip in ds.iter_clips(clip_len=80, target_fps=20, decode=False, perspective="all", exclude_replays=True):
        if clip.physics is None:
            continue
        v = np.stack([frame_to_vector(f) for f in clip.physics[0]]).reshape(-1, 1 + N_CARS, RIGID_BODY_DIM)
        ball.append(v[:, 0])
        cars.append(v[:, 1:].reshape(-1, RIGID_BODY_DIM))
        rot = v[:, :, 6:12]
        step = np.abs(np.diff(rot, axis=0)).max(axis=-1)
        jumps += int((step > 0.5).sum())
        pairs += step.size
        n += 1
        if n % 250 == 0:
            logger.info("%d clips", n)
        if n >= args.clips:
            break

    b = np.concatenate(ball).astype(np.float64)
    c = np.concatenate(cars).astype(np.float64)
    out = {
        "ball_mean": b.mean(0).round(6).tolist(),
        "ball_std": np.maximum(b.std(0), STD_FLOOR).round(6).tolist(),
        "car_mean": c.mean(0).round(6).tolist(),
        "car_std": np.maximum(c.std(0), STD_FLOOR).round(6).tolist(),
        "provenance": {
            "index": args.index,
            "clips": n,
            "frames": int(len(b)),
            "perspective": 0,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rotation_code_jump_fraction": jumps / max(pairs, 1),
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{n} clips, {len(b)} frames")
    print("ball std:", np.round(b.std(0), 3).tolist())
    print("car  std:", np.round(c.std(0), 3).tolist())
    print(f"orientation code jumps (max |delta| > 0.5 between consecutive frames): {jumps}/{pairs} = {jumps / max(pairs, 1):.3%}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
