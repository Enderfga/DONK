"""Standardisation statistics for the CS2 state stream (``state_norm`` with schema "cs2")."""

from __future__ import annotations

import argparse
import io
import json
import os
import random

import boto3
import numpy as np

BUCKET = os.environ.get("DONK_S3_BUCKET", "")
PREFIX = "shards/cs2ours_world_dust2/"
NAMES = ["X", "Y", "Z", "vX", "vY", "vZ", "sin_yaw", "cos_yaw", "pitch", "health", "armor", "alive",
         "airborne", "knife", "pistol", "smg_or_heavy", "rifle", "sniper", "utility_or_c4"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="./cs2_manifest.json")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--std-floor", type=float, default=0.05)
    args = ap.parse_args()

    m = json.load(open(args.manifest))
    rounds = sorted({f"{x['src']}__{x['match']}__{x['round']}".replace(".", "_") for x in m["train"]})
    random.Random(args.seed).shuffle(rounds)
    s3 = boto3.client("s3")
    rows = []
    for r in rounds[: args.rounds]:
        try:
            body = s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}{r}.npz")["Body"].read()
        except s3.exceptions.NoSuchKey:
            continue
        with np.load(io.BytesIO(body)) as z:
            st, pr = z["state"].astype(np.float32), z["present"]
        rows.append(st[::8].reshape(-1, st.shape[-1]))
        del pr
    x = np.concatenate(rows)
    mean, std = x.mean(0), np.maximum(x.std(0), args.std_floor)
    for n, a, b in zip(NAMES, mean, std):
        print(f"  {n:14s} mean {a:10.4f} std {b:10.4f}")
    print(f"# {len(rows)} rounds, {len(x)} player-slot ticks, absent slots included (every 8th)")
    print("player_mean: [" + ", ".join(f"{v:.6f}" for v in mean) + "]")
    print("player_std: [" + ", ".join(f"{v:.6f}" for v in std) + "]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
