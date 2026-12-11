"""Action attribution from an offline evaluation ARR dump -- no extra rollout, no GPU."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from donk.eval.action_probe import average_precision


def _matrix(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    p = scores.shape[0]
    out = np.full((p, p), np.nan)
    for i in range(p):
        for j in range(p):
            aps = [average_precision(scores[i, :, k], labels[j, :, k]) for k in range(scores.shape[2])]
            valid = [x for x in aps if not np.isnan(x)]
            out[i, j] = float(np.mean(valid)) if valid else np.nan
    return out


def _summarise(m: np.ndarray) -> dict:
    d = np.diag(m)
    off = m[~np.eye(len(m), dtype=bool)]
    dm, om = float(np.nanmean(d)), float(np.nanmean(off))
    return {
        "matrix": [[None if np.isnan(x) else round(float(x), 3) for x in r] for r in m],
        "diagonal_mean": round(dm, 4),
        "offdiagonal_mean": round(om, 4),
        "self_over_cross": round(dm / om, 4) if om > 1e-6 else None,
    }


def _recovered(g: np.ndarray, r: np.ndarray, lab: np.ndarray) -> float:
    """The share of real video's attribution that the generation reproduces."""
    gm, rm = _matrix(g, lab), _matrix(r, lab)

    def ratio(m: np.ndarray) -> float:
        d, off = np.nanmean(np.diag(m)), np.nanmean(m[~np.eye(len(m), dtype=bool)])
        return float(d / off) if off > 1e-6 else float("nan")

    return float((ratio(gm) - 1) / max(ratio(rm) - 1, 1e-6))


def _bootstrap(g, r, lab, clip_ids, n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile interval for ``_recovered``, resampling whole clips."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clip_ids)
    where = {c: np.flatnonzero(clip_ids == c) for c in uniq}
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([where[c] for c in rng.choice(uniq, len(uniq), replace=True)])
        v = _recovered(g[:, idx], r[:, idx], lab[:, idx])
        if np.isfinite(v):
            draws.append(v)
    if len(draws) < n_boot // 2:
        raise SystemExit("too many bootstrap draws were undefined; the matrix is degenerate")
    return tuple(np.percentile(draws, [2.5, 97.5]))


def load_dump(d: str) -> dict[str, np.ndarray]:
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{d}/arr_rank*.npz"))]
    if not parts:
        raise SystemExit(f"no arr_rank*.npz under {d} (was the run made with --arr-probe?)")
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in ("gen", "rec", "labels", "clip", "view", "start")}


def regroup(a: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Rows (clip, view, start) -> (P, N, K) arrays over the windows every view has, sorted by (clip, start)."""
    views = sorted(set(int(v) for v in a["view"]))
    n_players = len(views)
    if views != list(range(n_players)):
        raise SystemExit(f"views {views} are not 0..P-1; the player order cannot be recovered")
    if n_players < 2:
        raise SystemExit("attribution needs a multiplayer run (one view found)")
    where: dict[tuple[str, int], dict[int, int]] = {}
    dup = 0
    for i, (c, v, s) in enumerate(zip(a["clip"], a["view"], a["start"])):
        slot = where.setdefault((str(c), int(s)), {})
        if int(v) in slot:
            dup += 1
            continue
        slot[int(v)] = i
    if dup:
        print(f"note: skipped {dup} duplicate (clip, start, view) row(s)", file=sys.stderr)
    keys = sorted(k for k, d in where.items() if len(d) == n_players)
    dropped = len(where) - len(keys)
    idx = np.array([[where[k][v] for v in range(n_players)] for k in keys])
    g, r, lab = (np.asarray(a[x], float)[idx].transpose(1, 0, 2) for x in ("gen", "rec", "labels"))
    return g, r, lab, np.array([k[0] for k in keys]), n_players, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=38, help="recorded for pairing; the dump's run seed")
    ap.add_argument("--save-scores", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    g, r, lab, clips, n_players, dropped = regroup(load_dump(args.run_dir))
    gen, rec = _summarise(_matrix(g, lab)), _summarise(_matrix(r, lab))
    out = {
        "run_dir": args.run_dir,
        "n_players": n_players,
        "n_clips": int(len(np.unique(clips))),
        "n_windows": int(lab.shape[1]),
        "windows_dropped_incomplete": int(dropped),
        "generated": gen,
        "reconstructed": rec,
    }
    if gen["self_over_cross"] and rec["self_over_cross"]:
        out["attribution_recovered"] = round(_recovered(g, r, lab), 3)
        lo, hi = _bootstrap(g, r, lab, clips, args.n_boot, args.seed)
        out["attribution_recovered_ci95"] = [round(float(lo), 3), round(float(hi), 3)]
    if args.save_scores:
        np.savez(
            args.save_scores,
            gen=g,
            rec=r,
            labels=lab,
            clip_ids=clips,
            seed=args.seed,
            checkpoint=args.run_dir,
        )
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
