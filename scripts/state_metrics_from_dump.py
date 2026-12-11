"""Cross-view error and contact errors from an offline evaluation state dump -- no extra rollout."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from donk.data.physics_tensor import BALL_LOCATION, BALL_VELOCITY
from donk.eval.contact_metrics import aggregate, classify_contact, contact_recall, contacts_from_state, score_event

HORIZON = 20


def load_dump(d: str) -> dict[str, np.ndarray]:
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{d}/state_rank*.npz"))]
    parts = [p for p in parts if len(p["clip"])]
    if not parts:
        raise SystemExit(f"no state rows under {d} (was the run made with --state-probe?)")
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in ("gen", "rec", "gt", "clip", "view")}


def group(a: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int]:
    """Rows -> per clip, views in player order: (clips, gen (N, P, T, 6), rec, gt (N, T, D), dropped)."""
    views = sorted(set(int(v) for v in a["view"]))
    n_players = len(views)
    if views != list(range(n_players)):
        raise SystemExit(f"views {views} are not 0..P-1")
    where: dict[str, dict[int, int]] = {}
    for i, (c, v) in enumerate(zip(a["clip"], a["view"])):
        slot = where.setdefault(str(c), {})
        if int(v) in slot:
            raise SystemExit(f"clip {c} appears twice for view {v}")
        slot[int(v)] = i
    clips = sorted(c for c, d in where.items() if len(d) == n_players)
    dropped = len(where) - len(clips)
    idx = np.array([[where[c][v] for v in range(n_players)] for c in clips])
    gt = a["gt"][idx]


    if not np.allclose(gt, gt[:, :1], atol=1e-3):
        print(f"note: the views' recorded states differ ({int((~np.isclose(gt, gt[:, :1], atol=1e-3)).any(axis=(2, 3)).sum())} "
              "clip-views): per-view logs; the first view's is the clip's world", file=sys.stderr)
    return clips, a["gen"][idx], a["rec"][idx], gt[:, 0], dropped


def spread(ball: np.ndarray) -> np.ndarray:
    """(P, T, 3) -> (T,) mean distance of each view's ball from the views' consensus (eval_crossview)."""
    c = ball.mean(0, keepdims=True)
    return np.sqrt(((ball - c) ** 2).sum(-1)).mean(0)


def _ci_median(x: np.ndarray, n_boot: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = [float(np.median(x[rng.integers(0, len(x), len(x))])) for _ in range(n_boot)]
    return [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]


SECOND = 20


def cross_view(gen: np.ndarray, rec: np.ndarray, ctx: int, n_boot: int, seed: int) -> tuple[dict, np.ndarray, np.ndarray]:
    g = np.stack([spread(x[:, ctx:, :3]) for x in gen])
    r = np.stack([spread(x[:, ctx:, :3]) for x in rec])
    out = {}
    for name, sl in (("", slice(None)), ("_last_second", slice(-SECOND, None)), ("_last_frame", slice(-1, None))):
        g_s, r_s = g[:, sl].mean(1), r[:, sl].mean(1)
        if float(np.median(r_s)) <= 0.0:
            raise SystemExit("reconstruction floor is zero: the views were never read separately")
        ratio = g_s / np.maximum(r_s, 1e-6)
        out[f"generated_spread_uu{name}"] = round(float(np.median(g_s)), 1)
        out[f"reconstructed_spread_uu{name}"] = round(float(np.median(r_s)), 1)
        out[f"spread_over_floor{name}"] = round(float(np.median(ratio)), 3)
        out[f"spread_over_floor{name}_ci95"] = _ci_median(ratio, n_boot, seed)
    return out, g, r


def contacts(track: np.ndarray, gt: np.ndarray, ctx: int, classify) -> list[tuple[int, int, str, object, bool]]:
    """track (N, T, 6) ball read from the frames, gt (N, T, D) recorded -> scored events."""
    events = []
    for i in range(len(gt)):
        g = gt[i]
        for c in contacts_from_state(g[:, BALL_VELOCITY]):
            if c <= ctx:
                continue
            label = classify(g, int(c))
            if label == "unattributed":
                continue
            s = score_event(track[i, :, :3], g[:, BALL_LOCATION], int(c), horizon=HORIZON)
            if s.valid:
                events.append((i, int(c), label, s, contact_recall(track[i, :, 3:6], int(c))))
    return events


def summarise(events: list) -> dict:
    out = {}
    for label, name in (("car", "car"), ("arena", "bounce")):
        sc = [e[3] for e in events if e[2] == label]
        agg = aggregate(sc)
        reach = [s for s in sc if len(s.horizon_err) >= HORIZON]
        if reach:
            e = np.median([s.horizon_err[HORIZON - 1] for s in reach])
            b = np.median([s.carry_on_err[HORIZON - 1] for s in reach])
            agg[f"error_ratio_at_{HORIZON}"] = round(float(e / max(b, 1e-6)), 3)
            agg[f"n_reaching_{HORIZON}"] = len(reach)
        rec = [e[4] for e in events if e[2] == label]
        if rec:
            agg["contact_recall"] = round(float(np.mean(rec)), 3)
        out[name] = agg
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--context-frames", type=int, required=True,
                    help="frames of context in each clip (RL: 38); only what follows is the model's")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=38, help="recorded for pairing; the run's seed")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-curves", default=None, help="compare_crossview.py format")
    ap.add_argument("--save-events", default=None, help="compare_contact.py format")
    args = ap.parse_args()

    clips, gen, rec, gt, dropped = group(load_dump(args.run_dir))
    n, n_players = gen.shape[:2]
    ctx = args.context_frames
    out: dict = {"run_dir": args.run_dir, "n_clips": n, "n_players": n_players,
                 "clips_dropped_incomplete": dropped, "context_frames": ctx,
                 "generated_frames": int(gen.shape[2] - ctx)}

    if n_players > 1:
        out["cross_view"], g, r = cross_view(gen, rec, ctx, args.n_boot, args.seed)
        if args.save_curves:
            np.savez(args.save_curves, gen=g, rec=r, seed=args.seed, n_clips=n, clip_ids=np.array(clips),
                     checkpoint=args.run_dir)

    classify = classify_contact
    ev_gen = contacts(gen.mean(1), gt, ctx, classify)
    out["contact"] = summarise(ev_gen)

    out["contact_reconstructed"] = summarise(contacts(rec.mean(1), gt, ctx, classify))
    if args.save_events:
        h = HORIZON
        pad = lambda a: np.pad(np.asarray(a, float)[:h], (0, max(0, h - len(a))), constant_values=np.nan)
        np.savez(
            args.save_events,
            clip_id=np.array([e[0] for e in ev_gen], dtype=np.int64),
            frame=np.array([e[1] for e in ev_gen], dtype=np.int64),
            label=np.array([e[2] for e in ev_gen]),
            err=np.stack([pad(e[3].horizon_err) for e in ev_gen]) if ev_gen else np.zeros((0, h)),
            baseline=np.stack([pad(e[3].carry_on_err) for e in ev_gen]) if ev_gen else np.zeros((0, h)),
            seed=args.seed, n_clips=n, clip_ids=np.array(clips), checkpoint=args.run_dir,
        )
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
