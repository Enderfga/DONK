"""Score a rollout on whether the world it generates obeys its own causality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


BALL_RADIUS_UU = 92.75


MIN_IMPULSE_UU_S = 250.0


def contacts_from_state(ball_vel_uu: np.ndarray, min_impulse: float = MIN_IMPULSE_UU_S) -> np.ndarray:
    """Frames where the ball's velocity jumps -- the same test the offline miner applies."""
    if len(ball_vel_uu) < 2:
        return np.empty(0, dtype=int)
    dv = np.linalg.norm(np.diff(ball_vel_uu, axis=0), axis=1)
    return np.flatnonzero(dv >= min_impulse) + 1


@dataclass(frozen=True)
class TrajectoryScore:
    """One event's outcome. ``horizon_err`` is indexed from the contact frame (0 = contact)."""

    horizon_err: np.ndarray
    deflection_deg: float
    carry_on_err: np.ndarray
    valid: bool


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def straight_line_baseline(gt: np.ndarray, contact: int, horizon: int) -> np.ndarray:
    """Where the ball would be if the contact had done nothing -- constant pre-contact velocity."""
    if contact < 1:
        raise ValueError("need at least one pre-contact frame to extrapolate from")
    vel = gt[contact] - gt[contact - 1]
    steps = np.arange(1, horizon + 1)[:, None]
    return gt[contact] + vel * steps


def score_event(
    pred: np.ndarray, gt: np.ndarray, contact: int, horizon: int = 20
) -> TrajectoryScore:
    """Compare one predicted ball track against ground truth around a contact."""
    end = min(len(pred), len(gt), contact + horizon + 1)
    h = end - contact - 1
    if h < 1 or contact < 1:
        return TrajectoryScore(np.empty(0), float("nan"), np.empty(0), valid=False)

    err = np.linalg.norm(pred[contact + 1 : end] - gt[contact + 1 : end], axis=1)
    base = straight_line_baseline(gt, contact, h)
    carry_on = np.linalg.norm(base - gt[contact + 1 : end], axis=1)


    pred_head = _unit(pred[end - 1] - pred[contact])
    gt_head = _unit(gt[end - 1] - gt[contact])
    if np.linalg.norm(pred_head) == 0 or np.linalg.norm(gt_head) == 0:
        deg = float("nan")
    else:
        deg = float(np.degrees(np.arccos(np.clip(np.dot(pred_head, gt_head), -1.0, 1.0))))
    return TrajectoryScore(err, deg, carry_on, valid=True)


def aggregate(scores: list[TrajectoryScore]) -> dict[str, float | list[float]]:
    """Median error per horizon plus the headline "did it beat ignoring the interaction" rate."""
    good = [s for s in scores if s.valid and len(s.horizon_err)]
    if not good:
        return {"n": 0}


    floor = min(len(good), max(3, len(good) // 5))
    med, base_med, counts = [], [], []
    for h in range(max(len(s.horizon_err) for s in good)):
        e = [s.horizon_err[h] for s in good if len(s.horizon_err) > h]
        b = [s.carry_on_err[h] for s in good if len(s.carry_on_err) > h]
        if len(e) < floor:
            break
        med.append(round(float(np.median(e)), 1))
        base_med.append(round(float(np.median(b)), 1))
        counts.append(len(e))
    if not med:
        return {"n": len(good)}
    last = len(med) - 1
    reach = [s for s in good if len(s.horizon_err) > last]
    deg = np.array([s.deflection_deg for s in good], dtype=float)
    return {
        "n": len(good),
        "horizon": len(med),
        "n_at_horizon": counts[-1],
        "median_err_uu": med,
        "median_baseline_err_uu": base_med,


        "beats_do_nothing": round(
            float(np.mean([s.horizon_err[last] < s.carry_on_err[last] for s in reach])), 3
        ),
        "median_deflection_deg": round(float(np.nanmedian(deg)), 1),
    }


def contact_recall(pred_vel_uu: np.ndarray, contact: int, tol: int = 2) -> bool:
    """Did the rollout produce *an* impulse near where the real one happened?"""
    hits = contacts_from_state(pred_vel_uu)
    return bool(len(hits) and np.min(np.abs(hits - contact)) <= tol)


def _ratio_at(scores: list[TrajectoryScore], h: int, idx: np.ndarray | None = None) -> float:
    """Median error over median do-nothing error at horizon position ``h``, for a set of events."""
    sel = scores if idx is None else [scores[i] for i in idx]
    e = [s.horizon_err[h] for s in sel if len(s.horizon_err) > h]
    b = [s.carry_on_err[h] for s in sel if len(s.carry_on_err) > h]
    if not e or not b:
        return float("nan")
    return float(np.median(e)) / max(float(np.median(b)), 1e-6)


def interaction_gain(
    car: dict,
    arena: dict,
    *,
    car_scores: list[TrajectoryScore] | None = None,
    arena_scores: list[TrajectoryScore] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare post-contact ball error on car contacts against plain arena bounces."""
    if not car.get("n") or not arena.get("n"):
        return {}
    h = min(car["horizon"], arena["horizon"]) - 1
    car_ratio = car["median_err_uu"][h] / max(car["median_baseline_err_uu"][h], 1e-6)
    arena_ratio = arena["median_err_uu"][h] / max(arena["median_baseline_err_uu"][h], 1e-6)
    out = {
        "horizon": h + 1,
        "car_err_over_baseline": round(car_ratio, 3),
        "arena_err_over_baseline": round(arena_ratio, 3),


        "interaction_advantage": round(car_ratio - arena_ratio, 3),
    }
    if car_scores is None or arena_scores is None:
        return out


    rng = np.random.default_rng(seed)
    cg = [s for s in car_scores if s.valid and len(s.horizon_err) > h]
    ag = [s for s in arena_scores if s.valid and len(s.horizon_err) > h]
    if not cg or not ag:
        return out
    diffs, cars, arenas = [], [], []
    for _ in range(n_boot):
        c = _ratio_at(cg, h, rng.integers(0, len(cg), len(cg)))
        a = _ratio_at(ag, h, rng.integers(0, len(ag), len(ag)))
        if np.isnan(c) or np.isnan(a):
            continue
        cars.append(c)
        arenas.append(a)
        diffs.append(c - a)


    out["by_horizon"] = []
    for hp in sorted({max(1, (h + 1) // 4) - 1, max(1, (h + 1) // 2) - 1, h}):
        cw = [s for s in car_scores if s.valid and len(s.horizon_err) > hp]
        aw = [s for s in arena_scores if s.valid and len(s.horizon_err) > hp]
        if not cw or not aw:
            continue
        dd = []
        for _ in range(n_boot):
            c = _ratio_at(cw, hp, rng.integers(0, len(cw), len(cw)))
            a2 = _ratio_at(aw, hp, rng.integers(0, len(aw), len(aw)))
            if not (np.isnan(c) or np.isnan(a2)):
                dd.append(c - a2)
        if not dd:
            continue
        lo2, hi2 = (float(x) for x in np.percentile(dd, [2.5, 97.5]))
        out["by_horizon"].append({
            "frames_after_contact": hp + 1,
            "n_events": [len(cw), len(aw)],
            "car_err_over_baseline": round(_ratio_at(cw, hp), 3),
            "arena_err_over_baseline": round(_ratio_at(aw, hp), 3),
            "interaction_advantage": round(_ratio_at(cw, hp) - _ratio_at(aw, hp), 3),
            "ci95": [round(lo2, 3), round(hi2, 3)],
            "resolved": bool(hi2 < 0 or lo2 > 0),
        })
    if diffs:
        out["n_events_at_horizon"] = [len(cg), len(ag)]
        out["car_err_over_baseline_ci95"] = [round(float(x), 3) for x in np.percentile(cars, [2.5, 97.5])]
        out["arena_err_over_baseline_ci95"] = [round(float(x), 3) for x in np.percentile(arenas, [2.5, 97.5])]
        lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
        out["interaction_advantage_ci95"] = [round(lo, 3), round(hi, 3)]
        out["verdict"] = (
            "contacts relatively better than bounces" if hi < 0
            else "contacts relatively worse than bounces" if lo > 0
            else "not resolved at this sample size (interval spans 0)"
        )
    return out


CONTACT_UU = 300.0
SURFACE_MARGIN = 92.75 + 120.0


def classify_contact(state_uu: np.ndarray, frame: int) -> str:
    """Classify an impulse at ``frame`` as ``car`` | ``arena`` | ``unattributed`` from ground-truth state."""
    from donk.data.physics import FIELD_X, FIELD_Y, FIELD_Z, N_CARS
    from donk.data.physics_tensor import BALL_LOCATION, RIGID_BODY_DIM

    loc = state_uu[:, BALL_LOCATION]
    p = loc[frame]
    near_surface = bool(
        abs(p[0]) > FIELD_X - SURFACE_MARGIN
        or abs(p[1]) > FIELD_Y - SURFACE_MARGIN
        or p[2] < SURFACE_MARGIN
        or p[2] > FIELD_Z - SURFACE_MARGIN
    )
    cars = state_uu[:, RIGID_BODY_DIM:].reshape(len(state_uu), N_CARS, RIGID_BODY_DIM)[..., :3]
    lo = max(frame - 1, 0)
    d = np.linalg.norm(cars[lo : frame + 1] - loc[lo : frame + 1, None, :], axis=-1).min()
    if d <= CONTACT_UU:
        return "car"
    return "arena" if near_surface else "unattributed"
