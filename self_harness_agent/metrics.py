"""Verify / metrics aggregation.

Reports performance and trajectory-quality facts only. It deliberately never emits a
"best action", a ranking, or any planning signal — the verifier observes, it does not
coach. Output is meant for the raw-vs-H0+ comparison and for downstream data filtering.
"""

from __future__ import annotations

import statistics
from typing import Iterable

from .trace_schema import Trajectory


def _last_info(traj: Trajectory) -> dict:
    return traj.steps[-1].info if traj.steps else {}


def _is_solved(traj: Trajectory) -> bool:
    return bool(_last_info(traj).get("solved", False))


def _mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else 0.0


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else 0.0


def aggregate(trajectories: Iterable[Trajectory], game: str | None = None) -> dict:
    trajs = list(trajectories)
    n = len(trajs)
    if n == 0:
        return {"n_episodes": 0}

    scores = [t.total_score for t in trajs]
    rewards = [t.total_reward for t in trajs]
    steps = [t.num_steps for t in trajs]
    invalids = [t.invalid_action_count for t in trajs]
    game = game or trajs[0].game

    report = {
        "game": game,
        "harness_id": trajs[0].harness_id,
        "actor_model": trajs[0].actor_model,
        "n_episodes": n,
        "mean_score": _mean(scores),
        "median_score": _median(scores),
        "mean_reward": _mean(rewards),
        "median_reward": _median(rewards),
        "mean_steps": _mean([float(s) for s in steps]),
        "invalid_action_total": int(sum(invalids)),
        "mean_invalid_per_episode": _mean([float(i) for i in invalids]),
        "solve_rate": _mean([1.0 if _is_solved(t) else 0.0 for t in trajs]),
        # trajectory-quality facts
        "eligible_for_rl_rate": _mean([1.0 if t.eligible_for_rl else 0.0 for t in trajs]),
        "eligible_for_sft_rate": _mean([1.0 if t.eligible_for_sft else 0.0 for t in trajs]),
        "leak_rate": _mean([1.0 if t.leak_hits else 0.0 for t in trajs]),
        "contaminated_rate": _mean([1.0 if t.action_source != "model" else 0.0 for t in trajs]),
    }

    # Game-specific summary facts.
    if game == "2048":
        report["mean_max_tile"] = _mean([float(_last_info(t).get("max_tile", 0)) for t in trajs])
    elif game == "tetris":
        report["mean_lines_cleared"] = _mean(
            [float(_last_info(t).get("lines_cleared", 0)) for t in trajs]
        )

    # A few failure cases (facts only — seed + why it ended + score), no suggestions.
    failures = []
    for t in trajs:
        if not _is_solved(t) or t.invalid_action_count > 0:
            failures.append({
                "seed": t.seed,
                "failure_reason": t.failure_reason,
                "score": t.total_score,
                "steps": t.num_steps,
                "invalid_actions": t.invalid_action_count,
            })
    report["failure_cases"] = failures[:10]
    report["n_failures"] = len(failures)
    return report
