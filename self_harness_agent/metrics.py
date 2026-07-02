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


def _step_field(step, name, default=None):
    """Read a StepRecord field whether `step` is a dataclass or a loaded-from-jsonl dict."""
    if hasattr(step, name):
        return getattr(step, name)
    if isinstance(step, dict):
        return step.get(name, default)
    return default


# A near-context-limit output (~16k-token serve cap ≈ 12k+ chars) is a genuine runaway. This
# is an OBSERVATION-ONLY threshold; H3 no longer triggers on output length (a thinking model's
# normal output is ~6.5k chars — see harness/h3.py). Set well above that normal band so the
# metric flags real token blow-ups, not ordinary long reasoning.
_RUNAWAY_CHARS = 12000


def _intervention_facts(trajs: list) -> dict:
    """Distribution-gap / steady-the-bike facts, aggregated over a condition's episodes.

    These turn "the harness only helps when needed" from a claim into numbers:
      - intervention_rate: fraction of steps where the harness injected a nudge. Low == the
        composite policy pi_h stayed close to the bare policy pi_0 (small distribution gap).
      - hint_char_ratio: harness-authored hint chars / total model-output chars — the textual
        footprint of the assist.
      - raw_output_explosion_rate: fraction of steps whose model output blew past the runaway
        threshold (a genuine token blow-up, not ordinary long reasoning).
      - no_progress_step_rate: fraction of executed steps that did not change the board.
      - action_substitution_rate: fraction of executed actions NOT authored by the model.
        Structurally 0 here (the loop terminates instead of substituting); kept as a guarded
        invariant, not a knob to optimize.
    """
    total_steps = triggered = hint_chars = raw_chars = explosions = 0
    executed = no_change = substituted = 0
    for t in trajs:
        for s in t.steps:
            total_steps += 1
            if _step_field(s, "harness_triggered", False):
                triggered += 1
            hint_chars += int(_step_field(s, "hint_chars", 0) or 0)
            raw_len = len(_step_field(s, "raw_output", "") or "")
            raw_chars += raw_len
            if raw_len > _RUNAWAY_CHARS:
                explosions += 1
            if _step_field(s, "executed_action", None) is not None:
                executed += 1
                if _step_field(s, "action_source", "model") not in ("model", "parse_repair"):
                    substituted += 1
                if _step_field(s, "state_changed", None) is False:
                    no_change += 1
    denom = float(total_steps) if total_steps else 1.0
    return {
        "intervention_rate": triggered / denom,
        "hint_char_ratio": hint_chars / float(raw_chars) if raw_chars else 0.0,
        "raw_output_explosion_rate": explosions / denom,
        "no_progress_step_rate": no_change / float(executed) if executed else 0.0,
        "action_substitution_rate": substituted / float(executed) if executed else 0.0,
        "mean_raw_output_chars": raw_chars / denom,
    }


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
    # Contingent-assist / distribution-gap facts (meaningful for H3; ~0 for H0/H1, and for
    # H2 the intervention_rate is 0 by construction since H2 never calls the assist path).
    report.update(_intervention_facts(trajs))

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
