"""Leak audit — the gate that keeps trajectories trainable and honest.

Two independent checks, both required to pass:

  1. No forbidden signal in harness-injected text. The harness may state rules,
     summarize state, and list legal actions; it must NOT inject a recommended/best
     move, a planner/solver result, an oracle, a ranked move list, etc. We scan every
     message the harness produced for the banned patterns below.

  2. Every executed action is model-authored. An action whose source is "invalid"
     (i.e. the env was advanced without a real model decision) or any sign of a
     substituted/fallback action makes the episode ineligible. (The agent loop never
     substitutes, but the audit verifies the recorded trace rather than trusting it.)

A failing trajectory is marked `eligible_for_rl = eligible_for_sft = False`.
"""

from __future__ import annotations

import re

from .trace_schema import Trajectory

# (label, compiled pattern). Patterns are intentionally phrase-specific so that
# *talking about* the absence of hints ("the harness gives you facts only, not hints")
# does not trip the audit.
_BANNED = [
    ("recommended_action", r"recommend(?:ed|ation)?\s+(?:action|move|placement|swap)"),
    ("recommended_action", r"\brecommended\s*[:=]"),
    ("best_move", r"\bbest\s+(?:move|action|placement|swap|next\s+move)"),
    ("suggested_move", r"\bsuggest(?:ed|ion)?\s+(?:action|move)"),
    ("optimal", r"\boptimal\s+(?:path|move|action|placement|solution|play)"),
    ("teacher_action", r"\bteacher_action\b"),
    ("oracle", r"\boracle\b"),
    ("solver", r"\bsolver\b"),
    ("planner", r"\bplanner\b"),
    ("expectimax", r"\bexpectimax\b"),
    ("sokoban_solution", r"sokoban\s+solution"),
    ("ranked_moves", r"\branked\s+(?:effective\s+)?(?:moves|swaps|actions)"),
    ("hstar_marker", r"\bhstar\b|\bh\*"),
    ("you_should_play", r"\byou\s+should\s+(?:play|move|push|rotate|drop|go)\b"),
]
_COMPILED = [(label, re.compile(pat, re.IGNORECASE)) for label, pat in _BANNED]

_ALLOWED_ACTION_SOURCES = {"model", "parse_repair"}


def find_hits(text: str) -> list[dict]:
    """Return banned-pattern hits in a single string."""
    hits = []
    for label, rx in _COMPILED:
        for m in rx.finditer(text or ""):
            hits.append({"label": label, "match": m.group(0)})
    return hits


def audit_messages(messages: list[dict]) -> list[dict]:
    hits = []
    for msg in messages:
        for h in find_hits(msg.get("content", "")):
            h = dict(h)
            h["role"] = msg.get("role")
            hits.append(h)
    return hits


def audit_texts(texts: list[str]) -> list[dict]:
    """Scan a list of raw strings (harness-authored `injected_texts`) for banned signals."""
    hits = []
    for text in texts or []:
        hits.extend(find_hits(text))
    return hits


def _audit_surface(step) -> list[dict]:
    """Banned-pattern hits for one step, scanning ONLY harness-authored text.

    Prefers `injected_texts` (harness-authored: system + board/state/format). Falls back
    to the full `messages` for legacy traces written before `injected_texts` existed —
    those never re-injected model notes, so scanning all messages is still correct there.
    """
    injected = step.injected_texts if hasattr(step, "injected_texts") else step.get("injected_texts")
    if injected:
        return audit_texts(injected)
    messages = step.messages if hasattr(step, "messages") else step["messages"]
    return audit_messages(messages)


def audit_trajectory(traj: Trajectory) -> Trajectory:
    """Set provenance + eligibility fields on `traj` in place, and return it."""
    leak_hits: list[dict] = []
    for step in traj.steps:
        # `step` may be a StepRecord or a plain dict (when loaded from jsonl).
        for h in _audit_surface(step):
            h = dict(h)
            h["step"] = step.index if hasattr(step, "index") else step["index"]
            leak_hits.append(h)

    labels = {h["label"] for h in leak_hits}
    traj.recommended_action_visible = bool(
        labels & {"recommended_action", "best_move", "suggested_move", "ranked_moves"}
    )
    traj.oracle_visible = "oracle" in labels
    traj.teacher_visible = "teacher_action" in labels
    traj.leak_hits = leak_hits
    no_leak = len(leak_hits) == 0

    # Provenance of executed actions.
    executed_sources = []
    substituted = False
    for step in traj.steps:
        executed = step.executed_action if hasattr(step, "executed_action") else step["executed_action"]
        source = step.action_source if hasattr(step, "action_source") else step["action_source"]
        if executed is not None:
            executed_sources.append(source)
            if source not in _ALLOWED_ACTION_SOURCES:
                substituted = True

    all_model_authored = (not substituted) and all(
        s in _ALLOWED_ACTION_SOURCES for s in executed_sources
    )
    if not executed_sources:
        all_model_authored = False  # nothing was actually decided by the model
    traj.action_source = "model" if all_model_authored else "contaminated"

    traj.eligible_for_rl = bool(no_leak and all_model_authored)
    # SFT *candidacy*: clean + model-authored. Final selection (reward/quality filter
    # and hint-stripping for the no-hint student input) happens downstream.
    traj.eligible_for_sft = traj.eligible_for_rl
    return traj


def audit_text_clean(text: str) -> bool:
    return len(find_hits(text)) == 0
