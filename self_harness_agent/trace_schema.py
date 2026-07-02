"""Trajectory schema for self_harness_agent.

A trajectory records a full episode at *step granularity*, with enough provenance to
decide — without trusting the runner — whether it is clean enough to train on:

  - who produced each executed action (model / parse-repair / invalid),
  - whether the harness exposed any forbidden signal (teacher / oracle / recommended),
  - and the resulting RL / SFT eligibility (filled in by `leak_audit`).

The schema is JSON-serializable so episodes drop straight into a `.jsonl` corpus.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StepRecord:
    index: int
    obs_state: Any                  # facts shown this turn (board, etc.)
    legal_actions: list[str]
    messages: list[dict]            # exact harness-injected prompt this turn
    raw_output: str                 # model's raw text
    parsed_action: str | None       # token parsed from the model's text
    action_source: str              # "model" | "parse_repair" | "invalid"
    executed_action: str | None     # what was actually applied to the env
    legal: bool                     # was the executed action legal?
    reward: float
    reprompts: int                  # how many re-prompts this turn needed
    # Harness-authored text only (system prompt + board/state/format). This — NOT the
    # full `messages` — is the leak-audit surface, so the model's own re-injected notes
    # and replayed assistant turns are never mistaken for a harness leak.
    injected_texts: list[str] = field(default_factory=list)
    # The model's own notes/scratchpad carried into the next turn (parse-only extracted;
    # None until the model first writes a notes block).
    notes: str | None = None
    # Contingent-intervention provenance (H3). For constant-rail harnesses (H0/H1/H2)
    # `harness_triggered` stays False and `trigger_types`/`hint_text` stay empty; the loop
    # still records the underlying facts (`state_changed`, `state_hash`) for every harness
    # so the H0-vs-H3 distribution-gap comparison has a uniform basis.
    harness_triggered: bool = False
    trigger_types: list[str] = field(default_factory=list)
    hint_text: str = ""
    hint_chars: int = 0
    state_hash: str | None = None       # hash of the board this turn (cycle detection)
    state_changed: bool | None = None   # did THIS turn's executed action change the board?
    info: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    game: str
    harness_id: str
    actor_model: str
    seed: int
    steps: list[StepRecord] = field(default_factory=list)

    # The model that authored the action policy. For step-level decision this IS the
    # actor (every action is a fresh model forward pass); there is no separate policy
    # program. Kept explicit so a future code-writing setup can differ.
    policy_author_model: str | None = None

    total_score: float = 0.0
    total_reward: float = 0.0
    num_steps: int = 0
    terminal: bool = False
    invalid_action_count: int = 0
    failure_reason: str | None = None

    # ---- provenance / eligibility (authoritative source: leak_audit) -------------
    teacher_visible: bool = False
    oracle_visible: bool = False
    recommended_action_visible: bool = False
    action_source: str = "model"        # episode-level summary of executed actions
    eligible_for_rl: bool = False
    eligible_for_sft: bool = False
    leak_hits: list = field(default_factory=list)

    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def save_jsonl(trajectories: list[Trajectory], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(traj.to_json() + "\n")


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
