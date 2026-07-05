"""Trajectory schema for self_harness_agent.

A trajectory records a full episode at step granularity, with enough provenance to
decide — without trusting the runner — whether it is clean enough to train on:

  - who produced each executed action (model / parse-repair / invalid),
  - what tools the model called this turn and what results they returned,
  - whether the harness exposed any forbidden signal (teacher / oracle / recommended),
  - the resulting RL / SFT eligibility (filled in by leak_audit).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StepRecord:
    index: int
    obs_state: Any                  # game state facts shown this turn
    legal_actions: list[str]
    messages: list[dict]            # full conversation at the point of this decision
    raw_output: str                 # model's final raw text (after any tool rounds)
    parsed_action: str | None       # token parsed from the model's text
    action_source: str              # "model" | "parse_repair" | "invalid"
    executed_action: str | None     # what was actually applied to the env
    legal: bool                     # was the executed action legal?
    reward: float
    reprompts: int                  # re-prompts needed to get a valid action format
    # Harness-authored text only (system prompt + board/state/format instructions).
    # This — NOT the full messages — is the leak_audit surface, so the model's own
    # re-injected notes and prior assistant turns are never mistaken for a harness leak.
    injected_texts: list[str] = field(default_factory=list)
    # Tool calls made by the model during the think+tool phase of this turn.
    # Each entry: {"tool": name, "args": args_string, "result": result_text}
    tool_calls: list[dict] = field(default_factory=list)
    # Model's notes/scratchpad carried into the next turn (parse-only; None until written).
    notes: str | None = None
    # Contingent-intervention provenance (H3 / H3r). Constant-rail harnesses leave
    # harness_triggered=False and trigger_types/hint_text empty; the loop still records
    # state_changed and state_hash for every harness to give a uniform comparison basis.
    harness_triggered: bool = False
    trigger_types: list[str] = field(default_factory=list)
    hint_text: str = ""
    hint_chars: int = 0
    state_hash: str | None = None       # hash of the game state this turn
    state_changed: bool | None = None   # did this turn's executed action change state?
    info: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    game: str
    harness_id: str
    actor_model: str
    seed: int
    steps: list[StepRecord] = field(default_factory=list)

    # The model that authored the action policy. For step-level decisions this IS the
    # actor (every action is a fresh forward pass). Kept explicit so a future code-writing
    # setup (where a separate model writes the policy program) can differ.
    policy_author_model: str | None = None

    total_score: float = 0.0
    total_reward: float = 0.0
    num_steps: int = 0
    terminal: bool = False
    invalid_action_count: int = 0
    failure_reason: str | None = None

    # Provenance / eligibility (authoritative source: leak_audit).
    teacher_visible: bool = False
    oracle_visible: bool = False
    recommended_action_visible: bool = False
    action_source: str = "model"        # episode-level summary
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
