"""self_harness_agent: a clean, no-leak, step-level self-harness substrate.

Phase 1 builds the agent + swappable harness + leak-audited trajectories used as the
shared base for harness (meta-harness) and model (SFT/RL) co-evolution.
"""

from .agent_loop import run_episode
from .games import available_games, make_game
from .harness import available_harnesses, make_harness
from .leak_audit import audit_trajectory, find_hits
from .trace_schema import StepRecord, Trajectory, save_jsonl

__all__ = [
    "run_episode",
    "make_game",
    "available_games",
    "make_harness",
    "available_harnesses",
    "audit_trajectory",
    "find_hits",
    "Trajectory",
    "StepRecord",
    "save_jsonl",
]
