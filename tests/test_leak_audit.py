"""Leak-audit tests: banned markers are caught; clean text passes; flags propagate."""

import pytest

from self_harness_agent.agent_loop import run_episode
from self_harness_agent.games import make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.leak_audit import audit_trajectory, find_hits
from self_harness_agent.model import RandomStubModel
from self_harness_agent.trace_schema import StepRecord, Trajectory

LEAKY = [
    "Recommended action: up",
    "The best move is left.",
    "Suggested move: rotate",
    "optimal path: down, down",
    "teacher_action = drop",
    "The oracle says push right.",
    "Use the planner output below.",
    "expectimax value 3.2",
    "Ranked effective swaps: ...",
    "you should play left",
]

CLEAN = [
    "Board:\n....\nReply with a single action word (one of: up, down, left, right).",
    "The harness gives you facts only, not hints.",
    "Currently legal actions: up, left",
    "Rules: tiles slide and merge.",
]


@pytest.mark.parametrize("text", LEAKY)
def test_leaky_text_is_flagged(text):
    assert find_hits(text), f"expected a hit in: {text!r}"


@pytest.mark.parametrize("text", CLEAN)
def test_clean_text_passes(text):
    assert find_hits(text) == [], f"unexpected hit in: {text!r}"


def test_audit_marks_leaky_trajectory_ineligible():
    traj = Trajectory(game="2048", harness_id="h0plus", actor_model="x", seed=0)
    traj.steps.append(StepRecord(
        index=0, obs_state={}, legal_actions=["up"],
        messages=[{"role": "user", "content": "Recommended action: up"}],
        raw_output="Action: up", parsed_action="up", action_source="model",
        executed_action="up", legal=True, reward=1.0, reprompts=0, info={},
    ))
    audit_trajectory(traj)
    assert traj.recommended_action_visible is True
    assert traj.leak_hits
    assert traj.eligible_for_rl is False
    assert traj.eligible_for_sft is False


def test_clean_episode_is_eligible():
    traj = run_episode(make_game("2048"), make_harness("h0plus"),
                       RandomStubModel(seed=1), seed=7, max_steps=20)
    assert traj.leak_hits == []
    assert traj.eligible_for_rl is True
    assert traj.action_source == "model"
