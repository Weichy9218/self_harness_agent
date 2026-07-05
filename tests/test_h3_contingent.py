"""H3 contingent-harness tests (Sokoban). Pins three properties:
  1. Silent by default (no intervention without a failure signal).
  2. Fact-only nudge on trigger — passes leak audit.
  3. Non-substitution: unparseable model terminates the episode.

Scope: H3 is Sokoban-specific. Wordle will have its own H3_Wordle tests.
"""

import pytest

from self_harness_agent.agent_loop import run_episode
from self_harness_agent.games import make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.harness.base import StepSignals
from self_harness_agent.leak_audit import audit_texts
from self_harness_agent.model import RandomStubModel

GAME = "sokoban"


def test_h3_silent_without_signal():
    """First turn (no history) and a healthy previous turn give no intervention."""
    g = make_game(GAME)
    obs = g.reset(seed=5)
    h = make_harness("h3")

    d0 = h.assist(g, obs, [], StepSignals())
    assert d0.triggered is False and d0.hint == ""

    healthy = StepSignals(prev_action=g.action_space[0], prev_state_changed=True,
                          no_progress_steps=0, prev_raw_len=200)
    d1 = h.assist(g, obs, [{"step": 0}], healthy)
    assert d1.triggered is False


def test_h3_triggers_on_looping_and_is_clean():
    """True loop fires a fact-only self-check with no banned signal."""
    g = make_game(GAME)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    bt = "\n".join(obs.state["grid"])
    hist = [{"step": i, "action": g.action_space[0], "reward": -0.1,
             "board_text": bt, "notes": None, "state_hash": "x",
             "state_changed": False} for i in range(4)]
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=False,
                      no_progress_steps=4, repeat_state=True, prev_raw_len=200)
    d = h.assist(g, obs, hist, sig)
    assert d.triggered is True
    assert "looping" in d.trigger_types
    assert d.hint
    assert audit_texts([d.hint]) == []


def test_h3_long_output_alone_does_not_trigger():
    """Long previous output alone is not a trigger (thinking models are verbose)."""
    g = make_game(GAME)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=True,
                      no_progress_steps=0, prev_raw_len=9000)
    d = h.assist(g, obs, [{"step": 0}], sig)
    assert d.triggered is False


def test_h3_injected_text_has_no_leak_when_triggered():
    """build_messages under a triggered decision is leak-clean."""
    g = make_game(GAME)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    hist = [{"step": 0, "action": g.action_space[0], "reward": -0.1,
             "notes": None, "state_hash": "abc", "state_changed": False}]
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=False,
                      no_progress_steps=2, prev_raw_len=200)
    decision = h.assist(g, obs, hist, sig)
    injected = h.injected_texts(g, obs, hist, decision)
    assert audit_texts(injected) == []


def test_h3_full_episode_clean_and_eligible():
    traj = run_episode(make_game(GAME), make_harness("h3"),
                       RandomStubModel(seed=2), seed=11, max_steps=30)
    assert traj.num_steps >= 1
    assert traj.leak_hits == []
    assert traj.eligible_for_rl is True
    for s in traj.steps:
        if s.executed_action is not None:
            assert s.action_source in {"model", "parse_repair"}


class _GarbageModel:
    def describe(self):
        return "garbage"
    def generate(self, messages, **kw):
        return "nothing meaningful here"


def test_h3_no_substitution():
    traj = run_episode(make_game(GAME), make_harness("h3"),
                       _GarbageModel(), seed=4, max_steps=10)
    assert traj.failure_reason == "unresolved_action"
    assert traj.eligible_for_rl is False
