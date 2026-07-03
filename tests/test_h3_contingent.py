"""H3 contingent-harness tests: silent by default, fact-only nudge on trigger, no substitution.

These pin the three properties that make H3 a *steady-the-bike* harness rather than a
constant rail:
  1. With no failure signal, H3 injects nothing beyond H1-style facts (intervention is 0).
  2. When the model's previous move was a no-op (or output ran away), H3 fires a fact-only
     nudge — and that nudge passes the leak audit.
  3. The non-substitution invariant still holds: an unparseable model never gets an action
     chosen for it; the episode terminates.
"""

import pytest

from self_harness_agent.agent_loop import run_episode
from self_harness_agent.games import available_games, make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.harness.base import StepSignals
from self_harness_agent.leak_audit import audit_texts
from self_harness_agent.model import RandomStubModel

GAMES = available_games()


@pytest.mark.parametrize("name", GAMES)
def test_h3_silent_without_signal(name):
    """First turn (no history) and a healthy previous turn → no intervention."""
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness("h3")

    # No history at all.
    d0 = h.assist(g, obs, [], StepSignals())
    assert d0.triggered is False and d0.hint == ""

    # A previous turn that DID change the board and was short → still silent.
    healthy = StepSignals(prev_action=g.action_space[0], prev_state_changed=True,
                          no_progress_steps=0, prev_raw_len=200)
    d1 = h.assist(g, obs, [{"step": 0}], healthy)
    assert d1.triggered is False


@pytest.mark.parametrize("name", GAMES)
def test_h3_triggers_on_looping_and_is_clean(name):
    """A true loop (box unchanged for several turns + revisiting a state) fires a fact-only
    self-check that contains no banned signal."""
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    bt = "\n".join(obs.state["grid"])
    hist = [{"step": i, "action": g.action_space[0], "reward": -0.1, "board_text": bt,
             "notes": None, "state_hash": "x", "state_changed": False} for i in range(4)]
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=False,
                      no_progress_steps=4, repeat_state=True, prev_raw_len=200)
    d = h.assist(g, obs, hist, sig)
    assert d.triggered is True
    assert "looping" in d.trigger_types
    assert d.hint  # non-empty fact-only self-check
    # The nudge text is harness-authored → must be leak-clean.
    assert audit_texts([d.hint]) == []


@pytest.mark.parametrize("name", GAMES)
def test_h3_long_output_alone_does_not_trigger(name):
    """A long previous output is NOT a trigger: for a thinking model long reasoning is the
    norm (~6.5k chars), not a failure signal. Only no-change behavior triggers an assist."""
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=True,
                      no_progress_steps=0, prev_raw_len=9000)
    d = h.assist(g, obs, [{"step": 0}], sig)
    assert d.triggered is False


@pytest.mark.parametrize("name", GAMES)
def test_h3_injected_text_has_no_leak_when_triggered(name):
    """build_messages under a triggered decision stays leak-clean on the audit surface."""
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness("h3")
    # A realistic one-entry history (the loop always populates these keys).
    hist = [{"step": 0, "action": g.action_space[0], "reward": -0.1, "notes": None,
             "state_hash": "abc", "state_changed": False}]
    sig = StepSignals(prev_action=g.action_space[0], prev_state_changed=False,
                      no_progress_steps=2, prev_raw_len=200)
    decision = h.assist(g, obs, hist, sig)
    injected = h.injected_texts(g, obs, hist, decision)
    assert audit_texts(injected) == []


@pytest.mark.parametrize("name", GAMES)
def test_h3_full_episode_clean_and_eligible(name):
    traj = run_episode(make_game(name), make_harness("h3"),
                       RandomStubModel(seed=2), seed=11, max_steps=30)
    assert traj.num_steps >= 1
    assert traj.leak_hits == []
    assert traj.eligible_for_rl is True
    # Every executed action is model-authored; the harness never substituted one.
    for s in traj.steps:
        if s.executed_action is not None:
            assert s.action_source in {"model", "parse_repair"}


class _GarbageModel:
    def describe(self):
        return "garbage"

    def generate(self, messages, **kw):
        return "nothing meaningful here"


@pytest.mark.parametrize("name", GAMES)
def test_h3_no_substitution(name):
    traj = run_episode(make_game(name), make_harness("h3"),
                       _GarbageModel(), seed=4, max_steps=10)
    assert traj.failure_reason == "unresolved_action"
    assert traj.eligible_for_rl is False
    assert all(s.executed_action is None for s in traj.steps if s.action_source == "invalid")
