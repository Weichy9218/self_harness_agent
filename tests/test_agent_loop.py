"""Agent-loop tests: clean episodes train-eligible; non-substitution invariant holds."""

import pytest

from self_harness_agent.agent_loop import run_episode
from self_harness_agent.games import available_games, make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.model import RandomStubModel, StubModel

GAMES = available_games()
ALLOWED_SOURCES = {"model", "parse_repair"}


@pytest.mark.parametrize("name", GAMES)
@pytest.mark.parametrize("model_name", ["stub:first", "stub:random"])
def test_episode_is_clean_and_eligible(name, model_name):
    model = StubModel() if model_name == "stub:first" else RandomStubModel(seed=2)
    traj = run_episode(make_game(name), make_harness("h0plus"), model, seed=11, max_steps=30)

    assert traj.num_steps >= 1
    assert traj.actor_model == model.describe()
    assert traj.leak_hits == []
    # Every *executed* action was model-authored (parse-repair counts as model-authored).
    for step in traj.steps:
        if step.executed_action is not None:
            assert step.action_source in ALLOWED_SOURCES
            assert step.executed_action == step.parsed_action
    assert traj.eligible_for_rl is True
    assert traj.action_source == "model"
    assert traj.failure_reason in (None, "max_steps", "unresolved_action")


class _GarbageModel:
    """Never emits a valid action token — used to probe the non-substitution rule."""

    def describe(self):
        return "garbage"

    def generate(self, messages, **kw):
        return "I am unsure and will say nothing meaningful."


@pytest.mark.parametrize("name", GAMES)
def test_no_substitution_on_unparseable_output(name):
    traj = run_episode(make_game(name), make_harness("h0plus"),
                       _GarbageModel(), seed=4, max_steps=10)
    # The loop must NOT have invented a legal action to keep going.
    assert traj.invalid_action_count >= 1
    assert traj.failure_reason == "unresolved_action"
    assert all(s.executed_action is None for s in traj.steps if s.action_source == "invalid")
    # No executed model action -> not eligible for training.
    assert traj.eligible_for_rl is False
    assert traj.action_source == "contaminated"


def test_history_grows_across_steps():
    # h0plus surfaces recent outcomes; ensure multi-step episodes actually progress.
    traj = run_episode(make_game("tetris"), make_harness("h0plus"),
                       RandomStubModel(seed=3), seed=9, max_steps=25)
    assert traj.num_steps >= 2
