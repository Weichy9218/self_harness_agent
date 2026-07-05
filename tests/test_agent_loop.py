"""Agent-loop tests: clean episodes are train-eligible; non-substitution invariant holds."""

import pytest

from self_harness_agent.agent_loop import LoopConfig, run_episode
from self_harness_agent.games import available_games, default_harness, make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.model import RandomStubModel, StubModel
from self_harness_agent.model.stub import _extract_choices

GAMES = available_games()
GAME_HARNESS_PAIRS = [(g, default_harness(g)) for g in GAMES]
ALLOWED_SOURCES = {"model", "parse_repair"}

# The stub reads its next action out of the vocabulary the harness lists inline. wh1
# (wordle) intentionally no longer dumps its ~380-word vocab (elicitability fix), so the
# vocab-reading stub cannot produce an in-vocab guess and cannot exercise the wordle
# happy path. Wordle is still covered by the non-substitution test below and test_envs.
STUB_PLAYABLE_PAIRS = [(g, h) for g, h in GAME_HARNESS_PAIRS if g != "wordle"]


@pytest.mark.parametrize("name,harness_id", STUB_PLAYABLE_PAIRS)
@pytest.mark.parametrize("model_name", ["stub:first", "stub:random"])
def test_episode_is_clean_and_eligible(name, harness_id, model_name):
    model = StubModel() if model_name == "stub:first" else RandomStubModel(seed=2)
    traj = run_episode(make_game(name), make_harness(harness_id), model, seed=11, max_steps=30)

    assert traj.num_steps >= 1
    assert traj.actor_model == model.describe()
    assert traj.leak_hits == []
    for step in traj.steps:
        if step.executed_action is not None:
            assert step.action_source in ALLOWED_SOURCES
            assert step.executed_action == step.parsed_action
    assert traj.eligible_for_rl is True
    assert traj.action_source == "model"
    assert traj.failure_reason in (None, "max_steps", "unresolved_action")


class _GarbageModel:
    """Never emits a valid action token — probes the non-substitution invariant."""

    def describe(self):
        return "garbage"

    def generate(self, messages, **kw):
        return "I am unsure and will say nothing meaningful."


@pytest.mark.parametrize("name,harness_id", GAME_HARNESS_PAIRS)
def test_no_substitution_on_unparseable_output(name, harness_id):
    traj = run_episode(
        make_game(name), make_harness(harness_id), _GarbageModel(), seed=4, max_steps=10
    )
    assert traj.invalid_action_count >= 1
    assert traj.failure_reason == "unresolved_action"
    assert all(s.executed_action is None for s in traj.steps if s.action_source == "invalid")
    assert traj.eligible_for_rl is False
    assert traj.action_source == "contaminated"


def test_history_grows_across_steps():
    traj = run_episode(
        make_game("sokoban"), make_harness("h1"),
        RandomStubModel(seed=3), seed=9, max_steps=25,
    )
    assert traj.num_steps >= 2


def test_tool_calls_recorded_in_step():
    """Tool call list is always present in StepRecord (empty when no tools exposed)."""
    traj = run_episode(
        make_game("sokoban"), make_harness("h1"),
        RandomStubModel(seed=5), seed=7, max_steps=5,
    )
    for step in traj.steps:
        assert hasattr(step, "tool_calls")
        assert isinstance(step.tool_calls, list)


class _ThinkNotesModel:
    """Emits reasoning + </think> + Action + <notes>, in the REAL reasoning-model format where
    the chat template consumed the opening <think> so only the CLOSING tag is present. Exercises
    think-stripping (private reasoning must not persist across turns) and note carry-forward (the
    <notes> ride forward as the model's own memory and stay OUT of the leak surface)."""

    SECRET = "private reasoning that must never persist across turns"
    NOTE = "plan: send box to target A"

    def describe(self) -> str:
        return "think-notes-stub"

    def generate(self, messages: list[dict], **overrides) -> str:
        choices = _extract_choices(messages)
        pick = choices[0] if choices else "up"
        # No opening <think> (consumed by the template); reasoning then </think> then the answer.
        return f"{self.SECRET}\nso I will move.</think>\nAction: {pick}\n<notes>{self.NOTE}</notes>"


def _assistant_text(step) -> str:
    return "\n".join(m["content"] for m in step.messages if m.get("role") == "assistant")


def _user_text(step) -> str:
    return "\n".join(m["content"] for m in step.messages if m.get("role") == "user")


def test_think_stripped_from_context_but_kept_in_trace():
    """Carried conversation drops the chain-of-thought; the trace's raw_output keeps it."""
    traj = run_episode(
        make_game("sokoban"), make_harness("h1"), _ThinkNotesModel(),
        seed=11, max_steps=6,
    )
    assert traj.num_steps >= 2
    for step in traj.steps:
        # Full reasoning is preserved in the trace for later SFT.
        assert _ThinkNotesModel.SECRET in step.raw_output
        assert "</think>" in step.raw_output
        # ...but never carried into the conversation fed back to the model.
        assert _ThinkNotesModel.SECRET not in _assistant_text(step)
        assert "</think>" not in _assistant_text(step)


def test_notes_carry_forward_and_excluded_from_leak_surface():
    """The model's <notes> are extracted, re-injected next turn as its memory, and kept out
    of injected_texts so the leak audit never flags the model's own phrasing."""
    traj = run_episode(
        make_game("sokoban"), make_harness("h1"), _ThinkNotesModel(),
        seed=11, max_steps=6,
    )
    # Notes extracted onto each step.
    assert all(s.notes == _ThinkNotesModel.NOTE for s in traj.steps)
    # From step 1 on, the previous turn's notes are re-injected into the user turn...
    for step in traj.steps[1:]:
        assert _ThinkNotesModel.NOTE in _user_text(step)
        # ...but are NOT in the harness-authored leak surface.
        assert all(_ThinkNotesModel.NOTE not in t for t in step.injected_texts)
    # Model notes never trip the leak audit; the h1 episode stays clean and trainable.
    assert traj.leak_hits == []
    assert traj.eligible_for_rl is True


def test_strip_think_can_be_disabled_via_config():
    """LoopConfig(strip_think=False) keeps the full reasoning in the carried context (debug)."""
    traj = run_episode(
        make_game("sokoban"), make_harness("h1"), _ThinkNotesModel(),
        seed=11, max_steps=4, cfg=LoopConfig(strip_think=False),
    )
    later = [s for s in traj.steps if s.index >= 1]
    assert later and any(_ThinkNotesModel.SECRET in _assistant_text(s) for s in later)
