"""Harness non-substitution tests.

  - h1 / h3 / h3r inject NO forbidden signal (they are facts/mirror only).
  - h2 is the deliberate cheat: it DOES inject a recommended move, so the leak audit MUST
    flag it (that is its whole job as the off-policy negative control).
  - the scaffold harnesses surface the currently-legal actions.
"""

import pytest

from self_harness_agent.games import available_games, make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.leak_audit import audit_messages

GAMES = available_games()
CLEAN_HARNESSES = ["h1", "h3", "h3r"]


@pytest.mark.parametrize("name", GAMES)
@pytest.mark.parametrize("harness_id", CLEAN_HARNESSES)
def test_injected_text_has_no_leak(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness(harness_id)
    messages = h.build_messages(g, obs, history=[])
    assert audit_messages(messages) == []


@pytest.mark.parametrize("name", GAMES)
def test_h2_cheat_injects_a_flagged_leak(name):
    """h2 = oracle negative: the solver's move is injected, so the audit must catch it."""
    g = make_game(name)
    obs = g.reset(seed=5)
    messages = make_harness("h2").build_messages(g, obs, history=[])
    hits = audit_messages(messages)
    assert hits, "h2 must inject a recommended/solver signal for the leak gate to catch"
    assert any(h["label"] in ("recommended_action", "solver") for h in hits)


@pytest.mark.parametrize("name", GAMES)
@pytest.mark.parametrize("harness_id", CLEAN_HARNESSES)
def test_scaffold_harnesses_expose_legal_actions(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    text = " ".join(m["content"] for m in make_harness(harness_id).build_messages(g, obs, [])).lower()
    assert "currently legal actions" in text


@pytest.mark.parametrize("name", GAMES)
def test_no_recommendation_words_in_clean_harnesses(name):
    g = make_game(name)
    obs = g.reset(seed=5)
    for harness_id in CLEAN_HARNESSES:
        text = " ".join(
            m["content"] for m in make_harness(harness_id).build_messages(g, obs, [])
        ).lower()
        for bad in ("recommended action", "best move", "you should play"):
            assert bad not in text
