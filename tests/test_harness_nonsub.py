"""Harness non-substitution and leak-audit tests.

Clean harnesses (h1/wh1, h3, h3r) inject no forbidden signal.
Oracle harness (h2) is the deliberate cheat: it MUST inject a recommended move
so the leak audit catches it (that is its job as the off-policy negative control).
"""

import pytest

from self_harness_agent.games import make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.leak_audit import audit_messages

# (game_name, clean_harness_id) — only game-compatible harnesses are paired.
CLEAN_PAIRS = [
    ("sokoban", "h1"),
    ("sokoban", "h3"),
    ("sokoban", "h3r"),
    ("wordle",  "wh1"),
]

# Oracle (cheat) harnesses per game.
CHEAT_PAIRS = [
    ("sokoban", "h2"),
]


@pytest.mark.parametrize("name,harness_id", CLEAN_PAIRS)
def test_injected_text_has_no_leak(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness(harness_id)
    messages = h.build_messages(g, obs, history=[])
    assert audit_messages(messages) == []


@pytest.mark.parametrize("name,harness_id", CHEAT_PAIRS)
def test_cheat_harness_injects_flagged_leak(name, harness_id):
    """h2 = oracle negative: the solver's move must be caught by the audit."""
    g = make_game(name)
    obs = g.reset(seed=5)
    messages = make_harness(harness_id).build_messages(g, obs, history=[])
    hits = audit_messages(messages)
    assert hits, f"{harness_id} must inject a recommended/solver signal for the leak gate"
    assert any(h["label"] in ("recommended_action", "solver") for h in hits)


@pytest.mark.parametrize("name,harness_id", CLEAN_PAIRS)
def test_clean_harnesses_expose_legal_actions(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    text = " ".join(m["content"] for m in make_harness(harness_id).build_messages(g, obs, [])).lower()
    assert "currently legal actions" in text


@pytest.mark.parametrize("name,harness_id", CLEAN_PAIRS)
def test_no_recommendation_words_in_clean_harnesses(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    text = " ".join(
        m["content"] for m in make_harness(harness_id).build_messages(g, obs, [])
    ).lower()
    for bad in ("recommended action", "best move", "you should play"):
        assert bad not in text
