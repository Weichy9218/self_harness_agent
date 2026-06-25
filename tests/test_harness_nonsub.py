"""Harness non-substitution tests: H0+ and raw inject no forbidden signal."""

import pytest

from self_harness_agent.games import available_games, make_game
from self_harness_agent.harness import make_harness
from self_harness_agent.leak_audit import audit_messages

GAMES = available_games()


@pytest.mark.parametrize("name", GAMES)
@pytest.mark.parametrize("harness_id", ["raw", "h0plus"])
def test_injected_text_has_no_leak(name, harness_id):
    g = make_game(name)
    obs = g.reset(seed=5)
    h = make_harness(harness_id)
    messages = h.build_messages(g, obs, history=[])
    assert audit_messages(messages) == []


@pytest.mark.parametrize("name", GAMES)
def test_h0plus_exposes_legal_raw_does_not(name):
    g = make_game(name)
    obs = g.reset(seed=5)
    raw_text = " ".join(m["content"] for m in make_harness("raw").build_messages(g, obs, []))
    h0_text = " ".join(m["content"] for m in make_harness("h0plus").build_messages(g, obs, []))
    assert "legal actions" not in raw_text.lower()
    assert "currently legal actions" in h0_text.lower()


@pytest.mark.parametrize("name", GAMES)
def test_no_recommendation_words(name):
    g = make_game(name)
    obs = g.reset(seed=5)
    for harness_id in ("raw", "h0plus"):
        text = " ".join(
            m["content"] for m in make_harness(harness_id).build_messages(g, obs, [])
        ).lower()
        for bad in ("recommended action", "best move", "you should play"):
            assert bad not in text
