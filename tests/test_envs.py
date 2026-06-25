"""Env contract tests: determinism, legality, simulate purity, and no solver code."""

import ast
import copy
import os

import pytest

from self_harness_agent.games import available_games, make_game

GAMES = available_games()


@pytest.mark.parametrize("name", GAMES)
def test_reset_is_deterministic(name):
    a = make_game(name).reset(seed=123)
    b = make_game(name).reset(seed=123)
    assert a.state == b.state
    assert a.legal_actions == b.legal_actions


@pytest.mark.parametrize("name", GAMES)
def test_legal_actions_subset_of_space(name):
    g = make_game(name)
    obs = g.reset(seed=1)
    assert set(obs.legal_actions).issubset(set(g.action_space))
    assert len(obs.legal_actions) >= 1


@pytest.mark.parametrize("name", GAMES)
def test_step_rejects_unknown_action(name):
    g = make_game(name)
    g.reset(seed=1)
    with pytest.raises(ValueError):
        g.step("definitely_not_an_action")


@pytest.mark.parametrize("name", GAMES)
def test_step_advances(name):
    g = make_game(name)
    obs = g.reset(seed=2)
    action = obs.legal_actions[0]
    before = copy.deepcopy(obs.state)
    result = g.step(action)
    # Something observable changed: state, score, or step count.
    assert (result.obs.state != before) or (result.obs.steps == obs.steps + 1)


@pytest.mark.parametrize("name", GAMES)
def test_simulate_is_pure(name):
    g = make_game(name)
    obs = g.reset(seed=3)
    snapshot = copy.deepcopy(g.current_observation().state)
    _ = g.simulate(obs, obs.legal_actions[0])
    assert g.current_observation().state == snapshot  # live state untouched


def test_no_solver_code_in_envs():
    """No env defines search/planning functions or imports search machinery.

    AST-based so that docstrings saying 'no solver / no BFS' don't false-positive.
    """
    import self_harness_agent.games as games_pkg

    games_dir = os.path.dirname(games_pkg.__file__)
    # Exact, underscore-token matches so legitimate names like `_resolve` (contains
    # "solve") or `_is_goal_state` are not false-positives. We are looking for actual
    # search/planning entry points, not substrings.
    banned_name_tokens = {
        "solve", "solver", "plan", "planner", "bfs", "dfs", "astar", "dijkstra",
        "expectimax", "minimax", "best", "optimal", "oracle", "teacher",
        "recommend", "heuristic", "search",
    }
    banned_imports = {"heapq"}

    for fn in os.listdir(games_dir):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(games_dir, fn), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                tokens = set(node.name.lower().split("_"))
                bad = tokens & banned_name_tokens
                assert not bad, f"{fn}: suspicious function name {node.name!r} ({bad})"
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name not in banned_imports, f"{fn}: imports {a.name}"
            if isinstance(node, ast.ImportFrom):
                assert node.module not in banned_imports, f"{fn}: imports from {node.module}"
