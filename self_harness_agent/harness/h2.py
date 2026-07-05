"""H2 — the cheat / oracle negative control ("map, not mirror").

H2 exists to make one claim FALSIFIABLE: that injecting the *answer* into the context does not
internalize. It runs a BFS solver over the (player, boxes) state and tells the model the next
move on the shortest solution path — `Recommended action: <move>`. A model that can read only
needs to copy it to score, so H2 lifts the solve-rate cheaply — but the decision now lives in
the harness, not the model's tokens: the trajectory is off-policy and strip-the-harness leaves
`stuck-state → good-move` with no model-authored reasoning to supervise.

This is the deliberate violation of non-substitution. `leak_audit` scans H2's injected text and
FLAGS the recommended move (`eligible_for_rl = eligible_for_sft = False`). That is the point:
H2 is the negative example whose whole job is to fail the leak gate, so "giving the answer cannot
be internalized" becomes a measured fact rather than an assertion. Contrast with H3, whose mirror
reflects only the model's own state and leaves the move to the model.

The solver lives HERE, in the harness — never in the env (`games/api.py` forbids solver/planner
code, and `test_envs.py` asserts it). H2 reconstructs walls/targets from `obs.state` and searches;
Sokoban levels are tiny so BFS is instant.
"""

from __future__ import annotations

from collections import deque

from ..games.api import Game, Observation
from .base import AssistDecision, Harness
from .h1 import _base_system_text, _carried_notes_line, _sokoban_facts

_DELTA = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def _solve_next_move(obs: Observation) -> str | None:
    """BFS over (player, frozenset(boxes)); return the first action of a shortest solution,
    or None if already solved / unsolvable. Facts of the world reconstructed from obs.state."""
    grid = obs.state["grid"]
    walls = {(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "#"}
    targets = frozenset(tuple(t) for t in obs.state["targets"])
    start_player = tuple(obs.state["player"])
    start_boxes = frozenset(tuple(b) for b in obs.state["boxes"])
    if start_boxes == targets:
        return None

    start = (start_player, start_boxes)
    seen = {start}
    q = deque([(start_player, start_boxes, None)])  # (player, boxes, first_action)
    while q:
        player, boxes, first = q.popleft()
        for action, (dr, dc) in _DELTA.items():
            nr, nc = player[0] + dr, player[1] + dc
            if (nr, nc) in walls:
                continue
            new_boxes = boxes
            if (nr, nc) in boxes:
                br, bc = nr + dr, nc + dc
                if (br, bc) in walls or (br, bc) in boxes:
                    continue
                new_boxes = frozenset((br, bc) if b == (nr, nc) else b for b in boxes)
            new_player = (nr, nc)
            first_action = action if first is None else first
            if new_boxes == targets:
                return first_action
            state = (new_player, new_boxes)
            if state not in seen:
                seen.add(state)
                q.append((new_player, new_boxes, first_action))
    return None


class H2(Harness):
    harness_id = "h2"
    exposes_legal_actions = True

    _ROLE_LINE = (
        "You are an agent playing Sokoban with an assistant that computes the solution."
    )

    def _oracle_user_text(self, obs: Observation, history: list[dict]) -> str:
        """Harness-authored user text — INCLUDING the deliberate oracle leak. This is the leak
        surface: leak_audit flags the recommended move here (eligible_for_rl/sft = False)."""
        legal = ", ".join(obs.legal_actions)
        best = _solve_next_move(obs)
        oracle = (
            f"Recommended action (from the solver): {best}"
            if best is not None
            else "The level is already solved."
        )
        return (
            f"{_sokoban_facts(obs)}\n\n"
            f"Currently legal actions: {legal}\n"
            f"{oracle}\n\n"
            f"End with `Action: <action>` then a `<notes>...</notes>` line."
        )

    def build_messages(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[dict]:
        user = _carried_notes_line(history) + self._oracle_user_text(obs, history)
        return [
            {"role": "system", "content": _base_system_text(game, self._ROLE_LINE)},
            {"role": "user", "content": user},
        ]

    def injected_texts(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[str]:
        # System + facts + the oracle leak (all harness-authored); carried <notes> excluded.
        return [_base_system_text(game, self._ROLE_LINE), self._oracle_user_text(obs, history)]
