"""H3s — the SOKOBAN-SPECIFIC metacognitive mirror. Same "facts, not the move" contract as H3,
but the reflected facts are the ones that matter for THIS task's real failure mode.

Diagnosis that motivates H3s (iter1, docs/metax_design §7.x): with coordinates handed to it, the
model still fails — not by looping per se, but by PLAN-DRIFT. It states a correct sub-goal
("to push the box right I must stand at (2,1)") and then moves away from it; only ~4-7% of its
moves ever push a box. The generic H3 mirror ("your move changed nothing, re-read") targets
looping, not plan-drift, so post-trigger the model repositions the player but almost never pushes
a box (box-move rate 1.9%). H3s reflects task-level self-state instead:

  - box-progress fixation (B): "no BOX has moved in the last K turns" — the sokoban-meaningful
    stuck signal (H3's no-op tracks the PLAYER moving; a player can shuffle for turns while every
    box sits still). On fire it prompts the model's own strategic self-check — which box, which
    target, and are you on the side opposite the push direction — WITHOUT giving the move.
  - deadlock awareness (B): "box at (r,c) is cornered off-target → it can no longer reach any
    target." An irreversible-failure fact; sokoban-specific, purely about the state.
  - committed-subgoal notes (A): the scratchpad slots are ASSIGN / NEXT-PUSH / APPROACH-SQUARE,
    so the model must COMMIT the plan it kept losing. The harness authors the empty template; the
    model derives every value (which box, which side) — on-policy, model's own tokens.

Still a mirror, not a map: it names the box's situation and the model's own progress/plan, never
the next move. leak_audit passes (no recommended/best move). Non-substitution unchanged.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import AssistDecision, Harness, StepSignals
from .h1 import _SOKOBAN_RULES, _history_text, _sokoban_facts
from .h3 import H3

# Consecutive turns with NO box movement before we call the model fixated.
_BOX_FIXATION_TURNS = 3

_SUBGOAL_HINTS = (
    "ASSIGN: which box (coords) you are sending to which target (coords)\n"
    "NEXT-PUSH: the box you push next and the direction (up/down/left/right) it must go\n"
    "APPROACH: the square you must stand on to make that push (derive it: it is the cell on the "
    "OPPOSITE side of the box from the push direction)"
)
_SUBGOAL_TEMPLATE = (
    "<notes>\n"
    "ASSIGN: ...\n"
    "NEXT-PUSH: ...\n"
    "APPROACH: ...\n"
    "</notes>"
)


def _boxes_from_board(board_text: str) -> frozenset:
    return frozenset(
        (r, c)
        for r, row in enumerate(board_text.splitlines())
        for c, ch in enumerate(row)
        if ch in "$*"
    )


def _box_fixation_turns(obs: Observation, history: list[dict]) -> int:
    """How many recent consecutive turns had the box configuration unchanged (== current)."""
    cur = frozenset(tuple(b) for b in obs.state["boxes"])
    n = 0
    for h in reversed(history):
        bt = h.get("board_text")
        if bt is None:
            break
        if _boxes_from_board(bt) == cur:
            n += 1
        else:
            break
    return n


def _cornered_boxes(obs: Observation) -> list[tuple]:
    """Off-target boxes wedged in a corner (walls on two perpendicular sides) — a dead end."""
    grid = obs.state["grid"]
    walls = {(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "#"}
    targets = {tuple(t) for t in obs.state["targets"]}
    dead = []
    for b in obs.state["boxes"]:
        r, c = int(b[0]), int(b[1])
        if (r, c) in targets:
            continue
        vert_blocked = (r - 1, c) in walls or (r + 1, c) in walls
        horiz_blocked = (r, c - 1) in walls or (r, c + 1) in walls
        if vert_blocked and horiz_blocked:
            dead.append((r, c))
    return dead


class H3Sokoban(H3):
    """H3 with sokoban-specific triggers + subgoal notes (see module docstring)."""

    harness_id = "h3s"
    exposes_legal_actions = True

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        triggers: list[str] = []
        parts: list[str] = []

        dead = _cornered_boxes(obs)
        if dead:
            triggers.append("deadlock")
            where = "; ".join(f"({r}, {c})" for r, c in dead)
            parts.append(
                f"Box at {where} is cornered against walls and off-target — a boxed corner can "
                f"never be pushed out, so that box can no longer reach any target. Rethink your plan."
            )

        fix = _box_fixation_turns(obs, history)
        if fix >= _BOX_FIXATION_TURNS:
            triggers.append("box_fixation")
            parts.append(
                f"No box has moved in the last {fix} turns — you are repositioning without "
                f"advancing any box. Re-check which box you are pushing, to which target, and "
                f"whether you are standing on the side OPPOSITE the direction you need to push it."
            )

        if not triggers:
            return AssistDecision()

        legal = ", ".join(obs.legal_actions)
        parts.append(f"Legal actions: {legal}. Decide your own next move.")
        return AssistDecision(
            triggered=True, trigger_types=triggers, hint=" ".join(parts), offer_notes=True
        )

    def _system_text(self, game: Game, want_notes: bool) -> str:
        vocab = ", ".join(game.action_space)
        base = (
            f"You are an agent playing Sokoban. Choose the action yourself each turn — the "
            f"harness gives you facts about your own progress, never the move.\n"
            f"Rules: {_SOKOBAN_RULES}\n"
            f"Valid actions: {vocab}.\n"
        )
        if not want_notes:
            return base + (
                "Reason in at most 3 short lines, then end with a line in the exact form:\n"
                "Action: <action>"
            )
        return base + (
            "Keep a short plan so you do not lose track of it. Carry your previous plan forward "
            "and UPDATE only what changed. Fill these slots (derive every value yourself):\n"
            f"{_SUBGOAL_HINTS}\n"
            f"Write them as:\n{_SUBGOAL_TEMPLATE}\n"
            "Then end with one final line in the exact form:\nAction: <action>"
        )
