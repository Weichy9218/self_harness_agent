"""H3r — the random / generic ablation of H3.

H3 (harness/h3.py) reflects Sokoban-specific strategy at meaningful moments (deadlock, looping)
and asks box–target–path self-checks. H3r holds the notes channel fixed but removes both things
that could make H3 work, to answer: "does H3 help because of the RIGHT reflection at the RIGHT
moment, or would ANY interruption with a generic reflection do?"

  - Timing is DECORRELATED from the real failure signal: it fires on a deterministic
    pseudo-random schedule (hash of step index + board), at a comparable footprint — so it
    interrupts about as often as H3 but at the WRONG moments.
  - Content is GENERIC / non-diagnostic (a plain "reconsider your approach"), and the notes are
    generic (a free-form scratchpad), never the box–target–path / deadlock self-checks.

If H3 > H3r, the Sokoban-specific targeting carries the effect. If H3 == H3r, the "mirror" is
doing nothing a generic nag would not. Still leak-clean; still non-substitutive.
"""

from __future__ import annotations

import hashlib

from ..games.api import Game, Observation
from .base import AssistDecision, StepSignals
from .h3 import H3

_FIRE_PCT = 30  # per-step fire probability, ballpark of H3's intervention rate (both reported)

_GENERIC_HINTS = [
    "Pause and reconsider your overall approach, then decide your own next move.",
    "Take a step back and think about your strategy before choosing your own next move.",
    "Reflect briefly on how the game is going so far, then decide your own next move.",
]

_GENERIC_NOTES_HINT = "SCRATCHPAD: anything you want to remember for next turn (free-form)"
_GENERIC_NOTES_TEMPLATE = "<notes>\nSCRATCHPAD: ...\n</notes>"


class H3Random(H3):
    harness_id = "h3r"
    exposes_legal_actions = True

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        step_index = len(history)
        board = "".join(obs.state.get("grid", [])) if isinstance(obs.state, dict) else str(obs.state)
        digest = hashlib.sha1(f"{step_index}|{board}".encode("utf-8")).hexdigest()
        if int(digest[:4], 16) % 100 >= _FIRE_PCT:
            return AssistDecision()
        hint = _GENERIC_HINTS[int(digest[4:6], 16) % len(_GENERIC_HINTS)]
        return AssistDecision(
            triggered=True, trigger_types=["random_nudge"], hint=hint, offer_notes=True
        )

    def _system_text(self, game: Game, want_notes: bool) -> str:
        vocab = ", ".join(game.action_space)
        base = (
            f"You are an agent playing Sokoban. Choose the action yourself each turn — the harness "
            f"gives you facts only, not hints.\n"
            f"Rules: (you move in four directions; push boxes ($) onto targets (.); a box cannot be "
            f"pulled or pushed into a wall/another box; solved when every target holds a box).\n"
            f"Valid actions: {vocab}.\n"
        )
        if not want_notes:
            return base + (
                "Reason in at most 3 short lines, then end with a line in the exact form:\n"
                "Action: <action>"
            )
        return base + (
            "You may keep a short free-form scratchpad. When you write notes, carry forward your "
            "previous ones and update them:\n"
            f"{_GENERIC_NOTES_HINT}\n"
            f"Write it as:\n{_GENERIC_NOTES_TEMPLATE}\n"
            "Then end with one final line in the exact form:\nAction: <action>"
        )
