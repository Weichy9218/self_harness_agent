"""H2 — H1 plus an output-side reasoning method that *elicits* the model's own
spatial cognition instead of injecting it.

Why this shape (and not "just add coordinates"):
  The failure of the base model on Sokoban/Tetris is not missing facts — the board is
  already on screen. It is that the model does not *deploy* the spatial reasoning the
  board affords: it wanders (Sokoban) or stacks blindly (Tetris). The tempting fix —
  inject player/box/target coordinates, direction legends, column heights — would make
  the model answer correctly, but the deciding computation would live on the *input*
  side, supplied by the harness. That is off-policy: trajectories would teach the model
  to trust injected facts, and at training time those facts get stripped from the
  student input, so nothing is internalised into the weights.

  H2 therefore adds NOTHING to the facts H1 exposes. It adds a *method*: a three-step
  procedure (Read -> Decide -> Check) that asks the model to derive the spatial facts
  itself, weigh the legal actions, and verify its own choice — all in its own output
  tokens. The lift lives on the output side, on-policy, and the method prompt is exactly
  what gets stripped at train time, leaving the model trained on its own derivation.

It injects no coordinates, no direction mapping, no look-ahead result, no recommended /
best / ranked move. `leak_audit` asserts the absence of forbidden signals; the method
text is phrased as "state X yourself" / "confirm Y", never "the move is Z".
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import Harness
from .h1 import _RULES, _history_text, _state_summary

# Per-game *method*: what the model should derive (read) and verify (check) on its own.
# These name the cognition, never its result — no positions, directions, or heights.
_METHOD = {
    "sokoban": {
        "read": (
            "from the grid, locate the player, every box, and every target, and name "
            "which box you intend to move toward which target this turn and what lies "
            "between them"
        ),
        "check": (
            "confirm the move does not shove a box flush against a wall or into a corner "
            "it could never leave, and that it narrows the gap to an uncovered target"
        ),
    },
    "tetris": {
        "read": (
            "describe the current stack surface — which columns are tall, where the gaps "
            "are — and where the active piece would come to rest under each move you are "
            "weighing"
        ),
        "check": (
            "confirm the move avoids sealing an empty cell under the stack and does not "
            "pile blocks up toward the spawn area"
        ),
    },
    "2048": {
        "read": (
            "note where your largest tiles sit and which directions would bring equal "
            "tiles together rather than scattering them across the board"
        ),
        "check": (
            "confirm the move actually changes the board and keeps your largest tiles "
            "grouped rather than stranding them"
        ),
    },
}

_GENERIC = {
    "read": "state in your own words the facts on the board that bear on this move",
    "check": "confirm the move does what you intend and is currently legal",
}


class H2(Harness):
    harness_id = "h2"
    exposes_legal_actions = True

    def build_messages(self, game: Game, obs: Observation, history: list[dict]) -> list[dict]:
        vocab = ", ".join(game.action_space)
        rules = _RULES.get(game.name, "")
        method = _METHOD.get(game.name, _GENERIC)
        system = (
            f"You are an agent playing {game.name}. Choose the action yourself each "
            f"turn — the harness gives you facts and a method to think with, never the "
            f"move.\n"
            f"Rules: {rules}\n"
            f"Valid actions: {vocab}.\n"
            f"Work through three steps, writing each one out, then act:\n"
            f"1) Read — {method['read']}.\n"
            f"2) Decide — weigh the currently-legal actions against what you read and "
            f"choose one.\n"
            f"3) Check — in one line, {method['check']}; if it fails, revise your choice.\n"
            f"Keep each step to a few short lines, then end with a line in the exact "
            f"form:\nAction: <action>"
        )
        board = game.render_text(obs)
        legal = ", ".join(obs.legal_actions)
        user = (
            f"Board:\n{board}\n\n"
            f"State: {_state_summary(game, obs)}\n"
            f"Currently legal actions: {legal}\n"
            f"Recent outcomes: {_history_text(history)}\n\n"
            f"Follow the three steps (Read, Decide, Check), then end with the line "
            f"`Action: <action>`."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
