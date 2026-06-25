"""H1 — a simple, non-substitutive scaffold (the former "H0+").

Relative to the raw baseline H0, H1 adds only *guidance and exposure*:
  - a plain-language statement of the game rules (facts, not strategy),
  - a state summary (score, step count, game-specific progress facts),
  - the currently-legal action subset,
  - a short factual history of recent (action -> reward) outcomes,
  - an explicit output-format instruction to ease parsing.

It deliberately contains NO recommended action, best move, planner output, oracle, or
ranked move list. `leak_audit` asserts this on the injected text. H1 is the seed
scaffold a meta-harness later evolves, kept thin and learnable on purpose. The
`_RULES`/`_state_summary`/`_history_text` helpers are module-level so H2 can reuse the
exact same factual exposure and add only an output-side reasoning method on top.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import Harness

_RULES = {
    "2048": (
        "Tiles slide as far as possible in the chosen direction. Two tiles showing the "
        "same number that collide merge into one tile with their sum, and that sum is "
        "added to your score. After any move that changes the board, a new tile appears "
        "in a random empty cell. The game ends when no move can change the board."
    ),
    "sokoban": (
        "You move in four directions. Walking into a box ($) pushes it one cell if the "
        "cell beyond it is empty; boxes cannot be pulled, and cannot be pushed into walls "
        "(#) or other boxes. A target is '.', a box on a target is '*', and you are '@' "
        "(or '+' when standing on a target). The level is solved when every target is "
        "covered by a box."
    ),
    "tetris": (
        "The active piece is drawn as 'O' and falls one row each turn. You may move it "
        "left or right, rotate it, soft-drop it one extra row (down), or hard-drop it "
        "(drop). A piece locks when it can no longer fall; any completely filled rows "
        "then clear and add to your score. The game ends when a new piece cannot enter "
        "at the top."
    ),
}


def _state_summary(game: Game, obs: Observation) -> str:
    parts = [f"score={obs.score:g}", f"steps={obs.steps}"]
    if game.name == "2048":
        parts.append(f"max_tile={obs.info.get('max_tile')}")
    elif game.name == "sokoban":
        parts.append(f"boxes_on_target={obs.info.get('boxes_on_target')}/{obs.info.get('num_targets')}")
    elif game.name == "tetris":
        parts.append(f"lines_cleared={obs.info.get('lines_cleared')}")
        parts.append(f"next_piece={obs.state.get('next_piece')}")
    return ", ".join(str(p) for p in parts)


def _history_text(history: list[dict], k: int = 3) -> str:
    if not history:
        return "(none yet)"
    recent = history[-k:]
    return "; ".join(f"step {h['step']}: {h['action']} -> reward {h['reward']:g}" for h in recent)


class H1(Harness):
    harness_id = "h1"
    exposes_legal_actions = True

    def build_messages(self, game: Game, obs: Observation, history: list[dict]) -> list[dict]:
        vocab = ", ".join(game.action_space)
        rules = _RULES.get(game.name, "")
        system = (
            f"You are an agent playing {game.name}. Choose the action yourself each "
            f"turn — the harness gives you facts only, not hints.\n"
            f"Rules: {rules}\n"
            f"Valid actions: {vocab}.\n"
            f"Reason in at most 3 short lines, then end with a line in the exact form:\n"
            f"Action: <action>"
        )
        board = game.render_text(obs)
        legal = ", ".join(obs.legal_actions)
        user = (
            f"Board:\n{board}\n\n"
            f"State: {_state_summary(game, obs)}\n"
            f"Currently legal actions: {legal}\n"
            f"Recent outcomes: {_history_text(history)}\n\n"
            f"Reason briefly, then end with the line `Action: <action>`."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
