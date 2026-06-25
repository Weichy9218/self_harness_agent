"""Raw baseline harness ("no_harness"): minimal scaffold, pure model capability.

It tells the model only what it cannot act without — the game name and the static
action vocabulary — plus the board. No rules elaboration, no state summary, no
legal-subset exposure, no history. This is the floor against which H0+ is compared.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import Harness


class NoHarness(Harness):
    harness_id = "raw"
    exposes_legal_actions = False

    def build_messages(self, game: Game, obs: Observation, history: list[dict]) -> list[dict]:
        vocab = ", ".join(game.action_space)
        system = (
            f"You are playing the game {game.name}. "
            f"On each turn you output exactly one action. "
            f"Valid actions are: {vocab}."
        )
        board = game.render_text(obs)
        user = (
            f"Board:\n{board}\n\n"
            f"Decide your move and end your reply with the single action word "
            f"(one of: {vocab})."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
