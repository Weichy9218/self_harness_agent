"""H3r — YOKED generic control for H3 (rewritten iter8).

Prior h3r fired on a decorrelated pseudo-random schedule, which confounded the ablation two
ways: its realized intervention rate (~0.11) did NOT match H3's (~0.30), and it varied BOTH
timing and content at once. So "H3 > h3r" could not be attributed to the *content* of the
reflection rather than to intervening more, or at better moments.

This yoked version fires at EXACTLY the steps H3 fires (it delegates the trigger decision to
H3.assist), so timing and rate are matched by construction. The ONLY difference from H3 is the
CONTENT of the injected text: H3r replaces H3's specific box-freeze / box-target-path self-check
with a generic, non-diagnostic nudge. Clean contrast:

    H3  vs  H3r   ==   right reflection  vs  a content-free nudge at the SAME moments.

If H3 > H3r now, the Sokoban-specific reflection content carries the effect; if H3 == H3r, any
same-timed interruption would do. Still leak-clean; still non-substitutive. (Residual: generic
nudges are shorter than H3's diagnostics, so hint_char_ratio still differs — content specificity,
not dosage/timing, is what this isolates.)
"""

from __future__ import annotations

import hashlib

from ..games.api import Game, Observation
from .base import AssistDecision, StepSignals
from .h3 import H3

_GENERIC_HINTS = [
    "Pause and reconsider your overall approach, then decide your own next move.",
    "Take a step back and think about your strategy before choosing your own next move.",
    "Reflect briefly on how the game is going so far, then decide your own next move.",
]


class H3Random(H3):
    harness_id = "h3r"
    exposes_legal_actions = True

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        decision = super().assist(game, obs, history, signals)  # H3's timing decision
        if not decision.triggered:
            return decision
        # Same moment, same rate — swap the diagnostic content for a generic nudge.
        board = "".join(obs.state.get("grid", [])) if isinstance(obs.state, dict) else str(obs.state)
        digest = hashlib.sha1(f"{len(history)}|{board}".encode("utf-8")).hexdigest()
        hint = _GENERIC_HINTS[int(digest[:4], 16) % len(_GENERIC_HINTS)]
        return AssistDecision(triggered=True, trigger_types=["yoked"], hint=hint)
