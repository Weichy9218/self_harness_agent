"""H3-random (h3r) — the ablation that isolates *what makes the mirror work*.

H3 helps (hypothesis) because it reflects the RIGHT fact at the RIGHT time: when a real
failure signal fires (no-op / no-progress), it tells the model the diagnostic fact ("your
last move changed nothing") and asks it to reconsider. Two confounds could explain any H3
gain without the mirror being meaningful:

  1. Timing confound  — maybe *any* periodic "stop and think" interruption helps, regardless
     of whether the model is actually stuck.
  2. Content confound — maybe just seeing extra reflective text helps, regardless of whether
     that text names the model's real situation.

H3r removes both while holding the rest fixed (same notes channel, same non-substitution,
same leak-audited fact-only surface):

  - Timing is DECORRELATED from the real failure signal. Instead of firing on no-op /
    no-progress, h3r fires on a deterministic pseudo-random schedule (hash of step index +
    board), at a comparable footprint. So it interrupts about as often as H3, but at the
    WRONG moments.
  - Content is GENERIC / non-diagnostic. It injects a well-formed but situation-agnostic
    reflection ("pause and reconsider your approach"), never the specific fact about what
    just happened. It is still fact-free of any recommended/best move, so `leak_audit`
    passes exactly as for H3.

Read-off: if H3 > H3r on solve/reward, the *targeting* of the mirror (right fact, right
time) is what carries the effect — not the mere act of interrupting the model to reflect.
If H3 == H3r, the "mirror" is doing nothing a generic nag would not, and the paradigm's
central claim (metacognition must be state-contingent) is not yet supported on this task.
"""

from __future__ import annotations

import hashlib

from ..games.api import Game, Observation
from .base import AssistDecision, StepSignals
from .h3 import H3

# Target per-step fire probability, in [0,100). Chosen to sit in the same ballpark as H3's
# empirical intervention rate on these games so the two arms carry a comparable footprint;
# the actual rate of both arms is reported (intervention_rate) so the comparison stays honest.
_FIRE_PCT = 30

_GENERIC_HINTS = [
    "Pause for a moment and reconsider your overall approach, then decide your own next move.",
    "Take a step back and think about your strategy before choosing your own next move.",
    "Reflect briefly on how the game is going so far, then decide your own next move.",
]


class H3Random(H3):
    """H3 with the mirror's timing and content ablated (see module docstring)."""

    harness_id = "h3r"
    exposes_legal_actions = True

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        """Fire on a deterministic pseudo-random schedule (decorrelated from real failure),
        and inject a generic, non-diagnostic reflection instead of the specific fact.

        Determinism: we hash (step index, serialized board). Including the step index means
        that even when the board repeats (the exact failure mode H3 keys on), the fire
        decision still varies step to step — so the schedule does not collapse back onto the
        no-progress signal it is meant to decorrelate from.
        """
        step_index = len(history)
        board = "".join(obs.state.get("grid", [])) if isinstance(obs.state, dict) else str(obs.state)
        digest = hashlib.sha1(f"{step_index}|{board}".encode("utf-8")).hexdigest()
        roll = int(digest[:4], 16) % 100
        if roll >= _FIRE_PCT:
            return AssistDecision()

        hint = _GENERIC_HINTS[int(digest[4:6], 16) % len(_GENERIC_HINTS)]
        # trigger_types marks this as the ablation nudge (not a real diagnostic signal), so
        # metrics can tell an h3r "intervention" apart from an h3 one.
        return AssistDecision(
            triggered=True, trigger_types=["random_nudge"], hint=hint, offer_notes=True
        )
