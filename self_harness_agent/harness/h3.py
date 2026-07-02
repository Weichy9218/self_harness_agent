"""H3 — the contingent mirror harness ("steady-the-bike"): facts by default, a fact-only nudge
only when the model is observably stuck. THE protagonist.

H3 == H1 (same facts, same coordinates) on steps where the model is making progress, so the
composite policy π_h equals the bare policy π_0 there. When an observed failure signal fires —
the model's last move changed nothing (`no_op`), or several recent moves changed nothing
(`no_progress`) — H3 injects a FACT about the model's own situation ("your last move did not
change the board; you may be repeating a move") and asks it to re-read and decide. Every injected
line is a fact about what already happened, never a recommended/best move (contrast H2). The
signals are computed once by the loop and passed via `assist()`.

Memory is contingent, not a constant rail. When a trigger fires (or the model already started a
notes block) H3 offers a two-slot scratchpad — POSITIONS + LAST — the facts the model derives and
self-corrects from. There is no PLAN slot (a stale-plan trap on shallow tasks). The notes are the
model's own tokens (`extract_notes` is parse-only); the harness authors only the empty template.

On-policy / strip test. On untriggered steps H3 is byte-identical to H1. On a triggered step the
added text is fact-only and the model still derives the correction and picks the action in its own
tokens — strip the nudge at training time and the supervision (the model's own corrected reasoning
+ action) still stands. Non-substitution is intact: no recommended/best move, the loop never
substitutes an action (an unresolved action terminates the episode).
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import AssistDecision, Harness, StepSignals
from .h1 import _SOKOBAN_RULES, _history_text, _sokoban_facts

# Consecutive no-change moves before we treat the model as stuck in a cycle.
_NO_PROGRESS_STEPS = 2

_NOTES_HINTS = (
    "POSITIONS: where you, each box, and each target are (read them off the coordinates yourself)\n"
    "LAST: what your previous move did to the board (did a box move? did you push into a wall?)"
)
_NOTES_TEMPLATE = (
    "<notes>\n"
    "POSITIONS: ...\n"
    "LAST: ...\n"
    "</notes>"
)


class H3(Harness):
    harness_id = "h3"
    exposes_legal_actions = True

    # ---- contingent decision -------------------------------------------------------

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        """Fire a fact-only nudge iff an observed failure signal is present. Default: silent."""
        triggers: list[str] = []
        if signals.prev_state_changed is False:
            triggers.append("no_op")
        if signals.no_progress_steps >= _NO_PROGRESS_STEPS:
            triggers.append("no_progress")
        if not triggers:
            return AssistDecision()

        legal = ", ".join(obs.legal_actions)
        parts = []
        if "no_op" in triggers:
            act = signals.prev_action or "your previous action"
            parts.append(f"Your previous move ({act}) did not change the board.")
        if "no_progress" in triggers:
            parts.append(
                f"The last {signals.no_progress_steps} moves did not change the board — "
                f"you may be stuck repeating a move."
            )
        parts.append(
            f"Re-read the current board and the legal actions ({legal}), then decide your own "
            f"next move."
        )
        return AssistDecision(
            triggered=True, trigger_types=triggers, hint=" ".join(parts), offer_notes=True
        )

    def repair_note(self, parsed_action: str | None, game: Game, obs: Observation) -> str:
        """Re-prompt listing the currently-legal subset (a fact), not the full vocab."""
        legal = ", ".join(obs.legal_actions)
        if parsed_action is None:
            return (
                "Your reply did not contain a recognizable action. Reply with exactly one of the "
                f"currently legal actions: {legal}. End with a line: Action: <action>."
            )
        return (
            f"The action '{parsed_action}' is not legal right now. Choose one of the currently "
            f"legal actions: {legal}. End with a line: Action: <action>."
        )

    # ---- prompt construction -------------------------------------------------------

    def _system_text(self, game: Game, want_notes: bool) -> str:
        vocab = ", ".join(game.action_space)
        base = (
            f"You are an agent playing Sokoban. Choose the action yourself each turn — the "
            f"harness gives you facts only, never hints.\n"
            f"Rules: {_SOKOBAN_RULES}\n"
            f"Valid actions: {vocab}.\n"
        )
        if not want_notes:
            return base + (
                "Reason in at most 3 short lines, then end with a line in the exact form:\n"
                "Action: <action>"
            )
        return base + (
            "You may keep a short running scratchpad so you do not re-read the board from zero. "
            "When you write notes, carry forward your previous ones and UPDATE only what changed. "
            "Fill these slots (facts you derive yourself):\n"
            f"{_NOTES_HINTS}\n"
            f"Write them as:\n{_NOTES_TEMPLATE}\n"
            "Then end with one final line in the exact form:\nAction: <action>"
        )

    def _current_user_text(
        self, game: Game, obs: Observation, history: list[dict],
        prev_notes: str | None, hint: str, want_notes: bool,
    ) -> str:
        legal = ", ".join(obs.legal_actions)
        lines = [
            _sokoban_facts(obs),
            f"\nState: score={obs.score:g}, steps={obs.steps}",
            f"Currently legal actions: {legal}",
            f"Recent outcomes: {_history_text(history)}",
        ]
        if want_notes and prev_notes:
            lines.append(f"\nYour notes from last turn (update them, do not start over):\n{prev_notes}")
        if hint:
            lines.append(f"\n{hint}")
        tail = (
            "Update your <notes>, then end with the line `Action: <action>`."
            if want_notes
            else "Reason briefly, then end with the line `Action: <action>`."
        )
        lines.append(f"\n{tail}")
        return "\n".join(lines)

    def build_messages(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[dict]:
        assist = assist or AssistDecision()
        prev_notes = history[-1].get("notes") if history else None
        want_notes = assist.offer_notes or bool(prev_notes)
        system = self._system_text(game, want_notes)
        user = self._current_user_text(game, obs, history, prev_notes, assist.hint, want_notes)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    # ---- audit surface -------------------------------------------------------------

    def injected_texts(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[str]:
        """Harness-authored text only: system + current turn with re-injected model notes blanked
        (those are the model's own tokens, not a harness leak)."""
        assist = assist or AssistDecision()
        want_notes = assist.offer_notes or bool(history and history[-1].get("notes"))
        system = self._system_text(game, want_notes)
        current = self._current_user_text(
            game, obs, history, prev_notes=None, hint=assist.hint, want_notes=want_notes
        )
        return [system, current]
