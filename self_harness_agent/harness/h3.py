"""H3 — the Sokoban strategic-metacognitive mirror (protagonist).

Lesson from iter1/iter2 (docs/sokoban.md): a GENERIC "you didn't move, re-read" mirror does
nothing here, because Sokoban's failure is not mere looping — it is PLAN-DRIFT and IRREVERSIBLE
MISTAKES. So H3's reflection is instantiated to Sokoban's real strategy, framed as self-check
QUESTIONS the model must answer in its own tokens (it guides thinking; it never gives the move).

Three core Sokoban metacognitions (the design spine):

  1. What you must model is the BOX–TARGET–PATH relationship, not your own position. The only
     real progress is a BOX reaching a target; moving the player is not progress.
  2. Every push can change solvability, so audit deadlock / reachability BEFORE and AFTER a push
     (a box shoved to a wall/corner off-target can never reach any target).
  3. If the box structure has not changed for a while, or you keep working the same local region,
     you are probably not thinking — you are looping.

Triggers (fire only at meaningful moments, to stay a small perturbation, not a constant rail):
  - deadlock:  a box is cornered off-target (irreversible failure) — always worth flagging.
  - looping:   no box moved for K turns AND you are revisiting a state you have seen (true cycle),
               or you have gone very long (>=K_hard) with no box moving.

Notes protocol (model's own tokens; harness authors only the empty slots):
  MAP  — which box goes to which target, and the rough path.
  NEXT — the box you push next, its direction, and the square you must stand on to make it.
  SAFETY — before that push: would it corner the box, block another box, or cut off your access?

Contract unchanged: no recommended/best move (leak_audit stays clean — the text is questions,
never "you should push X"); non-substitution intact; on untriggered steps H3 == H1 facts.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import AssistDecision, Harness, StepSignals
from .h1 import _SOKOBAN_RULES, _history_text, _sokoban_facts

# Looping thresholds: turns with no box movement before we treat it as a possible cycle, and a
# hard cap after which we flag regardless of state-revisit (very stuck).
_BOX_FIXATION_TURNS = 3
_BOX_FIXATION_HARD = 6

_NOTES_HINTS = (
    "MAP: which box (coords) goes to which target (coords), and the rough path it takes\n"
    "NEXT: the box you push next, the direction, and the square you must stand on to push it "
    "(the cell on the side OPPOSITE the push direction)\n"
    "SAFETY: before that push — would it shove the box against a wall/into a corner off-target, "
    "block another box, or cut off your own access? (if yes, choose a different push)"
)
_NOTES_TEMPLATE = (
    "<notes>\n"
    "MAP: ...\n"
    "NEXT: ...\n"
    "SAFETY: ...\n"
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
    """Consecutive recent turns whose box configuration equals the current one (no box moved)."""
    cur = frozenset(tuple(b) for b in obs.state["boxes"])
    n = 0
    for h in reversed(history):
        bt = h.get("board_text")
        if bt is None or _boxes_from_board(bt) != cur:
            break
        n += 1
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
        vert = (r - 1, c) in walls or (r + 1, c) in walls
        horiz = (r, c - 1) in walls or (r, c + 1) in walls
        if vert and horiz:
            dead.append((r, c))
    return dead


class H3(Harness):
    harness_id = "h3"
    exposes_legal_actions = True

    # ---- contingent decision -------------------------------------------------------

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
                f"Box at {where} is now cornered against walls and off-target — a cornered box "
                f"can never be pushed out, so it can no longer reach any target. This branch may be "
                f"unsolvable; reconsider which box and target you committed to."
            )

        fix = _box_fixation_turns(obs, history)
        looping = fix >= _BOX_FIXATION_HARD or (fix >= _BOX_FIXATION_TURNS and signals.repeat_state)
        if looping:
            triggers.append("looping")
            parts.append(
                f"No box has moved for {fix} turns and you are revisiting positions — you are "
                f"moving the player, not making progress. In Sokoban the only real progress is a "
                f"BOX reaching a target. Re-check: which box are you sending to which target and "
                f"along what path? Are you on the side OPPOSITE the direction it must go, so a push "
                f"moves it toward its target (and not into a wall or corner)?"
            )

        if not triggers:
            return AssistDecision()

        legal = ", ".join(obs.legal_actions)
        parts.append(f"Legal actions: {legal}. Decide your own next move.")
        return AssistDecision(
            triggered=True, trigger_types=triggers, hint=" ".join(parts), offer_notes=True
        )

    def repair_note(self, parsed_action: str | None, game: Game, obs: Observation) -> str:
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
            f"You are an agent playing Sokoban. Choose the action yourself each turn — the harness "
            f"reflects facts about your own progress and asks you to check your plan; it never "
            f"gives the move.\n"
            f"Rules: {_SOKOBAN_RULES}\n"
            f"Valid actions: {vocab}.\n"
        )
        if not want_notes:
            return base + (
                "Reason in at most 3 short lines, then end with a line in the exact form:\n"
                "Action: <action>"
            )
        return base + (
            "Keep a short plan so you do not lose track of it. Carry your previous plan forward and "
            "UPDATE only what changed. Fill these slots (derive every value yourself):\n"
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
            lines.append(f"\nYour plan from last turn (update it, do not start over):\n{prev_notes}")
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
        assist = assist or AssistDecision()
        want_notes = assist.offer_notes or bool(history and history[-1].get("notes"))
        system = self._system_text(game, want_notes)
        current = self._current_user_text(
            game, obs, history, prev_notes=None, hint=assist.hint, want_notes=want_notes
        )
        return [system, current]
