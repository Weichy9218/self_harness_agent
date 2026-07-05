"""H3 — the Sokoban strategic-metacognitive mirror (protagonist), rewritten iter4, hardened iter8.

A RARE, DECISIVE, distribution-preserving mirror on top of H1's exact base I/O:
  - Base I/O is byte-for-byte H1 (same system prompt, same facts, free reasoning).
  - Deadlock detection is a sound LOCAL axis-lock test: a box off-target pinned against a
    wall on an axis with no target on its locked line can never reach a target.
  - Looping detection flags a genuine cycle (state revisit while stuck), not mere box immobility.
  - On untriggered steps H3 == H1 exactly.

iter8 fixes (from the iter7 rerun trace audit; docs/sokoban.md). The old H3 collapsed levels
H1 solved (L2), by two spam pathologies that made the model fixate on a repeated paragraph and
thrash to max_steps (seed 3014):
  1. DEADLOCK re-announced every turn. Dedup silenced only when *every* box was unchanged, so
     moving a DIFFERENT box re-armed the hint for an already-stuck box (~15x/episode). Fix: fire
     only for boxes that NEWLY entered the frozen set this turn (diff vs the previous board).
  2. Once a box is PERMANENTLY frozen the branch is lost, yet the looping trigger then fired
     every other turn (its prev-step-only dedup broke across silent steps). Fix: (a) once a
     deadlock has been announced and a box is still frozen, stay SILENT — nothing recovers a dead
     box, more talk only causes thrash; (b) looping requires a real state revisit and fires at
     most ONCE per stuck run (checked over the turns since a box last moved, not just last step).

Contract unchanged: no recommended/best move (leak_audit stays clean); non-substitution intact.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import AssistDecision, Harness, StepSignals
from .h1 import (
    _base_system_text,
    _carried_notes_line,
    _history_text,
    _sokoban_facts,
)

# Consecutive no-box-move turns (with a real state revisit) before we call it a stuck loop.
_BOX_FIXATION_TURNS = 3


def _box_config(obs: Observation) -> frozenset:
    return frozenset((int(r), int(c)) for r, c in obs.state["boxes"])


def _boxes_from_board(board_text: str) -> frozenset:
    return frozenset(
        (r, c)
        for r, row in enumerate(board_text.splitlines())
        for c, ch in enumerate(row)
        if ch in "$*"
    )


def _box_fixation_turns(obs: Observation, history: list[dict]) -> int:
    """Consecutive recent turns whose box configuration equals the current one (no box moved)."""
    cur = _box_config(obs)
    n = 0
    for h in reversed(history):
        bt = h.get("board_text")
        if bt is None or _boxes_from_board(bt) != cur:
            break
        n += 1
    return n


def _axis_lock(walls: set, targets: set, boxes: list) -> list[tuple]:
    """Off-target boxes FROZEN by axis-lock: a wall immediately left or right blocks the
    horizontal push square -> the box is locked to its column, reachable only by targets in that
    column; symmetric for a wall above/below and its row. SOUND (never a false positive);
    subsumes the corner case (pinned on both axes)."""
    target_cols = {c for _, c in targets}
    target_rows = {r for r, _ in targets}
    dead = []
    for r, c in boxes:
        if (r, c) in targets:
            continue
        h_pinned = (r, c - 1) in walls or (r, c + 1) in walls
        v_pinned = (r - 1, c) in walls or (r + 1, c) in walls
        if h_pinned and v_pinned:
            dead.append((r, c))
        elif h_pinned and c not in target_cols:
            dead.append((r, c))
        elif v_pinned and r not in target_rows:
            dead.append((r, c))
    return dead


def _frozen_boxes(obs: Observation) -> list[tuple]:
    grid = obs.state["grid"]
    walls = {(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "#"}
    targets = {(int(r), int(c)) for r, c in obs.state["targets"]}
    return _axis_lock(walls, targets, [(int(b[0]), int(b[1])) for b in obs.state["boxes"]])


def _frozen_from_board(board_text: str | None) -> set:
    """Recompute the frozen set from a rendered board, to diff against the previous turn so we
    announce a box only the turn it NEWLY freezes. '#'=wall, '.'/'+'=target, '$'=box, '*'=both."""
    if not board_text:
        return set()
    walls, targets, boxes = set(), set(), []
    for r, row in enumerate(board_text.splitlines()):
        for c, ch in enumerate(row):
            if ch == "#":
                walls.add((r, c))
            elif ch in ".+":
                targets.add((r, c))
            elif ch == "$":
                boxes.append((r, c))
            elif ch == "*":
                targets.add((r, c))
                boxes.append((r, c))
    return set(_axis_lock(walls, targets, boxes))


class H3(Harness):
    harness_id = "h3"
    exposes_legal_actions = True

    # ---- contingent decision -------------------------------------------------------

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: StepSignals
    ) -> AssistDecision:
        prev_bt = history[-1].get("board_text") if history else None
        frozen_now = set(_frozen_boxes(obs))

        # 1) DEADLOCK: announce each box the turn it NEWLY freezes, exactly once.
        newly_frozen = frozen_now - _frozen_from_board(prev_bt)
        if newly_frozen:
            where = "; ".join(f"({r}, {c})" for r, c in sorted(newly_frozen))
            hint = (
                f"The box at {where} is now flat against a wall and off-target: it can no longer "
                f"be pushed toward the row/column its target is on, so from here it can never reach "
                f"any target. This branch is unsolvable — an earlier push put it there. Re-examine "
                f"which box you commit to which target, and which pushes are irreversible, before "
                f"you push."
            )
            return AssistDecision(triggered=True, trigger_types=["deadlock"], hint=hint)

        # Dead branch: a box is permanently frozen and we already announced it. The level is lost;
        # nothing recovers a dead box, so further nudges only make the model thrash to max_steps
        # (iter7 seed 3014). The mirror has said the one true thing -> stay silent.
        if frozen_now and any("deadlock" in (h.get("trigger_types") or []) for h in history):
            return AssistDecision()

        # 2) LOOPING: a real cycle (state revisit) with no box moving -> ONE nudge per stuck run.
        #    "Stuck run" = the turns since a box last moved (== fix); firing once across it avoids
        #    the every-other-turn spam the old prev-step-only dedup produced.
        fix = _box_fixation_turns(obs, history)
        recent_looping = (
            any("looping" in (h.get("trigger_types") or []) for h in history[-fix:]) if fix else False
        )
        if signals.repeat_state and fix >= _BOX_FIXATION_TURNS and not recent_looping:
            hint = (
                f"No box has moved for {fix} turns and you are revisiting positions you have "
                f"already been in — you are moving the player in a loop, not a box. In Sokoban the "
                f"only real progress is a BOX reaching a target. Which box are you sending to which "
                f"target, along what path, and are you standing on the side OPPOSITE the way it must "
                f"go so the push moves it toward the target rather than into a wall?"
            )
            return AssistDecision(triggered=True, trigger_types=["looping"], hint=hint)

        return AssistDecision()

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

    # ---- prompt construction (base I/O identical to H1; mirror is an appended paragraph) ----

    _ROLE_LINE = (
        "You are an agent playing Sokoban. Choose the action yourself each turn — the harness "
        "reflects facts about your own progress when you get stuck; it never gives the move."
    )

    def _system_text(self, game: Game) -> str:
        return _base_system_text(game, self._ROLE_LINE)

    def _facts_hint_text(
        self, obs: Observation, history: list[dict], hint: str
    ) -> str:
        """Harness-authored user text — facts plus the contingent mirror hint. This IS the
        leak surface (the hint must pass leak_audit); the carried <notes> are NOT here."""
        legal = ", ".join(obs.legal_actions)
        lines = [
            _sokoban_facts(obs),
            f"\nState: score={obs.score:g}, steps={obs.steps}",
            f"Currently legal actions: {legal}",
            f"Recent outcomes: {_history_text(history)}",
        ]
        if hint:
            lines.append(f"\n{hint}")
        lines.append("\nEnd with `Action: <action>` then a `<notes>...</notes>` line.")
        return "\n".join(lines)

    def build_messages(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[dict]:
        assist = assist or AssistDecision()
        user = _carried_notes_line(history) + self._facts_hint_text(obs, history, assist.hint)
        return [
            {"role": "system", "content": self._system_text(game)},
            {"role": "user", "content": user},
        ]

    def injected_texts(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[str]:
        # System + facts + mirror hint (all harness-authored); the carried <notes> are the
        # model's own tokens and are excluded so leak_audit never false-positives on them.
        assist = assist or AssistDecision()
        return [self._system_text(game), self._facts_hint_text(obs, history, assist.hint)]
