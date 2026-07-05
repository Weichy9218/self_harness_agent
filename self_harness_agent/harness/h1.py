"""H1 — the facts-only baseline harness (the π₀ reference for the mirror comparison).

H1 is the standard agent I/O for Sokoban: it states the rules, renders the board, and — the
one thing the old H1 did NOT do — hands the model the *ground-truth coordinates the env already
computes* (player / boxes / targets), plus the currently-legal actions and a short factual
history of recent (action → reward) outcomes.

Why surface coordinates. Prelim traces showed the model failing even the trivial one-box level
by re-parsing the ASCII grid and miscounting positions. `Observation.state` already carries
`player`, `boxes`, `targets` as (row, col); the old harness threw them away and forced an
error-prone ASCII re-parse. Coordinates are FACTS about the world state (perception), not a
recommendation about the action — so surfacing them is squarely inside the "facts, not hints"
contract, and it removes a capability confound that was masking the metacognition signal.

H1 contains NO mirror: no self-state reflection, no recommended/best move, no solver output.
`leak_audit` asserts the injected text is clean. H1 is the seed scaffold a meta-harness later
evolves; the `_sokoban_facts` / `_history_text` helpers are module-level so H3 reuses the exact
same factual exposure and adds only the contingent mirror on top.

Shared output protocol. `_OUTPUT_PROTOCOL` and the `<notes>` carry-forward are STATIC and
identical across h1/h2/h3 — baseline scaffold, not a mirror. The efficiency line ("don't loop
your reasoning") is generic output guidance; the `<notes>` block is the model's own compact
cross-turn memory, re-injected as MODEL tokens (so `injected_texts` excludes it from the leak
surface). Because they are arm-invariant they cannot explain any h3-vs-h1 difference.
"""

from __future__ import annotations

from ..games.api import Game, Observation
from .base import AssistDecision, Harness

_SOKOBAN_RULES = (
    "You move in four directions. Walking into a box ($) pushes it one cell if the cell beyond "
    "it is empty; boxes cannot be pulled, and cannot be pushed into walls (#) or other boxes. A "
    "target is '.', a box on a target is '*', and you are '@' (or '+' when standing on a target). "
    "The level is solved when every target is covered by a box."
)

# Static, arm-invariant output protocol: efficiency guidance + the exact Action line the parser
# expects + the <notes> carry-forward convention. Identical in h1/h2/h3 so it never
# differentiates the arms (baseline scaffold, not a mirror).
_OUTPUT_PROTOCOL = (
    "Think efficiently: reason in at most a few short lines, and do not repeat the same "
    "reasoning in circles — commit to an action within your token budget. Then end your reply "
    "with these two lines, in this exact form:\n"
    "Action: <action>\n"
    "<notes>your current plan in one or two lines: which box you are sending to which target, "
    "and along what path</notes>\n"
    "Your <notes> (not your step-by-step reasoning) are carried back to you next turn as your "
    "own memory — your reasoning itself is not."
)


def _coords(pairs) -> str:
    """Format a list of [r, c] as '(r, c); (r, c)'."""
    return "; ".join(f"({int(r)}, {int(c)})" for r, c in pairs) if pairs else "(none)"


def _sokoban_facts(obs: Observation) -> str:
    """The board plus the ground-truth coordinates the env already computed. Facts only —
    where things are, never which move to make. Shared by H1 and H3 so both expose identical
    perception and differ ONLY in the mirror."""
    st = obs.state
    board = "\n".join(st["grid"])
    player = tuple(st["player"])
    targets = {tuple(t) for t in st["targets"]}
    on_target = obs.info.get("boxes_on_target")
    num_targets = obs.info.get("num_targets")
    on_t = " (you are standing on a target)" if player in targets else ""
    return (
        f"Board (row 0=top, col 0=left; '@'=you '$'=box '.'=target '*'=box-on-target "
        f"'+'=you-on-target '#'=wall):\n{board}\n\n"
        f"Coordinates (row, col), 0-indexed. Targets are FIXED goal squares: a square stays a "
        f"target even while you or a box occupies it.\n"
        f"- you (@) at {_coords([st['player']])}{on_t}\n"
        f"- boxes ($) at {_coords(st['boxes'])}\n"
        f"- targets (.) at {_coords(st['targets'])}\n"
        f"- boxes on target: {on_target} of {num_targets}"
    )


def _history_text(history: list[dict], k: int = 3) -> str:
    if not history:
        return "(none yet)"
    recent = history[-k:]
    return "; ".join(f"step {h['step']}: {h['action']} -> reward {h['reward']:g}" for h in recent)


def _carried_notes_line(history: list[dict]) -> str:
    """The model's own <notes> from the previous turn, re-injected as its memory. Empty until
    the model has written any. MODEL-authored text — harnesses exclude it from injected_texts
    so the leak audit never false-positives on the model's own phrasing."""
    notes = history[-1].get("notes") if history else None
    return f"Your notes from last turn (your own memory): {notes}\n\n" if notes else ""


def _base_system_text(game: Game, role_line: str) -> str:
    """System prompt shared by the Sokoban harnesses; `role_line` is the one sentence that
    distinguishes a facts-only baseline from a mirror harness."""
    vocab = ", ".join(game.action_space)
    return (
        f"{role_line}\n"
        f"Rules: {_SOKOBAN_RULES}\n"
        f"Valid actions: {vocab}.\n"
        f"{_OUTPUT_PROTOCOL}"
    )


class H1(Harness):
    harness_id = "h1"
    exposes_legal_actions = True

    _ROLE_LINE = (
        "You are an agent playing Sokoban. Choose the action yourself each turn — the harness "
        "gives you facts only, not hints."
    )

    def _system_text(self, game: Game) -> str:
        return _base_system_text(game, self._ROLE_LINE)

    def _facts_user_text(self, obs: Observation, history: list[dict]) -> str:
        """The harness-authored factual user text — the leak surface (no model notes)."""
        legal = ", ".join(obs.legal_actions)
        return (
            f"{_sokoban_facts(obs)}\n\n"
            f"State: score={obs.score:g}, steps={obs.steps}\n"
            f"Currently legal actions: {legal}\n"
            f"Recent outcomes: {_history_text(history)}\n\n"
            f"End with `Action: <action>` then a `<notes>...</notes>` line."
        )

    def build_messages(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[dict]:
        user = _carried_notes_line(history) + self._facts_user_text(obs, history)
        return [
            {"role": "system", "content": self._system_text(game)},
            {"role": "user", "content": user},
        ]

    def injected_texts(
        self, game: Game, obs: Observation, history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[str]:
        # Harness-authored text only; the carried <notes> are the model's own tokens.
        return [self._system_text(game), self._facts_user_text(obs, history)]
