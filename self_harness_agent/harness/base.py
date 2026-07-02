"""Harness base: the swappable scaffold object + non-substitutive parsing helpers.

A Harness may *guide, expose, parse, and log*. It must NOT choose the final action
for the model. Concretely:

  - `build_messages` may format the board, summarize state, surface the legal-action
    set, state output-format rules, and *thread the model's own prior notes back in*.
    It must never emit a recommended/best move, a planner result, an oracle, or a
    ranked list of moves.
  - `parse_action` performs *parse-only* repair: it extracts the action token the
    model itself wrote. It never invents a token the model did not write, and never
    falls back to a default/legal action. Unparseable output -> action=None.
  - `extract_notes` is *parse-only* too: it lifts the `<notes>...</notes>` block the
    model wrote so the loop can re-inject it next turn. It never authors notes; if the
    model wrote none, it returns None and the loop carries the previous notes forward.

`injected_texts` is the audit surface: it returns ONLY the text the harness itself
authored this turn (system prompt, board render, format/method instructions, state
facts). It deliberately EXCLUDES the model's own re-injected notes and prior assistant
turns — those are the model's tokens, on-policy by construction, and auditing them
would false-positive on the model's own phrasing ("best move ...").

The Harness is the surface a stronger "meta-harness" model will later edit; keeping it
a clean, declared object (with `injected_texts` for audit) is what makes that safe.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..games.api import Game, Observation


@dataclass
class ParsedAction:
    """Result of reading an action out of a model's raw output.

    `source` is one of:
      - "model":        the model emitted the action in the requested format.
      - "parse_repair": the action was extracted from surrounding prose (still the
                        model's own token, just reformatted).
      - "invalid":      no action token found; action is None.
    """

    action: str | None
    source: str
    raw: str


@dataclass
class StepSignals:
    """Facts the loop knows about what just happened — the input to a *contingent*
    harness's assist decision. Every field is an observed fact, never a recommendation:

      - prev_state_changed: did the model's previous executed action change the board?
        (False == the last move was a no-op.) None on the first turn.
      - repeat_state: is the current board a state already visited this episode? (a cycle
        / no-progress signal.)
      - no_progress_steps: consecutive recent turns whose executed action did not change
        the board.
      - prev_raw_len: character length of the model's previous raw output (a runaway-
        verbosity / token-budget signal).

    The loop computes these from `history` + the live env; a harness reads them in
    `assist()` to decide whether to inject a fact-only nudge. H0/H1/H2 ignore them.
    """

    prev_action: str | None = None
    prev_state_changed: bool | None = None
    repeat_state: bool = False
    no_progress_steps: int = 0
    prev_raw_len: int = 0


@dataclass
class AssistDecision:
    """A contingent harness's decision for one turn. Default = no intervention.

    `hint` is fact-only nudge text the harness appends to the current turn; it must
    contain no recommended/best/ranked move (the leak audit scans it via
    `injected_texts`). `offer_notes` lets a harness expose the model-authored notes
    medium only when a trigger fired, rather than as a constant rail.
    """

    triggered: bool = False
    trigger_types: list[str] = field(default_factory=list)
    hint: str = ""
    offer_notes: bool = False


class Harness(ABC):
    harness_id: str = "base"
    # Whether this harness surfaces the *currently-legal subset* to the model.
    # (The full action vocabulary is always available; this is the dynamic subset.)
    exposes_legal_actions: bool = False

    @abstractmethod
    def build_messages(
        self,
        game: Game,
        obs: Observation,
        history: list[dict],
        assist: "AssistDecision | None" = None,
    ) -> list[dict]:
        """Return OpenAI-style chat messages for this turn.

        `history` items are the loop's per-turn records and always carry at least
        {step, action, reward}. Memory-using harnesses additionally read the optional
        keys {board_text, raw_output, notes} that the loop populates. `assist` is the
        contingent-intervention decision for this turn (None == build normally); only a
        triggered harness (H3) acts on it — H0/H1/H2 ignore it.
        """

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: "StepSignals"
    ) -> "AssistDecision":
        """Decide whether to inject a fact-only nudge this turn. Default: never.

        This is THE place a contingent harness encodes "remind only when needed". The
        decision is computed once by the loop, recorded for metrics, and passed to
        `build_messages`/`injected_texts`, so there is a single source of truth and the
        harness stays stateless. The default no-op keeps the constant-rail harnesses
        (H0/H1/H2) exactly as they were.
        """
        return AssistDecision()

    def repair_note(self, parsed_action: str | None, game: Game, obs: Observation) -> str:
        """Re-prompt text after an illegal/unparseable action. Default uses the *static*
        action vocabulary (never the currently-legal subset) so H0/H1/H2 stay comparable.
        A contingent harness may override to list the current legal subset (a fact, not a
        recommendation)."""
        return _repair_note_static(parsed_action, game.action_space)

    def injected_texts(
        self,
        game: Game,
        obs: Observation,
        history: list[dict],
        assist: "AssistDecision | None" = None,
    ) -> list[str]:
        """The harness-authored text this turn — the surface a leak audit scans.

        Default: every message content (correct for harnesses that never thread model
        tokens back, i.e. H0/H1). Harnesses that re-inject the model's own notes or
        prior assistant turns MUST override this to exclude that model-authored text.
        """
        return [m["content"] for m in self.build_messages(game, obs, history, assist)]

    def parse_action(self, raw_output: str, obs: Observation, action_space: list[str]) -> ParsedAction:
        """Parse-only extraction of the model's action. Shared by all harnesses."""
        return _extract_action(raw_output, action_space)

    def extract_notes(self, raw_output: str) -> str | None:
        """Parse-only extraction of the model's `<notes>...</notes>` block.

        Returns the inner text (stripped) or None if the model wrote no recognizable
        notes block. Never authors or repairs content — the loop carries the previous
        notes forward on None, it does not invent new ones.
        """
        return _extract_notes(raw_output)


def _repair_note_static(parsed_action: str | None, action_space: list[str]) -> str:
    """Re-prompt text using the STATIC action vocabulary (not the legal subset), so the
    baseline harnesses stay comparable. Moved here from the loop so a harness can override
    `repair_note` to list the currently-legal subset (a fact) without touching the loop."""
    vocab = ", ".join(action_space)
    if parsed_action is None:
        return (
            "Your reply did not contain a recognizable action. Reply with exactly one "
            f"action word from: {vocab}. End with a line: Action: <action>."
        )
    return (
        f"The action '{parsed_action}' cannot be applied right now. Choose a different "
        f"action from: {vocab}. End with a line: Action: <action>."
    )


def _extract_action(raw: str, action_space: list[str]) -> ParsedAction:
    space = [a.lower() for a in action_space]
    if not raw or not raw.strip():
        return ParsedAction(action=None, source="invalid", raw=raw or "")

    # Thinking models emit "<reasoning>...</think>\n\n<answer>" (the opening <think> is in
    # the prompt, so it is absent from the returned content). The decision is the answer
    # AFTER </think>; the reasoning often mentions candidate actions ("maybe action: up"),
    # which must NOT be parsed as the choice. So parse only the post-</think> answer.
    answer = raw.split("</think>")[-1] if "</think>" in raw else raw
    low = answer.lower()

    # 1) Explicit requested format `Action: left`. Take the LAST such line — the final
    #    decision — not the first (the answer/notes may reference actions earlier).
    matches = [m for m in re.finditer(r"action\s*[:=]\s*\"?([a-z]+)\"?", low) if m.group(1) in space]
    if matches:
        return ParsedAction(action=matches[-1].group(1), source="model", raw=raw)

    # 2) Final non-empty line is (essentially) a bare action token.
    lines = [ln.strip() for ln in answer.strip().splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"[^a-z]", "", lines[-1].lower())
        if last in space:
            return ParsedAction(action=last, source="model", raw=raw)

    # 3) An action token appears somewhere in the answer prose -> parse-only repair.
    pattern = r"\b(" + "|".join(re.escape(a) for a in space) + r")\b"
    found = list(re.finditer(pattern, low))
    if found:
        return ParsedAction(action=found[-1].group(1), source="parse_repair", raw=raw)

    # 4) Nothing model-authored to act on. We do NOT substitute a legal action.
    return ParsedAction(action=None, source="invalid", raw=raw)


# A model's notes block. Primary form is a closed <notes>...</notes>; we also accept an
# unclosed <notes> that runs up to the Action line, since small models often forget the
# closing tag. Both are parse-only: we only read what the model already wrote. We search
# only the post-</think> answer so a notes block *quoted inside the reasoning* is ignored.
_NOTES_CLOSED = re.compile(r"<notes>\s*(.*?)\s*</notes>", re.IGNORECASE | re.DOTALL)
_NOTES_OPEN = re.compile(r"<notes>\s*(.*?)(?:\n\s*action\s*[:=]|$)", re.IGNORECASE | re.DOTALL)


def _extract_notes(raw: str) -> str | None:
    if not raw or not raw.strip():
        return None
    answer = raw.split("</think>")[-1] if "</think>" in raw else raw
    m = _NOTES_CLOSED.search(answer)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = _NOTES_OPEN.search(answer)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return None
