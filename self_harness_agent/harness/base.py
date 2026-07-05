"""Harness base: swappable scaffold + non-substitutive parsing + tool interface.

A Harness may *guide, expose, parse, log, and offer tools*. It must NOT:
  - choose the final action for the model (non-substitution invariant),
  - recommend/rank moves (leak_audit scans injected_texts for banned patterns),
  - expose simulate() as a tool for games where feedback depends on the secret
    (e.g. Wordle), since that is oracle-level leakage.

Tool interface (optional per harness):
  `available_tools(game, obs)` returns a list of ToolSpec — what the model may call
  this turn before committing an action. Default: none (constant-rail harnesses).
  `call_tool(name, args, game, obs)` executes a named tool and returns a text result.
  The agent loop calls these; the model signals a call with: Tool: name(args)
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
      - "parse_repair": LEGACY — prose-salvaged action. No longer produced by the
                        parser (Edit B removed prose-salvage); the value is retained
                        because on-disk trajectories from earlier runs still carry it.
      - "invalid":      no action token found; action is None.
    """

    action: str | None
    source: str
    raw: str


@dataclass
class StepSignals:
    """Observed facts the loop feeds to a contingent harness's assist() decision.

    All fields are facts about what just happened — never recommendations.
      prev_state_changed: did the model's last executed action change the game state?
      repeat_state:       is the current state a previously-visited one? (cycle signal)
      no_progress_steps:  consecutive turns whose executed action did not change state.
      prev_raw_len:       char length of the model's previous output (verbosity signal).
    """

    prev_action: str | None = None
    prev_state_changed: bool | None = None
    repeat_state: bool = False
    no_progress_steps: int = 0
    prev_raw_len: int = 0


@dataclass
class AssistDecision:
    """A contingent harness's per-turn intervention decision. Default = no intervention.

    `hint` is a fact-only nudge the harness appends to the current user turn. It must
    contain no recommended/best/ranked move (scanned by leak_audit via injected_texts).
    """

    triggered: bool = False
    trigger_types: list[str] = field(default_factory=list)
    hint: str = ""
    offer_notes: bool = False


@dataclass
class ToolSpec:
    """Describes a tool the harness exposes to the model for this turn.

    The model calls it by writing a line in its output: Tool: <name>(<args>)
    The loop executes the call, appends the result as a user message, and lets
    the model regenerate (up to max_tool_rounds times before committing an action).

    Tools must be fact-returning (no recommendations) and must not bypass the
    non-substitution invariant. A tool that returns "push left" is forbidden;
    a tool that returns "pushing left would leave box at (3,2)" is fine.
    """

    name: str           # lowercase identifier, matched against model output
    description: str    # shown in the system prompt so the model knows what to call
    arg_hint: str = ""  # brief arg description, e.g. "one action from the action space"


class Harness(ABC):
    harness_id: str = "base"
    # Whether this harness surfaces the currently-legal action subset to the model.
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

        May include the board, legal actions, recent history, and (for H3) a contingent
        mirror hint. Must never contain a recommended/best move or a solver result.
        """

    def assist(
        self, game: Game, obs: Observation, history: list[dict], signals: "StepSignals"
    ) -> "AssistDecision":
        """Decide whether to inject a fact-only nudge this turn. Default: never.

        Override in contingent harnesses (H3, H3r). The decision is computed once per
        step, recorded for metrics, and passed to build_messages + injected_texts.
        """
        return AssistDecision()

    def available_tools(self, game: Game, obs: Observation) -> list[ToolSpec]:
        """Tools the model may call before committing an action. Default: none.

        Override to expose look-ahead or diagnostic tools. Each tool must be
        fact-returning and must NOT expose oracle information (e.g. do not expose
        simulate() for Wordle where feedback depends on the secret).
        """
        return []

    def call_tool(self, name: str, args: str, game: Game, obs: Observation) -> str:
        """Execute a tool call and return the result as plain text.

        Raise ValueError for unknown tool names. Override alongside available_tools().
        """
        raise ValueError(f"no tool named '{name}' (harness {self.harness_id!r})")

    def repair_note(self, parsed_action: str | None, game: Game, obs: Observation) -> str:
        """Re-prompt text after an illegal/unparseable action.

        Default uses the *static* action vocabulary so baseline harnesses stay comparable.
        Override in contingent harnesses to list the currently-legal subset (a fact).
        """
        return _repair_note_static(parsed_action, game.action_space)

    def injected_texts(
        self,
        game: Game,
        obs: Observation,
        history: list[dict],
        assist: "AssistDecision | None" = None,
    ) -> list[str]:
        """Harness-authored text this turn — the surface leak_audit scans.

        Default: every message content (correct for harnesses that never thread model
        tokens back). Harnesses that re-inject model notes or prior assistant turns MUST
        override this to exclude that model-authored text.
        """
        return [m["content"] for m in self.build_messages(game, obs, history, assist)]

    def parse_action(self, raw_output: str, obs: Observation, action_space: list[str]) -> ParsedAction:
        """Parse-only extraction of the model's action. Shared by all harnesses."""
        return _extract_action(raw_output, action_space)

    def extract_notes(self, raw_output: str) -> str | None:
        """Parse-only extraction of the model's <notes>...</notes> block.

        Returns the inner text (stripped) or None if absent. Never invents content.
        """
        return _extract_notes(raw_output)


def _repair_note_static(parsed_action: str | None, action_space: list[str]) -> str:
    vocab = ", ".join(action_space[:20])
    suffix = ", ..." if len(action_space) > 20 else ""
    if parsed_action is None:
        return (
            "Your reply did not contain a recognizable action. Reply with exactly one "
            f"action from: {vocab}{suffix}. End with a line: Action: <action>."
        )
    return (
        f"The action '{parsed_action}' cannot be applied right now. Choose a different "
        f"action from: {vocab}{suffix}. End with a line: Action: <action>."
    )


def _extract_action(raw: str, action_space: list[str]) -> ParsedAction:
    space = [a.lower() for a in action_space]
    if not raw or not raw.strip():
        return ParsedAction(action=None, source="invalid", raw=raw or "")

    # Thinking models emit reasoning before </think>; parse only the post-</think> answer
    # so candidate mentions inside reasoning don't shadow the final decision.
    answer = raw.split("</think>")[-1] if "</think>" in raw else raw
    low = answer.lower()

    # 1) Explicit format `Action: word` — take the LAST such line (the final decision).
    matches = [m for m in re.finditer(r"action\s*[:=]\s*\"?([a-z]+)\"?", low) if m.group(1) in space]
    if matches:
        return ParsedAction(action=matches[-1].group(1), source="model", raw=raw)

    # 2) Final non-empty line is essentially a bare action token.
    lines = [ln.strip() for ln in answer.strip().splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"[^a-z]", "", lines[-1].lower())
        if last in space:
            return ParsedAction(action=last, source="model", raw=raw)

    # No explicit `Action:` and no bare-token final line → the model did not commit an
    # action this turn. Return None so the loop reprompts (and terminates on repeated
    # failure via the non-substitution invariant) rather than salvaging a direction word
    # from prose. Prose-salvage (formerly source="parse_repair") silently substituted for
    # the model whenever it never wrote a decision — that contaminated trajectories with
    # actions the model never authored (~54% of "actions" at max_tokens=1024). Removing it
    # makes clean runs 100% model-authored. See docs/next_steps.md Step 1 (Edit B).
    return ParsedAction(action=None, source="invalid", raw=raw)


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
