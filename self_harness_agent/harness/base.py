"""Harness base: the swappable scaffold object + non-substitutive action parsing.

A Harness may *guide, expose, parse, and log*. It must NOT choose the final action
for the model. Concretely:

  - `build_messages` may format the board, summarize state, surface the legal-action
    set, and state output-format rules. It must never emit a recommended/best move,
    a planner result, an oracle, or a ranked list of moves.
  - `parse_action` performs *parse-only* repair: it extracts the action token the
    model itself wrote. It never invents a token the model did not write, and never
    falls back to a default/legal action. Unparseable output -> action=None.

The Harness is the surface a stronger "meta-harness" model will later edit; keeping it
a clean, declared object (with `injected_texts` for audit) is what makes that safe.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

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


class Harness(ABC):
    harness_id: str = "base"
    # Whether this harness surfaces the *currently-legal subset* to the model.
    # (The full action vocabulary is always available; this is the dynamic subset.)
    exposes_legal_actions: bool = False

    @abstractmethod
    def build_messages(self, game: Game, obs: Observation, history: list[dict]) -> list[dict]:
        """Return OpenAI-style chat messages for this turn."""

    def injected_texts(self, game: Game, obs: Observation, history: list[dict]) -> list[str]:
        """All text this harness injects this turn — the surface a leak audit scans."""
        return [m["content"] for m in self.build_messages(game, obs, history)]

    def parse_action(self, raw_output: str, obs: Observation, action_space: list[str]) -> ParsedAction:
        """Parse-only extraction of the model's action. Shared by all harnesses."""
        return _extract_action(raw_output, action_space)


def _extract_action(raw: str, action_space: list[str]) -> ParsedAction:
    space = [a.lower() for a in action_space]
    if not raw or not raw.strip():
        return ParsedAction(action=None, source="invalid", raw=raw or "")
    low = raw.lower()

    # 1) Explicit requested format: a line like `Action: left`.
    m = re.search(r"action\s*[:=]\s*\"?([a-z]+)\"?", low)
    if m and m.group(1) in space:
        return ParsedAction(action=m.group(1), source="model", raw=raw)

    # 2) Final non-empty line is (essentially) a bare action token.
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"[^a-z]", "", lines[-1].lower())
        if last in space:
            return ParsedAction(action=last, source="model", raw=raw)

    # 3) An action token appears somewhere in the prose -> parse-only repair.
    pattern = r"\b(" + "|".join(re.escape(a) for a in space) + r")\b"
    found = list(re.finditer(pattern, low))
    if found:
        return ParsedAction(action=found[-1].group(1), source="parse_repair", raw=raw)

    # 4) Nothing model-authored to act on. We do NOT substitute a legal action.
    return ParsedAction(action=None, source="invalid", raw=raw)
