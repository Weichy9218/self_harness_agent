"""Stub models for tests and offline smoke runs — never used for real trajectories.

A stub reads the action vocabulary out of the prompt (the harness always lists it)
and emits a properly formatted `Action: <token>` reply. This exercises the agent loop
and parser without any API call. It is a *test double*, not a policy: trajectories
produced with a stub are tagged with the stub's name as actor and are not meant for
training.
"""

from __future__ import annotations

import random
import re


def _extract_choices(messages: list[dict]) -> list[str]:
    """Pull candidate action tokens from the harness-injected prompt text."""
    text = "\n".join(m["content"] for m in messages).lower()
    for marker in ("currently legal actions:", "valid actions:", "one of:"):
        idx = text.find(marker)
        if idx != -1:
            tail = text[idx + len(marker):]
            # take up to the end of that line / sentence
            tail = re.split(r"[\n.)]", tail, maxsplit=1)[0]
            toks = [t.strip(" `'\"") for t in tail.split(",")]
            toks = [t for t in toks if re.fullmatch(r"[a-z]+", t)]
            if toks:
                return toks
    return []


class StubModel:
    """Deterministic stub: always picks the first listed action."""

    def __init__(self, name: str = "stub:first") -> None:
        self._name = name

    def describe(self) -> str:
        return self._name

    def generate(self, messages: list[dict], **overrides) -> str:
        choices = _extract_choices(messages)
        pick = choices[0] if choices else "noop"
        return f"I will take a turn.\nAction: {pick}"


class RandomStubModel:
    """Seeded random stub: picks uniformly among the listed actions."""

    def __init__(self, seed: int = 0, name: str = "stub:random") -> None:
        self._rng = random.Random(seed)
        self._name = name

    def describe(self) -> str:
        return self._name

    def generate(self, messages: list[dict], **overrides) -> str:
        choices = _extract_choices(messages)
        pick = self._rng.choice(choices) if choices else "noop"
        return f"Thinking about the board.\nAction: {pick}"
