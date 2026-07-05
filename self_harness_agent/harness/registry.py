"""Harness registry: id -> factory.

Sokoban arms:
  h1   facts-only baseline (π₀ reference, no mirror)
  h2   oracle/cheat negative (injects solver move; leak_audit flags it)
  h3   Sokoban strategic-metacognitive mirror (deadlock + looping)
  h3r  random/generic ablation of h3

Wordle arms:
  wh1  facts-only baseline for Wordle (π₀ reference, no mirror)
"""

from __future__ import annotations

from .base import Harness, ParsedAction
from .h1 import H1
from .h1_wordle import H1Wordle
from .h2 import H2
from .h3 import H3
from .h3r import H3Random

_REGISTRY: dict[str, type[Harness]] = {
    "h1": H1,
    "h2": H2,
    "h3": H3,
    "h3r": H3Random,
    "wh1": H1Wordle,
}


def available_harnesses() -> list[str]:
    return list(_REGISTRY)


def make_harness(harness_id: str) -> Harness:
    if harness_id not in _REGISTRY:
        raise KeyError(f"unknown harness {harness_id!r}; available: {available_harnesses()}")
    return _REGISTRY[harness_id]()
