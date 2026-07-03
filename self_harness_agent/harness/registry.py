"""Harness registry: id -> factory. The MetaX arms on Sokoban.

  h1  facts-only baseline (π₀ reference, no mirror)
  h2  cheat / oracle negative (injects the solver's move; leak_audit flags it)
  h3  Sokoban strategic-metacognitive mirror (deadlock + looping; box–target–path self-checks)
  h3r random/generic ablation of h3 (decorrelated timing + generic text + generic notes)
"""

from __future__ import annotations

from .base import Harness, ParsedAction
from .h1 import H1
from .h2 import H2
from .h3 import H3
from .h3r import H3Random

_REGISTRY = {
    "h1": H1,
    "h2": H2,
    "h3": H3,
    "h3r": H3Random,
}


def available_harnesses() -> list[str]:
    return list(_REGISTRY)


def make_harness(harness_id: str) -> Harness:
    if harness_id not in _REGISTRY:
        raise KeyError(f"unknown harness {harness_id!r}; available: {available_harnesses()}")
    return _REGISTRY[harness_id]()
