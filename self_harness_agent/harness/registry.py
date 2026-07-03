"""Harness registry: id -> factory. The MetaX arms on Sokoban.

  h1  facts-only baseline (π₀ reference, no mirror)
  h2  cheat / oracle negative (injects the solver's move; leak_audit flags it)
  h3  contingent GENERIC mirror (no-op / no-progress)
  h3r random-mirror ablation (decorrelated timing + generic text)
  h3s SOKOBAN-SPECIFIC mirror (box-fixation + deadlock + committed-subgoal notes)
"""

from __future__ import annotations

from .base import Harness, ParsedAction
from .h1 import H1
from .h2 import H2
from .h3 import H3
from .h3r import H3Random
from .h3s import H3Sokoban

_REGISTRY = {
    "h1": H1,
    "h2": H2,
    "h3": H3,
    "h3r": H3Random,
    "h3s": H3Sokoban,
}


def available_harnesses() -> list[str]:
    return list(_REGISTRY)


def make_harness(harness_id: str) -> Harness:
    if harness_id not in _REGISTRY:
        raise KeyError(f"unknown harness {harness_id!r}; available: {available_harnesses()}")
    return _REGISTRY[harness_id]()
