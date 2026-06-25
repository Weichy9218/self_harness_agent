"""Harness registry: id -> factory."""

from __future__ import annotations

from .base import Harness, ParsedAction
from .h0plus import H0Plus
from .no_harness import NoHarness

_REGISTRY = {
    "raw": NoHarness,
    "h0plus": H0Plus,
}


def available_harnesses() -> list[str]:
    return list(_REGISTRY)


def make_harness(harness_id: str) -> Harness:
    if harness_id not in _REGISTRY:
        raise KeyError(f"unknown harness {harness_id!r}; available: {available_harnesses()}")
    return _REGISTRY[harness_id]()
