"""Harness registry: id -> factory."""

from __future__ import annotations

from .base import Harness, ParsedAction
from .h0 import H0
from .h1 import H1
from .h2 import H2

_REGISTRY = {
    "h0": H0,
    "h1": H1,
    "h2": H2,
}


def available_harnesses() -> list[str]:
    return list(_REGISTRY)


def make_harness(harness_id: str) -> Harness:
    if harness_id not in _REGISTRY:
        raise KeyError(f"unknown harness {harness_id!r}; available: {available_harnesses()}")
    return _REGISTRY[harness_id]()
