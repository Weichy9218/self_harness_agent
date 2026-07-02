"""Game registry: name -> factory. Sokoban only (the current MetaX testbed)."""

from __future__ import annotations

from .api import Game
from .sokoban import Sokoban

_REGISTRY = {
    "sokoban": Sokoban,
}


def available_games() -> list[str]:
    return list(_REGISTRY)


def make_game(name: str) -> Game:
    if name not in _REGISTRY:
        raise KeyError(f"unknown game {name!r}; available: {available_games()}")
    return _REGISTRY[name]()
