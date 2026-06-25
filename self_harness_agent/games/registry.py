"""Game registry: name -> factory. Keeps runners decoupled from concrete envs."""

from __future__ import annotations

from .api import Game
from .game2048 import Game2048
from .sokoban import Sokoban
from .tetris import Tetris

_REGISTRY = {
    "2048": Game2048,
    "sokoban": Sokoban,
    "tetris": Tetris,
}


def available_games() -> list[str]:
    return list(_REGISTRY)


def make_game(name: str) -> Game:
    if name not in _REGISTRY:
        raise KeyError(f"unknown game {name!r}; available: {available_games()}")
    return _REGISTRY[name]()
