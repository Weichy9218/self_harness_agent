"""Game registry: name -> factory. Current games: Sokoban, Wordle."""

from __future__ import annotations

from .api import Game
from .sokoban import Sokoban
from .wordle import Wordle

_REGISTRY: dict[str, type[Game]] = {
    "sokoban": Sokoban,
    "wordle": Wordle,
}

# The h1-equivalent baseline harness for each game. Used by tests and runners
# that need to parametrise over games without knowing game-specific harness IDs.
_DEFAULT_HARNESS: dict[str, str] = {
    "sokoban": "h1",
    "wordle": "wh1",
}


def available_games() -> list[str]:
    return list(_REGISTRY)


def default_harness(game_name: str) -> str:
    if game_name not in _DEFAULT_HARNESS:
        raise KeyError(f"no default harness for {game_name!r}; available: {list(_DEFAULT_HARNESS)}")
    return _DEFAULT_HARNESS[game_name]


def make_game(name: str) -> Game:
    if name not in _REGISTRY:
        raise KeyError(f"unknown game {name!r}; available: {available_games()}")
    return _REGISTRY[name]()
