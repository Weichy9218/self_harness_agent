"""Game environments with a unified, non-substitutive interface."""

from .api import Game, Observation, StepResult
from .registry import available_games, make_game

__all__ = ["Game", "Observation", "StepResult", "available_games", "make_game"]
