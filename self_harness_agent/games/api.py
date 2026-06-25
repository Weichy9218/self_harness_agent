"""Unified game-environment contract for self_harness_agent.

Core responsibility: define the interface every game implements. The contract is
deliberately *thin and non-substitutive*:

  - It exposes ground-truth facts: current state, legal actions, score, terminality.
  - `simulate()` returns the resulting state of an action and nothing else: it must
    NOT score, rank, or recommend. There is no solver / planner / oracle anywhere
    in this layer.

All action *selection* therefore lives outside the env (in the model). The env only
tells you what is true and what would happen, never what to do.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    """A serializable snapshot of the game from the actor's point of view.

    `state` is a plain JSON-able structure (dicts/lists/ints) so it can be dropped
    straight into a trajectory. It contains facts only — no hints.
    """

    game: str
    state: Any
    legal_actions: list[str]
    score: float
    steps: int
    terminal: bool
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "game": self.game,
            "state": self.state,
            "legal_actions": list(self.legal_actions),
            "score": self.score,
            "steps": self.steps,
            "terminal": self.terminal,
            "info": dict(self.info),
        }


@dataclass
class StepResult:
    obs: Observation
    reward: float
    terminal: bool
    info: dict = field(default_factory=dict)


class Game(ABC):
    """Abstract base for a turn-based, text-renderable game environment.

    Subclasses must guarantee:
      - `reset(seed)` is deterministic given the seed.
      - `action_space` is the full static vocabulary of action tokens.
      - `legal_actions(obs)` is the currently-valid subset (may equal action_space).
      - `simulate` is pure (no mutation of live state) and gives only the resulting
        Observation of applying the *deterministic* part of an action.
    """

    name: str = "game"
    # Full static action vocabulary. The model always needs this to act at all;
    # whether the *currently-legal subset* is surfaced is a harness decision.
    action_space: list[str] = []

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        ...

    @abstractmethod
    def legal_actions(self, obs: Observation) -> list[str]:
        ...

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Apply `action` to the live game and advance one turn."""

    @abstractmethod
    def simulate(self, obs: Observation, action: str) -> Observation:
        """Pure look-ahead: the resulting Observation if `action` were applied.

        Implementations apply only the *deterministic* consequence of the action
        (e.g. the slide/merge or the piece move) and skip any random event such as
        a new-tile or new-piece spawn, so the result is well-defined. This is an
        information primitive for the model, never a recommendation.
        """

    @abstractmethod
    def is_terminal(self, obs: Observation) -> bool:
        ...

    @abstractmethod
    def render_text(self, obs: Observation) -> str:
        """Human-readable board text. Facts only — never a hint or suggestion."""

    @abstractmethod
    def current_observation(self) -> Observation:
        """Return an Observation reflecting the live game state."""
