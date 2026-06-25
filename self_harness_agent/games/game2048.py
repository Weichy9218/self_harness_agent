"""2048 environment — clean, from scratch, no solver.

4x4 board, actions up/down/left/right. A move slides and merges tiles in the chosen
direction; score increases by the value of each merge. After any board-changing move
a new tile (2 with prob 0.9, else 4) spawns in a random empty cell. The game is
terminal when no move changes the board.

There is deliberately NO heuristic, expectimax, or best-move logic here. `simulate`
returns only the post-slide board (before the random spawn).
"""

from __future__ import annotations

import copy
import random

from .api import Game, Observation, StepResult

ACTIONS = ["up", "down", "left", "right"]
SIZE = 4


def _compress_merge_row(row: list[int]) -> tuple[list[int], int]:
    """Slide a single row to the LEFT and merge. Returns (new_row, gained_score)."""
    tiles = [v for v in row if v != 0]
    merged: list[int] = []
    gained = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            value = tiles[i] * 2
            merged.append(value)
            gained += value
            i += 2
        else:
            merged.append(tiles[i])
            i += 1
    merged.extend([0] * (SIZE - len(merged)))
    return merged, gained


def _move_board(board: list[list[int]], action: str) -> tuple[list[list[int]], int, bool]:
    """Apply a slide+merge in `action` direction. Returns (board, gained, changed)."""
    b = copy.deepcopy(board)
    if action == "left":
        rows = b
        new_rows, gained = [], 0
        for r in rows:
            nr, g = _compress_merge_row(r)
            new_rows.append(nr)
            gained += g
        result = new_rows
    elif action == "right":
        new_rows, gained = [], 0
        for r in b:
            nr, g = _compress_merge_row(r[::-1])
            new_rows.append(nr[::-1])
            gained += g
        result = new_rows
    elif action == "up":
        cols = [[b[r][c] for r in range(SIZE)] for c in range(SIZE)]
        new_cols, gained = [], 0
        for col in cols:
            nc, g = _compress_merge_row(col)
            new_cols.append(nc)
            gained += g
        result = [[new_cols[c][r] for c in range(SIZE)] for r in range(SIZE)]
    elif action == "down":
        cols = [[b[r][c] for r in range(SIZE)] for c in range(SIZE)]
        new_cols, gained = [], 0
        for col in cols:
            nc, g = _compress_merge_row(col[::-1])
            new_cols.append(nc[::-1])
            gained += g
        result = [[new_cols[c][r] for c in range(SIZE)] for r in range(SIZE)]
    else:
        raise ValueError(f"unknown action: {action!r}")

    changed = result != board
    return result, gained, changed


class Game2048(Game):
    name = "2048"
    action_space = list(ACTIONS)

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._board = [[0] * SIZE for _ in range(SIZE)]
        self._score = 0.0
        self._steps = 0

    # ---- helpers -------------------------------------------------------------
    def _empty_cells(self, board: list[list[int]]) -> list[tuple[int, int]]:
        return [(r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == 0]

    def _spawn(self) -> None:
        empties = self._empty_cells(self._board)
        if not empties:
            return
        r, c = self._rng.choice(empties)
        self._board[r][c] = 2 if self._rng.random() < 0.9 else 4

    def _legal_from_board(self, board: list[list[int]]) -> list[str]:
        legal = []
        for a in ACTIONS:
            _, _, changed = _move_board(board, a)
            if changed:
                legal.append(a)
        return legal

    def _max_tile(self, board: list[list[int]]) -> int:
        return max(max(row) for row in board)

    # ---- Game interface ------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        self._rng = random.Random(0 if seed is None else seed)
        self._board = [[0] * SIZE for _ in range(SIZE)]
        self._score = 0.0
        self._steps = 0
        self._spawn()
        self._spawn()
        return self.current_observation()

    def current_observation(self) -> Observation:
        board = copy.deepcopy(self._board)
        legal = self._legal_from_board(board)
        terminal = len(legal) == 0
        return Observation(
            game=self.name,
            state={"board": board},
            legal_actions=legal,
            score=self._score,
            steps=self._steps,
            terminal=terminal,
            info={"max_tile": self._max_tile(board)},
        )

    def legal_actions(self, obs: Observation) -> list[str]:
        return self._legal_from_board(obs.state["board"])

    def step(self, action: str) -> StepResult:
        if action not in ACTIONS:
            raise ValueError(f"{action!r} is not in action_space {ACTIONS}")
        new_board, gained, changed = _move_board(self._board, action)
        if not changed:
            # A non-changing move is illegal in 2048; the caller (agent loop) is
            # responsible for never reaching here. We surface it as a no-op with
            # an explicit flag rather than silently substituting another move.
            obs = self.current_observation()
            return StepResult(obs=obs, reward=0.0, terminal=obs.terminal,
                              info={"illegal_no_change": True})
        self._board = new_board
        self._score += gained
        self._steps += 1
        self._spawn()
        obs = self.current_observation()
        return StepResult(obs=obs, reward=float(gained), terminal=obs.terminal,
                          info={"max_tile": self._max_tile(self._board)})

    def simulate(self, obs: Observation, action: str) -> Observation:
        board = obs.state["board"]
        new_board, gained, changed = _move_board(board, action)
        return Observation(
            game=self.name,
            state={"board": new_board},
            legal_actions=self._legal_from_board(new_board),
            score=obs.score + gained,
            steps=obs.steps + (1 if changed else 0),
            terminal=len(self._legal_from_board(new_board)) == 0,
            info={"changed": changed, "max_tile": self._max_tile(new_board),
                  "note": "post-slide, before random spawn"},
        )

    def is_terminal(self, obs: Observation) -> bool:
        return len(self._legal_from_board(obs.state["board"])) == 0

    def render_text(self, obs: Observation) -> str:
        board = obs.state["board"]
        width = max(4, max(len(str(v)) for row in board for v in row) + 1)
        lines = []
        for row in board:
            cells = "".join(("." if v == 0 else str(v)).rjust(width) for v in row)
            lines.append(cells)
        return "\n".join(lines)
