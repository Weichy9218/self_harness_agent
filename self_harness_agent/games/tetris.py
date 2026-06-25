"""Tetris environment — clean, from scratch, no best-placement logic.

A compact board (14 rows x 8 cols) with the 7 standard tetrominoes. Each turn the
model issues one action; then gravity pulls the active piece down by one row. When a
piece can no longer fall it locks, full rows clear and score, and the next piece (from
a seeded 7-bag) spawns. The game ends when a new piece cannot spawn.

Actions: left, right, rotate, down (soft drop one extra row), drop (hard drop + lock).

There is no placement scorer, no column-height heuristic, no lookahead beyond the
single `next` preview that real Tetris already shows. `simulate` reports the board
after one action+gravity, without spawning the next piece.
"""

from __future__ import annotations

import copy
import random

from .api import Game, Observation, StepResult

ROWS = 14
COLS = 8
ACTIONS = ["left", "right", "rotate", "down", "drop"]

# Base cells of each piece in its spawn orientation (row, col), in a minimal box.
_BASE = {
    "I": [(0, 0), (0, 1), (0, 2), (0, 3)],
    "O": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "T": [(0, 0), (0, 1), (0, 2), (1, 1)],
    "S": [(0, 1), (0, 2), (1, 0), (1, 1)],
    "Z": [(0, 0), (0, 1), (1, 1), (1, 2)],
    "J": [(0, 0), (1, 0), (1, 1), (1, 2)],
    "L": [(0, 2), (1, 0), (1, 1), (1, 2)],
}
_BOX = {"I": 4, "O": 2, "T": 3, "S": 3, "Z": 3, "J": 3, "L": 3}
LINE_SCORE = {0: 0, 1: 1, 2: 3, 3: 5, 4: 8}


def _normalize(cells):
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    norm = sorted((r - min_r, c - min_c) for r, c in cells)
    h = max(r for r, _ in norm) + 1
    w = max(c for _, c in norm) + 1
    return norm, h, w


def _rotations(piece: str):
    """All distinct rotation states as normalized cell lists."""
    n = _BOX[piece]
    cells = _BASE[piece]
    states = []
    seen = set()
    cur = cells
    for _ in range(4):
        norm, h, w = _normalize(cur)
        key = tuple(norm)
        if key not in seen:
            seen.add(key)
            states.append((norm, h, w))
        # rotate 90deg CW within an n x n box: (r, c) -> (c, n-1-r)
        cur = [(c, n - 1 - r) for r, c in cur]
    return states


_ROTATIONS = {p: _rotations(p) for p in _BASE}


def _collides(board, cells, pos) -> bool:
    pr, pc = pos
    for dr, dc in cells:
        r, c = pr + dr, pc + dc
        if c < 0 or c >= COLS or r >= ROWS:
            return True
        if r >= 0 and board[r][c]:
            return True
    return False


def _lock(board, cells, pos):
    new = [row[:] for row in board]
    pr, pc = pos
    for dr, dc in cells:
        r, c = pr + dr, pc + dc
        if 0 <= r < ROWS and 0 <= c < COLS:
            new[r][c] = 1
    return new


def _clear_lines(board):
    kept = [row for row in board if not all(row)]
    cleared = ROWS - len(kept)
    while len(kept) < ROWS:
        kept.insert(0, [0] * COLS)
    return kept, cleared


class Tetris(Game):
    name = "tetris"
    action_space = list(ACTIONS)

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._board = [[0] * COLS for _ in range(ROWS)]
        self._queue: list[str] = []
        self._cur = "I"
        self._rot = 0
        self._pos = [0, 0]
        self._score = 0.0
        self._steps = 0
        self._lines = 0
        self._pieces = 0
        self._over = False

    # ---- piece queue ---------------------------------------------------------
    def _refill(self) -> None:
        while len(self._queue) < 2:
            bag = list(_BASE.keys())
            self._rng.shuffle(bag)
            self._queue.extend(bag)

    def _cells(self, piece=None, rot=None):
        piece = piece if piece is not None else self._cur
        rot = rot if rot is not None else self._rot
        states = _ROTATIONS[piece]
        norm, h, w = states[rot % len(states)]
        return norm, h, w

    def _spawn(self) -> bool:
        """Spawn the next piece. Returns False if it collides (game over)."""
        self._refill()
        self._cur = self._queue.pop(0)
        self._rot = 0
        _, _, w = self._cells(self._cur, 0)
        self._pos = [0, (COLS - w) // 2]
        self._refill()
        cells, _, _ = self._cells()
        if _collides(self._board, cells, self._pos):
            self._over = True
            return False
        return True

    # ---- Game interface ------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        self._rng = random.Random(0 if seed is None else seed)
        self._board = [[0] * COLS for _ in range(ROWS)]
        self._queue = []
        self._score = 0.0
        self._steps = 0
        self._lines = 0
        self._pieces = 0
        self._over = False
        self._spawn()
        return self.current_observation()

    def _overlay_board(self):
        """Board with the active piece written in (2 = active), for rendering/obs."""
        cells, _, _ = self._cells()
        grid = [row[:] for row in self._board]
        pr, pc = self._pos
        for dr, dc in cells:
            r, c = pr + dr, pc + dc
            if 0 <= r < ROWS and 0 <= c < COLS:
                grid[r][c] = 2
        return grid

    def current_observation(self) -> Observation:
        nxt = self._queue[0] if self._queue else None
        return Observation(
            game=self.name,
            state={
                "board": [row[:] for row in self._board],
                "active_piece": self._cur,
                "rotation": self._rot,
                "position": list(self._pos),
                "next_piece": nxt,
            },
            legal_actions=list(ACTIONS),
            score=self._score,
            steps=self._steps,
            terminal=self._over,
            info={"lines_cleared": self._lines, "pieces_placed": self._pieces},
        )

    def legal_actions(self, obs: Observation) -> list[str]:
        return list(ACTIONS)

    def _resolve(self, board, cur, rot, pos, action):
        """Apply one action then gravity. Pure. Returns dict with outcome.

        Does NOT spawn the next piece — that is the env's stochastic-ish step that
        `simulate` deliberately omits.
        """
        pos = list(pos)
        locked = False

        if action == "left":
            if not _collides(board, _ROTATIONS[cur][rot][0], (pos[0], pos[1] - 1)):
                pos[1] -= 1
        elif action == "right":
            if not _collides(board, _ROTATIONS[cur][rot][0], (pos[0], pos[1] + 1)):
                pos[1] += 1
        elif action == "rotate":
            nrot = (rot + 1) % len(_ROTATIONS[cur])
            if not _collides(board, _ROTATIONS[cur][nrot][0], pos):
                rot = nrot
        elif action == "down":
            if not _collides(board, _ROTATIONS[cur][rot][0], (pos[0] + 1, pos[1])):
                pos[0] += 1
            else:
                locked = True
        elif action == "drop":
            while not _collides(board, _ROTATIONS[cur][rot][0], (pos[0] + 1, pos[1])):
                pos[0] += 1
            locked = True
        else:
            raise ValueError(f"{action!r} is not in action_space {ACTIONS}")

        # gravity, unless this action already locked the piece
        if not locked:
            if not _collides(board, _ROTATIONS[cur][rot][0], (pos[0] + 1, pos[1])):
                pos[0] += 1
            else:
                locked = True

        cleared = 0
        new_board = board
        if locked:
            new_board = _lock(board, _ROTATIONS[cur][rot][0], pos)
            new_board, cleared = _clear_lines(new_board)
        return {"board": new_board, "rot": rot, "pos": pos, "locked": locked, "cleared": cleared}

    def step(self, action: str) -> StepResult:
        if action not in ACTIONS:
            raise ValueError(f"{action!r} is not in action_space {ACTIONS}")
        if self._over:
            return StepResult(obs=self.current_observation(), reward=0.0, terminal=True,
                              info={"already_over": True})
        out = self._resolve(self._board, self._cur, self._rot, self._pos, action)
        self._board = out["board"]
        self._rot = out["rot"]
        self._pos = out["pos"]
        self._steps += 1
        reward = float(LINE_SCORE.get(out["cleared"], 0))
        self._lines += out["cleared"]
        self._score += reward
        if out["locked"]:
            self._pieces += 1
            self._spawn()  # may set self._over
        obs = self.current_observation()
        return StepResult(obs=obs, reward=reward, terminal=self._over,
                          info={"locked": out["locked"], "cleared": out["cleared"]})

    def simulate(self, obs: Observation, action: str) -> Observation:
        board = [row[:] for row in obs.state["board"]]
        cur = obs.state["active_piece"]
        rot = obs.state["rotation"]
        pos = obs.state["position"]
        out = self._resolve(board, cur, rot, pos, action)
        return Observation(
            game=self.name,
            state={
                "board": out["board"],
                "active_piece": cur,
                "rotation": out["rot"],
                "position": out["pos"],
                "next_piece": obs.state.get("next_piece"),
            },
            legal_actions=list(ACTIONS),
            score=obs.score + float(LINE_SCORE.get(out["cleared"], 0)),
            steps=obs.steps + 1,
            terminal=False,
            info={"locked": out["locked"], "cleared": out["cleared"],
                  "note": "after action+gravity, before next-piece spawn"},
        )

    def is_terminal(self, obs: Observation) -> bool:
        return bool(obs.terminal)

    def render_text(self, obs: Observation) -> str:
        # Re-derive the overlay from the obs so render reflects exactly that snapshot.
        board = [row[:] for row in obs.state["board"]]
        cur = obs.state["active_piece"]
        rot = obs.state["rotation"]
        pr, pc = obs.state["position"]
        for dr, dc in _ROTATIONS[cur][rot][0]:
            r, c = pr + dr, pc + dc
            if 0 <= r < ROWS and 0 <= c < COLS:
                board[r][c] = 2
        glyph = {0: ".", 1: "#", 2: "O"}
        lines = ["".join(glyph[v] for v in row) for row in board]
        nxt = obs.state.get("next_piece")
        lines.append(f"next: {nxt}")
        return "\n".join(lines)
