"""Sokoban environment — clean, from scratch, no solver / no BFS / no planner.

The player (`@`) pushes boxes (`$`) onto targets (`.`). A box on a target shows as
`*`, the player on a target as `+`, walls as `#`. The level is solved when every
target holds a box. Movement into a wall, or pushing a box into a wall/another box,
is a no-op for that turn (the turn is still consumed).

Levels are small hand-authored grids. There is intentionally no search, no distance
heuristic, and no hint about which push helps — `simulate` only reports the resulting
grid of a move.
"""

from __future__ import annotations

import copy

from .api import Game, Observation, StepResult

ACTIONS = ["up", "down", "left", "right"]
_DELTA = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

# Small solvable levels. Each is parsed into walls/targets (static) and the dynamic
# player + box positions.
# Hand-authored solvable levels, graded by BFS-optimal push/move length so that a
# capable multi-turn agent is NOT at ceiling (the old 3 tiny levels were solved ~100%).
# Each level's minimal solution length (verified by external BFS) is noted; difficulty rises
# with box count + path length + deadlock risk. `seed % len(LEVELS)` selects the level, and
# `info["level"]` carries the index so analysis groups by real difficulty.
LEVELS: list[list[str]] = [
    [  # L0 — 2 boxes, optimal 8 (easy anchor: confirms the loop/ceiling, not a real test)
        "#######",
        "#@    #",
        "# $   #",
        "#   $ #",
        "# .  .#",
        "#######",
    ],
    [  # L1 — 2 boxes, optimal 14 (centered player, split targets)
        "#######",
        "#  @  #",
        "# $ $ #",
        "#     #",
        "#.   .#",
        "#######",
    ],
    [  # L2 — 2 boxes, optimal 15 (interior wall forces repositioning)
        "#######",
        "#@ .  #",
        "# $   #",
        "#  #  #",
        "#   $ #",
        "#  .  #",
        "#######",
    ],
    [  # L3 — 4 boxes in a row, optimal 18 (ordering + no self-block)
        "########",
        "#@     #",
        "# $$$$ #",
        "#      #",
        "# .... #",
        "#      #",
        "########",
    ],
    [  # L4 — 3 boxes, optimal 19 (scattered targets, deadlock risk)
        "########",
        "#@     #",
        "# $$$  #",
        "#      #",
        "# . .  #",
        "#   .  #",
        "########",
    ],
    [  # L5 — 3 boxes, optimal 25 (hardest: corner targets, tight budget)
        "########",
        "#@     #",
        "# $$$  #",
        "#      #",
        "#..    #",
        "#.     #",
        "########",
    ],
]

STEP_PENALTY = -0.1
SOLVE_BONUS = 1.0


def _parse(level: list[str]):
    walls = set()
    targets = set()
    boxes = []
    player = None
    for r, line in enumerate(level):
        for c, ch in enumerate(line):
            if ch == "#":
                walls.add((r, c))
            elif ch == ".":
                targets.add((r, c))
            elif ch == "$":
                boxes.append((r, c))
            elif ch == "*":
                targets.add((r, c))
                boxes.append((r, c))
            elif ch == "@":
                player = (r, c)
            elif ch == "+":
                targets.add((r, c))
                player = (r, c)
    return walls, targets, sorted(boxes), player, len(level), max(len(l) for l in level)


def _grid(walls, targets, boxes, player, rows, cols) -> list[str]:
    boxset = set(boxes)
    out = []
    for r in range(rows):
        row = ""
        for c in range(cols):
            pos = (r, c)
            if pos in walls:
                row += "#"
            elif pos == player and pos in targets:
                row += "+"
            elif pos == player:
                row += "@"
            elif pos in boxset and pos in targets:
                row += "*"
            elif pos in boxset:
                row += "$"
            elif pos in targets:
                row += "."
            else:
                row += " "
        out.append(row)
    return out


def _apply(walls, boxes, player, action):
    """Pure move. Returns (new_boxes, new_player, changed)."""
    dr, dc = _DELTA[action]
    pr, pc = player
    nr, nc = pr + dr, pc + dc
    boxset = set(boxes)
    if (nr, nc) in walls:
        return list(boxes), player, False
    if (nr, nc) in boxset:
        # try to push the box one further cell
        br, bc = nr + dr, nc + dc
        if (br, bc) in walls or (br, bc) in boxset:
            return list(boxes), player, False
        new_boxes = [(br, bc) if b == (nr, nc) else b for b in boxes]
        return sorted(new_boxes), (nr, nc), True
    return list(boxes), (nr, nc), True


class Sokoban(Game):
    name = "sokoban"
    action_space = list(ACTIONS)

    def __init__(self, level_index: int = 0) -> None:
        self._default_level = level_index
        self._level_index = level_index
        self._load(level_index)

    def _load(self, idx: int) -> None:
        self._walls, self._targets, self._boxes, self._player, self._rows, self._cols = _parse(
            LEVELS[idx % len(LEVELS)]
        )
        self._score = 0.0
        self._steps = 0

    def _is_goal_state(self, boxes) -> bool:
        return set(boxes) == set(self._targets)

    def reset(self, seed: int | None = None) -> Observation:
        # `seed` selects the level deterministically so multi-episode runs cover the
        # level set; there is no other randomness in Sokoban.
        idx = self._default_level if seed is None else (seed % len(LEVELS))
        self._level_index = idx
        self._load(idx)
        return self.current_observation()

    def current_observation(self) -> Observation:
        grid = _grid(self._walls, self._targets, self._boxes, self._player, self._rows, self._cols)
        solved = self._is_goal_state(self._boxes)
        return Observation(
            game=self.name,
            state={
                "grid": grid,
                "player": list(self._player),
                "boxes": [list(b) for b in self._boxes],
                "targets": [list(t) for t in sorted(self._targets)],
            },
            legal_actions=list(ACTIONS),  # full action space is always accepted
            score=self._score,
            steps=self._steps,
            terminal=solved,
            info={"solved": solved, "level": self._level_index,
                  "boxes_on_target": len(set(self._boxes) & set(self._targets)),
                  "num_targets": len(self._targets)},
        )

    def legal_actions(self, obs: Observation) -> list[str]:
        return list(ACTIONS)

    def step(self, action: str) -> StepResult:
        if action not in ACTIONS:
            raise ValueError(f"{action!r} is not in action_space {ACTIONS}")
        self._boxes, self._player, _changed = _apply(self._walls, self._boxes, self._player, action)
        self._steps += 1
        reward = STEP_PENALTY
        solved = self._is_goal_state(self._boxes)
        if solved:
            reward += SOLVE_BONUS
        self._score += reward
        obs = self.current_observation()
        return StepResult(obs=obs, reward=reward, terminal=solved,
                          info={"solved": solved, "level": self._level_index})

    def simulate(self, obs: Observation, action: str) -> Observation:
        walls = {tuple(w) for w in self._walls}  # walls are static for the loaded level
        boxes = [tuple(b) for b in obs.state["boxes"]]
        player = tuple(obs.state["player"])
        new_boxes, new_player, changed = _apply(walls, boxes, player, action)
        grid = _grid(self._walls, self._targets, new_boxes, new_player, self._rows, self._cols)
        solved = set(new_boxes) == set(self._targets)
        return Observation(
            game=self.name,
            state={
                "grid": grid,
                "player": list(new_player),
                "boxes": [list(b) for b in sorted(new_boxes)],
                "targets": [list(t) for t in sorted(self._targets)],
            },
            legal_actions=list(ACTIONS),
            score=obs.score + STEP_PENALTY + (SOLVE_BONUS if solved else 0.0),
            steps=obs.steps + 1,
            terminal=solved,
            info={"changed": changed, "solved": solved},
        )

    def is_terminal(self, obs: Observation) -> bool:
        return bool(obs.info.get("solved", False))

    def render_text(self, obs: Observation) -> str:
        return "\n".join(obs.state["grid"])
