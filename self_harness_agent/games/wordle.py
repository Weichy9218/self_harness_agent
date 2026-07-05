"""Wordle environment — guess the 5-letter secret word in at most 6 attempts.

Per-letter feedback after each guess:
  G (green)  — correct letter, correct position
  Y (yellow) — correct letter, wrong position
  X (gray)   — letter not in the word at all

The secret is drawn deterministically from WORD_LIST by (seed % len(WORD_LIST)).
Action space = WORD_LIST (closed vocabulary). Any word in the list is legal on any
non-terminal step.

Note on simulate: like Sokoban, simulate() is a pure look-ahead that returns the
observation produced by a given action. Unlike Sokoban, the feedback for a new guess
depends on the secret word, which the model does not know — so no harness should ever
expose simulate as a model-callable tool (that would be oracle-level leakage).
"""

from __future__ import annotations

from .api import Game, Observation, StepResult

MAX_GUESSES = 6
WORD_LENGTH = 5
STEP_PENALTY = -0.1
SOLVE_BONUS = 1.0

# Closed answer + guess vocabulary. Answers are drawn from here; all guesses must be here.
WORD_LIST: list[str] = [
    "about", "above", "after", "agree", "ahead", "alert", "alien", "align",
    "alike", "allow", "alone", "along", "angel", "anger", "angle", "ankle",
    "apply", "arise", "array", "arrow", "asset", "avoid", "awake", "award",
    "aware", "badly", "basic", "batch", "beach", "begin", "being", "below",
    "bench", "black", "blade", "bland", "blank", "blast", "bleed", "blend",
    "blind", "block", "blood", "bloom", "blown", "board", "boost", "bound",
    "brain", "brand", "brave", "break", "breed", "brief", "bring", "broad",
    "broke", "brown", "build", "built", "burst", "cabin", "candy", "carry",
    "catch", "cause", "chain", "chair", "chaos", "charm", "chart", "chase",
    "cheap", "check", "chess", "chest", "chief", "child", "civil", "claim",
    "clash", "class", "clean", "clear", "click", "cliff", "climb", "close",
    "cloud", "coast", "color", "count", "court", "cover", "craft", "crane",
    "crash", "crazy", "cream", "crime", "cross", "crowd", "cruel", "crush",
    "curve", "daily", "dance", "death", "dense", "depth", "devil", "dirty",
    "doubt", "draft", "drain", "drawn", "dream", "dress", "drift", "drill",
    "drive", "drone", "drown", "early", "earth", "eight", "elite", "empty",
    "enjoy", "enter", "entry", "equal", "error", "event", "every", "exact",
    "exist", "extra", "faith", "false", "fancy", "fatal", "fault", "feast",
    "fence", "fever", "fiber", "field", "fifth", "fifty", "fight", "final",
    "first", "fixed", "flame", "float", "floor", "fluid", "focus", "force",
    "found", "front", "fruit", "fully", "funny", "giant", "given", "glass",
    "globe", "going", "grace", "grade", "grand", "grant", "graph", "grasp",
    "grass", "grave", "great", "green", "grief", "group", "grown", "guard",
    "guide", "guest", "happy", "harsh", "heart", "heavy", "hotel", "house",
    "human", "hurry", "ideal", "image", "index", "infer", "inner", "input",
    "ivory", "joint", "judge", "juice", "knife", "known", "label", "large",
    "laser", "later", "layer", "learn", "least", "legal", "level", "light",
    "limit", "local", "logic", "loose", "lower", "lucky", "lunch", "magic",
    "major", "maker", "march", "match", "medal", "media", "merge", "merit",
    "metal", "might", "minor", "modal", "model", "money", "month", "moral",
    "mount", "mouse", "movie", "music", "naval", "nerve", "never", "night",
    "noble", "noise", "north", "novel", "nurse", "occur", "ocean", "offer",
    "often", "olive", "order", "outer", "paint", "panel", "panic", "paper",
    "party", "pasta", "patch", "pause", "peace", "pearl", "penny", "phase",
    "phone", "photo", "piano", "pilot", "pixel", "pizza", "place", "plain",
    "plane", "plant", "plate", "point", "polar", "power", "press", "price",
    "pride", "prime", "print", "prize", "proof", "prose", "proud", "prove",
    "pulse", "quiet", "quite", "quota", "quote", "radar", "radio", "raise",
    "rally", "range", "rapid", "ratio", "reach", "ready", "realm", "rebel",
    "relay", "reply", "rider", "ridge", "right", "river", "robot", "rocky",
    "rough", "round", "route", "royal", "ruler", "rural", "saint", "salad",
    "sauce", "scale", "scene", "scope", "score", "scout", "sense", "serve",
    "seven", "shade", "shake", "shall", "shame", "shape", "share", "shark",
    "sharp", "shelf", "shell", "shift", "shine", "shirt", "shock", "short",
    "shout", "sight", "silly", "since", "sixth", "sixty", "skill", "skull",
    "sleep", "slice", "slide", "slope", "small", "smart", "smile", "smoke",
    "solar", "solid", "sorry", "space", "spark", "speak", "speed", "spend",
    "spine", "sport", "spray", "squad", "stack", "staff", "stand", "stark",
    "start", "state", "steam", "steel", "stone", "storm", "story", "straw",
    "study", "style", "suite", "super", "swear", "sweet", "swift", "sword",
    "table", "taste", "teach", "tense", "terms", "theme", "thick", "thing",
    "think", "third", "those", "three", "throw", "tiger", "tight", "timer",
    "tired", "title", "today", "token", "total", "touch", "tough", "tower",
    "trace", "track", "trade", "train", "trait", "trash", "treat", "trend",
    "trial", "tribe", "trick", "truck", "truly", "trust", "truth", "twice",
    "twist", "ultra", "under", "union", "unity", "until", "upper", "upset",
    "urban", "usage", "usual", "value", "valve", "vault", "verse", "video",
    "visit", "vital", "vivid", "vocal", "voice", "voter", "waste", "watch",
    "water", "weird", "where", "which", "whole", "width", "world", "worry",
    "worse", "worst", "worth", "would", "wound", "write", "wrong", "yield",
    "young", "youth",
]

_WORD_SET: set[str] = set(WORD_LIST)


def _letter_feedback(secret: str, guess: str) -> list[str]:
    """Standard Wordle scoring: G=exact, Y=present-wrong-position, X=absent.

    Greens are marked first, then yellows are counted against the remaining
    (non-green) secret letters so that duplicate letters are scored correctly.
    """
    result = ["X"] * WORD_LENGTH
    remaining: dict[str, int] = {}
    for i in range(WORD_LENGTH):
        if secret[i] == guess[i]:
            result[i] = "G"
        else:
            remaining[secret[i]] = remaining.get(secret[i], 0) + 1
    for i in range(WORD_LENGTH):
        if result[i] == "G":
            continue
        if guess[i] in remaining and remaining[guess[i]] > 0:
            result[i] = "Y"
            remaining[guess[i]] -= 1
    return result


def _build_state(guesses: list[str], feedbacks: list[list[str]]) -> dict:
    return {
        "word_length": WORD_LENGTH,
        "max_guesses": MAX_GUESSES,
        "guesses": list(guesses),
        "feedbacks": [list(fb) for fb in feedbacks],
        "num_guesses": len(guesses),
        "solved": bool(guesses and all(c == "G" for c in feedbacks[-1])),
    }


class Wordle(Game):
    """Closed-vocabulary Wordle. Secret fixed by seed; guesses must be from WORD_LIST."""

    name = "wordle"
    action_space: list[str] = WORD_LIST

    def __init__(self) -> None:
        self._secret: str = ""
        self._guesses: list[str] = []
        self._feedbacks: list[list[str]] = []

    def reset(self, seed: int | None = None) -> Observation:
        self._secret = WORD_LIST[(seed or 0) % len(WORD_LIST)]
        self._guesses = []
        self._feedbacks = []
        return self.current_observation()

    def legal_actions(self, obs: Observation) -> list[str]:
        return [] if obs.terminal else WORD_LIST

    def step(self, action: str) -> StepResult:
        if action not in _WORD_SET:
            raise ValueError(f"'{action}' is not in the word list")
        if self.is_terminal(self.current_observation()):
            raise ValueError("episode is already terminal")
        fb = _letter_feedback(self._secret, action)
        self._guesses.append(action)
        self._feedbacks.append(fb)
        solved = all(c == "G" for c in fb)
        obs = self.current_observation()
        reward = SOLVE_BONUS if solved else STEP_PENALTY
        return StepResult(obs=obs, reward=reward, terminal=obs.terminal, info=obs.info)

    def simulate(self, obs: Observation, action: str) -> Observation:
        """Pure look-ahead using the live secret. Never expose this as a model tool —
        it reveals oracle feedback the model hasn't earned by committing the guess."""
        if action not in _WORD_SET:
            return obs
        guesses = list(obs.state["guesses"]) + [action]
        feedbacks = [list(fb) for fb in obs.state["feedbacks"]] + [
            _letter_feedback(self._secret, action)
        ]
        state = _build_state(guesses, feedbacks)
        solved = all(c == "G" for c in feedbacks[-1])
        done = solved or len(guesses) >= MAX_GUESSES
        score = SOLVE_BONUS if solved else STEP_PENALTY * len(guesses)
        return Observation(
            game=self.name,
            state=state,
            legal_actions=[] if done else WORD_LIST,
            score=score,
            steps=obs.steps + 1,
            terminal=done,
            info={"solved": solved, "num_guesses": len(guesses)},
        )

    def is_terminal(self, obs: Observation) -> bool:
        return obs.terminal

    def render_text(self, obs: Observation) -> str:
        """Show guess history with per-letter feedback."""
        st = obs.state
        if not st["guesses"]:
            return "(no guesses yet)"
        lines = []
        for i, (g, fb) in enumerate(zip(st["guesses"], st["feedbacks"]), 1):
            annotated = " ".join(f"{ch}[{fb[j]}]" for j, ch in enumerate(g))
            lines.append(f"Guess {i}: {annotated}")
        return "\n".join(lines)

    def current_observation(self) -> Observation:
        state = _build_state(self._guesses, self._feedbacks)
        solved = state["solved"]
        done = solved or len(self._guesses) >= MAX_GUESSES
        score = SOLVE_BONUS if solved else STEP_PENALTY * len(self._guesses)
        return Observation(
            game=self.name,
            state=state,
            legal_actions=[] if done else WORD_LIST,
            score=score,
            steps=len(self._guesses),
            terminal=done,
            info={"solved": solved, "num_guesses": len(self._guesses)},
        )
