"""H1_Wordle — the facts-only baseline harness for Wordle (π₀ reference).

Exposes: game rules, full guess history with per-letter feedback, remaining attempt
budget, and the fact that guesses must come from the closed standard Wordle vocabulary.
The full list is NOT reproduced: dumping all ~380 words made the reasoning model enumerate
candidates inside its <think> block and exhaust its token budget before emitting an action,
so most guesses ended up salvaged from prose (parse_repair) rather than model-authored.

No mirror: no self-reflection, no recommended guess, no solver output. This is the
reference harness against which H3_Wordle (metacognitive mirror) will be compared.

Metacognitive failure signal (for H3 to target):
  - Model guesses a word containing a letter already marked gray (X) → not using feedback.
  - Model repeats a guess already made → pure waste of a turn.
  - Model ignores green positions (guesses a word that contradicts a known green letter).
These are primitive-B failures (monitoring: current action violates known constraints).
"""

from __future__ import annotations

from ..games.api import Game, Observation
from ..games.wordle import MAX_GUESSES, WORD_LENGTH
from .base import AssistDecision, Harness

_FEEDBACK_LEGEND = (
    "G=green (letter is correct AND in the right position), "
    "Y=yellow (letter is in the word but in the wrong position), "
    "X=gray (letter is NOT in the word)"
)

_WORDLE_RULES = (
    f"Guess the secret {WORD_LENGTH}-letter word. You have {MAX_GUESSES} attempts. "
    f"After each guess you get per-letter feedback: {_FEEDBACK_LEGEND}. "
    f"Use accumulated feedback to narrow down the secret word."
)


def _history_text(obs: Observation) -> str:
    st = obs.state
    if not st["guesses"]:
        return "(no guesses yet)"
    lines = []
    for i, (g, fb) in enumerate(zip(st["guesses"], st["feedbacks"]), 1):
        annotated = " ".join(f"{ch}[{fb[j]}]" for j, ch in enumerate(g))
        lines.append(f"  Guess {i}: {annotated}")
    return "\n".join(lines)


def _known_constraints(obs: Observation) -> str:
    """Summarise confirmed knowledge from feedback so far (facts only, no hint)."""
    st = obs.state
    if not st["guesses"]:
        return "(none yet — make your first guess)"
    absent: set[str] = set()
    present: set[str] = set()
    green: dict[int, str] = {}
    for guess, fb in zip(st["guesses"], st["feedbacks"]):
        for i, (ch, mark) in enumerate(zip(guess, fb)):
            if mark == "G":
                green[i] = ch
                present.add(ch)
            elif mark == "Y":
                present.add(ch)
            elif mark == "X":
                absent.add(ch)
    absent -= present  # a letter can be absent in one slot but present elsewhere
    parts = []
    if green:
        gstr = ", ".join(f"position {i+1}={ch}" for i, ch in sorted(green.items()))
        parts.append(f"confirmed positions: {gstr}")
    if present - set(green.values()):
        parts.append(f"letters in word (wrong position so far): {', '.join(sorted(present - set(green.values())))}")
    if absent:
        parts.append(f"letters NOT in word: {', '.join(sorted(absent))}")
    return "; ".join(parts) if parts else "(none yet)"


class H1Wordle(Harness):
    harness_id = "wh1"
    exposes_legal_actions = True

    def build_messages(
        self,
        game: Game,
        obs: Observation,
        history: list[dict],
        assist: AssistDecision | None = None,
    ) -> list[dict]:
        st = obs.state
        used = st["num_guesses"]
        remaining = MAX_GUESSES - used

        system = (
            "You are an agent playing Wordle. Choose your own guesses based on the feedback "
            "— the harness gives you facts only, not hints.\n"
            f"Rules: {_WORDLE_RULES}\n"
            "Reason briefly about what the feedback tells you, then end with the exact line:\n"
            "Action: <word>"
        )

        user = (
            f"Guess history:\n{_history_text(obs)}\n\n"
            f"Known constraints: {_known_constraints(obs)}\n"
            f"Attempts used: {used} / {MAX_GUESSES}  (remaining: {remaining})\n"
            "Currently legal actions: any word from the standard closed Wordle "
            "vocabulary (common 5-letter English words); the list is not reproduced "
            "here.\n\n"
            "Play efficiently: do NOT enumerate the vocabulary. Reason by association "
            "and candidate generation, filtering your candidates against the known "
            "constraints above, then commit ONE valid 5-letter word from that "
            "vocabulary. End with the exact line `Action: <word>`."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
