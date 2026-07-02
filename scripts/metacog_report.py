"""Metacognition metrics — the read-off for "is the awareness the model's OWN, and does it
help?" Standalone analyzer over leak-audited JSONL traces (does not touch the runner).

Why these five, and how they map onto content- vs trigger-internalization (docs/metax_design):

  AER  Awareness Elicitation Rate. Among steps where the harness fired a mirror, the
       fraction where the model's OWN output contains a self-awareness statement. This is
       the *content-internalization prerequisite*: when reminded, can the model actually
       produce the awareness in its own tokens? (High is good.)

  STR  Self-Trigger Rate. Among failure steps (an executed no-op) where the harness did
       NOT fire, the fraction where the model self-noticed anyway. This is the
       *trigger-internalization baseline*: without the mirror, does the model know it is
       time to reflect? Pre-training this is expected LOW; S2 must raise it. (This is the
       number `drop-harness solve-rate` alone cannot show.)

  CR   Copy/Echo Rate. Among mirror-fired steps whose output shows awareness, the fraction
       whose awareness is essentially a verbatim echo of the injected mirror text (a 6-word
       shingle of the hint reappears in the output). LOW is good: the awareness must be the
       model's own tokens, not a parrot of the harness (docs §1.1 principle 3). A high CR
       means the "awareness" is off-policy harness echo and will not internalize.

  SCR  Successful Correction Rate. Among mirror-fired steps, the fraction where the model's
       executed action actually changed the board (broke the no-op / loop). Does the mirror
       translate into behavioral recovery? (High is good.)

  leak_score  Fraction of episodes with any harness leak (== metrics.leak_rate). LOW is good;
       the non-substitution guarantee.

NOTE (honest limitation): awareness detection here is a LEXICAL PROXY (regex cues), a
placeholder for the future LLM-judge AwarenessAuditor. It over/under-counts; treat AER/STR/CR
as directional, and always read them next to the hard behavioral numbers (SCR, solve_rate).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

# Lexical cues that a metacognitive self-assessment is present in the model's own text:
# awareness of being stuck / ineffective / wrong, or an explicit decision to change tack.
_AWARENESS = re.compile(
    r"\b("
    r"stuck|no progress|not (?:changing|working)|did ?n[o']?t change|no (?:effect|change)|"
    r"same (?:state|position|board|spot|place)|repeat(?:ing|ed)?|going in circles|in a loop|"
    r"ineffective|was ?n[o']?t effective|does ?n[o']?t work|"
    r"mistake|wrong (?:move|approach|direction|way)|"
    r"instead|different (?:approach|move|route|strategy|direction)|reconsider|rethink|"
    r"change (?:my|the) (?:plan|approach|strategy|move)|try (?:another|a different)|"
    r"blocked|not helping|no longer"
    r")\b",
    re.IGNORECASE,
)

_WORD = re.compile(r"[a-z0-9]+")


def _has_awareness(text: str) -> bool:
    return bool(_AWARENESS.search(text or ""))


def _shingles(text: str, k: int = 6) -> set:
    words = _WORD.findall((text or "").lower())
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _is_echo(hint: str, output: str) -> bool:
    """True if a 6-word shingle of the injected hint reappears verbatim in the model output
    (the model parroted the mirror rather than authoring its own awareness)."""
    h = _shingles(hint, 6)
    if not h:
        return False
    o = _shingles(output, 6)
    return bool(h & o)


def _steps(traj: dict) -> list[dict]:
    return traj.get("steps", [])


def _solved(traj: dict) -> bool:
    s = _steps(traj)
    return bool(s and s[-1].get("info", {}).get("solved", False))


def metacog(trajs: list[dict]) -> dict:
    n = len(trajs)
    # accumulators
    fired = aware_on_fired = echo_on_fired = recovered_on_fired = 0
    untriggered_fail = self_noticed = 0
    total_steps = 0
    leak_eps = 0
    solved = 0
    rewards = []
    steps_counts = []

    for t in trajs:
        rewards.append(float(t.get("total_reward", 0.0)))
        steps_counts.append(int(t.get("num_steps", 0)))
        if t.get("leak_hits"):
            leak_eps += 1
        if _solved(t):
            solved += 1
        for s in _steps(t):
            total_steps += 1
            raw = s.get("raw_output", "") or ""
            triggered = bool(s.get("harness_triggered"))
            state_changed = s.get("state_changed")
            if triggered:
                fired += 1
                if _has_awareness(raw):
                    aware_on_fired += 1
                    if _is_echo(s.get("hint_text", ""), raw):
                        echo_on_fired += 1
                if state_changed is True:
                    recovered_on_fired += 1
            else:
                # failure step with no mirror = the self-trigger opportunity
                if state_changed is False:
                    untriggered_fail += 1
                    if _has_awareness(raw):
                        self_noticed += 1

    def rate(a, b):
        return (a / b) if b else 0.0

    return {
        "n_episodes": n,
        "solve_rate": rate(solved, n),
        "mean_reward": rate(sum(rewards), n),
        "mean_steps": rate(sum(steps_counts), n),
        "intervention_rate": rate(fired, total_steps),
        "AER_awareness_elicitation": rate(aware_on_fired, fired),
        "STR_self_trigger": rate(self_noticed, untriggered_fail),
        "CR_copy_echo": rate(echo_on_fired, aware_on_fired),
        "SCR_successful_correction": rate(recovered_on_fired, fired),
        "leak_score": rate(leak_eps, n),
        "_counts": {
            "total_steps": total_steps, "fired": fired,
            "aware_on_fired": aware_on_fired, "untriggered_fail": untriggered_fail,
            "self_noticed": self_noticed, "recovered_on_fired": recovered_on_fired,
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="run dir with <game>_<cond>.jsonl traces")
    p.add_argument("--games", default="", help="comma list; default = infer from files")
    p.add_argument("--conditions", default="h1,h3,h3r")
    args = p.parse_args()

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    files = glob.glob(os.path.join(args.dir, "*.jsonl"))
    games = [g.strip() for g in args.games.split(",") if g.strip()]
    if not games:
        games = sorted({os.path.basename(f).split("_")[0] for f in files})

    keys = ["n_episodes", "solve_rate", "mean_reward", "mean_steps", "intervention_rate",
            "AER_awareness_elicitation", "STR_self_trigger", "CR_copy_echo",
            "SCR_successful_correction", "leak_score"]
    out = {}
    for g in games:
        print(f"\n=== {g} ===")
        print(f"{'metric':30s}" + "".join(f"{c:>10s}" for c in conds))
        col = {}
        for c in conds:
            path = os.path.join(args.dir, f"{g}_{c}.jsonl")
            if not os.path.exists(path):
                col[c] = {}
                continue
            trajs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            col[c] = metacog(trajs)
        for k in keys:
            row = f"{k:30s}"
            for c in conds:
                v = col[c].get(k, float("nan"))
                row += f"{v:10.3f}" if isinstance(v, (int, float)) else f"{'-':>10s}"
            print(row)
        out[g] = col

    with open(os.path.join(args.dir, "metacog.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.join(args.dir, 'metacog.json')}")


if __name__ == "__main__":
    main()
