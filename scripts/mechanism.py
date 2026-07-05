"""Interpret the mechanism on a chosen level: contrast an h1 failure (loops to cap) with an
h3 success where the mirror fired. Prints the per-step action/state-changed timeline plus, for
h3, the mirror text and the model's own awareness snippet on trigger steps."""
import json, os, re, sys

run_dir = sys.argv[1]
level = int(sys.argv[2]) if len(sys.argv) > 2 else 1


def load(c):
    p = os.path.join(run_dir, f"sokoban_{c}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def lvl(t):
    # 6 levels (seed % len(LEVELS)); prefer the level the env now records in step.info.
    st = t.get("steps", [])
    lv = st[0].get("info", {}).get("level") if st else None
    return lv if lv is not None else t.get("seed", 0) % 6


def solved(t):
    return bool(t["steps"] and t["steps"][-1]["info"].get("solved"))


def clip(s, n=200):
    return re.sub(r"\s+", " ", (s or "")).strip()[:n]


def timeline(t):
    return " ".join(
        f"{s['executed_action'][:1] if s['executed_action'] else 'X'}{'.' if s.get('state_changed') else 'x'}"
        for s in t["steps"]
    )


# h1 failure on this level
h1_fail = [t for t in load("h1") if lvl(t) == level and not solved(t)]
h3_win = [t for t in load("h3") if lvl(t) == level and solved(t)]

print(f"=== level {level}: h1 FAILURE (action+changed timeline; '.'=changed 'x'=no-op) ===")
if h1_fail:
    t = h1_fail[0]
    print(f"seed={t['seed']} steps={t['num_steps']} reward={t['total_reward']:.2f} solved=False")
    print(" ", timeline(t))
    # count distinct states visited => cycling?
    hashes = [s.get("state_hash") for s in t["steps"]]
    print(f"  distinct states: {len(set(hashes))}/{len(hashes)}  (low = looping)")

print(f"\n=== level {level}: h3 SUCCESS (where the mirror fired) ===")
if h3_win:
    t = h3_win[0]
    print(f"seed={t['seed']} steps={t['num_steps']} reward={t['total_reward']:.2f} solved=True")
    print(" ", timeline(t))
    for s in t["steps"]:
        if s.get("harness_triggered"):
            ans = s["raw_output"].split("</think>")[-1] if "</think>" in s["raw_output"] else s["raw_output"]
            print(f"\n  step{s['index']} trig={s['trigger_types']} act={s['executed_action']} changed={s.get('state_changed')}")
            print(f"    MIRROR: {clip(s.get('hint_text',''),120)}")
            print(f"    MODEL : {clip(ans, 260)}")
else:
    print("  (no h3 success on this level)")
