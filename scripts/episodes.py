"""Per-episode table for one level: does h3's advantage come from mirror-fired recoveries?
Columns: seed, solved, #triggers, distinct/steps (looping), reward."""
import json, os, sys
run_dir = sys.argv[1]; level = int(sys.argv[2]) if len(sys.argv) > 2 else 1

def load(c):
    p = os.path.join(run_dir, f"sokoban_{c}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

def level_of(t):
    # 6 levels (seed % len(LEVELS)); prefer the level the env now records in step.info.
    st = t.get("steps", [])
    lv = st[0].get("info", {}).get("level") if st else None
    return lv if lv is not None else t.get("seed", 0) % 6

for c in ["h1", "h3", "h3r"]:
    eps = [t for t in load(c) if level_of(t) == level]
    print(f"\n== {c}  level {level} ==")
    print(f"{'seed':>6s}{'solved':>7s}{'trig':>5s}{'distinct/steps':>15s}{'reward':>8s}")
    for t in sorted(eps, key=lambda x: x["seed"]):
        sv = t["steps"][-1]["info"].get("solved") if t["steps"] else False
        trig = sum(1 for s in t["steps"] if s.get("harness_triggered"))
        hs = [s.get("state_hash") for s in t["steps"]]
        print(f"{t['seed']:>6d}{str(sv):>7s}{trig:>5d}{f'{len(set(hs))}/{len(hs)}':>15s}{t['total_reward']:>8.2f}")
    n = len(eps); solved = sum(1 for t in eps if t["steps"] and t["steps"][-1]["info"].get("solved"))
    solved_trig = sum(1 for t in eps if t["steps"] and t["steps"][-1]["info"].get("solved")
                      and any(s.get("harness_triggered") for s in t["steps"]))
    print(f"  solved {solved}/{n}; of which mirror-fired: {solved_trig}")
