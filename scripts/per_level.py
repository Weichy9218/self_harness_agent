"""Per-level breakdown of a run dir: solve/reward/steps by sokoban level, per harness arm.
Used to judge difficulty (is a level a ceiling/floor?) and where harnesses differ."""
import glob, json, os, sys, statistics

run_dir = sys.argv[1]
conds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["h1", "h2", "h3", "h3r"]


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def level_of(t):
    st = t.get("steps", [])
    if st and isinstance(st[0].get("info"), dict) and st[0]["info"].get("level") is not None:
        return st[0]["info"]["level"]
    return t.get("seed", 0) % 6  # 6 levels (seed % len(LEVELS))


def solved(t):
    st = t.get("steps", [])
    return bool(st and st[-1].get("info", {}).get("solved"))


def mean(xs):
    return statistics.mean(xs) if xs else float("nan")


data = {}
for c in conds:
    p = os.path.join(run_dir, f"sokoban_{c}.jsonl")
    if os.path.exists(p):
        data[c] = load(p)

levels = sorted({level_of(t) for c in data for t in data[c]})
print(f"\n#### per-level solve_rate | mean_reward | mean_steps  (dir={run_dir}) ####")
for lvl in levels:
    print(f"\n-- level {lvl} --")
    print(f"{'arm':6s}{'n':>4s}{'solve':>8s}{'reward':>9s}{'steps':>8s}{'interv':>8s}")
    for c in conds:
        ts = [t for t in data.get(c, []) if level_of(t) == lvl]
        if not ts:
            continue
        n = len(ts)
        sr = mean([1.0 if solved(t) else 0.0 for t in ts])
        rw = mean([t.get("total_reward", 0.0) for t in ts])
        stp = mean([t.get("num_steps", 0) for t in ts])
        iv = mean([sum(1 for s in t["steps"] if s.get("harness_triggered")) / max(1, len(t["steps"])) for t in ts])
        print(f"{c:6s}{n:>4d}{sr:>8.2f}{rw:>9.2f}{stp:>8.1f}{iv:>8.2f}")

print(f"\n#### overall (all levels) ####")
print(f"{'arm':6s}{'n':>4s}{'solve':>8s}{'reward':>9s}{'steps':>8s}")
for c in conds:
    ts = data.get(c, [])
    if not ts:
        continue
    print(f"{c:6s}{len(ts):>4d}{mean([1.0 if solved(t) else 0.0 for t in ts]):>8.2f}"
          f"{mean([t.get('total_reward',0.0) for t in ts]):>9.2f}"
          f"{mean([t.get('num_steps',0) for t in ts]):>8.1f}")
