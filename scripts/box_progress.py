"""Does any harness induce actual TASK progress (a BOX moving), vs just the player shuffling?
state_hash/state_changed flip whenever the player moves; real sokoban progress = a box moves.
Also: post-trigger box-move rate — when the mirror fires, does a box move next?"""
import json, os, sys
run_dir = sys.argv[1]
conds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["h1", "h2", "h3", "h3r"]


def load(c):
    p = os.path.join(run_dir, f"sokoban_{c}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def boxes_at(step):
    st = step.get("obs_state") or {}
    b = st.get("boxes")
    return tuple(map(tuple, b)) if b else None


print(f"{'arm':6s}{'steps':>7s}{'boxMove%':>9s}{'playerOnly%':>12s}{'postTrig_boxMove%':>18s}")
for c in conds:
    eps = load(c)
    tot = box_moves = player_only = 0
    trig = trig_boxmove = 0
    for t in eps:
        steps = t["steps"]
        for i, s in enumerate(steps):
            if s.get("executed_action") is None:
                continue
            tot += 1
            cur = boxes_at(s)
            nxt = boxes_at(steps[i + 1]) if i + 1 < len(steps) else None
            # last-step box move: infer from solved (box reached target) — approx: skip if no next
            moved = (nxt is not None and cur is not None and nxt != cur)
            if moved:
                box_moves += 1
            elif s.get("state_changed"):
                player_only += 1
            if s.get("harness_triggered"):
                trig += 1
                if moved:
                    trig_boxmove += 1
    def r(a, b): return f"{(a/b*100 if b else 0):.1f}"
    print(f"{c:6s}{tot:>7d}{r(box_moves,tot):>9s}{r(player_only,tot):>12s}"
          f"{(r(trig_boxmove,trig) if trig else '-'):>18s}")
