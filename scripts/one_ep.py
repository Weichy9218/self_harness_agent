import json, os, re, sys
run_dir, seed = sys.argv[1], int(sys.argv[2])
arm = sys.argv[3] if len(sys.argv) > 3 else "h3"
t = next(t for t in (json.loads(l) for l in open(os.path.join(run_dir, f"sokoban_{arm}.jsonl")) if l.strip()) if t["seed"] == seed)
def clip(s, n=300): return re.sub(r"\s+", " ", (s or "")).strip()[:n]
print(f"{arm} seed={seed} solved={t['steps'][-1]['info'].get('solved')} steps={t['num_steps']} reward={t['total_reward']:.2f}")
for s in t["steps"]:
    tag = "TRIG" if s.get("harness_triggered") else "    "
    ch = "chg" if s.get("state_changed") else "NOP"
    print(f"\n[{tag}] step{s['index']:>2d} act={str(s['executed_action']):>5s} {ch} {s.get('trigger_types',[])}")
    if s.get("harness_triggered"):
        print(f"   MIRROR: {clip(s.get('hint_text',''),140)}")
    ans = s["raw_output"].split("</think>")[-1] if "</think>" in s["raw_output"] else s["raw_output"]
    print(f"   MODEL : {clip(ans,240)}")
