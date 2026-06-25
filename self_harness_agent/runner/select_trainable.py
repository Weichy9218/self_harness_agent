"""CLI: select trainable trajectories from a run directory.

Reads the per-(game, condition) JSONL written by `run_real` / `run_experiment` and
applies the two training filters, keeping facts only — no re-ranking of actions:

  - RL set:  every leak-clean, fully model-authored episode (`eligible_for_rl`). RL can
             consume the reward signal directly, including negative returns, so no
             outcome gate is applied.
  - SFT set: the RL-eligible episodes that also show a positive outcome — `solved`, or
             net `total_reward > 0` (gains outweighed step costs). This is a coarse,
             game-agnostic first cut; downstream SFT still needs reward/quality
             tightening and hint-stripping (reconstructing the no-hint student input),
             which is deliberately NOT done here.

Outputs: `<out_dir>/sft_selected.jsonl` (the selected SFT episodes, with their condition
recorded) and `<out_dir>/selection.json` (per game/condition counts).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

from ..trace_schema import load_jsonl


def _solved(traj: dict) -> bool:
    steps = traj.get("steps", [])
    return bool(steps and steps[-1].get("info", {}).get("solved", False))


def _sft_ok(traj: dict) -> bool:
    """Positive-outcome gate on top of RL eligibility."""
    return _solved(traj) or float(traj.get("total_reward", 0.0)) > 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", required=True, help="run dir with <game>_<cond>.jsonl files")
    p.add_argument("--out-dir", default="", help="defaults to --in-dir")
    args = p.parse_args()
    out_dir = args.out_dir or args.in_dir

    selection = {"in_dir": args.in_dir, "by_file": {}, "totals": {}}
    sft_selected: list[dict] = []
    tot = {"episodes": 0, "rl_eligible": 0, "sft_selected": 0, "leaky": 0, "contaminated": 0}

    for path in sorted(glob.glob(os.path.join(args.in_dir, "*_*.jsonl"))):
        fname = os.path.basename(path)
        trajs = load_jsonl(path)
        n = len(trajs)
        rl = [t for t in trajs if t.get("eligible_for_rl")]
        sft = [t for t in rl if _sft_ok(t)]
        leaky = sum(1 for t in trajs if t.get("leak_hits"))
        contam = sum(1 for t in trajs if t.get("action_source") != "model")
        for t in sft:
            t = dict(t)
            t["_source_file"] = fname
            sft_selected.append(t)
        selection["by_file"][fname] = {
            "game": trajs[0].get("game") if trajs else None,
            "harness_id": trajs[0].get("harness_id") if trajs else None,
            "episodes": n,
            "rl_eligible": len(rl),
            "sft_selected": len(sft),
            "solved": sum(1 for t in trajs if _solved(t)),
            "leaky": leaky,
            "contaminated": contam,
        }
        tot["episodes"] += n
        tot["rl_eligible"] += len(rl)
        tot["sft_selected"] += len(sft)
        tot["leaky"] += leaky
        tot["contaminated"] += contam

    selection["totals"] = tot

    os.makedirs(out_dir, exist_ok=True)
    sft_path = os.path.join(out_dir, "sft_selected.jsonl")
    with open(sft_path, "w", encoding="utf-8") as f:
        for t in sft_selected:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    sel_path = os.path.join(out_dir, "selection.json")
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(selection, f, ensure_ascii=False, indent=2)

    print(f"{'file':28s}{'eps':>6s}{'rl':>6s}{'sft':>6s}{'solved':>8s}{'leak':>6s}{'contam':>8s}")
    for fname, r in selection["by_file"].items():
        print(f"{fname:28s}{r['episodes']:6d}{r['rl_eligible']:6d}{r['sft_selected']:6d}"
              f"{r['solved']:8d}{r['leaky']:6d}{r['contaminated']:8d}")
    print(f"{'TOTAL':28s}{tot['episodes']:6d}{tot['rl_eligible']:6d}{tot['sft_selected']:6d}"
          f"{'':8s}{tot['leaky']:6d}{tot['contaminated']:8d}")
    print(f"\nwrote {sft_path}\nwrote {sel_path}")


if __name__ == "__main__":
    main()
