"""CLI: the Phase-1 experiment — h0 vs h1 vs h2 on the same game, seeds, and model.

Runs every harness condition over identical seeds and writes per-condition traces plus
a side-by-side comparison report (scores + trajectory-quality + leak facts).

Example:
    python -m self_harness_agent.runner.run_experiment --game 2048 \
        --model stub:random --episodes 10 --out-dir workspace/reports/2048_smoke
"""

from __future__ import annotations

import argparse
import json
import os

from .play_episode import run

CONDITIONS = ["h0", "h1", "h2"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", required=True)
    p.add_argument("--model", default="stub:random")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed-base", type=int, default=2000)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--out-dir", default="workspace/reports/exp")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    comparison = {"game": args.game, "model": args.model, "episodes": args.episodes,
                  "conditions": {}}
    for cond in CONDITIONS:
        out_path = os.path.join(args.out_dir, f"{args.game}_{cond}.jsonl")
        _, report = run(args.game, cond, args.model, args.episodes,
                        args.seed_base, args.max_steps, out_path)
        comparison["conditions"][cond] = report

    report_path = os.path.join(args.out_dir, f"{args.game}_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # Compact console summary.
    print(f"\n=== {args.game}: {' vs '.join(CONDITIONS)} ({args.episodes} eps, model={args.model}) ===")
    keys = ["mean_score", "mean_reward", "solve_rate", "mean_invalid_per_episode",
            "eligible_for_rl_rate", "leak_rate", "contaminated_rate"]
    header = f"{'metric':28s}" + "".join(f"{c:>12s}" for c in CONDITIONS)
    print(header)
    for k in keys:
        row = f"{k:28s}"
        for c in CONDITIONS:
            v = comparison["conditions"][c].get(k, float("nan"))
            row += f"{v:12.3f}"
        print(row)
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
