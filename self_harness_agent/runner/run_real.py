"""Concurrent driver for the real h0-vs-h1-vs-h2 experiment.

The per-episode loop is synchronous HTTP, so a single stream leaves the GPU idle. This
driver fans out many (game, condition, episode) jobs across a thread pool; the vLLM
server batches the concurrent requests. Each job runs the same `run_episode` as the
tests — concurrency changes only *scheduling*, never the trajectory semantics.

Results are grouped by (game, condition), saved as JSONL, aggregated, and printed as a
compact comparison. Liveness is logged per completed job so a backgrounded run is
observable via its log file.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..agent_loop import run_episode
from ..games import make_game
from ..harness import make_harness
from ..metrics import aggregate
from ..model import ModelClient
from ..trace_schema import Trajectory, save_jsonl

# Per-game step ceilings. A low ceiling caps runaway loops; a quick solve still ends early
# ceiling every episode (mean_steps==30, i.e. truncated not naturally ended) and even
# sokoban's deeper levels want room past the first few moves. A higher ceiling lets an
# episode play out; it only *caps* runaway loops, so a quick win still ends early.
DEFAULT_MAX_STEPS = {"sokoban": 25}
CONDITIONS = ["h1", "h2", "h3", "h3r"]

_print_lock = threading.Lock()
_counter = {"done": 0}


def _run_one(game_name, condition, seed, max_steps, max_tokens, temperature, total):
    model = ModelClient(max_tokens=max_tokens, temperature=temperature)
    game = make_game(game_name)
    harness = make_harness(condition)
    error = None
    traj = None
    for attempt in range(2):  # one retry for a hard failure mid-episode
        try:
            traj = run_episode(game, harness, model, seed=seed, max_steps=max_steps)
            error = None
            break
        except Exception as e:  # noqa: BLE001 - we want to survive a bad episode
            error = f"{type(e).__name__}: {e}"
            game = make_game(game_name)
    with _print_lock:
        _counter["done"] += 1
        n = _counter["done"]
        if traj is not None:
            print(f"[{n}/{total}] {game_name:8s} {condition:3s} seed={seed} "
                  f"steps={traj.num_steps} score={traj.total_score:g} "
                  f"rl={traj.eligible_for_rl} invalid={traj.invalid_action_count} "
                  f"leak={len(traj.leak_hits)}", flush=True)
        else:
            print(f"[{n}/{total}] {game_name:8s} {condition:3s} seed={seed} ERROR {error}",
                  flush=True)
    return (game_name, condition, traj)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", default="sokoban")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma-separated subset of h0,h1,h2,h3 to run")
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed-base", type=int, default=3000)
    p.add_argument("--max-steps", type=int, default=0,
                   help="override per-game step ceiling for ALL games (0 = use per-game DEFAULT_MAX_STEPS)")
    p.add_argument("--out-dir", default="workspace/reports/real")
    args = p.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    jobs = []
    for g in games:
        for c in conditions:
            for i in range(args.episodes):
                jobs.append((g, c, args.seed_base + i))
    total = len(jobs)
    print(f"launching {total} episodes | games={games} conditions={conditions} "
          f"episodes={args.episodes} workers={args.workers} "
          f"max_tokens={args.max_tokens} model={os.environ.get('SHA_MODEL_NAME')}",
          flush=True)

    grouped: dict[tuple, list[Trajectory]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(_run_one, g, c, seed,
                      (args.max_steps or DEFAULT_MAX_STEPS.get(g, 40)),
                      args.max_tokens, args.temperature, total)
            for (g, c, seed) in jobs
        ]
        for fut in as_completed(futs):
            g, c, traj = fut.result()
            if traj is not None:
                grouped.setdefault((g, c), []).append(traj)

    comparison = {"model": os.environ.get("SHA_MODEL_NAME"), "episodes": args.episodes,
                  "max_tokens": args.max_tokens, "temperature": args.temperature,
                  "games": {}}
    for g in games:
        comparison["games"][g] = {}
        for c in conditions:
            trajs = grouped.get((g, c), [])
            if not trajs:
                continue
            save_jsonl(trajs, os.path.join(args.out_dir, f"{g}_{c}.jsonl"))
            comparison["games"][g][c] = aggregate(trajs, game=g)

    with open(os.path.join(args.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # Compact console table. The contingent-assist facts make H3's "help only when needed"
    # visible next to reward, and the runaway rate tracks token-blowup failures.
    metrics_keys = ["n_episodes", "mean_score", "mean_reward", "solve_rate",
                    "mean_invalid_per_episode", "eligible_for_rl_rate", "leak_rate",
                    "contaminated_rate", "intervention_rate", "hint_char_ratio",
                    "raw_output_explosion_rate", "no_progress_step_rate",
                    "action_substitution_rate", "mean_raw_output_chars"]
    print(f"\n============ REAL {' vs '.join(conditions)} ============", flush=True)
    for g in games:
        print(f"\n--- {g} ---")
        print(f"{'metric':26s}" + "".join(f"{c:>12s}" for c in conditions))
        for k in metrics_keys:
            row = f"{k:26s}"
            for c in conditions:
                v = comparison["games"].get(g, {}).get(c, {}).get(k, float("nan"))
                row += f"{v:12.3f}" if isinstance(v, (int, float)) else f"{str(v):>12s}"
            print(row)
    print(f"\nwrote {os.path.join(args.out_dir, 'comparison.json')}", flush=True)


if __name__ == "__main__":
    main()
