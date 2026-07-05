"""Concurrent driver for the real h1-vs-h3-vs-h3r experiment.

The per-episode loop is synchronous HTTP, so a single stream leaves the GPU idle. This
driver fans out many (game, condition, episode) jobs across a thread pool; the vLLM
server batches the concurrent requests. Each job runs the same `run_episode` as the
tests -- concurrency changes only *scheduling*, never the trajectory semantics.

Durability (tool-loop rerun): every episode is streamed to disk the moment it completes,
so a crash or manual stop keeps all finished trajectories instead of losing the whole
in-memory batch (the failure mode that wiped iter6/iter7 partials).

  <out-dir>/run_meta.json        code version + config, before the first episode.
  <out-dir>/<game>_<cond>.jsonl  one Trajectory dict per line (unchanged schema; the
                                 surface select_trainable / aggregate consume). Streamed.
  <out-dir>/progress.jsonl       one tail-able summary per episode.
  <out-dir>/errors.jsonl         episodes that raised (no valid Trajectory), kept OUT of
                                 the per-condition files so those stay schema-valid.
  <out-dir>/comparison.json      aggregate table, at the end.

The as_completed loop runs in the main thread -- it is the single writer, so appends need
no lock. Worker threads never touch the files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..agent_loop import LoopConfig, run_episode
from ..games import make_game
from ..games.sokoban import LEVELS as _SOKOBAN_LEVELS
from ..harness import make_harness
from ..metrics import aggregate
from ..model import ModelClient
from ..trace_schema import Trajectory

DEFAULT_MAX_STEPS = {"sokoban": 25}
CONDITIONS = ["h1", "h2", "h3", "h3r"]

_print_lock = threading.Lock()
_counter = {"done": 0}

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_TRACKED_FILES = [
    "self_harness_agent/agent_loop.py",
    "self_harness_agent/runner/run_real.py",
    "self_harness_agent/harness/base.py",
    "self_harness_agent/harness/h1.py",
    "self_harness_agent/harness/h3.py",
    "self_harness_agent/harness/h3r.py",
    "self_harness_agent/games/sokoban.py",
    "self_harness_agent/trace_schema.py",
]


def _git(cmd):
    try:
        return subprocess.check_output(["git", *cmd], cwd=_REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception as e:  # noqa: BLE001
        return f"<git error: {e}>"


def _level_id(game, seed):
    if game == "sokoban":
        return f"L{seed % len(_SOKOBAN_LEVELS)}"
    return ""


def _final_status(traj):
    if traj.terminal:
        return "solved"
    return traj.failure_reason or "unfinished"


def _run_one(game_name, condition, seed, max_steps, max_tokens, temperature, total, seeded=True, base_url=None, cfg=None, timeout=300.0):
    model = ModelClient(base_url=base_url, max_tokens=max_tokens, temperature=temperature,
                        seed=(seed if seeded else None), timeout=timeout)
    game = make_game(game_name)
    harness = make_harness(condition)
    error = None
    traj = None
    for _ in range(2):  # one retry for a hard failure mid-episode
        try:
            traj = run_episode(game, harness, model, seed=seed, max_steps=max_steps, cfg=cfg)
            error = None
            break
        except Exception as e:  # noqa: BLE001 - survive a bad episode
            error = f"{type(e).__name__}: {e}"
            game = make_game(game_name)
    with _print_lock:
        _counter["done"] += 1
        n = _counter["done"]
        if traj is not None:
            print(f"[{n}/{total}] {game_name:8s} {condition:3s} seed={seed} "
                  f"lvl={_level_id(game_name, seed)} steps={traj.num_steps} "
                  f"score={traj.total_score:g} solved={traj.terminal} "
                  f"rl={traj.eligible_for_rl} invalid={traj.invalid_action_count} "
                  f"leak={len(traj.leak_hits)}", flush=True)
        else:
            print(f"[{n}/{total}] {game_name:8s} {condition:3s} seed={seed} ERROR {error}",
                  flush=True)
    return (game_name, condition, seed, traj, error)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", default="sokoban")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma-separated subset of h1,h2,h3,h3r to run")
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="completion budget (think+action share it). 8192 keeps L4/L5 reasoning "
                        "from truncating mid-<think>; raise to 12288 if closure still <~95%.")
    p.add_argument("--keep-recent-turns", type=int, default=8,
                   help="LoopConfig: keep at most this many recent turns of context (think is "
                        "stripped from carried turns, so history stays compact).")
    p.add_argument("--max-reprompts", type=int, default=2,
                   help="LoopConfig: format-only re-prompts after an unparseable/illegal action.")
    p.add_argument("--timeout", type=float, default=300.0,
                   help="per-request HTTP timeout (s). 8192-token L5 generations under high "
                        "concurrency exceed the old 120s default; raise + lower --workers to avoid timeouts.")
    p.add_argument("--no-strip-think", action="store_true",
                   help="keep full <think> in carried context (debug; default strips it).")
    p.add_argument("--no-carry-notes", action="store_true",
                   help="disable model <notes> carry-forward (debug; default on).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed-base", type=int, default=3000)
    p.add_argument("--max-steps", type=int, default=0,
                   help="override per-game step ceiling for ALL games (0 = per-game DEFAULT_MAX_STEPS)")
    p.add_argument("--out-dir", default="workspace/reports/real")
    p.add_argument("--run-id", default="", help="defaults to basename of --out-dir")
    p.add_argument("--fsync", action="store_true", help="fsync each streamed line (durable but slower)")
    p.add_argument("--base-urls", default="",
                   help="comma-separated vLLM endpoints; jobs round-robin across them to use ALL GPUs in one run (default: SHA_MODEL_BASE_URL)")
    p.add_argument("--no-seeded-sampling", action="store_true",
                   help="disable per-episode vLLM sampling seed (default on: seed=episode seed pairs the arms on one base rollout)")
    args = p.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    run_id = args.run_id or os.path.basename(os.path.normpath(args.out_dir))
    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()] or [os.environ.get("SHA_MODEL_BASE_URL", "")]

    commit = _git(["rev-parse", "--short", "HEAD"])
    dirty = bool(_git(["status", "--short"]))
    agent_loop_version = f"{commit}{'+dirty' if dirty else ''}"

    cfg = LoopConfig(
        keep_recent_turns=args.keep_recent_turns,
        max_reprompts=args.max_reprompts,
        strip_think=not args.no_strip_think,
        carry_notes=not args.no_carry_notes,
    )

    jobs = []
    for g in games:
        for c in conditions:
            for i in range(args.episodes):
                jobs.append((g, c, args.seed_base + i))
    total = len(jobs)

    meta = {
        "run_id": run_id,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "agent_loop_version": agent_loop_version,
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": dirty,
        "git_status_short": _git(["status", "--short"]),
        "git_diff_stat": _git(["diff", "--stat", "--", *_TRACKED_FILES]),
        "command": " ".join(sys.argv),
        "model": os.environ.get("SHA_MODEL_NAME"),
        "base_url": os.environ.get("SHA_MODEL_BASE_URL"),
        "base_urls": base_urls,
        "games": games,
        "conditions": conditions,
        "episodes": args.episodes,
        "seed_base": args.seed_base,
        "max_steps_arg": args.max_steps,
        "effective_max_steps": {g: (args.max_steps or DEFAULT_MAX_STEPS.get(g, 40)) for g in games},
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "workers": args.workers,
        "timeout": args.timeout,
        "seeded_sampling": not args.no_seeded_sampling,
        "loop_config": {
            "keep_recent_turns": cfg.keep_recent_turns,
            "ctx_char_budget": cfg.ctx_char_budget,
            "max_reprompts": cfg.max_reprompts,
            "strip_think": cfg.strip_think,
            "carry_notes": cfg.carry_notes,
        },
        "total_episodes": total,
        "file_mtimes": {
            f: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(os.path.join(_REPO, f))))
            for f in _TRACKED_FILES if os.path.exists(os.path.join(_REPO, f))
        },
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"launching {total} episodes | run_id={run_id} version={agent_loop_version} "
          f"games={games} conditions={conditions} episodes={args.episodes} "
          f"workers={args.workers} max_tokens={args.max_tokens} "
          f"model={os.environ.get('SHA_MODEL_NAME')}", flush=True)

    raw_files = {(g, c): open(os.path.join(args.out_dir, f"{g}_{c}.jsonl"), "w", encoding="utf-8")
                 for g in games for c in conditions}
    progress_f = open(os.path.join(args.out_dir, "progress.jsonl"), "w", encoding="utf-8")
    errors_f = open(os.path.join(args.out_dir, "errors.jsonl"), "w", encoding="utf-8")

    def _flush(fh):
        fh.flush()
        if args.fsync:
            os.fsync(fh.fileno())

    grouped = {}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(_run_one, g, c, seed,
                          (args.max_steps or DEFAULT_MAX_STEPS.get(g, 40)),
                          args.max_tokens, args.temperature, total, not args.no_seeded_sampling,
                      base_urls[i % len(base_urls)], cfg, args.timeout)
                for i, (g, c, seed) in enumerate(jobs)
            ]
            for fut in as_completed(futs):
                g, c, seed, traj, error = fut.result()
                path = f"{g}_{c}.jsonl"
                if traj is not None:
                    raw_files[(g, c)].write(traj.to_json() + "\n")
                    _flush(raw_files[(g, c)])
                    grouped.setdefault((g, c), []).append(traj)
                    summary = {
                        "t": time.strftime("%H:%M:%S"), "run_id": run_id, "game": g,
                        "variant": c, "level_id": _level_id(g, seed), "seed": seed,
                        "solved": traj.terminal, "score": round(traj.total_score, 3),
                        "steps": traj.num_steps, "final_status": _final_status(traj),
                        "leak": len(traj.leak_hits), "error": None, "path": path,
                    }
                else:
                    rec = {"t": time.strftime("%H:%M:%S"), "run_id": run_id, "game": g,
                           "variant": c, "level_id": _level_id(g, seed), "seed": seed,
                           "error": error}
                    errors_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    _flush(errors_f)
                    summary = {**rec, "solved": None, "score": None, "steps": None,
                               "final_status": "error", "path": path}
                progress_f.write(json.dumps(summary, ensure_ascii=False) + "\n")
                _flush(progress_f)
    finally:
        for fh in raw_files.values():
            fh.close()
        progress_f.close()
        errors_f.close()

    comparison = {"model": os.environ.get("SHA_MODEL_NAME"), "run_id": run_id,
                  "agent_loop_version": agent_loop_version, "episodes": args.episodes,
                  "max_tokens": args.max_tokens, "temperature": args.temperature, "games": {}}
    for g in games:
        comparison["games"][g] = {}
        for c in conditions:
            trajs = grouped.get((g, c), [])
            if not trajs:
                continue
            comparison["games"][g][c] = aggregate(trajs, game=g)

    with open(os.path.join(args.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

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
