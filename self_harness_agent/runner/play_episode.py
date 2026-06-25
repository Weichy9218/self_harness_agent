"""CLI: play N episodes of one (game, harness, model) and dump leak-audited traces.

Examples:
    # offline smoke with the deterministic stub (no API):
    python -m self_harness_agent.runner.play_episode --game 2048 --harness h0plus \
        --model stub:random --episodes 3 --out workspace/traces/smoke.jsonl

    # real Qwen via local vLLM (set SHA_MODEL_* env first):
    python -m self_harness_agent.runner.play_episode --game 2048 --harness raw \
        --model "$SHA_MODEL_NAME" --episodes 50
"""

from __future__ import annotations

import argparse
import json
import os

from ..agent_loop import run_episode
from ..games import make_game
from ..harness import make_harness
from ..metrics import aggregate
from ..model import RandomStubModel, StubModel
from ..trace_schema import save_jsonl


def build_model(spec: str):
    if spec in ("stub", "stub:first"):
        return StubModel()
    if spec in ("stub:random", "random"):
        return RandomStubModel(seed=0)
    # Anything else is treated as a real served model name.
    from ..model import ModelClient

    return ModelClient(model=spec)


def run(game_name, harness_id, model_spec, episodes, seed_base, max_steps, out_path):
    trajectories = []
    for i in range(episodes):
        game = make_game(game_name)
        harness = make_harness(harness_id)
        model = build_model(model_spec)
        traj = run_episode(game, harness, model, seed=seed_base + i, max_steps=max_steps)
        trajectories.append(traj)
    report = aggregate(trajectories, game=game_name)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        save_jsonl(trajectories, out_path)
        report["traces_path"] = out_path
    return trajectories, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", required=True)
    p.add_argument("--harness", default="h0plus")
    p.add_argument("--model", default="stub:random",
                   help="stub:first | stub:random | <served model name>")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--out", default="")
    args = p.parse_args()

    _, report = run(args.game, args.harness, args.model, args.episodes,
                    args.seed_base, args.max_steps, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
