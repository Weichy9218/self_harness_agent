# self_harness_agent

A **no-leak, step-level self-harness agent** and a clean substrate for the eventual
co-evolution of **harness** (edited by a stronger "meta-harness" model) and **model**
(improved by SFT then RL on harness-lifted trajectories).

Phase 1 (this code) deliberately does **no training**. It delivers:

- three from-scratch games with a unified, non-substitutive interface (2048, Sokoban, Tetris),
- two swappable harnesses — `raw` (no scaffold) and `h0plus` (simple, non-substitutive scaffold),
- a step-level agent loop where **every executed action is the model's own output**,
- leak-audited, JSON trajectories tagged with RL/SFT eligibility,
- the `raw` vs `h0plus` comparison experiment.

## The one rule everything serves: non-substitution

> The harness may **guide, expose, parse, and log**. It must **not choose the final
> action** for the model. Every executed action comes from the model's output.

Consequences baked into the code:

- Harnesses inject rules / state summaries / the legal-action set / output-format
  instructions — never a recommended/best move, planner, oracle, or ranked move list.
  `leak_audit` scans the injected text and fails the episode if any appears.
- If the model can't produce a legal action within a small re-prompt budget, the
  **episode ends** — the loop never substitutes a legal/default/random action.
- Each trajectory records, per step, *who authored the executed action*
  (`model` / `parse_repair` / `invalid`), and `leak_audit` sets
  `eligible_for_rl` / `eligible_for_sft` accordingly.

## Layout

```
self_harness_agent/
  games/    api.py 2048 sokoban tetris registry   # no solver / BFS / oracle
  harness/  base.py no_harness(raw) h0plus registry
  model/    client.py (OpenAI-compatible vLLM/apihy)  stub.py (tests, no API)
  agent_loop.py        # step-level rollout
  trace_schema.py      # trajectory + eligibility fields
  leak_audit.py        # banned-marker scan + action provenance
  metrics.py           # mean/median score, solve rate, invalid count, failures
  runner/   play_episode.py  run_experiment.py
workspace/  traces/  reports/
tests/
```

## Quickstart

```bash
pip install -e ".[test]"
pytest -q                       # all offline (stub models, no API)

# offline smoke of the raw-vs-H0+ experiment
python -m self_harness_agent.runner.run_experiment --game 2048 \
    --model stub:random --episodes 10 --out-dir workspace/reports/2048_smoke
```

## Running with real Qwen3.5-9B (local vLLM, OpenAI-compatible)

```bash
export SHA_MODEL_NAME="<served-model-name>"          # e.g. from vLLM --served-model-name
export SHA_MODEL_BASE_URL="http://localhost:18887/v1"
export SHA_MODEL_API_KEY="EMPTY"                     # any non-empty string for keyless vLLM

python -m self_harness_agent.runner.run_experiment --game 2048 \
    --model "$SHA_MODEL_NAME" --episodes 50 --out-dir workspace/reports/2048_qwen
```

Trajectories with `eligible_for_rl=true` are on-policy and clean (usable for RL as-is).
SFT candidates are the clean trajectories after downstream reward/quality filtering and
hint-stripping (reconstructing the no-hint student input) — not done here.
