# self_harness_agent

A **no-leak, step-level self-harness agent** and a clean substrate for the eventual
co-evolution of **harness** (edited by a stronger "meta-harness" model) and **model**
(improved by SFT then RL on harness-lifted trajectories).

Phase 1 (this code) deliberately does **no training**. It delivers:

- three from-scratch games with a unified, non-substitutive interface (2048, Sokoban, Tetris),
- three swappable harnesses — `h0` (raw, no scaffold), `h1` (facts + format scaffold,
  the former "H0+"), and `h2` (`h1` plus an output-side reasoning *method*),
- a step-level agent loop where **every executed action is the model's own output**,
- leak-audited, JSON trajectories tagged with RL/SFT eligibility,
- the `h0` vs `h1` vs `h2` comparison experiment.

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

## Why H2 adds a *method*, not facts (on-policy by construction)

The base model fails Sokoban/Tetris not for want of facts — the board is on screen —
but because it does not *deploy* the spatial reasoning the board affords. Injecting
coordinates, direction legends, or column heights would fix the answer while moving the
deciding computation to the **input** side, supplied by the harness. That is off-policy:
the model would learn to trust injected facts, and at training time those facts are
stripped from the student input, so nothing internalises into the weights.

`h2` instead adds **no new facts over `h1`**. It adds a three-step *method* — Read →
Decide → Check — that asks the model to derive the spatial facts itself, weigh the legal
actions, and verify its own choice, all in its **own output tokens**. The lift lives on
the output side, on-policy; the method prompt is exactly what gets stripped at train
time, leaving the model trained on its own derivation. This is the concrete link between
*what the harness contains* and *how the trajectories train*.

## Layout

```
self_harness_agent/
  games/    api.py 2048 sokoban tetris registry   # no solver / BFS / oracle
  harness/  base.py h0(raw) h1(facts scaffold) h2(method scaffold) registry
  model/    client.py (OpenAI-compatible vLLM/apihy)  stub.py (tests, no API)
  agent_loop.py        # step-level rollout
  trace_schema.py      # trajectory + eligibility fields
  leak_audit.py        # banned-marker scan + action provenance
  metrics.py           # mean/median score, solve rate, invalid count, failures
  runner/   play_episode.py  run_experiment.py  run_real.py
workspace/  traces/  reports/
tests/
```

## Quickstart

```bash
pip install -e ".[test]"
pytest -q                       # all offline (stub models, no API)

# offline smoke of the h0-vs-h1-vs-h2 experiment
python -m self_harness_agent.runner.run_experiment --game 2048 \
    --model stub:random --episodes 10 --out-dir workspace/reports/2048_smoke
```

## Running with real Qwen3.5-9B (local vLLM, OpenAI-compatible)

```bash
export SHA_MODEL_NAME="<served-model-name>"          # e.g. from vLLM --served-model-name
export SHA_MODEL_BASE_URL="http://localhost:18890/v1"
export SHA_MODEL_API_KEY="EMPTY"                     # any non-empty string for keyless vLLM

# concurrent driver: all three harnesses x all games, batched against vLLM
python -m self_harness_agent.runner.run_real --episodes 15 \
    --out-dir workspace/reports/real_run
```

Trajectories with `eligible_for_rl=true` are on-policy and clean (usable for RL as-is).
SFT candidates are the clean trajectories after downstream reward/quality filtering and
hint-stripping (reconstructing the no-hint student input) — not done here.
