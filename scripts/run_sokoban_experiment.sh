#!/usr/bin/env bash
# MetaX preliminary experiment — Sokoban, 4 arms. NOT run automatically; reference only.
#
# Arms (see docs/metax_design.md §3 and harness/*.py):
#   h1  facts-only baseline (π₀ reference, no mirror)
#   h2  cheat / oracle negative (solver move injected; leak_audit flags it -> ineligible)
#   h3  contingent mirror (protagonist): fact-only nudge only when no_op/no_progress fires
#   h3r random-mirror ablation: decorrelated timing + generic reflection text
#
# Pre-registered read-off (comparison.json + scripts/metacog_report.py):
#   h3 > h1 (mirror helps) ; h3 > h3r (targeting, not mere interruption)
#   AER high · CR(echo) low (awareness is the model's own) ; SCR high ; leak: h1/h3/h3r=0, h2>0
#
# PREREQ — start BOTH vLLM endpoints first (2x TP=2 = 4 GPUs; see docs/run.md), then export:
#   export SHA_MODEL_NAME=qwen36-35b-a3b
#   export SHA_MODEL_BASE_URL=http://localhost:18891/v1
#   export SHA_MODEL_API_KEY=EMPTY
set -euo pipefail
cd "$(dirname "$0")/.."

# 6 sokoban levels (seed % 6); use --episodes multiples of 6. max-tokens 8192 keeps L4/L5
# reasoning from truncating mid-<think> (docs/next_steps.md); dual endpoints saturate 4 GPUs.
OUT=${OUT:-workspace/reports/sokoban_4arm}
EPISODES=${EPISODES:-60}
WORKERS=${WORKERS:-48}
BASE_URLS=${BASE_URLS:-http://localhost:18891/v1,http://localhost:18892/v1}

.venv/bin/python -m self_harness_agent.runner.run_real \
  --games sokoban --conditions h1,h2,h3,h3r \
  --episodes "$EPISODES" --workers "$WORKERS" --base-urls "$BASE_URLS" \
  --max-tokens 8192 --max-steps 40 --seed-base 3000 \
  --out-dir "$OUT"

.venv/bin/python scripts/metacog_report.py --dir "$OUT" --conditions h1,h3,h3r --games sokoban
