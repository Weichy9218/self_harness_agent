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
# PREREQ — start the model server first, then export:
#   export SHA_MODEL_NAME=qwen36-35b-a3b
#   export SHA_MODEL_BASE_URL=http://localhost:18891/v1
#   export SHA_MODEL_API_KEY=EMPTY
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-workspace/reports/sokoban_4arm}
EPISODES=${EPISODES:-30}
WORKERS=${WORKERS:-24}

.venv/bin/python -m self_harness_agent.runner.run_real \
  --games sokoban --conditions h1,h2,h3,h3r \
  --episodes "$EPISODES" --workers "$WORKERS" \
  --max-tokens 1024 --max-steps 25 --seed-base 3000 \
  --out-dir "$OUT"

.venv/bin/python scripts/metacog_report.py --dir "$OUT" --conditions h1,h3,h3r --games sokoban
