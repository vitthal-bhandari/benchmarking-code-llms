#!/usr/bin/env bash
# The 64k comparison of the four memory arms on the fixed harness (plan.md, Dec 27 2026). Tillicum, repo root.
#
#   bash scripts/run_64k.sh smoke        # summarize and mask on 4 long tasks: do they work with the new switches?
#   bash scripts/run_64k.sh full         # seed 1, all four arms, 100 tasks each, as two jobs
#   bash scripts/run_64k.sh full 2       # another seed
#   DRY=1 bash scripts/run_64k.sh full   # print the sbatch lines only
#
# Every setting is that of job 680340 (128k) except the budget, so 64k and 128k differ in one thing. The one addition is
# SALVAGE_CONTEXT. Two arms per job, as in 680340: 32 agents on 8 CPUs would make more commands hit the 60 s limit.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: run_64k.sh smoke|full [seed]}"; export SEED="${2:-1}"
export PASS_REASONING=1 SEED_PER_STEP=1 PREFIX_CACHE=1 TESTBED_ENV=1 NO_INTERNET=1 KEEP_TMP=1
export SUBMIT_STAGED=1 SALVAGE_FORMAT=1 SALVAGE_CONTEXT=1 SAVE_OUTPUT_CAP=200000 ANY_TOOL_RULE=1 EDIT_TOOL=1
export PACK=1 HARNESS=v2.1 STEP_LIMIT=500 TASK_TIME_LIMIT=9000 WORKERS=8
export SWEBENCH_SIF_DIR="${SWEBENCH_SIF_DIR:-/gpfs/scrubbed/$USER/swebench_sif}"
CFG=configs/models/qwen35-9b.env     # 65,536 context, 8,192 per reply, stop or summarize at 62,259 including the reply
NAME=qwen35-9b-v2.1env-pc-rs-ss-hf-tr-ed-sc
case "$MODE" in
  smoke) export INSTANCE_FILE=configs/smoke_64k_4.txt TIME_LIMIT="${TIME_LIMIT:-2:00:00}" OUTPUT_DIR="runs/smoke_${NAME}_@ARM@_s${SEED}_tillicum"
         bash scripts/launch_arms.sh "$CFG" summarize mask ;;
  full)  export INSTANCE_FILE=configs/verified_strat_100.txt TIME_LIMIT="${TIME_LIMIT:-8:00:00}" OUTPUT_DIR="runs/${NAME}_@ARM@_s${SEED}_tillicum"
         bash scripts/launch_arms.sh "$CFG" none summarize
         bash scripts/launch_arms.sh "$CFG" acm mask ;;
  *) echo "smoke or full" >&2; exit 1 ;;
esac
