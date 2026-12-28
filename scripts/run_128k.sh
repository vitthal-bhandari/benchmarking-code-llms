#!/usr/bin/env bash
# Fill in the 128k side of the comparison on the frozen harness (plan.md, Dec 27 2026). Tillicum, repo root.
#
#   bash scripts/run_128k.sh             # 5 jobs: ReAct + ACM seeds 2 and 3, summarize + mask seeds 1, 2 and 3
#   DRY=1 bash scripts/run_128k.sh       # print the sbatch lines only
#
# ReAct + ACM seed 1 is job 680340. Settings come from final_setup.sh, as for 64k; only the budget differs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/final_setup.sh
CFG=configs/models/qwen35-9b-128k.env     # 131,072 context, 8,192 per reply, stop or summarize at 124,518 including the reply
export INSTANCE_FILE=configs/verified_strat_100.txt
go() { SEED=$1 OUTPUT_DIR="runs/qwen35-9b-128k-${SETUP}_@ARM@_s$1_tillicum" bash scripts/launch_arms.sh "$CFG" "${@:2}"; }
for s in 2 3; do go $s none acm; done
for s in 1 2 3; do go $s summarize mask; done
