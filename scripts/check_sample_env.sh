#!/bin/bash
# =============================================================================
# check_sample_env.sh — before a GPU run on a new task sample, check on Klone
# (CPU only, free) that every task in it works in our setup.
#
#   bash scripts/check_sample_env.sh            # from the repo root on a login node
#
# 1. Prefetch the images into the shared sif dir (one job).
# 2. Grade the reference ("gold") patches with our real grader. A task that fails
#    here can never be solved in our setup and would count against every arm.
# 3. Run the grader's tests inside the agent's fixed shell, with and without the
#    gold patch (env_oracle.py --name). This checks the testbed fix on every repo.
#
# Resumable: run it again and finished tasks are skipped. When all jobs are done:
#   python3 scripts/env_oracle.py --name strat100 --report
# =============================================================================
set -euo pipefail
NAME="${NAME:-strat100}"
INSTANCE_FILE="${INSTANCE_FILE:-configs/verified_strat_100.txt}"
SHARDS="${SHARDS:-10}"
SCRATCH="${EVAL_SCRATCH:-/gscratch/scrubbed/$USER}"
export APPTAINER_EVAL_SIFDIR="${APPTAINER_EVAL_SIFDIR:-$SCRATCH/apptainer_eval/shared_sif}"
[ -f "configs/gold_$NAME/preds.json" ] || { echo "missing configs/gold_$NAME/preds.json" >&2; exit 1; }

LOG=$(mktemp); trap 'rm -f "$LOG"' EXIT
SLICES="$SHARDS" bash scripts/score_runs.sh "configs/gold_$NAME" | tee "$LOG"
PJ=$(sed -n 's/^>>> prefetch job //p' "$LOG")
DEP=""; [ -n "$PJ" ] && DEP="--dependency=afterany:$PJ"
J=$(sbatch --parsable $DEP --array="0-$((SHARDS - 1))" --output=logs/env_oracle_%A_%a.out \
    --export=ALL,SWEBENCH_SIF_DIR="$APPTAINER_EVAL_SIFDIR",ORACLE_ARGS="--name $NAME --instance-file $INSTANCE_FILE" \
    scripts/env_oracle.slurm)
echo ">>> shell check: array job $J, $SHARDS parts"
