#!/bin/bash
# =============================================================================
# dumpling_env_ab.sh — the pre-registered env A/B on dumpling (docs/preregistration_flaws.md,
# Amendment 3). Same model, sampling, harness and limits as the Tillicum v2.1 runs, except
# TASK_TIME_LIMIT (A40s are 2-3x slower than an H200, so 3x the 9000 s keeps the 500-step
# limit the budget that binds).
#
#   stage 1  fixed  (TESTBED_ENV=1): none on GPU 0, summarize on GPU 1, in parallel
#   stage 2  broken (TESTBED_ENV unset): the same pair, as a same-hardware control
#
# The control gives two clean comparisons: fixed vs broken on the same box, and dumpling
# broken vs Tillicum broken (does dumpling reproduce Tillicum?).
#
#   tmux new -d -s envab 'bash scripts/dumpling_env_ab.sh 2>&1 | tee logs/dumpling_env_ab.log'
#   STAGES=2 ...   # run only stage 2 (e.g. after stage 1 finished)
# Analysis afterwards: python scripts/env_incident.py --ab
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=configs/models/qwen35-9b.env
export HARNESS=v2.1 STEP_LIMIT=500 SEED=1 TASK_TIME_LIMIT="${TASK_TIME_LIMIT:-27000}" \
       INSTANCE_FILE=configs/env_ab_20.txt WORKERS="${WORKERS:-8}"

pair() {  # $1 = run-name tag (env_ab | envoff_ab), $2 = TESTBED_ENV value
  local pids=() g=0
  for arm in none summarize; do
    ( export GPU=$g TESTBED_ENV="$2"
      [ -z "$2" ] && unset TESTBED_ENV
      OUTPUT_DIR="runs/qwen35-9b-v2.1${1}_${arm}_s1_dumpling" bash scripts/dumpling_run.sh "$CFG" "$arm" ) &
    pids+=($!); g=$((g + 1))
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  echo ">>> [$(date '+%F %T')] stage $1 done (rc=$rc)"
}

for S in ${STAGES:-1 2}; do
  case $S in
    1) pair env_ab 1 ;;
    2) pair envoff_ab "" ;;
  esac
done
