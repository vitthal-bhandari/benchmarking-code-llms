#!/bin/bash
# =============================================================================
# dumpling_128k.sh — the ACM Table 2 match run on dumpling: ReAct (none) on GPU 0 and untrained
# ACM (acm) on GPU 1, Qwen3.5-9B at 128k, harness v2.1, testbed fix on, 100 stratified tasks, seed 1.
#
#   SMOKE=1 bash scripts/dumpling_128k.sh        # one task per arm first
#   tmux new -d -s r128k 'bash scripts/dumpling_128k.sh 2>&1 | tee logs/dumpling_128k.log'
#
# Same settings as the planned Tillicum run, except TASK_TIME_LIMIT: 27000 s, not 9000 s, because a
# step took 43 s here vs 13 s on an H200 (64k runs), so that the 500-step limit stays the one that binds.
# Expect about 24 to 36 h for both arms together. Run the same command again to resume: finished tasks
# are skipped. BIG_DISK picks the disk for images and unpacked containers. SEED=2 for another seed.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
BIG_DISK="${BIG_DISK:-/mnt/disk2/$USER}"
export HARNESS=v2.1 STEP_LIMIT=500 SEED="${SEED:-1}" TASK_TIME_LIMIT="${TASK_TIME_LIMIT:-27000}" TESTBED_ENV=1 \
       INSTANCE_FILE="${INSTANCE_FILE:-configs/verified_strat_100.txt}" WORKERS="${WORKERS:-8}" \
       SWEBENCH_SIF_DIR="${SWEBENCH_SIF_DIR:-$BIG_DISK/swebench_sif}" RUN_TMP="${RUN_TMP:-$BIG_DISK/tmp}"
CFG=configs/models/qwen35-9b-128k.env
TAG="qwen35-9b-128k-v2.1env"; MIN_FREE_GB="${MIN_FREE_GB:-80}"
mkdir -p "$RUN_TMP" logs
stop() { echo ">>> NOT STARTED: $*" >&2; exit 1; }

if [ "${SMOKE:-0}" = 1 ]; then
  export SMOKE_IDS="${SMOKE_IDS:-sympy__sympy-13878}"; TAG="smoke_$(date +%m%d_%H%M)_$TAG"; MIN_FREE_GB=10   # new folder each time, or it would be skipped as done
else
  miss=0
  for i in $(tr ',' '\n' < "$INSTANCE_FILE"); do
    f="sweb.eval.x86_64.$(echo "${i/__/_1776_}" | tr '[:upper:]' '[:lower:]')_latest.sif"
    [ -s "$SWEBENCH_SIF_DIR/$f" ] || miss=$((miss + 1))
  done
  [ "$miss" = 0 ] || stop "$miss images missing in $SWEBENCH_SIF_DIR (scripts/prefetch_agent_images.py)"
fi
free=$(df -Pk "$RUN_TMP" | awk 'NR==2 {print int($4 / 1048576)}')
[ "$free" -ge "$MIN_FREE_GB" ] || stop "$free GB free for $RUN_TMP, need $MIN_FREE_GB (16 tasks are unpacked at once)"
for g in 0 1; do   # shared box: never start on a GPU someone is using
  used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ "${used:-99999}" -lt 2000 ] || stop "GPU $g is in use (${used} MiB)"
done

pids=(); g=0
for arm in none acm; do
  ( export GPU=$g OUTPUT_DIR="runs/${TAG}_${arm}_s${SEED}_dumpling"
    bash scripts/dumpling_run.sh "$CFG" "$arm" ) & pids+=($!); g=$((g + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo ">>> [$(date '+%F %T')] both arms finished (rc=$rc)"
grep -H '"ok"' runs/${TAG}_*_s${SEED}_dumpling/*/env_probe.json | grep -vc true | sed 's/^/>>> tasks whose shell was not testbed (want 0): /'
for arm in none acm; do python3 - "runs/${TAG}_${arm}_s${SEED}_dumpling" <<'PY'
import collections, glob, json, sys
c = collections.Counter(json.load(open(f))["info"].get("exit_status") for f in glob.glob(sys.argv[1] + "/*/*.traj.json"))
print(f">>> {sys.argv[1]}: {sum(c.values())} tasks, {dict(c)}")
PY
done
exit $rc
