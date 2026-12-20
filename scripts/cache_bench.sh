#!/bin/bash
#SBATCH --job-name=cache_bench
#SBATCH --account=stf
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# =============================================================================
# cache_bench.sh — is prefix caching faster, and are the replies the same? (scripts/cache_bench.py)
# Starts the real launcher's server without caching (2 passes), then with it (1 pass), and compares.
# No task images needed.
#
#   dumpling:  tmux new -d -s bench 'bash scripts/cache_bench.sh 2>&1 | tee logs/cache_bench.log'    # GPU 0 only
#   Tillicum:  sbatch scripts/cache_bench.sh        # at most 1 hour = $0.90
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] && cd "$SLURM_SUBMIT_DIR" || cd "$(dirname "$0")/.."
CFG=configs/models/qwen35-9b-128k.env
OUT="results/cache_bench/$([ -n "${SLURM_JOB_ID:-}" ] && echo "tillicum_$SLURM_JOB_ID" || echo "dumpling_$(date +%m%d_%H%M)")"
mkdir -p "$OUT" logs
export GPU="${GPU:-0}"
for c in 0 1; do
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    [ $c = 1 ] && sleep 45   # let the first server release the GPU
  else   # shared box: never start on a GPU someone is using
    for _ in $(seq 12); do
      used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      [ "${used:-99999}" -lt 2000 ] && break; sleep 10
    done
    [ "${used:-99999}" -lt 2000 ] || { echo ">>> STOPPED: GPU $GPU is in use (${used:-unknown} MiB)"; exit 1; }
    rm -f "logs/vllm_cache_bench$c.log"
  fi
  export PREFIX_CACHE=$c BENCH_PASSES=$((2 - c)) CACHE_BENCH="$PWD/$OUT/cache$c.json"
  echo ">>> [$(date '+%F %T')] prefix cache = $c"
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    ( set -a; source "$CFG"; set +a; bash scripts/serve_and_run_swebench.slurm ) || exit 1
  else
    OUTPUT_DIR="runs/cache_bench$c" bash scripts/dumpling_run.sh "$CFG" none || exit 1
  fi
done
python3 scripts/cache_bench.py compare "$OUT/cache0.json" "$OUT/cache1.json" | tee "$OUT/summary.txt"
