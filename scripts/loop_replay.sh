#!/bin/bash
#SBATCH --job-name=loop_replay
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
# loop_replay.sh: does the fixed sampling seed lock loops in? (scripts/loop_replay.py)
# Starts the 128k Qwen3.5-9B server with prefix caching, resamples the start of 12 saved loops
# (configs/loop_replay.json.gz) with seed 1, with no seed, and with no seed plus presence_penalty 1.5,
# then stops. No task images needed. At most 1 hour = $0.90.
#
#   Tillicum:  sbatch scripts/loop_replay.sh          # the seed test above (job 663519)
#              sbatch scripts/loop_replay.sh depth    # when loops lock in, and warnings (loop_replay_depth.py)
#   Result:    results/loop_replay/tillicum_<JOBID>/summary.txt
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] && cd "$SLURM_SUBMIT_DIR" || cd "$(dirname "$0")/.."
mkdir -p logs results/loop_replay
set -a; source configs/models/qwen35-9b-128k.env; set +a
export LOOP_REPLAY=1 PREFIX_CACHE=1
[ "${1:-}" = depth ] && export LOOP_REPLAY_SCRIPT=scripts/loop_replay_depth.py
bash scripts/serve_and_run_swebench.slurm
