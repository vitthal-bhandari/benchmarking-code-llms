#!/bin/bash
# =============================================================================
# env_oracle.slurm — WRONG_ENV root cause + oracle check on Klone (CPU only).
#
# Runs scripts/env_oracle.py: (0) which singularity flag hides /root/.bashrc,
# (1) the grader's own eval script inside the agent's exact shell, unpatched and
# with the gold patch, in the broken env and the fixed env (TESTBED_ENV=1 code).
# Expected verdict: broken False, fixed True. Writes results/env_oracle.json and
# logs/env_oracle/*.log.
#
#   sbatch scripts/env_oracle.slurm                    # from the repo root
#   sbatch --export=ALL,ORACLE_ARGS="--modes fixed" scripts/env_oracle.slurm
#   bash scripts/check_sample_env.sh                   # a whole task list, as an array
# =============================================================================
#SBATCH --job-name=env-oracle
#SBATCH --account=stf
#SBATCH --partition=ckpt-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/env_oracle_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ -d "/gscratch/scrubbed/$USER" ]; then SCRATCH="/gscratch/scrubbed/$USER"
elif [ -d "/gpfs/scrubbed/$USER" ]; then SCRATCH="/gpfs/scrubbed/$USER"
else SCRATCH="$PWD/.eval_scratch"; fi
export APPTAINER_CACHEDIR="$SCRATCH/.cache/apptainer" SINGULARITY_CACHEDIR="$SCRATCH/.cache/apptainer"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
source scripts/pick_build_tmp.sh; _pick_build_tmp "$SCRATCH/tmp_env_oracle"; trap _drop_build_tmp EXIT
export TMPDIR="$BUILD_TMP" APPTAINER_TMPDIR="$BUILD_TMP"   # sandboxes are ~1-3 GB each
if [ "$BUILD_TMP_LOCAL" = 1 ]; then export APPTAINER_CACHEDIR="$BUILD_TMP/cache" SINGULARITY_CACHEDIR="$BUILD_TMP/cache"; fi
mkdir -p "$APPTAINER_CACHEDIR" "$HF_HOME" "$TMPDIR" logs

# Docker Hub login for images that are not in SWEBENCH_SIF_DIR (as in run_apptainer_eval.slurm)
[ -f .env ] && source <(grep -v '^#' .env | sed 's/ *#.*//')
if [ -n "${DOCKER_USERNAME:-}" ] && [ -n "${DOCKER_TOKEN:-}" ]; then
  export APPTAINER_DOCKER_USERNAME="$DOCKER_USERNAME" APPTAINER_DOCKER_PASSWORD="$DOCKER_TOKEN"
  export SINGULARITY_DOCKER_USERNAME="$DOCKER_USERNAME" SINGULARITY_DOCKER_PASSWORD="$DOCKER_TOKEN"
fi

module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
export MSWEA_SINGULARITY_EXECUTABLE="${MSWEA_SINGULARITY_EXECUTABLE:-$(command -v singularity || command -v apptainer)}"
echo ">>> executable: $MSWEA_SINGULARITY_EXECUTABLE ($($MSWEA_SINGULARITY_EXECUTABLE --version))"

for V in "${EVAL_VENV:-}" klone-eval-venv eval-venv; do
  [ -n "$V" ] && [ -f "$V/bin/activate" ] && { source "$V/bin/activate"; echo ">>> venv: $V"; break; }
done
python -c "import swebench" 2>/dev/null || { echo ">>> ERROR: no swebench venv (Klone: scripts/install_klone_eval_venv.sh; dumpling: bash scripts/dumpling_setup.sh)" >&2; exit 1; }

SHARD_ARGS=""
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] && SHARD_ARGS="--shard $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"
python scripts/env_oracle.py ${ORACLE_ARGS:-} $SHARD_ARGS
