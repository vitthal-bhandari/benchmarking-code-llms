#!/usr/bin/env bash
# Submit the memory arms (A1 none / A2 summarize / A3 acm / A4 mask) for one model.
#
#   bash scripts/launch_arms.sh configs/models/qwen35-9b.env
#   bash scripts/launch_arms.sh configs/models/qwen35-9b.env acm      # one arm only
#   DRY=1 bash scripts/launch_arms.sh configs/models/gemma4-12b-it.env
#   # top up an existing run (skips instances already in its preds.json):
#   RESUME=1 OUTPUT_DIR=runs/<existing_dir> INSTANCE_FILE=configs/mem_subset_99.txt \
#     bash scripts/launch_arms.sh configs/models/qwen35-9b.env summarize
#   # PACK=1: all given arms in ONE job sharing one vLLM server (v2*/v2.1 only).
#   # One H200 serves a 9B model to 4x8 agents far below capacity, so this cuts
#   # GPU-hours ~3x. TASK_TIME_LIMIT (s) caps one task; v2.1 then submits its diff.
#   PACK=1 HARNESS=v2.1 STEP_LIMIT=500 SEED=1 TASK_TIME_LIMIT=9000 \
#     INSTANCE_FILE=configs/mem_subset_99.txt bash scripts/launch_arms.sh configs/models/qwen35-9b.env
#   # single-instance smoke (writes to runs/<tag>_<arm>_smoke):
#   INSTANCE_IDS=astropy__astropy-13236 bash scripts/launch_arms.sh configs/models/mimo-9b.env acm
#
# Everything except the policy comes from the model's .env, so the three arms are
# identical by construction — the single swapped variable is MEMORY_POLICY.
# Instance ids go through INSTANCE_FILE (a path): sbatch --export is itself
# comma-separated, so a comma list passed through it is truncated to the first id.
set -euo pipefail

CFG="${1:?usage: launch_arms.sh configs/models/<model>.env [arm ...]}"
shift || true
ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(none summarize acm mask)

[ -f "$CFG" ] || { echo "no such config: $CFG" >&2; exit 1; }
# shellcheck disable=SC1090
SEED_FROM_ENV="${SEED:-}"   # the model cfg sets SEED=0; a caller's SEED must win
set -a; source "$CFG"; set +a
[ -n "$SEED_FROM_ENV" ] && SEED="$SEED_FROM_ENV"
HARNESS="${HARNESS:-v1}"
# 1000-step runs at 64k/128k took 9-12 h on one H200 and the old 12 h limit cut two
# of them short (353103: 48 Timeouts; 353107: 93/99). v2 runs get 24 h by default.
TIME_LIMIT="${TIME_LIMIT:-$([[ "$HARNESS" == v2* ]] && echo 24:00:00 || echo 12:00:00)}"

TAG="$(basename "$CFG" .env)"
WORKERS="${WORKERS:-8}"

# Instance selection. INSTANCE_IDS (a single id) takes precedence and is the
# smoke path; otherwise INSTANCE_FILE holds the full subset. They are mutually
# exclusive because the slurm script prefers INSTANCE_FILE when both are set.
SMOKE=""
if [ -n "${INSTANCE_IDS:-}" ]; then
  case "$INSTANCE_IDS" in
    *,*) echo "INSTANCE_IDS must be a SINGLE id (--export is comma-separated);"               "use INSTANCE_FILE=<path> for a list" >&2; exit 1;;
  esac
  unset INSTANCE_FILE
  SMOKE="_smoke"   # keep smoke output out of the real run dirs
else
  INSTANCE_FILE="${INSTANCE_FILE:-configs/mem_subset.txt}"
  [ -f "$INSTANCE_FILE" ] || { echo "no instance file: $INSTANCE_FILE" >&2; exit 1; }
fi

# Only forward variables that are actually set, so unset knobs fall through to
# the slurm script's own defaults instead of being pinned to empty strings.
pairs() {
  local out=""
  for v in MODEL_NAME AGENT_MODEL_NAME SERVE_VENV TOOL_CALL_PARSER REASONING_PARSER \
           MAX_NUM_BATCHED_TOKENS MOE_BACKEND ENFORCE_EAGER KV_CACHE_DTYPE \
           TEMPERATURE TOP_P TOP_K MIN_P PRESENCE_PENALTY REPETITION_PENALTY SEED \
           ENABLE_THINKING MAX_TOKENS MAX_MODEL_LEN CONTEXT_CAP KEEP_LAST_K \
           INSTANCE_FILE INSTANCE_IDS WORKERS SWEBENCH_SIF_DIR RESUME STEP_LIMIT \
           HARNESS MARKER_ALL_ARMS MASK_WINDOW TASK_TIME_LIMIT TESTBED_ENV REPLAY_MANIFEST; do
    [ -n "${!v:-}" ] && out="${out},${v}=${!v}"
  done
  printf '%s' "$out"
}

if [ -n "${PACK:-}" ]; then
  [[ "$HARNESS" == v2* ]] || { echo "PACK=1 needs HARNESS=v2 or v2.1" >&2; exit 1; }
  # every v2 arm takes SUMMARIZE_AT; @ARM@ is filled in per arm by the slurm script
  POLICIES="$(IFS=+; echo "${ARMS[*]}")"
  OUT="${OUTPUT_DIR:-runs/${TAG}-${HARNESS}_@ARM@_s${SEED}_tillicum${SMOKE}}"
  EXPORTS="ALL$(pairs),MEMORY_POLICIES=${POLICIES},OUTPUT_DIR=${OUT},SUMMARIZE_AT=${SUMMARIZE_AT:-}"
  # Tillicum allows at most 8 CPUs per GPU, so a packed job keeps the single-arm
  # 8 CPUs / 200G; the containers mostly wait on the model, not the CPU.
  CPUS="${CPUS:-8}"; MEM="${MEM:-200G}"
  CMD=(sbatch --account=stf --time="${TIME_LIMIT}" --cpus-per-task="$CPUS" --mem="$MEM"
       --export="${EXPORTS}" scripts/serve_and_run_swebench.slurm)
  if [ -n "${DRY:-}" ]; then echo "${CMD[*]}"; else echo ">>> submitting ${TAG} / packed ${POLICIES}"; "${CMD[@]}"; fi
  exit 0
fi

for ARM in "${ARMS[@]}"; do
  EXTRA=""
  # SUMMARIZE_AT only means anything for A2; keep it out of the other arms so
  # their logged config isn't misleading.
  [ "$ARM" = "summarize" ] && [ -n "${SUMMARIZE_AT:-}" ] && EXTRA=",SUMMARIZE_AT=${SUMMARIZE_AT}"
  # v2: the 95% threshold also drives STOP in A1/A3, so every arm gets it.
  [[ "$HARNESS" == v2* ]] && [ -n "${SUMMARIZE_AT:-}" ] && EXTRA=",SUMMARIZE_AT=${SUMMARIZE_AT}"
  # An explicitly supplied OUTPUT_DIR wins, so RESUME=1 can top up an existing
  # run. Previously this always overwrote it, which silently sent a resume into a
  # brand-new directory instead of the one being resumed.
  if [[ "$HARNESS" == v2* ]]; then   # v2 and v2.1
    OUT="${OUTPUT_DIR:-runs/${TAG}-${HARNESS}_${ARM}_s${SEED}_tillicum${SMOKE}}"   # slurm appends _<jobid>
  else
    OUT="${OUTPUT_DIR:-runs/${TAG}_${ARM}${SMOKE}}"
  fi
  EXPORTS="ALL$(pairs),MEMORY_POLICY=${ARM},OUTPUT_DIR=${OUT}${EXTRA}"
  if [ -n "${DRY:-}" ]; then
    echo "sbatch --account=stf --time=${TIME_LIMIT} --export=${EXPORTS} scripts/serve_and_run_swebench.slurm"
  else
    echo ">>> submitting ${TAG} / ${ARM}"
    sbatch --account=stf --time="${TIME_LIMIT}" --export="${EXPORTS}" scripts/serve_and_run_swebench.slurm
  fi
done
