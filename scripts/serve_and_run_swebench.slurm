#!/bin/bash
#SBATCH --job-name=swebench_run
#SBATCH --account=stf
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# =============================================================================
# serve_and_run_swebench.slurm — Tillicum single-job pipeline: starts vLLM in
# the background, waits for it to be ready, then drives mini-swe-agent against
# it on localhost, in one GPU allocation. 
#
# WHY combined, not two separate jobs (serve_vllm.slurm + run_swebench_agent.slurm):
# Tillicum requires --gres=gpu on every job — "CPU-only jobs are not allowed."
# A separate driver job would need its own GPU it never uses, silently doubling
# GPU-hour cost for the whole multi-hour driving run. One job = one GPU billed. 
# Bonus: same-node localhost traffic can't hit a flaky inter-node proxy, which
# is the class of bug (Squid ERR_CONNECT_FAIL) that cost days on Klone.
#
# serve_vllm.slurm still exists standalone for interactive debugging (a
# long-lived server you curl/iterate against) — accept its extra GPU cost only
# for that short-lived use case, not for full scored runs.
#
# Usage:
#   sbatch --export=SLICE="0:20",WORKERS=4,OUTPUT_DIR=runs/run_qwen_20 \
#          scripts/serve_and_run_swebench.slurm
#   # second model, run in parallel as its own job (gets its own GPU):
#   sbatch --export=MODEL_NAME="google/gemma-4-26B-A4B-it",\
#          TOOL_CALL_PARSER=gemma4,MAX_NUM_BATCHED_TOKENS=4096,\
#          AGENT_MODEL_NAME="hosted_vllm/google/gemma-4-26B-A4B-it",\
#          SLICE="0:20",WORKERS=4,OUTPUT_DIR=runs/run_gemma4_20 \
#          scripts/serve_and_run_swebench.slurm
#
# 8 CPUs / 200GB RAM is the max Tillicum allows for 1 GPU (fixed ratio) — ample
# for a single-GPU server plus a handful of agent workers.
# =============================================================================

set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# --- server config -----------------------------------------------------------
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.6-35B-A3B}"
# Derive a job-unique port so parallel jobs that Slurm packs onto the SAME
# H200 node (these boxes have several GPUs) don't collide on one port. The
# api_override below reuses $PORT, so server and driver stay in sync.
PORT="${PORT:-$(( 10000 + ${SLURM_JOB_ID:-$$} % 40000 ))}"
# Which venv serves the model. Default .venv is the vLLM-0.21 stack pinned for
# Qwen3.6. Newer 2026 models (Gemma4's per-layer head_dim, North-Mini-Code's
# hybrid MoE) need model code that 0.21 predates — point them at a separate
# newer-vLLM venv (e.g. SERVE_VENV=.venv-new, built by install_venv_new.sh) so
# Qwen keeps serving on the stable stack. The agent/driver venv is unaffected.
SERVE_VENV="${SERVE_VENV:-.venv}"
# Empty = omit --max-model-len entirely, so vLLM reads the model's own native
# max from its config (generalizes across models with different native limits,
# unlike hardcoding one number). Safe as the default specifically because we're
# on Tillicum/H200 (141GB) — the old 65536 default existed only to fit Klone's
# memory-constrained 48GB L40S and is no longer a relevant constraint here. Set
# explicitly (e.g. MAX_MODEL_LEN=65536) only if you deliberately want to cap it.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
QUANTIZATION="${QUANTIZATION:-}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
# vLLM's default MoE backend selection (FlashInfer CUTLASS, for unquantized/BF16
# MoE on Hopper) segfaults at the native level on Tillicum during the profiling
# forward pass ("Segfault encountered", tensorrt_llm cutlass_kernels frames).
# Force Triton instead — confirmed clean startup (weights load -> KV cache sizing
# -> Application startup complete, no crash). Verified via `vllm serve
# --help=moe-backend`; valid values: auto,triton,cutlass,deep_gemm,flashinfer_*,
# marlin,humming,aiter,emulation,triton_unfused. Only relevant for unquantized
# (BF16) MoE checkpoints — harmless to leave set for a quantized one too.
MOE_BACKEND="${MOE_BACKEND:-triton}"

# --- agent/driver config ------------------------------------------------------
# litellm model id used by mini-swe-agent; must match how MODEL_NAME above is
# registered in configs/registry.json (hosted_vllm/<repo id>).
AGENT_MODEL_NAME="${AGENT_MODEL_NAME:-hosted_vllm/$MODEL_NAME}"
SLICE="${SLICE:-0:20}"
WORKERS="${WORKERS:-4}"
# OUTPUT_DIR handling. mini-swe-agent RESUMES an existing OUTPUT_DIR — it skips
# instances whose output is already present and runs only the missing ones, and
# it accumulates them all into one preds.json.
#
#   RESUME unset/0 (default): append the job id, so each run of the SAME config
#     gets a distinct dir — two runs can't silently merge. Safe default.
#
#   RESUME=1: use OUTPUT_DIR verbatim as a STABLE per-model accumulator. Run
#     SLICE=0:125 today; later just re-submit the identical command with
#     SLICE=0:250 (or 0:500) into the same dir — the first 125 are skipped and
#     only the remainder runs, into one growing preds.json you score once. Use
#     ONLY with an IDENTICAL config (same model, parser, params); mixing e.g.
#     temperatures into one dir corrupts the run. One writer per dir — don't
#     point two concurrent jobs at the same RESUME dir.
OUTPUT_DIR="${OUTPUT_DIR:-runs/run}"
if [ "${RESUME:-0}" != "1" ]; then
  OUTPUT_DIR="${OUTPUT_DIR}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
fi
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-1800}"   # 30 min — full-weights loads varied 100-1100s on Klone under FS contention

PROJECT_DIR="/gpfs/projects/stf/$USER/benchmarking-code-llms"
mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

export HF_HOME="/gpfs/scrubbed/$USER/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="/gpfs/scrubbed/$USER/.cache/torch"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_CACHE_ROOT="/gpfs/scrubbed/$USER/.cache/vllm"
# Singularity/Apptainer cache for the per-instance SWE-bench sandbox images
# mini-swe-agent pulls from Docker Hub. PERSISTENT + on scratch (not the 10GB
# home default) so the images download ONCE and are reused across every run and
# every model — the 3 models share the same 125 images. Without this each run
# re-pulls 125 images and hammers Docker Hub's pull-rate limit.
export SINGULARITY_CACHEDIR="/gpfs/scrubbed/$USER/.cache/singularity"
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
mkdir -p "$VLLM_CACHE_ROOT" "$HF_HUB_CACHE" "$TORCH_HOME" "$SINGULARITY_CACHEDIR"

# No-op in practice on Tillicum (system g++ is already 11.5.0); kept as a
# harmless safety net. See MOE_BACKEND / LIMIT_MM below for the actual fixes
# to the startup crashes hit during initial setup.
module load gcc/11.5.0 2>/dev/null || true

export CUDA_HOME="$PROJECT_DIR/$SERVE_VENV/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
[ -e "$CUDA_HOME/lib64" ] || ln -sf lib "$CUDA_HOME/lib64" 2>/dev/null || true
if command -v g++ >/dev/null 2>&1; then
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -ccbin $(command -v g++)"
fi
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_DISABLE_VERSION_CHECK=1

[ -f "$PROJECT_DIR/.env" ] && source <(grep -v '^#' "$PROJECT_DIR/.env" | sed 's/ *#.*//')
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}"
# Docker Hub auth for pulling SWE-bench sandbox images. Anonymous pulls are
# capped at 100/6h per IP and get exhausted by a 125-instance run (every
# instance failed with TOOMANYREQUESTS). A free Docker Hub account raises this
# to 200/6h — enough for one 125-run, and the persistent cache above means the
# other models reuse those images (0 extra pulls). Put DOCKER_USERNAME and
# DOCKER_TOKEN (a Docker Hub access token) in .env; they map to the vars
# Singularity/Apptainer read. Harmless if unset (falls back to anonymous).
if [ -n "${DOCKER_USERNAME:-}" ] && [ -n "${DOCKER_TOKEN:-}" ]; then
  export SINGULARITY_DOCKER_USERNAME="$DOCKER_USERNAME"
  export SINGULARITY_DOCKER_PASSWORD="$DOCKER_TOKEN"
  export APPTAINER_DOCKER_USERNAME="$DOCKER_USERNAME"
  export APPTAINER_DOCKER_PASSWORD="$DOCKER_TOKEN"
  echo ">>> [server] Docker Hub auth enabled for user $DOCKER_USERNAME (raises pull limit)"
else
  echo ">>> [server] WARNING: no DOCKER_USERNAME/DOCKER_TOKEN in .env — anonymous Docker Hub pulls (100/6h) may rate-limit a large run"
fi

QUANT_ARGS=(); [ -n "$QUANTIZATION" ] && QUANT_ARGS=(--quantization "$QUANTIZATION")
BATCH_ARGS=(); [ -n "$MAX_NUM_BATCHED_TOKENS" ] && BATCH_ARGS=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
KV_CACHE_ARGS=(); [ -n "$KV_CACHE_DTYPE" ] && KV_CACHE_ARGS=(--kv-cache-dtype "$KV_CACHE_DTYPE")
# Qwen3.6/Gemma4 are vision-language models, but SWE-Bench is text-only. The
# multimodal encoder warmup broke startup twice on Tillicum: with no limit it
# HUNG 28 min on "profiled with 1 image items"; with only image capped it moved
# on to "profiled with 1 video items" and the EngineCore worker crashed at the
# native level. Cap EVERY modality the model supports so the warmup is skipped
# entirely (also frees the encoder-cache memory). Override LIMIT_MM="" to
# re-enable, or edit the JSON if a model exposes other modalities.
# audio is zeroed too: gemma-4-*-it carries an audio tower, and leaving it
# enabled makes vLLM construct Gemma4UnifiedAudioFeatureExtractor, which dies
# with "no attribute 'fft_length'" against both transformers 5.16.0.dev0 and
# 5.18.0 (a vLLM<->transformers API mismatch, not a stale version). Nothing in a
# coding benchmark needs any modality but text. NB: this value contains commas,
# so it can only be set here — sbatch --export would split it.
if [ -z "${LIMIT_MM+x}" ]; then LIMIT_MM='{"image":0,"video":0,"audio":0}'; fi
MM_ARGS=(); [ -n "$LIMIT_MM" ] && MM_ARGS=(--limit-mm-per-prompt "$LIMIT_MM")
MOE_ARGS=(); [ -n "$MOE_BACKEND" ] && MOE_ARGS=(--kernel-config.moe_backend "$MOE_BACKEND")
MAX_LEN_ARGS=(); [ -n "$MAX_MODEL_LEN" ] && MAX_LEN_ARGS=(--max-model-len "$MAX_MODEL_LEN")
# --enforce-eager disables CUDA graphs + torch.compile — a big inference
# slowdown. It was a leftover from 0.21 debugging; leaving it on throttled
# Gemma4 to ~30 tok/s (a single step ran past litellm's 600s timeout). Default
# OFF now (CUDA graphs on = fast, and it's vLLM's own default). Set
# ENFORCE_EAGER=1 only if a model's graph capture proves unstable on 0.28.
EAGER_ARGS=(); [ -n "${ENFORCE_EAGER:-}" ] && EAGER_ARGS=(--enforce-eager)
# Reasoning/thinking models need their own parser so the <think> span is split
# out of the tool-call stream (MiMo: REASONING_PARSER=mimo; Qwen3.5 thinking:
# qwen3). Without it the thinking text is parsed as content and tool calls break.
REASONING_ARGS=(); [ -n "${REASONING_PARSER:-}" ] && REASONING_ARGS=(--reasoning-parser "$REASONING_PARSER")

# PREFIX_CACHE=1: let the server reuse the part of a conversation it has already read. vLLM 0.21 leaves
# this off for Qwen3.5 (hybrid attention), so every step re-read the whole conversation. 'align' is the
# only mode Qwen3.5 supports. The last flag records cached tokens per step in the trajectories.
CACHE_ARGS=(); [ "${PREFIX_CACHE:-0}" = 1 ] && CACHE_ARGS=(--enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details)

SERVER_LOG="logs/vllm_serve_inline_${SLURM_JOB_ID:-local}${CACHE_BENCH:+_cache${PREFIX_CACHE:-0}}.log"
echo ">>> [server] Starting $MODEL_NAME on $(hostname):$PORT (job ${SLURM_JOB_ID:-local})"
echo ">>> [server] venv: $SERVE_VENV  |  max_model_len: ${MAX_MODEL_LEN:-native/model default}  |  moe_backend: ${MOE_BACKEND:-auto}  |  enforce_eager: ${ENFORCE_EAGER:-off (CUDA graphs on)}  |  prefix_cache: ${PREFIX_CACHE:-0}"

(
  source "$SERVE_VENV/bin/activate"
  exec vllm serve "$MODEL_NAME" \
    --host 0.0.0.0 --port "$PORT" \
    --dtype auto --trust-remote-code \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER" \
    "${REASONING_ARGS[@]}" \
    "${EAGER_ARGS[@]}" "${MAX_LEN_ARGS[@]}" "${QUANT_ARGS[@]}" "${BATCH_ARGS[@]}" "${KV_CACHE_ARGS[@]}" "${MM_ARGS[@]}" "${MOE_ARGS[@]}" \
    "${CACHE_ARGS[@]}"
) > "$SERVER_LOG" 2>&1 &
VLLM_PID=$!

cleanup() {
  echo ">>> [cleanup] Stopping vLLM server (pid $VLLM_PID)..."
  kill "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo ">>> [server] Waiting for readiness (pid $VLLM_PID, timeout ${STARTUP_TIMEOUT_S}s)..."
waited=0
while ! grep -q "Application startup complete" "$SERVER_LOG" 2>/dev/null; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo ">>> [server] ERROR: process died during startup. Tail of $SERVER_LOG:"
    tail -80 "$SERVER_LOG"
    exit 1
  fi
  if [ "$waited" -ge "$STARTUP_TIMEOUT_S" ]; then
    echo ">>> [server] ERROR: not ready after ${STARTUP_TIMEOUT_S}s. Tail of $SERVER_LOG:"
    tail -80 "$SERVER_LOG"
    exit 1
  fi
  sleep 10; waited=$((waited + 10))
done
echo ">>> [server] Ready after ${waited}s."

# CACHE_BENCH=<out.json>: replay saved conversations against this server, then stop (scripts/cache_bench.sh)
if [ -n "${CACHE_BENCH:-}" ]; then
  source agent-venv/bin/activate
  python scripts/cache_bench.py run --url "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" --passes "${BENCH_PASSES:-1}" --out "$CACHE_BENCH"
  exit
fi
# LOOP_REPLAY=1: resample the start of saved loops under different seeds, then stop (scripts/loop_replay.py)
if [ -n "${LOOP_REPLAY:-}" ]; then
  source agent-venv/bin/activate
  python "${LOOP_REPLAY_SCRIPT:-scripts/loop_replay.py}" run --url "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" --out "results/loop_replay/tillicum_${SLURM_JOB_ID:-local}"
  exit
fi

# Point the agent at this same node — no manual api_override editing needed.
# api_base is the ONLY thing we inject: it's infra (where the server landed),
# not a sampling choice. We deliberately send NO temperature/top_p by default,
# so requests fall through to each model's own generation_config.json — the
# vendor-recommended, reproducible defaults (mini-swe-agent itself sets none).
# The old hardcoded temperature=0 was a self-imposed greedy-decoding choice
# plausibly behind the step-limit-loop failures; it's gone. Override only if a
# specific experiment needs it: TEMPERATURE=1.0 (or =0) writes the line back.
API_OVERRIDE="configs/api_override_inline_${SLURM_JOB_ID:-local}.yaml"
cat > "$API_OVERRIDE" << EOF
model:
  model_kwargs:
    api_base: http://localhost:${PORT}/v1
EOF
[ -n "${TEMPERATURE:-}" ] && echo "    temperature: ${TEMPERATURE}" >> "$API_OVERRIDE"
# Full sampling control (Qwen3.6 is tuned for temp>0; greedy causes repetition
# loops). Qwen's coding preset: TEMPERATURE=0.6 TOP_P=0.95 TOP_K=20. Add SEED for
# reproducibility so A1/A2/A3 differences are attributable to the memory policy,
# not sampling noise. (litellm passes temp/top_p/seed/presence_penalty; top_k is
# vLLM-specific and may be dropped under drop_params — harmless.)
[ -n "${TOP_P:-}" ] && echo "    top_p: ${TOP_P}" >> "$API_OVERRIDE"
[ -n "${SEED:-}" ] && echo "    seed: ${SEED}" >> "$API_OVERRIDE"
[ -n "${PRESENCE_PENALTY:-}" ] && echo "    presence_penalty: ${PRESENCE_PENALTY}" >> "$API_OVERRIDE"
# MAX_TOKENS caps output per agent step. Without it, a model that rambles (e.g.
# Gemma4's reasoning-tag runaway) generates toward its native max (262K), so a
# single step runs past litellm's 600s client timeout and the run hangs. A cap
# bounds each step and is what mini-swe-agent EXPECTS — its swebench.yaml
# format_error_template explicitly handles finish_reason="length" by telling the
# model to respond more concisely and retry. Uniform across models; harmless for
# ones (Qwen) whose steps are already well under it. 8192 is a sane default.
[ -n "${MAX_TOKENS:-}" ] && echo "    max_tokens: ${MAX_TOKENS}" >> "$API_OVERRIDE"

# vLLM-specific sampling params (top_k, min_p, repetition_penalty) are NOT part
# of the OpenAI schema, so litellm drops them under drop_params — they were
# silently ineffective before. extra_body is forwarded verbatim to the endpoint,
# which is also where chat_template_kwargs must go to toggle thinking mode.
# ENABLE_THINKING=false gives a clean memory study: thinking traces otherwise
# inflate the context and confound the memory signal.
# vLLM takes these as TOP-LEVEL fields of the request body (no sampling_params
# nesting on the OpenAI-compatible server), so they sit directly under extra_body.
EB=()
[ -n "${TOP_K:-}" ]              && EB+=("      top_k: ${TOP_K}")
[ -n "${MIN_P:-}" ]              && EB+=("      min_p: ${MIN_P}")
[ -n "${REPETITION_PENALTY:-}" ] && EB+=("      repetition_penalty: ${REPETITION_PENALTY}")
if [ ${#EB[@]} -gt 0 ] || [ -n "${ENABLE_THINKING:-}" ]; then
  echo "    extra_body:" >> "$API_OVERRIDE"
  [ ${#EB[@]} -gt 0 ] && printf '%s\n' "${EB[@]}" >> "$API_OVERRIDE"
  if [ -n "${ENABLE_THINKING:-}" ]; then
    echo "      chat_template_kwargs:" >> "$API_OVERRIDE"
    echo "        enable_thinking: ${ENABLE_THINKING}" >> "$API_OVERRIDE"
  fi
fi

# STEP_LIMIT overrides mini-swe-agent's 250-turn default. ACM sets
# MAX_TURNS=999_999 (src/config.py) so episodes end on the context window or a
# final answer, never on a turn cap. A fixed cap also biases against the memory
# arms: memory exists to let the agent keep going, so the treatment is truncated
# more often than the control (A1 lost 3-18 instances to it, the memory arms
# 39-69). Written into the agent block of the override config.
# TASK_TIME_LIMIT (seconds) caps one task's wall time (mini-swe-agent
# wall_time_limit_seconds). Under harness v2.1 the run then submits its diff.
if [ -n "${STEP_LIMIT:-}" ] || [ -n "${TASK_TIME_LIMIT:-}" ]; then
  echo "agent:" >> "$API_OVERRIDE"
  [ -n "${STEP_LIMIT:-}" ] && echo "  step_limit: ${STEP_LIMIT}" >> "$API_OVERRIDE"
  [ -n "${TASK_TIME_LIMIT:-}" ] && echo "  wall_time_limit_seconds: ${TASK_TIME_LIMIT}" >> "$API_OVERRIDE"
fi

echo ">>> [driver] Model: $AGENT_MODEL_NAME | Slice: $SLICE | Workers: $WORKERS | Temperature: ${TEMPERATURE:-model default} | Max_tokens: ${MAX_TOKENS:-model default (uncapped)} | Output: $OUTPUT_DIR"
echo ">>> [driver] PASS_REASONING=${PASS_REASONING:-0} SEED=${SEED:-none} SEED_PER_STEP=${SEED_PER_STEP:-0} PREFIX_CACHE=${PREFIX_CACHE:-0}"
echo ">>> [driver] NO_INTERNET=${NO_INTERNET:-0} KEEP_TMP=${KEEP_TMP:-0} SUBMIT_STAGED=${SUBMIT_STAGED:-0} SALVAGE_FORMAT=${SALVAGE_FORMAT:-0} SALVAGE_CONTEXT=${SALVAGE_CONTEXT:-0} SAVE_OUTPUT_CAP=${SAVE_OUTPUT_CAP:-0}"
echo ">>> [driver] ANY_TOOL_RULE=${ANY_TOOL_RULE:-0} EDIT_TOOL=${EDIT_TOOL:-0}"
(
  source agent-venv/bin/activate
  export MSWEA_COST_TRACKING='ignore_errors'
  # Same-node localhost traffic — no proxy bypass needed, but harmless if set.
  export NO_PROXY="localhost,127.0.0.1"; export no_proxy="$NO_PROXY"
  if [ -n "${MEMORY_POLICY:-}" ] || [ -n "${MEMORY_POLICIES:-}" ]; then
    # B2 memory arm: drive via our MemoryAgent instead of stock mini-swe-agent.
    # The context cap is enforced by the vLLM server, so pass MAX_MODEL_LEN=32000
    # in --export for A1/A2/A3. MEMORY_POLICY = none | summarize | acm | acm_nudge | mask.
    # Instance selection. Prefer INSTANCE_FILE (a path to a comma/newline list):
    # sbatch --export is itself comma-separated, so an INSTANCE_IDS comma-list
    # passed through --export is truncated to its FIRST id (silent n=1 runs).
    # INSTANCE_FILE keeps the commas out of --export entirely.
    MEM_ID_ARGS=()
    MARKER_ARGS=(); [ "${MARKER_ALL_ARMS:-0}" = "1" ] && MARKER_ARGS=(--marker-all-arms)
    if [ -n "${INSTANCE_FILE:-}" ]; then
      MEM_ID_ARGS=(--instance-ids-file "$INSTANCE_FILE")
    elif [ -n "${INSTANCE_IDS:-}" ]; then
      MEM_ID_ARGS=(--instance-ids "$INSTANCE_IDS")
    fi
    run_policy() {  # $1 = policy, $2 = output dir, $3 = harness rules (dot-separated, or "manifest")
      RULES="${3:-${RULES:-}}" LITELLM_MODEL_REGISTRY_PATH=configs/registry.json \
      python scripts/run_memory_swebench.py \
        -m "$AGENT_MODEL_NAME" \
        -c swebench.yaml -c "$API_OVERRIDE" \
        --subset verified --split test --slice "$SLICE" "${MEM_ID_ARGS[@]}" \
        --environment-class singularity --workers "$WORKERS" \
        --memory-policy "$1" --harness "${HARNESS:-v1}" "${MARKER_ARGS[@]}" \
        --context-cap "${CONTEXT_CAP:-32000}" \
        --summarize-at "${SUMMARIZE_AT:-28000}" \
        --keep-last-k "${KEEP_LAST_K:-6}" --mask-window "${MASK_WINDOW:-10}" \
        --output "$2"
    }
    if [ -n "${MEMORY_POLICIES:-}" ]; then
      # PACK mode: every arm runs at once against this job's single vLLM server.
      # OUTPUT_DIR carries a literal @ARM@; each arm gets its own dir and log.
      PIDS=()
      # A token may carry harness rules: none:loop.gate (rules), none:manifest (replay rule),
      # none: (explicitly no rules). The dir and log names use '-' for ':'.
      for POL in ${MEMORY_POLICIES//+/ }; do
        ARM="${POL%%:*}"; RS=""; [[ "$POL" == *:* ]] && RS="${POL#*:}"
        PTAG="${POL//:/-}"; PTAG="${PTAG%-}"; [[ "$POL" == *: ]] && PTAG="${ARM}-norule"
        ODIR="${OUTPUT_DIR//@ARM@/$PTAG}"
        echo ">>> [pack] $POL -> $ODIR (log: logs/${SLURM_JOB_ID:-local}_${PTAG}.log)"
        run_policy "$ARM" "$ODIR" "$RS" > "logs/${SLURM_JOB_ID:-local}_${PTAG}.log" 2>&1 &
        PIDS+=($!)
      done
      RC=0; for P in "${PIDS[@]}"; do wait "$P" || RC=1; done
      echo ">>> [pack] all arms finished (rc=$RC)"
    else
      run_policy "$MEMORY_POLICY" "$OUTPUT_DIR"
    fi
  else
    LITELLM_MODEL_REGISTRY_PATH=configs/registry.json mini-extra swebench \
      -m "$AGENT_MODEL_NAME" \
      -c swebench.yaml -c "$API_OVERRIDE" \
      --subset verified --split test --slice "$SLICE" \
      --environment-class singularity --workers "$WORKERS" \
      --output "$OUTPUT_DIR/"
  fi
)

echo ""
echo ">>> Done. Predictions at $OUTPUT_DIR/preds.json"
