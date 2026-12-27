# Adaptive Plan

_This file tracks our current approach and evolves as we learn more._

---

## Phase: MVP1

### Goal
Benchmark open-source LLM agents on popular coding benchmarks and report results. All runs executed on Hyak (UW Klone HPC cluster) via Slurm jobs.

### Infrastructure
- **Cluster**: Hyak Klone (`klone.hyak.uw.edu`)
- **Account**: `stf`
- **GPU Partition**: `gpu-l40s` (48 GB VRAM, L40S)
- **Project dir**: `/gscratch/scrubbed/$USER/benchmarking-code-llms`
- **Python**: 3.12 via `uv`
- **All caches**: `/gscratch/scrubbed/$USER/.cache/{uv,huggingface,torch}`
- **All runs**: via `sbatch` or `salloc` — never on the login node
- See `HYAK_CHEATSHEET.md` for full reference

### Benchmarks (in planned execution order)

| # | Benchmark | Complexity | Status |
|---|-----------|------------|--------|
| 1 | LiveCodeBench v6 | Low | 🔄 In Progress |
| 2 | SciCode | Low-Medium | Pending |
| 3 | Terminal-Bench v2 | Medium | Pending |
| 4 | Terminal-Bench Hard | Medium | Pending |
| 5 | SWE-Bench Verified | High | Pending |
| 6 | SWE-Bench Pro | High | Pending |
| 7 | SWE-Bench CL | High | Pending |

---

## LiveCodeBench v6 — Setup Plan

### What it is
Competitive programming problems (LeetCode/AtCoder/Codeforces) released after model training cutoffs. v6 has ~1055 problems (May 2023–Apr 2025). Evaluation = code generation → execute against hidden test cases → pass@1.

### Setup Steps
- [ ] Clone LiveCodeBench repo into `/gscratch/scrubbed/$USER/benchmarking-code-llms`
- [ ] Write `pyproject.toml` and set up `uv` env with LiveCodeBench dependencies
- [ ] Decide which models to evaluate
- [ ] Pre-warm model downloads via interactive `salloc` session
- [ ] Write Slurm batch script for evaluation runs
- [ ] Run smoke test on 1–2 problems before full eval

### Models

All models are MoE or large dense — use quantized checkpoints, all fit on L40S (48 GB).

| # | Model | Params | Org | HF Checkpoint | Quant | Est. VRAM |
|---|-------|--------|-----|---------------|-------|-----------|
| 1 | Qwen3.6 | 35B-A3B | Alibaba | `Qwen/Qwen3.6-35B-A3B-FP8` | FP8 (official) | ~35 GB |
| 2 | North Mini Code | 30B-A3B | Cohere | `CohereLabs/North-Mini-Code-1.0-w4a16` | W4A16 (official) | ~20 GB |
| 3 | Devstral Small 2 | 24B Dense | Mistral | `mistralai/Devstral-Small-2-24B-Instruct-2512` | BF16 (load as-is) | ~48 GB ⚠️ tight — may need INT8 |
| 4 | Poolside Laguna XS.2 | 33B-A3B | Poolside | `poolside/Laguna-XS.2-NVFP4` | NVFP4 (official) | ~12 GB |
| 5 | Gemma4 | 26B-A4B | Google | `google/gemma-4-26B-A4B-it` | BF16 or INT4 | TBD |

### Inference Engine
- **vLLM ≥ 0.8** for all models (FP8 + NVFP4 support requires recent version)
- `--n 1 --temperature 0` for greedy pass@1

### LMStyle assignments (in lm_styles.py)
- Qwen3.6 → `QwQ` (thinking-capable Qwen format)
- North Mini Code, Devstral, Poolside, Gemma4 → `LLaMa3` (initial approximation; tune if needed)

### Python version
- **3.11** for LCB venv (LCB's own recommendation; differs from other projects using 3.12)

### Scripts created
| Script | Purpose |
|--------|---------|
| `scripts/setup_lcb.sh` | One-time: clone LCB, dirs, apply patch, create .env |
| `scripts/install_venv.sh` | Run inside `salloc`: create venv, install LCB + vLLM |
| `scripts/prewarm_models.slurm` | Pre-download all 5 model checkpoints |
| `scripts/eval_lcb_v6.slurm` | Parametric eval job (pass `MODEL_NAME` via `--export`) |
| `scripts/submit_all_models.sh` | Submit all 5 eval jobs at once |
| `lcb_patch/lm_styles_additions.py` | Model definitions for LCB |
| `lcb_patch/apply_patch.py` | Inserts our models into LCB's lm_styles.py |

### Setup Steps
- [x] Decide benchmarks and models
- [x] Confirm quantization strategy
- [x] Create LCB lm_styles patch
- [x] Write Slurm scripts
- [x] Run `setup_lcb.sh` on Hyak login node
- [x] Run `install_venv.sh` inside salloc on gpu-l40s
- [ ] Run `prewarm_models.slurm` to cache model weights
- [ ] Smoke test: single model, 5 problems (currently debugging transformers/vLLM version compat for qwen3_5_moe arch)
- [ ] Submit full eval with `submit_all_models.sh`

---

## Baseline Matrix — Next Phase

Goal end-state is an agent + memory contribution. To get there without overshooting,
we climb one rung at a time and only add complexity where a benchmark's own design
makes it informative:

1. **B0 — Zero-shot, no agent, no memory (native harness)**: single prompt → single
   generation → grade. Cheapest, always run first per benchmark.
2. **B1 — Agent (ReAct-style loop), no memory**: model gets tools (execute code,
   run tests, read files) and can iterate within one episode, but starts fresh
   every episode. Isolates "does agentic iteration help" before we ask "does
   memory on top of that help."
3. **B2 — Agent + memory** (the actual contribution, not a baseline): deferred
   until B0/B1 are solid on at least one benchmark.

Not every benchmark supports every rung — don't force a zero-shot mode onto a
benchmark that's inherently agentic (Terminal-Bench), and don't hand-roll a ReAct
loop where the benchmark already ships one (LCB self-repair).

| Benchmark | B0 zero-shot | B1 agent, no-memory | Notes |
|---|---|---|---|
| LiveCodeBench v6 | 🔄 in progress (current work) | Cheap add-on: LCB's built-in `selfrepair` scenario (generate → run tests → fix) — near-zero extra engineering, do this before building any custom agent scaffold | Best place to validate "agent, no-memory" cheaply |
| SciCode | Same harness pattern as LCB, low marginal cost once LCB pipeline works | Defer — low value, redundant with LCB self-repair signal | Not a priority for agent baseline |
| Terminal-Bench v2 | N/A — benchmark is inherently agentic, no meaningful zero-shot mode | Required — use official harness/adapter (e.g. Terminus) | Skip straight to B1 |
| Terminal-Bench Hard | N/A | Reuse same harness validated on v2 | Just a harder task subset |
| SWE-Bench Verified | Direct patch generation (Agentless-style, no tool loop) — cheap | mini-swe-agent or SWE-agent, no memory | Best 2×2 candidate: only benchmark where both B0 and B1 are well-precedented and cheap enough to run both |
| SWE-Bench Pro | Defer until Verified pipeline (both B0 and B1) is proven | Defer, reuse Verified's harness once validated | Don't duplicate engineering effort across SWE-Bench variants |
| SWE-Bench CL | Defer | Defer | Explicitly a continual-learning benchmark — natural home for the eventual B2 (agent + memory) experiment, not a near-term baseline |

### SWE-Bench Verified B1 — ACTIVE TRACK (Jul 2026 wk2)

**LCB is paused** — do not touch its code/scripts until this pipeline works.
The `VLLM_USE_FLASHINFER_SAMPLER=0` fix is already committed to the LCB scripts;
resuming LCB later is just `sbatch scripts/smoke_test_lcb.slurm`.

Tooling decision: **mini-swe-agent** (not AdaMEM's repo). It is the canonical
~100-line no-memory agent for SWE-Bench Verified, runs against any
OpenAI-compatible endpoint via litellm, supports Apptainer/Singularity (Hyak has
no Docker), and is the natural fork point for the later memory variant. AdaMEM's
repo stays a design reference for B2's memory read/write structure only.

Pipeline (prove end-to-end before scaling):
1. `scripts/serve_vllm.slurm`: `vllm serve <model>` on an L40S node → OpenAI API
   (includes `VLLM_USE_FLASHINFER_SAMPLER=0` so no FlashInfer nvcc JIT).
2. Separate small venv (`agent-venv`, py3.12), `pip install mini-swe-agent`.
3. Verify Apptainer/Singularity works on a compute node (`apptainer --version`,
   pull one SWE-Bench instance image) — the known unknown on Hyak.
4. Smoke: mini-extra swebench, **3 instances**, model = served endpoint,
   environment = singularity. Success = 3 patch predictions emitted.
5. Score smoke predictions via `sb-cli` (hosted eval — no local Docker harness).
6. Only then: full Verified run; start with 1 model, expand to top 2–3.

**Sequencing / compute discipline:**
- Finish LCB v6 zero-shot (B0) across all 5 models first — in progress.
- Add LCB `selfrepair` (B1) using the same 5 models — reuses the harness we already
  have running, no new scaffold needed. This is the fastest signal on whether
  agentic iteration matters before investing in SWE-Bench/Terminal-Bench agents.
- Before running any agent baseline (B1) on SWE-Bench or Terminal-Bench, narrow to
  the top 2–3 models from LCB zero-shot results rather than all 5 — 5 models × 2
  baseline types × several benchmarks on a single-GPU L40S queue is more compute
  than we need to make the point. Expand back to all 5 only if time/compute allow.
- SciCode, SWE-Bench Pro, and SWE-Bench CL are explicitly deferred, not dropped —
  revisit once the Verified pipeline (B0 + B1) is proven out.

### Status as of end of Jul 12 2026 session — resume here

Progress: steps 1–4 above are mostly done. vLLM server is confirmed serving
correctly (curl to `/v1/chat/completions` returns a valid completion). Config
plumbing for mini-swe-agent is solved: use **two file-based `-c` configs**
(`-c swebench.yaml -c api_override.yaml`), NOT inline `-c key=value` — inline
overrides hit an unexplained click argument-parsing bug. `api_override.yaml`:
```yaml
model:
  model_kwargs:
    api_base: http://<node>:8000/v1
```
Model prefix is `hosted_vllm/<model>` (litellm's dedicated self-hosted-vLLM
provider), not `openai/<model>`. Needs `LITELLM_MODEL_REGISTRY_PATH=registry.json`
pointing at a small JSON file so litellm doesn't choke on an unrecognized
model's cost lookup (see any recent smoke_run*/ for the exact registry.json
used). `agent-venv` also needed `pip install fastapi 'litellm[proxy]'` —
litellm's `completion()` eagerly imports MCP/proxy-server code that needs
these even for plain non-proxy usage.

**Bugs fixed and now baked into `scripts/serve_vllm.slurm`** (pull picks these up):
- FlashInfer nvcc JIT / sampler → `VLLM_USE_FLASHINFER_SAMPLER=0`
- flashinfer-python/cubin version mismatch → `FLASHINFER_DISABLE_VERSION_CHECK=1`
- KV cache OOM at full 262K context → `--max-model-len 65536`
- `prometheus-fastapi-instrumentator` incompatible with newer starlette
  (`_IncludedRouter` AttributeError on every request) → upgraded in-script
- Tool-calling 400 error (`"auto" tool choice requires --enable-auto-tool-choice
  and --tool-call-parser`) → added both flags, `TOOL_CALL_PARSER` defaults to
  `"hermes"` (common vLLM parser for Qwen-family models)

### Status as of Jul 13 2026 session — B1 smoke test SUCCEEDED (3/3 Submitted)

**RESOLVED — tool-call-parser.** `"hermes"` was wrong. vLLM's `--help` output
changed to a grouped format in this version (`vllm serve --help=<flag or
ConfigGroup>`, e.g. `vllm serve --help=tool-call-parser` to see valid choices —
plain `--help` only lists group names now). Qwen3.6 emits tool calls as
`<tool_call>\n<function=NAME>\n<parameter=KEY>value</parameter>\n</function>\n</tool_call>`
— confirmed by diffing a failing trajectory's raw model output against vLLM's
tool-parser source (`vllm/tool_parsers/qwen3coder_tool_parser.py` hardcodes
these exact sentinel tokens: `tool_call_start_token="<tool_call>"`,
`tool_call_prefix="<function="`). `hermes` expects a JSON-blob format instead,
so it silently failed to populate `tool_calls` (left it `null`, dumped the raw
tags into `content`), which mini-swe-agent correctly read as "no tool call" and
gave up after 3 consecutive failures → `RepeatedFormatError`. Fixed:
`TOOL_CALL_PARSER` default in `scripts/serve_vllm.slurm` is now `qwen3_coder`.
(`qwen3_xml` was the other candidate with a similar tag shape but delegates to
a generic `StreamingXMLToolCallParser` — not a literal match, ruled out.)

**RESOLVED — stray 404 noise.** After restarting with the new parser, the
server log showed a burst of `The model \`Qwen/Qwen3.5-27B\` does not exist`
404s. Traced the source IP to `klone-dip1` (a shared Hyak gateway node, not a
compute node under our control) — `squeue --me` confirmed no stray job of ours
was running. This is unrelated cluster crosstalk through shared proxy
infrastructure (same family of issue as the earlier Squid-proxy weirdness),
safe to ignore/filter with `grep -v "Qwen3.5-27B"` when reading server logs.

**RESOLVED — Apptainer/Singularity.** Previously unverified; now confirmed
working end-to-end — `smoke_run10/` built and ran real Singularity sandboxes
for all 3 SWE-Bench Verified instances (astropy-12907, astropy-13033,
astropy-13236) through many agent steps each.

**Result:** `smoke_run10/` — 3/3 instances finished with `Exit Status:
Submitted` (real patches generated via the `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
flow, not crashes). This is the first fully-working pass of the B1 pipeline.

**RESOLVED — scoring via `sb-cli`.** `pip install sb-cli`, `sb-cli gen-api-key
<email>` → verify code from email via `sb-cli verify-api-key <code>` →
`export SWEBENCH_API_KEY=<key>`. mini-swe-agent's swebench runner already
writes a ready-to-submit `preds.json` at the top of the output dir (no
conversion needed). One doc/reality mismatch hit along the way: the docs page
implied `swe-bench_verified` only supports `--split dev`, but the live API
rejected that (`Invalid split: dev — must be one of ['test']`) — `test` is
actually correct (and is the only split Verified has upstream anyway). Working
command:
```bash
sb-cli submit swe-bench_verified test \
  --predictions_path smoke_run10/preds.json --run_id smoke_run10 \
  --instance_ids astropy__astropy-12907,astropy__astropy-13033,astropy__astropy-13236
```

**Result: `smoke_run10` scored 0/3 resolved** (`Successful runs: 0, Failed
runs: 3, Errors: 0` — evaluation itself ran cleanly, the patches just didn't
fix the issues). Full report: `sb-cli-reports/swe-bench_verified__test__smoke_run10.json`.
n=3 is not statistically meaningful on its own (real per-model Verified
resolve rates are rarely near 0%) — next step is reading the per-instance
report detail to see *why* each failed (patch didn't apply vs. tests still
fail vs. wrong fix) before deciding whether this points at a real prompting/
model issue or is just small-sample noise.

**This closes out the "prove the B1 pipeline end-to-end" goal** — vLLM
serving, tool-call parsing, Singularity sandboxing, patch generation, and
sb-cli scoring are all now confirmed working. Remaining before scaling up:
diagnose the 0/3 result, then move to a larger instance count (plan step 6).

**Resume steps on Hyak (once continuing):**
```bash
cd /gscratch/scrubbed/$USER/benchmarking-code-llms
squeue --me   # confirm vllm_serve job still alive, get node
# if not alive: sbatch scripts/serve_vllm.slurm, wait for Uvicorn line, update api_override.yaml
source agent-venv/bin/activate
export MSWEA_COST_TRACKING='ignore_errors'
export SWEBENCH_API_KEY=<key>   # from sb-cli gen-api-key, saved to ~/.bashrc or ~/.zshrc
python3 -m json.tool sb-cli-reports/swe-bench_verified__test__smoke_run10.json | less
```

### Status as of Jul 14 2026 session — scaling to 20 instances × 2 models

Pivoted from the original "narrow to top 2-3 models via LCB zero-shot first"
sequencing (LCB B0 is still paused/incomplete) to a pragmatic call: run
Qwen3.6 + one second model at 20 instances each, in parallel, ahead of an
advisor standup. Documenting the deviation here since it's not data-driven —
just a deadline-driven scope call.

**Second model: Gemma4 26B-A4B** (`google/gemma-4-26B-A4B-it`), not Poolside
Laguna XS.2 as originally planned — Poolside's server died on both `gpu-l40s`
and `ckpt-g2` without a clear error in the logs (likely preemption/node
contention, never fully diagnosed — deprioritized once Gemma4 became the
target). Two new Gemma4-specific fixes went into `scripts/serve_vllm.slurm`:

- **`QUANTIZATION` flag** — Gemma4's cached checkpoint is native/unquantized
  (~49GB on disk), which doesn't fit a 48GB L40S at all. Added
  `--quantization fp8` (vLLM's on-the-fly FP8 conversion, supported natively
  on Ada Lovelace GPUs) via a new parameterized `QUANTIZATION` env var
  (empty/no-op by default so it doesn't affect Qwen/Poolside's pre-quantized
  checkpoints).
- **`MAX_NUM_BATCHED_TOKENS` flag** — Gemma4 is multimodal, which forces vLLM
  to disable chunked MM input; this requires the scheduler's per-step token
  budget to be ≥ the model's max tokens-per-multimodal-item (2496), but
  vLLM's default (2048) is under that, causing a hard startup `ValueError`.
  Added a parameterized flag, set to 4096 for Gemma4.
- **Tool-call parser**: `gemma4` — an exact family-matched name in vLLM's
  parser list (same discovery as `qwen3_coder`/`poolside_v1` earlier),
  applied directly instead of repeating the `hermes`-guessing mistake.

**Hyak/Slurm lessons (also added to `HYAK_CHEATSHEET.md`):** `stf` is the
*account*, not a partition — `sinfo -p stf` returns nothing; the real
partition is `gpu-l40s` (`-A stf -p gpu-l40s`). Partition-level GPU-type
availability is per-node and shifts fast — `sinfo -p <partition> -N -o "%N %T
%G"` shows live per-node state/GPU-type, worth checking before submitting
rather than trusting a stale `hyakalloc` snapshot. A `PD` reason of "Nodes
required for job are DOWN, DRAINED or reserved for jobs in higher priority
partitions" on `ckpt-g2` isn't necessarily a dead end — a job can still land
and run for several minutes before dying with `sacct` state `PREEMPTED`
(check `sacct -j <id> --format=State,ExitCode,Elapsed` to distinguish real
crashes from preemption). Running two of our own jobs on the *same* partition
concurrently is fine (`cpu-g2` ran both models' agent drivers simultaneously
without conflict) — a `PD` reason of `AssocGrpCpuLimit` is an account-wide
CPU quota being hit, not a same-partition restriction; switching to a
partition with more free headroom (per `hyakalloc`) resolved it.

**Known limitation surfaced mid-run:** Qwen's 20-instance run hit a
`ContextWindowExceededError` on at least one instance (trajectory grew past
the `65536`-token cap set for KV-cache-budget reasons). Not a bug — a
real tradeoff between context length and KV-cache headroom on a 48GB card.
mini-swe-agent handles it gracefully (marks that instance as an error,
continues the run) — worth noting as a caveat in reported resolve rates
rather than something to fix under tonight's time constraint.

**Current state (all 4 jobs running in parallel):** Qwen3.6 vLLM server
(`ckpt-all`), Qwen3.6 agent driver × 20 instances (`cpu-g2`, `run_qwen_20/`),
Gemma4 vLLM server (`gpu-l40s`), Gemma4 agent driver × 20 instances
(`cpu-g2`, `run_gemma4_20/`). Results pending — score both via `sb-cli
submit swe-bench_verified test` once complete, same pattern as `smoke_run10`.

### Results: 20 instances × 2 models — both 0/20 resolved

| Model | Submitted | ContextWindowExceeded | RepeatedFormatError | ServiceUnavailable | Resolved |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B-FP8 | 16 | 3 | 0 | 1 | **0/20** |
| Gemma4-26B-A4B (fp8 on load) | 11 | 3 | 6 | 0 | **0/20** |

`sb-cli` reports (`sb-cli-reports/swe-bench_verified__test__run_{qwen,gemma4}_20.json`)
both show `error_instances: 0` — evaluations ran cleanly; the patches simply
didn't resolve. Note the schema is not as useful as hoped: `resolved_ids`,
`unresolved_ids` and `error_ids` are all empty while `failed_ids` is a
catch-all, so the report cannot distinguish "patch didn't apply" from "patch
applied but tests failed". Also `completed_ids: []` is not a problem — in this
schema it tracks *resolved* outcomes, not "evaluation finished".

### RCA of the 0/40 (read all 40 trajectories)

Three distinct failure classes, only one of which is about model capability:

1. **Model capability — "plausible but not exact" (the real signal).** All 16
   Qwen `Submitted` trajectories are small, targeted diffs (4–72 changed lines,
   1–3 files) in the correct file for the PR description. Most show genuine
   self-verification: the agent writes reproduction/edge-case scripts and gets
   passing output before submitting (e.g. `astropy-7166` tested properties,
   static/classmethods, multiple inheritance, magic and private methods — all
   passing — then still failed the hidden tests). Effort scaled sensibly with
   difficulty (26–77 API calls). Gemma4's 11 `Submitted` look equivalent, and
   independently reached the *same* root-cause diagnosis as Qwen on
   `astropy-12907` (`_cstack` mishandling ndarray args) — a good cross-model
   consistency check. This is not a floundering agent; it is careful work that
   misses SWE-Bench's exact-match bar against a withheld test patch.
2. **Infra — `ContextWindowExceededError` (3 per model).** Purely our 65,536
   cap. `astropy-13398`'s trajectory had correctly diagnosed the root cause and
   was mid-fix when cut off. `astropy-13579` failed this way for *both* models,
   confirming it tracks instance difficulty (more steps -> more accumulated
   context, since a no-memory agent re-sends the whole trajectory each turn),
   not a per-model quirk. Undercounts true capability, worst on hardest tasks.
3. **Gemma4-specific — `RepeatedFormatError` (6/20, 30%).** Two sub-patterns:
   (a) `finish_reason=length` — the model hit the per-turn *output* token limit
   before emitting a tool call, then looped on retries (`astropy-13453` ballooned
   to 172 API calls / 343 messages); (b) "No tool calls found". Likely common
   cause: Gemma4 leaks literal `<|channel>thought <channel|>` reasoning tags
   into `content` (visible even in its successful trajectories), eating the
   output budget before reaching the tool call. Fixable — raise Gemma4's
   per-turn output budget and/or find a vLLM reasoning-parser for that channel
   format (same class of fix as `qwen3_coder` was for tool calls). Not evidence
   Gemma4 is the weaker model.

**Calibration vs. Qwen's published 73.4% on SWE-Bench Verified.** Not a
like-for-like target and we should not present it as one: that number uses
temp=1.0/top_p=0.95 and a 200K context (reporting a single score at high
temperature implies multiple samples per instance, i.e. far more compute per
task than our single rollout), and vendor numbers come from heavily-engineered
scaffolds. Our harness is deliberately minimal `mini-swe-agent` (~100-line ReAct
loop, raw bash) — which is exactly why the official mini-swe-agent leaderboard
reports much lower numbers than vendor blogs for the same models. The project
goal is an internally-consistent B0/B1/B2 ladder under one fixed harness so the
memory contribution is attributable to memory, not scaffold sophistication.

**Sampling config finding:** neither `api_override.yaml` nor the agent's saved
config sets `temperature`/`top_p`, so requests fell through to the OpenAI-API
default vLLM follows (1.0) — our runs were probably *not* greedy/deterministic.
Decide explicitly before the next run (set `temperature: 0` for a clean
single-shot capability measurement, or keep ~1.0 to stay near the blog's
regime) and record the choice. Also confirmed not the bottleneck:
`step_limit: 250` (max observed 172) and `cost_limit: 3.0` (zero-cost registry).

`--workers` verified as genuine concurrency: mini-swe-agent uses a real
`ThreadPoolExecutor(max_workers=...)`, and the heavy work is I/O-bound (HTTP to
vLLM, Singularity subprocesses), so the GIL isn't a limiter. Measured
throughput ~53 min for 5 instances at 4 workers (~3.5 h for 20) — well short of
4x linear, consistent with contention for the single GPU's KV cache.

### Environment rebuild incident (Jul 21) — and the fixes it forced

`rm -rf .venv && uv sync` **destroyed the working environment.** The venv that
had served Qwen3.6 all along was hand-assembled through many interactive pip
commands that were never recorded in `uv.lock`/`install_venv.sh`, so the
rebuild faithfully reinstalled the *original broken* pin set — silently
reverting vLLM 0.21.0 -> 0.8.4 (no `qwen3_5_moe` support, incompatible
fastapi/starlette). The trigger was real filesystem corruption from the 10 GB
home-quota being exhausted (105 GB of duplicate HF model caches in
`~/.cache/huggingface`, orphaned copies of models that were already correctly
cached on scratch): it corrupted the uv package cache, the Python 3.11
interpreter itself (`ModuleNotFoundError: No module named 'encodings'`), and
eventually the git object database (54 `git fsck` errors; fixed by re-cloning
and moving the working tree across, keeping `LiveCodeBench/.venv` intact).

Fixes now captured in `scripts/install_venv.sh` and `requirements-working.txt`
(a `pip freeze` of the known-good env — **re-run it after any interactive fix**):
- `vllm==0.21.0` pinned, `--only-binary=:all:` (source build fails on the
  llguidance/`alloca` Rust crate). It pulls compatible torch 2.11.0 itself.
- `nvidia-cuda-nvcc` — nvcc was simply **absent** from the rebuilt venv
  (`cu13/bin/` empty). This also retires an old red herring: the original LCB
  "CUDA_HOME doesn't propagate into vLLM's spawned EngineCore" theory was
  wrong — the error message printed the fully-resolved path, so propagation
  worked; the file just wasn't there. (Package name note: `nvidia-cuda-nvcc-cu13`
  is deprecated and fails by design.)
- `nvidia-cuda-cccl` — supplies `<nv/target>`; without it any CUDA C++ compile
  fails inside `cuda_fp16.h`.
- Unversioned `libcudart.so`/`libnvrtc.so` symlinks in `cu13/lib` (pip ships
  versioned-only) for link-time, plus `LD_LIBRARY_PATH="$CUDA_HOME/lib"` in
  `serve_vllm.slurm` for run-time.
- Removed the unconditional `pip install --upgrade prometheus-fastapi-instrumentator`
  from `serve_vllm.slurm` (now behind `SKIP_PROM_UPGRADE`, default skip): on a
  fresh consistent venv it *causes* breakage by pulling starlette>=1.0 past
  fastapi's `<0.47` pin.

### Context-window fix: `--kv-cache-dtype fp8` (validated)

New `KV_CACHE_DTYPE` and `MAX_NUM_BATCHED_TOKENS` (Gemma4 multimodal) knobs in
`serve_vllm.slurm`. `KV_CACHE_DTYPE=fp8` + `MAX_MODEL_LEN=131072` starts
cleanly on a 48 GB L40S — roughly halves KV-cache bytes per token, doubling
usable context on the same card. Note this is orthogonal to `--quantization`
(weights). Caveat learned the hard way: a clean *startup* proves nothing here —
the fp8 prefill kernel is JIT-compiled on the **first real request**, so always
smoke-test with a curl before trusting a run.

### H200 unlocked (DeepGEMM built)

Serving Qwen3.6's pre-quantized FP8 checkpoint on Hopper needs DeepGEMM
(`FlashInferFp8DeepGEMMDynamicBlockScaledKernel`); without it weight loading
hard-fails. `pip install deep_gemm` cannot work (PyPI sdist omits its vendored
CUTLASS submodule). Working route: vLLM's own
`tools/install_deepgemm.sh` (clones `--recursive` at a pinned commit), run
inside an allocation with `module load gcc` (GCC 9+; unavailable on login
nodes) after the nvcc/cccl/symlink fixes above. A cheap `cpu-g2` allocation
suffices — the build needs no GPU. Now wired into `install_venv.sh` behind
`BUILD_DEEPGEMM=1`. Worth the effort strategically: the H200 nodes sit
**idle** while every l40/l40s node is GPU-saturated, precisely because most
users hit this software wall.

### Hyak scheduling notes (Jul 21–25)

- `sinfo` `mixed` means *some* resource free, not free GPUs — check
  `sinfo -p <part> -N -O NodeList:12,StateCompact:8,Gres:14,GresUsed:22`.
  `GresUsed ... IDX:0-7` = all 8 GPUs taken; `IDX:N/A` = none taken. Every
  "mixed" l40/l40s node was in fact GPU-saturated.
- Heavy usage depresses fair-share priority account-wide; jobs then sit at
  `Reason=Priority` even beside genuinely idle nodes, and submitting *more*
  tickets makes it worse. `squeue --start -j <id>` gives a real scheduled
  start time once backfill plans the job.
- Queueing several of our own jobs at once can self-block: four pending
  8-CPU servers tripped `AssocGrpCpuLimit`, which flipped back to
  `AssocGrpGRES` as soon as two were cancelled.
- `--partition=compute` has no GPUs at all — `--gpus=...` there fails
  instantly with "Requested node configuration is not available".

---

## MVP2 status — Tillicum, wider run (Aug 9 2026)

Migration to Tillicum (on-demand H200, no preemption) complete and validated
end-to-end: full-weights `Qwen/Qwen3.6-35B-A3B` (BF16, native context) serves
and drives SWE-Bench Verified in one combined GPU job
(`scripts/serve_and_run_swebench.slurm`). First scored run
(`run_qwen_20_216375`) = 0/20 (0/12 on fair shots) — see report.md.

**Next: wider run to test whether 0 is astropy-specific or general.** Design:
- **Native context** (default now — omit `MAX_MODEL_LEN`), so no more
  `ContextWindowExceededError` truncations.
- **Larger, multi-repo slice** — slice `0:20` is all astropy; `0:100` spans
  astropy + django, a real diversity step.
- **Workers + horizontal split for speed** — `WORKERS=8` per job (matches
  Tillicum's 8-CPU-per-GPU cap; agent workers are container/test-execution
  bound, so ~1 CPU/worker), and split the range across N parallel single-GPU
  jobs (on-demand access makes this free of queueing). ~4x wall-clock speedup
  per 4-way split, at ~1.6x GPU-hour cost — merge the per-job `preds.json`
  before scoring.

Open follow-ups: the `14508` "No patch.txt found" patch-prefix corruption
(mini-swe-agent submission handling) and the `14369` malformed-diff case —
both silently convert good work into scoring failures; worth fixing before
large runs so the resolve rate isn't artificially depressed.

---

## MVP2 — sb-cli was broken; switched to local Docker scoring (Aug 20 2026)

**All prior 0% resolve-rate numbers are retracted** — see `report.md`'s "Aug
20 2026" correction. sb-cli's hosted evaluator has been returning
`completed_instances: 0` on every submission since before we ever used it (a
known, unresolved outage the maintainers have stopped fixing). Advisor
feedback ("verify the harness isn't reading an empty/wrong prediction file
before concluding the model is bad") prompted the re-check that found this.

**New scoring path**: local `swebench` harness via Docker on the Mac
(Colima, disk-capped, gitignored `eval-venv`/`local_eval`), generation
unchanged (Tillicum GPUs). `scripts/install_eval_venv.sh` (one-time) +
`scripts/run_local_eval.sh <preds.json> <run_id> [workers]`. Two format/
platform gaps fixed along the way (see `report.md` for detail): predictions
need an inline `instance_id` per entry for the official harness, and Docker
Hub's SWE-bench images need `--platform linux/amd64` pre-pulled explicitly on
Apple Silicon (no arm64 manifest, and swebench's own pull call is
platform-less).

**Status**: `run_qwen_20_216375` re-scored → **10/20 (50%)**, 10/13 (77%) on
patches that actually ran. `run_qwen_100` and `run_qwen_temp1_b_222103`
re-scoring in progress — do not cite their old sb-cli numbers.

**Immediate next steps:**
1. Finish re-scoring `run_qwen_100` (99 instances, astropy+django) and
   `run_qwen_temp1_b_222103` (25 django, temp=1.0) via the local harness.
2. Redo the trajectory-analysis narrative in `report.md` ("plausible but not
   exact") against real resolved/unresolved labels, not eyeballed diffs —
   the one concrete case cited there (`astropy-7166`) turned out to actually
   resolve.
3. Re-open the temp=0 vs temp=1.0 comparison once both are correctly scored —
   the original motivation (temp=0 → greedy-decoding loops → step-limit
   failures) is still untested against real numbers.
4. Advisor's third item — try a 9B model — is next once the scoring pipeline
   is trusted end-to-end; no point running a new comparison through a scorer
   we just found broken.
5. `local-eval-reports/` is the new source of truth going forward; keep
   `sb-cli-reports/` around for the record but don't score anything new
   through sb-cli until swe-bench/sb-cli#27 is actually fixed upstream.

**Local Docker scoring on this Mac is paused (disk), not abandoned.** The
read-only eval images alone for astropy+django (`run_qwen_100`) filled the
entire 28GB Colima VM cap; the writable per-container overlay each running
instance additionally needs then had zero room, so all 46 already-cached
instances failed to even start ("no space left on device"). Growing the VM
disk further would have pushed the Mac's free space into single digits, so we
tore the VM down and restored baseline (~41GB free) instead of pushing
through. `run_qwen_20_216375` (all-astropy, smaller image footprint) is the
one run that fit and is now correctly scored (10/20).

## MVP2 — Apptainer scoring on Klone (primary path, Aug 20 2026)

**Decision: move scoring to Klone + Apptainer**, not a cloud VM. Reasoning: the
Mac/Docker disk wall is fundamental (SWE-bench's own guide asks for ~120GB
resident images; Docker Desktop's guide confirms disk, not RAM, is the
constraint). Klone has Apptainer (no Docker daemon needed), allows CPU-only
jobs (Tillicum does not), has huge `/gscratch/scrubbed`, and its nodes are
x86_64 so the `sweb.eval.x86_64.*` images run natively (no QEMU, no
`--platform` hack the Mac's M3 needed).

**Key architectural point that makes it fit**: `apptainer pull docker://…`
flattens all layers into one standalone SIF — it LOSES Docker's cross-instance
layer sharing, so keeping all 124 `.sif`s resident would be *worse* than Docker
(~250GB). Therefore **pull-and-delete per instance is load-bearing**, not a
nicety: peak disk = 1 `.sif` (~2GB) + a per-instance writable overlay. Writes
go through `--fakeroot` (images run as root; `git apply` must modify root-owned
`/testbed` files) + a per-instance ext3 `--overlay` (disk-backed, sparse,
deleted after; `--writable-tmpfs` is a selectable fallback but its size is
apptainer.conf-capped and may be too small).

**We do NOT reimplement grading** — the runner imports and calls
`swebench.harness.utils.make_test_spec` + `swebench.harness.grading.get_eval_report`
directly, so resolved/unresolved is SWE-bench's own code. Only the container
backend (Docker→Apptainer) is swapped.

New files: `scripts/run_apptainer_eval.py` (orchestrator),
`scripts/run_apptainer_eval.slurm` (CPU-only Klone job, defaults to `ckpt-all`
— 1024 idle CPUs, and the runner is resumable so preemption just means
resubmit), `scripts/install_klone_eval_venv.sh` (one-time login-node setup:
`swebench` venv + pre-cache the Verified dataset).

**Run order (user pulls code on Klone, then):**
```bash
# one-time, on a Klone LOGIN node:
bash scripts/install_klone_eval_venv.sh

# 1) validate on the 20-subset first (astropy; already 10/20 via Mac/Docker —
#    this cross-checks the Apptainer path against a known-good number):
sbatch --export=PREDS=runs/run_qwen_20_216375/preds.json,RUN_ID=run_qwen_20_216375 \
  scripts/run_apptainer_eval.slurm

# 2) then the 100-subset (astropy+django) — the run Docker couldn't fit:
sbatch --export=PREDS=runs/run_qwen_100_merged.json,RUN_ID=run_qwen_100 \
  scripts/run_apptainer_eval.slurm
```
First-instance validation gate: confirm `--fakeroot` + `--overlay` actually
apply the patch and run tests on Klone's apptainer (the one unknown). If
`run_qwen_20_216375` reproduces ~10/20, the path is trusted; scale to 100, then
`run_qwen_temp1_b_222103` (temp=1.0) and the 9B model.

---

## Phase B2 — Memory management study (design, Sep 20 2026)

Pivot from the B1 baseline (done: 3-model 125-instance comparison) to the actual
contribution — agent memory management — using the **ACM paper** (Agentic Context
Management, arXiv:2607.23809) as the reference point in the design space.

### Reference-artifact situation (decided)
ACM open-sourced **BrowseComp-Plus only**: method code (`src/history.py`,
`runner.py`, `prompts.py`), rollouts (`react/` + `memtool/` modes), and 3
distilled Qwen3.5-9B checkpoints. **Nothing SWE-Bench** — no code, rollouts, or
model — so their SWE-Bench number is *not independently reproducible*. Decision:
don't chase their number; **reimplement the mechanism on our own SWE-Bench
harness** and study it. Skipping analysis of the released BCP rollouts (browsing,
not code — low transfer to our question). Email authors for SWE-Bench artifacts
in parallel (advisor cc), non-blocking.

### The mechanism vs. the method (key distinction)
- **Mechanism (scaffold, no training):** two agent tools — `manage_context`
  (parameterless; compresses everything since the last call, a *separate
  summarizer LLM* writes a `<memory>` summary tagged `[summary_id]`, originals
  archived to disk) and `query_memory` (retrieve an archived summary's originals
  by id) — plus `[CURRENT CONTEXT TOKEN: N]` injected after each tool result so
  the agent *self-triggers*. Toggled by `use_memory_tools`. Runs on any model.
- **Method (the ACM contribution):** OPD distillation that teaches the model to
  use the scaffold well. Their thesis: base models self-manage context poorly;
  training fixes it. **A3 (untrained scaffold) = ACM's own stage-1 baseline**, so
  our A3→A4 delta reproduces exactly the contribution ACM claims.

### Critical data finding — SWE-Bench Verified is NOT naturally long-horizon
Peak-context distribution over the 99-run (approx, chars/4 of full message list):
**median ~23k tokens, p90 ~79k, max ~203k.** A 100k cap bites only **6/99**; 64k
bites 12/99; **32k bites 30/99**. And the longest-context instances are almost
all the 250-step *loopers* (`LimitsExceeded`, ~502 msgs) — i.e. context pressure
here is largely loop-pathology, not genuine long-horizon work.
**Implication:** memory management has ~nothing to do at native 262k. Any study
here is a **controlled context-budget** study (we impose the pressure), not a
natural one. **OPEN FORK for advisor:** controlled-budget on SWE-Bench (frame as
budget-sensitivity) vs. a naturally-long-horizon coding setting. If SWE-Bench:
cap at **32k**, ideally sweep **16k / 32k / 64k** — the degradation curve is the
result, not any single point.

### Experimental arms (identical except the memory policy)
- **A1 — ReAct, no memory** (`policy=none`): dies at the cap → cost of doing nothing.
- **A2 — summarize-on-threshold** (`policy=summarize`): lossy, external trigger → naive memory.
- **A3 — ACM scaffold, untrained base model** (`policy=acm`): agent-native trigger
  + lossless archive + `query_memory`, prompt-driven. = ACM's pre-training baseline.
- **A4 — ACM trained** (Phase 2): the "does training help" delta.
A1–A3 share the same base model → single swapped variable (publishable). Start A1–A3.

### Training feasibility (constraint)
ACM's teacher is **Qwen3.5-397B-A17B** — cannot serve on one H200, so full OPD is
**infeasible on Tillicum**. A4 options: (a) their released distilled 9B as-is
(browsing-trained → uncertain transfer, itself a finding); (b) lighter
self-distillation with a servable teacher; (c) skip training, report
mechanism-only. Phase 1 = harness-only (A1–A3, inference only). Decide A4 later.

### Metrics (collect all — efficiency is half the research question)
Resolve rate (via Apptainer scoring, unchanged) **and** efficiency: tokens spent
on memory ops, archive size vs. live-context tokens, # compress/retrieve edits,
edit-count↔success correlation (test "more edits ↓ success" hypothesis).

### Implementation (surface)
ACM memory logic is small/portable (`history.py` ~150 lines + the manage_context
handler). Friction is mini-swe-agent: bash-only, owns its own history, resists
extra tools + mid-run message rewriting. **Leaning: thin custom ReAct loop we
control**, where the memory policy is a pluggable module shared by A1/A2/A3 —
cleaner than grafting onto mini-swe-agent. Cap enforced by vLLM
`--max-model-len` (hard) + a harness compression threshold below it (headroom for
the response). All arms = serve+drive inference jobs on the existing
`serve_and_run` pattern + new `MEMORY_POLICY` knob; scoring stays Apptainer/Klone.

### Budget
A 100-instance arm ≈ 12–16 GPU-hrs (like B1). 3 arms × 3 caps ≈ 100–150 GPU-hrs —
eats most of the 250 budget. So Phase 1: **~50-instance cap-sensitive subset × 3
arms × 1–2 caps** first; expand on signal. Or run the study on a smaller/faster
model (the mechanism question isn't model-specific).

### Phasing
1. Decide the framing fork with advisor (SWE-Bench-capped vs. naturally-long).
2. Build the thin loop + pluggable policy (`none`, `summarize` first — no ACM code).
3. Add the ACM policy (port `history.py` + manage_context/query_memory + token hint).
4. Run A1–A3 on the cap-sensitive subset at 32k; measure resolve + efficiency.
5. A4 (training/transfer) only if the mechanism shows promise.

---

## Compute move — dumpling (Oct 29 2026)

Source: larchlab/onboarding `technical.md#compute`. `dumpling.ischool.uw.edu`:
64 CPUs, 2× A40 (48 GB each, Ampere sm_86), SSDs at `/mnt/disk1` and `/mnt/disk2`
(4 TB each). Shared lab box ("keep things tidy"). Internal DNS only, so Husky
OnNet is needed off campus. No scheduler is documented, so assume none: jobs run
under tmux and die with nothing to restart them.

**Access status (Oct 29):** DNS resolves over the VPN and the host key was
accepted, but `vitthal1` is refused with both the ed25519 and RSA keys. Ask Lucy to
confirm the key `SHA256:x3b1poS5XENxlo04zJR9VaG1cIua9P049G9+LXZIWB8` and the
username. `~/.ssh/config` still has no `Host dumpling` block.

**Access status (Nov 18): login works** (`ssh vitthal1@dumpling.ischool.uw.edu`,
Ubuntu 22.04.5, kernel 6.8.0-nvidia). `$HOME` is empty but `/home` is **93.8% full**
(of 393 GB) and `/tmp` is 88.1% full (of 3.4 TB). Keep everything (repo, venvs, HF,
uv and container caches) on `/mnt/disk1` or `/mnt/disk2`. Tillicum credits are
used up and a renewal is pending, so dumpling is now the only GPU box. Work
continues on branch `mvp3` (mvp2 fully merged into master as PR #85).

**Inventory (Nov 18):**
| Item | Finding | Consequence |
|---|---|---|
| GPUs | 2× A40 46 GB, both idle; driver 580.119, CUDA 13.0 | vLLM wheels bundle their own CUDA runtime, so no toolkit is needed |
| nvcc | absent | fine unless a kernel has to be JIT-built from source |
| CPU / RAM | 64 cores, 755 GB | plenty of room for scoring parallelism |
| `/mnt/disk1` | 240 GB free (93% used), mode 777 | |
| `/mnt/disk2` | 376 GB free (89% used), mode 777 | **use disk2**; make `/mnt/disk2/vitthal1` |
| docker | installed, **permission denied** (groups: `vitthal1 dumpling`) | blocker for SWE-bench sandboxes |
| apptainer / podman | absent | |
| uv | absent | install to user space (`~/.local/bin`, cache on disk2) |
| tmux, git, python3 | present | |

**Container blocker, options:** (a) ask Lucy or the admin to add `vitthal1` to the
`docker` group. Simplest, but that group is root-equivalent, so they may refuse.
(b) Install unprivileged Apptainer (`install-unprivileged.sh`) on disk2 and reuse
the Klone SIF path we already have. This needs unprivileged user namespaces.
(c) Rootless Docker, which also needs user namespaces plus `newuidmap`. Try (b)
first since it needs no admin, and ask for (a) in parallel.

**Disk budget (disk2, 376 GB):** small-model weights (0.8B to 4B) are ~20 GB,
two vLLM venvs ~20 GB, SWE-bench SIFs or images for a 99-instance slice are
~100–200 GB. It fits, but there's no room for the full 500-instance image set.
Prune images after scoring.

### Memory fits; speed is the constraint
Every model we use is hybrid attention, so KV cache is small:
| Model | Full-attention layers | KV per token (bf16) | One 128K sequence |
|---|---|---|---|
| Qwen3.5 9B / 4B (and MiMo, same arch) | 8 of 32 | 32 KB | 4.3 GB |
| Qwen3.5 2B / 0.8B | 6 of 24 | 12 KB | 1.6 GB |
| Gemma 4 12B (8 global layers, 1 KV head, dim 512) | 8 of 48 | 16 KB + ~0.3 GB fixed sliding | 2.1 GB |
A 9B model in bf16 is ~19 GB, leaving ~20 GB of KV on one A40. That covers
8 workers at 128K because average contexts sit well below the cap. One run per GPU,
two runs at once, no tensor parallelism needed. (The fork session guessed that
128K would not fit; it assumed full attention in every layer.)

Speed: the A40 has ~1/7 of the H200's memory bandwidth. On Tillicum a step took
~6 to 9 s per worker (qwen35-9b_none: 8.4 s, ~200 completion tokens), and most of
that was container and prefill time, not decoding. Estimated A40 slowdown is
**~1.5 to 3× per run**. Measure it before trusting it (see the calibration step below).

Budget arithmetic: the 27-run 1000-step sweep is ~240 H200 GPU-hours once the
incomplete runs finish. At ~2× that is ~480 A40 GPU-hours, or about 10 days of
**both** GPUs. That is too much for a shared box without Lucy's OK. The onboarding
doc itself says bigger jobs belong on cloud, using the lab credits.

### What goes where
- **dumpling:** smokes, scaffold debugging, the Qwen3.5 size-sweep pilot (0.8B
  and 2B can share one A40), Olmo-3-7B smoke, **and scoring** if Docker is
  installed (64 CPUs; native swebench harness; removes the Klone dependency).
- **Tillicum (if allocation returns) or lab cloud credits:** 9B-scale full sweeps
  and the incomplete-run resumptions (mimo 128k, mimo/qwen summarize).
- Ask Lucy: acceptable GPU-days per week, whether to claim one GPU or both,
  which disk to use, and whether Docker access is allowed.

### Port checklist (do once we can log in)
1. Inventory: `nvidia-smi`, driver/CUDA version, `docker`/`apptainer`/`podman`,
   `docker info` (data root and free space), `uv`, `tmux`.
2. Project at `/mnt/diskN/vitthal1/benchmarking-code-llms`; HF, uv, pip and
   container caches on the same disk, never in `$HOME`.
3. Runner: the slurm script is plain bash (`#SBATCH` lines are comments), so run it
   directly. Make the Tillicum paths (`/gpfs/scrubbed`, `module load`) env-driven,
   add `CUDA_VISIBLE_DEVICES` and a per-GPU port, and wrap each run in a named tmux
   session. `track_runs.sh` needs a non-sacct mode.
4. Container class: `docker` if available. Local images avoid the Docker Hub
   manifest problem because `docker run` uses the cached image. Otherwise use
   apptainer with the prebuilt SIF dir.
5. vLLM: rebuild the same versions as Tillicum (`.venv` 0.21 / `.venv-new` 0.28) for
   sm_86. Risks: there is no FA3 on Ampere, and Gemma 4's 512-dim global heads need
   a backend that supports them. Smoke Gemma first.
6. **Calibration before any new results:** rerun one existing cell on dumpling
   (qwen35-9b_none at 64K on a 20-instance slice). Compare resolve rate and step
   counts with 353102 and measure wall time. This gives the real slowdown factor
   and checks that mixing hardware does not shift results.

### Comparability rule
Same vLLM version, sampling and caps across machines. Never split one table's
arms across machines; a model's three arms always run on the same hardware.

---

## Next phase — small-model ideation (DRAFT, Oct 29 2026, still iterating)

_Brainstorm, not a commitment. Expect this section to change over the next few days._

**Scope for now:** Qwen3.5 0.8B, 2B, 4B (Qwen3.6 has no sizes below 27B; Qwen3.5
has instruct and `-Base` versions of each). Caps 32K and 64K only. 9B runs and
128K are on hold. All work on dumpling.

**Main constraint:** SWE-bench resolve rate will likely be near zero at these
sizes. Anchor: Qwen3.5-9B at 64K scored 0.19 / 0.36 / 0.38 (A1 / A2 / A3). Every
idea needs a metric that isn't floored, or a training step.

### Candidate ideas (ranked)
1. **Who should manage context at small scale?** A1/A2/A3 × {0.8B, 2B, 4B} ×
   {32K, 64K} = 18 runs, inference only. Hypothesis: below some size A3 falls under
   A2 (nudges ignored, malformed tool calls, lossy summaries) while A2 still helps.
   The crossover size is the finding. Measures besides pass@1: patch touches a
   gold file, patch apply rate, submissions, context deaths, nudge compliance,
   malformed tool calls.
2. **Compression fidelity as an offline benchmark.** We have 3,339 compression
   events with full history (`raw_messages.json`) from the sweep. Mine the facts
   needed after each event (reopened files, error strings, edited lines), turn
   them into probe questions and score each summary by probe recall. Cheap and not
   floored. It tests whether summary quality predicts success, and it supplies the
   reward for idea 3.
3. **Self-distillation from hindsight.** OPSD/SDPO-style self-teacher whose
   privileged information is the future: the teacher copy sees which past spans
   were used later and scores compress and keep decisions. No 397B teacher and no
   sparse reward. Leakage risk: show the teacher *which* spans mattered, never
   future content. Setup: one A40 for rollouts, one for training; full fine-tuning
   for 0.8B and 2B, LoRA for 4B.
4. **Counterfactual replay.** Fork saved trajectories at compression points and
   swap the memory state (own summary, summary by 9B or 27B, no compression), then
   continue with the same small model. This gives the causal effect of memory
   quality versus policy strength and fixes the selection effects we kept hitting.
   Cost: restoring container state by replaying earlier bash commands.
5. **Memory across tasks as a substitute for size** (parked). AdaMEM-style
   lessons per repo, ordered by date to avoid leakage. Does a 2B with memory match
   a 4B without it? It widens scope beyond context management.

Working storyline: ideas 1 + 2 + 3 make one paper (small models can't manage their
own context, the harness can, and hindsight self-distillation teaches them to),
with idea 4 as the causal analysis.

### Immediate steps
1. Port the runner to dumpling (see "Compute move — dumpling" above).
2. **Floor check:** 20 instances × {0.8B, 2B, 4B}, A2 at 64K. Decide which sizes
   give usable signal before committing to the 18-run grid.

### Open questions (to resolve while iterating)
- Use a smaller, easier instance set if 0.8B and 2B are fully floored?
- Instruct vs `-Base` as the starting point for training in idea 3.
- Distillation from a larger teacher as a comparison point for idea 3. This needs a
  shared tokenizer (check Qwen3.5 vs Qwen3.6) and Qwen3.6-35B-A3B-FP8 is tight on
  one A40.

---

## Plan — Nov 18 2026 (after advisor meeting; supersedes the small-model draft for now)

Advisor asks: (1) a careful qualitative account of A2 vs A3, (2) whether a
harness change can make untrained A3 more proactive, (3) new results for the
next meeting. Primary model stays **Qwen3.5-9B**; 4B only if time allows. All
GPU work runs on dumpling (Tillicum renewal pending).

### Where (1) stands
Done offline (see report.md "A2 vs A3: harness effect or noise?"). Headline: on
Qwen the A2–A3 gap is within run-to-run noise (two runs of the same arm flip
26–31% of instances). Real differences come from the fallback (32k) and possibly
from the prompt on Gemma. Next steps for (1) are the controlled experiments in step C.

### Step A — score what we already have (no GPU; do first)
The 1000-step sweep (3531xx) is unscored. Score its complete runs on Klone
(Apptainer, horizontally split per [[apptainer-eval-parallelism]]):
- complete (99/99): qwen 64k none 353102 / acm 353104, qwen 32k summarize
  353100 / acm 353101, qwen 128k none 353105 / summarize 353106, mimo 64k none
  353111, all 6 gemma 64k/128k runs.
- partial: qwen 64k summarize 353103 (62), qwen 128k acm 353107 (93),
  mimo 64k summarize 353112 (58) / acm 353113 (94), mimo 128k ×3 (5–55).
- missing: qwen 32k none 353099 finished on Tillicum but is not in `runs/`;
  fetch it if Tillicum storage is still readable. mimo 32k ×3 and gemma 32k ×3 never ran.
Payoff: Pass@1 at 1000 steps for Lucy, and a **third replicate** of qwen 64k
none/acm (and a partial one for summarize) for the noise-floor table.
Check first: does the Klone allocation still work while Tillicum is out?

### Step B — dumpling bring-up + calibration
1. Container path (Docker group request to Lucy, unprivileged Apptainer meanwhile).
2. Port the runner (see "Port checklist" above).
3. Calibration run: qwen35-9b A3 at 64k, step 500, 99 instances, new seed.
   It measures A40 speed (H200 took ~8 h per 64k run with 8 workers, ~8.5 s/step)
   and is itself a third A3 replicate. Expected on A40: ~16–24 h per run, so
   **~2 runs/day using both GPUs**.

### Step C — make the A2/A3 comparison decisive (attribution)
Design: 2×2 at Qwen 64k: prompt {plain, ACM addendum + tools + marker} ×
fallback {forced harness compression, nudge → model compresses}. The four arms
are A2, A2+ACM-prompt, A3 with a forced backstop, and A3. Use ≥3 seeds per arm,
paired McNemar plus a mixed-effects model across seeds. That is 12 runs, about 6
days of dumpling, so cut to step 250 or a 50-instance subset if the calibration
shows A40 is slower than 2×. This separates the prompt effect (Finding 3) from
the fallback effect (32k) and from noise. Optional: rerun Gemma A2/A3 to test
the one candidate harness effect.

### Step D — inducing proactivity in untrained A3 (question 2)
Screen cheaply first: 20–30 instances, 64k, step 250, **no scoring**. The metric is
behavioural: voluntary call rate, context % at call time, compressions that land
at milestones. Only variants that move that metric get full runs with seeds.
Variants, least to most invasive:
| id | change | why it might work |
|---|---|---|
| P0 | no 95% fallback (pure A3) | removes the crutch; true untrained baseline; deaths are the cost |
| P1 | budget-salient marker: `[CONTEXT 41.2k / 65.5k (63%), 24k left]` | raw count gives no sense of scale; Qwen never mentions it |
| P2 | explicit policy in the system prompt ("call manage_context past 60% or after reproducing the bug / locating the root cause / verifying the fix") | turns a vague permission into a rule tied to task milestones |
| P3 | few-shot: one short worked example of a milestone compression in the prompt | ICL demonstrations move tool use more than descriptions do |
| P4 | soft graded hints at 50 / 70% (logged as `hinted`, not voluntary) | measures hint-responsiveness, the step between forced and voluntary |
| P5 | reframe the tool as `checkpoint(progress_note)`: the model writes what to keep | looks like task progress (which models are trained for), and the summary is model-authored |
| P6 | "state your context % before each action" in reasoning | forces attention to the marker |
| P7 | training (hindsight self-distillation, ideation idea 3) | the real fix if P1–P6 stay near 0% |
Report the voluntary-rate ladder P0→P6 as a result in its own right ("how much
harness pressure untrained proactivity needs"), regardless of Pass@1.

### Step E — rerun vs score (decision)
Score the existing sweep (Step A). Do **not** rerun the full 27-run sweep on
dumpling (~480 A40 GPU-hours, ~10 days of both GPUs). After Finding 1, seeds on
the Qwen 64k cell are worth more than more cells. Finish missing or partial cells
only where the Lucy table needs them, and on one machine per table (comparability rule).

### For Lucy's next meeting
1. Noise floor + withdrawn A3>A2 claim (ready now).
2. 1000-step sweep Pass@1 (after Step A).
3. Proactivity screen P0–P3 voluntary rates (after Step B, ~3–4 dumpling days).

### Revision (Nov 18, later): seeds and claim tests (supersedes Steps B, C and E above)
Facts: Tillicum storage is readable (fetch `qwen35-9b-32k_none_353099` and any
unsynced partial runs). Klone is free and always available, so all scoring goes there.
Visual explainer: `site/a2-vs-a3/index.html` (published as an artifact).

**Replicates. Different seeds, not the same seed repeated.** Seed 0 is already
fixed and reruns still diverge (vLLM batching), so repeating one seed measures
only infra nondeterminism and *underestimates* the sampling noise we need to
bound. Use seeds 0, 1, 2 (4, 5 if needed). Replicates don't remove the noise;
they shrink the CI on each arm's mean. Paired A3−A2 SD per run is ≈0.055
(30% discordant on 99), so with k seeds the 95% CI is ≈ ±0.11/√k: k=3 → ±0.06,
k=5 → ±0.05. Claiming equivalence at a ±0.05 margin needs ~5 seeds.

Design (Qwen3.5-9B, 99 instances, step_limit 1000, all three arms, dumpling only):
1. **64k × {A1, A2, A3} × 3 seeds** first: 74/99 instances compress, so this
   is where the arms differ mechanically.
2. **128k × {A1, A2, A3} × 3 seeds** next: 73/99 instances never compress, so
   this budget is a clean test of the prompt effect *alone*. It also gives CIs
   on the "memory hurts at 128k" sign flip.
Cost guess: H200 s1000 64k ≈ 24 GPU-h per seed for 3 arms → ~48 A40-h per seed
→ 64k ×3 ≈ 3 days on both GPUs; 128k ×3 ≈ 4–5 days. The H200 1000-step sweep
(seed 0) scored on Klone serves as a hardware cross-check, pooled only if the
calibration shows it matches. Figure: Pass@1 mean ± 95% CI per arm per budget,
plus per-instance resolve probability, A2 vs A3 scatter.

**Claim tests. Steps T1–T4 need only vLLM (no SWE-bench sandbox), so they can run
on dumpling before the Docker/Apptainer blocker is solved:**
| test | claim | how | cost |
|---|---|---|---|
| T1 marker swap | Qwen ignores its context | replay ~200 saved pre-nudge A3 prompts (64k) with every marker rewritten to 20% vs 95% of cap; sample K=8 each; compare P(manage_context), reasoning mentions | ~1–2 h |
| T2 propensity curve | same | at each saved step, prefill `<tool_call>{"name": "` and read logprob of `manage_context` vs `bash`; plot against context % | ~1 h |
| T3 readability probe | can't perceive vs won't act | at saved states ask "what is your current context usage?" and score the answer against the true marker | minutes |
| T4 first-action shift | prompt changes the path | 99 instances × K=10 first actions under plain vs ACM prompt (step 1 needs no sandbox); compare within-prompt vs cross-prompt agreement | minutes |
| T5 outcome equivalence | path changes, outcome doesn't | the seed replicates above; paired TOST on A3−A2 (margin 0.05); at 128k restrict to never-compressed instances | seeds |
If T1/T2 show the model's tool propensity *does* rise with the marker (just never
reaching sampling), the claim becomes "latent but sub-threshold awareness". That is a
more interesting result, and the reason to run T2 and not only regex the transcripts.

**New behavioural difference to report:** A3 starts over after 95–98% of
compressions ("Let me start by…") against 5% for A2, because A3 keeps no recent
turns and the tool reply says only "Continue working". Re-read rates are high in
both arms (70–89%).

**Known flaw in both arms:** `_summarize` reads only `content`, and tool-call
turns have `content=None`, so the summarizer never sees the agent's commands or
reasoning. Fixing it changes results, so do it as a new arm version only after
the replicates, never mid-table.

Order: Step A (Klone scoring + fetch 353099) ∥ dumpling bring-up → T4, T3, T1, T2
(no sandbox) → calibration (64k A3 seed 1) → 64k seeds → 128k seeds.

### Revision (Nov 18, evening): harness v2 and the dumpling run plan
Decided with the advisor-facing goal "faithful to ACM before spending GPU time".
Full audit: `docs/acm_vs_ours.md`. Implemented as `--harness v2` (v1 stays the
default, so old runs reproduce). Offline test: `scripts/test_harness_v2.py` (all pass;
needs only mini-swe-agent 2.4.6 + transformers, no GPU).

v2 = A1 STOP at 95% (harness submits `git diff` if ignored) · summarizer/querier see
reasoning + commands, with a token budget · marker on the latest tool message only,
transient · `manage_context` returns the summary as its tool result and drops the
calling turn · context-window line in every arm's prompt · ACM header/strategy,
summarizer, recall prompt and tool descriptions · policies `acm` (faithful: STOP at
95%) and `acm_nudge` (v1 behaviour).
Pending flags, default off: `MARKER_ALL_ARMS=1`; A2 `KEEP_LAST_K=0` (paper's
summary agent) is not supported yet. Tool scaffold unchanged (bash only).

**Bug found while testing (fixed):** with transformers ≥5, `apply_chat_template(
tokenize=True)` returns a dict, so the local counter returned 2 tokens for any
context and no threshold would ever fire. The clusters ran transformers 4 (calibration
1.000). A fresh dumpling install would have hit this silently. Calibration now logs
`TOKEN COUNT MISMATCH` outside 0.9–1.1, and the counter also json-decodes tool-call
arguments like vLLM does, so local counting no longer falls back to `/tokenize`.

**Dumpling run plan** (scripts: `dumpling_setup.sh`, `dumpling_run.sh`, `dumpling_queue.sh`):
1. Setup under `/mnt/disk2/$USER` (vLLM 0.21.0 like Tillicum; mini-swe-agent 2.4.6;
   unprivileged Apptainer if user namespaces allow, else wait for the docker group).
2. Smoke: astropy-12907, `acm`, v2, 1 worker, 60 steps. Check `[token-calib]` ≈1.000,
   one marker per request, a STOP or compression event, and A40 s/step.
3. 64k, seeds 1–3, step limit 1000, one queue per GPU (each seed's four arms finish together):
   GPU0 `none, acm` × s1..s3 · GPU1 `summarize, acm_nudge` × s1..s3 → 12 runs.
4. 128k, seeds 1–3: `none, summarize, acm` → 9 runs.
5. Score every run on Klone (`score_runs.sh`); move preds dumpling → GitHub → Klone.
Docker Hub: no SIF prefetch on dumpling (disk); with `DOCKER_*` in `.env`, two
concurrent 99-instance runs make ~200 manifest pulls per ~16 h, inside the 200/6 h limit.

### TODO: trim the repo (noted Nov 19)
_Done Dec 23, see "Repo cleanup" at the end of this file._
A fresh clone is 593 MB / 19,191 files and took minutes on Klone's scratch filesystem.
95% of the files are trajectories (`runs/*/*.traj.json`, `raw_messages.json`,
`memory_trace.json`: 11,945) and per-instance eval logs (`logs/apptainer_eval/`: 6,327).
Options: (a) one compressed archive per run instead of per-instance files; (b) move
trajectories/eval logs to a separate data repo or an HF dataset, keep `preds.json` + the
aggregate tables here; (c) shrinking the clone itself needs a history rewrite
(`git filter-repo`). That is destructive and needs a force-push, so do it only when no
cluster checkout has unpushed work. Stopgap until then: clone clusters with
`--filter=blob:none` plus a sparse checkout of what each job needs.
Do this after the Klone scoring and the first dumpling runs have been pushed, not during them.

## Status (Nov 19 2026, 17:00): dumpling ready, 64k queues launched

- dumpling setup done: vLLM 0.21.0 (both A40s), mini-swe-agent 2.4.6, rootless apptainer 1.5.4 from
  conda-forge (no rpm2cpio on dumpling; self-test needs a glibc image, not alpine). `APPTAINER_OK`.
- Bug fixed before launch: model cfg's `SEED=0` overrode the queue's seed (29882a7a).
- Smoke (astropy-12907, acm, v2, 60 steps): submitted at step 59, token-calib ratio 1.000,
  harness=v2 / nudge=False / marker_on=True, no compression (peak 51k < 62k). The submitted
  "patch" was a file snippet, not a diff (model error, one sample). The `No module named 'erfa'`
  observations also appear in the Tillicum runs of this instance: environment parity, not a dumpling bug.
- Launched: tmux `gpu0` = none/acm × seeds 1–3, `gpu1` = summarize/acm_nudge × seeds 1–3 (64k, 1000 steps).
- Next: time the first run to size the 128k queue; score each finished run on Klone; watch the
  rate of non-diff submissions.

### Checkpoint — paused Nov 19 2026, 17:10

Running and unattended:
- **dumpling** tmux `gpu0`: `qwen35-9b-v2_none_s1_dumpling_20261119_170342` (seed 1 confirmed), then acm s1, none s2, acm s2, none s3, acm s3.
  tmux `gpu1`: `qwen35-9b-v2_summarize_s1_dumpling_20261119_170349`, then acm_nudge s1, summarize/acm_nudge s2, s3.
  Both GPUs ~42 GB, vLLM ready in 90–100 s. Logs: `logs/queue_gpu{0,1}.log`, `logs/agent_<run>.log`.
- **Klone**: scoring of the 3531xx sweep (prefetch job, then 60 sliced jobs).

Resume tomorrow:
1. Klone: when `squeue` is empty, count resolved/infra_fail, `git add --sparse logs/apptainer_eval local-eval-reports`, commit, push.
   Locally: pull, add 1000-step Pass@1 and the 3rd 64k replicate to report.md, rerun scripts/analyze_a2_a3.py.
2. dumpling: progress per run (count `*/memory_trace.json` out of 99). Time the first finished run to size the 128k queue
   (none/summarize/acm × seeds 1–3). Commit finished runs with scripts/commit_run.sh and score them on Klone (scripts/score_runs.sh).
3. Tillicum: commit/push `runs/qwen35-9b-32k_none_353099`, score it on Klone.
4. Claim tests T1–T4 (vLLM only) once a GPU frees up; repo trim (task card) after the scoring pushes land.

## Revision (Nov 23 2026): Tillicum credits are back; split the sweep

Facts that drive it:
- Tillicum: per-user budget $750, $308 used ($442 left, ends 2027-05-23, enforced). The account
  averages ~$0.59 per GPU-hour, so one 1000-step run (9–12 h on an H200) costs about $6–8.
- dumpling is ~2–3× slower: 64k `none` s1 took 15 h, `summarize` s1 ~32 h. GPU 1's six-run queue would take ~8 days.
- The old 12 h wall limit, not the harness, broke two 1000-step runs: `qwen35-9b_summarize_353103`
  (48 Timeouts, 5/62, invalid) and `qwen35-9b-128k_acm_353107` (93/99). v2 Tillicum jobs now get 24 h.

Split:
- **dumpling**: finish seed 1 of the four 64k arms (none s1 done, acm s1 + summarize s1 running, acm_nudge s1 next),
  then stop the queues. Afterwards: claim tests T1–T4 (vLLM only) and on-demand scoring (no scheduler).
- **Tillicum** (v2, 1000 steps, 24 h): 64k seeds 2–3 × {none, summarize, acm, acm_nudge} = 8 runs,
  128k seeds 1–3 × {none, summarize, acm} = 9 runs. ~17 runs ≈ $100–150.
- Hardware caveat: 64k seed 1 is A40, seeds 2–3 are H200. Same vLLM/harness versions; treat hardware
  as one more source of sampling noise and check that seed 1 is not an outlier.
- Scoring: Klone stays the default for big batches; dumpling scores single runs on demand
  (scripts/run_apptainer_eval.slurm runs under plain bash with EVAL_SCRATCH set), after a 1-instance smoke.

Launcher changes (launch_arms.sh / serve_and_run_swebench.slurm): env SEED wins over the cfg's SEED=0,
HARNESS and MARKER_ALL_ARMS are forwarded, v2 gives every arm SUMMARIZE_AT, output dirs
`runs/<tag>-v2_<arm>_s<seed>_tillicum_<jobid>`, `--time` 24 h for v2 (TIME_LIMIT overrides).

## Revision (Dec 15 2026): flaws first, then Tillicum runs that test them

Based on the fidelity table and failure taxonomy in report.md (Dec 15). The sweep planned on
Nov 23 does not appear in `runs/`: only `qwen35-9b-v2_none_s1_dumpling_*` exists. Check
whether the dumpling acm/summarize s1 runs or any Tillicum v2 runs finished elsewhere, and
check the Tillicum balance ($442 left on Nov 23, about $6–8 per 1000-step run).

**Step 0, no GPU: harness v2.1 = v2 + diff salvage at the step limit.** When a run hits the
step cap, the harness submits `git diff` as v2 already does at the context limit (SWE-agent
autosubmits the same way). This changes nothing for v2 A1, which never hit the step cap, so
the dumpling A1 run stays comparable. Smoke on 3 instances before launching anything.

**Batch 1, seeded baselines (14 runs, about $100).** These are the runs every later claim
needs.
- 64k {A1, A2, A3} × seeds 1–3 (A1 s1 exists, so 8 new runs). Both small-budget flaws
  (overflow before a fix, no convergence) show up here.
- 128k {A1, A3} × seeds 1–3 (6 runs). This is the anchor against ACM Table 2 (ReAct 0.489,
  ACM 0.508).
- 32k waits for batch 4: A1 at 32k is overflow in 100% of failures and teaches nothing new.

**Batch 2, privileged information at test time (3 runs, about $20).** v2.1 A1 at 64k and
128k, with hint B in the prompt ("a passing run of this task changed these files"), using
files from existing passing siblings; plus 64k A3 with the same hint. If the hint raises
Pass@1 a lot, B mostly carries localisation, and a student trained on it learns where to
look, not how to manage memory. That is the leakage question. Hint C cannot be given at test
time (it is a hindsight label), so C is tested offline by replay instead.

**Batch 3, new harness methods, one seed each at 64k (4 runs, about $30).** Each targets a
measured flaw. The screen metric is the **finish rate** (runs that submit a non-empty diff),
which is much less noisy than Pass@1. Pass@1 is checked with seeds only for methods that pass
the screen.

| method | flaw it targets | source | change |
|---|---|---|---|
| observation masking | 1: exploration overflows before a fix | The Complexity Trap (Lindenbauer et al. 2025) | replace tool outputs older than the last M turns with a one-line placeholder; no LLM call |
| pinned progress notes | 2: drift and no convergence after many summaries | Codex / Claude Code style task state; ACON's guideline idea | a short block the harness keeps verbatim across every compression: files located, edits made, failing test, next step |
| repeat dedupe and loop breaker | 2: stuck re-read loops; repeats are 35–59% of commands | ours (report Dec 8: a third of tool output is exact repeats) | an exact repeated output becomes "same as step k"; after 3 repeats in 10 steps, one nudge to act or submit |
| `submit_patch` tool | 4: non-diff submissions | ACM paper App. B.2 | a no-argument submit tool; the harness runs `git diff` |

**Batch 4, if budget allows.** 32k {A2, A3} × 3 seeds, plus seeds 2–3 for any batch 3 method
that raised the finish rate. Context Folding (Sun et al. 2025, branch and return) is the
strongest remaining candidate for flaw 2, but it is a bigger change and belongs after week 2.

**Offline, no GPU, in parallel.** (a) Restart and repeat rates on the first v2 A3 run, to
confirm flaw 3 is fixed. (b) Replay test for hint C: from saved states, drop the outputs C
marks vs random outputs of the same size, and compare the continuations' pass rates (dumpling). This needs
a replay tool that rebuilds the container state by re-running the commands up to step t.

### Update (Dec 15 2026, later): one budget, 500 steps, harness v2.1 implemented

Supersedes batches 1 and 4 above for now.

- **Budget: 64k only.** Memory binds here: v2 A1 stopped with an empty diff in 36/99 runs,
  and both small-budget flaws appear. At 128k the arms tie and failures are wrong patches, so
  memory methods cannot be told apart there. The ACM 128k anchor waits until the 64k
  picture is clear.
- **Step limit: 500, with salvage.** From the 1000-step runs (353xxx, v2):

  | cell | mean steps | median | resolved | resolved needing >250 | >500 | steps kept at cap 250 | at cap 500 |
  |---|--:|--:|--:|--:|--:|--:|--:|
  | 64k A1 v1 | 130 | 115 | 19 | 0 | 0 | 0.96 | 1.00 |
  | 64k A1 v2 | 95 | 84 | 31 | 1 | 0 | 0.99 | 1.00 |
  | 64k A3 | 362 | 248 | 50 | **22** | 4 | 0.53 | 0.76 |
  | 32k A2 | 471 | 315 | 41 | 12 | 5 | 0.42 | 0.67 |
  | 128k A2 | 229 | 150 | 48 | 5 | 2 | 0.70 | 0.86 |
  | 128k A3 | 230 | 162 | 47 | 10 | 2 | 0.71 | 0.88 |

  A cap of 250 would cut 44% of 64k A3's wins and almost none of A1's, which biases the
  comparison against memory. A cap of 500 keeps 92% or more of every arm's wins and cuts the
  memory arms' step cost by about a quarter. With salvage, a capped run still submits its
  diff, so some capped runs can still resolve. (64k A2 at 1000 steps has no valid run.)
- **Harness v2.1** (`--harness v2.1`, `HARNESS=v2.1`): v2 plus
  1. `submit_patch` tool for every arm. The harness runs `git diff`, leaving out test
     files. The swebench.yaml patch.txt submission section is replaced.
  2. The old echo sentinel still ends the run, but the submission is the harness diff.
  3. Diff salvage at the step and wall-time limit. `submit_via` in memory_trace.json
     records how each run ended.
  4. ACM restart: already fixed in v2 (summary returned as the tool result). The v2.1 test
     checks that no summary is inserted as a user message.

  Offline test `scripts/test_harness_v2.py` passes (v1, v2 and v2.1 scenarios). Not yet
  smoked against vLLM or a SWE-bench image. Every v2.1 arm, A1 included, needs fresh runs:
  `submit_patch` changes the scaffold, so v2 A1 s1 is not comparable.
- **Runs:** smoke one instance per arm, then 64k {none, summarize, acm} × seeds 1–3 =
  9 runs in parallel (about $35–50). After about an hour, check `submit_via` and the share
  of empty diffs in the first finished instances, and kill any run that looks broken.
- **A4 observation masking added (`MEMORY_POLICY=mask`, `MASK_WINDOW`, default 10).** Following
  The Complexity Trap: tool observations older than the last 10 become
  "Old environment output: (N lines omitted)". There is no LLM call, and reasoning and commands
  stay. The 95% STOP and step-limit salvage apply as for A1. Checked against the paper's code and
  released trajectories: window 10, exact placeholder, 1 of 39,456 messages differs (docs/complexity_trap_vs_ours.md). `launch_arms.sh` now launches 4 arms by default, so the grid is
  4 arms × seeds 1–3 = 12 runs (about $45–65). Offline test passes (60 checks).
- **Cost cut (Dec 15): pack the 4 arms of a seed into one H200 job, plus a per-task time cap.**
  A 9B model serving 8 agents leaves an H200 mostly idle, so `PACK=1` runs all arms against one
  vLLM server: 3 jobs instead of 12. `TASK_TIME_LIMIT=9000` (150 min) caps one task. Under
  v2.1 the run then submits its diff. Unpacked H200 runs never resolved a task after 114 min,
  so 150 min leaves room for the packing slowdown. Expected: about $50 / 7 h becomes about $16–21 /
  9–12 h (assumes GPU-hour billing; CPU-bound containers would slow it more).
  ```
  for SEED in 1 2 3; do PACK=1 HARNESS=v2.1 STEP_LIMIT=500 SEED=$SEED TASK_TIME_LIMIT=9000 \
    INSTANCE_FILE=configs/mem_subset_99.txt bash scripts/launch_arms.sh configs/models/qwen35-9b.env; done
  ```
  Smoke first: `PACK=1 HARNESS=v2.1 STEP_LIMIT=500 SEED=1 INSTANCE_IDS=astropy__astropy-12907 bash scripts/launch_arms.sh configs/models/qwen35-9b.env`.
  Per-arm logs: `logs/<jobid>_<arm>.log`.

## Update (Dec 16 2026, morning)
- v2.1 grid done on Tillicum (12 runs). none/acm scored: 34.7 vs 33.3, no difference;
  ACM used manage_context in 6/297 tasks (see report.md). summarize/mask scoring on Klone.
- Next: score summarize/mask, add to the table. Then decide how to make ACM edits happen
  (nudge vs harness-timed ACM edit) before any causal test.
- (Dec 16, later) All four arms scored. summarize 47.3 vs ReAct 34.7 (p < 0.001); mask 35.7 and
  acm 33.3 tie ReAct. Gain comes from breaking repetition loops (see report.md). Candidate next
  runs: history reset without summary; loop-triggered early summary; summary with forced file
  locations.

## Update (Dec 16 2026, evening): flaw → fix → test, pre-registered
- Found a harness bug that affects every run so far: agent commands run on conda base Python
  3.11, not the task's testbed env (Singularity `--contain` hides `/root/.bashrc`; to confirm).
  Fix: `TESTBED_ENV=1`. Grading was never affected.
- Pre-registration: `docs/preregistration_flaws.md` (commit it before launching anything).
- Harness rules `loop`, `gate`, `warn`, `trunc` and counterfactual replay added to
  `memory_agent.py` (84 offline checks pass). Packed jobs take rule specs: `none:manifest`,
  `none:`, `none:loop.gate.warn.trunc`.
- Order on Tillicum: (1) smoke test of the env (3 singularity commands in the pre-registration);
  (2) T1 replay, 15 jobs, in the original env; (3) T2 + T3, 3 jobs. Score on Klone.
  Then `python3 scripts/analyze_replay.py`.
- In parallel: two coders label `labels/kappa_flaws/` (about 2 to 3 h each).
- Held-out checks after T1 to T3: Gemma-4-12B v2.1 with the env fix and the best rules, and the
  50 unseen Django tasks in `configs/heldout_django_50.txt`.

## Update (Dec 17 2026): WRONG_ENV incident
- Incident report in report.md. The bug reached 90% of 4,821 task runs (all models, clusters,
  budgets). Testing worked in only 32% to 42% of executed test commands. The resolve effect is
  uncertain: blinded runs resolve as often as tested ones.
- Fix rebuilt (`scripts/testbed_env.py`): BASH_ENV activation file + PATH fallback + canary;
  replay + fix refused. Offline suite 96/96.
- Order now:
  1. Klone: `sbatch scripts/env_oracle.slurm`. Expect broken False, fixed True, and the root-cause
     matrix.
  2. Tillicum: 20-task A/B (A1 + A2, fix on, seed 1; command in the pre-registration). Score on
     Klone, then `scripts/flaw_table.py` and `scripts/env_incident.py --ab`.
  3. If the gate passes: T1 replay (broken env, as written) and T2/T3 with A2 added (3 packed jobs).
- Commit the pre-registration and amendments before step 2.

## Update (Dec 17 2026, later): the env A/B moves to dumpling
- Yesterday's v2.1 sweep cost $62 on Tillicum ($370 of $750 used). The A/B would cost about $3
  there, but dumpling is free, so small A/Bs run on dumpling and Tillicum is kept for big runs.
- Pre-registration Amendment 3: dumpling runs the fixed pair (A1, A2) and then the same pair in the
  broken env as a same-hardware control. Everything matches Tillicum except the per-task wall limit
  (27000 s, not 9000 s, for slower A40s). `dumpling_run.sh` gained `TASK_TIME_LIMIT`.
- Order now:
  1. dumpling: `git pull`, then the oracle (`bash scripts/env_oracle.slurm` under plain bash). Expect
     broken False, fixed True. Then a 1-task agent smoke with `TESTBED_ENV=1` and check
     `env_probe.json` says testbed.
  2. dumpling: `tmux new -d -s envab 'bash scripts/dumpling_env_ab.sh ...'` (fixed pair, then the
     control pair; about a day). Score, then `scripts/env_incident.py --ab`.
  3. If the gate passes: T1 replay and T2/T3 (Tillicum, or dumpling if time allows).

## Update (Dec 17 2026, after advisor feedback): matching ACM Table 2
- Agreed: change one setting at a time, and use a stratified random sample of Verified (repo x
  difficulty) in place of the first 99 ids. Make it nested (100 tasks, extendable to all 500).
- **Decided:** 128k, ReAct + untrained ACM only, harness v2.1 + env fix, on 100 stratified tasks
  (`configs/verified_strat_100.txt`, the first 100 of the fixed order in
  `configs/verified_strat_order500.txt`; 74 tasks are new to us, 26 overlap the old 99). About $11 per seed.
- Gate: (1) Klone oracle: **passed Dec 17** (job 44309505, broken False, fixed True). (2) `bash scripts/check_sample_env.sh`
  on Klone: grades the 100 reference patches with our real grader and runs the oracle in fixed mode on all 100
  tasks, since 9 of the 11 repos are new to us. Then `env_oracle.py --name strat100 --report`. Decide
  what to do with a failing task before any agent run on it. (3) One-task agent smoke on Tillicum,
  `env_probe.json` must show testbed. Prefetch the 74 new images before launch.
- How the sample was drawn: 33 strata (repo x difficulty label), tasks shuffled inside each with seed 20261217,
  proportional allocation. Every stratum is within one task of its exact 20% share. Six tiny strata (1 to 4 tasks)
  got none. Fixed before any run on it.
- Changes vs this week's v2.1 runs: context 64k -> 128k, testbed fix, task sample. Same model, sampling, 8,192
  output cap, 500 steps, 150 min per task. Still unlike the paper: bash-only tools, output cap (theirs
  16,384), no token marker for ReAct, unknown step limit.
- Match on Pass@1, tool calls and peak tokens together, not on Pass@1 alone.
- **Dec 19, gate (2), first pass:** 59 of 100 pass both checks. 37 others hit the full shared disk, 2 hit a bug in
  our checker, 1 a proxy setting (all fixed, not yet re-run on Klone; details in report.md). requests-1766 is left
  out for every arm because its tests need the live site httpbin.org; sphinx-9711, next in the fixed order, replaces it.
  Next: re-run `check_sample_env.sh` (it redoes only unfinished tasks), then gate (3).
- **Dec 19, gates:** (2) second pass: grader 100/100, agent shell 97/100; the last three were a clock bug
  (report.md). Re-checked on Klone with the fix: 100/100 in both, so gate (2) is passed. (3) Tillicum one-task smoke (job 654899): testbed shell in both arms, both
  submitted. It ran before the clock fix, so check `env_probe.json` (`"utc": "+0000"`) early in the real run.
- **Dec 19, decided:** first pass of the 128k run (ReAct + untrained ACM, 100 tasks, seed 1) on Tillicum, one night.
  If it looks promising, the fuller run (more seeds) goes to dumpling with `scripts/dumpling_128k.sh`, where one seed
  of both arms takes about 24 to 36 h (a step took 43 s there vs 13 s on an H200, 64k runs). Dumpling differs only in
  the per-task time limit (27000 s, not 9000 s) and in `APPTAINER_IGNORE_FAKEROOT_COMMAND=1`; without that helper
  `apt-get install` may fail, but agents tried it in only 3 of 594 v2.1 ReAct and ACM runs.
- **Dec 19, launched:** Tillicum job 655675 (128k, ReAct + untrained ACM, seed 1, 100 tasks, code at a8851c52), queued
  22:35. Runs: `runs/qwen35-9b-128k-v2.1env_{none,acm}_s1_tillicum_655675`. At most $21.60 (24 h limit); expect $9 to 12.
  **Dec 20, at 10 h 13 min:** clock check passed (103 of 103 `+0000`). Done: ReAct 46, ACM 41 of 100 each. The estimate
  above was too low: at this rate the job needs 21 to 25 h in total, about $19 to 21.60, and ACM may miss the 24 h limit
  by a few tasks. Tasks run in alphabetical order, so the finished ones are almost all Django; a partial run is not
  the stratified sample. If it times out, finish the missing tasks with `RESUME=1` into the same folders (first
  check for tasks cut off by the timeout but saved as blank, because resume skips those).
  The dumpling time estimates came from the same guess, so expect about double: 2 to 3 days on two GPUs, 4 to 6 on one.
  Next: `commit_run.sh`, score on Klone, compare with ACM Table 2.
- **Dec 19, dumpling:** the 5-task env check passes there and matches Klone on all 10 results. Before the fuller run:
  free disk space, the images, and a `SMOKE=1` run of `scripts/dumpling_128k.sh`. State at 22:35: disk1 111 GB free,
  disk2 61 GB free (we use 57 GB); GPU 0 idle, GPU 1 held by another user's vLLM server (22 GB).
  Sizes: the 100 images are 134 GB on Docker Hub (about 125 GB as `df` counts; median 1.15, matplotlib 3.1 each).
  One-GPU option: 8 tasks at a time, arms one after the other, about 2 to 3 days. Disk: 125 GB of images + about
  40 GB of unpacked tasks (estimate) = 165 GB, which does not fit. In 4 batches of 25 tasks, deleting each batch's
  images afterwards, about 70 GB, which fits on disk1 (111 GB free).
- **Dec 20, decided:** stop job 655675 and rerun with prefix caching. 22 of its first 100 finished runs were cut off by
  the 150-minute task limit (ReAct 8, ACM 14), so they cannot be compared with the paper. Keep the finished runs for
  the question of why our agent takes about 3 times as many steps as the paper's. Keep the 500-step limit.
  1. `scripts/cache_bench.sh` on dumpling (GPU 0, free) and Tillicum (at most $0.90). It replays 12 steps of 8 saved
     conversations without and with caching and compares speed and replies. No task images needed.
  2. Pass = clearly faster, and replies differ no more than two runs without caching do.
  3. Then set the task time limit and the cost estimate from the measured speed, and choose Tillicum or dumpling.
  Turn caching on with `PREFIX_CACHE=1` in either launcher (default off). At best 98% of each prompt can be reused.
  If caching fails, job 655675 can be resumed with `RESUME=1`.
  **Result (job 659881): passed.** 9.8x faster per step (14.3 s to 1.5 s), 99% of each prompt reused, replies as
  similar as two uncached runs. Dumpling was skipped: GPU 0 was taken by another user's vLLM (dhoon).
  Next: rerun ReAct + ACM on the 100 tasks on Tillicum with `PREFIX_CACHE=1`, everything else as job 655675, fresh
  output folders. Estimate (not measured at 16 conversations at a time): about 3 s per step, so 3 to 6 h and about
  $3 to 6. Ask Slurm for 12 h (cap $10.80). Keep the 150-minute task limit; it should no longer bind.
- **Dec 20, step analysis (report.md, "Why our agent takes about 3x"):** 55% of 128k steps and 35% of 64k steps are
  loops of the same command. Without loops the 64k agent takes about 90 steps, close to the paper's 75. Likely cause:
  the model's past reasoning is dropped (sent as `reasoning_content`, vLLM 0.21 reads only `reasoning`), so it stops
  thinking and repeats itself. Proposed, needs the user's OK:
  1. Let job 660082 (caching rerun) finish. It is the baseline: caching on, reasoning still dropped.
  2. Fix: send each past turn's reasoning as `reasoning` too (one change). Check on 2 tasks that the prompt now
     grows by the reasoning, and that the KV cache still hits.
  3. Rerun ReAct + ACM on the same 100 tasks with the fix. Compare loop share, steps, peak tokens, pass rate.
  The paper's tools (Part A Run B) wait until this is settled, since loops explain most of the step gap.
- **Dec 20, fix built:** `PASS_REASONING=1` (default off) copies each past turn's `reasoning_content` into `reasoning`
  in what we send and in our token count (`scripts/memory_agent.py`, `_with_reasoning`); the trace records
  `pass_reasoning`. Job 660082 finished, 100/100 per arm (baseline: caching on, reasoning dropped).
  Check, in order: (a) `scripts/check_reasoning_passthrough.py` on a Tillicum login node, free: does `reasoning`
  survive litellm? (b) 2 tasks that looped 400+ times (django-10973, django-12419; `configs/reasoning_check_2.txt`),
  both arms, at most $1.80. Pass = `analyze_step_kinds.py` says reasoning sent back "yes", cache hit rate stays high,
  and far fewer steps. (c) Then the 100-task rerun with the fix.
- **Dec 20, fix checked (job 662023, $0.04):** (a) passed, reasoning survives litellm. (b) passed: the 2 looping tasks
  took 21 to 51 steps instead of 149 to 500, with no loops, no empty reasoning, model-submitted patches, and cache hits
  at 93%. Caveat: 2 easy tasks, unscored. Next: (c) the 100-task rerun, both arms, with `PASS_REASONING=1`; score it
  and 660082 on Klone; then compare steps, peak tokens and Pass@1 with the paper (74.7/77.6 calls, 59k/46k, 0.489/0.508).
  Every earlier v2.1 number (64k sweep, 655675, 660082) has the bug and should be treated as the "reasoning dropped" variant.
- Tillicum cost, corrected: $62 for the six v2.1 jobs (about 69 GPU-hours) is $0.90 per GPU-hour, not the $0.59
  average noted in November. At 10 to 13 h the 128k job costs about $9 to 12.

## Update (Dec 20 2026, evening): loops as an early contribution
User's call: make "why coding agents loop, and how to stop it" one of the project's first contributions. Dig into
the cause first, then cures. What we know (report.md, "Loops, part 2"): passing reasoning back halves looping tasks;
the loops left are exact copies of the whole step and almost never end.
- **Hypotheses, each with a cheap test:**
  1. Dropped reasoning (tested: explains about half of looping tasks).
  2. Fixed per-request seed makes copies exact and permanent. Test: `sbatch scripts/loop_replay.sh` (at most $0.90).
     If fresh samples rarely copy, the seed is the main lock. Then rerun 100 tasks with a per-step seed (still
     reproducible) and nothing else changed.
  3. The model copies its own recent steps whatever the seed (self-reinforcing repetition, as in text generation;
     check Xu et al. 2022, "Learning to Break the Loop"). Same replay: if fresh samples still copy, this is it.
  4. Uninformative feedback: identical output gives the model nothing new (e.g. a grep that finds nothing).
     Check which command kinds and outputs start loops.
  5. Sampling: no presence or repetition penalty. The replay's `noseed_pp` condition gives a first read.
- **Cures, cheapest first:** sampling (per-step seed, penalty); harness (detect an exact repeat and say so: "you ran
  this exact command N times; the output did not change"); context (collapse repeated steps into one).
- **Measures for every test:** share of tasks with a loop, share of commands in loops, steps per task, Pass@1.
- **Order:** let 662057 finish and push; run the replay; decide the next 100-task run from its result.
- **Dec 21, 662057 finished (report.md, "Loops, part 3"):** looping tasks 72 to 42 (ReAct) and 84 to 33 (ACM). Tasks
  without a loop match the paper's calls and peak tokens closely; loops are now the whole gap. Next, in parallel:
  (a) score 660082 and 662057 on Klone, (b) `sbatch scripts/loop_replay.sh` on Tillicum. If the seed is the lock,
  the next 100-task run changes only the seed (per step); if not, test a harness-side repeat warning.
- **Dec 21, replay result (report.md, "Loops, part 4"):** the fixed seed makes the first repeat certain (100% vs 23%
  unseeded); after 10 copies the model copies 100% even unseeded; presence penalty does not help deep in a loop.
  Proposed next, one change at a time: (1) `SEED_PER_STEP=1` (seed = base seed + step number), 100 tasks, both arms,
  otherwise identical to 662057, about $3. (2) Then a harness rule that steps in at the first exact repeat.

## End of day Dec 21 2026: summary, and what to do next

**What changed (Dec 20 to 21)**
- Prefix caching on (`PREFIX_CACHE=1`): about 10x faster, same replies. A 100-task, two-arm 128k run now takes about
  3.2 to 3.3 h of agent time (was 12 h and still cut off), so about $3 instead of $11.
- `PASS_REASONING=1`: the model's past reasoning now reaches it again (vLLM reads `reasoning`, we sent
  `reasoning_content`). Looping tasks fell from 72 to 42 (ReAct) and 84 to 33 (ACM); first edit at step 16, not 42 to 77.
- Tasks that don't loop now match the paper: median 58 tool calls (paper 75 / 78), peak 55k / 49k (paper 59k / 46k).
- Loop replay (job 663519): the fixed `seed: 1` on every request makes the first repeat certain (100% vs 23% unseeded);
  after 10 copies the model copies itself 100% even unseeded. Loops are exact copies of the whole step and almost
  never end.
- New scripts: `analyze_step_kinds.py`, `analyze_loop_copies.py`, `check_reasoning_passthrough.py`, `loop_replay.py/.sh`.
- Runs: 660082 (baseline: caching, reasoning dropped), 662023 (2-task check), 662057 (100 tasks with the fix).
  Scoring of 660082 and 662057 is running on Klone (jobs 44471573 to 44471585).
- Decided: loops are an early contribution of the project ("why coding agents loop, and how to stop it").

**Tomorrow, in order**
1. **Read the Klone scores.** Pass@1 for 660082 vs 662057, per arm, split by loop / no loop and by how the run ended
   (model's `submit_patch` vs context stop vs step limit, the advisor's model vs harness split). Push the reports from Klone.
2. **Build `SEED_PER_STEP=1`** (seed = base seed + step number, so runs stay reproducible). Test it locally, then the
   2-task check, then 100 tasks, both arms, otherwise identical to 662057 (about $3, at most $5.40).
3. **Look at how loops start** in 662057: which command kinds, whether the output was empty or unchanged, at what step
   and context size. Replay the ACM arm too. Read Xu et al. 2022 ("Learning to Break the Loop") and the agent-loop work.
4. **Design the harness cure for what the seed fix leaves.** The pre-registered `loop` rule (docs/preregistration_flaws.md)
   only nudges after 5 repeats in 10 steps; the replay says that is too late (locked in by 10). Try stepping in at the
   first exact repeat: tell the model it ran the same command and got the same output, or drop the duplicate step.
5. **Prepare the Wednesday advisor meeting:** the paper match table, the loop story (two causes found, two cures), costs.

**Roadblocks before larger 128k runs (500 tasks, 3 seeds, more arms)**
- **Loops are still the main cost and the main gap to the paper.** A looping task takes about 330 calls and runs to the
  context stop or step limit; 33 to 42% of tasks still loop. Scaling up now would mostly buy loops. Fix them first.
- **Every result so far carries two harness bugs** (dropped reasoning, fixed seed). Earlier v2.1 numbers (64k sweep,
  655675, 660082) are the "buggy" variant; the large runs need a fresh baseline once both fixes are in.
- **ACM almost never compresses** (2 of 100 tasks). The paper's main ACM effect (peak 59k to 46k) is not reproduced, so a
  memory comparison at 128k is not meaningful yet. Revisit once loops are gone (loops may crowd it out), then check
  prompt and tool differences against the paper (their editor and submit tools).
- **Scoring capacity on Klone.** 400 more tasks means about 400 more images: Docker Hub pull limits and the shared
  scrubbed disk pool (it filled up twice on Dec 18 to 19). Unpack on compute-node disk, check `hyakstorage` first.
- **Environment check for new tasks.** Agent shell passed 97 of 100; the other 400 tasks need the same pre-flight check.
- **Compute.** Dumpling is busy with other users' jobs, so runs go to Tillicum ($0.90 per GPU-hour). A 500-task run
  needs about 16 h at the current pace: split it into several jobs under the time limit, or raise `WORKERS` (the GPU
  KV cache was only about 18% used).
- **Precision.** 100 tasks and one seed give Pass@1 within about +/-9 points; claims need more seeds or the full 500
  (the stratified order is nested, so the sample can grow).
- **Minor:** 1 to 2 tasks per run end in `RepeatedFormatError`; check what the model sent.
- **Dec 21, scores in (report.md, "Loops, part 5"):** Pass@1 ReAct 44% to 51%, ACM 49% to 48% with the reasoning fix;
  both at the paper's level (48.9 / 50.8), score change within noise. Solved tasks match the paper's peak tokens
  (60k / 48k vs 59k / 46k). Tomorrow's step 1 is done; continue with the per-step seed (step 2).
  Klone repo warning: `git gc` reports a bad tree object; likely scrubbed's 21-day deletion of old `.git` files. If it
  blocks a push, re-clone. Consider keeping the Klone clone outside scrubbed.

## Update (Dec 21 2026, evening): per-step seed and longer replay, built and ready to run
Built, tested with stand-in libraries only (`agent-venv` is not on the Mac). Run `scripts/test_step_seed.py` on a Tillicum
login node before any GPU job: it is free and uses the real agent library.
- `SEED_PER_STEP=1`: seed = base seed x 1,000,000 + step number. Off by default. The trace records `seed` and `seed_per_step`.
  The few ACM summary and recall calls keep the base seed.
- `sbatch scripts/loop_replay.sh depth`: 12 ReAct and 12 ACM loops, resampled after 1, 2, 3, 5 and 10 copies, with and
  without a warning. 3888 samples, about $0.15.

**Runs, in order**
1. Longer replay and the 12-task check (`configs/loop_check_12.txt`, both arms), at the same time.
   The check passes if the trace shows `seed_per_step: true`, `pass_reasoning: true`, and clearly fewer than 12 of 12 ReAct
   tasks loop. These tasks were picked because they looped, so some drop is expected from chance alone: the check is for
   bugs, not for the size of the effect. (662057 on these 12: exact loops ReAct 12, ACM 6; solved 5 and 6.)
2. 100 tasks, both arms, only the seed changed from 662057, about $3.
   Primary measure: tasks with an exact or a near loop (662057: ReAct 42 + 7, ACM 33 + 8). Also calls, peak tokens, Pass@1.
   - under 10 exact loops per arm: keep both fixes as the baseline, move on to why ACM rarely compresses;
   - fewer but still many, or exact loops turning into near loops: add the harness rule, designed from the replay;
   - about the same: the seed idea is mostly wrong, and the harness rule is the main cure.

(Dropped: moving the `loop` rule's text into the command output. The replay shows a user message works better, part 8.)

## Update (Dec 21 2026, night): what the failure analysis changes (report.md, "Loops, part 7" and "Failure analysis")
- **Order stays: the 100-task seed run goes first, with nothing else changed,** so it compares cleanly with 662057.
- **Then fix the three harness gaps,** each behind a flag: keep one `/tmp` per task, submit staged and new source files, and
  submit the current diff after `RepeatedFormatError`. The `/tmp` fix changes what the model sees, so it gets its own
  comparison. The other two only change which patch is saved.
- **Loop rule, if still needed after the seed run:** trigger at the second identical command and output. Compare a
  user-message warning with removing the repeated steps from the history (report.md, "Loops, part 8"). Loops before the first edit are the ones to stop.
- **Codebook for Wednesday:** the two-level table in report.md. Still to do: apply it to the 64k runs and update the
  LaTeX table.

## Update (Dec 21 2026, late): seed check passed, 100-task run next
- 668228 meets the pass rule: both flags on in every trace, exact loops 12 to 0 (ReAct) and 6 to 2 (ACM). **Next: the
  100-task run, both arms, only the seed changed from 662057.** Decision rules as written above.
- **Codebook after the final 3-seed 128k run:** keep the code definitions as they are and rerun `scripts/code_failures.py`
  on the final runs, so the new table compares directly with this one. Read a sample by hand, and add a code only if a
  new kind of failure shows up. Two people label the same sample for the kappa score.
- **Idea to keep (user, Dec 21): post-train the model out of looping.** Our loops give natural training pairs: the same
  history with a copied step (bad) and with a step that moves on (good). The point to train is the second copy. Only
  worth it if the seed and a harness rule leave loops behind.
- **Also worth keeping for the write-up:** loops start at 22k to 28k tokens, so a long context is not what triggers them.

## Update (Dec 21 2026, end of day): the seed run is in (report.md, "Loops, part 9")
- Exact loops 42 to 8 (ReAct) and 33 to 13 (ACM). ReAct meets the "under 10" rule; ACM is just above it.
  **Keep `PASS_REASONING=1` and `SEED_PER_STEP=1` as the new baseline.** A loop rule is now optional, not urgent.
- **Next, in order:** score 668716 on Klone; build the harness fixes (user: after this run); then why ACM rarely compresses.
- **One more harness fix to add:** cap the command output we save, so one runaway command cannot block a push.

## Update (Dec 21 2026, scores in): above the paper, not matching it
- Pass@1 is 61 (ReAct) and 63 (ACM), against the paper's 48.9 / 50.8 (report.md, "Scores for the seed run").
- **Questions to add to the email to the ACM author (user sends it):** Is the model's past reasoning sent back at each
  step? Is a fixed seed sent with every request? How often did runs loop or end without a patch? Did the containers have
  internet access?
- **Harness fixes, next:** one `/tmp` per task, submit staged and new files, submit after `RepeatedFormatError`, cap saved
  output. **New decision for the user: turn off internet in the task containers?** It did not change the scores here, but
  a model that can read the original pull request is a hole in any published number.
- **More seeds are needed before any claim** against the paper or between the arms: one seed is about +/-9 points.

## Design (Dec 22 2026): no internet for the agent, and the other harness fixes
User decision: the agent must not have internet access while it works.

**Facts.** The standard tools do not block the internet by themselves: SWE-bench creates its containers with no network
option, and mini-swe-agent starts them with only `--rm` (both read from source, Dec 22). The ACM paper used Modal sandboxes
and does not say whether they were online. So this is a stricter setup than the default, not a return to it. Say so in the
paper.

**How.** Each agent command already runs as its own `singularity exec`. With `NO_INTERNET=1` we add `--net --network none`
to those commands. The container then has only its own localhost. The model server, model calls and image downloads run
outside the container and are not affected. It also cuts the agent off from other services on the node, such as vLLM.
- Apptainer documents `none` as open to normal users, but not whether it works together with `--fakeroot` or on an install
  without setuid. Test on Tillicum first. Backup: run the same command inside `unshare --user --net`.
- **Check in every task, before the agent starts:** a web request must fail and a localhost connection must work (test
  suites start local servers). If either is wrong, stop the task. Save the result in `env_probe.json`.
- **Prompt unchanged.** Grading unchanged: it runs separately, and some of its setup needs downloads.
- **What we lose:** in 668716, 6 tasks per arm used the internet, mostly `pip install pytest` in sympy (sympy has its own
  `bin/test`) and web pages named in the issue.

**Other fixes, one switch each, all off by default:** one `/tmp` folder per task (`--bind`, deleted with the task); submit
staged and committed changes; submit the current changes after `RepeatedFormatError`; cap each saved command output.
Record in each trace which switches were on and when a submission fix changed the outcome.

**Next experiment, before the advisor meeting (Dec 23):** 3 seeds x 100 tasks x both arms on the fixed harness, one job per
seed, about 2.5 h and $2.50 each. First the 12-task check. The seed 1 run pairs with 668716. This turns on all fixes at
once, unlike our usual one change at a time: they are validity fixes we keep whatever the score does. The submission fixes
can still be separated, because the trace shows each task where they acted. `/tmp` and no internet cannot be separated.

**Built (Dec 22), tested on the Mac only.** `scripts/test_harness_fixes.py` passes 23 checks and the earlier tests still
pass. They use a stand-in for mini-swe-agent, so rerun the file on Tillicum with the real library.

| switch | what it does | where |
|---|---|---|
| `NO_INTERNET=1` | no network in the task container; checked at the start of every task | `testbed_env.isolate` |
| `KEEP_TMP=1` | one `/tmp` per task, in a private folder deleted with the task; checked the same way | `testbed_env.isolate` |
| `SUBMIT_STAGED=1` | submits all changes to tracked files since the task's own commit, also staged or committed ones | `memory_agent._submit_diff` |
| `SALVAGE_FORMAT=1` | three invalid replies in a row: submit the current changes (`submit_via` = `format_error`) | `memory_agent.step` |
| `SAVE_OUTPUT_CAP=200000` | keeps the first and last half of any longer output in the saved files; the model sees no difference | `memory_agent.add_messages` |

- New files the model never `git add`s stay out, because our prompt says so. Changing that means changing the prompt.
- The trace records the switches (`harness_fixes`) and whether the staged fix changed the patch (`staged_changed_patch`).
- **Still to check on Tillicum:** (a) `scripts/check_isolation.py`, one real image, no GPU: does the network flag work there
  with our other flags? (b) the 12-task check. A failed isolation check stops every task at its start with an empty patch.
- New run name part: `-hf` (harness fixes), e.g. `qwen35-9b-128k-v2.1env-pc-rs-ss-hf_none_s1_tillicum_<job>`.

**12-task check done (job 675367, Dec 22):** isolation and `/tmp` hold in 24 of 24 tasks; the submission fixes were not
needed. Loops, empty patches and peak tokens are a little higher than before the fixes, possibly by chance (report.md).
**Next: seeds 1, 2 and 3 on the 100 tasks, ReAct + ACM, all fixes on.** Then compare seed 1 with 668716 per task: loops, empty
patches, peak tokens, Pass@1. If loops are clearly up, turn `KEEP_TMP` and `NO_INTERNET` off one at a time.
Later: count loops where only a file name or number changes (django-11999), and patches left in `git stash`.

**Three seeds done (jobs 676150, 676151, 676152, Dec 22):** loops 14 (ReAct) and 11 (ACM) of 100, empty patches 8 and 6, no clear
sign that the fixes add loops (report.md). **Keep all five fixes on.** ACM used its context tool in 0 of 300 tasks.
- **Pass@1, mean of 3 seeds:** ReAct 57.7, ACM 61.3 (paper 48.9 / 50.8; before the fixes 61 / 63). Tied, and above the paper.
- **Next, after the advisor meeting:** one seed of summarize and mask with the same settings. At 128k a typical task peaks at about
  44k tokens, so memory hardly matters there. Ask the advisor whether the memory comparison should move to a smaller window.
- **To decide:** tell the model in the prompt that there is no internet. One loop of 440 steps came from a silent `curl -s`.
  This changes the prompt, so it moves us away from the paper's setup.
- **Ask the authors:** how often does untrained Qwen3.5-9B call `manage_context` and `query_memory` per SWE-bench task (Fig. 4 has
  only BrowseComp-Plus)? What is the SWE system prompt? How many tasks and trials?
- **Priority (user, Dec 22):** loops, and a faithful copy of the paper's ReAct and untrained ACM. The internet block is only a
  safeguard, not expected to change scores.
- **Done (Dec 23): T1 (neutral tool rule) and T2 (plus file editor) on 14 long tasks.** Both gave 0 `manage_context` calls and the same
  share of loops. **Keep both switches on**, as they are closer to the paper and showed no harm.
- **Replication run finished (Dec 23, Tillicum job 680340):** one seed of ReAct and ACM on the 100 tasks with both switches. Pass@1 is
  67 for ReAct (paper 48.9) and 58 for ACM (paper 50.8). `manage_context` calls are still 0. See report.md.
- **Pinned for the next work day (user, Dec 23), belongs to "ACM+":** a quick probe for compression. Take saved contexts from the 14 tasks (about half full, nearly full, and
  inside a loop) and ask only for the next step under each prompt idea below. Count how often it calls `manage_context`. No containers.
  Then run only the ideas that work on full tasks. Limit: the saved history was written without compression, which may hold the rate down.
- **Temperature stays at 0.6 (Dec 23, follows the user's doubt about changing it again).** We have already moved it from the default 1.0 (July) to 0 (July,
  August) to 0.6 (October). 0.6 is Qwen's own setting for precise coding, and all 128k seeds use it. The ACM repo's web search code
  sends no temperature, but its SWE-bench setting is not published. Change it only if the authors tell us their value.
- **After the replication, a separate arm "ACM+" (never mixed with the faithful one):** (a) marker as a share of the window, e.g. "62k of
  131k, 47%"; (b) name moments to compress (bug found, fix verified, same command repeated); (c) one worked example; (d) a harness
  reminder at 50% and 70%, counted apart from the model's own calls; (e) compress when a loop starts, which joins the loop work;
  (f) summary must keep edited files, test results and failed ideas. Last: training, as in the paper (50.8 to 53.0).
- **Ask the authors too:** sampling settings for SWE-bench, and whether their prompt tells the model which tool to call.
- **New codebook:** yes, but only after the replication setup is fixed, so it is built once on the final runs.

## Repo cleanup (Dec 23 2026)

A clone used to download about 1,010 MB, and 835 MB of it was trajectories. Git stores each file separately, so it misses that the files of one run repeat
each other. One 100-task run is about 170 MB loose, 10 MB in git and 3 to 4 MB as one zip.

- **Stay in the repo:** the 10 runs of the current setup (676150, 676151, 676152, 680117, 680118, 680340) with their scores and job logs. Their
  trajectories are one zip per run. New runs are committed the same way by `scripts/commit_run.sh`.
- **Zipped out:** every older run with real results, one archive per run with its scores, plus the old job logs. They go on the GitHub release
  `run-archive`. `scripts/fetch_run.sh <run>` brings one back to its old place. `archive/MANIFEST.tsv` lists them with checksums.
- **Dropped from the repo:** smoke tests and aborted runs. They were small, so one archive (`small-and-aborted-runs`) keeps them just in case.
- **History:** deleting files does not shrink a clone, so old commits have to be rewritten without these files. Now
  43 MB, all 378 commits keep author, date, message and code, but their ids change and GitHub's "Verified" marks are lost. All four branches were force-pushed.
- **Done Dec 23:** scores of 680340 pushed, 80 of 80 archives uploaded and checked, full old history saved as `archive/full-history-20261223.bundle`
  (on the Mac only, 952 MB), history rewritten and force-pushed. **Left:** replace the git data on Klone and Tillicum. Never push from a clone made before
  this, or the old history comes back. Commit ids from before Dec 23 only exist in the backup.

## 64k comparison before the probe (decided Dec 27 2026)
0. **Harness frozen as in 680340.** Reply limit stays 8,192 and command limit 60 s: they matter in 0.1% of replies and 5% of tasks, and a longer
   reply limit would cost 8k of a 64k budget (report.md, Dec 27). Only addition: `SALVAGE_CONTEXT`.
1. Tillicum: `python scripts/test_64k.py` in agent-venv, then `bash scripts/run_64k.sh smoke` (summarize and mask, 4 long tasks).
   Pass = both arms finish 4 tasks, summaries go from about 54k to well under half, outputs hidden, no switch off (`scripts/check_run.py`).
2. **All three seeds at once (Dec 27), so 64k is run only once:** `for s in 1 2 3; do bash scripts/run_64k.sh full $s; done`. Four arms x 100 tasks x
   3 seeds = 1,200 runs in 6 jobs of two arms (same CPU load as 680340). Estimate 2 to 4 h per job, 12 to 24 GPU-hours, $11 to $22; limit 8 h per
   job, $43. Basis: 128k task times cut at 54k, and summarize / mask taking 1.8 to 2 times as long as ReAct in the old 64k runs.
   **Started Dec 27: jobs 709711 to 709716.** By submission order 709711/13/15 are ReAct + summarize (seeds 1, 2, 3) and 709712/14/16 ACM + mask.
3. Score all 12 on Klone. These become the fixed 64k baselines: a later idea (ACM+) is one new arm with the same settings, not a rerun.
   Then code the failures of all four arms with the codebook.
   **Decided Dec 27: fill in 128k too, now.** `bash scripts/run_128k.sh`: ReAct + ACM seeds 2 and 3, summarize + mask seeds 1 to 3. 5 jobs, 1,000 runs.
   Estimate 12 to 22 GPU-hours, $11 to $20; limit $36. Result: 4 arms x 2 budgets x 3 seeds x 100 tasks, 2,400 runs.
   **Codebook (suggested):** develop on seed 1 only, starting with 680340, then add seed 1 of the new runs. Freeze the definitions, two people label a
   sample for kappa, then code seeds 2 and 3 with the frozen version. Main gap: "wrong logic" is 34 of 75 failures and does not say why.
4. Compression probe on contexts from these runs, where compression is actually needed.

Question it answers: does any memory method beat plain ReAct when the budget is tight? At most about 14 points are at stake.

Candidate RQs, not decided: (1) how much of agent failure comes from the harness, with loops as the case study; (2) when does context management
help a coding agent, by budget; (3) will a small model manage its own context, and what makes it do so (prompt, harness trigger, training)?
