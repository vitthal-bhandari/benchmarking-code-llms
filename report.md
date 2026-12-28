# Findings Report

_This file tracks findings, observations, and results as the project evolves._

---

## Phase: MVP1

_No benchmark scores yet — infrastructure/pipeline findings below._

### SWE-Bench Verified B1 (mini-swe-agent, no memory) — smoke test, Jul 13 2026

Pipeline: vLLM-served `Qwen/Qwen3.6-35B-A3B-FP8` (single L40S, `--max-model-len
65536`) + `mini-swe-agent` v2.4.5 via `hosted_vllm/` litellm provider +
Singularity/Apptainer sandboxing (Hyak has no Docker). 3-instance smoke test
(`smoke_run10/`, `astropy__astropy-{12907,13033,13236}`): **3/3 `Submitted`**
— first fully clean run of this pipeline end-to-end. (Task-level correctness of
the submitted patches not yet scored — see below.)

**Finding — vLLM tool-call-parser must match the model's actual tag format,
not just "a parser for the model family."** Qwen3.6 emits tool calls as
`<tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>`.
The `hermes` parser (common default recommendation for Qwen-family models)
expects a JSON-blob format instead and silently fails closed: it leaves the
API response's `tool_calls` field `null` and dumps the raw tags into `content`
rather than erroring loudly. mini-swe-agent correctly detects "no tool call
found," retries, and gives up after `max_consecutive_format_errors` (3) with
`RepeatedFormatError` — a generic-looking failure that is actually a specific,
diagnosable parser mismatch. Confirmed root cause by diffing a failing
trajectory's raw model output against vLLM's tool-parser source; fixed by
switching to `qwen3_coder` (matches the exact `<tool_call>`/`<function=`
sentinel tokens). Lesson: when an agent framework reports "no tool calls" or
similar format errors against a self-hosted vLLM model, check the raw
`content` field of the API response for an unparsed tool-call block before
assuming it's a prompting/model-capability problem — it may just be the wrong
`--tool-call-parser`.

**Finding — vLLM's `serve --help` no longer lists individual flags by
default** (this vLLM version groups them; use `vllm serve --help=<flag-name>`
or `--help=<ConfigGroup>`, e.g. `--help=tool-call-parser`, to see valid
choices for a specific flag). Also requires a GPU to build (fails on Hyak
login nodes with "Failed to infer device type") — run `--help` from an
allocated compute node, not the login node.

---

## Phase: MVP2 (Tillicum migration)

### 3-MODEL COMPARISON — SWE-Bench Verified, 125 instances, B1 (Aug 31 2026)

First full head-to-head. Generation on Tillicum H200s (mini-swe-agent, no
memory, **default sampling** — no imposed temperature), scored on Klone via the
Apptainer harness. Config is uniform across models except necessary per-model
serving accommodations (tool-call parser; Gemma4/North on vLLM 0.28 via
`.venv-new`; Gemma4 alone needs `MAX_TOKENS=8192` to not hang — see
serving-recipes). Slice `0:125` (astropy + django).

| Model | Raw resolve | Fair resolve (applied + ran) | Got to a fair test |
|---|---|---|---|
| **Qwen3.6-35B-A3B** | **62.4%** (78/125) | **79.6%** (78/98) | 98/125 |
| Gemma4-26B-A4B | 37.6% (47/125) | 59.5% (47/79) | 79/125 |
| North-Mini-Code-30B-A3B | 32.0% (40/125) | 59.7% (40/67) | 67/125 |

**Ranking: Qwen ≫ Gemma4 ≈ North.** Qwen wins on both metrics by a wide margin.
Gemma4 and North are nearly tied on *fair* rate (~59-60%) — comparable when they
produce a runnable patch — but their *raw* rates crater because they far more
often fail to produce one at all (the "got to a fair test" column: 98 vs 79 vs 67).

**Default sampling helped Qwen** vs. the earlier temp=0 run (58.6% → 62.4% raw),
consistent with the greedy-decoding-loop hypothesis. (Not a strict A/B — different
N and instance set — but directional.)

#### Failure taxonomy (Qwen & Gemma4), and what's fixable

Joining each eval outcome with its generation exit status:

**Qwen — 47 non-resolved:**
- **20 unresolved (capability)** — patch applied, tests ran, fix was wrong/
  incomplete. The genuine model ceiling; only B2 (memory)/a better model/pass@k
  moves this.
- **15 preds.json corruption (HARNESS BUG — recoverable!)** — the model produced
  a *clean, valid diff* (present in `info.submission` in the trajectory), but
  mini-swe-agent's patch extraction wrote **garbage into `preds.json`** — a
  human-readable "=== Final Patch Summary ===", or raw file contents, instead of
  the diff. `git apply` sees non-diff text → "unrecognized input" → scored as a
  failure that is **not the model's fault**. The `"No patch.txt found, using git
  diff"` class of bug, at scale. **Rebuild `preds.json` from the trajectories'
  `info.submission` and re-score → recovers up to 15 instances** (Qwen's true raw
  rate is therefore meaningfully higher than 62.4%, plausibly ~70-74%).
- **1 patch-applied-but-test-errored** (`django-12304`: patch introduced a
  Py-version-incompatible `boundary=` enum kwarg → import crash). Borderline
  capability.
- **11 empty** (8 RepeatedFormatError, 2 empty-Submitted, 1 LimitsExceeded) —
  edge cases; Qwen otherwise submits cleanly (125/125 generation-Submitted).

**Gemma4 — 78 non-resolved:**
- **32 unresolved (capability)** — model ceiling, as above.
- **27 empty — RepeatedFormatError (the dominant loss)** — Gemma4 rambles (leaks
  its `<|channel>thought` reasoning tokens), can't emit a clean tool call within
  `max_consecutive_format_errors`, and gives up with no patch. Fixes: (a) a
  **vLLM `--reasoning-parser`** for its channel format so the thinking is stripped
  and the tool call parses — the clean fix, serving-side; (b) **raise `MAX_TOKENS`**
  (16384) so it can finish rambling and still reach the tool call — a real but
  imperfect lever (trades against the slowness/hang the cap prevents).
- **9 LimitsExceeded** (250-step cap) + **7 ContextWindowExceeded** — its
  verbosity: long rambling trajectories hit step/context limits. A reasoning
  parser shrinks trajectories (helps both); trajectory summarization (B2) helps
  context; raising the step cap rarely helps an unproductive loop.
- **3 other** (2 apply-fail, 1 empty-Submitted).

**Fix priority:** (1) the `preds.json` rebuild is the highest-value, near-free
fix — recovers ~15 real Qwen wins with no re-generation; (2) a Gemma4 reasoning
parser is the biggest Gemma4 lever; (3) the capability misses (Qwen 20, Gemma4
32) are the honest ceiling and the target of the memory (B2) contribution.

### First scored SWE-Bench Verified B1 result on Tillicum — Aug 9 2026

`run_qwen_20_216375`: full-weights `Qwen/Qwen3.6-35B-A3B` (BF16, native
context) on a Tillicum H200, `mini-swe-agent` at temp=0, SWE-Bench Verified
slice `0:20` (all astropy). **Scored 0/20 resolved**
(`sb-cli-reports/swe-bench_verified__test__run_qwen_20_216375.json`).

**The honest denominator is 0/12, not 0/20.** Only 12 of the 20 were a fair
capability test; the other 8 failed for non-capability reasons:

| Bucket | Count | Cause |
|---|---|---|
| Clean patch (fair test) | 12 | 0 resolved — the capability signal |
| ContextWindowExceededError | 6 | The stale `--max-model-len 65536` default (this run predated the native-context fix); produced empty patches |
| Malformed patch | 1 (14369) | Agent emitted raw Python, not a diff |
| Prefix-corrupted patch | 1 (14508) | A real, correct-looking diff prefixed with mini-swe-agent's literal `"No patch.txt found, using git diff\n"` log line → un-appliable. **Harness bug worth fixing** — it silently converts good patches into failures. |

**This is now a genuine capability result, not an artifact.** The *same* 20-
instance slice has returned ~0 resolved across three independent configs —
Klone/FP8/65K, Klone/native, and now Tillicum/BF16/native — ruling out
quantization and hardware. Trajectory analysis shows the mechanism:
**"plausible but not exact"** — the agent reliably localizes to the right file
and writes a targeted fix for the *described* symptom, but misses the exact
behavior the withheld tests check (canonical: `7166` patches `isfunction` →
`isfunction or property` but not the `staticmethod`/`classmethod` paths the
gold patch also covers).

**Caveats that keep this from meaning "the model is weak":** (1) n=12 is tiny;
(2) all 20 instances are astropy — a single repo, unrepresentative of full
Verified (django/sympy/matplotlib/sklearn/…); (3) the harness is deliberately
minimal (single-shot, no memory/self-repair/retrieval) — this is the **B1
floor** the eventual B2 (memory) must beat, and vendor's ~73% comes from far
more engineered scaffolds. Near-0 on hard single-repo instances under a
minimal harness is expected and, for the research design, a clean baseline.

**`sb-cli` report schema is uninformative** (again): `resolved`/`unresolved`/
`error` all empty, everything dumped into `failed_ids`, so it cannot
distinguish "patch didn't apply" from "tests ran and failed". Patch
applicability has to be inferred from the local `preds.json` instead.

### CORRECTION — every 0% result above was a broken scorer, not the model (Aug 20 2026)

**Retracted: "This is now a genuine capability result, not an artifact"** (the
line above, re: `run_qwen_20_216375`). It was wrong. Advisor review (skepticism
about empty-prediction-file / scoring-path bugs) prompted a re-check of the raw
`sb-cli` report JSON, not just the headline resolved count, across all three
runs scored to date (`run_qwen_20_216375`, `run_qwen_100`, `run_qwen_temp1_b_222103`):

```
completed_instances: 0
failed_instances:    <submitted_instances>   (100%, every run)
resolved_instances:  0
unresolved_instances: 0
```

`completed_instances: 0` is the tell: in sb-cli's schema `failed` ≠
`unresolved` — `unresolved` means the harness ran the tests and the patch
didn't fix the bug (a real signal); `failed` means the evaluation job itself
never completed. **100% of our submissions across three independent runs
never finished evaluating at all**, including 77 well-formed clean patches
from `run_qwen_100`.

This turned out to be a known, currently-open, unresolved outage in sb-cli's
hosted evaluator: [swe-bench/sb-cli#27](https://github.com/swe-bench/sb-cli/issues/27),
[#28](https://github.com/swe-bench/sb-cli/issues/28),
[#31](https://github.com/swe-bench/sb-cli/issues/31) — multiple independent
users report identical `completed_instances: 0` on both SWE-bench Lite and
Verified since May 2026, with the *same* predictions files scoring correctly
against the official local harness. A SWE-bench maintainer confirmed on #27
(2026-06-23): *"we don't accept submissions anymore to any of our
leaderboards, not via the experiments repo and not via sb-cli... not sure
when/if we'll get to this issue."* Our first submission was Aug 9 — over a
month after the service was already dead.

**Fix: switched scoring to the official local `swebench` harness, run via
Docker on a Mac (Colima), CPU-only** — see the new "Scoring (local Docker
harness)" section of `README.md` and `scripts/install_eval_venv.sh` /
`scripts/run_local_eval.sh`. Two Apple-Silicon-specific gaps found and fixed
along the way: (1) the harness's dict-format predictions loader requires each
entry to carry its own `instance_id` key, which sb-cli's more lenient parser
didn't need (`scripts/prepare_harness_preds.py` converts); (2) SWE-bench's
Docker Hub images are x86_64-only with no arm64 manifest, so swebench's own
(platform-less) `docker pull` call 404s on Apple Silicon — fixed by
pre-pulling each image with `--platform linux/amd64` first
(`scripts/prefetch_harness_images.py`), so the harness's own `images.get()`
finds it locally and never calls its broken pull path.

**Re-scored `run_qwen_20_216375` (the only run re-scored so far): 10/20
resolved (50%), not 0/20.** Against the "ran at all" denominator (13 patches
that were well-formed enough to apply and execute — 6 were empty from the
pre-native-context `65536` cap, 1 was the malformed `14369` diff) that's
**10/13 (77%)**. `astropy__astropy-7166` — the instance previously singled out
in the "plausible but not exact" narrative below, based on reading the diff by
eye — is confirmed **resolved**, not almost-right. The prefix-corruption bug
(`14508`, `"No patch.txt found, using git diff\n"` leaking into the patch
body) also needs a correction: it *did* apply under the real harness (ended up
`unresolved`, not `error`) — so it cost us nothing in this run, though it's
still worth fixing since it's fragile by luck, not by design.

The rest of the "plausible but not exact" mechanism description below, and the
`run_qwen_100`/temp=1.0 comparison numbers, are pending re-score with the same
local harness — do not cite the old 0% figures for those until updated here.

### First trustworthy multi-repo B1 result — Qwen3.6-35B-A3B, 99 instances (Aug 25 2026)

Scored via the Apptainer harness on Klone (`scripts/run_apptainer_eval.slurm`);
cross-validated against Mac/Docker on the 20-subset (both 10/20, instance-for-
instance), so the backend is trusted. Breakdown produced by
`scripts/analyze_eval.py` (joins eval outcome × generation trajectory).

**Qwen3.6-35B-A3B · SWE-bench Verified · B1 (mini-swe-agent, no memory, temp=0)
· 99 instances (astropy + django):**
- **Raw resolve rate: 58/99 = 58.6%**
- **Fair resolve rate: 58/78 = 74.4%** (of instances that applied + ran tests)
- Consistent across repos: astropy 13/21 (62%), django 45/78 (58%) — not a
  single-repo artifact.

This **retracts the entire "~0% Pass@1" narrative** — that was the broken sb-cli
scorer (see the Aug 20 correction above), never the model. 58.6% raw is squarely
in the expected band for a strong ~30B MoE on a deliberately minimal ReAct
harness, and is the **B1 floor** the eventual memory contribution (B2) must beat.

Where the 41 non-resolved went (harness/infra vs. genuine capability):

| Category | N | Kind |
|---|---:|---|
| Unresolved (applied + tests ran, fix wrong/incomplete) | 20 | **Genuine capability miss** — the honest B1 ceiling |
| Empty — step-limit loop (250-step cap, no patch) | 12 | Harness/infra — **largest recoverable bucket**; consistent with temp=0 greedy-decoding loops (the temp=1.0 experiment targets exactly this) |
| Apply-failed — malformed (non-diff output) | 4 | Generation/format failure |
| Empty — context-exceeded / gen-timeout / other | 4 | Infra |
| Apply-failed — other (git apply drift) | 1 | Infra |

Key framing: **21 of 41 non-resolved are harness/infra losses, not the model
being wrong** — so the fair 74.4% is the honest capability number, and the
12 step-limit loops are a concrete, testable improvement lever. Note the
`14508` prefix-corruption case now lands in *unresolved* (it applied via the
`--3way`/`--reject` fallback chain this run) rather than erroring — the bug is
fragile-by-luck, still worth fixing but it didn't cost a point here.

---

**Local Docker scoring paused (disk) — `run_qwen_20_216375` is the only run
re-scored so far.** SWE-bench's per-instance eval images are large (~4GB
shared base per repo, but *read-only image layers alone* for the full
astropy+django `run_qwen_100` set consumed the entire 28GB Colima VM disk cap
— before even accounting for the writable container overlay each running
instance additionally needs, which is what actually failed first: 46
already-cached instances all errored with "no space left on device" trying to
*start*, 0 completed). Growing the VM disk further would have cut the Mac's
free space toward single-digit GB, so we stopped and tore the VM down instead
(host disk fully restored to baseline, ~41GB free). `eval-venv/` and the
`scripts/*eval*` tooling are kept (small, no disk risk) since they're proven
correct on the astropy case — resuming just needs more disk than this laptop
should spend, e.g. a cloud VM with real storage. `run_qwen_100` and
`run_qwen_temp1_b_222103` remain unscored by any trustworthy method as of this
writing.

### Tillicum serving — the fix chain (Aug 9 2026)

Standing up vLLM 0.21.0 for full-weights Qwen3.6 on a Tillicum H200 required a
sequence of fixes, each masking the next (all now baked into
`scripts/serve_vllm.slurm` + `serve_and_run_swebench.slurm`):
- **Multimodal encoder warmup** hangs/crashes on a text-only workload. Qwen3.6
  is a vision-language model; the encoder-profiling step hung 28 min on image,
  and capping only image moved it to video, which segfaulted. Fix:
  `--limit-mm-per-prompt '{"image":0,"video":0}'` (cap every modality).
- **MoE backend segfault (the real blocker).** vLLM auto-selects `FlashInfer
  CUTLASS` for unquantized/BF16 MoE on Hopper, and that TensorRT-LLM SM90
  CUTLASS kernel segfaults at the native level during the startup profiling
  forward pass. Fix: `--kernel-config.moe_backend triton` (found by reading
  `vllm/model_executor/layers/fused_moe/oracle/unquantized.py`, not guessing).
- **`module load gcc` is a no-op on Tillicum** — the system `/usr/bin/g++` is
  already 11.5.0, so the earlier "old gcc" theory was wrong; gcc was never the
  cause of the startup crashes.
- Full-weights BF16 (dropping the FP8 checkpoint) removes the need for
  DeepGEMM entirely on H200's 141GB — the FP8 choice was only ever a Klone
  48GB-L40S memory workaround.

---

## B2 — Memory management: first full 3-arm run (42 instances, cap 24k)

Setup: Qwen3.6-35B-A3B, SWE-Bench Verified `mem_subset` (42 context-stressing
instances), hard cap 24,000 tok, identical model + sampling (temp 0.6 / top_p
0.95 / top_k 20 / seed 0). One variable: the memory policy. Jobs 332110 (none),
332111 (summarize), 332112 (acm). Token counting = exact Qwen tokenizer
(calibration ratio **1.000** vs vLLM prompt_tokens on every arm).

| Arm | Submitted | Ctx deaths | Loopers | Total edits | Edits/inst | Voluntary | Peak median |
|---|--:|--:|--:|--:|--:|--:|--:|
| A1 none | 0 | **42** | 0 | 0 | 0.0 | — | 20,292 |
| A2 summarize | 25 | **0** | 15 | 347 | 8.26 | 0 (harness) | 18,117 |
| A3 acm | 25 | **12** | 5 | 195 | 4.64 | **0 / 195 (0%)** | 19,647 |

("Submitted" = produced a patch; correctness scoring on Klone still pending.)

### Findings
1. **A1 confirms the subset is genuinely cap-stressing:** 42/42 die at the cap
   with zero progress — the "cost of doing nothing" baseline.
2. **ACM Base behaviour reproduces at scale:** A3's voluntary rate is **0/195
   (0%)** — the untrained model never self-invokes `manage_context`; every edit
   was the 95% forced fallback. This is exactly the paper's Figure-4 claim
   ("even strong models lack the proactivity to manage their own context without
   dedicated training"), now shown for untrained Qwen.
3. **The two policies fail differently.** A2 (harness compresses directly,
   budget-aware, before every over-threshold call) **never overflows** (0 ctx
   deaths) but works harder (347 edits vs 195) and leaves 15 instances looping to
   the step limit. A3 (nudge-only, model-executed, fires at 95%) **dies 12×** —
   3 never compressed (ignored the nudge), 9 compressed but a single large
   observation still blew the budget. → open faithfulness question below.
4. **More edits ↔ lower success**, monotonic in both arms (advisor's hypothesis
   confirmed). Success by edit tercile: A2 14/14 → 9/14 → 2/14; A3 11/14 → 11/14
   → 3/14. Correlation(edits, success): A2 **−0.50**, A3 **−0.58**. Interpretation:
   edits are largely a *symptom* of a hard/long task, and each lossy compression
   also risks dropping needed context — both drive success down. (Correlation,
   not proven causation — the cap-sweep would separate the two.)

### Open faithfulness question (blocks the A3-death conclusion)
A3's 12 deaths depend on our choice that the 95% fallback only *nudges* (the
model must execute `manage_context`). If ACM's real `runner.py:930` instead
*hard-compresses* at the limit, A3 should never die from raw overflow and we
should add a harness backstop so A3 deaths reflect genuine non-proactivity, not
missing plumbing. Verify against ACM source before writing this up as a result.

### Deliverables
- `scripts/render_trajectory_html.py` now charts the real per-step ctx series
  (true sawtooth + cap line). Rendered set: `site/all/{none,summarize,acm}/`;
  advisor landing page + 4 hand-picked traces: `site/advisor/index.html`.
- `report_memory.md` (via `scripts/analyze_memory.py`) — the arm-comparison table.

### Next
- Klone Apptainer scoring → resolve rate (submitted ≠ resolved).
- Resolve the ACM 95% faithfulness question; re-run A3 if a backstop is needed.
- Re-derive `mem_subset` with the exact tokenizer (was chars/4); then cap sweep
  (16k/24k/32k) for the degradation-curve figure.

---

## B2 — 3 models x 3 arms, 99 instances, 64k budget (runs 3446xx)

Qwen3.5-9B, MiMo-V2.6-Distill-Qwen-9B, Gemma-4-12B-it. Identical model, sampling
and 64k budget within each model; the only variable is the memory policy. Token
calibration 1.000 on every run; zero `CalledProcessError` (local-SIF fix).

| Model | Arm | Sub. | OOC | Edits/inst | Voluntary | Peak | Steps | Ovh. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen3.5-9B | none | 30 | **66** | 0 | — | 57K | 123 | 0 |
| | summarize | 46 | **0** | 1.12 | 0 | 54K | 176 | 0.8% |
| | acm | 48 | 5 | 1.00 | **0** | 54K | 182 | 0.7% |
| MiMo-9B | none | 20 | **59** | 0 | — | 57K | 130 | 0 |
| | summarize | 30 | **0** | 1.54 | 0 | 54K | 191 | 0.8% |
| | acm | 37 | 2 | 0.70 | **0** | 54K | 183 | 0.6% |
| Gemma-4-12B-it | none | 62 | 27 | 0 | — | 35K | 71 | 0 |
| | summarize | 85 | **0** | 0.58 | 0 | 32K | 88 | 0.9% |
| | acm | 82 | 3 | 0.48 | **0** | 39K | 94 | 0.8% |

### Findings (behavioural — these are solid)
1. **Zero voluntary compressions across all three models.** Every one of the 216
   edits was harness-triggered (A2) or forced at the 95% threshold (A3), and
   `query_memory` was invoked once in the entire run. This is ACM's Figure-4
   claim reproduced at scale, and it now holds with the tools registered as real
   function calls — an earlier build asked models to type `manage_context` into a
   bash tool, which they ignored, and that artefact made forced compliance look
   like 0/6 when it is really 4/4.
2. **Memory management eliminates context death.** A1 pins at the ceiling (median
   peak 57,431 against a 57,344 usable budget) and loses 27-66 instances per
   model; A2 loses none and A3 loses 2-5. Submissions rise 60-85%.
3. **The failure mode shifts rather than disappearing.** `LimitsExceeded` climbs
   sharply in the memory arms (Qwen 3 -> 45, MiMo 18 -> 56): agents that would
   have died of context now exhaust the step limit instead. Memory buys
   exploration, not completion.
4. **Memory is nearly free** — summariser and retrieval calls cost 0.6-0.9% of
   agent tokens.
5. **Gemma is a different regime**: 35K peak vs 57K, far fewer deaths, highest
   submission rate; it solves in shorter trajectories and feels less pressure.

### Pass@1 (clean scoring round)
The first scoring round was void: the overlay directory was keyed by instance_id
inside the SHARED sif dir, so two runs grading the same instance mounted the same
writable overlay. 195 of 277 apply-failures (70%) were sandbox collisions, and
cached verdicts from that round could not be trusted either, since a contaminated
/testbed can yield a wrong verdict rather than a crash. After moving the overlay
under the per-run work_dir and re-grading all 891 with OVERWRITE=1, every job
reports "no sandbox failures detected" and apply rates rose from 25-80% to
67-100%.

| Model | A1 none | A2 summarize | A3 acm (Base) |
|---|--:|--:|--:|
| Qwen3.5-9B | 0.172 | **0.374** | 0.303 |
| MiMo-V2.6-Distill-Qwen-9B | 0.121 | 0.212 | **0.263** |
| Gemma-4-12B-it | 0.293 | 0.273 | **0.384** |
| *ACM paper, Qwen3.5-9B @128k* | *0.489* | *--* | *0.508* |

1. **Memory management improves resolve rate on every model.** Best memory arm vs
   A1: Qwen +118%, MiMo +117%, Gemma +31%. A3 beats A1 on all three.
2. **A3 beats A2 on two of three models** (MiMo, Gemma); A2 wins on Qwen. With both
   arms now firing at the identical trigger, that difference is mechanism only.
3. **The effect is far larger than ACM report.** Their ReAct->Base gap is
   0.489->0.508, just +3.9%, because at a 128K window SWE-Bench rarely applies
   context pressure at all (median peak ~23k). At our imposed 64k budget the cap
   actually binds -- A1 pins at the ceiling and loses 27-66 instances -- and the
   benefit grows to +31-118%. **The value of context management is a function of
   how tight the budget is**, which their single operating point cannot show.
4. Absolute numbers sit below theirs (0.172 vs 0.489 for ReAct) for three known
   reasons: a bash-only scaffold against their three tools (execute_bash,
   str_replace_editor, submit_patch), a 64k budget against 128k, and a
   99-instance subset chosen for context stress, i.e. harder than average.

---

## B2 — Cap sweep, Qwen3.5-9B, 32k / 64k / 128k (runs 3504xx)

Same 99 instances, `step_limit=500`, three memory policies at each budget.
Pass@1 pending Klone scoring; submissions and trajectory metrics below.

| cap | arm | Sub | OOC | Lim | edits | nudges | vol | steps | Mtok/inst | Mtok/submit |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 32k | none | 2 | **97** | 0 | 0 | — | — | 55 | 0.75 | **37.33** |
| | summarize | 59 | 1 | 39 | 815 | — | 0 | 311 | 4.32 | **7.25** |
| | acm | 44 | **26** | 29 | 817 | 906 | 0 | 290 | 4.07 | 9.15 |
| 64k | none | 33 | 65 | 1 | 0 | — | — | 120 | 3.38 | 10.13 |
| | summarize | 76 | 0 | 19 | 202 | — | 0 | 252 | 7.06 | 9.20 |
| | acm | 70 | 3 | 26 | 170 | 185 | 0 | 264 | 7.45 | 10.54 |
| 128k | none | 86 | 9 | 2 | 0 | — | — | 166 | 6.95 | **7.99** |
| | summarize | 86 | 0 | 12 | 17 | — | 0 | 199 | 8.96 | 10.32 |
| | acm | 81 | 1 | 15 | 29 | 28 | **2** | 231 | 10.60 | 12.96 |

### Findings
1. **The benefit of context management is a function of budget tightness, and it
   crosses zero.** At 32k the baseline collapses (2 submissions, 97 out-of-context)
   while memory recovers 44-59. At 64k the gap is 33 vs 70-76. At 128k all three
   converge and memory is slightly negative (86 / 86 / 81).
2. **Token cost crosses over too, in the same direction.** Cost per submission:
   at 32k memory is 4-5x cheaper (7.25M vs 37.33M), at 64k break-even, at 128k
   1.3-1.6x more expensive (12.96M vs 7.99M). Memory-operation tokens themselves
   are negligible (0.1-2.6%); the cost is that memory keeps agents running.
3. **Models comply with a forced nudge ~90% of the time** (906 nudges -> 817 edits
   at 32k; 185 -> 170 at 64k) now that the tools are registered as real function
   calls. The earlier bash-string build measured 0%.
4. **Voluntary compression exists but is vanishingly rare**: 2 of 99 instances,
   at 128k only, both firing at 82-99k context with zero nudges, i.e. genuinely
   unprompted. Zero voluntary compressions across all 987 edits at 32k and 64k.
5. **Nudge-based forcing is unreliable under hard pressure.** At 32k A3 still
   loses 26 instances to out-of-context while A2 loses 1, despite comparable edit
   counts (817 vs 815). A2 compresses unconditionally; A3 asks and sometimes the
   answer is no, or too late. 17 STOP_PROMPT escalations fired at 32k.
6. **Long trajectories are dominated by repeated commands, and the rate rises
   with budget**: exact-repeat share is 23% (32k) -> 39% (64k) -> 48-55% (128k).
   This is a function of trajectory length rather than compression (arms differ
   by <=7pp within a cap). It explains why 128k does not help: the extra budget
   is spent re-issuing commands, not on new work.

### Cap sweep: Pass@1 (clean scoring, 27/27 infra checks passed)

| budget | A1 none | A2 summarize | A3 acm | best memory arm vs A1 |
|---|--:|--:|--:|--:|
| 32k  | **0.020** | 0.364 | 0.273 | **+0.343 (18x)** |
| 64k  | 0.192 | 0.364 | **0.384** | +0.192 (+100%) |
| 128k | **0.485** | 0.394 | 0.434 | **-0.051 (-10%)** |

*ACM paper, Qwen3.5-9B at 128k: ReAct 0.489, ACM Base 0.508.*

1. **The benefit of context management is monotone in budget tightness and
   changes sign.** It is worth 18x at 32k, 2x at 64k, and is actively harmful at
   128k. *(Dec 8 2026: the 128k harm does not survive a second run; see "Headroom check".)* A single operating point cannot show this, and ACM report only the
   128k end, where their own measured gap is +0.019.
2. **Pipeline validation.** Our 128k baseline is 0.485 against their reported
   ReAct 0.489 on the same model and benchmark. Reproducing their baseline to
   within 0.004 with an independent harness is the strongest evidence we have
   that the rest of these numbers are trustworthy.
3. **At 128k we measure a small harm (-0.051) where they measure a small benefit
   (+0.019).** Both effects are small and ours is on 99 instances, so this may be
   noise or the single-bash-tool scaffold. It should not be reported as a
   contradiction without more trials.
4. **Memory arms submit more but convert less.** Resolved-given-submitted: 61%
   vs 100% at 32k (n=2), 47-54% vs 58% at 64k, 45-53% vs 56% at 128k. They
   rescue harder instances, so per-submission quality falls while total resolved
   rises. This is the same selection effect seen in the 64k 3-model run.

---

## A2 vs A3: harness effect or noise? (Nov 18 2026)

Question from the advisor meeting: A3 is almost never proactive (0 voluntary
compressions at 32k/64k; 2 instances at 128k), so in practice it is "A2 with a
different prompt". Why do the two arms score differently, and is the gap caused
by the harness or by chance? Script: `scripts/analyze_a2_a3.py` (no GPU; reads
`runs/` and `logs/apptainer_eval/`).

### What actually differs between the arms (from `scripts/memory_agent.py`)
The trigger is matched: A2 compresses at projected 62,259 tokens (0.95 × 64k),
and A3 nudges at the same raw count. Everything else differs:

| | A2 summarize | A3 acm |
|---|---|---|
| Prompt | stock mini-swe-agent | + ACM system addendum, + 2 tool schemas, + `[CURRENT CONTEXT TOKEN: N]` after **every** observation |
| Who compresses | harness, unconditionally | model, after a nudge (complies ~90%); 3 nudges, then STOP_PROMPT |
| What survives | last ≤3 turns verbatim + one summary that is **re-summarised** each time (range always starts at msg 2) | nothing verbatim; summaries **stack** (range starts after the previous summary) |
| Context after compression (median, Qwen 64k) | 4,542 tok | 3,429 tok |
| Failure path | none (0 OOC) | nudge refused or too late → OOC death (3 at 64k, **26 at 32k**) |

So "A2 + 4 proactive calls" is not quite right. A3 differs from A2 in its
prompt on every step, and in its compression mechanics whenever compression fires.

### Finding 1: two runs of the *same* arm disagree as much as A2 and A3 do
Qwen3.5-9B 64k was run twice per arm with the same model, sampling (temp 0.6, seed 0)
and budget: 344xx (step limit 250) and 350xx (500).

| arm | run 1 | run 2 | instances that flip | McNemar p |
|---|--:|--:|--:|--:|
| A1 none | 0.172 | 0.192 | 14 / 99 (14%) | 0.79 |
| A2 summarize | 0.374 | 0.364 | 31 / 99 (31%) | 1.00 |
| A3 acm | 0.303 | 0.384 | 28 / 99 (28%) | 0.18 |

Restricting to instances where the 250-step limit did not bind in either run
leaves the flip rate at 26–28%. The identical A2 config then even shows a
"significant" gap (28 vs 20 of 43, p = 0.04). A3's own rerun moved Pass@1 by
**+0.081**, more than any Qwen A2–A3 gap at 64k. Same-seed reruns also diverge
quickly: only 75–88% of rerun pairs issue the same first command, because vLLM
batching is not bit-deterministic across runs.

### Finding 2: A2 vs A3 per cell, split by whether compression ever fired

| cell | A2 | A3 | A3−A2 [95% CI] | p | never-compressed n: A2 vs A3 | compressed n: A2 vs A3 |
|---|--:|--:|---|--:|---|---|
| Qwen 64k s250 | 37 | 30 | −0.071 [−0.18, +0.04] | 0.28 | 17: 13 vs 13 | 82: 24 vs 17 |
| Qwen 64k s500 | 36 | 38 | +0.020 [−0.09, +0.12] | 0.85 | 25: 16 vs 14 | 74: 20 vs 24 |
| Qwen 32k s500 | 36 | 27 | **−0.091** [−0.17, −0.01] | 0.05 | 0 | 99: 36 vs 27 |
| Qwen 128k s500 | 39 | 43 | +0.040 [−0.06, +0.14] | 0.57 | 73: 35 vs 36 | 26: 4 vs 7 |
| MiMo 64k s250 | 21 | 26 | +0.051 [−0.06, +0.16] | 0.46 | 23: 14 vs 12 | 76: 7 vs 14 |
| Gemma 64k s250 | 27 | 38 | **+0.111** [+0.03, +0.19] | 0.01 | 50: 24 vs 29 | 49: 3 vs 9 |

- **Qwen at 64k and 128k: the gap is noise.** It flips sign between the two 64k
  runs (−0.071, then +0.020), and both values sit inside the same-arm rerun spread.
  The earlier claim in this report ("A3 beats A2 on two of three models… that
  difference is mechanism only") is **withdrawn**; one run per arm cannot support it.
- **Qwen at 32k: a real mechanism effect, favouring A2.** Every instance
  compresses (~8 times each), and A3 loses 26 instances to context overflow
  against A2's 1. The cause is the fallback: a nudge can be refused, a forced
  compression cannot.
- **Gemma at 64k is the one candidate for a harness effect favouring A3** (14 instances
  won only by A3, 3 won only by A2). Part of the gain is on instances that never
  compressed (24 vs 29), so the prompt rather than the mechanism would be
  responsible. Gemma is also the only model that reacts to the marker: in 0.84% of
  its pre-nudge turns it copies `[CURRENT CONTEXT TOKEN: N]` into its own output.
  There is no Gemma rerun, so we cannot yet tell this apart from noise.

### Finding 3: the prompt changes the trajectory immediately, but not the outcome
| pair (Qwen 64k) | same first command | same first 5 commands |
|---|--:|--:|
| A1 vs A1 rerun | 88% | 48% |
| A2 vs A2 rerun | 79% | 40% |
| A3 vs A3 rerun | 75% | 30% |
| A1 vs A2 (identical prompt) | 82% | 43% |
| **A2 vs A3 (different prompt)** | **51%** | **6%** |

A1 and A2 share a prompt and look like reruns of each other until the first
compression. A3's prompt sends half the trajectories somewhere else on step 1.
The 28 discordant instances at 64k s500 show this: several A3 "wins" are
instances where A2 hit the step limit after 6–7 compressions while A3 found a
different path and submitted in about 100 steps **without compressing at all**
(django-11179, -11119, -11551). This is path divergence, not memory management.

### Finding 4: Qwen does not notice its own context
Before the first nudge, 0 of 12,107 Qwen A3 turns at 64k (and 0 of 19,566 at
128k) reason about context, tokens or `manage_context`. The 5–9 regex hits are
all Django's `Context` class. The marker and tools are present but never
considered, so proactivity has no chance to emerge without a change to the
prompt or training.

### Conclusions for the advisor
1. On Qwen the A2–A3 Pass@1 difference is **within run-to-run noise** at 64k
   and 128k. It is neither a harness effect nor a proactivity effect.
2. Where the arms do differ reliably, the cause is the **fallback mechanism**
   (32k: nudge vs forced compression), not proactivity.
3. The A3 prompt changes behaviour (trajectories diverge on step 1) without
   changing the outcome distribution, which is consistent with a model that
   ignores the extra affordance.
4. **Methodological consequence:** single runs on 99 instances cannot resolve
   differences under about ±0.10 between arms. Arm comparisons need seeds
   (≥3) or more instances, plus paired tests. This applies to every arm table
   reported so far.

### Faithfulness audit against the ACM repo (Nov 18 2026)
Source read: github.com/lixiaochuan2020/agentic-context-management @ f06f90e
(`src/runner.py`, `history.py`, `prompts.py`, `tools.py`, `client.py`, configs).
This resolves the Sep "open faithfulness question".

| behaviour | ACM (default eval config) | ours | effect |
|---|---|---|---|
| A3 at 95% | straight to **STOP** (final answer, episode ends); the compress nudge fires only in `min_turns` / continue modes, up to 10× | 3 compress nudges, then STOP | almost all of our A3 compressions are nudge-driven, which ACM default would never produce. This is why our A3 behaves like A2 |
| ReAct baseline at 95% | **STOP** → final answer | none; dies with `ContextWindowExceededError` and an **empty patch** (97/97 at 32k, 65/65 at 64k) | our A1 is harsher than ACM's baseline, which inflates the memory benefit at 32k/64k |
| harness compression at 95% | never | never (A3) | consistent: ACM never compresses for the model |
| token marker | appended only to the **latest** tool message, in a copy (not stored) | appended to **every** observation, permanently | stale markers pile up in our context |
| `manage_context` range | since last boundary, **including** the calling turn; summaries stack | since last call, excluding the calling turn; summaries stack | minor |
| tool reply | the summary text itself: `[summary_id: N] <memory…>` | "compressed N messages, freed ~X tokens. Continue working." with the summary inserted earlier as a user message | plausibly drives A3's 95% "Let me start…" restarts |
| summarizer input | `[role] content`; tool calls dropped, reasoning kept (inline `<think>`, no reasoning parser) | `[role] content`; tool calls **and** reasoning dropped (our vLLM uses a reasoning parser, so `content=None`) | our summaries see strictly less than ACM's |
| query_memory | LLM-extracted answer | LLM-extracted answer | same |
| max_tokens | 16,384 | 8,192 | deliberate (small caps) |
| sampling | vLLM/model defaults | temp 0.6, top_p 0.95, top_k 20 (Qwen's recommended values) | probably equivalent |

Caveats: ACM released only BrowseComp-Plus code, so which mode produced their
SWE-bench Base number is unknown. All existing A1 numbers at 32k/64k should be read
as "A1 without a graceful stop"; how many of those deaths would score with a
STOP-and-submit is unknown until we rerun.

**Correction (paper, Fig. 4):** the near-zero memory-tool use there is GPT-5.5.
Untrained Qwen3.5-9B under ACM's harness calls `manage_context` 2.1× and
`query_memory` 0.6× per BrowseComp-Plus question, with no nudge (the nudge is scaling-mode
only). Our "0 voluntary" is therefore *not* a reproduction of ACM. It is a gap to
explain. Likely contributors, all addressed in harness v2: we never told the model its
context window; one-line guidance instead of ACM's strategy block; markers stamped on
every observation; tool replies that make the model restart. Also untested: task domain
and the bash-only scaffold. Full audit: `docs/acm_vs_ours.md`.

---

## B2 at 1000 steps, Qwen3.5-9B, 32k / 64k / 128k (runs 3530xx-3531xx + dumpling, Nov 25 2026)

Same 99 instances as the cap sweep, step limit raised from 250 to 1000. One run per
cell (seed 0) unless noted. Harness v1 except the last table. Scored on Klone with
the local swebench harness, 0 infra failures in every run.

| budget | A1 none | A2 summarize | A3 acm |
|---|--:|--:|--:|
| 32k  | **4** / 99 | 41 / 99 | 33 / 99 |
| 64k  | 19 / 99 | *invalid* (62/99, 12 h wall) | 50 / 99 |
| 128k | 43 / 99 | **48** / 99 | 47 / **93** |

Run ids: 32k 353099 / 353100 / 353101, 64k 353102 / 353103 / 353104, 128k 353105 /
353106 / 353107.
- 64k A2 (353103) hit the 12 h Slurm limit before 37 instances finished. Do not use it.
- 128k A3 (353107) is missing 6 instances for the same reason, so 47 is out of 93
  (at most 53/99 even if all 6 had passed).
- v1 A3 always includes the compress nudge (3 nudges, then STOP), so 64k A3 = 50 is
  "A3 with nudge", not ACM default.

**Why A1 is so low at 32k and 64k.** Harness v1 has no graceful stop for A1, so when
the context fills, the episode crashes with an empty patch.

| run | Submitted | ContextWindowExceeded (empty patch) | resolved |
|---|--:|--:|--:|
| 32k A1 | 4 | 95 | 4 |
| 64k A1 | 31 | 68 | 19 |

At 32k, A1 resolved every instance it submitted. It almost never got far enough to
submit. This is the "A1 without a graceful stop" caveat from the faithfulness audit.

### Harness v2 answers the "graceful stop" question (dumpling, seed 1)

`qwen35-9b-v2_none_s1_dumpling_20261119_170342` is A1 at 64k under harness v2. At 95%
of the window, v2 sends STOP as ACM does. If the model does not submit in that turn, the
harness submits `git diff`.

| 64k A1 | crashes | stopped at 95% (forced submit) | resolved |
|---|--:|--:|--:|
| v1, Tillicum H200, seed 0 (353102) | 68 | n/a | **19** |
| v2, dumpling A40, seed 1 | 0 | 51 (7 of them resolved) | **31** |

1. **A graceful stop is worth about +12 instances for A1 at 64k (19 → 31).**
   - 7 come directly from forced submits. Those diffs would have been thrown away in v1.
   - The rest come from runs that submitted normally (24 of 48 resolved).
   - So roughly half of the v1 A1 → memory-arm gap at 64k was the harness killing
     A1, not memory helping.
2. **This is not a hardware comparison.** Harness, seed and GPU all differ between
   the two rows, so 31 vs 19 cannot separate them. The hardware check needs a v2 run
   on Tillicum, same seed, which the planned Tillicum sweep provides.
3. **Every earlier A1 number at 32k/64k is a lower bound** on a fair baseline. The v2
   sweep (seeds 1-3, all arms) is what the A1-vs-memory comparison should be built on.

---

## ARM 0 (ReAct / A1) faithfulness check after harness v2 (Dec 1 2026)

### Task overlap: v1 vs v2, Qwen3.5-9B, 64k, same 99 instances
Three v1 runs (seed 0, step limits 250/500/1000; the limit never binds, max 467 steps)
and one v2 run (seed 1, dumpling).

| pair | both | only first | only second | McNemar p |
|---|--:|--:|--:|--:|
| v1-250 (17) vs v1-500 (19) | 11 | 6 | 8 | 0.79 |
| v1-250 vs v1-1000 (19) | 10 | 7 | 9 | 0.80 |
| v1-500 vs v1-1000 | 11 | 8 | 8 | 1.00 |
| v1-250 vs **v2 (31)** | 11 | 6 | 20 | 0.009 |
| v1-500 vs **v2** | 14 | 5 | 17 | 0.017 |
| v1-1000 vs **v2** | 15 | 4 | 16 | 0.012 |

1. **Per-task noise is large even when the total is stable.**
   - The three v1 runs score 17/19/19, but any two of them agree on only 10-11 solved tasks.
   - 14-16 tasks flip between two identical-config runs.
   - Only 7 tasks are solved in all three v1 runs, while 30 are solved at least once.
2. **v2 keeps what v1 reliably solved and adds new tasks.**

   | how often v1 solved the task | tasks | v2 also solves |
   |---|--:|--:|
   | 3 of 3 v1 runs | 7 | 6 |
   | 2 of 3 | 11 | 7 |
   | 1 of 3 | 12 | 8 |
   | never | — | **10** |

3. **The one "always solved" task that v2 lost (django-11066) is a formatting slip, not
   the harness.** The model submitted the file's contents instead of a `git diff`.
   - The same slip happens in v1 (1-2 per run) and in v2 (5 per run).
   - ACM's `submit_patch` tool makes it impossible. See the scaffold row below.
4. Each v1→v2 gap (16-20 flips, 4-6 against) is outside the v1-vs-v1 flip pattern
   (about 8 each way, symmetric). Seed and GPU are still mixed in. Tillicum v2 seed 1
   isolates hardware; seeds 2-3 give the v2 spread.

### Against the paper's claim
ACM Table 2 (SWE-bench Verified, Qwen3.5-9B, 128k): ReAct **0.489**, ReSum 0.475, ACON 0.480,
ACE 0.494, ACM Base 0.508, ACM post-trained 0.530. The pages we could read state no
instance count, trial count or variance for SWE-bench.

| our ARM 0 at 128k | Pass@1 | exits |
|---|--:|---|
| v1, 500 steps (350425) | 0.485 | 86 submitted, 9 context overflow |
| v1, 1000 steps (353105) | 0.434 | 84 submitted, 15 context overflow |
| v2 | not run yet | |

- The two v1 runs share only 36 solved tasks (12 / 7 flips). So the earlier claim
  "reproduces ReAct to within 0.004" was one lucky draw. The honest statement is
  **consistent with 0.489 within run-to-run noise.** 95% CI on one 99-task run is about ±0.10.
- v2 should score at or above v1 at 128k, because its STOP rescues the 9-15 overflow
  deaths. A v2 128k ARM 0 run, ideally 3 seeds, is needed before saying "reproduced".
- **The paper reports no 64k number, so the 19 → 31 result cannot be checked against it.**
- **Our subset is not representative of Verified.** `mem_subset_99` is the first 99 ids
  alphabetically: 78 django + 21 astropy, no other repos. ACM's set is unstated (likely
  all 500). Absolute numbers should be compared with that caveat.

### Differences that remain after v2 (re-audit of `docs/acm_vs_ours.md` against the code)
Resolved since the Nov 18 audit:
- **Reasoning in history is faithful.** Qwen3.5's chat template keeps `reasoning_content`
  for every assistant turn after the last real user message. In our trajectories the
  only user message is the task (observations are `tool` messages), so all past
  reasoning is re-rendered.
- ACM keeps reasoning inline as `<think>` in `content`. The template splits that out and
  renders it the same way. The prompt the model sees is identical in both setups.

Still different, most important first (* = affects ARM 0):

| # | difference | ACM | ours (v2) | likely effect |
|---|---|---|---|---|
| 1* | tool scaffold | `execute_bash`, `str_replace_editor`, `submit_patch` (no args, harness runs `git diff`) | one `bash` tool; submit by echoing a sentinel + `git diff` | non-diff submissions (5/99 in v2) and clumsier edits; largest remaining gap; changing it breaks comparability with all runs |
| 2* | token marker for ReAct | ReAct gets `[CURRENT CONTEXT TOKEN: N]` too | off for A1/A2 (`MARKER_ALL_ARMS=0`) | one flag; pending decision |
| 3* | when STOP fires | raw count ≥ 95%; with their local vLLM settings the server rejects the prompt at 87.5% first, so in practice their ReAct may end on overflow | projected count (raw + 8k reserve) ≥ 95%, always fires | ours is the documented intent; theirs may effectively be closer to our v1 |
| 4* | evaluation set | unstated (likely full 500) | 99 instances, django + astropy only | absolute Pass@1 not directly comparable |
| 5* | trials | unstated | 1 per run so far; 3 seeds planned | — |
| 6* | max_new_tokens | 16,384 | 8,192 | deliberate for 32k/64k; could match at 128k |
| 7* | system / task prompt | SWE prompt not printed in the paper | mini-swe-agent's SWE template + ACM context-window line | unknown |
| 8* | tool-call parser | `qwen3_xml` | `qwen3_coder` | probably minor; check format-error rates |
| 9* | sampling | no params sent (model's generation_config) | temp 0.6, top_p 0.95, top_k 20 | probably the same values |
| 10* | observation truncation / timeout | 300 s, "long output truncated" | mini-swe-agent's own truncation and timeout | unknown size |
| 11 | A2 kept turns | paper's summary agent keeps none | last 3 turns verbatim | pending decision (`A2_KEEP_LAST_K`) |
| 12 | summarizer input | reasoning, no commands | reasoning and commands | deliberate, documented "+" |

Items 2, 6, 8 and 9 are flags or config. Items 1, 4 and 5 are design decisions for the advisor.

---

## Headroom check: is there anything to learn about *when* to manage context? (Dec 8 2026)

Question for the internship proposal: before training a model to be proactive, is there
measurable headroom in choosing between "manage" and "don't manage" (A1 / A2 / A3),
beyond run-to-run noise? Script: `scripts/analyze_headroom.py` (no GPU; reads
`logs/apptainer_eval/`). Qwen3.5-9B, harness v1, two replicate runs per arm per budget
(s500 + s1000 at 32k/128k, s250 + s500 at 64k). 128k uses the 93 tasks scored in every
run (353107 is missing 6); 64k A2 353103 is excluded (wall-clock limit).

### Resolved per run

| budget | A1 | A2 | A3 | pooled A1 / A2 / A3 |
|---|---|---|---|---|
| 32k (n=99) | 2 / 4 | 36 / 41 | 27 / 33 | 0.030 / 0.389 / 0.303 |
| 64k (n=99) | 17 / 19 / 19 | 37 / 36 | 30 / 38 / 50 | 0.182 / 0.369 / 0.343 (sets 1-2) |
| 128k (n=93) | 47 / 42 | 39 / 48 | 43 / 47 | 0.478 / 0.468 / 0.484 |

### Finding 1: the naive oracle is mostly re-roll luck
"Solved by any arm" looks like large headroom: 40-48 vs ~38 at 32k, 49-52 vs ~37 at 64k,
58-60 vs ~45 at 128k. But a **second run of the best arm** recovers as much as, or more
than, a run of a different arm:

| budget | best arm (mean) | + 2nd run of best arm | + one A1 run | + one A2/A3 run |
|---|--:|--:|--:|--:|
| 32k | A2 (38.5) | **+10.5** | +0.2 | A3: +5.8 |
| 64k | A2 (36.5) | **+15.5** | +3.7 | A3: +15.2 |
| 128k | A3 (45.0) | **+11.0** | +9.5 | A2: +10.8 |

At 32k and 64k, A1 solves **zero** tasks that neither A2 run solved. Other arms add
nothing a re-roll would not.

### Finding 2: a per-task "which arm" router has no out-of-sample value
Choose the arm per task on one replicate set, score it on the other (both directions),
against the best fixed arm chosen the same way. Paired bootstrap over tasks, 5,000 draws.

| budget | router | best fixed arm | gain [95% CI] |
|---|--:|--:|---|
| 32k | 38.0 | 38.5 | −0.005 [−0.030, +0.025] |
| 64k | 31.5 | 33.0 | −0.015 [−0.066, +0.020] |
| 128k | 44.0 | 40.5 | +0.038 [−0.016, +0.065] |

The 128k "gain" comes from the fixed arm being picked on a noisy draw (A1 47 → 42), not
from per-task structure. With two draws per task this test can only rule out large
effects (roughly > +0.05-0.07).

### Finding 3: the "memory hurts at 128k" result was noise
A one-arm-per-budget router (A2 at 32k/64k, A1 at 128k) scores 0.386 out of sample vs
0.408 for A2 everywhere. Pooled over both runs, the three arms are tied at 128k
(0.478 / 0.468 / 0.484). The sign change reported in the cap sweep came from a single
draw (A1 48 vs A2 39 in set 1; A1 43 vs A2 48 in set 2).

### What this means for the proposal
1. **"Learn when to manage, including when not to" has no support at the harness level.**
   Memory is clearly better than none when the budget binds (32k; 64k under v1, partly
   because v1 A1 has no graceful stop: v2 A1 = 31). When it doesn't bind, nothing matters.
   That is a step function in budget, which a fixed threshold already captures.
2. **The reliably real effect is mechanism, not proactivity**: at 32k, forced compression
   (A2) beats nudged compression (A3), 0.389 vs 0.303 pooled. The model still never
   compresses voluntarily.
3. **The large headroom is consistency.** A second run of the *same* arm adds 10-16 tasks
   (+0.11 to +0.16). Pass@2 ≫ Pass@1 is where on-policy RL / self-distillation from a
   successful sibling run (SDPO-style) has signal. Whether context management is part of
   *why* siblings differ is untested: compare compression count and timing between passing
   and failing runs of the same task, same arm.
4. **Not measured here:** headroom in *compression timing* within an arm (compress at turn
   t vs t'). Arms vary policy, prompt and mechanism together. Timing headroom needs
   forked rollouts from saved states.
5. **Limits:** 2 replicates, 99 django/astropy tasks, and replicate sets differ in step
   limit. The CIs above are for this subset only.

## Sibling check: do passing and failing reruns differ in context management? (Dec 8 2026)

Follow-up to the headroom check. Most headroom is re-roll variance, so: when the *same*
setup passes a task in one run and fails it in another, is context management part of
the difference? Script: `scripts/analyze_siblings.py`. Same runs as the headroom check.
For each (budget, arm), the "mixed" tasks are those that passed in some reruns and failed
in others (4–43 per cell, 187 task-cells in total). Comparison is paired within task
(mean over passing runs minus mean over failing runs), with a sign test.

### Pooled across all 9 cells (sign test on task-cells; cells share tasks, so p is indicative)

| feature | pass > fail | pass < fail | p | reading |
|---|--:|--:|--:|---|
| step of first compression | 38 | 41 | 0.82 | **timing does not differ** |
| compressions per 100 steps | 52 | 52 | 1.00 | **rate does not differ** |
| compressions (count) | 34 | 57 | 0.02 | only because failing runs are longer |
| steps | 78 | 109 | 0.03 | failing runs run longer |
| context growth per step before 1st compression | 102 | 85 | 0.24 | verbosity does not differ |
| re-issue after compression (info-loss proxy) | 30 | 41 | 0.24 | no clear difference |
| share of exactly repeated commands | 71 | **116** | **0.001** | **failing runs loop more** |

Per cell, the only nominally significant results are at 64k A3 (repeat share p = 0.014,
re-issue p = 0.019). Neither survives correction for the 81 tests.

### Findings
1. **Whether a rerun succeeds has nothing to do with when or how often it compresses.**
   First-compression step and compressions per step are balanced between passing and
   failing siblings, in every cell that compresses.
2. **Compression does not visibly destroy needed information.** After a compression, the
   next 10 commands repeat something from the compressed span 10–15% of the time. The
   general repeat rate is 22–37%. Passing and failing runs do not differ.
3. **What separates them is looping and wrong answers.**
   - Failing siblings repeat earlier commands more often (pooled p = 0.001). Part of this
     is mechanical, since longer runs have more chances to repeat.
   - Failing runs usually end by **submitting a wrong patch**: 15–17 of 19–22 failures at
     128k, 13 of 20 at 64k A2, 9 of 21 at 32k A2.
   - Failures by running out of steps or context are the second path. They dominate only
     where v1 has no graceful stop (64k A1: 29 of 35).
4. **Heuristic limit:** "modified a file before the first compression" is ~1.0 for both
   groups, so a regex for edits cannot tell whether the fix was found before memory was
   needed. It needs a `git diff` replay at the compression step.

### What this means for the proposal
- At 9B on these tasks, the variance a sibling-distillation method would harvest is
  **problem-solving variance (looping, wrong fixes), not context-management variance**.
  A self-distillation project would still have signal. A claim that it teaches
  *proactive context management* would not be supported by these runs.
- Proactivity that does correlate with success here is **noticing you are stuck**
  (repeated commands) and changing course or verifying before submitting. That is
  measurable from existing logs, and the repeat rate is a dense per-turn signal.
- Still untested: forked rollouts (compress at turn t vs t′) and tasks with tighter
  budgets or longer horizons, where memory may matter more than on django/astropy.

## What fills a coding agent's context? (Dec 8 2026)

Script: `scripts/analyze_context_composition.py`. Qwen3.5-9B, 128k, A1 (no memory, so the
full history is intact), both reruns, 198 runs. Shares are by characters, not tokens.

| measure | mean | median |
|---|--:|--:|
| tool outputs as a share of context (the rest is the model's reasoning and commands) | 0.55 | 0.55 |
| share of tool output from an exact repeat of an earlier command | 0.33 | 0.29 |
| share of tool output from test or reproduction runs | 0.17 | 0.13 |
| share of tool output from commands naming a file the final patch changed (159 runs with a source patch) | 0.46 | 0.45 |

1. About half the context is tool output. In a coding agent, most of that output can be
   **regenerated from the repository**: a third comes from re-running a command already
   run, and a sixth is test or reproduction output that the next run supersedes.
2. More than half of the tool output concerns files the final patch never touches. "Which
   observations mattered" can be labelled automatically from the code, with no LLM judge.
3. The other half of the context is the model's own reasoning. That part *cannot* be
   regenerated, which is where summarising (ACM's `manage_context`, our A2) earns its keep.
4. Heuristics: repeat = identical command string; test = regex on the command; patched =
   the command names the file. Character shares overstate long log outputs relative to
   tokens.

## Fidelity table and failure taxonomy (Dec 15 2026)

Goal: list the flaws of each baseline as measured numbers before proposing anything.
Script: `scripts/analyze_failures.py` (writes `results/failure_taxonomy.jsonl`, one row per
run and task). It joins three raw sources per run: the agent's full message history
(`raw_messages.json`, `memory_trace.json`), the grader's per-test verdicts (`report.json`)
and the gold patch from SWE-bench Verified. 21 Qwen3.5-9B runs, 20 on harness v1 and one
on v2 (64k A1, seed 1).

### Fidelity: how close each baseline is to its source

ACM details are in `docs/acm_vs_ours.md` and the Dec 1 re-audit above. This table is the
one-line summary per baseline, plus one gap found today.

| baseline | source | what the source does | ours v1 (all runs but one) | ours v2 | still open |
|---|---|---|---|---|---|
| A1 ReAct | ACM paper App. A and repo | full history; STOP at 95%; told the window size | no STOP, no window line, so it dies on overflow with no patch | faithful on these points | tool scaffold (`submit_patch`), token marker for ReAct, 99-task django/astropy subset |
| A2 summary | ACM's Summary Agent (ReSum, ACON); also Codex-style summary (CLM's baseline) | harness summarises at a fixed threshold (90% in ACM Fig. 1) and drops **all** earlier messages | 95%, keeps the last 3 turns, re-summarises the old summary | same, plus reasoning and commands in the summariser input | `A2_KEEP_LAST_K` 3 vs 0 undecided; observation masking (The Complexity Trap) is a different baseline we have not run |
| A3 ACM | ACM paper and repo | agent calls `manage_context` and `query_memory`; summary returned as the tool result; STOP at 95% | summary inserted as a user message, which makes the model restart; 3 forced compress nudges | faithful (summary as tool result, STOP, repo prompts) | scaffold; ACM never released its SWE-bench code |
| all arms | SWE-agent autosubmits `git diff` when a run hits a limit | | **no salvage at the step limit**: the run ends with no patch | v2 salvages at the context limit only | **new gap, fix before more runs** (see Flaw 2) |

### Primary outcome per failed run

Codebook (first match wins). OVERFLOW: context ran out before a fix existed (v1 crash, or v2
STOP with an empty diff). STEP_LIMIT: hit the step cap without submitting. FORMAT: could not
emit a valid tool call. BAD_SUBMIT: submitted text that is empty, not a diff or does not
apply. WRONG_FILE: the patch applies but touches no gold source file. WRONG_FIX: touches a
gold file, a FAIL_TO_PASS test still fails. REGRESSION: breaks a PASS_TO_PASS test.

Share of failed runs, pooled over reruns (v1 unless marked):

| budget, arm | failed runs | OVERFLOW | STEP_LIMIT | FORMAT | BAD_SUBMIT | WRONG_FILE | WRONG_FIX | REGRESSION |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 32k A1 | 192 | **1.00** | 0 | 0 | 0 | 0 | 0 | 0 |
| 32k A2 | 121 | 0.02 | **0.54** | 0.02 | 0.07 | 0.05 | 0.17 | 0.13 |
| 32k A3 | 138 | **0.53** | 0.21 | 0 | 0.03 | 0.01 | 0.14 | 0.07 |
| 64k A1 | 242 | **0.82** | 0.02 | 0 | 0.02 | 0.01 | 0.09 | 0.04 |
| 64k A1 v2 | 68 | **0.53** | 0 | 0 | 0.07 | 0.01 | 0.18 | 0.21 |
| 64k A2 | 101 | 0 | **0.41** | 0.04 | 0.12 | 0.03 | 0.22 | 0.19 |
| 64k A3 | 179 | 0.08 | **0.47** | 0.02 | 0.06 | 0.03 | 0.20 | 0.15 |
| 128k A1 | 107 | 0.22 | 0.02 | 0.02 | 0.10 | 0.07 | 0.30 | 0.27 |
| 128k A2 | 111 | 0 | 0.14 | 0.03 | 0.12 | 0.11 | 0.28 | 0.32 |
| 128k A3 | 102 | 0.01 | 0.19 | 0.04 | 0.13 | 0.07 | 0.29 | 0.27 |

Step caps differ by run batch (344xx: 250, 350xx: 500, 353xx and v2: 1000), so STEP_LIMIT
shares are highest in the low-cap batches.

### Flaws, as measured

1. **ReAct runs out of context before it writes a fix (A1, 32k and 64k).** In v2 at 64k, the
   95% STOP fired in 51 of 99 runs, and **36 of those had an empty diff**: the agent was still
   exploring when the window filled. v2's graceful stop rescues runs that already have a fix
   (19 → 31 resolved), but it cannot rescue exploration that does not fit.
2. **Memory arms do not converge: they hit the step limit instead (A2, A3 at 32k and 64k).**
   This is 41 to 54% of their failures. These runs compress many times (median 18
   compressions at 32k A2) and keep exploring. **Most had already edited the repository**
   (51 of 65 at 32k A2, 52 of 84 at 64k A3), but the harness ends the run with no patch.
   Two causes are mixed here: a harness gap (no salvage at the step limit, unlike SWE-agent)
   and a real memory flaw (after many summaries the agent drifts or loops instead of
   finishing). Three tails read by hand show both: a run still running `git log` and `find`
   at step 1000 after 22 compressions; a run re-reading the same 12 lines six times in a
   row; and a run that wandered from the masked-array helpers to FITS code.
3. **v1 ACM restarts after every compression.** In 130 of 133 compressed A3 failures at 32k
   and 125 of 143 at 64k, the first reasoning after a compression starts over ("Let me start by
   exploring"). This is the known v1 bug (summary inserted as a user message). v2 fixes the
   mechanism, but no v2 ACM run exists yet to confirm the restart rate drops.
4. **Submission format slips are a steady 2 to 13% of failures.** 55 of the 82 BAD_SUBMIT
   runs submitted something that is not a diff (often the file contents or a prose summary).
   ACM's `submit_patch` tool makes this impossible. This is a scaffold flaw, not memory.
5. **At 128k, failures are about reasoning, not memory.** WRONG_FIX plus REGRESSION is 57 to
   60% of failures in every arm. Overflow is gone for A2 and A3 and is 22% for v1 A1, which
   v2's STOP should remove. No memory method can fix a wrong patch.

### Hypotheses this refutes

- **"Summaries lose the location of the bug."** The agent opened a gold file before its first
  compression and then patched the wrong file in only 2 to 4 failures per cell (out of 22 to
  143 compressed failures). Losing localisation is rare.
- **"Compression causes re-fetching."** In the 15 commands after a compression, 11 to 26% are
  exact repeats of an earlier command. In 15-command windows with no compression nearby, the
  rate is 35 to 59%. So agents repeat themselves a lot, but compressions do not cause it.
  Caveat: the control windows sit later in the run on average, which inflates their rate.

### What this means

- At 32k and 64k, memory decides whether the agent **finishes**, not whether its fix is
  right. The two biggest failure classes (overflow before a fix, and no convergence after
  many compressions) are both about finishing.
- At 128k, the remaining failures are wrong patches. Memory methods will not move 128k much.
  That fits the earlier finding that the arms tie at 128k.
- Three of the five flaws are partly harness gaps: no salvage at the step limit, no
  `submit_patch`, and the v1 restart. A fair comparison of memory methods needs those fixed
  first, or the comparison measures the harness.
- Heuristic caveats: "edited" is a regex over commands (sed -i, redirects into /testbed,
  python writes), so it is approximate. "Opened a gold file" counts any command that names
  the file. Restart is a regex on the first reasoning after a compression.

## Harness v2.1 at 64k, 3 seeds: ReAct vs ACM (Dec 16 2026)

Qwen3.5-9B, 99 tasks, 64k, 500 steps, 150 min task cap, seeds 1-3 (vLLM sampling seed),
two arms packed per H200. Runs `runs/qwen35-9b-v2.1_{none,acm}_s{1,2,3}_tillicum_*`,
scored on Klone (297/297 per arm, 0 infra failures). Summary and mask arms: scoring.

| arm | s1 | s2 | s3 | mean (sd) | solved by any seed |
|---|--:|--:|--:|---|--:|
| none (ReAct) | 31 | 36 | 37 | 34.7 (3.2) | 50 |
| acm | 38 | 34 | 28 | 33.3 (5.0) | 49 |

**Finding 1: the v2.1 harness fixes alone double ReAct.** v1 ReAct at 64k scored 17-19.
v2.1 ReAct scores 31-37, level with v1's memory arms (A2 36.5, A3 34.3). Most of v1's
"memory beats no memory" gap at 64k was the missing graceful stop, not memory.

**Finding 2: ACM is not used, so this run cannot test it.** Without the v1 compress nudge,
Qwen called `manage_context` in **6 of 297** tasks and `query_memory` in none. v2.1 ACM is
ReAct with two unused tools. The 1.4-task gap is noise: per task (0-3 seeds solved), ACM
is better on 14, worse on 18, tied on 67; paired sign-flip test p = 0.71.

**Finding 3: seed noise is larger than any arm effect.** Seed 1 vs seeds 2/3 of the
*same* arm disagree on 16-24 tasks. ACM's seed range (28-38) spans ReAct's mean. A single
seed per arm cannot separate methods at this scale.

How runs end (pooled over 3 seeds, n / resolved / empty diff):

| arm | submit_patch | forced at STOP | overflow (no submit) |
|---|---|---|---|
| none | 146 / 82 / 16 | 146 / 22 / 102 | 5 / 0 / 5 |
| acm | 184 / 82 / 53 | 109 / 18 / 64 | 3 / 0 / 3 |

- Half of ReAct runs reach the 95% STOP; 70% of those have made no edit. The binding
  constraint at 64k is exploration burning context before any edit.
- ACM obeys the STOP more often than ReAct, by calling `submit_patch` (often with nothing
  edited: 53 empty submits vs 16), not by compressing first.
- Patch precision is the same (60% vs 57% of non-empty patches resolve). ACM's patches
  fail to apply more often (16 vs 5).
- Cost per task: ReAct 127 steps / 3.65M prompt tokens; ACM 147 steps / 4.30M.

**Implications.**
- The advisor's causal question (do memory edits cause success?) needs runs where edits
  actually happen. In v2.1 the tool alone does not induce them. Options: the v1 nudge
  (confounds nudge with memory), or a harness-triggered ACM edit at a fixed threshold
  (ACM's own memory format, harness's timing), compared with A2 on the same timing.
- Any arm comparison needs 3+ seeds and a paired per-task test.

### Why tasks flip between seeds, and a failure codebook (Dec 16 2026)

Source: every ReAct and ACM run (594), via `scripts/analyze_v21.py` →
`results/v21_traj_features.jsonl`. Milestones come from the commands in `raw_messages.json`,
outcomes from the grader report, "right file" from the gold patch. About ten trajectories were
read in full to check that the codes match what happened.

**Codebook** (first match wins; simple on purpose):

| code | plain meaning | ReAct | ACM |
|---|---|--:|--:|
| NOT_FOUND | no patch; never looked at a file the fix belongs in | 8 (4%) | 14 (7%) |
| OUT_OF_BUDGET | no patch; found the file, ran out of context before editing it | 115 (60%) | 107 (54%) |
| WRONG_PLACE | patch only touches files the fix does not belong in | 4 (2%) | 7 (4%) |
| BROKE_EXISTING | patch breaks code that worked (an old test fails, or the code no longer imports) | 32 (17%) | 44 (22%) |
| WRONG_FIX | right file, nothing broken, but the issue is still not fixed | 34 (18%) | 25 (13%) |
| failed runs | | 193 | 197 |

Two flags explain most of the codes:
- **stuck**: a 10-step stretch where at least 8 steps rerun an earlier command and get the
  *same output* (no new information).
- **cut_off**: the patch was taken by the harness at the STOP, step or time limit, not
  submitted by the agent.

**What each code looks like in the trajectories.**
- *OUT_OF_BUDGET is a loop problem, not a search problem.* The agent finds the right file by
  step 3-4, like solved runs. Then half its steps (median 51%) repeat earlier commands with
  identical output, against 26% in solved runs. Typical loops: the same empty `grep` 186 times
  (django-11964); a correct fix written into `/tmp/fix.patch` 38 times and never applied
  (astropy-14309); near-identical `grep -A 30 | grep -B 30` chains whose large outputs fill
  the context in 78 steps (django-11299). Only 16 of 244 empty-patch runs ever wrote to a gold
  file.
- *BROKE_EXISTING is often a half-finished edit.* 47% were cut off by the harness, not
  submitted. 27 of 57 test-breaking patches fix the issue's tests but break one old test (for
  example, the right guard placed one line too early in django-11451). 19 more make the code
  fail to import, 8 of them by "fixing" numpy-compatibility code in files the task never
  touches (the agent's environment drifted after `pip install`).
- *WRONG_FIX is the right place with the wrong logic.* 55 of 59 edit the same region as the
  gold patch; 51 pass none of the issue's tests. Different seeds pick different hypotheses for
  the same bug (astropy-13579: one seed computes the dropped world value; another keeps the
  placeholder `1.0`).
- *NOT_FOUND and WRONG_PLACE are rare* (9% together): localisation is not the bottleneck.

**Why the same task flips between seeds.** 61 tasks flip in at least one arm (29 ReAct, 32
ACM); they hold 93 failed runs with a solved sibling of the same arm.

| failed run's code | n | what differs from the solved seed |
|---|--:|---|
| OUT_OF_BUDGET / NOT_FOUND | 58 | both seeds loop; the failed one loops longer and runs out of context |
| BROKE_EXISTING / WRONG_FIX / WRONG_PLACE | 35 | a different fix hypothesis, or cut off mid-edit |

- **Most flips (62%) are a race against the context limit.** 50 of the 58 solved siblings
  *also* hit the 95% STOP. They made their first edit to the gold file at step 69 (median),
  before the failed seed's STOP at step 118. Both seeds got stuck; the failed seed spent 72
  steps repeating itself, the solved seed 33. Whether the agent escapes a loop before the
  context fills is close to a coin flip, so the outcome flips.
- **The rest are the model sampling a different fix.** In 30 of 35 the two seeds edit the
  same files; the failed seed's logic is wrong or misplaced. 14 of the 35 were cut off mid-edit
  by the STOP (8 of the solved siblings were too, but finished in time).
- Test running is a weak separator: 22 of 35 failed seeds ran tests, against 27 of the solved
  ones. Across all patches, runs that ran tests resolve 64% vs 40%.

**Implications.**
- At 64k, the main failure is wasted context, not wrong localisation: 57% of failures are
  OUT_OF_BUDGET, and most of those are repetition loops. A memory method can only help by
  breaking loops or freeing context *before* the edit. Masking old outputs frees context but
  does not stop a loop; a cheap harness-side loop detector (same command, same output, k
  times) is an obvious baseline to add.
- Seed flips are mostly the same mechanism, so seed noise and the 64k budget are linked:
  more context, or fewer wasted steps, should cut flips as well as failures.
- Caveats: "found the file" means a command names it; "stuck" catches exact repeats only, so
  near-duplicate loops (django-11299) are undercounted; 59% of solved runs also trip the stuck
  flag at least once, so the share of repeated steps, not the flag, is the separating measure.

### All four arms at 64k, 3 seeds (Dec 16 2026)

All 12 runs scored on Klone (99/99 each, 0 infra failures). Paired test: per task, solved
seeds of the arm minus solved seeds of ReAct, sign-flip permutation over tasks.

| arm | s1 | s2 | s3 | mean (sd) | solved by any seed | vs ReAct per task (better / worse) | p | steps / task | prompt tokens / task |
|---|--:|--:|--:|---|--:|---|--:|--:|--:|
| none (ReAct) | 31 | 36 | 37 | 34.7 (3.2) | 50 | | | 127 | 3.7M |
| summarize | 52 | 44 | 46 | **47.3 (4.2)** | 63 | 34 / 8 | < 0.001 | 291 | 8.1M |
| mask | 36 | 36 | 35 | 35.7 (0.6) | 49 | 17 / 15 | 0.80 | 299 | 7.5M |
| acm | 38 | 34 | 28 | 33.3 (5.0) | 49 | 14 / 18 | 0.71 | 147 | 4.3M |

**Finding 1: the summary arm is the only one that beats ReAct, by 12.6 tasks (+36%).** It is
better on 34 tasks and worse on 8. It also costs about 2.2x the tokens and 2x the wall time,
because it keeps working where ReAct runs out of context.

**Finding 2: more steps alone do not explain the gain.** Masking runs as many steps as the
summary arm (299 vs 291) and gains nothing (35.7, p = 0.80).

**Finding 3: the summary helps by breaking repetition loops.**
- Of the 52 same-seed cases where the summary arm solved a task and ReAct did not, 40 were
  ReAct OUT_OF_BUDGET runs.
- In the 20 steps before a summary, 52% of steps repeat an earlier command with the same
  output; in the 20 steps after, 17%. Most runs get one summary (median 1).
- Example, django-10914 seed 1: the agent ran `sed -n '216,220p' storage.py` over and over
  from step 53 to step 373. The summary came at step 374; the next step stated the cause, the
  edit followed at step 406, and the task resolved. ReAct on the same seed ran out of context.
- Caveat: the summary fires when the context is 95% full, which is also when loops have
  piled up, so the before/after drop is partly selection. ReAct loops, however, usually
  last until the context ends, so a drop of this size is unlikely without the summary.

**Finding 4: masking does not break loops.** It removes old *outputs* but keeps every old
*command* in view, and loop commands are short. Masked runs that fail without a patch spend
59% of their steps repeating (ReAct: 47%). 43 of the 89 reach the 500-step limit with no edit.
Example, django-11532 seed 3: the same `git log --grep` 123 times, chasing a test the issue
mentions instead of fixing the code. Masked repeats also reach further back (median 83 steps
vs 43 for ReAct), which fits re-running commands whose outputs were masked.

**Failure codebook, all four arms** (share of failed runs):

| code | none | summarize | mask | acm |
|---|--:|--:|--:|--:|
| NOT_FOUND | 4% | 2% | 6% | 7% |
| OUT_OF_BUDGET | **60%** | 24% | 47% | 54% |
| WRONG_PLACE | 2% | 12% | 5% | 4% |
| BROKE_EXISTING | 17% | 32% | 24% | 22% |
| WRONG_FIX | 18% | 30% | 19% | 13% |
| failed runs | 193 | 155 | 190 | 197 |

- The summary arm moves the bottleneck from running out to fixing badly: OUT_OF_BUDGET falls
  from 115 runs to 37, while wrong or harmful patches rise from 70 to 115. Its patch precision
  is a little lower (55% vs 60%).
- **The summary arm has one failure ReAct lacks: it forgets where the fix goes.** WRONG_PLACE
  rises from 4 to 18. In 10 of the 15 with a summary, the agent had opened the right file
  before the first summary, then patched elsewhere after it.
- Its remaining OUT_OF_BUDGET runs are still loops (86% stuck), now ending at the 500-step
  or 150-minute limit instead of the context limit.

**Seed flips in the new arms.** Summary: 33 flip tasks; 32 of 47 failed runs did make a patch
(different fix, or cut off mid-edit in 13). Once loops are broken, flips come from the choice
of fix rather than from the race against the context limit. Mask: 29 flip tasks; the failed
no-patch runs repeat far more than their solved seeds (354 vs 98 repeated steps). Mask's
small seed sd (0.6) hides the same per-task churn as the other arms (21-22 tasks disagree
between seeds).

**Implications for the causal question.**
- The best-supported mechanism is: repetition loops feed themselves because the repeated
  commands stay in context, and a summary removes them.
- That is testable directly, with the same triggers as the summary arm:
  (a) reset the history at 95% *without* a summary (only the task and the current diff);
  (b) a harness loop detector (same command and output k times) that triggers the summary
  early; (c) summary with the file locations forced in, to remove the WRONG_PLACE losses.
  If (a) recovers most of the gain, the summary's *content* is not what matters.

## Flaw → evidence → fix → test, and where training is justified (Dec 16 2026)

Pre-registration with full definitions, predictions and run commands:
`docs/preregistration_flaws.md`. Flaw rules: `scripts/flaw_table.py`
(`results/flaw_features.jsonl`, 2,654 runs: Qwen v2.1 64k ×3 seeds, and v1 runs of Qwen
32k/64k/128k, MiMo-9B and Gemma-4-12B at 64k/128k). Ceilings and replay manifests:
`scripts/build_replay_manifest.py`.

**Decision rule.** A flaw is rule-fixable if its simplest harness rule recovers at least half of
its expected ceiling at no more than 1.5× the cost. The expected ceiling is the sum over the
flaw's failed runs of `p_solve`, the share of the 12 v2.1 runs of that task that resolved it.
Training is justified only for flaws that need learning, or whose rule is too costly.

| flaw (rule over the trajectory) | evidence (A1, Qwen3.5-9B, 64k, v2.1, 297 runs) | simplest fix | test that shows the fix works | status |
|---|---|---|---|---|
| **WRONG_ENV**: agent runs on conda base Python 3.11, not the task's testbed env | a harness bug: 914/1,188 runs print `/opt/miniconda3/bin/python`; about 87% `pip install` (pytz, sqlparse, `-e .`); in seed 1, 18 of 784 Django test commands printed a test summary, 133 died on an import error. Every model and budget. Not in The Complexity Trap's Docker runs (0/57) | `TESTBED_ENV=1`: testbed env first on PATH (cost: none) | T2: A1 + fix, 3 seeds, paired per task vs A1 v2.1 | fix written; smoke test first |
| **LOOP**: ≥ 8 of 10 steps repeat an earlier command and output | 185/297 runs; fail 70% vs 56%; expected ceiling 23.0 runs (7.7 pt), the largest model flaw. 103 of 128 failed loop runs mostly re-read code (cat/grep/sed). Qwen at all budgets, MiMo 69/99; rare in Gemma (14/99) | `loop`: repeated output replaced by a pointer to its first step; one nudge to edit or submit at ≥ 5 repeats in 10 steps | T1: replay 66 runs from the first stuck step, rule vs no rule, 5 samples each | replay ready |
| **UNTESTED**: patch with no test run after the last edit | 113/297; among patches resolve 53% untested vs 72% tested, breaks existing tests 22% vs 14%; ceiling 7.7 runs. Gemma never tests (0/145 patches) | `gate`: first untested submit refused once, told to run the existing tests | T1 replay (3 runs, descriptive); T3 full runs | ready; mostly needs T2 first, since tests cannot run in the wrong env |
| **HUGE_OUTPUT**: one observation > 30k chars | 37/297, ceiling 6.1 runs (2.0 pt). Gemma's main flaw: 60/99 runs, fail 80% vs 54% | `trunc`: keep 6k head and 3k tail of outputs over 10k chars | T3 full runs; Gemma held-out prediction | ready |
| **CUT_OFF**: patch taken at STOP mid-work | 44/297, ceiling 2.3 runs | `warn` at 80% of context | T1 replay (6 runs, descriptive) | ready, small |
| **TOOL_UNUSED** (A3): ACM tools never called | 291/297 runs; ceiling 36.3 runs (12.2 pt) | harness-triggered compression at 95% (= A2) | already run: A2 vs A3 +14 pt, above the ceiling, but 2.2× tokens and 2× wall time | **rule-fixable but too costly** → learning justified by cost |
| NO_EDIT, NOT_LOCALISED, SUMMARY_LOST | 9, 9 and 12 runs; ceilings ≤ 1.3 runs | none needed | — | too small to matter |

**What this means.**
- The largest single flaw is ours: the agent never ran in the task's environment. It hits every
  run of every model and budget, so absolute numbers so far are depressed for all arms, though
  arm comparisons share it. It must be fixed (T2) before any rule or training claim.
- LOOP is the largest model flaw, and the summary arm's gain is mostly loop breaking. Whether a
  cheap loop rule matches the summary (T1, T3) decides the main claim: if it does, the 2.2× cost
  of summarization buys nothing a rule cannot; if not, the residual is what training should target.
- The one flaw already classed as needing learning is TOOL_UNUSED, and the reason is cost, not
  accuracy: harness compression fixes it at 2.2× tokens. That matches CLM's success-gated
  efficiency framing: learn when and what to compress so the gain comes at lower cost.

**Flaws in previous approaches** (evidence in the pre-registration):
- **ACM:** its ReAct baseline has no graceful stop ("ends only when the model emits a final
  answer or hits the 128K context cap"), which in our v1 harness lost 15/99 runs to overflow at
  128k and halved ReAct at 64k. Its memory tools are left to an untrained model, which on SWE
  calls them in 6 of 297 runs; its SWE gain over ReAct (1.9 pt, one run, no variance) is smaller
  than our seed-to-seed churn and does not reproduce. Its SWE harness is not released.
- **The Complexity Trap:** masking keeps the agent's commands, so loops continue under the fix
  (43/89 of our mask OUT_OF_BUDGET runs reach 500 steps). Their Qwen3-32B trajectories rarely
  loop (1/57), so the flaw appears at 9B, which their study does not cover.
- **CLM:** finds the same under-management at 9B on TerminalBench (no context edits in half the
  tasks); convergent evidence, not a flaw.
- **mini-swe-agent on Singularity:** commands run outside the testbed env. Any HPC study using
  it this way shares WRONG_ENV (root cause to confirm with the smoke test).

**Not done yet.** The κ check (packet in `labels/kappa_flaws/`, needs two human coders), the
smoke test, and runs T1 to T3. No verdict above except TOOL_UNUSED uses new data.

## WRONG_ENV incident report (Dec 17 2026)

**What happened.** Agent commands ran on conda's base Python 3.11 instead of the task's
`testbed` env, in every run so far. Grading was never affected: the grader's eval script runs
`source /opt/miniconda3/bin/activate; conda activate testbed` itself.

**Root cause (from source; cluster confirmation pending).**
- mini-swe-agent 2.4.6 runs each command as a fresh `singularity exec --contain --cleanenv
  --fakeroot ... --writable <sandbox> bash -c CMD` (defaults in
  `SingularityEnvironmentConfig`; our repo never set them).
- `bash -c` is non-interactive, so it reads no .bashrc. mini-swe-agent's `swebench.yaml` sets
  `BASH_ENV=/root/.bashrc` to fix that, and says so in a comment, but the config was written for
  Docker.
- Under `--contain`, singularity gives the container an empty home instead of the image's
  `/root`. bash skips a missing BASH_ENV file without any message.
- The testbed env is in the image (one agent listed `/opt/miniconda3/envs/testbed/`). No run
  ever printed HOME or `/root`, so this step was a hypothesis until the Klone oracle confirmed it (below).
  `scripts/env_oracle.py` part 0 tests it flag by flag.
- In time: it started with the first SWE-bench run in July 2026. Git history shows no change to
  the exec flags, because we never set them.

**How far it reached** (`scripts/env_incident.py`; 52 runs with raw messages, 4,821 task runs).
- 90% of task runs show a signature: the base interpreter path, a pip install, or a missing
  module. By model: Qwen 93%, Gemma 87%, MiMo 84%.
- The bug is in every cluster (Tillicum and dumpling), budget (32k/64k/128k), harness version
  (v1, v2, v2.1) and arm.
- Only 174 task runs found the testbed env on their own, 160 of them MiMo.
- The Complexity Trap's Docker trajectories (Qwen3-32B) show 0/57 pip installs. That is the
  external reference for what a correct env looks like.

**Impact** (Qwen 64k v2.1, 297 runs per arm).

| arm | resolve | runs that tried a test | tried, none ran ("blinded") | executed test cmds that ran | died of env | Django pytest missing | misuse |
|---|---|---|---|---|---|---|---|
| none | 35% | 54% | 36% | 42% | 15% | 20% | 14% |
| summarize | 48% | 83% | 46% | 41% | 15% | 17% | 18% |
| acm | 34% | 58% | 43% | 38% | 17% | 23% | 16% |
| mask | 36% | 54% | 36% | 32% | 11% | 21% | 22% |

- **Testing was broken more often than it worked.** Of executed test commands, only 32% to 42%
  ran.
  - The env killed 11% to 17% outright: no pytz, asgiref, sqlparse, erfa or numpy, or old repo
    code failing on Python 3.11 (`collections.Mapping` removed, unpicklable tracebacks, numpy 2).
  - Another 17% to 23% were `python -m pytest` on Django. That may fail in testbed too, since
    Django uses `runtests.py`. The oracle checks this.
- **Many runs repaired the env themselves.** 81% of runs pip-installed dependencies and the
  repo (`pip install -e .`), and the tests that ran imported `/testbed/django`. So tests that ran
  tested the right code, on the wrong Python with newer dependencies. Only 2 runs installed
  PyPI's Django.
- **Direct cost is small.** About 6% of steps (median 6 to 12 per run) go to env repair.
- **The resolve effect may be smaller than assumed.** Blinded runs resolve as often as runs
  whose tests ran: A1 53% vs 52%, A2 58% vs 48%. Runs that never tried to test resolve 15% to
  20%; that is selection, since those runs mostly ran out of budget first.
  - The earlier "tested patches resolve 72% vs 53%" comparison mixes two things: being able to
    test, and choosing to test.
  - So the fixed-env gain must be measured, not inferred.
- **Bias between arms: probably small, not zero.** Env repair takes a similar share of steps in
  every arm (4% to 6%). The env-death rate per test command is similar (11% to 17%). Summarize
  tries tests far more often (83% of runs vs 54%), so it is more exposed to the bug, not less.
  - Nothing here suggests the bug manufactured A2's lead.
  - But the lead was measured in a broken env, so A2 is rerun with the fix (T2, Amendment 2c).
- **Codebook.** No failure class is mainly an env failure; env share is 2% to 6% in every
  class. BROKE_EXISTING (171 runs) and WRONG_FIX (142) are where better testing could matter:
  only 20% and 39% of those runs ever ran a test.
- **External anchor.** A model card reports base Qwen3.5-4B at 44.8% on all 500 Verified tasks
  with mini-swe-agent. Our 9B A1 is 35.0% (34.7 of 99) on our 99-task subset. The subsets and budgets
  differ, so this only hints that our absolute numbers are low. The card is unverified.

**Why we missed it.**
- The failure is quiet. bash ignores a missing BASH_ENV file, and the agent then repairs the env
  with pip. Runs did not crash, and scores were plausible.
- The grader activates its own env, so scoring could never reveal it.
- We trusted a default config whose comment claimed to handle the env, without checking it on our
  container runtime (Singularity, not Docker).
- Our checks compared scores and read trajectories for model behaviour. None asked the
  environment a question, such as "which python?" at step 0. The first agent to ask (an astropy
  run) printed `/opt/miniconda3/bin/python3, Python 3.11.5` and nobody read it.
- What would have caught it is a canary: one probe command at task start, recorded and asserted.
  It exists now.

**The fix** (`scripts/testbed_env.py`; `TESTBED_ENV=1` in `run_memory_swebench.py`).
- Write the line SWE-bench puts in `/root/.bashrc` (`source conda.sh && conda activate testbed`)
  to `/opt/swe_activate_testbed.sh` inside the persistent sandbox, and point BASH_ENV at it.
  This does not depend on HOME.
- Also set the testbed PATH and conda variables, so a skipped file still lands on testbed.
- The activation exports a marker, so the probe can tell which mechanism worked.
- Every task now writes `env_probe.json` (HOME, /root, BASH_ENV, sourced or not, which Python).
  With the fix on, a task whose shell is not on testbed stops with an error.
- `REPLAY_MANIFEST` together with `TESTBED_ENV=1` is refused, because replays must reproduce the
  broken env.
- 12 new offline checks reproduce the bug (missing BASH_ENV file → base Python) and cover the fix
  and the fallback with real non-interactive bash. The suite passes 96/96.
- While building the test, bash on this Mac silently skipped a readable BASH_ENV file inside the
  test process. That is the same failure class, and it is why the PATH fallback and the "sourced"
  marker exist.

**The test that proves it** (`scripts/env_oracle.py`, Klone: `sbatch scripts/env_oracle.slurm`).
- The grader is the oracle. For 3 Django and 2 astropy tasks, the grader's own eval script runs
  inside the agent's exact shell, with the grader's env lines and `pip install -e .` removed.
- Pass = the unpatched repo fails some FAIL_TO_PASS test, and with the gold patch SWE-bench's
  `get_eval_report` says resolved.
- Expected: broken env FAIL, fixed env PASS. A broken PASS would mean the oracle can't see the
  bug.
- Part 0 prints the flag-by-flag root-cause matrix.

**After the fix** (pre-registered, `docs/preregistration_flaws.md` Amendment 2).
- First a 20-task A/B (A1 and A2, seed 1, `configs/env_ab_20.txt`) against the broken seeds 1 to
  3 on the same tasks: `scripts/env_incident.py --ab`.
- Predictions:
  - canary ok ≥ 99%;
  - pip-install runs ≤ 10%;
  - env deaths ≤ 2% of test commands;
  - A1 executed tests that run ≥ 65%;
  - A1 runs with a test that ran 18% → 35%;
  - resolve A1 +5 (−5 to +15), A2 +3, A2 still ahead.
- Then T2/T3 with A2 added (3 packed jobs). The resolve prediction is deliberately wide, given
  the blinded-run finding above.

**Oracle result (Klone job 44309505, Dec 17 2026): broken False, fixed True. The fix passes.**

| Task | broken shell | fixed, unpatched | fixed, gold patch |
|---|---|---|---|
| django-11099 | `No module named 'django'` | 2 failures of 22 tests | 22 pass, resolved |
| django-11133 | `No module named 'django'` | 1 failure of 65 | 65 pass, resolved |
| django-11179 | `No module named 'django'` | 1 failure of 42 | 42 OK (1 skipped), resolved |
| astropy-12907 | `pytest: command not found` | 2 failures of 15 | 15 pass, resolved |
| astropy-14309 | `pytest: command not found` | 1 failure, 141 pass | 142 pass, resolved |

- In the broken shell no test started, even with the correct patch applied. So an agent with a perfect fix
  could not have confirmed it there without first repairing the environment.
- Root cause confirmed flag by flag. The image's `/root/.bashrc` holds the activation line. Under our flags
  `/root` is empty and Python is conda base. Dropping `--cleanenv` changes nothing. Adding `--no-home` to
  the same flags brings `/root` and the testbed Python back. So the cause is the home directory that
  singularity mounts over `/root`. Dropping `--contain` mounts the host user's home instead, so that is
  not a fix.
- django-11099 shows 1 of 3 FAIL_TO_PASS tests passing before the patch. `test_help_text` passes
  either way. The two tests about the bug do fail. This is a quirk of the task's test list.
- Limits: 5 tasks, 2 repos, Klone only, and the in-file copy of mini-swe-agent's shell (mini-swe-agent
  was not importable there; the copy was compared with the 2.4.6 source).

**Not done yet.** A real agent run with the fix on Tillicum, the 9 other repos in the new sample, the A/B
and T2/T3. The oracle shows the shell is right. It says nothing about how much scores will change.

## ACM Table 2 vs our 128k runs: scores are close, behaviour is not (Dec 17 2026)

Source: paper Table 2 (SWE-bench Verified, Qwen3.5-9B, 128k) and our `memory_trace.json` files.
No v2.1 run exists at 128k; the rows below are harness v1, broken env, 99 tasks.

| | Pass@1 | tool calls per task | mean peak tokens |
|---|--:|--:|--:|
| paper ReAct | 0.489 | 74.7 | 59k |
| ours ReAct (350425, 353105) | 0.485, 0.434 | 167, 187 | 73k, 75k |
| paper ACM Base | 0.508 | 77.6 | 46k |
| ours ACM + nudge (350427, 353107) | 0.434, 47/93 | 232, 230 | 76k, 77k |

- Our agent makes over twice as many tool calls. A turn cap alone does not explain it: cutting our
  ReAct runs at 150 steps gives their 59k peak but 124 calls; cutting at 75 gives their call count
  but a 38k to 39k peak. Their steps carry more context each, which points at the tool scaffold
  (`str_replace_editor` views, `submit_patch`) and not only at a limit.
- In the paper ACM lowers the peak from 59k to 46k. Ours does not lower it, so their untrained model
  compresses on SWE-bench and ours almost never does. This is the main thing to reproduce.
- So a matching score is not enough. Match Pass@1, tool calls and peak tokens together.
- The paper gives no SWE-bench instance count, trial count, step limit or sampling settings.
- Split sizes: BrowseComp-Plus has 680 train / 150 eval, 4 trials. For SWE-bench it only says training used
  SWE-Gym, with no size, and gives no evaluation size. ReAct 0.489 cannot come from one run on 500 tasks
  (244/500 = 0.488, 245/500 = 0.490) or on 400, and no single-run count up to 500 fits all ten SWE scores. That
  hints at averaging over trials, but weakly: three BrowseComp-Plus scores do not fit its stated 150 x 4 either.
- On 100 tasks, one seed, Pass@1 is good to about +/-9 points. Tool calls (+/-19) and peak tokens (+/-5k)
  are far more precise relative to the gaps above, so they are the better test of a match.

Corrections: (1) the v2.1 table values (34.7, 47.3, 33.3, 35.7) are mean tasks solved out of 99, not
percentages. As rates they are 35.0%, 47.8%, 33.7%, 36.0%. (2) `local-eval-reports/<run>.json` holds
only the last scoring split, so `env_incident.py --ab` would have misread the A/B scores. It now reads
the per-task grader reports (checked: reproduces 5/20 and 16/20 for v2.1 seed 1). No published number
used the bad path.

## Pre-flight check of the 100-task sample on Klone, first pass (Dec 19 2026)

Each task is checked twice with the reference patch: once by our real grader and once inside the
agent's fixed shell (`scripts/check_sample_env.sh`). First pass: 59 of 100 tasks passed both. The
other 41, by cause (from the logs in `logs/env_oracle_strat100/` and `logs/apptainer_eval/gold_strat100/`):

| tasks | cause | fix |
|---|---|---|
| 37 | shared `/gscratch/scrubbed` full ("Disk quota exceeded") | images, sandboxes and test layers now go on the compute node's own disk (355 GB free on the node we looked at) |
| 2 (sphinx-10673, django-16454) | bug in `env_oracle.py`: existing test files were not reset between its two runs when a task also adds new test files | reset them separately; all 100 test patches now apply twice |
| 1 (requests-6028) | Klone's `http_proxy` variables reach the container, and the tests check that there are none | unset them just before the tests |
| 1 (requests-1766) | tests call the live site httpbin.org (rate limit, TLS errors) | left out, replaced by the next task in the fixed order, sphinx-9711 (same difficulty label) |

- Of the 37, 35 have the quota message in their own files. The other two (astropy-14508, django-15375)
  crashed without a message in the same jobs, so the disk is the likely cause, not a proven one.
- **A full disk can look like a wrong patch.** The grader called the correct patch for django-11276
  "unresolved" because a locale file could not be written. The grader now reports `disk_full` and
  tries again instead of giving a verdict.
- Past scores are not affected: none of the 3,457 saved test logs from earlier scoring runs contains a
  quota or no-space message.

### Second pass: grader 100/100, agent shell 97/100, and a second environment bug (Dec 19 2026)

After the fixes above, all 100 reference patches pass our real grader. In the agent's shell 97 pass. The
other three (matplotlib-22871, 23314, 25287) fail only on date tests, by exactly 8 h (16 h when converted twice).

- **Cause:** apptainer mounts the host's `/etc/localtime` into the container. In these images that path links to
  `/usr/share/zoneinfo/Etc/UTC`, so the mount replaces the UTC file and "UTC" becomes Seattle time. Confirmed on
  Tillicum: `TZ=UTC date +%z` gives -0800 in the agent's shell and +0000 with `--no-mount /etc/localtime`.
- **Effect:** on matplotlib-22871 the bug's own test fails even with the reference patch, so an agent could never
  confirm a correct fix. The grader passes all three, so scores are right. Earlier agent runs used the same
  kind of shell, so date tests there were probably affected too. How much was not measured.
- **Fix:** `activate_testbed` (the `TESTBED_ENV=1` path) adds `--no-mount /etc/localtime`, and the start-of-task check
  now also stops a task whose UTC is off.
- **Re-check on Klone with the fix (job 44413045): shell 100/100, grader 100/100.** Every task in the sample can be
  solved, and the reference patch passes both in the agent's own shell and in our grader. The saved text logs of
  matplotlib-25287 are still the old failing ones (a `git restore` on Klone put them back over the new ones); its
  `.json` is the new result: gold resolved, 0 tests broken, UTC +0000.

### The env check also passes on dumpling (Dec 19 2026)

With the advisor's system-wide apptainer and `APPTAINER_IGNORE_FAKEROOT_COMMAND=1`, the 5-task check (3 django,
2 astropy) gives `broken: False, fixed: True` on dumpling, as expected. All 10 results match Klone's, including the
number of target tests that pass before the patch. So the agent's shell works there for these tasks. It ran before the
clock fix, and the GPU side (serving the model at 128k) has not been tested there with this setup.

## Why 128k runs are slow, and what a 250-step limit would cost (Dec 20)

Measured with `scripts/analyze_step_time.py` on saved Qwen3.5-9B runs. The 128k rows are the old November runs, which
had the wrong Python environment and covered only astropy and Django, so they are a guide and not a forecast.

| | 64k ReAct | 64k ACM | 128k ReAct | 128k ACM |
|---|---|---|---|---|
| runs | 297 | 297 | 198 | 192 |
| steps, mean / median | 128 / 108 | 148 / 125 | 177 / 149 | 231 / 164 |
| average prompt per step | 29k | 29k | 45k | 42k |
| went past step 250 | 7% | 11% | 19% | 32% |
| solved, and how many of them after step 250 | 104, 3 | 100, 4 | 91, 4 | 90, 18 |
| share of steps past 250 | 4% | 8% | 13% | 28% |

- Nearly all the time is the model (11 to 13 s per step). Commands take under 1 s.
- **Cause, confirmed: the server re-reads the whole conversation at every step.** vLLM 0.21.0 turns prefix caching off by
  default for hybrid-attention models (`is_prefix_caching_supported` returns False), and our launcher passes no caching
  flag. Our timings fit this: replies of the same length take about 2 to 3 times as long at 100k+ as below 15k. The
  live server log confirms it: prefix cache hit rate 0.0%, reading about 33,000 to 35,000 tokens/s but writing only 35 to 47.
- At 128k a task has more steps and a longer prompt per step, so about twice as many tokens are read per task.
- A 250-step limit would put up to 2.0 points of ReAct and 9.4 points of ACM at risk (upper bound: the harness still
  submits the diff at the limit). ACM's paper has no step limit, so a low limit would also hurt the comparison.

**Live 128k run (job 655675) after 11.7 h, 100 of 200 runs done, almost all Django:**

| | ReAct | ACM |
|---|---|---|
| tasks done | 52 | 48 |
| steps, mean / median | 248 / 204 | 218 / 225 |
| went past step 250 | 20 | 17 |
| peak tokens (paper) | 96k (59k) | 90k (46k) |
| **cut off by our 150-minute limit per task** | **8 (15%)** | **14 (29%)** |

The time limit was meant as a safety net, but the slow server makes it bind, and it hits ACM about twice as often. So the pass rates of this
run would measure server speed as well as the agents, and cannot settle whether we match the paper.

### Prefix caching speed test (Dec 20, Tillicum job 659881)

`scripts/cache_bench.sh` replayed 12 steps of 8 saved 128k conversations (starting at about 40k and 75k tokens) on one
H200, 8 at a time, with replies capped at 150 tokens. It ran twice without caching (to measure normal run-to-run
noise) and once with `PREFIX_CACHE=1`.

| | without caching | with caching |
|---|---|---|
| seconds per step | 14.3 | **1.5 (9.8x faster)** |
| share of the prompt reused | 0% | 99% (ReAct and ACM alike) |
| replies: same first token / same first 20 tokens | 98% / 80% (two runs without) | 98% / 83% (without vs with) |
| mean change in first-token log-prob | 0.030 | 0.027 |

- **Caching works and does not change the model's behaviour** beyond the noise between two uncached runs.
- The test's 150-token replies are close to the real ones: the stopped run averaged 157 (ReAct) and 193 (ACM)
  tokens per reply, so the speedup should carry over. That run took 23 to 28 s per step with 16 conversations at a
  time, against 14.3 s here with 8, because each extra conversation adds more re-reading.
- With caching the 150-minute task limit should almost never bind: 500 steps at a few seconds each is under 30
  minutes. So the rerun's pass rates will measure the agents, not server speed.

## Why our agent takes about 3x the paper's steps: it loops, because its own reasoning never reaches it again (Dec 20)

Measured with `scripts/analyze_step_kinds.py` on the 103 finished runs of the stopped 128k job 655675 and on the
594 64k v2.1 ReAct and ACM runs (3 seeds). A "loop" is 5 or more identical commands in a row.

| | 128k (job 655675) | 64k v2.1 | paper |
|---|---|---|---|
| steps per task, mean | 231 | 137 | 75 to 78 |
| share of steps inside loops | **55%** | **35%** | - |
| tasks with at least one loop | 89 of 103 | 378 of 594 | - |
| steps per task, loops left out | about 104 | **90** (median 86) | 75 to 78 |

- **Most of the gap is loops, not missing tools.** The model repeats the exact same command, often hundreds of
  times: `date` 439 times in django-10973, one `sed -n '635,650p'` 455 times in django-12419. Every repeat got
  the same output. Without the loops our 64k agent is close to the paper's step count, so the paper's extra
  editor and submit tools can explain at most a small part.
- **Loops cost solved tasks** (64k, ReAct and ACM, 3 seeds): 43% solved with no loop, 32% with short loops,
  23% with a loop of 50 or more.
- **Inside loops the model writes no reasoning at all** (median 0 characters per step). Over a run its reasoning
  fades: empty on 21% of steps 0 to 24, 44% at 50 to 74, 80% at 125 to 149, over 90% after step 150 (128k ReAct;
  the 64k runs look the same).
- **Likely cause, a harness bug: the model's earlier reasoning is dropped from the conversation.**
  1. Qwen3.5's chat template is built to keep the reasoning of every assistant turn after the task message,
     that is all our agent steps (`loop.index0 > ns.last_query_index`). Without it each past turn is shown as an
     empty `<think></think>` block followed by a bare tool call.
  2. Our messages carry the reasoning as `reasoning_content`. vLLM 0.21 reads only `reasoning`
     (`vllm/entrypoints/chat_utils.py`, `reasoning = message.get("reasoning")`), so it never reaches the template.
  3. The prompt sizes confirm it: on 451 steps with real reasoning (median about 186 tokens), the next prompt
     grew by the visible text and command output only (median difference -6 tokens).
  So after a few dozen steps the model sees a long history of its own turns with empty thinking, copies that
  pattern, stops thinking, and repeats its last command.
- This is a likely cause, not yet a proven one. The test: pass the reasoning back as `reasoning` and change nothing
  else, then compare loop share, steps, peak tokens and pass rate. Expect more tokens per step (about +190),
  far fewer steps, and peak tokens closer to the paper's 59k / 46k.
- All our v2.1 results so far (64k sweep, job 655675, and the running caching rerun 660082) have this bug.

### The fix on 2 tasks: no loops, 5 to 15 times fewer steps (Dec 20, Tillicum job 662023)

Same settings as the caching rerun 660082 (128k, caching on, seed 1), with only `PASS_REASONING=1` added. The two
tasks are the ones that looped worst before. The whole job took 2 min 48 s including the 70 s server start, about $0.04.

| task, arm | steps before (660082) | longest identical run before | steps with fix (662023) | longest run with fix |
|---|---|---|---|---|
| django-10973, ReAct | 298 | 236 | **27** | 1 |
| django-10973, ACM | 453 | 334 | **21** | 1 |
| django-12419, ReAct | 500 (limit) | 426 | **51** | 1 |
| django-12419, ACM | 149 | 49 | **34** | 1 |

- **The reasoning now reaches the model.** The free check showed `reasoning` survives litellm, and the step
  analysis confirms it: the next prompt now grows by about the reasoning's size (median 183 tokens beyond the visible
  text, against reasoning of median 241). Before, it grew by 0.
- **The model keeps thinking.** No step had empty reasoning (before: 4 to 30% of steps 0 to 49, 96 to 100% after
  step 100).
- **No loops at all**, and all 4 runs ended with the model calling `submit_patch` itself, with a real patch.
- Prompts stay small: peak 14.4k tokens for 10973 ReAct. Prefix caching still hit 93%.
- **Limits of this check.** It's 2 tasks and one seed, and both are easy tasks: across all our past scored runs
  they were solved 33 of 56 and 43 of 52 times. The patches are not scored yet. ReAct's 12419 patch also edits
  `django/core/checks/security/base.py`, which may or may not break tests. So this shows the loops are gone, not
  that more tasks get solved. The 100-task rerun answers that.
- ~~This confirms the cause found above~~ Too strong: the 100-task run (below) shows dropped reasoning is only part
  of the cause.

## Loops, part 2: the fix halves looping tasks, and the loops left are exact copies (Dec 20, job 662057, partial)

Job 662057 is the 100-task run with `PASS_REASONING=1` (otherwise identical to 660082). These numbers use the
69 (ReAct) and 70 (ACM) tasks finished at about 2 h 15 min. The unfinished tasks are likely the longest, so the
final loop numbers will probably be somewhat worse.

| | baseline ReAct (660082) | fix ReAct | baseline ACM | fix ACM |
|---|---|---|---|---|
| reasoning sent back | no | yes | no | yes |
| empty reasoning after step 100 | 92% | 0% | 74% | 0% |
| tasks with a loop (5+ identical commands in a row) | 72% | **38%** (26/69) | 84% | **36%** (25/69) |
| share of commands inside loops | 61% | 60% | 54% | 65% |
| longest loop | 472 | 481 | 341 | 491 |
| steps per task, mean | 243 | 196 | 256 | 176 |

- **Finding 1: passing the reasoning back halves the share of tasks that loop** (72 to 84% down to 36 to 38%).
  It is a real effect on its own and worth keeping as a result.
- **Finding 2: the loops that remain are exact copies.** In 99.9 to 100% of repeats the whole step (reasoning, text
  and command) is byte-identical to the step before, and so is the command output. The model is still "thinking",
  but it writes the same thinking again, word for word, hundreds of times (`scripts/analyze_loop_copies.py`; examples:
  astropy-13236 copies a 500-character plan 361 times; django-11066 re-runs a grep with empty output 480 times).
- **Finding 3: a loop is an absorbing state.** The first repeat is already an exact copy in 48 of 53 loops. Of the
  49 loops that reach 50 repeats, 47 last until the task ends (step limit or time limit). Loops start at a median
  of step 34. So almost every loop costs the rest of the task.
- **New suspect: the fixed sampling seed.** Every request carries `seed: 1` (`serve_and_run_swebench.slurm`, added
  for reproducibility). vLLM then samples every step from the same stream of random numbers. Once two steps see
  nearly the same context, the same random numbers pick the same tokens again, which would explain exact copies
  at temperature 0.6 and why a loop never breaks. This is a hypothesis. It applies to every seeded run we have
  (64k sweep and all 128k runs). Test: `scripts/loop_replay.py` resamples the first repeat and the 10th repeat of
  12 loops with seed 1, with no seed, and with no seed plus presence_penalty 1.5.

### Loops, part 3: the full 100 tasks (Dec 21, job 662057 finished)

Same as 660082 (128k, caching on, seed 1, stratified 100) except `PASS_REASONING=1`. Not yet scored.

| | ReAct before (660082) | ReAct with fix (662057) | ACM before | ACM with fix | paper ReAct / ACM |
|---|---|---|---|---|---|
| tasks with a loop (5+ identical commands in a row) | 72 | **42** | 84 | **33** | |
| share of commands inside loops | 61% | 61% | 54% | 58% | |
| tool calls per task, mean (median) | 243 (194) | 192 (130) | 259 (238) | 166 (78) | 74.7 / 77.6 |
| same, tasks without a loop | 107 (108), n=28 | **97 (58)**, n=58 | 136 (109), n=16 | **82 (58)**, n=67 | |
| peak tokens, mean | 90k | 75k | 98k | 65k | 59k / 46k |
| same, tasks without a loop | 66k | **55k** | 75k | **49k** | |
| first source edit, median step | 42 | 16 | 77 | 16 | |
| how runs ended: model's submit_patch / context stop / step limit | 62 / 20 / 17 | 64 / 19 / 16 | 80 / 11 / 8 | 73 / 11 / 14 | |
| minutes per task | 18.9 | 14.4 | 24.2 | 14.2 | |

- **The fix about halves the looping tasks** (72 to 42 for ReAct, 84 to 33 for ACM) and the model starts editing
  much earlier (step 16 instead of 42 to 77).
- **Tasks that don't loop now look like the paper** (corrected in part 6: this is an easier subset, not a match). Tool calls: mean 97 / 82, median 58 for both arms, against the
  paper's 74.7 / 77.6. Peak tokens: 55k / 49k against 59k / 46k. The remaining gap in the averages is almost all loops.
- **The loops that remain are as bad as before:** 99.9% of repeats are exact copies of the whole step, the first repeat
  is already exact in 62 of 76 loops, and 67 of the 69 loops that reach 50 repeats last until the task ends. A looping
  task now averages about 330 calls and runs until the context stop or the step limit.
- **ACM still almost never compresses** (2 of 100 tasks used its context tool). Its lower peak here comes from fewer
  loops, not from compression. With one seed the ACM vs ReAct loop difference (33 vs 42) may be noise.
- Next: score both runs (Pass@1), and the loop replay test for the fixed seed.

### Loops, part 4: the fixed seed starts loops, and copying keeps them going (Dec 21, Tillicum job 663519)

`scripts/loop_replay.py` took 12 looping ReAct tasks from 662057 and asked the model again at two points: just before
the first repeat (one copy of the step in the context) and 10 repeats in. 672 samples, 0 errors, 2.5 minutes.

| share of samples that copy the step exactly | first repeat | 10 repeats in |
|---|---|---|
| seed 1, as in our runs | 100% | 100% |
| no seed | **23%** (per task 0 to 63%) | **100%** |
| no seed, presence_penalty 1.5 | 12% | 98% |

- **Finding 4: the fixed seed is what starts most loops** (corrected in part 6: suspected, not shown). With `seed: 1` on every request, vLLM uses the same random
  numbers at every step. When the next step's context looks like the last one, those numbers pick the same tokens, so
  the first repeat is certain (100%). With fresh random numbers the model repeats only 23% of the time there.
- **Finding 5: after a few copies, the model copies itself no matter what.** Ten repeats in, fresh samples copy 100% of
  the time. Each copy makes the next one more likely, as known for repetition in plain text generation. So a loop
  that survives its first few steps is permanent, with or without the seed.
- **Presence penalty is not a cure.** It halves the first-repeat rate (12%) but does nothing deep in a loop (98%).
  It only counts tokens the model has written in the current reply, not the copies in its history.
- **What follows:** (1) stop sending one fixed seed. A seed that changes every step keeps runs reproducible and gives
  fresh random numbers; expect far fewer loops, but not zero, since 23% of first repeats still copy and later copies
  lock in. (2) Whatever is left needs the harness to step in early, at the first or second exact repeat, because by
  the tenth it is too late. Caveat: 12 tasks, one arm, and the cut points are ones where the run did loop.
- If so, every seeded run we have (64k sweep, all 128k v2.1 runs) looped more than an unseeded one would. Not tested yet.

### Loops, part 5: scores (Dec 21, Klone, all 400 graded, 0 infrastructure failures)

| | ReAct before (660082) | ReAct with fix (662057) | ACM before | ACM with fix | paper ReAct / ACM |
|---|---|---|---|---|---|
| **Pass@1** | 44% | **51%** | 49% | **48%** | 48.9% / 50.8% |
| solved, tasks without a loop | 20/28 (71%) | 37/58 (64%) | 10/16 (63%) | 40/67 (60%) | |
| solved, tasks with a loop | 24/72 (33%) | 14/42 (33%) | 39/84 (46%) | 8/33 (24%) | |
| solved, model called `submit_patch` | 40/62 | 41/64 | 42/80 | 41/73 | |
| solved, harness saved the diff (context stop or step limit) | 4/37 | 10/35 | 7/19 | 7/25 | |
| empty patch | 30 | 28 | 15 | 21 | |
| solved tasks: tool calls / peak tokens, mean | 172 / 72k | 161 / 60k | 221 / 89k | 116 / 48k | 75 / 59k, 78 / 46k (all tasks) |

- **Both arms now score at the paper's level** (51% and 48% against 48.9% and 50.8%). With 100 tasks and one seed the
  margin is about +/-9 points, so "matches" is the honest claim, not "beats".
- **The fix's score change is within noise.** ReAct: 17 tasks gained, 10 lost (net +7). ACM: 11 gained, 12 lost.
  Tasks the fix took out of a loop were solved more often (ReAct 16 to 26 of 43, ACM 28 to 33 of 56).
- **Solved tasks are close to the paper's averages** (a subset against their all-task mean, see part 6): peak tokens 60k / 48k against the paper's 59k / 46k. Tool calls
  (161 / 116) are still above the paper's 75 / 78, mostly because of loops.
- **A loop does not always mean failure.** About a third of looping ReAct tasks are still solved: some loops start
  after the fix is written, and the harness saves the diff at the limit. This matters for the codebook: a loop is a cost
  problem in those tasks and a failure in the rest.
- **Empty patches are a large failure group** (21 to 30 tasks per run): the model submits, or runs out, without changing
  any source file. Worth its own codebook category.
- Gold-patch check of the sample passed earlier (100/100, Dec 19). The `gold_strat100.json` summary shows only the last
  scoring slice, as with every `local-eval-reports` file; the per-task reports are the source of truth.

### Loops, part 6: corrections, near loops, and a problem with our loop warning (Dec 21, no new runs)

**Corrections to parts 3 to 5**
- We match the paper on Pass@1 only. The close tool-call and peak-token figures are for tasks without a loop, or solved
  tasks, which are easier than average. Over all 100 tasks we use 192 / 166 calls and 75k / 65k peak tokens, against the
  paper's 74.7 / 77.6 and 59k / 46k.
- The replay does not show that the fixed seed starts most loops. All its cut points are places where the seeded run
  went on to loop, so seed 1 had to copy there. Only a new run with a changing seed can tell.

**Near loops.** At the first repeat, unseeded samples copy the last step's command 26% of the time but its reasoning 71%
of the time (136 of 192, word for word). So a changing seed may turn exact loops into near loops: the same thought with a
slightly different command. `analyze_loop_copies.py` now counts both. A near loop is 5 or more steps in a row that each
repeat the last command or the last reasoning, in a task with no exact loop.

| tasks out of 100 | ReAct 660082 | ReAct 662057 | ACM 660082 | ACM 662057 |
|---|---|---|---|---|
| exact loop | 72 | 42 | 84 | 33 |
| only a near loop | 1 | 7 | 1 | 8 |
| neither | 27 | 51 | 15 | 59 |

**A user message hides the model's past reasoning.** Qwen's template keeps reasoning only for turns after the newest user
message (`loop.index0 > ns.last_query_index`). So one mid-run user message blanks all earlier thinking, even with
`PASS_REASONING=1`. This hits:
- our pre-registered `loop` and `warn` rules, which send their warning as a user message;
- format-error messages: 13 ReAct and 18 ACM runs of 662057 had at least one message like this before the final STOP.

This first suggested putting warnings inside the command output. The replay in part 8 shows the opposite works better.

### Loops, part 7: how a loop starts (Dec 21, 662057, `scripts/analyze_loop_onset.py`)

- **The thought repeats before the command does.** One step before the looped command first appears, the reasoning is
  already a word-for-word copy of the previous step's in 41% of ReAct loops and 58% of ACM loops. At random steps of
  tasks that never loop it is 5 to 6%. The likeness climbs over about five steps (ReAct median 0.46, 0.57, 0.66, 0.83,
  0.89), so a loop builds up. It is not one unlucky step.
- **The same command twice with the same output is an early warning.** From there, 42 of 72 cases in ReAct (58%) and 33 of
  39 in ACM (85%) go on to 20 or more copies or to the end of the task.
- **Loops start early,** at step 35 / 44 (median) with 22k / 28k tokens in context. A full context is not the trigger.
- **The commands are mostly test or script runs** (51% / 45% of loops, against 34% / 27% of steps elsewhere). An empty
  output is not the main trigger: 8 of 41 and 8 of 33.
- This describes what comes before a loop. It does not prove that repeated reasoning causes it.

## Failure analysis of 662057 and a two-level codebook (Dec 21 2026)

`scripts/code_failures.py` gives each failed task a broad and a fine code, and records separately who ended the run. This
is the split the advisor asked for: patch or no patch first, wrong fixes divided, model or harness submission apart.

| failed tasks | ReAct | ACM | meaning |
|---|---|---|---|
| **No patch** | **28** | **21** | |
| loop before edit | 23 | 19 | looped and never edited a file the real fix edits |
| no edit | 2 | 1 | never edited such a file, no loop |
| edit lost | 3 | 1 | edited it, but the change was gone at the end |
| **Wrong patch, nothing broken** | **14** | **23** | |
| wrong file | 5 | 8 | only touches files the real fix does not (checked first, may also break tests) |
| wrong logic | 6 | 12 | right file, none of the issue's tests pass |
| partial fix | 3 | 3 | right file, some of the issue's tests pass |
| **Broke existing code** | **7** | **8** | |
| broke, not fixed | 6 | 4 | an old test fails and the issue is not fixed |
| fixed but broke | 1 | 4 | the issue's tests pass, an old test fails |
| **failed** | **49** | **52** | |

**Finding 1: almost every empty patch is a loop that started before the first edit** (23 of 28 and 19 of 21).

| when the loop starts | ReAct solved | ACM solved |
|---|---|---|
| before the first edit to the right file | 2 of 28 | 1 of 25 |
| after it | 16 of 26 | 10 of 19 |
| no loop | 33 of 46 | 37 of 56 |

The loop measure here is wider than in parts 1 to 6 (it adds A-B-A-B loops and repeated thoughts), so it counts 54 / 44
tasks, not 42 / 33. Harder tasks may also loop more, so removing the loop would not solve all 53 early-loop tasks.

**Finding 2: when the model stops by itself, it is usually right.** ReAct solves 31 of the 43 tasks it submits before the
context STOP (72%), ACM 38 of 56 (68%). With every other ending it is 20 of 57 and 10 of 44.

**Finding 3: three gaps in our own harness.**
1. **`/tmp` is wiped between commands.** Each command is its own `apptainer exec --contain`, which gives it a fresh `/tmp`.
   Docker, which SWE-bench images are made for, keeps it. The model notices: "The directory is getting removed between
   commands. This is very strange" (sphinx-8120, which then loops for 212 steps). In 660082 and 662057 (both arms),
   73 of 89 attempts to reuse a `/tmp` file within three steps failed this way. In 662057 it touches 9 ReAct and 11 ACM
   tasks. Most lose a step or two, but it is behind three empty patches: ReAct sphinx-8120 and django-14311, and partly
   ACM pylint-4551. All our Apptainer runs have it.
2. **Staged changes are not submitted.** The harness runs a plain `git diff`, which skips files the model has `git add`ed
   and new files. ReAct astropy-13398 finished a two-file patch, staged it and submitted an empty one. It happened in
   655675 too.
3. **Nothing is submitted after three replies with no tool call** (`RepeatedFormatError`). In 662057 all three such runs
   hit the 8192-token reply limit. One of them, ACM sphinx-8120, had already edited the right file.

### Loops, part 8: the per-step seed works on 12 tasks, and what breaks a loop (Dec 21, jobs 668227 and 668228)

**12-task check (668228, both arms; only the seed changed from 662057).** Not scored yet.

| same 12 tasks | ReAct 662057 | ReAct new seed | ACM 662057 | ACM new seed |
|---|---|---|---|---|
| tasks with an exact loop | 12 | 0 | 6 | 2 |
| tasks with any loop (wide measure) | 12 | 2 | 6 | 2 |
| steps per task | 373 | 78 | 196 | 118 |
| empty patches | 7 | 1 | 3 | 0 |

- These tasks were picked because ReAct looped on them, so part of the ReAct drop is chance. They were not picked on ACM.
- Loops can still happen. ACM django-10973 writes "I'm stuck in a loop. Let me think about this differently", then runs
  the same command 24 times, and later another one 288 times.

**Longer replay (668227, 24 loops, 3888 samples, 0 errors).** Share of samples that run the same command again:

| copies already in the history | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| ReAct, no change | 20% | 58% | 85% | 93% | 98% |
| ReAct, warning in the command output | 15% | 39% | 53% | 59% | 55% |
| ReAct, warning as a user message | | 12% | | 27% | 21% |
| ReAct, repeated output replaced by a pointer | | 41% | | 82% | 96% |
| ACM, no change | 18% | 64% | 81% | 86% | 88% |
| ACM, warning in the command output | 18% | 50% | 57% | 57% | 53% |
| ACM, warning as a user message | | 4% | | 12% | 11% |
| ACM, repeated output replaced by a pointer | | 52% | | 82% | 87% |

- **The replay can be trusted:** with seed 1 it gives exactly the step the real run took in 22 of 24 samples per arm. The
  first summary showed 67% because it compared with the first copy of the step, whose reasoning can differ from the
  later ones. The scoring is fixed and `summary.txt` can be rebuilt with `report`.
- **A loop locks in between the second and third copy.** After one copy the model repeats about 1 time in 5, after three
  more than 4 times in 5. So a rule should act at the second copy.
- **A warning as a user message works best,** the opposite of what part 6 suggested. Such a message also hides all earlier
  reasoning, which removes the text being copied. That may be why it works, but this test cannot separate the two. The
  cost is that the model loses its past thinking on the task.
- **Removing the repeated steps from the history** should do about as well (the 1-copy column) and keeps the reasoning.
- **Pointers alone, half of our existing `loop` rule, barely help** once there are 5 copies.
- This measures only the next step, not whether the task is then solved.

### Loops, part 9: the per-step seed on 100 tasks (Dec 21 2026, job 668716)

Same 100 tasks and settings as 662057; the only method change is a new seed at every step. Scores are in the next section.

| 100 tasks per arm | ReAct 662057 | ReAct new seed | ACM 662057 | ACM new seed | paper (ReAct / ACM) |
|---|---|---|---|---|---|
| tasks with an exact loop | 42 | **8** | 33 | **13** | |
| only a near loop | 7 | 3 | 8 | 2 | |
| calls per task, mean | 192 | **89** | 165 | **84** | 74.7 / 77.6 |
| calls per task, median | 129 | 69 | 77 | 63 | |
| peak tokens, mean | 75k | **56k** | 65k | **51k** | 59k / 46k |
| empty patches | 28 | **8** | 21 | **6** | |
| submitted by the model before the context STOP | 43 | 81 | 56 | 90 | |
| hit the 500-step limit | 16 | 0 | 14 | 0 | |
| ACM used its context tool | | | 2 | 2 | |

- **The fixed seed was the main remaining cause of loops.** This is the direct test that part 6 said was missing. Compared
  task by task, about 37 ReAct tasks stopped looping and 3 started; for ACM about 25 and 5 (exact McNemar p < 0.001 for
  both). One run cannot give that drop by luck.
- **Exact loops did not turn into near loops.** Those fell too, so the worry in part 6 did not come true.
- **Calls and peak tokens over all 100 tasks are now close to the paper** (calls 19% and 8% higher, peak 5% lower and 10%
  higher). Before, this held only for the easier tasks.
- **Loops that remain are still long.** 6 of 8 ReAct loops of 50+ repeats run to the end, 8 of 11 in ACM. Looping tasks hold
  17% / 34% of all steps. They now start later, at step 81 / 113 (median) instead of 35 to 45.
- **ACM still almost never compresses** (2 of 100 tasks), so its lower peak does not come from its memory tool.
- **A command can save a huge file.** In ReAct pylint-7080 a test script looped forever on `os.path.dirname('/')` and printed
  about 2.4 GB before it was stopped. The model saw a short version, but we saved all of it, twice, and GitHub refused the
  push. The saved text is now cut to 50,000 characters; full copies are on Tillicum in `../run_backups`.

## Scores for the seed run, and a new gap with the paper (Dec 21 2026, 668716)

All 200 tasks were graded, with no grading failures.

| Pass@1, same 100 tasks | ReAct | ACM |
|---|---|---|
| 660082 (caching only) | 44 | 49 |
| 662057 (+ past reasoning kept) | 51 | 48 |
| **668716 (+ new seed every step)** | **61** (95% range 51 to 70) | **63** (53 to 72) |
| paper, 500 tasks | 48.9 | 50.8 |

- **The seed raises Pass@1.** Against 662057, ReAct gains 17 tasks and loses 7 (p = 0.06), ACM gains 19 and loses 4
  (p = 0.003). Both fixes together, against 660082: ReAct +25 / -8 (p = 0.005), ACM +20 / -6 (p = 0.009).
- **ReAct and ACM are tied:** 9 tasks only ACM solves, 7 only ReAct (p = 0.80). ACM used its context tool in 2 tasks, so
  this says little about its memory.
- **We are now about 12 points above the paper in both arms** (p about 0.03 each). So the match at 51 / 48 was partly luck:
  our loops were pulling the score down to the paper's level. Calls and peak tokens are close; the score is not.

**What does not explain the gap**
- An easier sample: our 100 tasks match the full 500 in difficulty (within 1 point per level) and in repo mix.
- Seeing the real fix in git: the history in the containers stops at the task's own commit.
- Seeing it online: the containers do have internet access, and django-11433 reads the original pull request in several
  runs, but it still fails in 668716. The only solved task that used web content in either arm is sphinx-8120, which
  fetched the example project linked in the issue, not the fix.

**What might explain it (not tested):** the paper's runs may have the two problems we just fixed. Our run without the fixes
(44 / 49) is nearer to its numbers. A different prompt and tool set, or one lucky seed, are also possible.

**Failures have moved from getting stuck to wrong patches** (same codebook as above):

| failed tasks | ReAct 662057 | ReAct 668716 | ACM 662057 | ACM 668716 |
|---|---|---|---|---|
| No patch | 28 | **8** | 21 | **6** |
| Wrong patch, nothing broken | 14 | 22 | 23 | 23 |
| (wrong file / wrong logic / partial fix) | 5 / 6 / 3 | 5 / 13 / 4 | 8 / 12 / 3 | 6 / 13 / 4 |
| Broke existing code | 7 | 9 | 8 | 8 |
| **failed** | **49** | **39** | **52** | **37** |

- Wrong or breaking patches are now 31 of 39 ReAct failures and 31 of 37 ACM failures.
- Loops still hurt: tasks with a loop (wide measure) are solved 3 of 13 times in ReAct and 2 of 15 in ACM, against 58 of 87
  and 61 of 85 without one.
- When the model submits by itself it is right 58 of 81 times (ReAct) and 62 of 90 (ACM). Otherwise 3 of 19 and 1 of 10.

## 12-task check of the harness fixes (Dec 22 2026, job 675367)
All five fixes on (`NO_INTERNET`, `KEEP_TMP`, `SUBMIT_STAGED`, `SALVAGE_FORMAT`, `SAVE_OUTPUT_CAP=200000`), seed 1, both arms,
the 12 tasks in `configs/loop_check_12.txt`. 28 minutes, not scored. The internet block works on Tillicum with our other
container flags, on the login node and on the GPU node.

**The fixes do what they should**
- 24 of 24 tasks finished, and each passed the internet, localhost and `/tmp` checks before it started.
- **Internet:** django-11433 (ACM) tried to read the original pull request 7 times and got nothing back each time.
  In 668716 it could read it. Piped through `head`, a blocked `curl -s` looks to the model like an empty page, not an error.
- **`/tmp`:** no lost files. In the earlier 12-task run (668228) 5 of 24 tasks lost files there.
- **Submission fixes and output cap:** never needed in these 24 runs, so only the tests have exercised them.

**What to watch in the 100-task runs**

| same 12 tasks, seed 1 | ReAct 668228 | ReAct 668716 | ReAct 675367 (fixes) | ACM 668228 | ACM 668716 | ACM 675367 (fixes) |
|---|---|---|---|---|---|---|
| tasks with an exact loop | 0 | 1 | 2 | 2 | 0 | 3 |
| empty patches | 1 | 0 | 3 | 0 | 0 | 0 |
| steps, mean | 77 | 78 | 84 | 117 | 79 | 89 |
| peak tokens, mean | 48k | 53k | 69k | 57k | 46k | 66k |

- Loops (5 of 24 against 3 of 48, p = 0.11) and empty patches (3 of 24 against 1 of 48, p = 0.10) are higher, but could be
  chance: these tasks were picked because they loop, and 668228 and 668716 already differ a lot with identical settings
  (django-10973 in ACM: 356 steps and 27). None of the looping commands uses `/tmp` or the internet.
- The 3 empty patches are the model's own doing. django-11885 ran `git stash` and submitted without `git stash pop`, so its
  edit stayed in the stash. django-11999 and django-12125 never edited the source.
- **A loop our exact measure misses:** django-11999 wrote 43 near-identical scripts in a row (`test_django_partialmethod7.py`
  to `...49.py`), changing only the number, until the context was full.

## Three seeds with all harness fixes (Dec 22 2026, jobs 676150, 676151, 676152)
Seeds 1, 2 and 3, ReAct and ACM, the 100 tasks, 128k, all fixes on. 600 of 600 tasks finished, and every one passed the
internet and `/tmp` checks. Seeds 1 and 2 took about 2.3 h each. Seed 3 took 3.7 h, with about 10 s
per step against about 6 s and a normal number of steps, so probably a slower machine (g009). About 8.4 GPU-hours, $7.6. Pass@1 is at the end of this section.

| 100 tasks per run | ReAct 668716 (before) | ReAct s1 | s2 | s3 | **ReAct mean** | ACM 668716 (before) | ACM s1 | s2 | s3 | **ACM mean** | paper (ReAct / ACM) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tasks with an exact loop | 8 | 21 | 12 | 10 | **14** | 13 | 9 | 9 | 14 | **11** | |
| empty patches | 8 | 12 | 9 | 4 | **8** | 6 | 4 | 7 | 7 | **6** | |
| calls, mean | 89 | 99 | 101 | 92 | **97** | 84 | 83 | 81 | 90 | **85** | 74.7 / 77.6 |
| peak tokens, mean | 56k | 61k | 56k | 56k | **58k** | 51k | 52k | 53k | 56k | **53k** | 59k / 46k |
| tasks that used the context tool | | | | | | 2 | 0 | 0 | 0 | **0** | |

**Do the fixes cause more loops? No clear sign.** Both arms together: 75 of 600 (12.5%) with the fixes, 21 of 200 (10.5%) before.
ReAct seed 1 alone is up (21 against 8, paired p = 0.015), but ACM seed 1 went the other way (9 against 13), and ReAct seeds 2
and 3 are at 12 and 10. So there is no reason to turn the fixes off.

**ACM never used its context tool in 300 tasks.** The tools were `bash` and `submit_patch` only. In these runs the ACM arm is
ReAct with a longer prompt and two unused tools, so a gap between the arms cannot come from context management.
- **The paper does not show this for its Qwen3.5-9B.** It reports tool use only on BrowseComp-Plus (Fig. 4): untrained Qwen3.5-9B
  calls `manage_context` 2.1 times and `query_memory` 0.6 times per question. GPT-5.5 makes 0.1 and 0.0 calls, so near-zero use is
  reported there, but for another model. For SWE-bench it reports no tool use. Its lower ACM peak (46k against 59k) suggests that its
  model compresses there, but does not prove it: our ACM peak is also lower (53k against 58k) with no compression at all.
- **Low context pressure is only part of the reason.** 138 of 300 ACM runs went above 46k tokens and 37 filled the context up to the
  95% stop (25 with a loop, 12 without), and none called the tool. The paper's ReAct peak on BrowseComp-Plus is 63k, close to our
  58k, and there the model does call it.
- **The model never considers it.** `manage_context` appears in the model's own text in 0 steps. Four runs mention the context limit,
  all after the stop message.
- Not tested, but possible: coding against web search, our bash-only tools against the paper's three, and the paper's SWE prompt,
  which is not printed.

**Loops now explain most of what is left**
- Tasks without a loop take 77 steps (ReAct) and 75 (ACM). That is close to the paper's calls but not a match, because tasks
  without loops are easier. The paper's averages cover all tasks.
- 29 of the 43 empty patches are in tasks with a loop. 6 more are django-13513 in all six runs (also empty in both 668716 runs):
  the model reads the code, decides that the fix is already there and submits nothing.
- The loops gather in a few tasks: 42 of the 100 tasks loop at least once in six runs. sympy-19040 and pytest-6197 loop in five
  of six, sympy-12419 in four.

**What each fix did**
- **`/tmp`:** in the approximate count, tasks with lost files fell from 20 (ReAct) and 17 (ACM) of 100 to 3 of 600.
- **Salvage after invalid replies:** used 5 times; 4 of them now have a patch that used to be thrown away.
- **Submitting staged changes:** changed one patch (django-17087, ACM seed 2). **Output cap:** cut 4 outputs, all in requests-6028.
- **Internet:** 34 of 600 task runs ran a command that can need it, mostly `pip install`, which prints a clear error when it fails.
- **One loop comes from the block itself:** requests-6028 (ReAct seed 2) repeated the same `curl -sL ... | head` of the Python docs
  440 times, until the step limit. A blocked `curl -s` prints no error, so the model saw an empty page and kept trying.

**Pass@1 (Klone, 600 of 600 graded)**

| Pass@1, same 100 tasks | s1 | s2 | s3 | **mean of 3** | 95% range | 668716 (before the fixes, s1) | paper |
|---|---|---|---|---|---|---|---|
| ReAct | 53 | 59 | 61 | **57.7** | 49 to 66 | 61 | 48.9 |
| ACM | 63 | 59 | 62 | **61.3** | 53 to 70 | 63 | 50.8 |

The range comes from resampling the 100 tasks. Three patches (sympy-20438 and astropy-14598 twice) ran past the 30-minute test
limit and count as not solved. No other run solved those two tasks either.

- **The harness fixes did not clearly change the score.** The old run minus the new mean is +3.3 for ReAct (-3 to +10) and +1.7
  for ACM (-4 to +7). So the high score of 668716 did not depend on internet access.
- **We are still above the paper:** about 9 points for ReAct (borderline, the range starts at 49.0) and 10 for ACM. We do
  not know why. It could be the task sample (100 of 500) or settings the paper does not state.
- **ReAct and ACM are tied:** ACM is 3.7 points higher (-1 to +8). Seed 1 alone gives 10 points (p = 0.04), seeds 2 and 3 give
  0 and 1. ACM never used its tool, so the gap says nothing about memory.
- **What a loop costs:** runs with an exact loop are solved 21 of 75 times (28%), the others 336 of 525 (64%). Part of that is
  that hard tasks loop more. On the 42 tasks that looped in some runs but not in all, the same task is solved 32% of the time
  with a loop and 57% without (25 points, 14 to 37). This is not proof of cause, as a run that is going badly may also loop more.
  With 75 loops in 600 runs, removing them all would add about 3 points by this estimate.
- **Rescued patches:** none of the 4 salvaged patches solves its task. The one patch changed by the staging fix (django-17087) does.
- **The tasks split in three:** 41 are solved in all six runs, 23 in none, 36 in some. The 23 make up 138 of the 243 failures.

**Failure codes, six runs together (243 failures; ReAct 127, ACM 116)**

| broad code | fine code | ReAct | ACM | all |
|---|---|---|---|---|
| **no patch** | | 25 | 18 | **43 (18%)** |
| | loop_before_edit | 15 | 12 | 27 |
| | no_edit | 6 | 3 | 9 |
| | edit_lost | 4 | 3 | 7 |
| **wrong patch** | | 69 | 75 | **144 (59%)** |
| | wrong_logic | 42 | 38 | 80 |
| | wrong_file | 15 | 25 | 40 |
| | partial_fix | 12 | 12 | 24 |
| **broke existing code** | | 33 | 23 | **56 (23%)** |
| | broke_not_fixed | 21 | 17 | 38 |
| | fixed_but_broke | 12 | 6 | 18 |

Most failures are now a wrong idea of the fix, in a patch the model submitted by itself. That points to the model more than the harness.

**How close are we to the paper? (3 seeds, 95% range from resampling the 100 tasks; the paper's own error is not known)**

| | ReAct ours | paper | inside our range? | ACM ours | paper | inside our range? |
|---|---|---|---|---|---|---|
| Pass@1 | 57.7 (49.0 to 66.3) | 48.9 | just outside | 61.3 (53.0 to 69.7) | 50.8 | no |
| tool calls | 98 (86 to 111) | 74.7 | no | 86 (76 to 95) | 77.6 | yes |
| peak tokens | 58k (52k to 63k) | 59k | yes | 53k (48k to 59k) | 46k | no |

Two of six numbers match. So the replication is not done. Known differences are listed in the next section.

## Why our ACM arm never compresses: harness check against the ACM repo (Dec 23 2026)

Read at commit `f06f90e` (MIT). The newer commit `4d5dd69` (Dec 23) changes only LICENSE and README. Its new licence shuts out Anthropic
but says independent users may work with their own chosen tools. We stay on `f06f90e`. The repo still has no SWE-bench code.

| part | ACM (repo or paper) | ours | same? |
|---|---|---|---|
| memory instructions, 4 strategy bullets, context window line | repo text for web search | same text, search words changed to code words | yes |
| `manage_context`, `query_memory` descriptions | App. B.2 | same | yes |
| token marker on the latest tool result | yes | yes | yes |
| how compression works, STOP at 95% | yes | yes | yes |
| **task prompt** | web search: no rule about which tool to call. SWE-bench: not published | mini-swe-agent's: "Your response MUST include AT LEAST ONE bash tool call" | **no** |
| **tools** | `execute_bash`, `str_replace_editor`, `submit_patch` | `bash`, `submit_patch` | **no** |
| **sampling** | client sends none and the model has no `generation_config.json`, so probably vLLM's temperature 1.0, top_p 1.0 | 0.6, 0.95 | **probably no** |
| output limit per reply | 16,384 tokens | 8,192 | no |

- **The bash rule works against the memory tool.** It comes from mini-swe-agent, where bash is the only tool. A reply that only calls
  `manage_context` breaks a rule marked CRITICAL. In the three ACM seeds the model made 25,385 bash calls, 281 `submit_patch` calls
  (which the prompt asks for by name) and 0 memory calls. Our earlier audit missed this rule.
- **Only the text asks for bash, not the code.** Our parser accepts a reply that only calls `manage_context` (tested). The wording is in
  two lines of the task prompt and three lines of the error message the model gets after an invalid reply.
- **Tested later the same day: it is not enough.** Changing the wording gave 0 calls again (next section).
- **What we thought before the test: a likely cause, not a proven one.** The rule was also there in older runs where the tool was used in 6 of 297 and 2 of
  100 tasks, so it does not fully block it. It needs a test.
- **Room for compression to help:** ACM runs that stay below 64k tokens are solved 165 of 223 times (74%), those above 64k 19 of 77
  (25%). 29 of the 32 ACM loops are above 64k. Harder tasks are also longer, so compression can win back only part of that gap.

**Seed spread (mean ± standard deviation over 3 seeds)**

| | ReAct | ACM | ACM minus ReAct, per seed |
|---|---|---|---|
| Pass@1 | 57.7 ± 4.2 | 61.3 ± 2.1 | +10, 0, +1 (3.7 ± 5.5) |
| tool calls | 98.3 ± 5.0 | 85.5 ± 4.4 | -16.0, -20.2, -2.2 |
| peak tokens (k) | 57.6 ± 3.0 | 53.4 ± 2.1 | -9.6, -3.1, +0.1 |

Tables: mean ± standard deviation over seeds, named in the caption. Comparing arms or the paper: 95% bootstrap range over tasks. The
standard deviation shows luck between seeds only. The bootstrap shows luck in which 100 tasks we drew. All three ReAct seeds are above
the paper's 48.9 (by 4, 10 and 12), but they share the same 100 tasks, so an easy sample would lift all three together.

**Built for this (Dec 23, off by default, same for both arms, not run on a GPU yet)**
- `ANY_TOOL_RULE=1` changes those five lines from "bash tool call" to "tool call". Nothing else in the prompt changes.
- `EDIT_TOOL=1` adds `str_replace_editor` with the paper's schema (`scripts/edit_tool.py`). The paper does not publish its code, so the
  behaviour follows the public tool of the same name. `scripts/test_edit_tool.py`: 43 checks pass locally with stand-ins for the model
  and the container.
- The failure coder would have counted five editor calls in a row as a loop, as it only kept the tool's name. Fixed in `analyze_v21.py`.
- Another small difference: our commands stop after 60 seconds, the paper's after 300. 30 of the 600 runs hit that limit (58 commands).

## Test: neutral tool rule and file editor, 14 long tasks (Dec 23 2026, jobs 680117 and 680118)

ACM, seed 1, the 14 tasks that passed 64k tokens in all three earlier seeds. T1 changes only the prompt rule. T2 also adds the paper's
file editor. All 28 runs finished, switches and isolation correct. About 1 GPU-hour, $1. Not scored: 14 tasks cannot show a difference.

| 14 tasks | old s1 | old s2 | old s3 | T1 (rule) | T2 (rule + editor) |
|---|---|---|---|---|---|
| **`manage_context` calls** | 0 | 0 | 0 | **0** | **0** |
| tasks with an exact loop | 4 | 4 | 6 | 5 | 5 |
| tool calls, mean | 165 | 148 | 156 | 122 | 112 |
| peak tokens, mean | 100k | 100k | 99k | 86k | 82k |
| reached the 95% stop | 4 | 8 | 6 | 5 | 5 |
| empty patches | 1 | 3 | 4 | 1 | 3 |

- **The bash wording is not what stops compression.** 0 of 28 runs called the tool, so the true rate is probably below about 11%.
  20 of the 28 went past 64k tokens and 10 reached the 95% stop.
- **The zero is not a delivery bug.** The real prompts hold the memory text and tools (845 tokens more than ReAct in the old runs), and
  the marker (13 to 14 extra tokens on 98% of steps). The model never mentions context, tokens or compression in its own text.
- **It does pick up a new tool when it is useful for the task.** All 14 T2 tasks used the editor without being told to: 172 views and 58
  edits, 51 of them successful. Bash edits of the repo fell from 149 to 86. So the model reads its tool list. It does not see a reason
  to manage its context.
- **Loops do not change:** 14 of 42 before (33%), 5 of 14 in both tests (36%). All of them are repeated bash commands, none is an editor call.
- **Fewer calls and tokens may be chance.** We chose these tasks because they were long before, so they tend to be shorter in a new run.

## Replication run with the neutral rule and the file editor (Dec 23 2026, job 680340)

Seed 1, the same 100 tasks, ReAct and ACM, both new switches on. All 200 tasks finished with the right switches and isolation, and
all 200 were graded on Klone with 0 infrastructure failures. "Before" is the mean of the three seeds with the harness fixes but without the two switches.

| mean of 100 tasks | ReAct before | ReAct now | paper ReAct | ACM before | ACM now | paper ACM |
|---|---|---|---|---|---|---|
| Pass@1 | 57.7 | **67** | 48.9 | 61.3 | **58** | 50.8 |
| tool calls | 98.3 | **85** | 74.7 | 85.5 | **84** | 77.6 |
| peak tokens | 57.6k | **58k** | 59k | 53.4k | **59k** | 46k |
| `manage_context` calls | - | - | | 0 | **0** | not reported for SWE-bench |
| tasks with an exact loop | 14.3 | **12** | | 10.7 | **16** | |
| empty patches | 8.3 | **6** | | 6.0 | **8** | |

- **ReAct scores 67, which is 18 points above the paper** (95% range over tasks 57 to 76) and 9 above our earlier seeds (3 to 16). ACM scores
  58, which is 7 above the paper (48 to 68) and 3 below our earlier seeds (10 below to 3 above).
- **ReAct leads ACM by 9 points in this run, but not over all runs.** From how often each task flips between our six earlier runs, one
  score moves by about 3 points (SD) by luck, and a gap between two single runs by about 4. The ACM minus ReAct gaps so far are +10, 0, +1
  and -9. Over all four runs per arm, ReAct is at 60.0 (52 to 68) and ACM at 60.5 (52 to 69), a difference of 0.5 (3 below to 4 above).
  That fits an ACM arm that never uses its tools.
- **The two switches have no clear effect on the score:** 62.5 for both arms together against 59.5 before, +3.0 (1 below to 7 above).
  ReAct alone went up more than luck usually gives (2.8 SD), ACM went down by 1 SD, and both got the same two changes.
- **Both arms are about 10 points above the paper** over four runs, and the ranges stay just above 48.9 and 50.8. This is the main open gap.
- **The run is valid.** The code did not change between the build and the end of the run. The job ran 02:06 to 04:22, 5 minutes after the last git command before it
  and over 2 hours before the next one. No errors in the logs. The prompts differ from the older seeds only in the reworded rule.
- **Long tasks are still the weak spot:** below 64k tokens 98 of 129 runs are solved (76%), above it 27 of 71 (38%).
- **ReAct moved closer to the paper on calls:** 13 fewer calls per task than before (95% range over tasks 3 to 24 fewer). It is one seed,
  so this can still be partly chance.
- **ACM did not move closer.** Calls are the same and peak tokens are 6k higher (2k to 11k), which is further from the paper's 46k. It still
  never compresses, so it has no way to get below ReAct. ACM and ReAct now have the same calls and peak.
- **The switches do not change loops:** 28 of 200 tasks now (14%) against 75 of 600 before (12.5%). All 28 are repeated bash commands. 27 of the
  28 happen in tasks that pass 64k tokens.
- **The editor is used on its own:** 1,142 calls in ReAct and 1,036 in ACM, mostly views, and 95% of the edits work.
- One ReAct task (`sympy-12419`) ran out of context at 125k tokens and submitted nothing.

## How the outcomes moved over the week, both arms together (Dec 23 2026, for the advisor update)

Same 100 tasks at 128k, coded with `scripts/code_failures.py`. Data: `results/advisor_update_dec23.json`, figures: `scripts/make_update_figs.py`.

| % of runs | resolved | no patch | wrong patch | broke existing |
|---|---|---|---|---|
| 1 starting point (660082, 200 runs) | 46.5 | 22.5 | 22 | 9 |
| 2 + past reasoning (662057, 200) | 49.5 | 24.5 | 18.5 | 7.5 |
| 3 + new seed every step (668716, 200) | 62 | 7 | 22.5 | 8.5 |
| 4 + harness fixes (676150/1/2, 600) | 59.5 | 7.2 | 24 | 9.3 |
| 5 + editor and neutral rule (680340, 200) | 62.5 | 7 | 24.5 | 6 |

- The runs that used to end with no patch are the ones that now get solved. The share of wrong patches has barely moved.
- Loops here count identical tool calls, so ACM is 85, 34 and 14 in steps 1 to 3. Earlier tables count commands and give 84, 33 and 13.

### What prompt caching saved on real runs (Dec 23 2026)

First to last timestamp in the logs, 100 tasks x 2 arms at 128k, $0.90 per GPU-hour.

| run | time | cost |
|---|---|---|
| before caching (655675, stopped) | 11.7 h for 100 of 200 task runs, so about 23 h in full (estimate) | about $21 (estimate) |
| step 1, caching on (660082) | 5.3 h | $4.8 |
| step 2, past reasoning (662057) | 3.3 h | $3.0 |
| step 3, new seed every step (668716) | 2.3 h | $2.0 |
| step 5, editor and neutral rule (680340) | 2.3 h | $2.0 |

- Caching alone is the step from about 23 h to 5.3 h. The further drop comes with shorter runs, as the agent loops less.
- Caching does not lower the number of agent steps. It lets the server reuse 99% of each prompt instead of reading it again.

## Is ReAct different from untrained ACM? Ours and the paper's (Dec 26 2026)

`scripts/compare_react_acm.py`: runs 676150/1/2 and 680340, 100 tasks each, 128k. 95% ranges from resampling tasks.

| four runs per arm | ReAct | ACM | ACM minus ReAct |
|---|---|---|---|
| Pass@1 | 60.0 | 60.5 | +0.5 (-2.8 to +3.8) |
| tool calls | 95.1 | 85.2 | -9.9 (-17.4 to -2.8), but -1.2 (-11.7 to +9.5) in the final setup alone |
| peak tokens (k) | 57.7 | 54.9 | -2.7 (-6.0 to +0.6) |
| tasks with a loop | 13.8 | 12.0 | -1.8 (-5.2 to +1.5) |
| runs that call `manage_context` | 0 | 0 | |

- **Swapping ReAct for ACM changes no more tasks than changing the seed:** 16.6 of 100 tasks flip between the arms, 16.7 between two seeds
  of the same arm (step 4 runs).
- **The paper (Table 2, SWE-bench Verified):** Pass@1 0.489 and 0.508 (+1.9 points), calls 74.7 and 77.6, peak 59k and 46k (-22%).
  With our flip rate, one run on 500 tasks gives the Pass@1 gap a 95% margin of about +/-3.6 points, and four runs about +/-1.8. The
  paper states neither tasks nor trials for SWE-bench. So the peak is the only clear difference, and it is the one we do not reproduce
  (final setup: ACM 59k, 53k to 66k).
- **Where the limit matters at 128k:** 15% of the 800 runs pass 115k. **Corrected Dec 27:** the 64k stop point is 54k of real context, not
  62k, because the harness keeps 8,192 tokens free for the reply. 311 runs (39%) pass 54k. Those are solved 111 times (36%), the others 76%
  of the time. So a 64k budget puts at most about 14 points of Pass@1 at risk (111 of 800), which is also the room a memory method has.

## Setting up 64k: what we kept, what we fixed (Dec 27 2026)

Counted over the same 800 runs at 128k (71,389 replies).

| setting | how often it matters | decision |
|---|---|---|
| reply limit 8,192 (paper 16,384) | 72 replies (0.1%), 13 of 800 tasks | keep. At 64k, 16,384 would move the stop point from 54k to 46k and the share of runs that reach it from 39% to 49% |
| command limit 60 s (paper 300 s) | 73 commands, 37 of 800 tasks | keep, so 64k and 128k differ only in the budget |

Two gaps that would have skewed the comparison between arms, both behind switches:
- **`SALVAGE_CONTEXT=1`:** at 64k only 3.3k tokens separate the stop message from the length vLLM rejects. A long reply or output can jump
  past both, and the run then ended with no patch. 9 of the 800 runs would do so at 64k. In the old 64k runs it hit mask 5, ReAct 4, ACM 3 and
  summarize 0 times out of 297. Now the current changes are submitted, as at every other limit.
- **Summarizer seed (part of `SEED_PER_STEP`):** a retry after an unusable summary used the same seed, so it tended to give the same text. In the
  old 64k runs 14 of 572 summaries stayed unusable. Each summarizer call now gets its own seed.

`scripts/test_64k.py` runs all four arms with every switch on: 16 of 16 checks pass on this Mac with a stand-in for mini-swe-agent. The real
package and the real model are still to be tested on Tillicum. `scripts/check_run.py` checks a finished run.

**Smoke test on Tillicum (job 706268, 4 long tasks per arm, seed 1): both arms work with the real model.** All switches on, all 8 tasks ended with
a submission.
- Summarize: 10 summaries in 4 tasks, 54.6k down to 5.4k tokens on average, none unusable. 206 calls and 20 minutes per task, 1 task at the
  500-step limit, 0 empty patches.
- Mask: 740 outputs hidden, but 3 of 4 tasks were still told to stop at the limit. 196 calls and 14 minutes per task, 2 empty patches. In both
  (django-11885, sympy-19040) the log shows no editor edit, no `sed -i` and no git undo, so the model most likely never changed a file: no
  sign of a lost patch.

## Are the 64k, 128k and paper numbers comparable? (Dec 27 2026)

**Between our own runs: yes, once the 128k grid is filled in.** `scripts/final_setup.sh` now holds the settings for both budgets. A stand-in `sbatch`
showed that a 64k and a 128k job receive the same values except the context limit and the 95% point. Same tasks, model, sampling and grader.
What is left:
- **680340 (128k, seed 1) ran without `SALVAGE_CONTEXT`.** It would have changed one run: ReAct on sympy-12419, which had two edits and lost its patch.
  Worth at most 1 point in that seed and 0.3 in the 3-seed mean.
- **Arms are paired differently in the jobs** (64k: ReAct + summarize, 128k: ReAct + ACM). Load can change how often a command hits 60 s. Check the
  timeout counts per run afterwards.
- **The 500-step limit cuts long runs.** It can hit summarize more, because summaries let a run continue. Report the share per arm.
- **The three earlier 128k seeds (676150/1/2) stay out of this table:** they have no editor and the old tool rule.

**Against the paper: roughly comparable, only for ReAct and ACM, only at 128k.** Remaining differences: sampling (ours 0.6 / 0.95, theirs probably 1.0 /
1.0), tasks (our stratified 100, theirs not stated), task prompt (theirs not published), reply limit, command limit, step limit, and the token marker, which
their ReAct also gets. The switch for it (`MARKER_ALL_ARMS`) exists since Nov 18, but the decision was left
pending and it is off in every run of this grid. The marker looks harmless: our ACM has it and ties ReAct. Our summarize differs from the paper's summary agent (we keep the last 3
turns and trigger at 95%), and the paper has no masking arm.

**Failures in the final 128k setup so far (680340, 75 of 200 runs):** 49 wrong patch (34 of them right file, wrong logic), 14 no patch, 12 broke existing
code. `scripts/code_failures.py` now counts the new `context_limit` ending as the harness, not the model.
