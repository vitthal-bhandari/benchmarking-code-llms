# Pre-registration: which agent flaws a harness rule can fix (Dec 16 2026)

Written before any replay or rerun below was launched. The git commit that adds this file
is the timestamp. Changes after launch go in a dated "Amendments" section at the end, never
into the text above it.

## Question and decision rule

For each flaw we see in our runs, does the simplest harness rule fix it, or does it need
learning? A flaw counts as **rule-fixable** if its rule recovers at least half of the flaw's
expected ceiling at no more than 1.5 times the cost (tokens and wall time, each). It is
**rule-fixable but too costly** if the rule recovers half the ceiling only above 1.5 times
the cost. Otherwise it **needs learning** (or a better rule than ours). Only the last two
classes justify training. The best rule set is the baseline any trained method must beat.

**Expected ceiling.** For a failed run that shows the flaw, `p_solve` is the share of the 12
v2.1 runs of its task (4 arms x 3 seeds) that resolved it. The expected ceiling is the sum of
`p_solve` over the flaw's failed runs: what we would recover if the fix made each of those
runs behave like an average run on its task. Runs on tasks no run ever solved contribute 0.

## Flaws, as rules over the raw trajectory

Code: `scripts/flaw_table.py` (writes `results/flaw_features.jsonl`). Evidence is for A1
(ReAct) on Qwen3.5-9B, 64k, harness v2.1, 3 seeds, 297 runs, unless stated.

| flaw | rule | A1 fires | fail rate, flagged vs not | expected ceiling (A1) |
|---|---|---|---|---|
| WRONG_ENV | a step installs a package or hits an import error | 272/297 | 62% vs 100% (not informative: nearly every run fires) | whole gap |
| LOOP | 10-step window with >= 8 steps repeating an earlier command AND output | 185/297 | 70% vs 56% | 23.0 runs (7.7 pt) |
| UNTESTED | non-empty patch, no test run after the last source edit | 113/297 | among patches: resolve 53% vs 72% tested | 7.7 runs (2.6 pt) |
| HUGE_OUTPUT | one observation > 30k chars, or a single-output overflow | 37/297 | 70% vs 64% | 6.1 runs (2.0 pt) |
| CUT_OFF | patch taken by the harness at STOP, step or time limit | 44/297 | 50% vs 68% | 2.3 runs (0.8 pt) |
| NO_EDIT | found the gold file, never edited, never looped | 9/297 | 100% vs 64% | 1.3 runs |
| NOT_LOCALISED | never named a gold file | 9/297 | 100% vs 64% | 0.7 runs |
| TOOL_UNUSED (A3) | ACM arm never calls manage_context | 291/297 | 67% vs 50% | 36.3 runs (12.2 pt) |
| SUMMARY_LOST (A2) | patch misses every gold file, though one was named before the first summary | 12/297 | 83% vs 51% | 0.2 runs |

**WRONG_ENV is a harness bug, not a model flaw.** The agent's shell runs conda base Python
3.11 (`/opt/miniconda3/bin/python`), not the task's `testbed` env. mini-swe-agent 2.4.6 sets
`BASH_ENV=/root/.bashrc` for this, but under `singularity exec --contain --fakeroot` we
believe `/root` is a fresh empty home, so the file is not found (to be confirmed by the smoke
test below). Evidence: 914 of 1,188 v2.1 runs print a base-Python path; about 87% run
`pip install` (mostly `pytz`, `sqlparse`, `asgiref`, `-e .`); in A1 seed 1, of 784 commands
that mention a Django test runner, 18 printed a test summary and 133 died on an import error.
The grader is not affected (it activates `testbed` itself). The Complexity Trap's released
trajectories (Docker) show none of this: 0 of 57 install packages or miss `pytz`.

**Cross-model presence (harness v1 runs, one seed per arm).** LOOP: Qwen at 32k/64k/128k and
MiMo-9B (69/99 A1 runs at 64k, all failed); rare in Gemma-4-12B (14/99). HUGE_OUTPUT: Gemma's
main flaw (60/99 A1 runs at 64k, fail 80% vs 54%), rare in Qwen and MiMo. UNTESTED: Gemma
never runs a test after its last edit (0 of 145 patches at 64k and 128k). WRONG_ENV: every
model and budget.

## Fixes (harness rules) and their expected cost

Implemented in `scripts/memory_agent.py` (`RULES=` env, harness v2.1 only), unit-tested in
`scripts/test_harness_v2.py` (84 checks pass).

| flaw | rule | expected cost |
|---|---|---|
| WRONG_ENV | `TESTBED_ENV=1`: put the testbed env first on PATH for every agent command | none |
| LOOP | `loop`: a repeated command+output is replaced by a pointer to the step where it was first seen; >= 5 repeats in the last 10 steps trigger one nudge to edit or submit (at most every 20 steps) | fewer tokens |
| UNTESTED | `gate`: the first submit with no test run since the last source edit is refused once, with an instruction to run the existing tests | +10 to 30% steps on gated runs |
| CUT_OFF | `warn`: one message at 80% of the context window to finish and submit | none |
| HUGE_OUTPUT | `trunc`: observations over 10k chars keep 6k head and 3k tail | fewer tokens |
| TOOL_UNUSED | harness-triggered compression at 95% (= A2 summarize) | already measured: 2.2x tokens, 2x wall time |

## Tests

**T1. Counterfactual replay (LOOP, UNTESTED, CUT_OFF).** For each A1 v2.1 run that failed,
shows the flaw and is on a solvable task, rebuild the state just before the onset step (re-run
the first k-1 commands in a fresh container, feed the same k-1 turns as history) and sample the
continuation with and without the flaw's rule. Only the rule differs. 5 samples per condition,
sampling seeds 11 to 15 (not 1 to 3, which could reproduce the original continuation).
Manifests: `configs/replay/*.json` (`scripts/build_replay_manifest.py`): LOOP 66 runs, UNTESTED
3, CUT_OFF 6. One entry per run; when a run shows several flaws the earliest onset wins.
Primary outcome per flaw: recovered runs = sum over source runs of (mean resolve with rule minus
mean resolve without), divided by the expected ceiling of the same runs. Test: paired sign-flip
permutation over source runs, two-sided, alpha 0.05 for LOOP. UNTESTED and CUT_OFF have too few
runs for a test; they are reported as descriptive only. Analysis: `scripts/analyze_replay.py`,
exactly as written at this commit. Replays where more than 20% of re-run outputs differ from the
source are reported separately; they stay in the primary analysis.

**T2. Environment fix, full reruns.** A1 with `TESTBED_ENV=1`, seeds 1 to 3, same 99 tasks, same
settings as the v2.1 grid. Compared per task with the existing A1 v2.1 seeds 1 to 3 (paired
sign-flip over tasks). Replay cannot test this flaw, because the bad environment is present from
step 1.

**T3. Best rule set.** A1 with `TESTBED_ENV=1` and `RULES=loop.gate.warn.trunc`, seeds 1 to 3,
packed with T2 on the same GPUs. This is the baseline any trained method must beat. Compared
with T2 (the rules' own effect, given the right environment) and with A2 summarize (cost).

**T4. Codebook reliability.** Two coders label the 50-run blind packet in `labels/kappa_flaws/`
(`scripts/make_kappa_packet.py`). Bar: Cohen's kappa >= 0.6 between coders and between each
coder and the rule, per flaw. A rule below the bar is rewritten before its numbers are used in
the paper. WRONG_ENV is positive in 44 of 50 sampled runs, so its kappa is unstable and we
report raw agreement for it too.

## Predictions, written before any result

| test | prediction (point, 90% range) |
|---|---|
| T1 LOOP | control resolve 0.10 (0.04 to 0.18); rule 0.25 (0.12 to 0.40); share of expected ceiling 0.45 (0.15 to 0.80); token ratio 0.9 (0.7 to 1.1). Verdict uncertain, near the bar |
| T1 UNTESTED | the gate makes every gated run test before submitting; resolve gain not measurable with 3 runs |
| T1 CUT_OFF | small; not measurable with 6 runs |
| T2 env fix | A1 34.7 -> 40 (36 to 45); share of Django test commands that print a summary rises from about 2% to over 50%; BROKE_EXISTING share of failures falls |
| T3 best rule set | 45 (40 to 50), at <= 1.2x A1+env tokens. If it reaches A2's 47.3 at clearly lower cost, simple rules match summarization |
| TOOL_UNUSED | already measured: harness compression (A2) beats A3 by 14 pt, above the 12.2 pt expected ceiling, at 2.2x tokens. Classed **rule-fixable but too costly**: the clearest case where learning is justified, by cost rather than by accuracy |

**Held-out predictions** (to check after T1 to T3, on runs not used to design the rules):

- **Second model, Gemma-4-12B at 64k, harness v2.1, `TESTBED_ENV=1`:** the loop rule changes
  little (+0 pt, -2 to +2), because Gemma rarely loops; `trunc` helps (+4 pt, +1 to +7), because
  huge outputs are Gemma's main flaw; `gate` raises its test runs from about 0 to most patches.
- **Unseen tasks, 50 SWE-bench Verified Django tasks outside our 99** (drawn with seed 20261216
  before running, listed in `configs/heldout_django_50.txt`): LOOP fires in 50 to 70% of A1 runs; the best rule set beats A1+env by
  +5 pt (0 to +10); the env fix helps by a similar amount as on the 99.

## Prior work: which of our flaws their baselines had

| work | flaw in its baseline | evidence |
|---|---|---|
| ACM (arXiv 2607.23809) | no graceful stop for ReAct: "the rollout ends only when the model emits a final answer or hits the 128K context cap" (App. A) | paper. In our v1 harness the same design lost 15 of 99 runs to overflow at 128k and left ReAct at 17 to 19% at 64k, against 31 to 37% with a graceful stop (v2.1) |
| ACM | memory tools left to an untrained model (TOOL_UNUSED) | our A3: manage_context in 6 of 297 runs, query_memory in 0; A3 33.3 vs A1 34.7 (p = 0.71). Their ACM Base gain on SWE (0.508 vs 0.489) is not reproduced |
| ACM | one run per method on SWE, no variance | paper reports no trials or seeds for SWE; our seeds of one arm disagree on 16 to 24 of 99 tasks, larger than their 1.9 pt gap |
| ACM | SWE harness not released | repo implements only search benchmarks (docs/acm_vs_ours.md) |
| The Complexity Trap (arXiv 2508.21433) | masking keeps the agent's commands, so loops continue (LOOP under the fix) | our A4: 43 of 89 OUT_OF_BUDGET runs reach 500 steps. Their own Qwen3-32B trajectories loop in only 1 of 57, so the flaw shows at 9B, not at 32B |
| CLM (arXiv 2609.37725) | the 9B leaves context unmanaged (their App. F: no edits in half the TB2.1 tasks); same as TOOL_UNUSED, found independently | paper. Their TB2.1 setup scores the final container state on overflow, so it has no graceful-stop flaw |
| mini-swe-agent with Singularity | agent commands run outside the testbed env (WRONG_ENV) | our runs; to be confirmed by the smoke test. Docker is not affected |

## Runs (Tillicum), after this file is committed

Env gate first (Amendments 2 and 3): the oracle, then the 20-task A/B on dumpling.

    # dumpling, from the repo root (plain bash, no scheduler); expect VERDICT broken False, fixed True
    HF_HOME=/mnt/disk2/$USER/.cache/huggingface EVAL_VENV=<eval venv> bash scripts/env_oracle.slurm
    # Klone (optional second cluster): sbatch scripts/env_oracle.slurm
    tmux new -d -s envab 'bash scripts/dumpling_env_ab.sh 2>&1 | tee logs/dumpling_env_ab.log'

T1 replay, 15 jobs (3 source seeds x 5 samples, rule and control packed in one job):

    for S in 1 2 3; do for K in 1 2 3 4 5; do
      SRC=$(ls -d runs/qwen35-9b-v2.1_none_s${S}_tillicum_*)
      PACK=1 HARNESS=v2.1 STEP_LIMIT=500 TASK_TIME_LIMIT=9000 SEED=$((10+K)) \
      REPLAY_MANIFEST=configs/replay/$(basename $SRC).json INSTANCE_FILE=configs/mem_subset_99.txt \
      OUTPUT_DIR=runs/replay_s${S}_k${K}_@ARM@ \
        bash scripts/launch_arms.sh configs/models/qwen35-9b.env none:manifest none:
    done; done

T2 and T3 (plus A2 with the fix, Amendment 2c), 3 jobs, three arms packed per GPU:

    for SEED in 1 2 3; do PACK=1 HARNESS=v2.1 STEP_LIMIT=500 SEED=$SEED TASK_TIME_LIMIT=9000 TESTBED_ENV=1 \
      INSTANCE_FILE=configs/mem_subset_99.txt OUTPUT_DIR=runs/qwen35-9b-v2.1env_@ARM@_s${SEED}_tillicum \
      bash scripts/launch_arms.sh configs/models/qwen35-9b.env none: none:loop.gate.warn.trunc summarize; done

Estimated compute: T1 about 220 agent-hours (about 4.5 full A1 runs), T2+T3 6 full runs.

## Amendments

**Amendment 1 (Dec 17 2026, before any launch): how the env fix works.** `TESTBED_ENV=1` no
longer only overrides PATH. `scripts/testbed_env.py` writes the line SWE-bench puts in
`/root/.bashrc` (`source .../conda.sh && conda activate testbed`) to `/opt/swe_activate_testbed.sh`
inside the sandbox and points BASH_ENV at it, and also sets the testbed PATH and conda variables,
because bash skips an unreadable BASH_ENV file without a word (the original bug). Every task, fixed
or not, now records `env_probe.json` (HOME, /root, whether the activation ran, which Python);
with the fix on, a task whose shell is not on testbed stops with an error. A replay with
`TESTBED_ENV=1` is refused: replay sources ran in the broken env, so a fixed env would change
every prefix output. T1 therefore runs in the broken env, as written.

**Amendment 2 (Dec 17 2026, before any launch): an env gate before T2 and T3.**
(a) Oracle (`scripts/env_oracle.py`, Klone): for 3 django and 2 astropy tasks, the grader's own
eval script, minus its own env lines, runs inside the agent's exact shell. Pass = unpatched repo
fails some FAIL_TO_PASS test and the gold patch is resolved by SWE-bench's `get_eval_report`.
Required: broken mode fails, fixed mode passes on all 5. (b) A/B: A1 and A2 with the fix, seed 1,
on 20 tasks (`configs/env_ab_20.txt`: 15 django, 5 astropy, drawn with seed 20261217 from the 61
tasks that some v2.1 run solved and some failed), against the broken v2.1 seeds 1 to 3 on the same
tasks. Analysis: `scripts/env_incident.py --ab`. Predictions: canary ok in >= 99% of tasks; runs
with a pip install <= 10% (now about 85%); runs missing a task dependency <= 5%; executed test
commands that die of env errors <= 2% (now 11 to 17%); A1 executed test commands that run >= 65%
(now 42%); A1 runs with any test that ran 18% -> 35% (25 to 50); resolve A1 +5 pts (-5 to +15),
A2 +3 (-7 to +13), A2 still above A1. The 20 tasks are flip tasks, so the resolve delta is read
as a direction only. T2 and T3 launch only if (a) passes and (b) meets the canary and env-death
predictions; a miss there is a harness bug to fix, not a result.
(c) Because the A2 advantage was measured in the broken env, T2 adds A2 summarize with the fix,
seeds 1 to 3 (3 more runs), so the headline comparison is made in the right env.

**Amendment 3 (Dec 17 2026, before any launch): the A/B runs on dumpling, with a same-hardware
control.** To save Tillicum credit, the 20-task A/B runs on dumpling (2x A40) with
`scripts/dumpling_env_ab.sh`. Model, vLLM flags, sampling, harness v2.1, 64k context, 500 steps,
seed 1 and 8 workers per arm match the Tillicum v2.1 runs. One setting differs on purpose: the
per-task wall limit (`TASK_TIME_LIMIT`) is 27000 s instead of 9000 s, because an A40 is about 2 to 3
times slower than an H200 and the 500-step limit should stay the budget that binds (on Tillicum the
wall limit ended 23 of 1,188 task runs). `dumpling_run.sh` gained that option; before this it had no
wall limit at all. The job's own length is not limited (no scheduler).
Because hardware now differs from the broken baseline, dumpling also runs A1 and A2 in the broken
env on the same 20 tasks (`runs/qwen35-9b-v2.1envoff_ab_*`), after the fixed pair. Then:
(i) the env predictions of Amendment 2b (canary, pip, missing dependency, env deaths, tests that
ran) are judged on the fixed runs as written; they do not depend on hardware.
(ii) The resolve deltas of Amendment 2b are judged fixed vs dumpling broken (same hardware, both
seed 1). Fixed vs the Tillicum seeds 1 to 3 is reported as secondary.
(iii) Hardware check: dumpling reproduces Tillicum if dumpling broken resolves, per arm, within the
Tillicum per-seed range on these 20 tasks widened by 2 tasks (A1: 5, 10, 9 of 20, so 3 to 12; A2: 16,
10, 15, so 8 to 18). With 20 tasks this only catches a gross difference; a finer check needs the
99-task runs.
The oracle also runs on dumpling, because its apptainer is a rootless conda-forge build that does
fakeroot differently from Klone's; Klone is optional. The gate for T2 and T3 is unchanged.
Note on power: the broken A1 runs on these 20 tasks executed only 22 to 47 test commands each, so
the env-death and ran-share predictions rest on small counts.
