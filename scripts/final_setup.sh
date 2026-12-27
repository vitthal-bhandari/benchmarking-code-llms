# The frozen harness settings (plan.md, Dec 27 2026). Sourced by run_64k.sh and run_128k.sh, so the two budgets cannot
# drift apart. Same as job 680340 plus SALVAGE_CONTEXT. Do not edit while a comparison is still being filled in.
export PASS_REASONING=1 SEED_PER_STEP=1 PREFIX_CACHE=1 TESTBED_ENV=1 NO_INTERNET=1 KEEP_TMP=1
export SUBMIT_STAGED=1 SALVAGE_FORMAT=1 SALVAGE_CONTEXT=1 SAVE_OUTPUT_CAP=200000 ANY_TOOL_RULE=1 EDIT_TOOL=1
export PACK=1 HARNESS=v2.1 STEP_LIMIT=500 TASK_TIME_LIMIT=9000 WORKERS=8 TIME_LIMIT="${TIME_LIMIT:-8:00:00}"
export SWEBENCH_SIF_DIR="${SWEBENCH_SIF_DIR:-/gpfs/scrubbed/$USER/swebench_sif}"
SETUP=v2.1env-pc-rs-ss-hf-tr-ed-sc   # goes into the run names
