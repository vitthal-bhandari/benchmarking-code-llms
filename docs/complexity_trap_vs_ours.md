# Observation masking (A4 `mask`): The Complexity Trap vs ours

Checked Dec 15 2026 against github.com/JetBrains-Research/the-complexity-trap @ `bf15b5f`
(no tags; a SWE-agent fork) and the released SWE-agent trajectories on HF
(`local-Qwen3-32B_thinking-baseline_N_1_M_10`, 57 tasks).

## Masking itself

| parameter | theirs (`config/default_no_demo_N=1_M=10.yaml`, `sweagent/agent/history_processors.py` `LastNObservations`) | ours (`memory_agent.py` `_mask_observations`) | status |
|---|---|---|---|
| window | `n: 10` observations, `polling: 1` | `MASK_WINDOW=10` | = |
| what is masked | whole observation message (rendered template included) | whole tool message (rendered template included) | = |
| placeholder | `Old environment output: ({len(text.splitlines())} lines omitted)` | same string, same count | = (fixed: was `count("\n")+1`) |
| task message | first observation never masked | user role, never counted | = |
| reasoning and actions | kept | kept | = |
| list content | first text part | first text part | = |
| tags / demos | `keep_output` / `remove_output` tags, demos exempt; unused in this config | none | = in effect |
| when applied | request time, on a copy | in place (window only slides forward); originals in `raw_messages.json` | = in effect |
| counted as observations | every `message_type: observation` after the task, any role | tool messages only | ≈ see below |

**Rendering diff:** replaying their history through our function and string-comparing with their logged
prompts: 1,230 steps, 39,456 messages, **1 mismatch**. The mismatch is SWE-agent's final
"Exited (autosubmitted)" user message, which their counter treats as an observation. It appears
only after the agent has exited and has no mini-swe-agent counterpart. Script: `scripts/check_mask_rendering.py`.

## Differences that come from the scaffold, not from masking (apply to every arm)

| | theirs | ours | effect |
|---|---|---|---|
| tools | SWE-agent windowed file viewer (100 lines), search, `edit_replace`, `submit` | bash + `submit_patch` (v2.1) | different observations, so different line counts and growth |
| observation template | output + `(Open file: …)(Current directory: …)bash-$` | mini's `<returncode>…<output>…` | placeholder counts differ by template |
| reasoning in history | **dropped**: logged prompts carry ~0 chars of thought (vLLM separates it, SWE-agent drops it) | Qwen3.5 template re-renders all reasoning | our context fills faster; masking touches only outputs in both |
| format errors | requeried, never stored (`max_requeries: 3`) | stored as user messages, never masked | small |
| context limit | 120K input (128K − 8K) | 64K (our budget) | deliberate |
| turn limit | 250 calls | 500 | deliberate (report Dec 15) |
| overflow | SWE-agent autosubmit | STOP at 95%, then harness diff (v2.1) | both submit the diff |
| sampling | temperature 0.8 | 0.6, top_p 0.95, top_k 20 (Qwen card) | all arms share ours |
| model | Qwen3-32B, Qwen3-Coder-480B, Gemini 2.5 Flash | Qwen3.5-9B | |
