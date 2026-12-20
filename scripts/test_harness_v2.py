#!/usr/bin/env python3
"""Offline test of MemoryAgent v1/v2 message handling. No GPU, no vLLM, no SWE-bench
image: mini-swe-agent's real agent loop + a LocalEnvironment over a scratch git
repo + a scripted fake LLM patched in for litellm.completion.

  python scripts/test_harness_v2.py        # needs mini-swe-agent 2.4.x, transformers

Checks, per arm, the behaviours docs/acm_vs_ours.md lists for v2.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import litellm  # noqa: E402
from minisweagent.config import get_config_from_spec  # noqa: E402
from minisweagent.environments.local import LocalEnvironment  # noqa: E402
from minisweagent.models import get_model  # noqa: E402

import memory_agent as ma  # noqa: E402

CAP, MAXTOK = 9000, 1000
SUMMARIZE_AT = int(0.95 * CAP)
MEMORY_BLOCK = ("<memory>\n## Knowledge state\n- /repo/a.py line 3 holds the bug; edited it.\n\n"
                "## Thoughts\nNext: run the test in /repo/test_a.py.\n</memory>")


def resp(content=None, tool_calls=None, reasoning=None):
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return litellm.ModelResponse(
        choices=[{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": msg}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, model="fake")


def call(name, args, i=[0]):
    i[0] += 1
    return [{"id": f"call_{i[0]}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]


def bash(cmd):
    return call("bash", {"command": cmd})


class FakeLLM:
    """Plays an agent. `script` maps the agent-turn index to a response; memory
    calls (no tools) get a canned <memory>; STOP / nudge get scenario replies."""

    def __init__(self, script, on_stop="ignore", on_nudge="comply"):
        self.script, self.on_stop, self.on_nudge = script, on_stop, on_nudge
        self.agent_requests, self.mem_prompts, self.turn = [], [], 0

    def __call__(self, model=None, messages=None, tools=None, **kw):
        if not tools:  # summarizer / querier
            self.mem_prompts.append(messages)
            text = messages[-1]["content"]
            if "Recall request" in text:
                return resp(content="<think>scan</think>- **Relevant findings:** /repo/a.py line 3")
            return resp(content=MEMORY_BLOCK)
        self.agent_requests.append({"messages": json.loads(json.dumps(messages, default=str)),
                                    "tools": [t["function"]["name"] for t in tools]})
        last_user = next((m for m in reversed(messages) if m["role"] == "user"), {})
        lu = str(last_user.get("content", ""))
        last = messages[-1]
        if last["role"] == "user" and "must now conclude" in lu or "STOP." in lu:
            if self.on_stop == "submit":
                return resp(tool_calls=bash("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff"))
            if self.on_stop == "tool":
                return resp(tool_calls=call("submit_patch", {}))
            return resp(tool_calls=bash("ls"), reasoning="ignoring the stop")
        if last["role"] == "user" and "MUST immediately call manage_context" in lu:
            return resp(tool_calls=call("manage_context", {}), reasoning="compress now")
        self.turn += 1
        r = self.script.get(self.turn)
        if r is None:  # default: grow the context with a big observation
            return resp(tool_calls=bash("python3 -c \"print('lorem ipsum dolor ' * 220)\""),
                        reasoning=f"thinking at turn {self.turn}")
        return r


def make_repo():
    d = Path(tempfile.mkdtemp(prefix="v2test_"))
    subprocess.run("git init -q && echo 'x = 1' > a.py && mkdir tests && echo 'y = 1' > tests/test_a.py && "
                   "git add a.py tests/test_a.py && "
                   "git -c user.email=t@t -c user.name=t commit -qm init", shell=True, cwd=d, check=True)
    return d


def run_arm(policy, harness, script, on_stop="ignore", on_nudge="comply", step_limit=40, **agent_kw):
    repo = make_repo()
    ma.FORCED_SUBMIT_CMD = f"cd {repo} && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff"
    ma.SUBMIT_DIFF_CMD = ma.SUBMIT_DIFF_CMD.replace("cd /testbed", f"cd {repo}", 1) if "/testbed" in ma.SUBMIT_DIFF_CMD \
        else __import__("re").sub(r"^cd \S+", f"cd {repo}", ma.SUBMIT_DIFF_CMD)
    fake = FakeLLM(script, on_stop, on_nudge)
    litellm.completion = fake
    ma.litellm.completion = fake
    cfg = get_config_from_spec("swebench.yaml")
    cfg["agent"]["step_limit"] = step_limit
    cfg["agent"]["system_template"] += ma.build_system_addendum(policy, harness, CAP)
    if harness == "v2.1":
        cfg["agent"]["instance_template"] = ma.patch_instance_template_v21(cfg["agent"]["instance_template"])
    cfg["model"]["model_name"] = "hosted_vllm/Qwen/Qwen3.5-9B"
    cfg["model"].setdefault("model_kwargs", {})["max_tokens"] = MAXTOK
    model = get_model(config=cfg["model"])
    env = LocalEnvironment(cwd=str(repo), timeout=30)
    agent = ma.MemoryAgent(model, env, memory_policy=policy, context_cap=CAP, summarize_at=SUMMARIZE_AT,
                           keep_last_k=3, harness=harness, **agent_kw, **cfg["agent"])
    info = agent.run("Fix the bug in a.py.")
    out = Path(tempfile.mkdtemp()) / "t.traj.json"
    agent.save(out)
    trace = json.loads((out.parent / "memory_trace.json").read_text())
    return agent, fake, info, trace


FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


MARKER_RE = __import__("re").compile(r"\[CURRENT CONTEXT TOKEN: \d+\]")


def markers_in(msgs):
    """Real markers only (digits), never the system prompt's own description of them."""
    return sum(len(MARKER_RE.findall(str(m.get("content")))) for m in msgs if m.get("role") != "system")


def main():
    edit = resp(tool_calls=bash("sed -i.bak 's/x = 1/x = 2/' a.py && rm a.py.bak && cat a.py"),
                reasoning="edit the bug")

    print("\n[A3 v2 faithful] voluntary mc, query_memory, STOP ignored -> forced submit")
    agent, fake, info, tr = run_arm("acm", "v2", {
        1: edit,
        3: resp(tool_calls=call("manage_context", {}), reasoning="free space"),
        4: resp(tool_calls=call("query_memory", {"summary_id": 1, "query": "which file has the bug"})),
    })
    sysmsg = fake.agent_requests[0]["messages"][0]["content"]
    check(f"Your context window is {CAP} tokens" in sysmsg, "system prompt states the context window")
    check("Watch the [CURRENT CONTEXT TOKEN: N] marker" in sysmsg, "ACM strategy block present")
    check(fake.agent_requests[0]["tools"] == ["bash", "manage_context", "query_memory"], "3 tools offered")
    check("DO NOT CALL THIS TOOL until" in json.dumps(ma.MEM_TOOLS_V2), "paper's query_memory guard")
    check(all(markers_in(r["messages"]) <= 1 for r in fake.agent_requests),
          "outgoing requests carry at most ONE marker")
    later = [r for r in fake.agent_requests if any(m["role"] == "tool" for m in r["messages"])]
    check(all(str([m for m in r["messages"] if m["role"] == "tool"][-1]["content"]).rstrip().endswith("]")
              and "[CURRENT CONTEXT TOKEN" in str([m for m in r["messages"] if m["role"] == "tool"][-1]["content"])
              for r in later), "the marker sits on the latest tool message")
    check(markers_in(agent.messages) == 0 and markers_in(agent.raw_messages) == 0, "no marker stored in history")
    tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
    summ = [m for m in tool_msgs if str(m["content"]).find("[summary_id: 1]") >= 0]
    check(len(summ) == 1 and "Knowledge state" in summ[0]["content"] and "<memory>" not in summ[0]["content"],
          "manage_context returns the inner summary as its tool result")
    mc_turns = [m for m in agent.messages if m["role"] == "assistant" and
                any((tc.get("function") or {}).get("name") == "manage_context" for tc in (m.get("tool_calls") or []))]
    check(not mc_turns, "calling assistant turn dropped (mc_drop_call_message)")
    i_sum = agent.messages.index(summ[0])
    check(i_sum == 2, f"summary tool msg sits right after system+task (index {i_sum})")
    sp = fake.mem_prompts[0][0]["content"]
    check(len(fake.mem_prompts[0]) == 1 and fake.mem_prompts[0][0]["role"] == "user",
          "summarizer gets one user message (no system)")
    check("$ sed -i.bak" in sp and "<think>\nedit the bug\n</think>" in sp,
          "summarizer input includes commands and reasoning")
    check("future calls to query_memory" in sp, "A3 summary instruction mentions query_memory")
    qm = [m for m in tool_msgs if "[query_memory: summary_id=1]" in str(m["content"])]
    check(len(qm) == 1 and "<think>" not in qm[0]["content"], "query_memory returns ACM format, thinking stripped")
    check("Saved messages under summary_id=1" in fake.mem_prompts[1][0]["content"], "ACM recall prompt used")
    check(tr["compress_prompts"] == 0, "no compress nudge in faithful A3")
    check(tr["stop_prompted"] and tr["forced_submit"], "STOP at 95% then forced submit when ignored")
    check(info.get("exit_status") == "Submitted" and "x = 2" in info.get("submission", ""),
          "forced submission carries the git diff")
    check([e["trigger"] for e in tr["edits"]] == ["voluntary"], "edit logged as voluntary")
    check(agent._last_mc_end == agent.messages.index(summ[0]) + 1 or agent._last_mc_end > 2,
          "boundary moved past the summary")

    print("\n[A1 v2] STOP at 95% -> model submits itself")
    agent, fake, info, tr = run_arm("none", "v2", {1: edit}, on_stop="submit")
    sysmsg = fake.agent_requests[0]["messages"][0]["content"]
    check(f"Your context window is {CAP} tokens" in sysmsg and "manage_context" not in sysmsg,
          "A1 prompt: window line, no memory text")
    check(fake.agent_requests[0]["tools"] == ["bash"], "A1 has bash only")
    check(all(markers_in(r["messages"]) == 0 for r in fake.agent_requests), "A1 sees no marker (default)")
    check(tr["stop_prompted"] and not tr["forced_submit"], "STOP fired, model submitted on its own")
    check(info.get("exit_status") == "Submitted" and "x = 2" in info.get("submission", ""), "A1 patch kept")
    check(max(s["ctx_tokens"] for s in tr["steps"]) < CAP, "never exceeded the cap")

    print("\n[A3 v2 acm_nudge] nudge at 95% -> forced compression")
    agent, fake, info, tr = run_arm("acm_nudge", "v2", {1: edit}, step_limit=14)
    check(tr["compress_prompts"] >= 1 and tr["n_edits"] >= 1, "nudged and compressed")
    check(all(e["trigger"] == "forced" for e in tr["edits"]), "edits logged as forced")
    check(all(markers_in(r["messages"]) <= 1 for r in fake.agent_requests), "single transient marker")

    print("\n[A2 v2] harness compression keeps last 3 turns, window line, no marker")
    agent, fake, info, tr = run_arm("summarize", "v2", {1: edit}, step_limit=14)
    check(tr["n_edits"] >= 1 and all(e["trigger"] == "harness" for e in tr["edits"]), "harness compressions")
    s_msgs = [m for m in agent.messages if (m.get("extra") or {}).get("is_summary")]
    check(s_msgs and "<memory>" in s_msgs[-1]["content"] and "Knowledge state" in s_msgs[-1]["content"],
          "A2 summary message carries the extracted <memory>")
    check("future calls to query_memory" not in fake.mem_prompts[0][0]["content"], "A2 instruction has no query clause")
    check(all(markers_in(r["messages"]) == 0 for r in fake.agent_requests), "A2 sees no marker (default)")
    check(f"Your context window is {CAP} tokens" in fake.agent_requests[0]["messages"][0]["content"], "A2 window line")

    print("\n[A3 v1 regression] marker on every observation, nudges, no forced submit")
    agent, fake, info, tr = run_arm("acm", "v1", {1: edit}, step_limit=14)
    obs = [m for m in agent.messages if m["role"] == "tool"]
    check(sum("[CURRENT CONTEXT TOKEN" in str(m["content"]) for m in obs) >= len(obs) - 1,
          "v1 stamps the marker into stored observations")
    check(tr["compress_prompts"] >= 1, "v1 nudges")
    check("Your context window is" not in fake.agent_requests[0]["messages"][0]["content"], "v1 prompt unchanged")
    check(not tr["forced_submit"], "v1 never force-submits")

    edit_test = resp(tool_calls=bash("echo 'y = 2' > tests/test_a.py && echo 'scratch' > repro.py"),
                     reasoning="touch a test file and a scratch script")

    print("\n[A1 v2.1] submit_patch tool -> harness diff, tests and untracked files left out")
    agent, fake, info, tr = run_arm("none", "v2.1", {1: edit, 2: edit_test,
                                                    3: resp(tool_calls=call("submit_patch", {}))})
    task_msg = fake.agent_requests[0]["messages"][1]["content"]
    check(fake.agent_requests[0]["tools"] == ["bash", "submit_patch"], "A1 offered bash + submit_patch")
    check("submit_patch" in task_msg and "patch.txt" not in task_msg, "task prompt: submit_patch replaces patch.txt flow")
    sub = info.get("submission", "")
    check(info.get("exit_status") == "Submitted" and "x = 2" in sub and "diff --git" in sub, "diff submitted")
    check("test_a.py" not in sub and "repro.py" not in sub, "test file and untracked script left out")
    check(tr["submit_via"] == "submit_patch", "submit_via logged")

    print("\n[A1 v2.1] old echo sentinel with a non-diff payload -> replaced by the harness diff")
    agent, fake, info, tr = run_arm("none", "v2.1", {1: edit, 2: resp(tool_calls=bash(
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat a.py"))})
    sub = info.get("submission", "")
    check(info.get("exit_status") == "Submitted" and sub.startswith("diff --git") and "x = 2" in sub,
          "non-diff payload replaced by git diff")
    check(tr["submit_via"] == "sentinel", "submit_via = sentinel")

    print("\n[A2 v2.1] step limit reached with an edit made -> diff salvaged")
    agent, fake, info, tr = run_arm("summarize", "v2.1", {1: edit}, step_limit=6)
    check(info.get("exit_status") == "Submitted" and "x = 2" in info.get("submission", ""),
          "step-limit run submits its diff instead of LimitsExceeded")
    check(tr["submit_via"] == "step_limit" and tr["n_steps"] == 6, "submit_via = step_limit after 6 steps")

    print("\n[A3 v2.1] per-task time cap reached -> diff salvaged")
    agent, fake, info, tr = run_arm("acm", "v2.1", {1: edit, 2: resp(tool_calls=bash("sleep 2"))},
                                    wall_time_limit_seconds=1)
    check(info.get("exit_status") == "Submitted" and "x = 2" in info.get("submission", "")
          and tr["submit_via"] == "time_limit", "time-capped run submits its diff (submit_via = time_limit)")

    print("\n[A3 v2.1] STOP ignored -> forced harness diff; tools include submit_patch")
    agent, fake, info, tr = run_arm("acm", "v2.1", {1: edit})
    check(fake.agent_requests[0]["tools"] == ["bash", "manage_context", "query_memory", "submit_patch"],
          "A3 offered 4 tools")
    stop_msgs = [m for m in agent.messages if (m.get("extra") or {}).get("stop_prompt")]
    check(stop_msgs and "submit_patch" in stop_msgs[0]["content"], "STOP text points to submit_patch")
    check(tr["forced_submit"] and tr["submit_via"] == "stop_forced" and "x = 2" in info.get("submission", ""),
          "forced submit carries the diff")
    summ = [m for m in agent.messages if m["role"] == "tool" and "[summary_id:" in str(m["content"])]
    check(all(m["role"] != "user" or "[summary_id" not in str(m["content"]) for m in agent.messages),
          "no summary inserted as a user message (v1 restart cause)")

    print("\n[A3 v2.1] model obeys STOP via submit_patch")
    agent, fake, info, tr = run_arm("acm", "v2.1", {1: edit}, on_stop="tool")
    check(not tr["forced_submit"] and tr["submit_via"] == "submit_patch" and "x = 2" in info.get("submission", ""),
          "STOP answered with submit_patch")

    # ── harness rules and replay (Dec 16 2026) ──
    cat = lambda: resp(tool_calls=bash("cat a.py"))
    print("\n[rules] loop: repeats are not shown again, one nudge; control unchanged")
    script = {1: edit, **{i: cat() for i in range(2, 11)}, 11: resp(tool_calls=call("submit_patch", {}))}
    agent, fake, info, tr = run_arm("none", "v2.1", dict(script), rules="loop")
    obs = [str(m["content"]) for m in agent.messages if m["role"] == "tool"]
    check(sum("Same command and same output as step" in o for o in obs) >= 7, "repeated cat outputs replaced")
    check(any("repeated earlier commands" in str(m.get("content")) for m in agent.messages if m["role"] == "user"),
          "loop nudge injected")
    check(tr["rule_events"].get("loop_dedupe", 0) >= 7 and tr["rule_events"].get("loop_nudge") == 1, "rule_events logged")
    agent, fake, info, tr = run_arm("none", "v2.1", dict(script))
    obs = [str(m["content"]) for m in agent.messages if m["role"] == "tool"]
    check(not any("Same command" in o for o in obs) and tr["n_repeats"] >= 8 and not tr["rule_events"],
          "control: repeats counted, nothing changed")

    print("\n[rules] gate: first untested submit refused once, then accepted; tested submit passes")
    sub = lambda: resp(tool_calls=call("submit_patch", {}))
    agent, fake, info, tr = run_arm("none", "v2.1", {1: edit, 2: sub(), 3: sub()}, rules="gate")
    check(tr["rule_events"].get("gate") == 1 and tr["submit_via"] == "submit_patch" and "x = 2" in info.get("submission", ""),
          "gate fired once, second submit went through")
    check(any("Not submitted" in str(m["content"]) for m in agent.messages if m["role"] == "tool"), "gate text shown")
    agent, fake, info, tr = run_arm("none", "v2.1", {1: edit, 2: resp(tool_calls=bash("python -m pytest -q tests || true")),
                                                     3: sub()}, rules="gate")
    check(not tr["rule_events"].get("gate") and tr["submit_via"] == "submit_patch", "tested submit not gated")

    print("\n[rules] warn at 80% before the 95% STOP; trunc caps a huge output")
    agent, fake, info, tr = run_arm("none", "v2.1", {1: edit}, rules="warn")
    users = [str(m.get("content")) for m in agent.messages if m["role"] == "user"]
    iw = next((i for i, u in enumerate(users) if "80% of your context" in u), None)
    istop = next((i for i, u in enumerate(users) if "must now conclude" in u), None)
    check(iw is not None and (istop is None or iw < istop) and tr["rule_events"].get("warn") == 1, "warn once, before STOP")
    big = resp(tool_calls=bash("python3 -c \"print('z' * 15000)\""))
    agent, fake, info, tr = run_arm("none", "v2.1", {1: big, 2: sub()}, rules="trunc")
    o = next(str(m["content"]) for m in agent.messages if m["role"] == "tool")
    check("characters omitted by the harness" in o and len(o) < 11000 and tr["rule_events"].get("trunc") == 1,
          "huge output truncated")

    print("\n[replay] rebuild state from a source run, continue from turn k")
    src_script = {1: edit, 2: resp(tool_calls=bash("echo hello > notes.txt && cat notes.txt")), 3: cat(),
                  4: resp(tool_calls=bash("echo SHOULD_NOT_RUN > never.txt")), 5: sub()}
    sagent, _, sinfo, _ = run_arm("none", "v2.1", src_script)
    raw = Path(tempfile.mkdtemp()) / "raw_messages.json"
    raw.write_text(json.dumps({"instance_messages": sagent.raw_messages}, default=str))
    agent, fake, info, tr = run_arm("none", "v2.1", {1: sub()}, replay={"raw": str(raw), "step": 4},
                                    rules="loop")
    rp = tr["replay"] or {}
    repo = Path(agent.env.config.cwd)
    check((repo / "a.py").read_text().strip() == "x = 2" and (repo / "notes.txt").exists()
          and not (repo / "never.txt").exists(), "turns 1-3 re-executed, turn 4 not")
    check(rp.get("n_prefix_steps") == 3 and rp.get("n_diverged") == 0 and rp.get("same_task"), f"replay info {rp}")
    first = fake.agent_requests[0]["messages"]
    check(sum(m["role"] == "assistant" for m in first) == 3, "first continuation request carries the 3 source turns")
    check(len(fake.agent_requests) == 1 and "x = 2" in info.get("submission", ""), "continuation submits the rebuilt diff")
    check(tr["rule_from"] == 3 and len(agent.raw_messages) >= len(first), "rule_from = k-1; raw mirror has the prefix")

    print("\n[A4 v2.1 mask] old observations become placeholders; last 3 stay; raw keeps originals")
    agent, fake, info, tr = run_arm("mask", "v2.1", {1: edit}, step_limit=12, mask_window=3)
    def tool_contents(msgs):
        return [str(m["content"]) for m in msgs if m["role"] == "tool"]
    late = tool_contents(fake.agent_requests[-1]["messages"])
    n_ph = sum(c.startswith("Old environment output: (") for c in late)
    check(len(late) > 3 and n_ph == len(late) - 3, f"request {len(fake.agent_requests)}: {n_ph}/{len(late)} masked, last 3 verbatim")
    check(all(not c.startswith("Old environment output") for c in late[-3:]), "the 3 newest observations are intact")
    check(not any(str(m.get("content")).startswith("Old environment output") for m in agent.raw_messages),
          "raw_messages keeps every original observation")
    check(tr["n_masked"] == n_ph and tr["mask_window"] == 3, "n_masked and mask_window logged")
    check(fake.agent_requests[0]["tools"] == ["bash", "submit_patch"], "mask arm offered bash + submit_patch")
    sysmsg = fake.agent_requests[0]["messages"][0]["content"]
    check(f"Your context window is {CAP} tokens" in sysmsg and "manage_context" not in sysmsg,
          "mask prompt: window line only, like A1")
    check(not fake.mem_prompts, "no summarizer calls")
    check(info.get("exit_status") == "Submitted" and "x = 2" in info.get("submission", ""),
          f"run ends with the diff (via {tr['submit_via']})")

    print("\n[A4 mask edge cases] SWE-agent LastNObservations rendering")
    import types
    def masked(msgs, w):
        ag = types.SimpleNamespace(messages=msgs, mask_window=w, _n_masked=0)
        ma.MemoryAgent._mask_observations(ag)
        return msgs, ag._n_masked
    def obs(c):
        return {"role": "tool", "content": c, "tool_call_id": "x"}
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "task\nline2"}]
    m, n = masked(base + [obs("a\nb\n"), obs(""), obs([{"type": "text", "text": "p\nq\nr"}]),
                          {"role": "user", "content": "Tool call error: format"}, obs("keep1"), obs("keep2")], 2)
    check(m[2]["content"] == "Old environment output: (2 lines omitted)", "trailing newline: splitlines count (2, not 3)")
    check(m[3]["content"] == "Old environment output: (0 lines omitted)", "empty output: 0 lines")
    check(m[4]["content"] == "Old environment output: (3 lines omitted)", "list content: single text part counted")
    check(m[1]["content"] == "task\nline2" and m[5]["content"].startswith("Tool call error"),
          "task and format-error user messages never masked or counted")
    check(m[6]["content"] == "keep1" and m[7]["content"] == "keep2" and n == 3, "last 2 observations kept, 3 masked")
    m, n = masked(base + [obs(str(i)) for i in range(10)], 10)
    check(n == 0, "exactly M observations: none masked")
    m, n = masked(base + [obs(str(i)) for i in range(11)], 10)
    check(n == 1 and m[2]["content"].startswith("Old environment output") and m[3]["content"] == "1",
          "M+1 observations: only the oldest masked")
    two = base + [{"role": "assistant", "content": None}, obs("t1"), obs("t2")] + [obs(str(i)) for i in range(10)]
    m, n = masked(two, 10)
    check(n == 2, "two tool results of one turn count as two observations")
    _, n2 = masked(m, 10)
    check(n2 == 0, "idempotent: re-running masks nothing new")

    print("\n[chat template] Qwen3.5 renders a tool message whose calling turn was dropped")
    tok = agent._get_tokenizer()
    if tok is None:
        print("  skip (no local tokenizer)")
    else:
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
                {"role": "tool", "content": "[summary_id: 1] ...", "tool_call_id": "call_9"},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "call_10", "type": "function",
                                 "function": {"name": "bash", "arguments": {"command": "ls"}}}]},
                {"role": "tool", "content": "a.py", "tool_call_id": "call_10"}]
        try:
            txt = tok.apply_chat_template(msgs, tools=[ma.BASH_TOOL], tokenize=False, add_generation_prompt=True)
            check("<tool_response>\n[summary_id: 1]" in txt, "orphan summary renders as a tool_response")
        except Exception as e:
            check(False, f"chat template rejected the orphan tool message: {e}")
        n = agent._count_tokens([{"role": "system", "content": "s"}, {"role": "user", "content": "t"},
                                 {"role": "assistant", "content": None, "tool_calls": bash("ls -la")},
                                 {"role": "tool", "content": "a.py", "tool_call_id": "x"}])
        check(n > 30, f"local tokenizer counts a tool-call history ({n} tokens), no /tokenize fallback")

    test_testbed_env()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


class _CleanEnvBash:
    """Mirrors SingularityEnvironment.execute: `bash -c CMD` with only config.env (--cleanenv)."""

    def __init__(self, env):
        self.config = type("C", (), {"env": dict(env), "exec_args": ["--contain"]})()

    def execute(self, action, cwd="", timeout=None):
        r = subprocess.run(["bash", "-c", action["command"]], env=dict(self.config.env), text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        return {"output": r.stdout, "returncode": r.returncode}


def test_testbed_env():
    """WRONG_ENV fix (testbed_env.py): the real BASH_ENV mechanism of non-interactive bash,
    with `python` shims standing in for conda base and testbed."""
    import testbed_env as te
    print("\n== testbed env fix")
    for replay, fix, bad in ((True, True, True), (True, False, False), (False, True, False)):
        try:
            te.check_flags(replay, fix)
            check(not bad, f"check_flags(replay={replay}, fix={fix}) allowed")
        except SystemExit:
            check(bad, f"check_flags(replay={replay}, fix={fix}) refused")
    d = Path(tempfile.mkdtemp())
    for name, prefix in (("base", "/opt/miniconda3"), ("testbed", te.TESTBED_PREFIX)):
        (d / name).mkdir()
        (d / name / "python").write_text(f"#!/bin/sh\necho {prefix}\n")
        (d / name / "python").chmod(0o755)
    saved = te.ACTIVATE_FILE, te.ACTIVATE_LINE, dict(te.FALLBACK_ENV)
    te.ACTIVATE_FILE = str(d / "activate.sh")
    te.ACTIVATE_LINE = f"export PATH={d}/testbed:$PATH && export SWE_TESTBED_SOURCED=1"
    te.FALLBACK_ENV.update(PATH=f"{d}/testbed:/usr/bin:/bin")
    try:
        # the bug: BASH_ENV points at a .bashrc the container cannot see
        env = _CleanEnvBash({"PATH": f"{d}/base:/usr/bin:/bin", "BASH_ENV": str(d / "root/.bashrc")})
        p = te.probe(env)
        check(not p["ok"] and p["prefix"] == "/opt/miniconda3",
              f"bug reproduced: missing BASH_ENV file -> base Python ({p.get('prefix')})")
        try:
            te.canary(env, fixed=True)
            check(False, "canary should stop a fixed run that is still on base Python")
        except RuntimeError:
            check(True, "canary stops a fixed run that is still on base Python")
        check(not te.canary(env, fixed=False)["ok"], "canary only records (no raise) when the fix is off")
        # the fix
        te.activate_testbed(env)
        check(env.config.env["BASH_ENV"] == te.ACTIVATE_FILE and env.config.env["PATH"].startswith(f"{d}/testbed"),
              "BASH_ENV points at the activation file and PATH leads with testbed")
        check(Path(te.ACTIVATE_FILE).read_text().strip() == te.ACTIVATE_LINE, "activation file holds the activation line")
        p = te.canary(env, fixed=True)
        check(p["ok"] and p["py"] == f"{d}/testbed/python",
              f"after the fix every command runs testbed ({p.get('prefix')}, activation sourced={p.get('sourced')})")
        check(env.config.exec_args == ["--contain", "--no-mount", "/etc/localtime"],
              "the fix also stops the host's clock file from replacing the container's UTC")
        (d / "testbed" / "date").write_text("#!/bin/sh\necho -0800\n")
        (d / "testbed" / "date").chmod(0o755)
        try:
            te.canary(env, fixed=True)
            check(False, "canary should stop a fixed run whose UTC is off")
        except RuntimeError:
            check(True, "canary stops a fixed run whose UTC is 8 h off")
        (d / "testbed" / "date").unlink()
        env.config.env["BASH_ENV"] = str(d / "unreadable.sh")
        p = te.canary(env, fixed=True)
        check(p["ok"] and p["sourced"] == "0", "BASH_ENV skipped -> PATH fallback still gives testbed, and the probe says so")
        check(env.execute({"command": "python"})["output"].strip() == te.TESTBED_PREFIX,
              "a plain agent command (not the probe) also gets testbed")
    finally:
        te.ACTIVATE_FILE, te.ACTIVATE_LINE = saved[:2]
        te.FALLBACK_ENV.clear(); te.FALLBACK_ENV.update(saved[2])
    check("conda activate testbed" in te.ACTIVATE_LINE and not te.ACTIVATE_FILE.startswith(("/root", "~"))
          and te.FALLBACK_ENV["PATH"].startswith(te.TESTBED_PREFIX + "/bin"),
          "production activation mirrors SWE-bench's .bashrc line and lives outside HOME")


if __name__ == "__main__":
    main()
