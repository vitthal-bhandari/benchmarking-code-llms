#!/usr/bin/env python3
"""Do all four arms work with every switch of scripts/run_64k.sh on? No GPU, no container: a scripted fake model works in
a real git repo with a small context limit, and the fake server rejects prompts that are too long, as vLLM does.
  python scripts/test_64k.py        # needs mini-swe-agent (agent-venv)
"""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ON = {k: "1" for k in ("PASS_REASONING", "SEED_PER_STEP", "SUBMIT_STAGED", "SALVAGE_FORMAT", "SALVAGE_CONTEXT", "ANY_TOOL_RULE", "EDIT_TOOL")}
CAP, OUT = 16000, 1000          # context limit and reply limit; stop or summarize at 95% including the reply
AT = int(0.95 * CAP)


def child():
    import litellm
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.exceptions import Submitted
    from minisweagent.models import get_model
    import memory_agent as ma
    arm, mode = sys.argv[1:3]
    d = tempfile.mkdtemp(); repo = d + "/repo"; os.mkdir(repo)
    subprocess.run(["bash", "-c", "git init -q . && git config user.email t@t && git config user.name t && echo 'x = 1' > a.py && git add -A && git commit -qm base"], cwd=repo, check=True)

    class Env(LocalEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            r = subprocess.run(["bash", "-c", action["command"].replace("/testbed", repo)], cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            lines = r.stdout.lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and r.returncode == 0:
                s = "".join(lines[1:])
                raise Submitted({"role": "exit", "content": s, "extra": {"exit_status": "Submitted", "submission": s}})
            return {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}

    log, n, holder = [], [0], {}
    def fake(**kw):
        ms, agent = kw["messages"], holder["a"]
        if not kw.get("tools"):
            k = sum(not x["agent"] for x in log)
            log.append({"agent": False, "seed": kw.get("seed"), "text": ms[0]["content"]})
            text = "no block here" if mode == "badsummary" and k == 0 else "<memory>" + "the bug is in a.py line 1. " * 5 + "</memory>"
            msg = {"role": "assistant", "content": text}
        else:
            count = agent._count_tokens(agent.messages)
            if count > CAP - OUT:
                raise litellm.exceptions.ContextWindowExceededError(message="too long", model="fake", llm_provider="hosted_vllm")
            n[0] += 1; i = n[0]
            log.append({"agent": True, "seed": kw.get("seed"), "count": count,
                        "msgs": [[m.get("role"), str(m.get("content"))[:300], bool(m.get("reasoning"))] for m in ms]})
            if i == 1: name, args = "str_replace_editor", {"command": "str_replace", "path": repo + "/a.py", "old_str": "x = 1", "new_str": "x = 2"}
            elif i >= 30: name, args = "submit_patch", {}
            elif i == 2: name, args = "str_replace_editor", {"command": "view", "path": repo + "/a.py"}
            else: name, args = "bash", {"command": f"echo step {i}; printf 'word{i} %.0s' $(seq 450)"}
            text = "long " * 14000 if mode == "jump" and i == 8 else "hm"
            msg = {"role": "assistant", "content": text, "reasoning_content": f"thought {i}", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": msg}], model="fake",
                                     usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    litellm.completion = fake
    cfg = get_config_from_spec("swebench.yaml")
    model = get_model(config={**cfg.get("model", {}), "model_name": "hosted_vllm/fake", "model_kwargs": {"max_tokens": OUT, "seed": 1}})
    a = holder["a"] = ma.MemoryAgent(model, Env(cwd=repo), memory_policy=arm, harness="v2.1", context_cap=CAP, summarize_at=AT,
                                     keep_last_k=3, mask_window=10, **cfg.get("agent", {}))
    try:
        info = a.run("fix the bug")
    except Exception as e:  # noqa: BLE001   (what run_memory_swebench.py does)
        info = {"exit_status": type(e).__name__}
    a.save(Path(d) / "t.traj.json", {"info": {}})
    print(json.dumps({"status": info.get("exit_status"), "patch": info.get("submission") or "", "log": log,
                      "trace": json.loads((Path(d) / "memory_trace.json").read_text())}))


def go(arm, mode="plain", **flags):
    env = {**{k: v for k, v in os.environ.items() if k not in ON}, **ON, **flags, "MSWEA_COST_TRACKING": "ignore_errors"}
    p = subprocess.run([sys.executable, __file__, arm, mode], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    res = []
    def check(ok, name):
        res.append(bool(ok)); print("PASS" if ok else "FAIL", name)
    fixed = lambda r: r["status"] == "Submitted" and "+x = 2" in r["patch"]
    for arm in ("none", "acm"):
        r = go(arm); t = r["trace"]
        check(t["stop_prompted"] and t["n_edits"] == 0 and fixed(r) and t["submit_via"] == "stop_forced", f"{arm}: told to stop near the limit, patch submitted (step {t['n_steps']})")
    r = go("summarize"); t = r["trace"]; asks = [x for x in r["log"] if x["agent"]]; sums = [x for x in r["log"] if not x["agent"]]
    check(t["n_edits"] >= 1 and not t["stop_prompted"] and fixed(r) and t["submit_via"] == "submit_patch", f"summarize: {t['n_edits']} summaries, reaches its own submission (step {t['n_steps']})")
    check(max(x["count"] for x in asks) < AT - OUT and all(e["tokens_after"] < e["tokens_before"] / 2 for e in t["edits"]), "summarize: every prompt stays under the trigger and each summary frees over half")
    after = next(x for x in asks if any("[summary_id: 1]" in m[1] for m in x["msgs"]))["msgs"]
    check([m[0] for m in after[:3]] == ["system", "user", "user"] and sum(m[0] == "assistant" for m in after) == 3 and all(m[2] for m in after if m[0] == "assistant"), "summarize: task, summary, then the last 3 turns with their reasoning")
    check("str_replace_editor" in sums[0]["text"] and "thought 1" in sums[0]["text"] and "word3" in sums[0]["text"], "summarize: the summarizer reads edits, reasoning and outputs")
    seeds = [x["seed"] for x in r["log"]]; check(len(set(seeds)) == len(seeds) and None not in seeds, f"summarize: {len(seeds)} model calls, {len(set(seeds))} different seeds")
    r = go("summarize", "badsummary"); s = [x["seed"] for x in r["log"] if not x["agent"]]
    check(s[0] != s[1] and r["trace"]["summary_parse_fail"] == 0 and fixed(r), "summarize: an unusable summary is retried with another seed")
    r = go("mask"); t = r["trace"]; asks = [x["msgs"] for x in r["log"] if x["agent"]]
    hid = lambda m: "Old environment output" in m[1]
    live = [sum(m[0] == "tool" and not hid(m) for m in x) for x in asks]; k = max(range(len(live)), key=lambda i: len(asks[i]))
    check(max(live) == 10 and t["n_masked"] == len([m for m in asks[k] if hid(m)]) > 0, f"mask: never more than 10 full outputs, {t['n_masked']} hidden")
    tools = [m for m in asks[k] if m[0] == "tool"]; check(hid(tools[0]) and hid(tools[1]) and not hid(tools[-1]), "mask: old editor outputs are hidden too, the newest output is not")
    check(all(m[2] for m in asks[k] if m[0] == "assistant") and fixed(r), "mask: earlier reasoning stays, patch submitted")
    for arm in ("none", "summarize", "acm", "mask"):
        off, on = go(arm, "jump", SALVAGE_CONTEXT="0"), go(arm, "jump")
        check(off["status"] == "ContextWindowExceededError" and not off["patch"] and fixed(on) and on["trace"]["submit_via"] == "context_limit", f"{arm}: a jump past the limit lost the patch before, submits it now")
    check(on["trace"]["harness_fixes"]["salvage_context"] is True, "the trace records the switch")
    print(f"\n{'ALL PASSED' if all(res) else str(res.count(False)) + ' FAILED'} ({len(res)} checks)")
    sys.exit(not all(res))


if __name__ == "__main__":
    child() if len(sys.argv) > 1 else main()
