#!/usr/bin/env python3
"""Tests for the harness fixes of Dec 22 2026 (NO_INTERNET, KEEP_TMP, SUBMIT_STAGED, SALVAGE_FORMAT,
SAVE_OUTPUT_CAP). No GPU and no container: a scripted fake model edits a real git repo, and each patch is applied
to a clean copy. Whether the network flag works on a machine is a separate check (scripts/check_isolation.py).
  python scripts/test_harness_fixes.py        # needs mini-swe-agent (agent-venv)
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ON = {"SUBMIT_STAGED": "1", "SALVAGE_FORMAT": "1", "SAVE_OUTPUT_CAP": "1000"}
BAD, SUB = "BAD", "SUBMIT"      # a reply with no tool call; the submit_patch tool
EDIT = "echo 'x = 2' > a.py"
SENT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def child():
    import litellm
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.exceptions import Submitted
    from minisweagent.models import get_model
    import memory_agent as ma
    script, d = json.loads(sys.argv[1]), tempfile.mkdtemp()
    repo, clean = f"{d}/repo", f"{d}/clean"
    sh = lambda c, cwd=None, **k: subprocess.run(["bash", "-c", c], cwd=cwd, text=True, capture_output=True, **k)
    os.mkdir(repo)
    r = sh("git init -q . && git config user.email t@t && git config user.name t && echo 'x = 1' > a.py && echo old > b.py"
           " && mkdir tests && echo 't = 1' > tests/test_a.py && git add -A && git commit -qm one && echo 'y = 1' > c.py"
           f" && git add -A && git commit -qm base && git clone -q . {clean}", repo)
    assert r.returncode == 0, r.stderr

    class Env(LocalEnvironment):           # what SingularityEnvironment does, with /testbed -> our repo
        def execute(self, action, cwd="", *, timeout=None):
            r = subprocess.run(["bash", "-c", action["command"].replace("/testbed", repo)], cwd=repo, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            lines = r.stdout.lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and r.returncode == 0:
                s = "".join(lines[1:])
                raise Submitted({"role": "exit", "content": s, "extra": {"exit_status": "Submitted", "submission": s}})
            return {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}

    n = [0]
    def fake(**kw):
        a = script[n[0]]; n[0] += 1
        msg = {"role": "assistant", "content": "hm", "reasoning_content": "thought"}
        if a != BAD:
            name, args = ("submit_patch", {}) if a == SUB else ("bash", {"command": a})
            msg["tool_calls"] = [{"id": f"c{n[0]}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(args)}}]
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": msg}], model="fake",
                                     usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    litellm.completion = fake
    cfg = get_config_from_spec("swebench.yaml")
    model = get_model(config={**cfg.get("model", {}), "model_name": "hosted_vllm/fake", "model_kwargs": {"max_tokens": 1000}})
    a = ma.MemoryAgent(model, Env(cwd=repo), memory_policy="none", harness="v2.1", context_cap=131072,
                       summarize_at=124518, **cfg.get("agent", {}))
    info = a.run("fix the bug")
    a.save(Path(d) / "t.traj.json", {"info": {}})
    t = json.loads((Path(d) / "memory_trace.json").read_text())
    raw = json.loads((Path(d) / "raw_messages.json").read_text())["instance_messages"]
    p = info.get("submission") or ""
    applies = sh("git apply --verbose -", clean, input=p) if p.strip() else None
    print(json.dumps({"status": info.get("exit_status"), "patch": p, "calls": n[0], "via": t["submit_via"], "trace": t,
                      "applies": applies.returncode == 0 if applies else None,
                      "saved": [len((m.get("extra") or {}).get("raw_output") or "") for m in raw if m.get("role") == "tool"],
                      "seen": [str(m.get("content")) for m in raw if m.get("role") == "tool"]}))


def go(script, **flags):
    env = {**{k: v for k, v in os.environ.items() if k not in ON}, **flags, "MSWEA_COST_TRACKING": "ignore_errors"}
    p = subprocess.run([sys.executable, __file__, json.dumps(script)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


class FakeContainer:
    """Follows the flags isolate() adds: an empty /tmp per command unless one is bound; a network unless blocked."""
    def __init__(self, bind=True, block=True, local=True):
        self.ok = bind, block, local
        self.config = type("C", (), {"env": {}, "exec_args": ["--contain"]})()

    def execute(self, action, **_):
        args, (bind, block, local) = self.config.exec_args, self.ok
        if "ISO routes" in action["command"]:
            off = args[-3:] == ["--net", "--network", "none"] and block
            return {"output": f"ISO routes={0 if off else 2} web={0 if off else 1} local={int(local)}\n", "returncode": 0}
        d = args[args.index("--bind") + 1].split(":")[0] if "--bind" in args and bind else tempfile.mkdtemp()
        r = subprocess.run(["bash", "-c", action["command"].replace("/tmp/", d + "/")], text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        return {"output": r.stdout, "returncode": r.returncode}


def main():
    import testbed_env as te
    res = []
    def check(ok, name):
        res.append(bool(ok)); print("PASS" if ok else "FAIL", name)
    def raises(env, *a):
        try:
            te.isolate(env, *a); return False
        except RuntimeError:
            return True
    # containers
    d = tempfile.mkdtemp(); e = FakeContainer(); before = e.config.exec_args; got = te.isolate(e, True, d)
    check(got["tmp_ok"] and got["net_ok"] and before == ["--contain"], f"isolation holds and shared defaults stay as they were: {got}")
    check(os.stat(d).st_mode & 0o777 == 0o700 and not os.listdir(d + "/tmp"), "the task's /tmp sits in a private folder and starts empty")
    check(raises(FakeContainer(bind=False), False, tempfile.mkdtemp()), "stops the task when /tmp is not kept")
    check(raises(FakeContainer(block=False), True, None), "stops the task when the internet is still open")
    check(raises(FakeContainer(local=False), True, None), "stops the task when localhost does not work")
    r = subprocess.run(["bash", "-c", te.ISOLATION_PROBE.replace("python -", f"'{sys.executable}' -")], capture_output=True, text=True)
    check("ISO routes=" in r.stdout and "local=1" in r.stdout, f"the network check itself runs: {r.stdout.strip()} {r.stderr[-200:]}")
    # submissions: what each script gives with the fixes off, then on
    new = "echo 'def f(): pass' > new.py"
    both = lambda s: (go(s), go(s, **ON))
    off, on = both([EDIT, SUB])
    check(off["patch"] == on["patch"] and on["applies"] and on["trace"]["staged_changed_patch"] is False, "ordinary edit: same patch on and off")
    off, on = both([EDIT, "git add -A", SUB])
    check(off["patch"] == "" and "x = 2" in on["patch"] and on["applies"], "staged edit: empty before, submitted now")
    check(on["trace"]["staged_changed_patch"] and on["trace"]["plain_diff_chars"] == 0, "the trace shows the fix acted")
    off, on = both([EDIT, new, "git add new.py", SUB])
    check("new.py" not in off["patch"] and "def f()" in on["patch"] and on["applies"], "added new file is submitted and applies")
    on = go([EDIT, new, SUB], **ON)
    check("new.py" not in on["patch"], "new file that was never added stays out, as the prompt says")
    on = go([EDIT, "git commit -qam fix", SUB], **ON)
    check("x = 2" in on["patch"] and on["applies"], "committed edit is submitted")
    on = go(["git checkout -q HEAD~1", EDIT, SUB], **ON)
    check("x = 2" in on["patch"] and "c.py" not in on["patch"], "moved to an older commit: only the model's own change")
    on = go([EDIT, "echo 't = 2' > tests/test_a.py", "git add -A", SUB], **ON)
    check("x = 2" in on["patch"] and "test_a" not in on["patch"], "test files stay out")
    on = go([EDIT, "printf 'a\\0b' > z.bin", "git add -A", SUB], **ON)
    check("z.bin" not in on["patch"] and "x = 2" in on["patch"] and on["applies"], "a staged binary file does not break the patch")
    on = go(["git rm -q b.py", SUB], **ON)
    check("deleted file" in on["patch"] and on["applies"], "a staged deletion is submitted")
    on = go([EDIT, "git add -A", SENT], **ON)
    check("x = 2" in on["patch"] and on["via"] == "sentinel", "the echo way of submitting is covered too")
    # three invalid replies in a row
    off, on = both([EDIT, BAD, BAD, BAD])
    check(off["status"] == "RepeatedFormatError" and off["patch"] == "", "three invalid replies: nothing submitted before")
    check("x = 2" in on["patch"] and on["applies"] and on["via"] == "format_error" and on["calls"] == 4, "now the current changes are submitted")
    on = go([EDIT, BAD, BAD, "ls", BAD, BAD, SUB], **ON)
    check(on["via"] == "submit_patch" and on["calls"] == 7, "two in a row, twice: the run goes on as before")
    # saved output
    off, on = both(["printf 'z%.0s' $(seq 5000)", EDIT, SUB])
    check(off["saved"][0] == 5000 and 1000 < on["saved"][0] < 1100 and on["trace"]["n_outputs_cut"] == 1, f"saved output is cut ({on['saved'][0]} characters)")
    check(off["seen"] == on["seen"], "the model sees exactly the same text either way")
    check(off["trace"]["harness_fixes"]["submit_staged"] is False and on["trace"]["harness_fixes"]["salvage_format"] is True, "the trace records the switches")
    print(f"\n{'ALL PASSED' if all(res) else str(res.count(False)) + ' FAILED'} ({len(res)} checks)")
    sys.exit(not all(res))


if __name__ == "__main__":
    child() if len(sys.argv) > 1 else main()
