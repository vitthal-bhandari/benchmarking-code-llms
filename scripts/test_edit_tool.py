#!/usr/bin/env python3
"""Tests for EDIT_TOOL and ANY_TOOL_RULE (report.md, Dec 23 2026). No GPU, no container: a scripted fake model edits a
real git repo through the agent.   python scripts/test_edit_tool.py     # needs mini-swe-agent (agent-venv)
"""
import glob, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FLAGS = ("EDIT_TOOL", "ANY_TOOL_RULE")
res = []


def check(ok, name):
    res.append(bool(ok)); print("PASS" if ok else "FAIL", name)


class Sh:
    def execute(self, action, **_):
        r = subprocess.run(["bash", "-c", action["command"]], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}


def tool_tests():
    from edit_tool import EditTool
    d = tempfile.mkdtemp(); f = d + "/a.py"; t = EditTool(Sh())
    put = lambda b, p=f: Path(p).write_bytes(b)
    get = lambda p=f: Path(p).read_bytes()
    run = lambda cmd, path=f, **k: t.run({"command": cmd, "path": path, **k})
    ok = lambda r: r["returncode"] == 0
    put(b"one\n\ttwo\nthree\nthree\n")
    r = run("view"); check(ok(r) and "     2\t\ttwo" in r["output"] and "1 to 4 of 4" in r["output"], "view numbers the lines and keeps tabs")
    r = run("view", view_range=[2, 3]); check(ok(r) and "one" not in r["output"] and "     3\tthree" in r["output"], "view of a range")
    check("     4\tthree" in run("view", view_range=[4, -1])["output"], "-1 means the end of the file")
    check(ok(run("view", view_range="[1, 2]")), "a range sent as text works")
    check(not ok(run("view", view_range=[9, 12])) and not ok(run("view", view_range=[3, 1])) and not ok(run("view", view_range=[1])), "bad ranges give an error")
    r = run("str_replace", old_str="three", new_str="x"); check(not ok(r) and "2 times" in r["output"] and "3, 4" in r["output"] and get().count(b"three") == 2, "text found twice: error with line numbers, file untouched")
    r = run("str_replace", old_str="  two", new_str="x"); check(not ok(r) and "not found" in r["output"], "text not found: error")
    check(not ok(run("str_replace", old_str="one", new_str="one")) and not ok(run("str_replace", old_str="", new_str="x")) and not ok(run("str_replace")), "no change, empty and missing text: errors")
    r = run("str_replace", old_str="\ttwo", new_str="\tTWO $HOME `x` 'q' \"z\" \\n"); check(ok(r) and b"\tTWO $HOME `x` 'q' \"z\" \\n\n" in get() and "TWO" in r["output"], "replace: tabs, quotes and shell characters arrive unchanged")
    r = run("insert", insert_line=0, new_str="# top"); check(ok(r) and get().startswith(b"# top\none\n"), "insert at the top")
    check(ok(run("undo_edit")) and get().startswith(b"one\n"), "undo removes the insert")
    check(ok(run("undo_edit")) and get() == b"one\n\ttwo\nthree\nthree\n", "a second undo restores the original file")
    check(not ok(run("undo_edit")), "nothing left to undo: error")
    run("str_replace", old_str="one", new_str="1"); put(get() + b"bash was here\n")
    r = run("undo_edit"); check(not ok(r) and b"bash was here" in get(), "undo refuses when a command changed the file since")
    put(b"a\nb"); check(ok(run("insert", insert_line=2, new_str="c")) and get() == b"a\nb\nc\n", "insert after a last line without a line break")
    check(not ok(run("insert", insert_line=9, new_str="c")) and not ok(run("insert", new_str="c")), "bad insert line: error")
    put(b"a\r\nb\r\nc\r\n"); check(ok(run("str_replace", old_str="a\nb", new_str="x\ny")) and get() == b"x\r\ny\r\nc\r\n", "Windows line endings are kept")
    put(b"caf\xe9\nq\n"); check(ok(run("str_replace", old_str="q", new_str="\u00fc")) and get() == b"caf\xe9\n\xc3\xbc\n", "bytes that are not UTF-8 are kept")
    json.dumps(run("view")["output"]).encode(); run("view")["output"].encode("utf-8"); check(True, "such a file can still be shown to the model")
    n = d + "/new/b.py"; check(ok(run("create", n, file_text="x = 1\n")) and get(n) == b"x = 1\n", "create makes the folder too")
    check(not ok(run("create", n, file_text="y")) and get(n) == b"x = 1\n", "create does not overwrite")
    check(ok(run("undo_edit", n)) and not os.path.exists(n), "undo of create removes the file")
    put(b"\0\1", d + "/z.bin"); check(not ok(run("view", d + "/z.bin")), "binary file: error")
    os.makedirs(d + "/p/q/r"); put(b"", d + "/p/q/deep.py"); put(b"", d + "/p/q/r/too_deep.py"); put(b"", d + "/.hidden")
    r = run("view", d); check(ok(r) and "/p/q/" in r["output"] and "deep.py" not in r["output"] and ".hidden" not in r["output"], "folder view: two levels, no hidden files")
    check("/testbed/a.py" in run("view", "a.py")["output"] and not ok(run("view", d + "/no.py")) and not ok(run("delete")) and not ok(t.run({})) and not ok(t.run("x")), "relative path, missing file, unknown command, no arguments: errors")
    os.chmod(f, 0o755); run("str_replace", old_str="q" if b"q" in get() else "\u00fc", new_str="w"); check(os.stat(f).st_mode & 0o777 == 0o755, "file permissions are kept")
    r = run("str_replace", old_str="w", new_str="y" * 200000); check(not ok(r) and "too long" in r["output"] and b"yyy" not in get(), "an edit too long for one command: clear error")
    put(b"import nothing\n", d + "/json.py"); old = os.getcwd(); os.chdir(d); r = run("view"); os.chdir(old); check(ok(r), "a json.py in the repo does not break the tool")
    class Slow:
        def execute(self, a, **_): return {"output": "", "returncode": -1, "exception_info": "timed out"}
    r = EditTool(Slow()).run({"command": "view", "path": f}); check(r["returncode"] == -1 and "timed out" in r["exception_info"], "a timeout is reported as a timeout")


def child():
    """One scripted episode through the agent. argv: arm, script (list of [tool, args])."""
    import litellm
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.exceptions import Submitted
    from minisweagent.models import get_model
    import memory_agent as ma
    d = tempfile.mkdtemp(); repo = d + "/repo"; os.mkdir(repo)
    subprocess.run(["bash", "-c", "git init -q . && git config user.email t@t && git config user.name t && echo 'x = 1' > a.py && git add -A && git commit -qm base"], cwd=repo, check=True)
    arm, script = sys.argv[1], json.loads(sys.argv[2].replace("REPO", repo))

    class Env(LocalEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            r = subprocess.run(["bash", "-c", action["command"].replace("/testbed", repo)], cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            lines = r.stdout.lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and r.returncode == 0:
                s = "".join(lines[1:])
                raise Submitted({"role": "exit", "content": s, "extra": {"exit_status": "Submitted", "submission": s}})
            return {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}

    n, sent = [0], {}
    def fake(**kw):
        if not kw.get("tools"):          # the summarizer
            msg = {"role": "assistant", "content": "<memory>" + "facts " * 20 + "</memory>", "reasoning_content": ""}
        else:
            sent["tools"] = [t["function"]["name"] for t in kw["tools"]]
            name, args = script[n[0]]; n[0] += 1
            msg = {"role": "assistant", "content": "hm", "reasoning_content": "thought", "tool_calls": [
                {"id": f"c{n[0]}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": msg}], model="fake",
                                     usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    litellm.completion = fake
    cfg = get_config_from_spec("swebench.yaml")
    model = get_model(config={**cfg.get("model", {}), "model_name": "hosted_vllm/fake", "model_kwargs": {"max_tokens": 1000}})
    a = ma.MemoryAgent(model, Env(cwd=repo), memory_policy=arm, harness="v2.1", context_cap=131072, summarize_at=124518, **cfg.get("agent", {}))
    info = a.run("fix the bug"); a.save(Path(d) / "t.traj.json", {"info": {}})
    raw = json.loads((Path(d) / "raw_messages.json").read_text())["instance_messages"]
    import re
    sys.modules.setdefault("datasets", type(sys)("datasets")); import analyze_v21 as A
    steps = [s["cmd"].replace(repo, "/testbed") for s in A.steps_of(raw)]
    print(json.dumps({"patch": info.get("submission") or "", "tools": sent["tools"], "trace": json.loads((Path(d) / "memory_trace.json").read_text()),
                      "seen": [str(m.get("content")) for m in raw if m.get("role") == "tool"], "steps": steps, "writes": [bool(A.WRITE.search(s)) for s in steps]}))


def go(arm, script, **flags):
    env = {**{k: v for k, v in os.environ.items() if k not in FLAGS}, **flags, "MSWEA_COST_TRACKING": "ignore_errors"}
    p = subprocess.run([sys.executable, __file__, arm, json.dumps(script)], env=env, capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"error": p.stderr[-1500:]}


def agent_tests():
    ON = {"EDIT_TOOL": "1", "ANY_TOOL_RULE": "1"}
    F, SUB = "REPO/a.py", ["submit_patch", {}]
    E = lambda **k: ["str_replace_editor", {"path": F, **k}]
    script = [E(command="view"), E(command="str_replace", old_str="x = 1", new_str="x = 2"), ["bash", {"command": "cat a.py"}], SUB]
    for arm, extra in (("none", []), ("acm", ["manage_context", "query_memory"])):
        r = go(arm, script, **ON)
        if "error" in r: check(False, arm + ": " + r["error"]); continue
        check(r["tools"] == ["bash", *extra, "str_replace_editor", "submit_patch"], f"{arm}: the model gets {r['tools']}")
        check("+x = 2" in r["patch"] and "x = 2" in r["seen"][2], f"{arm}: the edit is in the file and in the submitted patch")
        check(r["trace"]["edit_tool"] and r["trace"]["any_tool_rule"] and r["trace"]["edit_ops"] == {"view ok": 1, "str_replace ok": 1}
              and r["trace"]["tool_calls"].get("str_replace_editor") == 2, f"{arm}: the trace counts the editor calls")
        check(r["writes"][:2] == [False, True] and len(set(r["steps"][:2])) == 2, f"{arm}: the failure coder sees one view and one edit")
    off = go("acm", [["bash", {"command": "sed -i.bak s/1/2/ a.py"}], SUB])
    check(off.get("tools") == ["bash", "manage_context", "query_memory", "submit_patch"] and "+x = 2" in off["patch"], "switches off: same tools as every run so far")
    r = go("acm", [["bash", {"command": "ls"}], ["manage_context", {}], ["bash", {"command": "ls"}], SUB], ANY_TOOL_RULE="1")
    check("error" not in r and len(r["trace"]["edits"]) == 1 and "[summary_id: 1]" in " ".join(r["seen"]), "a reply with only manage_context is accepted and compresses" + r.get("error", ""))
    check("needs ANY_TOOL_RULE" in go("none", [SUB], EDIT_TOOL="1").get("error", ""), "EDIT_TOOL without ANY_TOOL_RULE stops at once")


def prompt_tests():
    from memory_agent import patch_instance_template_v21, patch_tool_rule
    from minisweagent.config import get_config_from_spec
    c = get_config_from_spec("swebench.yaml"); src = "the installed mini-swe-agent"
    it, fe = c.get("agent", {}).get("instance_template"), c.get("model", {}).get("format_error_template")
    if it: it = patch_instance_template_v21(it)
    else:    # local stand-in without prompts: use the prompt saved in a finished run
        fs = sorted(glob.glob(str(HERE.parent / "runs/*-hf_acm_s1_tillicum_676150/*/*.traj.json"))); src = "a finished run"
        c = json.load(open(fs[0]))["info"]["config"]; it, fe = c["agent"]["instance_template"], c["model"]["format_error_template"]
    a, b = patch_tool_rule(it, fe)
    low = (a + b).lower()
    check("AT LEAST ONE tool call" in a and "at least one bash tool call" not in low and "exactly one bash" not in low and "'bash' tool at least once" not in low, f"no rule asks for bash by name any more (prompt from {src})")
    changed = [x for x, y in zip(it.splitlines() + fe.splitlines(), a.splitlines() + b.splitlines()) if x != y]
    check(len(changed) == 5 and len(it.splitlines()) == len(a.splitlines()), f"exactly {len(changed)} lines change")
    try: patch_tool_rule(a, b); check(False, "stops if the wording is different")
    except ValueError: check(True, "stops if the wording is different")


if __name__ == "__main__":
    if len(sys.argv) > 1: child()
    else:
        tool_tests(); agent_tests(); prompt_tests()
        print(f"\n{'ALL PASSED' if all(res) else str(res.count(False)) + ' FAILED'} ({len(res)} checks)")
        sys.exit(not all(res))
