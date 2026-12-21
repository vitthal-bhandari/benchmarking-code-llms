#!/usr/bin/env python3
"""Why does the agent repeat itself word for word? Replay the moment a loop starts and resample it.

In job 662057 almost every loop is an exact copy: the same reasoning, text and command, hundreds of times in a
row, and nearly every loop runs to the end of the task. Our runs send `seed: 1` with every request, so vLLM
draws every step's tokens from the same random numbers. When two steps see nearly the same context, the same
random numbers can pick the same tokens again. This test asks whether that fixed seed is what locks a loop in.

For each looping ReAct task it cuts the saved conversation at two points:
  first : just before the first repeat (the model has done the step once, and in the run it then copied it)
  deep  : 10 repeats into the loop
and asks the model again under several sampling conditions:
  seed1      seed 1, as in the run (4 samples: should all copy, since seeded sampling is repeatable)
  noseed     no seed, fresh random numbers (16 samples)
  noseed_pp  no seed, presence_penalty 1.5 (8 samples), a sampling-side cure to compare against
Everything else matches the run: temperature 0.6, top_p 0.95, top_k 20, min_p 0, max_tokens 8192, the
bash and submit_patch tools, and past reasoning passed back as `reasoning`.

  loop_replay.py make runs/qwen35-9b-128k-v2.1env-pc-rs_none_s1_tillicum_662057   # writes configs/loop_replay.json.gz
  loop_replay.py run --url http://127.0.0.1:8100 --model Qwen/Qwen3.5-9B --out results/loop_replay/x
  loop_replay.py report results/loop_replay/x/samples.json

Standard library only. On Tillicum: sbatch --export=ALL,LOOP_REPLAY=1,... scripts/serve_and_run_swebench.slurm
"""
import argparse, concurrent.futures as cf, glob, gzip, json, os, urllib.request

FIXTURE = "configs/loop_replay.json.gz"
MIN_LOOP, DEEP, MAX_TASKS = 20, 10, 12
CONDITIONS = {"seed1": (4, {"seed": 1}), "noseed": (16, {}), "noseed_pp": (8, {"presence_penalty": 1.5})}
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "max_tokens": 8192}
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Execute a bash command",
             "parameters": {"type": "object", "required": ["command"], "properties": {
                 "command": {"type": "string", "description": "The bash command to execute"}}}}}
SUBMIT_PATCH_TOOL = {"type": "function", "function": {"name": "submit_patch", "description": (
    "Submit your fix. Takes no arguments. The harness runs `git diff` in /testbed and "
    "submits every change you made to tracked source files (changes to test files are "
    "left out). Call it once, when you are done: you cannot continue working after it."),
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def tools():
    """The run's tools. Prefer the real definitions when the agent code can be imported (Tillicum)."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
        from memory_agent import BASH_TOOL as b, SUBMIT_PATCH_TOOL as s
        return [b, s], "imported from memory_agent"
    except Exception as e:   # noqa: BLE001
        return [BASH_TOOL, SUBMIT_PATCH_TOOL], f"built-in copy ({type(e).__name__})"


def cmd_of(msg):
    tc = (msg.get("tool_calls") or [{}])[0].get("function", {})
    return f'{tc.get("name")}:{tc.get("arguments", "")}'


def make(runs):
    convs = []
    for run in runs:
        for f in sorted(glob.glob(f"{run}/*/*.traj.json")):
            ms = json.load(open(f))["messages"]
            calls = [i for i, m in enumerate(ms) if m["role"] == "assistant" and m.get("tool_calls")]
            j = 0
            while j < len(calls):
                k = j
                while k + 1 < len(calls) and cmd_of(ms[calls[k + 1]]) == cmd_of(ms[calls[j]]):
                    k += 1
                if k - j + 1 >= MIN_LOOP + DEEP:
                    break
                j = k + 1
            else:
                continue
            first, deep = calls[j + 1], calls[j + 1 + DEEP]
            keep = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content")
            msgs = [{a: m[a] for a in keep if a in m} for m in ms[:deep]]
            t = ms[calls[j]]
            convs.append({"id": f.split("/")[-2], "run": os.path.basename(run.rstrip("/")), "loop_start": j,
                          "loop_len": k - j + 1, "cuts": {"first": first, "deep": deep}, "messages": msgs,
                          "target": {"cmd": cmd_of(t), "reasoning": (t.get("reasoning_content") or "").strip(),
                                     "content": (t.get("content") or "").strip()}})
            if len(convs) >= MAX_TASKS:
                break
    with gzip.open(FIXTURE, "wt") as fh:
        json.dump(convs, fh)
    print(f"{len(convs)} looping tasks -> {FIXTURE} ({os.path.getsize(FIXTURE) / 1e6:.2f} MB)")
    for c in convs:
        print(f"  {c['id']}: loop of {c['loop_len']} from step {c['loop_start']}")


def outgoing(msgs):
    """As the run sent them with PASS_REASONING=1: vLLM reads past reasoning from `reasoning`."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "assistant" and (m.get("reasoning_content") or "").strip():
            m["reasoning"] = m["reasoning_content"]
        out.append(m)
    return out


def ask(url, model, tl, conv, cut, cond, extra):
    body = {"model": model, "messages": outgoing(conv["messages"][:conv["cuts"][cut]]), "tools": tl,
            **SAMPLING, **extra}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=3600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    reasoning = (m.get("reasoning") or m.get("reasoning_content") or "").strip()
    got = {"cmd": cmd_of(m), "reasoning": reasoning, "content": (m.get("content") or "").strip()}
    t = conv["target"]
    return {"id": conv["id"], "cut": cut, "cond": cond, "same_cmd": got["cmd"] == t["cmd"],
            "exact": got == t, "same_reasoning": reasoning == t["reasoning"],
            "completion_tokens": d.get("usage", {}).get("completion_tokens"), "got": got}


def run(url, model, out):
    with gzip.open(FIXTURE, "rt") as fh:
        convs = json.load(fh)
    tl, where = tools()
    print(f"tools: {where}; {len(convs)} tasks")
    jobs = [(c, cut, cond, extra) for c in convs for cut in ("first", "deep")
            for cond, (n, extra) in CONDITIONS.items() for _ in range(n)]
    res = []
    with cf.ThreadPoolExecutor(16) as ex:
        futs = [ex.submit(ask, url, model, tl, *j) for j in jobs]
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                res.append(f.result())
            except Exception as e:   # noqa: BLE001
                res.append({"error": repr(e)[:300]})
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/samples.json", "w"))
    report(f"{out}/samples.json")


def report(path):
    res = json.load(open(path))
    bad = [r for r in res if "error" in r]
    res = [r for r in res if "error" not in r]
    lines = [f"{len(res)} samples, {len(bad)} errors" + (f" (first: {bad[0]['error']})" if bad else "")]
    lines.append("share of samples that copy the looped step (exact = same reasoning, text and command)")
    for cut in ("first", "deep"):
        for cond in CONDITIONS:
            rs = [r for r in res if r["cut"] == cut and r["cond"] == cond]
            if rs:
                lines.append(f"  {cut:5s} {cond:9s} n={len(rs):3d}  exact {sum(r['exact'] for r in rs) / len(rs):5.0%}"
                             f"  same command {sum(r['same_cmd'] for r in rs) / len(rs):5.0%}")
    lines.append("per task, exact copies at the first repeat (seed1 / noseed / noseed_pp)")
    for tid in sorted({r["id"] for r in res}):
        cells = []
        for cond in CONDITIONS:
            rs = [r for r in res if r["id"] == tid and r["cut"] == "first" and r["cond"] == cond]
            cells.append(f"{sum(r['exact'] for r in rs)}/{len(rs)}")
        lines.append(f"  {tid:32s} " + "  ".join(cells))
    text = "\n".join(lines)
    print(text)
    open(os.path.join(os.path.dirname(path), "summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("make").add_argument("runs", nargs="+")
    r = sp.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    sp.add_parser("report").add_argument("path")
    a = ap.parse_args()
    {"make": lambda: make(a.runs), "run": lambda: run(a.url, a.model, a.out), "report": lambda: report(a.path)}[a.cmd]()
