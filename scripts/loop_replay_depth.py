#!/usr/bin/env python3
"""When does a loop become permanent, and can the harness break it? Follow-up to loop_replay.py.

Takes 12 ReAct and 12 ACM loops from job 662057, spread over repos. For each it cuts the saved conversation
after the looped step has run d times in a row (d = 1, 2, 3, 5, 10) and asks the model for the next step.
Sampling is the run's, with no seed, so every sample gets fresh random numbers.

  plain      the history as it was
  note       a warning added to the end of the last command output
  note_user  the same warning sent as a user message, as our existing `loop` rule does. Qwen's template hides
             all reasoning before the newest user message, so this also blanks the model's past thinking
  pointer    from the second copy on, the output is replaced by "same as step j" (the `loop` rule's other half)
  seed1      seed 1 at d = 1: a check that the replay matches the run (should copy nearly every time)

Removing the duplicate steps needs no test of its own: the history is then the d = 1 history. Likewise
"remove duplicates and warn" is `note` at d = 1.

What is counted, as a share of samples:
  exact      same reasoning, text and command as the newest copy in the history
  same cmd   same command
  same rsn   same reasoning as the newest copy, whatever the command. High with a low `same cmd` is a near loop
  as run     (seed1 only) exactly the step the real run took next. This is the check on the replay itself
             (until Dec 21 `exact` compared with the first copy, whose reasoning can differ from later copies)
  new cmd    a command that appears nowhere earlier in the conversation

  loop_replay_depth.py make runs/<react run> runs/<acm run>     # writes configs/loop_replay_depth.json.gz
  loop_replay_depth.py run --url http://127.0.0.1:8100 --model Qwen/Qwen3.5-9B --out results/loop_replay/x
  loop_replay_depth.py report results/loop_replay/x/samples.json
On Tillicum: sbatch scripts/loop_replay.sh depth
"""
import argparse, collections, concurrent.futures as cf, glob, gzip, json, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_replay import SAMPLING, cmd_of, outgoing

FIXTURE = "configs/loop_replay_depth.json.gz"
DEPTHS, PER_ARM, N = (1, 2, 3, 5, 10), 12, 10
PLAN = [("seed1", 1, 2)] + [("plain", d, N) for d in DEPTHS] + [("note", d, N) for d in DEPTHS] \
    + [("note_user", d, N) for d in (2, 5, 10)] + [("pointer", d, N) for d in (2, 5, 10)]
NOTE = ("[Harness note: you have run this exact command {d} time{s} in a row and its output did not change. Running it "
        "again will give the same result. Take a different next step: edit the source file you have found, run a "
        "test, or call `submit_patch` if the fix is done.]")
POINTER = "[Same command and same output as step {j}. The output is not shown again: you have already seen it.]"
RESERVE, MARKER_TOKENS = 8192, 13   # ACM's marker shows prompt size + output reserve, counted before the marker


def make(runs):
    convs = []
    for run in runs:
        arm = "acm" if "_acm_" in run else "none"
        found = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{run}/*/*.traj.json")):
            ms = json.load(open(f))["messages"]
            calls = [i for i, m in enumerate(ms) if m["role"] == "assistant" and m.get("tool_calls")]
            j = 0
            while j < len(calls):
                k = j
                while k + 1 < len(calls) and cmd_of(ms[calls[k + 1]]) == cmd_of(ms[calls[j]]):
                    k += 1
                if k - j > max(DEPTHS):
                    break
                j = k + 1
            else:
                continue
            idx = calls[j:j + max(DEPTHS) + 1]
            # the clean case only: one call per step, one output per call, nothing else in between
            if any(b - a != 2 for a, b in zip(idx, idx[1:])) or any(len(ms[i]["tool_calls"]) != 1 for i in idx):
                continue
            keep = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content")
            marker = {}
            if arm == "acm":
                for d in DEPTHS:
                    u = ((ms[idx[d]].get("extra") or {}).get("response") or {}).get("usage") or {}
                    marker[str(d)] = u["prompt_tokens"] - MARKER_TOKENS + RESERVE
            t = ms[idx[0]]
            tid = f.split("/")[-2]
            found[tid.split("__")[0]].append({
                "id": tid, "arm": arm, "loop_start": j, "loop_len": k - j + 1,
                "cuts": {str(d): idx[d] for d in DEPTHS}, "marker": marker,
                "messages": [{a: m[a] for a in keep if a in m} for m in ms[:idx[-1]]],
                "target": {"cmd": cmd_of(t), "reasoning": (t.get("reasoning_content") or "").strip(),
                           "content": (t.get("content") or "").strip()}})
        picked = []   # one per repo in turn, so Django does not fill the sample
        while len(picked) < PER_ARM and any(found.values()):
            for repo in sorted(found):
                if found[repo] and len(picked) < PER_ARM:
                    picked.append(found[repo].pop(0))
        convs += picked
    with gzip.open(FIXTURE, "wt") as fh:
        json.dump(convs, fh)
    print(f"{len(convs)} loops -> {FIXTURE} ({os.path.getsize(FIXTURE) / 1e6:.2f} MB)")
    for c in convs:
        print(f"  {c['arm']:4s} {c['id']}: loop of {c['loop_len']} from step {c['loop_start']}")


def build(conv, cond, d):
    """The messages the model would get: d copies of the looped step, then the condition's change."""
    cut = conv["cuts"][str(d)]
    ms = [dict(m) for m in conv["messages"][:cut]]
    assert ms[-1]["role"] == "tool", conv["id"]
    if cond == "pointer":
        for i in range(1, d):   # copies 2..d
            ms[conv["cuts"]["1"] + 2 * i - 1]["content"] = POINTER.format(j=conv["loop_start"] + 1)
    note = NOTE.format(d=d, s="" if d == 1 else "s")
    if cond == "note":
        ms[-1]["content"] += "\n" + note
    if conv["arm"] == "acm":    # memory_agent adds this to the newest tool result, on the way out only
        ms[-1]["content"] += f"\n\n[CURRENT CONTEXT TOKEN: {conv['marker'][str(d)]}]"
    if cond == "note_user":
        ms.append({"role": "user", "content": note})
    return outgoing(ms)


def ask(url, model, tl, conv, cond, d):
    body = {"model": model, "messages": build(conv, cond, d), "tools": tl[conv["arm"]], **SAMPLING}
    if cond == "seed1":
        body["seed"] = 1
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=3600) as r:
        r = json.load(r)
    m = r["choices"][0]["message"]
    got = {"cmd": cmd_of(m), "reasoning": (m.get("reasoning") or m.get("reasoning_content") or "").strip(),
           "content": (m.get("content") or "").strip()}
    t = conv["target"]
    seen = {cmd_of(x) for x in conv["messages"][:conv["cuts"][str(d)]] if x.get("tool_calls")}
    return {"id": conv["id"], "arm": conv["arm"], "cond": cond, "d": d, "exact": got == t,
            "same_cmd": got["cmd"] == t["cmd"], "same_rsn": got["reasoning"] == t["reasoning"],
            "new_cmd": bool(m.get("tool_calls")) and got["cmd"] not in seen, "no_call": not m.get("tool_calls"),
            "tokens": (r.get("usage") or {}).get("completion_tokens"), "got": got}


def run(url, model, out):
    from memory_agent import BASH_TOOL, MEM_TOOLS_V2, SUBMIT_PATCH_TOOL   # the run's real tools, or stop
    tl = {"none": [BASH_TOOL, SUBMIT_PATCH_TOOL], "acm": [BASH_TOOL, *MEM_TOOLS_V2, SUBMIT_PATCH_TOOL]}
    with gzip.open(FIXTURE, "rt") as fh:
        convs = json.load(fh)
    jobs = [(c, cond, d) for c in convs for cond, d, n in PLAN for _ in range(n)]
    print(f"{len(convs)} loops, {len(jobs)} samples", flush=True)
    res = []
    with cf.ThreadPoolExecutor(32) as ex:
        for i, f in enumerate(cf.as_completed([ex.submit(ask, url, model, tl, *j) for j in jobs]), 1):
            try:
                res.append(f.result())
            except Exception as e:   # noqa: BLE001
                res.append({"error": repr(e)[:300]})
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/samples.json", "w"))
    report(f"{out}/samples.json")


def turn(m):
    return {"cmd": cmd_of(m), "reasoning": (m.get("reasoning_content") or "").strip(), "content": (m.get("content") or "").strip()}


def report(path):
    res = json.load(open(path))
    with gzip.open(FIXTURE, "rt") as fh:
        convs = {(c["arm"], c["id"]): c for c in json.load(fh)}
    for r in res:
        if "error" not in r:
            c = convs[(r["arm"], r["id"])]
            last = turn(c["messages"][c["cuts"][str(r["d"])] - 2])      # the newest copy the model saw
            r["exact"], r["same_rsn"] = r["got"] == last, r["got"]["reasoning"] == last["reasoning"]
            r["as_run"] = r["cond"] == "seed1" and r["got"] == turn(c["messages"][c["cuts"]["1"]])
    bad = [r for r in res if "error" in r]
    res = [r for r in res if "error" not in r]
    lines = [f"{len(res)} samples, {len(bad)} errors" + (f" (first: {bad[0]['error']})" if bad else "")]
    for arm in ("none", "acm"):
        lines.append(f"\n{arm}: next step after d copies of the looped step")
        lines.append(f"  {'':9s}  d     n   exact  same cmd  same rsn  new cmd   loops that always copied")
        for cond in ("seed1", "plain", "note", "note_user", "pointer"):
            for d in DEPTHS:
                rs = [r for r in res if (r["arm"], r["cond"], r["d"]) == (arm, cond, d)]
                if not rs:
                    continue
                by = collections.defaultdict(list)
                for r in rs:
                    by[r["id"]].append(r["same_cmd"])
                share = lambda k: f"{sum(r[k] for r in rs) / len(rs):.0%}"
                lines.append(f"  {cond:9s} {d:2d}  {len(rs):4d}  {share('exact'):>5s}  {share('same_cmd'):>8s}  "
                             f"{share('same_rsn'):>8s}  {share('new_cmd'):>7s}   {sum(all(v) for v in by.values())}/{len(by)}"
                             + (f"   as run {share('as_run')}" if cond == "seed1" else ""))
    text = "\n".join(lines)
    print(text)
    open(os.path.join(os.path.dirname(path), "summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("make").add_argument("runs", nargs="+")
    r = sp.add_parser("run")
    for a in ("--url", "--model", "--out"):
        r.add_argument(a, required=True)
    sp.add_parser("report").add_argument("path")
    a = ap.parse_args()
    {"make": lambda: make(a.runs), "run": lambda: run(a.url, a.model, a.out), "report": lambda: report(a.path)}[a.cmd]()
