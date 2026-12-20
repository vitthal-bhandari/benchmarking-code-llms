#!/usr/bin/env python3
"""Does vLLM prefix caching make our 128k runs faster without changing the model's replies?

Replays 12 consecutive steps of 8 saved conversations, 8 at a time, like a real run. Half get the
"[CURRENT CONTEXT TOKEN: N]" line that the ACM arm adds to the newest tool result. Standard library only.

  cache_bench.py make  runs/qwen35-9b-128k_none_353105        # writes configs/cache_bench.json.gz (done once)
  cache_bench.py run   --url http://127.0.0.1:8100 --model Qwen/Qwen3.5-9B --passes 2 --out off.json
  cache_bench.py compare off.json on.json

Replies are greedy. Two passes without caching show how much replies differ anyway, which is the yardstick
for the difference that caching makes.
"""
import argparse, concurrent.futures as cf, glob, gzip, json, math, os, statistics as st, time, urllib.request

FIXTURE = "configs/cache_bench.json.gz"
STEPS = 12
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Execute a bash command",
          "parameters": {"type": "object", "required": ["command"], "properties": {
              "command": {"type": "string", "description": "The bash command to execute"}}}}}]


def make(run):
    got = {40000: [], 75000: []}
    for f in sorted(glob.glob(f"{run}/*/*.traj.json")):
        ms = json.load(open(f))["messages"]
        calls = [i for i, m in enumerate(ms) if m["role"] == "assistant"]
        pt = [((ms[i]["extra"].get("response") or {}).get("usage") or {}).get("prompt_tokens") or 0 for i in calls]
        for lo in (75000, 40000):
            k = next((k for k, v in enumerate(pt) if v >= lo), None)
            if len(got[lo]) >= 4 or k is None or k + STEPS > len(calls) or pt[k] > lo + 5000 or pt[k + STEPS - 1] > 115000:
                continue
            if any(m["role"] == "user" for m in ms[calls[k]:calls[k + STEPS - 1]]):
                continue
            keep = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content")
            got[lo].append({"id": f.split("/")[-2], "cuts": calls[k:k + STEPS], "prompt_tokens": pt[k:k + STEPS],
                            "messages": [{a: m[a] for a in keep if m.get(a) is not None or (a == "content" and a in m)}
                                         for m in ms[:calls[k + STEPS - 1]]]})
            break
    convs = [c for pair in zip(got[40000], got[75000]) for c in pair]
    for i, c in enumerate(convs):
        c["marker"] = i % 4 >= 2   # two short and two long conversations get the ACM line
    with gzip.open(FIXTURE, "wt") as fh:
        json.dump(convs, fh)
    print(f"{len(convs)} conversations, {sum(sum(c['prompt_tokens']) for c in convs) / 1e6:.1f}M prompt tokens per pass, "
          f"{os.path.getsize(FIXTURE) / 1e6:.2f} MB")


def ask(url, model, conv, k):
    ms = conv["messages"][:conv["cuts"][k]]
    if conv["marker"]:
        j = max(i for i, m in enumerate(ms) if m["role"] == "tool")
        ms = [*ms[:j], {**ms[j], "content": ms[j]["content"] + f"\n\n[CURRENT CONTEXT TOKEN: {conv['prompt_tokens'][k]}]"}, *ms[j + 1:]]
    body = {"model": model, "messages": ms, "tools": TOOLS, "temperature": 0, "max_tokens": 150, "seed": 1,
            "logprobs": True, "top_logprobs": 1}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=3600) as r:   # local server: no proxy
        d = json.load(r)
    lp = ((d["choices"][0].get("logprobs") or {}).get("content")) or []
    u = d["usage"]
    return {"id": conv["id"], "k": k, "marker": conv["marker"], "sec": time.time() - t, "prompt": u["prompt_tokens"],
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, "reply": u["completion_tokens"],
            "tok": [x["token"] for x in lp], "lp": [x["logprob"] for x in lp]}


def run(a):
    convs = json.load(gzip.open(FIXTURE, "rt"))
    passes = []
    for n in range(a.passes):
        t = time.time()
        with cf.ThreadPoolExecutor(len(convs)) as ex:
            rows = [r for rs in ex.map(lambda c: [ask(a.url, a.model, c, k) for k in range(STEPS)], convs) for r in rs]
        passes.append({"wall": time.time() - t, "rows": rows})
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(passes, open(a.out, "w"))
        print(f">>> pass {n + 1}/{a.passes}: {len(rows)} steps in {passes[-1]['wall'] / 60:.1f} min", flush=True)


def agree(p, q):
    """Share of replies whose first 1 / 20 tokens match, and the typical change in the first token's log-probability."""
    Q = {(r["id"], r["k"]): r for r in q["rows"]}
    first = twenty = 0
    diff = []
    for r in p["rows"]:
        s = Q[r["id"], r["k"]]
        if r["tok"][:1] == s["tok"][:1]:
            first += 1
            diff.append(abs(r["lp"][0] - s["lp"][0]) if r["lp"] else math.nan)
        twenty += r["tok"][:20] == s["tok"][:20]
    n = len(p["rows"])
    return first / n, twenty / n, st.mean(diff) if diff else math.nan


def compare(a):
    off, on = json.load(open(a.off)), json.load(open(a.on))
    warm = lambda p: [r for r in p["rows"] if r["k"] > 0]   # step 0 is never in the cache
    s_off, s_on = (st.mean(r["sec"] for r in warm(p)) for p in (off[-1], on[-1]))
    print(f"\nseconds per step: {s_off:.1f} without caching, {s_on:.1f} with = {s_off / s_on:.1f}x faster (first step of each left out)")
    for lab, m in (("plain (ReAct)", False), ("with ACM line", True)):
        R = [r for r in warm(on[-1]) if r["marker"] == m]
        print(f"  reused, {lab}: {sum(r['cached'] for r in R) / sum(r['prompt'] for r in R):.0%} of the prompt")
    if not any(r["tok"] for p in off + on for r in p["rows"]):
        raise SystemExit("VERDICT: NO REPLIES RECORDED, cannot compare")
    base = agree(off[0], off[1]) if len(off) > 1 else None
    got = agree(off[0], on[-1])
    print("replies:                     same first token | same first 20 tokens | first-token log-prob change")
    if base:
        print(f"  without vs without (noise)  {base[0]:8.0%}        | {base[1]:8.0%}            | {base[2]:.4f}")
    print(f"  without vs with caching     {got[0]:8.0%}        | {got[1]:8.0%}            | {got[2]:.4f}")
    if base:
        same = got[0] >= base[0] - .05 and got[1] >= base[1] - .15
        print("VERDICT:", ("replies as similar as two runs without caching" if same else "REPLIES DIFFER MORE THAN THE NOISE, look before using it")
              + (", and clearly faster" if s_off / s_on >= 1.5 else ", BUT NOT FASTER"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("make").add_argument("run")
    r = sp.add_parser("run")
    for k in ("--url", "--model", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--passes", type=int, default=1)
    c = sp.add_parser("compare"); c.add_argument("off"); c.add_argument("on")
    a = ap.parse_args()
    {"make": lambda: make(a.run), "run": lambda: run(a), "compare": lambda: compare(a)}[a.cmd]()
