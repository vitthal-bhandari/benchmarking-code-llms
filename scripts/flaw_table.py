#!/usr/bin/env python3
"""Flaw -> evidence table (Dec 16 2026).

Each flaw is a rule over the raw trajectory (raw_messages.json + memory_trace.json),
joined with the grader report. For every flaw we report how often it fires, how often
flagged runs fail vs unflagged runs, and its CEILING: flagged failed runs whose task was
solved by some other run of the same model and budget (so the task is within reach).

  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 eval-venv/bin/python scripts/flaw_table.py

Writes results/flaw_features.jsonl (one row per run x task, flags + onset steps).
"""
import collections, glob, json, os, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_v21 as av  # noqa: E402
av.PREDS = {}

ROOT = av.ROOT
ENV_ERR = re.compile(r"No module named|ModuleNotFoundError|ImportError|incompatible with|"
                     r"numpy\.core\.multiarray failed|undefined symbol|requires Python")
PIP = re.compile(r"\b(pip3?|python3? -m pip|conda) install\b")
BASE_PY = re.compile(r"/opt/miniconda3/lib/python3\.1\d")

# (group, run glob) ; group = model/budget used for ceilings
GROUPS = {
    "qwen-64k-v2.1": "qwen35-9b-v2.1_*_s[123]_tillicum_*",
    "qwen-64k-v1": "qwen35-9b_{none,summarize,acm}_35310[234]",
    "qwen-64k-v2.1env-ab": "qwen35-9b-v2.1env_ab_*",   # fixed-env A/B (20 tasks); empty until run
    "qwen-32k-v1": "qwen35-9b-32k_*_353*",
    "qwen-128k-v1": "qwen35-9b-128k_*_3531*",
    "mimo-64k-v1": "mimo-9b_*_35311[123]",
    "mimo-128k-v1": "mimo-9b-128k_*_35311[456]",
    "gemma-64k-v1": "gemma4-12b-it_*_35312[012]",
    "gemma-128k-v1": "gemma4-12b-it-128k_*_35312[345]",
}

FLAWS = [
    ("WRONG_ENV", "agent shell is conda base Python 3.11, not the task's testbed env "
                  "(>=1 step installs a package or hits an import error)"),
    ("LOOP", "10-step window with >=8 steps repeating an earlier command AND output"),
    ("NO_EDIT", "found the gold file, never edited the source, and never looped"),
    ("UNTESTED", "non-empty patch, no test run after the last source edit"),
    ("CUT_OFF", "patch taken by the harness at STOP/step/time limit (v2.1 only)"),
    ("HUGE_OUTPUT", "one observation > 30k chars, or the run died of context overflow from one output"),
    ("SUMMARY_LOST", "A2 only: final patch misses every gold file, though a gold file was named before the first summary"),
    ("TOOL_UNUSED", "A3 only: never called manage_context"),
    ("NOT_LOCALISED", "never named a gold file in any command"),
]


def expand(pat):
    m = re.search(r"\{([^}]*)\}", pat)
    if not m:
        return sorted(glob.glob(str(ROOT / "runs" / pat)))
    out = []
    for alt in m.group(1).split(","):
        out += expand(pat[:m.start()] + alt + pat[m.end():])
    return out


def arm_of(run):
    for a in ("summarize", "mask", "acm", "none"):
        if f"_{a}_" in run or f"_{a}-" in run:   # none-norule, none-loop.gate.warn.trunc
            return a


def extras(run, task, base):
    d = ROOT / "runs" / run / task
    steps = av.steps_of(json.load(open(d / "raw_messages.json"))["instance_messages"])
    mt = json.load(open(d / "memory_trace.json"))
    env_steps = [i + 1 for i, s in enumerate(steps) if PIP.search(s["cmd"]) or ENV_ERR.search(s["out"][:20000])]
    base_py = any(BASE_PY.search(s["out"]) for s in steps)
    src_writes = [i + 1 for i, s in enumerate(steps)
                  if av.WRITE.search(s["cmd"]) and "/tmp/" not in s["cmd"]
                  and not av.TEST_FILE.search(s["cmd"].split(">")[-1][:200])]  # relative paths count (Gemma)
    tests = [i + 1 for i, s in enumerate(steps) if av.TEST_RUN.search(s["cmd"])]
    last_w = src_writes[-1] if src_writes else None
    tested_after = last_w is not None and any(t > last_w for t in tests)
    max_out = max((len(s["out"]) for s in steps), default=0)
    summ = [st["step"] for st in mt.get("steps", []) if (st.get("edit") or {}) and
            (st.get("edit") or {}).get("type", "summarize") == "summarize"]
    if not summ:
        summ = [e.get("step") for e in mt.get("edits", []) if e.get("type") == "summarize" and e.get("step")]
    first_summ = summ[0] if summ else (1 if mt.get("edits") and arm_of(run) == "summarize" else None)
    return dict(env_steps=len(env_steps), env_first=env_steps[0] if env_steps else None,
                env_share=round(len(env_steps) / max(1, len(steps)), 3), base_py=base_py,
                last_write=last_w, tested_after=tested_after, max_out=max_out,
                first_summary=first_summ, n_summaries=len(mt.get("edits", [])) if arm_of(run) == "summarize" else 0,
                wall=mt.get("wall_seconds"), tok=(mt.get("total_prompt_tokens") or 0) + (mt.get("total_completion_tokens") or 0))


def flags(r):
    f = {}
    f["WRONG_ENV"] = r["env_steps"] >= 1
    f["LOOP"] = r["stuck_step"] is not None
    f["NO_EDIT"] = r["empty"] and r["loc_step"] is not None and r["stuck_step"] is None and r["last_write"] is None
    f["UNTESTED"] = (not r["empty"]) and not r["tested_after"]
    f["CUT_OFF"] = r["via"] in ("stop_forced", "step_limit", "time_limit") and not r["empty"]
    f["HUGE_OUTPUT"] = r["max_out"] > 30000 or (r["harness"] == "v2.1" and r["via"] is None)
    f["SUMMARY_LOST"] = (r["arm"] == "summarize" and not r["empty"] and not r["gold_file_hit"]
                         and r["first_summary"] is not None and r["loc_step"] is not None
                         and r["loc_step"] < r["first_summary"])
    f["TOOL_UNUSED"] = r["arm"] == "acm" and r["mc"] == 0
    f["NOT_LOCALISED"] = r["loc_step"] is None
    onset = dict(WRONG_ENV=r["env_first"], LOOP=r["stuck_step"], NO_EDIT=r["loc_step"],
                 UNTESTED=r["last_write"], CUT_OFF=r["stop_step"], HUGE_OUTPUT=None,
                 SUMMARY_LOST=r["first_summary"], TOOL_UNUSED=1, NOT_LOCALISED=1)
    return f, onset


def main():
    gold = av.gold_table()
    rows = []
    for g, pat in GROUPS.items():
        for rd in expand(pat):
            run = Path(rd).name
            if "smoke" in run or not (ROOT / "logs" / "apptainer_eval" / run).exists():
                continue
            av.PREDS[run] = json.load(open(Path(rd) / "preds.json"))
            seed = int(m.group(1)) if (m := re.search(r"_s(\d)_", run)) else 0
            for task in sorted(av.PREDS[run]):
                if not (ROOT / "runs" / run / task / "raw_messages.json").exists():
                    continue
                r = av.analyse(run, task, gold)
                r.pop("cmds", None)
                r.update(extras(run, task, None))
                r.update(group=g, arm=arm_of(run), seed=seed, harness="v2.1" if "v2.1" in run else "v1")
                r["code"] = av.code(r)
                r["flags"], r["onset"] = flags(r)
                rows.append(r)
        print(g, sum(r["group"] == g for r in rows), "rows", file=sys.stderr)
    with open(ROOT / "results" / "flaw_features.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report(rows)


def report(rows):
    solved = collections.defaultdict(set)  # (group, task) -> runs that solved it
    for r in rows:
        if r["res"]:
            solved[r["group"], r["task"]].add((r["arm"], r["seed"]))
    for g in GROUPS:
        G = [r for r in rows if r["group"] == g]
        if not G:
            continue
        print(f"\n## {g}  ({len(G)} runs, resolved {sum(r['res'] for r in G)})")
        print(f"{'flaw':14} {'arm':10} {'fires':>6} {'fail|flag':>9} {'fail|no':>8} {'ceil_any':>8} {'ceil_arm':>8}")
        for fl, _ in FLAWS:
            for arm in ("none", "summarize", "acm", "mask"):
                A = [r for r in G if r["arm"] == arm]
                if not A:
                    continue
                on = [r for r in A if r["flags"][fl]]
                off = [r for r in A if not r["flags"][fl]]
                if not on:
                    continue
                failon = [r for r in on if not r["res"]]
                ceil_any = sum(1 for r in failon if solved[g, r["task"]])
                ceil_arm = sum(1 for r in failon if any(a == arm for a, _ in solved[g, r["task"]]))
                fr = lambda X: f"{100 * sum(not x['res'] for x in X) / len(X):.0f}%" if X else "-"
                print(f"{fl:14} {arm:10} {len(on):6} {fr(on):>9} {fr(off):>8} {ceil_any:8} {ceil_arm:8}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        report([json.loads(l) for l in open(ROOT / "results" / "flaw_features.jsonl")])
    else:
        main()
