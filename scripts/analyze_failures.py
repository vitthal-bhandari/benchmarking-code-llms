#!/usr/bin/env python3
"""Failure taxonomy for the Qwen3.5-9B memory runs (Dec 15 2026).

For every (run, task) it joins three raw sources:
  runs/<run>/<task>/{*.traj.json, raw_messages.json, memory_trace.json}   what the agent did
  logs/apptainer_eval/<run>/<task>/report.json                            what the grader saw
  SWE-bench Verified gold patch (local HF cache)                          where the fix belongs

and assigns one primary outcome class plus memory flags (see CODEBOOK below).
Writes one row per (run, task) to results/failure_taxonomy.jsonl and prints tables.

Usage:  HF_DATASETS_OFFLINE=1 eval-venv/bin/python scripts/analyze_failures.py
"""
import collections, glob, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = {  # budget -> arm -> runs (harness v1 unless the id says v2)
    "32k": {"A1": ["qwen35-9b-32k_none_350419", "qwen35-9b-32k_none_353099"],
            "A2": ["qwen35-9b-32k_summarize_350420", "qwen35-9b-32k_summarize_353100"],
            "A3": ["qwen35-9b-32k_acm_350421", "qwen35-9b-32k_acm_353101"]},
    "64k": {"A1": ["qwen35-9b_none_344613", "qwen35-9b_none_350422", "qwen35-9b_none_353102",
                   "qwen35-9b-v2_none_s1_dumpling_20261119_170342"],
            "A2": ["qwen35-9b_summarize_344614", "qwen35-9b_summarize_350423"],
            "A3": ["qwen35-9b_acm_344615", "qwen35-9b_acm_350424", "qwen35-9b_acm_353104"]},
    "128k": {"A1": ["qwen35-9b-128k_none_350425", "qwen35-9b-128k_none_353105"],
             "A2": ["qwen35-9b-128k_summarize_350426", "qwen35-9b-128k_summarize_353106"],
             "A3": ["qwen35-9b-128k_acm_350427", "qwen35-9b-128k_acm_353107"]},
}

CODEBOOK = """
Primary class (first match wins):
  OVERFLOW      context ran out before a fix existed: v1 ContextWindowExceededError, or v2 STOP
                at 95% with an empty diff
  STEP_LIMIT    hit the step cap (LimitsExceeded) without submitting
  FORMAT        RepeatedFormatError: could not emit a valid tool call
  BAD_SUBMIT    submitted, but the patch is empty, not a diff, or does not apply
  WRONG_FILE    patch applies but touches none of the gold patch's source files
  WRONG_FIX     touches a gold file, some FAIL_TO_PASS test still fails, no regression
  REGRESSION    breaks a PASS_TO_PASS test (with or without fixing FAIL_TO_PASS)
  RESOLVED
Memory flags (any number):
  opened_gold   some command names a gold source file (path or basename): the agent looked at it
  lost_gold     opened_gold before the first compression, yet the final applied patch misses
                every gold file (class WRONG_FILE)
  edited        some command writes into /testbed outside tests (sed -i, cat >, python writes,
                patch/apply): a rough "a fix was in progress" signal
  refetch       share of the 15 commands after a compression that exactly repeat an earlier
                command, against the same share for 15-command windows with no compression
                inside (within-run control)
  restart       first reasoning after a compression re-starts exploration ("let me start/explore")
  loop_tail     last 30 commands contain <= 8 distinct commands
"""

TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|test_[^/]*\.py$|_tests?\.py$|conftest\.py$")
RESTART = re.compile(r"^\W*(let me|i'll|i will|i need to)\s+(start|begin|explore|first explore|understand the (codebase|structure|repository))", re.I)


def gold_table():
    import datasets
    d = datasets.load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    out = {}
    for r in d:
        files = re.findall(r"diff --git a/(\S+)", r["patch"])
        out[r["instance_id"]] = {"files": files, "difficulty": r["difficulty"]}
    return out


def cmds_and_outputs(msgs):
    """Yield (assistant_index, command, tool_output, reasoning) per step."""
    steps, cur = [], None
    for x in msgs:
        if x["role"] == "assistant":
            cmd = None
            for tc in x.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name") not in (None, "bash"):
                    cmd = f"<{fn.get('name')}>"
                    continue
                try:
                    cmd = json.loads(fn.get("arguments") or "{}").get("command")
                except Exception:
                    cmd = fn.get("arguments")
            cur = {"cmd": cmd, "out": "", "think": (x.get("reasoning_content") or x.get("content") or "")}
            steps.append(cur)
        elif x["role"] == "tool" and cur is not None:
            cur["out"] += str((x.get("extra") or {}).get("raw_output") or x.get("content") or "")
    return steps


def patch_files(sub):
    return [f for f in re.findall(r"diff --git a/(\S+)", sub or "")]


def analyse(run, task, gold):
    d = ROOT / "runs" / run / task
    try:
        traj = json.load(open(d / f"{task}.traj.json"))
        msgs = json.load(open(d / "raw_messages.json"))["instance_messages"]
        trace = json.load(open(d / "memory_trace.json"))
    except Exception:
        return None
    rp = ROOT / "logs" / "apptainer_eval" / run / task / "report.json"
    if not rp.exists():
        return None
    rep = json.load(open(rp))
    rep = rep.get(task, rep)
    exit_status = traj["info"].get("exit_status")
    sub = traj["info"].get("submission") or ""
    pfiles = patch_files(sub)
    psrc = [f for f in pfiles if not TEST_FILE.search(f)]
    gfiles = gold[task]["files"]
    ts = rep.get("tests_status") or {}
    f2p_fail = len((ts.get("FAIL_TO_PASS") or {}).get("failure", []))
    f2p_ok = len((ts.get("FAIL_TO_PASS") or {}).get("success", []))
    p2p_fail = len((ts.get("PASS_TO_PASS") or {}).get("failure", []))

    if rep.get("resolved"):
        cls = "RESOLVED"
    elif exit_status == "ContextWindowExceededError" or (trace.get("stop_prompted") and not sub.strip()):
        cls = "OVERFLOW"  # v2: STOP at 95% fired before any edit, harness submitted an empty diff
    elif exit_status == "LimitsExceeded":
        cls = "STEP_LIMIT"
    elif exit_status == "RepeatedFormatError":
        cls = "FORMAT"
    elif not sub.strip() or not pfiles or not rep.get("patch_successfully_applied"):
        cls = "BAD_SUBMIT"
    elif not set(psrc) & set(gfiles):
        cls = "WRONG_FILE"
    elif p2p_fail:
        cls = "REGRESSION"
    else:
        cls = "WRONG_FIX"

    steps = cmds_and_outputs(msgs)
    comp_steps = sorted(s["step"] for s in trace.get("steps", []) if s.get("edit"))
    # step k (1-indexed) is the k-th assistant message
    def seen_gold(upto):
        for s in steps[:upto]:
            blob = (s["cmd"] or "") + s["out"]
            if any(g in blob for g in gfiles):
                return True
        return False
    bases = {os.path.basename(g) for g in gfiles}
    def opened(upto):
        return any(s["cmd"] and any(g in s["cmd"] or b in s["cmd"] for g, b in zip(gfiles, bases))
                   for s in steps[:upto])
    opened_gold = opened(len(steps))
    lost = bool(comp_steps) and opened(comp_steps[0]) and cls == "WRONG_FILE"
    WRITE = re.compile(r"sed -i|cat\s*>\s*/testbed/(?!.*test)|open\(.*['\"]w|git apply|patch -p|str_replace")
    edited = any(s["cmd"] and WRITE.search(s["cmd"]) and "/tmp/" not in s["cmd"][:80] for s in steps)
    def rep_rate(lo, hi):
        prev = {s["cmd"] for s in steps[:lo] if s["cmd"]}
        w = [s["cmd"] for s in steps[lo:hi] if s["cmd"] and not s["cmd"].startswith("<")]
        return (sum(c in prev for c in w), len(w))
    post = [rep_rate(c, c + 15) for c in comp_steps]
    near = set()
    for c in comp_steps:
        near.update(range(c - 15, c + 15))
    ctrl = [rep_rate(a, a + 15) for a in range(30, len(steps) - 15, 15) if a not in near]
    restart = 0
    for c in comp_steps:
        after = [s for s in steps[c:c + 15] if s["cmd"] and not s["cmd"].startswith("<")]
        if after and RESTART.search(after[0]["think"].strip()[:200]):
            restart += 1
    tail = [s["cmd"] for s in steps[-30:] if s["cmd"]]
    loop_tail = len(tail) >= 30 and len(set(tail)) <= 8
    allc = [s["cmd"] for s in steps if s["cmd"]]
    rep_frac = 1 - len(set(allc)) / len(allc) if allc else 0.0
    return dict(run=run, task=task, cls=cls, exit=exit_status, n_steps=len(steps),
                n_comp=len(comp_steps), opened_gold=opened_gold, lost_gold=lost, edited=edited,
                post_rep=post, ctrl_rep=ctrl, restart=restart, loop_tail=loop_tail, rep_frac=round(rep_frac, 3),
                f2p_ok=f2p_ok, f2p_fail=f2p_fail, p2p_fail=p2p_fail,
                patch_src=psrc, gold=gfiles, difficulty=gold[task]["difficulty"],
                stop=trace.get("stop_prompted"))


def main():
    gold = gold_table()
    rows = []
    for budget, arms in RUNS.items():
        for arm, runs in arms.items():
            for run in runs:
                for td in sorted(glob.glob(str(ROOT / "runs" / run / "*__*"))):
                    r = analyse(run, Path(td).name, gold)
                    if r:
                        r.update(budget=budget, arm=arm)
                        rows.append(r)
    os.makedirs(ROOT / "results", exist_ok=True)
    with open(ROOT / "results" / "failure_taxonomy.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    classes = ["RESOLVED", "OVERFLOW", "STEP_LIMIT", "FORMAT", "BAD_SUBMIT", "WRONG_FILE", "WRONG_FIX", "REGRESSION"]
    print(CODEBOOK)
    print("Per run: primary class counts")
    print(f"{'budget':<6}{'arm':<4}{'run':<46}" + "".join(f"{c[:8]:>9}" for c in classes))
    for budget, arms in RUNS.items():
        for arm, runs in arms.items():
            for run in runs:
                c = collections.Counter(r["cls"] for r in rows if r["run"] == run)
                if c:
                    print(f"{budget:<6}{arm:<4}{run:<46}" + "".join(f"{c[k]:>9}" for k in classes))

    print("\nPooled by budget x arm (share of FAILED runs), plus memory flags among failures")
    hdr = ["n_fail"] + classes[1:] + ["opened", "edited", "lost", "restart", "loop", "rep_post", "rep_ctrl"]
    print(f"{'':<10}" + "".join(f"{h[:8]:>9}" for h in hdr))
    agg = lambda xs: f"{sum(a for a, b in xs) / max(1, sum(b for a, b in xs)):.2f}"
    for budget, arms in RUNS.items():
        for arm in arms:
            for v2 in (False, True):
                fail = [r for r in rows if r["budget"] == budget and r["arm"] == arm
                        and r["cls"] != "RESOLVED" and ("v2" in r["run"]) == v2]
                n = len(fail)
                if not n:
                    continue
                c = collections.Counter(r["cls"] for r in fail)
                vals = [n] + [f"{c[k] / n:.2f}" for k in classes[1:]]
                comp = [r for r in fail if r["n_comp"]]
                vals += [f"{sum(r['opened_gold'] for r in fail) / n:.2f}",
                         f"{sum(r['edited'] for r in fail) / n:.2f}",
                         f"{sum(r['lost_gold'] for r in fail)}/{len(comp)}",
                         f"{sum(r['restart'] > 0 for r in comp)}/{len(comp)}",
                         f"{sum(r['loop_tail'] for r in fail) / n:.2f}",
                         agg([x for r in comp for x in r['post_rep']]),
                         agg([x for r in fail for x in r['ctrl_rep']])]
                print(f"{budget + ' ' + arm + ('v2' if v2 else ''):<10}" + "".join(f"{str(v):>9}" for v in vals))

    print("\nSTEP_LIMIT runs: compressions, edited, repeat rate after compression vs control")
    for budget, arms in RUNS.items():
        for arm in arms:
            sl = [r for r in rows if r["budget"] == budget and r["arm"] == arm and r["cls"] == "STEP_LIMIT"]
            if len(sl) >= 5:
                import statistics as st
                print(f"{budget} {arm}: n={len(sl)} median steps {st.median(r['n_steps'] for r in sl)}, "
                      f"median compressions {st.median(r['n_comp'] for r in sl)}, edited {sum(r['edited'] for r in sl)}/{len(sl)}, "
                      f"rep post {agg([x for r in sl for x in r['post_rep']])} vs ctrl {agg([x for r in sl for x in r['ctrl_rep']])}")


if __name__ == "__main__":
    main()
