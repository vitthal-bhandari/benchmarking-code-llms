#!/usr/bin/env python3
"""Per-trajectory features for the harness v2.1 grid (Dec 16 2026).

One row per (arm, seed, task) with the run's storyline milestones, joined with the
grader report and the gold patch. Used for the seed-flip analysis and the failure
codebook in report.md.

  HF_DATASETS_OFFLINE=1 eval-venv/bin/python scripts/analyze_v21.py [arm,arm,...]

Writes results/v21_traj_features.jsonl.
"""
import glob, hashlib, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = (sys.argv[1] if len(sys.argv) > 1 else "none,acm,summarize,mask").split(",")
TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|test_[^/]*\.py$|_tests?\.py$|conftest\.py$")
# commands that write to a file in the repo (approximate)
WRITE = re.compile(r"sed -i|>\s*/testbed/|open\([^)]*['\"][wa]['\"]|\.write_text\(|git apply|patch -p|str_replace")
TEST_RUN = re.compile(r"runtests\.py|pytest|-m unittest|manage\.py test")


def gold_table():
    import datasets
    d = datasets.load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    out = {}
    for r in d:
        out[r["instance_id"]] = {"files": re.findall(r"diff --git a/(\S+)", r["patch"]),
                                 "hunks": hunks(r["patch"]), "difficulty": r["difficulty"]}
    return out


def hunks(patch):
    """file -> list of (start, end) line ranges in the ORIGINAL file."""
    out, cur = {}, None
    for line in (patch or "").splitlines():
        m = re.match(r"diff --git a/(\S+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))?", line)
        if m and cur:
            s = int(m.group(1)); n = int(m.group(2) or 1)
            out.setdefault(cur, []).append((s, s + max(n, 1)))
    return out


def same_region(ph, gh, slack=15):
    for f, rs in ph.items():
        for a, b in rs:
            for c, d in gh.get(f, []):
                if a <= d + slack and c <= b + slack:
                    return True
    return False


def editor_cmd(arguments):
    """One line per editor call: only edits match WRITE, and two calls are equal only if all their arguments are."""
    try:
        a = json.loads(arguments or "{}")
    except Exception:
        a = {}
    kind = a.get("command")
    name = "str_replace_editor" if kind in ("create", "str_replace", "insert") else "editor"
    return f"{name} {kind} #{hashlib.md5(str(arguments).encode()).hexdigest()[:8]} {a.get('path')}"


def steps_of(msgs):
    steps, cur = [], None
    for x in msgs:
        if x["role"] == "assistant":
            cmd = None
            for tc in x.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name") == "str_replace_editor":
                    cmd = editor_cmd(fn.get("arguments"))
                    continue
                if fn.get("name") not in (None, "bash"):
                    cmd = f"<{fn.get('name')}>"
                    continue
                try:
                    cmd = json.loads(fn.get("arguments") or "{}").get("command")
                except Exception:
                    cmd = fn.get("arguments")
            cur = {"cmd": cmd or "", "out": "", "think": x.get("reasoning_content") or x.get("content") or ""}
            steps.append(cur)
        elif x["role"] == "tool" and cur is not None:
            cur["out"] += str((x.get("extra") or {}).get("raw_output") or x.get("content") or "")
    return steps


def analyse(run, task, gold):
    d = ROOT / "runs" / run / task
    msgs = json.load(open(d / "raw_messages.json"))["instance_messages"]
    mt = json.load(open(d / "memory_trace.json"))
    preds = PREDS[run]
    sub = (preds.get(task, {}).get("model_patch") or "")
    rp = ROOT / "logs" / "apptainer_eval" / run / task / "report.json"
    rep = json.load(open(rp)) if rp.exists() else None
    g = gold[task]
    gfiles, bases = g["files"], [os.path.basename(f) for f in g["files"]]
    steps = steps_of(msgs)
    names_gold = lambda c: any(f in c or b in c for f, b in zip(gfiles, bases))
    loc = next((i + 1 for i, s in enumerate(steps) if names_gold(s["cmd"])), None)
    seen = next((i + 1 for i, s in enumerate(steps) if any(f in s["out"] for f in gfiles)), None)
    writes = [i + 1 for i, s in enumerate(steps)
              if WRITE.search(s["cmd"]) and "/testbed" in s["cmd"] and not TEST_FILE.search(s["cmd"].split(">")[-1][:200])]
    gold_writes = [i + 1 for i, s in enumerate(steps) if WRITE.search(s["cmd"]) and names_gold(s["cmd"])]
    tests = [i + 1 for i, s in enumerate(steps) if TEST_RUN.search(s["cmd"])]
    repro = [i + 1 for i, s in enumerate(steps) if re.search(r"python3? [^|;]*(repro|reproduce|test_issue|debug)", s["cmd"])]
    # STOP step: number of assistant turns before the 95% STOP message
    stop, na = None, 0
    for x in msgs:
        if x["role"] == "assistant":
            na += 1
        elif x["role"] == "user" and "must now conclude" in str(x.get("content")):
            stop = na; break
    reverted = [i + 1 for i, s in enumerate(steps) if re.search(r"git (checkout|stash|restore|reset)", s["cmd"])]
    big = sum(len(s["out"]) > 8000 for s in steps)
    out_chars = sum(len(s["out"]) for s in steps)
    think_chars = sum(len(s["think"]) for s in steps)
    pfiles = re.findall(r"diff --git a/(\S+)", sub)
    psrc = [f for f in pfiles if not TEST_FILE.search(f)]
    ts = (rep or {}).get("tests_status") or {}
    f2p_ok = len((ts.get("FAIL_TO_PASS") or {}).get("success", []))
    f2p_fail = len((ts.get("FAIL_TO_PASS") or {}).get("failure", []))
    p2p_fail = len((ts.get("PASS_TO_PASS") or {}).get("failure", []))
    ph = hunks(sub)
    # redundant step: same command AND same output as an earlier step (no new information)
    seen_h, red = set(), []
    for s in steps:
        h = hashlib.md5((s["cmd"] + "\0" + s["out"]).encode()).hexdigest()
        red.append(h in seen_h); seen_h.add(h)
    stuck = next((i + 1 for i in range(len(red) - 9) if sum(red[i:i + 10]) >= 8), None)
    return dict(redundant=round(sum(red) / max(1, len(red)), 3), n_redundant=sum(red), stuck_step=stuck,
                crashed=bool(rep) and not rep.get("patch_successfully_applied") and bool(sub.strip()),
                task=task, run=run, res=bool(rep and rep.get("resolved")), via=mt.get("submit_via"),
                n_steps=len(steps), peak=mt.get("peak_ctx_tokens"), stop_step=stop,
                loc_step=loc, seen_step=seen, first_write=writes[0] if writes else None,
                n_writes=len(writes), first_gold_write=gold_writes[0] if gold_writes else None,
                n_test_runs=len(tests), reverted=reverted[0] if reverted else None, first_test=tests[0] if tests else None, n_repro=len(repro),
                big_outputs=big, out_chars=out_chars, think_chars=think_chars,
                empty=not sub.strip(), applied=bool(rep and rep.get("patch_successfully_applied")),
                patch_src=psrc, gold=gfiles, gold_file_hit=bool(set(psrc) & set(gfiles)),
                same_region=same_region(ph, g["hunks"]), patch_lines=sum(1 for l in sub.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")),
                f2p_ok=f2p_ok, f2p_fail=f2p_fail, p2p_fail=p2p_fail, difficulty=g["difficulty"],
                mc=(mt.get("tool_calls") or {}).get("manage_context", 0), n_masked=mt.get("n_masked", 0),
                cmds=[s["cmd"][:160] for s in steps])


CODEBOOK = """
Outcome code (first match wins):
  NOT_FOUND       no patch; never named a file the fix belongs in
  OUT_OF_BUDGET   no patch; found the file, ran out of context (95% STOP), steps or time before editing it
  WRONG_PLACE     patch edits only files the fix does not belong in
  BROKE_EXISTING  patch breaks code that worked: an existing test fails, or the test suite
                  cannot even import (crashed)
  WRONG_FIX       patch in the right file, nothing else broken, but the issue's tests still fail
Flags (any number):
  stuck           a 10-step window with >= 8 steps that repeat an earlier command AND get the same output
  cut_off         the patch was taken by the harness (STOP, step or time limit), not submitted by the agent
  crashed         (BROKE_EXISTING) tests could not run: import error after the patch
"""


def code(r):
    """Simple failure codebook (first match wins). See CODEBOOK."""
    if r["res"]:
        return "RESOLVED"
    if r["empty"]:
        return "NOT_FOUND" if r["loc_step"] is None else "OUT_OF_BUDGET"
    if not r["gold_file_hit"]:
        return "WRONG_PLACE"
    if r["crashed"] or r["p2p_fail"]:
        return "BROKE_EXISTING"
    return "WRONG_FIX"


if __name__ == "__main__":
    gold = gold_table()
    rows = []
    PREDS = {}
    for arm in ARMS:
        for s in (1, 2, 3):
            for run_dir in glob.glob(str(ROOT / "runs" / f"qwen35-9b-v2.1_{arm}_s{s}_tillicum_*")):
                run = Path(run_dir).name
                PREDS[run] = json.load(open(Path(run_dir) / "preds.json"))
                if not (ROOT / "logs" / "apptainer_eval" / run).exists():
                    print("not scored:", run); continue
                for task in sorted(PREDS[run]):
                    r = analyse(run, task, gold)
                    r.update(arm=arm, seed=s, code=code(r),
                             cut_off=r["via"] in ("stop_forced", "step_limit", "time_limit") and not r["empty"])
                    rows.append(r)
    os.makedirs(ROOT / "results", exist_ok=True)
    with open(ROOT / "results" / "v21_traj_features.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "rows")
    import collections
    print(CODEBOOK)
    codes = ["NOT_FOUND", "OUT_OF_BUDGET", "WRONG_PLACE", "BROKE_EXISTING", "WRONG_FIX"]
    for arm in ARMS:
        fail = [r for r in rows if r["arm"] == arm and not r["res"]]
        if not fail:
            continue
        c = collections.Counter(r["code"] for r in fail)
        print(f"{arm:10} failed {len(fail):3}  " + "  ".join(f"{k} {c[k]}" for k in codes))
