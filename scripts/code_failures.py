#!/usr/bin/env python3
"""Two-level failure codebook, plus who ended the run (Dec 21 2026). Reads any scored run folder.

  HF_DATASETS_OFFLINE=1 eval-venv/bin/python scripts/code_failures.py [--list] runs/<run> [runs/<run> ...]

BROAD / fine code (first match wins)
  NO PATCH
    edit_lost         edited a file the real fix edits, but the change was gone at the end
    loop_before_edit  got stuck in a loop and never edited such a file
    no_edit           never edited such a file, and no loop
  WRONG PATCH (breaks nothing)
    wrong_file        edits only files the real fix does not touch (checked first, even if it also breaks tests)
    partial_fix       right file, some of the issue's tests pass
    wrong_logic       right file, none of the issue's tests pass
  BROKE EXISTING CODE
    fixed_but_broke   the issue's tests pass, an old test now fails
    broke_not_fixed   an old test fails or the code no longer runs, and the issue is not fixed
Ended by: model (submitted on its own) | model_after_stop (submitted when told the context was full)
  | harness_context | harness_steps | harness_time | crash (no valid tool call three times; nothing is submitted
  unless SALVAGE_FORMAT=1, which submits the current changes)
Loop: 5+ identical commands in a row, or 8 of 10 steps in a row whose command or reasoning already appeared in the
  10 steps before them (this also catches A-B-A-B loops and the same thought with a changing command).
"Edited" is read from the commands (approximate), and only counts before the context STOP.
"""
import collections, json, sys
from pathlib import Path

args = sys.argv[1:]
sys.argv = ["analyze_v21.py"]
import analyze_v21 as A

NAMES = {"NO PATCH": ["loop_before_edit", "no_edit", "edit_lost"],
         "WRONG PATCH": ["wrong_file", "wrong_logic", "partial_fix"],
         "BROKE EXISTING": ["broke_not_fixed", "fixed_but_broke"]}
ENDS = {"stop_forced": "harness_context", "step_limit": "harness_steps", "time_limit": "harness_time", "format_error": "crash",
        "context_limit": "harness_context",
        None: "crash"}


def loop_start(steps):
    """First step (1-based) of the first loop, or None."""
    exact = near = None
    run = 1
    for i in range(1, len(steps)):
        run = run + 1 if steps[i]["cmd"] and steps[i]["cmd"] == steps[i - 1]["cmd"] else 1
        if run == 5:
            exact = i - 3
            break
    rep = []
    for i, s in enumerate(steps):
        prev = steps[max(0, i - 10):i]
        rep.append(any((s["cmd"] and s["cmd"] == p["cmd"]) or (s["think"].strip() and s["think"] == p["think"]) for p in prev))
        if i >= 9 and sum(rep[-10:]) >= 8:
            near = i - 9 + rep[-10:].index(True) + 1
            break
    return min((x for x in (exact, near) if x), default=None)


def fine_code(r):
    if r["res"]:
        return "resolved"
    if r["empty"]:
        g, stop = r["first_gold_write"], r["stop_step"]
        if g and (stop is None or g <= stop):
            return "edit_lost"
        return "loop_before_edit" if r["loop"] else "no_edit"
    if not r["gold_file_hit"]:
        return "wrong_file"
    fixed = r["f2p_ok"] and not r["f2p_fail"]
    if r["crashed"] or r["p2p_fail"]:
        return "fixed_but_broke" if fixed else "broke_not_fixed"
    return "partial_fix" if r["f2p_ok"] else "wrong_logic"


def ended_by(r):
    if r["via"] in ENDS:
        return ENDS[r["via"]]
    return "model" if r["stop_step"] is None else "model_after_stop"


def rows_of(run, gold):
    A.PREDS = {run: json.load(open(A.ROOT / "runs" / run / "preds.json"))}
    out = []
    for d in sorted((A.ROOT / "runs" / run).iterdir()):
        if not (d / "memory_trace.json").exists():
            continue
        r = A.analyse(run, d.name, gold)
        steps = A.steps_of(json.load(open(d / "raw_messages.json"))["instance_messages"])
        r["loop"] = loop_start(steps)
        r["fine"], r["end"] = fine_code(r), ended_by(r)
        out.append(r)
    return out


if __name__ == "__main__":
    gold, listing = A.gold_table(), "--list" in args
    for path in [a for a in args if a != "--list"]:
        rows = rows_of(Path(path).name, gold)
        fail = [r for r in rows if not r["res"]]
        c = collections.Counter(r["fine"] for r in fail)
        print(f"\n{Path(path).name}: {len(rows)} tasks, {len(rows) - len(fail)} resolved, {len(fail)} failed")
        ends = ["model", "model_after_stop", "harness_context", "harness_steps", "harness_time", "crash"]
        print(f"  {'':22}{'n':>4}  " + "  ".join(ends))
        for broad, fines in NAMES.items():
            print(f"  {broad:22}{sum(c[f] for f in fines):>4}")
            for f in fines:
                e = collections.Counter(r["end"] for r in fail if r["fine"] == f)
                print(f"    {f:20}{c[f]:>4}  " + "  ".join(f"{e[k] or '.':>{len(k)}}" for k in ends))
        e = collections.Counter(r["end"] for r in rows if r["res"])
        print(f"  {'(resolved)':22}{len(rows) - len(fail):>4}  " + "  ".join(f"{e[k] or '.':>{len(k)}}" for k in ends))
        early = lambda r: not (r["first_gold_write"] and r["first_gold_write"] < r["loop"])
        L = [r for r in rows if r["loop"]]
        for name, g in (("before", [r for r in L if early(r)]), ("after", [r for r in L if not early(r)])):
            print(f"  loop starts {name} the first edit to the right file: {len(g)} tasks, {sum(r['res'] for r in g)} resolved")
        print(f"  no loop: {len(rows) - len(L)} tasks, {sum(r['res'] for r in rows if not r['loop'])} resolved")
        if listing:
            for r in sorted(fail, key=lambda r: r["fine"]):
                print(f"    {r['fine']:18}{r['end']:18}{r['task']:40}loop@{r['loop']} steps={r['n_steps']}")
