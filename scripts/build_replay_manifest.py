#!/usr/bin/env python3
"""Replay manifests and flaw ceilings for the pre-registered replay test (Dec 16 2026).

Reads results/flaw_features.jsonl (scripts/flaw_table.py). For each A1 (none) v2.1 source
run, picks the FAILED runs that show a flaw and whose task is solvable (some v2.1 run of any
arm or seed solved it), and writes the step where the flaw starts:

  LOOP      first step of the first stuck window                -> rule "loop"
  UNTESTED  the turn that called submit_patch with no test run   -> rule "gate"
            since the last source edit
  CUT_OFF   first turn at >= 80% of the context window, in runs  -> rule "warn"
            whose patch was taken by the harness at STOP

One entry per (source run, task); if a run shows several flaws, the earlier onset wins
(the priority order above breaks ties). Writes configs/replay/<src_run>.json and
results/flaw_ceilings.json.

  python3 scripts/build_replay_manifest.py
"""
import collections, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULE = {"LOOP": "loop", "UNTESTED": "gate", "CUT_OFF": "warn"}


def onset(r, flaw):
    if flaw == "LOOP":
        k = r["stuck_step"]
    elif flaw == "UNTESTED":
        k = r["n_steps"] if r["via"] == "submit_patch" else None
    else:  # CUT_OFF, context STOP only
        if r["via"] != "stop_forced" and not r["stop_step"]:
            return None
        mt = json.loads((ROOT / "runs" / r["run"] / r["task"] / "memory_trace.json").read_text())
        k = next((s["step"] for s in mt["steps"] if s["ctx_tokens"] >= 0.8 * mt["context_cap"]), None)
    if k is None or k < 2:
        return None
    if r["stop_step"] and k > r["stop_step"]:
        return None  # the STOP message is already in the prefix
    return k


def main():
    rows = [json.loads(l) for l in open(ROOT / "results" / "flaw_features.jsonl")]
    rows = [r for r in rows if r["group"] == "qwen-64k-v2.1"]
    p_solve = collections.defaultdict(list)
    for r in rows:
        p_solve[r["task"]].append(r["res"])
    p = {t: sum(v) / len(v) for t, v in p_solve.items()}
    a1 = [r for r in rows if r["arm"] == "none"]
    ceil = {}
    manifests = collections.defaultdict(dict)
    dropped = collections.Counter()
    for flaw in ("LOOP", "UNTESTED", "CUT_OFF"):
        fail = [r for r in a1 if r["flags"][flaw] and not r["res"]]
        solvable = [r for r in fail if p[r["task"]] > 0]
        ent = []
        for r in solvable:
            k = onset(r, flaw)
            if k is None:
                dropped[flaw, "no usable onset"] += 1
                continue
            ent.append((r, k))
        ceil[flaw] = {"fires": sum(r["flags"][flaw] for r in a1), "failed": len(fail),
                      "ceiling_runs": len(solvable), "expected_ceiling": round(sum(p[r["task"]] for r in solvable), 1),
                      "replayable": len(ent), "replay_expected_ceiling": round(sum(p[r["task"]] for r, _ in ent), 1)}
        for r, k in ent:
            cur = manifests[r["run"]].get(r["task"])
            if cur is None or k < cur["step"]:
                if cur is not None:
                    dropped[cur["flaw"], f"overlap, lost to {flaw}"] += 1
                manifests[r["run"]][r["task"]] = {"step": k, "rule": RULE[flaw], "flaw": flaw,
                                                  "p_solve": round(p[r["task"]], 3)}
            else:
                dropped[flaw, f"overlap, lost to {cur['flaw']}"] += 1
    out = ROOT / "configs" / "replay"
    out.mkdir(parents=True, exist_ok=True)
    for run, entries in sorted(manifests.items()):
        (out / f"{run}.json").write_text(json.dumps({"src_run": f"runs/{run}", "entries": entries}, indent=1))
        print(run, len(entries), dict(collections.Counter(e["flaw"] for e in entries.values())))
    final = collections.Counter(e["flaw"] for m in manifests.values() for e in m.values())
    for f in ceil:
        ceil[f]["in_manifest"] = final[f]
    (ROOT / "results" / "flaw_ceilings.json").write_text(json.dumps(
        {"ceilings_A1": ceil, "dropped": {f"{a}|{b}": n for (a, b), n in dropped.items()}}, indent=1))
    print(json.dumps(ceil, indent=1))
    print(dict(dropped))


if __name__ == "__main__":
    main()
