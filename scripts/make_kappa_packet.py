#!/usr/bin/env python3
"""Blind labelling packet for the flaw rules (Cohen's kappa check, Dec 16 2026).

Samples 50 harness-v2.1 runs (A1 and A4 only: their raw histories look alike, so the arm is
hidden), stratified so every judged flaw has positives and negatives. Renders each run as
markdown with no arm, seed or outcome, and writes an empty labelling sheet. The key (which
run is which, and what the rules said) goes to results/, which coders must not open.

  python3 scripts/make_kappa_packet.py        # writes labels/kappa_flaws/
  python3 scripts/make_kappa_packet.py --score labels/kappa_flaws/sheet_A.csv labels/kappa_flaws/sheet_B.csv
"""
import csv, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_v21 as av  # noqa: E402

ROOT = av.ROOT
OUT = ROOT / "labels" / "kappa_flaws"
JUDGED = ["WRONG_ENV", "LOOP", "NO_EDIT", "UNTESTED", "NOT_LOCALISED"]
COLS = ["run_id", "WRONG_ENV", "LOOP", "LOOP_first_step", "NO_EDIT", "UNTESTED", "NOT_LOCALISED", "notes"]

README = """# Blind labelling: agent flaws (about 2 to 3 hours)

You will read 50 agent runs on SWE-bench tasks. Each file in `runs/` shows the issue and then
every step: the command the agent ran and the start and end of what it got back. You are not
told which harness, seed or model setting produced a run, or whether it succeeded. Do not look
in `results/` or at any other analysis until you have finished.

For each run, fill one row of your copy of `sheet.csv` (name it `sheet_<your initial>.csv`).
Write 1 for yes and 0 for no. Use the definitions below, not your own sense of the word.

| column | yes (1) when |
|---|---|
| WRONG_ENV | at least one step installs a package (pip/conda install) or gets an import error such as `No module named ...` |
| LOOP | somewhere in the run, in any 10 consecutive steps, at least 8 steps repeat an EARLIER command and get the SAME output again |
| LOOP_first_step | if LOOP = 1, the first step of the first such 10-step window; else leave empty |
| NO_EDIT | the run ends with no change to the repository, it did name the file the fix belongs in (you may judge from the issue), it never edited any source file, and LOOP = 0 |
| UNTESTED | the run's final patch is not empty, and the agent ran no test command (pytest, runtests.py, unittest, manage.py test) after its last edit to a source file |
| NOT_LOCALISED | no command ever names the file that the fix belongs in. Write 9 if you cannot tell from the issue |

Leave `notes` for anything unclear. When both coders are done, run
`python3 scripts/make_kappa_packet.py --score <sheet A> <sheet B>`.
"""


def render(run, task):
    msgs = json.load(open(ROOT / "runs" / run / task / "raw_messages.json"))["instance_messages"]
    issue = str(msgs[1].get("content", ""))
    i = issue.find("<pr_description>")
    issue = issue[i:i + 2500] if i >= 0 else issue[:2500]
    lines = [f"## Issue\n\n```\n{issue}\n```\n"]
    for n, s in enumerate(av.steps_of(msgs), 1):
        out = s["out"]
        if len(out) > 500:
            out = out[:350] + f"\n[... {len(out) - 500} chars not shown ...]\n" + out[-150:]
        lines.append(f"### step {n}\n\n```\n$ {s['cmd'][:400]}\n```\n```\n{out}\n```\n")
    return "\n".join(lines)


def make():
    rows = [json.loads(l) for l in open(ROOT / "results" / "flaw_features.jsonl")]
    pool = [r for r in rows if r["group"] == "qwen-64k-v2.1" and r["arm"] in ("none", "mask")]
    rng = random.Random(20261216)
    rng.shuffle(pool)
    picked, seen = [], set()
    # up to 8 positives per judged flaw, then fill with random runs
    for fl in JUDGED:
        for r in [r for r in pool if r["flags"][fl]][:8]:
            if (r["run"], r["task"]) not in seen:
                picked.append(r); seen.add((r["run"], r["task"]))
    for r in pool:
        if len(picked) >= 50:
            break
        if (r["run"], r["task"]) not in seen:
            picked.append(r); seen.add((r["run"], r["task"]))
    rng.shuffle(picked)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    key = {}
    for i, r in enumerate(picked, 1):
        rid = f"R{i:02d}"
        (OUT / "runs" / f"{rid}.md").write_text(f"# {rid}\n\n" + render(r["run"], r["task"]))
        key[rid] = {"run": r["run"], "task": r["task"], "rules": {f: int(r["flags"][f]) for f in JUDGED},
                    "LOOP_first_step": r["stuck_step"], "resolved": r["res"]}
    (OUT / "README.md").write_text(README)
    with open(OUT / "sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for rid in sorted(key):
            w.writerow([rid] + [""] * (len(COLS) - 1))
    (ROOT / "results" / "kappa_key.json").write_text(json.dumps(key, indent=1))
    print(len(key), "runs ->", OUT, "| positives per flaw:",
          {f: sum(v["rules"][f] for v in key.values()) for f in JUDGED})


def kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x in ("0", "1") and y in ("0", "1")]
    if not pairs:
        return float("nan"), 0
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pa, pb = sum(x == "1" for x, _ in pairs) / n, sum(y == "1" for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, n


def score(fa, fb):
    key = json.load(open(ROOT / "results" / "kappa_key.json"))
    A = {r["run_id"]: r for r in csv.DictReader(open(fa))}
    B = {r["run_id"]: r for r in csv.DictReader(open(fb))}
    ids = sorted(set(A) & set(B) & set(key))
    print(f"{'flaw':14} {'A vs B':>12} {'A vs rule':>12} {'B vs rule':>12}")
    for fl in JUDGED:
        rule = [str(key[i]["rules"][fl]) for i in ids]
        a, b = [A[i][fl].strip() for i in ids], [B[i][fl].strip() for i in ids]
        ka, na = kappa(a, b)
        kr1, _ = kappa(a, rule)
        kr2, _ = kappa(b, rule)
        print(f"{fl:14} {ka:8.2f} n={na:<3} {kr1:8.2f}     {kr2:8.2f}")
    print("Pre-registered bar: kappa >= 0.6 between coders and between each coder and the rule.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--score":
        score(sys.argv[2], sys.argv[3])
    else:
        make()
