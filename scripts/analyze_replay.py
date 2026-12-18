#!/usr/bin/env python3
"""Pre-registered analysis of the counterfactual replay (docs/preregistration_flaws.md).

Replay runs are named runs/replay_s{S}_k{K}_{cond}_<jobid>, where S is the A1 source seed,
K the sample (sampling seed 10+K), and cond is none-manifest (the flaw's rule from the onset
step) or none-norule (the same prefix, no rule). Scores come from logs/apptainer_eval.

For each flaw:
  rule_rate, control_rate   resolve rate over all (source run, sample) continuations
  recovered                 sum over source runs of (rule - control) mean resolve, in runs
  expected_ceiling          sum of p_solve over the same source runs (results/flaw_ceilings.json)
  share                     recovered / expected_ceiling   (pre-registered bar: >= 0.5)
  cost_ratio                rule / control mean tokens and wall seconds (bar: <= 1.5)
  p                         paired sign-flip permutation test over source runs (two-sided)

  python3 scripts/analyze_replay.py
"""
import collections, glob, json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load():
    manifests = {}
    for f in glob.glob(str(ROOT / "configs" / "replay" / "*.json")):
        m = json.load(open(f))
        seed = int(re.search(r"_s(\d)_", m["src_run"]).group(1))
        manifests[seed] = m["entries"]
    rows = []
    for d in glob.glob(str(ROOT / "runs" / "replay_s*_k*_none-*")):
        run = Path(d).name
        m = re.match(r"replay_s(\d)_k(\d+)_none-(manifest|norule)", run)
        if not m:
            continue
        s, k, cond = int(m.group(1)), int(m.group(2)), m.group(3)
        for task, e in manifests.get(s, {}).items():
            rp = ROOT / "logs" / "apptainer_eval" / run / task / "report.json"
            mt = ROOT / "runs" / run / task / "memory_trace.json"
            if not rp.exists() or not mt.exists():
                continue
            rep, tr = json.load(open(rp)), json.load(open(mt))
            rows.append(dict(src=s, k=k, cond="rule" if cond == "manifest" else "control", task=task,
                             flaw=e["flaw"], p_solve=e["p_solve"], res=bool(rep.get("resolved")),
                             infra=bool(rep.get("infra_failure")),
                             tok=(tr.get("total_prompt_tokens") or 0) + (tr.get("total_completion_tokens") or 0),
                             wall=tr.get("wall_seconds") or 0, via=tr.get("submit_via"),
                             events=tr.get("rule_events") or {}, div=(tr.get("replay") or {}).get("n_diverged")))
    return rows


def signflip(diffs, n=20000, rng=random.Random(0)):
    obs = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def main():
    rows = [r for r in load() if not r["infra"]]
    if not rows:
        print("no scored replay runs yet")
        return
    for flaw in ("LOOP", "UNTESTED", "CUT_OFF"):
        F = [r for r in rows if r["flaw"] == flaw]
        if not F:
            continue
        by = collections.defaultdict(lambda: {"rule": [], "control": []})
        for r in F:
            by[r["src"], r["task"]][r["cond"]].append(r)
        pairs = {key: v for key, v in by.items() if v["rule"] and v["control"]}
        mean = lambda X, f: sum(f(x) for x in X) / len(X)
        diffs = [mean(v["rule"], lambda x: x["res"]) - mean(v["control"], lambda x: x["res"]) for v in pairs.values()]
        exp = sum(v["rule"][0]["p_solve"] for v in pairs.values())
        R = [x for v in pairs.values() for x in v["rule"]]
        C = [x for v in pairs.values() for x in v["control"]]
        rec = sum(diffs)
        tok = mean(R, lambda x: x["tok"]) / max(1, mean(C, lambda x: x["tok"]))
        wall = mean(R, lambda x: x["wall"]) / max(1, mean(C, lambda x: x["wall"]))
        share = rec / exp if exp else float("nan")
        verdict = ("rule-fixable" if share >= 0.5 and max(tok, wall) <= 1.5 else
                   "rule-fixable but too costly" if share >= 0.5 else "needs learning (or a better rule)")
        print(f"\n## {flaw}: {len(pairs)} source runs, {len(R)} rule / {len(C)} control continuations")
        print(f"  resolve rate   rule {mean(R, lambda x: x['res']):.3f}   control {mean(C, lambda x: x['res']):.3f}")
        print(f"  recovered {rec:.1f} runs of an expected ceiling {exp:.1f}  -> share {share:.2f}  "
              f"(p = {signflip(diffs):.4f}, paired sign-flip over source runs)")
        print(f"  cost ratio rule/control: tokens {tok:.2f}, wall {wall:.2f}")
        print(f"  prefix divergence: median {sorted(x['div'] or 0 for x in R + C)[len(R + C) // 2]} outputs differ")
        ev = collections.Counter()
        for x in R:
            ev.update(x["events"])
        print(f"  rule events (rule arm): {dict(ev)}")
        print(f"  verdict (pre-registered bar: share >= 0.5 and cost <= 1.5x): {verdict}")


if __name__ == "__main__":
    main()
