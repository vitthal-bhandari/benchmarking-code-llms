#!/usr/bin/env python3
"""Stratified random sample of SWE-bench Verified, nested so it can be extended (Dec 17 2026).

Strata are repo x difficulty. Inside each stratum the tasks are shuffled and the i-th of n gets the
position (i + u) / n, with one random u per stratum. Sorting all 500 tasks by position gives an order
in which every prefix is close to proportional, and each task is equally likely to be in a prefix.
So the first 100 are the sample, and taking more of the same order extends it without redrawing.

  HF_DATASETS_OFFLINE=1 eval-venv/bin/python scripts/draw_verified_sample.py
Writes configs/verified_strat_order500.txt (the full order), configs/verified_strat_100.txt, and
configs/gold_strat100/preds.json (the reference patches as predictions, to test the grader itself).
"""
import collections
import json
import random
from pathlib import Path

from swebench.harness.utils import load_swebench_dataset

ROOT = Path(__file__).resolve().parent.parent
SEED, N = 20261217, 100

# Cannot pass in our setup even with the reference patch, so left out for every arm. The next task in
# the fixed order takes its place.
EXCLUDED = {"psf__requests-1766": "tests need the live site httpbin.org: rate limit and TLS errors (Dec 19 2026)"}

rows = sorted(load_swebench_dataset("SWE-bench/SWE-bench_Verified", "test"), key=lambda r: r["instance_id"])
assert len(rows) == 500
rng = random.Random(SEED)
strata = collections.defaultdict(list)
for r in rows:
    strata[(r["repo"], r["difficulty"])].append(r["instance_id"])
pos = []
for key in sorted(strata):
    ids, u = strata[key], rng.random()
    rng.shuffle(ids)
    pos += [((i + u) / len(ids), rng.random(), iid) for i, iid in enumerate(ids)]
order = [iid for _, _, iid in sorted(pos)]
(ROOT / "configs/verified_strat_order500.txt").write_text("\n".join(order) + "\n")
sample = [i for i in order if i not in EXCLUDED][:N]
(ROOT / f"configs/verified_strat_{N}.txt").write_text("\n".join(sample) + "\n")

by = {r["instance_id"]: r for r in rows}
gold = ROOT / f"configs/gold_strat{N}/preds.json"
gold.parent.mkdir(exist_ok=True)
gold.write_text(json.dumps({i: {"instance_id": i, "model_name_or_path": "gold", "model_patch": by[i]["patch"]}
                            for i in sample}, indent=1))
old = set((ROOT / "configs/mem_subset_99.txt").read_text().replace(",", "\n").split())
for f in ("repo", "difficulty"):
    full = collections.Counter(r[f] for r in rows)
    s100 = collections.Counter(by[i][f] for i in sample)
    print(f, {k: f"{s100[k]} (Verified {100 * v / 500:.1f}%)" for k, v in full.most_common()})
print(f"overlap with mem_subset_99: {len(old & set(sample))} of {N}")
