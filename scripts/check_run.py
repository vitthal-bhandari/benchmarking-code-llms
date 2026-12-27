#!/usr/bin/env python3
"""Is a finished run valid, and did its memory arm act?   python3 scripts/check_run.py runs/<run> [...]
One line per run: finished tasks, switches, how tasks ended, and what summarize / mask / ACM did.
"""
import collections, json, sys
from pathlib import Path

SWITCHES = ("pass_reasoning", "seed_per_step", "any_tool_rule", "edit_tool")
for d in map(Path, sys.argv[1:]):
    T = [(p.parent.name, json.loads(p.read_text())) for p in sorted(d.glob("*/memory_trace.json"))]
    preds = json.loads((d / "preds.json").read_text()) if (d / "preds.json").exists() else {}
    if not T:
        print(f"{d.name}: no traces"); continue
    t, n = [x for _, x in T], len(T)
    off = sorted({k for x in t for k in SWITCHES if not x.get(k)} | {k for x in t for k, v in (x.get("harness_fixes") or {}).items() if not v})
    cap = {(x["context_cap"], x["summarize_at"]) for x in t}
    print(f"\n{d.name}\n  tasks {n} (in preds {len(preds)}, empty patch {sum(not (v.get('model_patch') or '').strip() for v in preds.values())})"
          f" | budget {cap} | switches off: {off or 'none'}")
    print(f"  ended by {dict(collections.Counter(str(x.get('submit_via')) for x in t))} | told to stop {sum(bool(x['stop_prompted']) for x in t)}"
          f" | calls per task {sum(x['n_tool_calls'] for x in t) / n:.0f} | peak {sum(x['peak_ctx_tokens'] for x in t) / n / 1000:.1f}K"
          f" (max {max(x['peak_ctx_tokens'] for x in t) / 1000:.1f}K) | minutes per task {sum(x['wall_seconds'] for x in t) / n / 60:.0f}")
    e = [y for x in t for y in x["edits"]]
    if e:
        print(f"  summaries {len(e)} in {sum(bool(x['edits']) for x in t)} tasks, {sum(y['tokens_before'] for y in e) / len(e) / 1000:.1f}K -> "
              f"{sum(y['tokens_after'] for y in e) / len(e) / 1000:.1f}K on average | unusable {sum(x.get('summary_parse_fail') or 0 for x in t)}"
              f" | under 200 tokens {sum(y['summary_tokens'] < 200 for y in e)}")
    if t[0]["policy"] == "mask":
        print(f"  outputs hidden {sum(x['n_masked'] for x in t)} in {sum(x['n_masked'] > 0 for x in t)} tasks")
    bad = [i for i, x in T if not x.get("submit_via")]
    if bad:
        print(f"  ended without submitting: {bad}")
