"""Steps per task, time per step and what a lower step limit would lose, from saved trajectories.

  python scripts/analyze_step_time.py runs/<run> [runs/<run> ...]

Model time = reply timestamp minus the message before it; tool time = tool result minus the reply.
"""
import glob, json, os, statistics as st, sys


def resolved_ids(run):
    out = set()
    for r in glob.glob(f"logs/apptainer_eval/{run}/*/report.json"):
        iid = r.split("/")[-2]
        d = json.load(open(r))
        if d.get(iid, d).get("resolved"):
            out.add(iid)
    return out or None


def load(run_dir):
    rows = []
    for f in glob.glob(f"{run_dir}/*/*.traj.json"):
        try:
            t = json.load(open(f))
        except Exception:
            continue
        iid, steps, model, tool, pt, ct, prev, first = f.split("/")[-2], 0, 0.0, 0.0, [], 0, None, None
        for m in t["messages"]:
            e = m.get("extra") or {}
            ts = e.get("timestamp")
            if m.get("role") == "assistant":
                steps += 1
                u = (e.get("response") or {}).get("usage") or {}
                pt.append(u.get("prompt_tokens") or 0)
                ct += u.get("completion_tokens") or 0
                if ts and prev:
                    model += ts - prev
            elif ts and prev and m.get("role") == "tool":
                tool += ts - prev
            if ts:
                first, prev = first or ts, ts
        calls = t["info"].get("model_stats", {}).get("api_calls") or steps
        rows.append(dict(iid=iid, calls=calls, model=model, tool=tool, ptok=sum(pt) / max(len(pt), 1), steps=steps,
                         ctok=ct, start=first, end=prev, status=t["info"].get("exit_status")))
    return rows


if __name__ == "__main__":
    for d in sys.argv[1:]:
        d = d.rstrip("/")
        R = load(d)
        if not R:
            print(d, "no trajectories"); continue
        run, n = os.path.basename(d), len(R)
        c = sorted(r["calls"] for r in R)
        S = sum(r["steps"] for r in R)
        print(f"\n{run}  tasks={n}")
        print(f"  steps: mean {st.mean(c):.0f}  median {st.median(c):.0f}  p90 {c[int(.9 * (n - 1))]}  max {c[-1]}  "
              f">150: {sum(x > 150 for x in c)}  >250: {sum(x > 250 for x in c)}  >=500: {sum(x >= 500 for x in c)}")
        print(f"  share of all steps spent past step 250: {sum(max(0, x - 250) for x in c) / sum(c):.0%}")
        print(f"  per step: model {sum(r['model'] for r in R) / S:.1f}s  tool {sum(r['tool'] for r in R) / S:.1f}s  "
              f"prompt {sum(r['ptok'] * r['steps'] for r in R) / S / 1000:.1f}k tok  reply {sum(r['ctok'] for r in R) / S:.0f} tok")
        T = [(r["end"] - r["start"]) / 60 for r in R if r["start"]]
        print(f"  minutes per task: mean {st.mean(T):.0f}  median {st.median(T):.0f}  max {max(T):.0f}")
        ok = resolved_ids(run)
        if ok is not None:
            w = [r["calls"] for r in R if r["iid"] in ok]
            print(f"  solved {len(w)}: by step 100 {sum(x <= 100 for x in w)}, 150 {sum(x <= 150 for x in w)}, "
                  f"200 {sum(x <= 200 for x in w)}, 250 {sum(x <= 250 for x in w)}, 350 {sum(x <= 350 for x in w)}")
