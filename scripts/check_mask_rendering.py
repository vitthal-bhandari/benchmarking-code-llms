"""Rendering check for the A4 `mask` arm against The Complexity Trap's released runs.

Replays each SWE-agent trajectory's unprocessed `history` through our
MemoryAgent._mask_observations (window 10) and string-compares every message with the
prompt SWE-agent logged at that step (`trajectory[i].messages`, after LastNObservations).

  # data: HF JetBrains-Research/the-complexity-trap,
  #   sweagent/local-Qwen3-32B_thinking-baseline_N_1_M_10-collect_reasoning.0-verified-500.tar.gz
  python scripts/check_mask_rendering.py <dir with extracted *.traj>   # needs mini-swe-agent
"""
import copy, glob, json, sys, types
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import memory_agent as ma

def ours(history_prefix, window=10):
    msgs = [{**copy.deepcopy(m), "extra": {}} for m in history_prefix]
    ag = types.SimpleNamespace(messages=msgs, mask_window=window, _n_masked=0)
    ma.MemoryAgent._mask_observations(ag)
    return msgs

tot = mism = steps = 0
for f in sorted(glob.glob(sys.argv[1] + "/**/*.traj", recursive=True)):
    t = json.load(open(f))
    hist = t["history"]
    for i, step in enumerate(t["trajectory"]):
        theirs = step["messages"]
        mine = ours(hist[:len(theirs)])
        steps += 1
        for a, b in zip(theirs, mine):
            tot += 1
            ca, cb = a["content"], b["content"]
            ca = ca if isinstance(ca, str) else ca[0]["text"]
            cb = cb if isinstance(cb, str) else cb[0]["text"]
            if ca != cb:
                mism += 1
                if mism <= 4:
                    print(f.split("/")[-1], "step", i, a["role"], a.get("message_type"), "\n  theirs:", repr(ca[:90]), "\n  ours:  ", repr(cb[:90]))
print(f"steps {steps}, messages compared {tot}, mismatches {mism}")
