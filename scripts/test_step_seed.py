#!/usr/bin/env python3
"""Does SEED_PER_STEP send a new, repeatable seed at every agent step? No GPU: a fake model is patched in.
  python scripts/test_step_seed.py        # needs mini-swe-agent (agent-venv)
"""
import os, subprocess, sys, tempfile, json
from pathlib import Path

if len(sys.argv) == 1:   # parent: run each setting in its own process, since the flag is read at import
    def go(flag, seed, fmt=0):
        env = {**os.environ, "SEED_PER_STEP": flag, "PASS_REASONING": "1", "MSWEA_COST_TRACKING": "ignore_errors"}
        p = subprocess.run([sys.executable, __file__, seed, str(fmt)], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        return json.loads(p.stdout.strip().splitlines()[-1])
    checks = {
        "off: seed 1 at every step, as before": go("0", "1")["seeds"] == [1, 1, 1, 1],
        "on: seed changes every step": go("1", "1")["seeds"] == [1000001, 1000002, 1000003, 1000004],
        "on: same run gives the same seeds again": go("1", "1") == go("1", "1"),
        "on: base seed 2 never overlaps": go("1", "2")["seeds"][0] == 2000001,
        "on: a step after a format error gets a new seed": len(set(go("1", "1", 1)["seeds"])) == 5,
        "on without SEED: refuses to start": go("1", "none")["error"].startswith("SEED_PER_STEP=1 needs SEED"),
        "trace records it": go("1", "1")["trace"] == [1, True, True] and go("0", "1")["trace"] == [1, False, True],
    }
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    sys.exit(not all(checks.values()))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import litellm
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model
import memory_agent as ma

seeds, fmt = [], int(sys.argv[2])
def fake(**kw):
    seeds.append(kw.get("seed"))
    n = len(seeds)
    msg = {"role": "assistant", "content": "", "reasoning_content": f"thought {n}"}
    if not (fmt and n == 2):   # with fmt=1 the second reply has no tool call: a format error
        name, args = ("submit_patch", {}) if n == 4 + fmt else ("bash", {"command": f"echo {n}"})
        msg["tool_calls"] = [{"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
    return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": msg}], model="fake",
                                 usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
litellm.completion = fake
cfg = get_config_from_spec("swebench.yaml")
kw = {"max_tokens": 1000, **({} if sys.argv[1] == "none" else {"seed": int(sys.argv[1])})}
model = get_model(config={**cfg.get("model", {}), "model_name": "hosted_vllm/fake", "model_kwargs": kw})
d = tempfile.mkdtemp()
try:
    a = ma.MemoryAgent(model, LocalEnvironment(cwd=d), memory_policy="none", harness="v2.1", context_cap=131072,
                       summarize_at=124518, **cfg.get("agent", {}))
except AssertionError as e:
    print(json.dumps({"error": str(e)})); sys.exit()
a.run("fix the bug")
a.save(Path(d) / "t.traj.json", {"info": {}})
t = json.loads((Path(d) / "memory_trace.json").read_text())
print(json.dumps({"seeds": seeds, "trace": [t["seed"], t["seed_per_step"], t["pass_reasoning"]]}))
