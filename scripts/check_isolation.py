#!/usr/bin/env python3
"""Do NO_INTERNET and KEEP_TMP work on this machine? Runs the production code (testbed_env.isolate) on one real
task image. No GPU and no model. Needs agent-venv and singularity or apptainer.
  python scripts/check_isolation.py [image.sif]     # default: the first image in $SWEBENCH_SIF_DIR
"""
import os, shutil, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minisweagent.environments.singularity import SingularityEnvironment
from testbed_env import ISOLATION_PROBE, activate_testbed, isolate, probe

sif_dir = os.environ.get("SWEBENCH_SIF_DIR") or f"/gpfs/scrubbed/{os.environ.get('USER')}/swebench_sif"
sif = sys.argv[1] if len(sys.argv) > 1 else str(sorted(Path(sif_dir).glob("*.sif"))[0])
print("image:", sif)
env = SingularityEnvironment(image=sif, cwd="/testbed", timeout=60, env={"BASH_ENV": "/root/.bashrc"})
activate_testbed(env)
print("before:", env.execute({"command": ISOLATION_PROBE})["output"].strip()[-200:], "(web=1 means the internet is open)")
base, bad = list(env.config.exec_args), 0
for name, net, keep in (("NO_INTERNET", True, False), ("KEEP_TMP", False, True), ("both", True, True)):
    env.config.exec_args = list(base)
    d = tempfile.mkdtemp(prefix="swe_agent_tmp_") if keep else None
    try:
        print("PASS", name, isolate(env, net, d))
        assert probe(env)["ok"], "testbed Python or UTC is wrong with the switch on"
        out = env.execute({"command": "cd /testbed && git status --short | wc -l && git rev-parse HEAD"})
        assert out["returncode"] == 0, out
    except Exception as e:  # noqa: BLE001
        bad = 1
        print("FAIL", name, type(e).__name__, str(e)[:600])
    finally:
        if d:
            shutil.rmtree(d, ignore_errors=True)
sys.exit(bad)
