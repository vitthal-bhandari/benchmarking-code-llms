#!/usr/bin/env python3
"""Env oracle: does the agent's shell run tests the way the grader does? (Dec 17 2026)

The grader is the oracle. For each task we run the grader's OWN eval script inside the
agent's EXACT shell (mini-swe-agent's singularity exec, same flags, same env), with the
grader's two env lines removed (`source .../activate`, `conda activate testbed`) and its
`pip install -e .` removed, so the script uses whatever Python the agent's shell gives:

  1. unpatched repo  -> FAIL_TO_PASS tests must FAIL
  2. gold patch      -> SWE-bench's own get_eval_report must say resolved

Both, in both repos, means the agent's shell is equivalent to the grader's for testing.
Run in two modes: `broken` (what every run so far used) and `fixed` (TESTBED_ENV=1, the
same testbed_env.activate_testbed production calls). Expect broken to FAIL and fixed to
PASS; a broken PASS would mean the oracle cannot see the bug.

Part 0 prints the root-cause matrix on the first image: which exec flag hides the
image's /root/.bashrc.

Needs: singularity or apptainer on PATH (MSWEA_SINGULARITY_EXECUTABLE to override),
swebench >= 5 (dataset SWE-bench/SWE-bench_Verified carries eval_script), network or a
SIF dir. Uses mini-swe-agent's SingularityEnvironment when importable, else a line-for-
line copy of its execute().

  python scripts/env_oracle.py                       # 3 django + 2 astropy, both modes
  python scripts/env_oracle.py --modes fixed --ids django__django-11099
Writes results/env_oracle.json.

A whole task list, split over jobs and resumable (scripts/check_sample_env.sh submits it):
  python scripts/env_oracle.py --name strat100 --instance-file configs/verified_strat_100.txt --shard 0/10
  python scripts/env_oracle.py --name strat100 --instance-file configs/verified_strat_100.txt --report
--name runs the fixed shell only, writes one result per task to logs/env_oracle_<name>/<task>.json
and skips tasks that already have one. --report joins them with the real grader's verdict on the
same gold patches (logs/apptainer_eval/gold_<name>/) into results/env_oracle_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from testbed_env import TESTBED_PREFIX, activate_testbed, probe  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IDS = ["django__django-11099", "django__django-11133", "django__django-11179",
               "astropy__astropy-12907", "astropy__astropy-14309"]
# exactly what our agent runs used (mini-swe-agent 2.4.6 SingularityEnvironmentConfig + swebench.yaml)
MSWEA_EXEC_ARGS = ["--contain", "--cleanenv", "--fakeroot"]
MSWEA_ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off",
             "TQDM_DISABLE": "1", "BASH_ENV": "/root/.bashrc"}
EXE = os.getenv("MSWEA_SINGULARITY_EXECUTABLE") or shutil.which("singularity") or shutil.which("apptainer")


class Sandbox:
    """Line-for-line copy of minisweagent.environments.singularity.SingularityEnvironment
    (2.4.6): build a writable sandbox once, run each command as a fresh `exec ... bash -c`."""

    def __init__(self, image, exec_args, env, cwd="/testbed", timeout=60):
        self.config = type("C", (), {})()
        self.config.env, self.config.exec_args, self.config.cwd = dict(env), list(exec_args), cwd
        self.timeout = timeout
        for attempt in range(3):  # mini-swe-agent also retries the build 3 times
            self.sandbox_dir = Path(tempfile.gettempdir()) / f"envoracle-{uuid.uuid4().hex[:8]}"
            try:
                subprocess.run([EXE, "build", "--sandbox", str(self.sandbox_dir), image], check=True, capture_output=True)
                break
            except subprocess.CalledProcessError:
                shutil.rmtree(self.sandbox_dir, ignore_errors=True)
                if attempt == 2:
                    raise

    def execute(self, action, cwd="", timeout=None):
        cmd = [EXE, "--quiet", "exec", *self.config.exec_args, "--pwd", cwd or self.config.cwd]
        for k, v in self.config.env.items():
            cmd += ["--env", f"{k}={v}"]
        cmd += ["--writable", str(self.sandbox_dir), "bash", "-c", action["command"]]
        try:
            r = subprocess.run(cmd, text=True, timeout=timeout or self.timeout, encoding="utf-8",
                               errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            return {"output": r.stdout, "returncode": r.returncode}
        except subprocess.TimeoutExpired as e:
            return {"output": (e.output or b"").decode("utf-8", "replace") if isinstance(e.output, bytes)
                    else (e.output or ""), "returncode": -1}

    def cleanup(self):
        shutil.rmtree(self.sandbox_dir, ignore_errors=True)


def check_mswea_parity():
    """If mini-swe-agent is importable, confirm our copy uses its defaults."""
    try:
        from minisweagent.environments.singularity import SingularityEnvironmentConfig
    except Exception:  # noqa: BLE001
        return "mini-swe-agent not importable; using the in-file copy"
    d = SingularityEnvironmentConfig(image="x").exec_args
    assert d == MSWEA_EXEC_ARGS, f"mini-swe-agent exec_args changed: {d}"
    return f"mini-swe-agent default exec_args = {d} (matches)"


def image_for(row, sif_dir):
    img = row["image"]
    if sif_dir:
        sif = Path(sif_dir) / (img.split("/")[-1].replace(":", "_") + ".sif")
        if sif.exists():
            return str(sif)
    return "docker://docker.io/" + img if not img.startswith("docker.io/") else "docker://" + img


def strip_env_lines(script):
    """Remove the grader's own env setup so the script inherits the agent shell's Python."""
    out, dropped = [], []
    for line in script.splitlines():
        s = line.strip()
        if s in ("source /opt/miniconda3/bin/activate", "conda activate testbed") or \
                re.match(r"(python -m )?pip install\b.*\s(-e\s|\.$)", s):   # psf/requests uses `pip install .`
            dropped.append(s)
            continue
        out.append(line)
    return "\n".join(out) + "\n", dropped


def new_files(patch):
    """Paths a patch creates. The eval script cannot `git checkout` them away afterwards, and a
    second `git apply` of the same test patch refuses as a whole while they exist."""
    return re.findall(r"^diff --git a/\S+ b/(\S+)\nnew file mode", patch, re.M)


def restore_tests_cmd(row):
    """Undo the previous run's test patch. The eval script's own `git checkout <base> <files>` restores
    NOTHING when one of the files is new (git rejects the whole list), so the second `git apply` of the
    test patch fails and a correct fix looks wrong (sphinx-10673, django-16454). So: delete the new
    files, and check out the existing ones separately."""
    new = new_files(row["test_patch"])
    old = [f for f in re.findall(r"^diff --git a/\S+ b/(\S+)", row["test_patch"], re.M) if f not in new]
    cmd = ["cd /testbed"]
    if new:
        cmd.append("rm -f " + " ".join(new))
    if old:
        cmd.append(f"git -c safe.directory=/testbed checkout {row['base_commit']} -- " + " ".join(old))
    return " && ".join(cmd)


def trim(text):
    """Keep the test output. Before it the log is thousands of lines of `git show`."""
    i = text.find(">>>>> Start Test Output")
    return text[i:] if i >= 0 else "\n".join(text.splitlines()[-300:])


def run_eval(env, spec, row, patch, tag, logs, short=False):
    from swebench.harness.grading import get_eval_report
    from run_apptainer_eval import without_proxy
    script, dropped = strip_env_lines(without_proxy(spec.eval_script))
    (env.sandbox_dir / "opt" / "oracle_eval.sh").write_text(script)
    if patch:
        (env.sandbox_dir / "opt" / "gold.patch").write_text(patch)
        a = env.execute({"command": "cd /testbed && git apply -v /opt/gold.patch"}, timeout=120)
        if a["returncode"] != 0:
            return {"error": "gold patch did not apply", "out": a["output"][-500:]}
    t = time.time()
    c = env.execute({"command": restore_tests_cmd(row)}, timeout=120)
    if c["returncode"] != 0:
        return {"error": "could not restore the test files", "out": c["output"][-500:]}
    r = env.execute({"command": "bash /opt/oracle_eval.sh 2>&1"}, timeout=1800)
    log = logs / f"{row['instance_id']}.{tag}.log"
    log.write_text(r["output"])
    rep = get_eval_report(spec, {"instance_id": row["instance_id"], "model_name_or_path": "oracle",
                                 "model_patch": patch or ""}, str(log), True)[row["instance_id"]]
    if short:
        log.write_text(trim(r["output"]))
    ts = rep.get("tests_status") or {}
    f2p = ts.get("FAIL_TO_PASS", {})
    p2p = ts.get("PASS_TO_PASS", {})
    return {"resolved": rep.get("resolved", False), "f2p_pass": len(f2p.get("success", [])),
            "f2p_fail": len(f2p.get("failure", [])), "p2p_fail": len(p2p.get("failure", [])),
            "timed_out": r["returncode"] == -1, "seconds": round(time.time() - t), "dropped_lines": dropped, "log": str(log.relative_to(ROOT)),
            "python_in_log": next((ln for ln in r["output"].splitlines() if "/opt/miniconda3" in ln and "python" in ln), "")[:160]}


def oracle(row, spec, mode, sif_dir, logs, short=False):
    env = Sandbox(image_for(row, sif_dir), MSWEA_EXEC_ARGS, MSWEA_ENV)
    try:
        if mode == "fixed":
            activate_testbed(env)
        p = probe(env)
        base = run_eval(env, spec, row, None, f"{mode}.nogold", logs, short)
        gold = run_eval(env, spec, row, row["patch"], f"{mode}.gold", logs, short)
        # unpatched: some FAIL_TO_PASS test fails; gold: SWE-bench's own report says resolved
        ok = ("error" not in base and base["f2p_pass"] < len(spec.FAIL_TO_PASS) and gold.get("resolved", False))
        return {"probe": p, "nogold": base, "gold": gold, "oracle_pass": bool(ok)}
    finally:
        env.cleanup()


def root_cause(row, sif_dir):
    """Which exec flag hides the image's /root/.bashrc? One sandbox, five shells."""
    env = Sandbox(image_for(row, sif_dir), MSWEA_EXEC_ARGS, MSWEA_ENV)
    rows = {}
    try:
        for name, args in (("as_run: --contain --cleanenv --fakeroot", MSWEA_EXEC_ARGS),
                           ("no --contain", ["--cleanenv", "--fakeroot"]),
                           ("no --cleanenv", ["--contain", "--fakeroot"]),
                           ("--contain --cleanenv --fakeroot --no-home", MSWEA_EXEC_ARGS + ["--no-home"])):
            env.config.exec_args, env.config.env = args, dict(MSWEA_ENV)
            rows[name] = probe(env)
        env.config.exec_args, env.config.env = MSWEA_EXEC_ARGS, dict(MSWEA_ENV)
        activate_testbed(env)
        rows["as_run + fix (testbed_env.activate_testbed)"] = probe(env)
        # what is really in the image's /root? read it from the host side of the sandbox
        rc = env.sandbox_dir / "root" / ".bashrc"
        rows["image /root/.bashrc (host view of sandbox)"] = {
            "exists": rc.exists(), "content": rc.read_text()[:300] if rc.exists() else ""}
    finally:
        env.cleanup()
    return rows


def run_list(a, ids):
    """One shard of a long list, fixed shell only. One file per task, so shards never collide."""
    from swebench.harness.utils import load_swebench_dataset, make_test_spec
    logs = ROOT / "logs" / f"env_oracle_{a.name}"
    logs.mkdir(parents=True, exist_ok=True)
    k, n = (int(x) for x in a.shard.split("/"))
    ids = ids[k::n]
    print(check_mswea_parity())
    print(f"== {a.name} shard {a.shard}: {len(ids)} tasks")
    rows = {r["instance_id"]: r for r in load_swebench_dataset(a.dataset, "test", ids)}
    for iid in ids:
        out = logs / f"{iid}.json"
        if out.exists() and "error" not in json.loads(out.read_text()):
            print(f"  {iid:36} done already", flush=True)
            continue
        try:
            r = oracle(rows[iid], make_test_spec(rows[iid]), "fixed", a.sif_dir, logs, short=True)
        except Exception as e:  # noqa: BLE001
            err = (getattr(e, "stderr", None) or b"")
            r = {"probe": {}, "nogold": {}, "gold": {}, "oracle_pass": False,
                 "error": f"{type(e).__name__}: {str(e)[:300]} {err.decode('utf-8', 'replace')[-500:]}"}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=1))
        tmp.replace(out)                      # a preempted job never leaves half a result
        print(f"  {iid:36} {'PASS' if r['oracle_pass'] else 'FAIL'} {r.get('error', '')}", flush=True)


def report(a, ids):
    """Join the shell check with the real grader's verdict on the same gold patches."""
    logs, grader = ROOT / "logs" / f"env_oracle_{a.name}", ROOT / "logs" / "apptainer_eval" / f"gold_{a.name}"
    out, tail = {}, lambda p: p.read_text(errors="replace")[-3000:] if p.exists() else ""
    for iid in ids:
        j, g = logs / f"{iid}.json", grader / iid / "report.json"
        r = json.loads(j.read_text()) if j.exists() else None
        e = {"shell": "missing" if r is None else "error" if "error" in r else "pass" if r["oracle_pass"] else "fail",
             "grader": "missing"}
        if g.exists():
            gr = json.loads(g.read_text())
            e["grader"] = "error" if gr.get("reason") in ("pull_failed", "disk_full") else "pass" if gr.get("resolved") else "fail"
        why = [r["error"]] if e["shell"] == "error" else []
        if e["grader"] == "error":
            why.append("disk full while grading" if gr["reason"] == "disk_full" else
                       "image download: " + tail(grader / iid / "pull.log"))
        if why:
            e["why"] = why
        if e["shell"] in ("fail", "error"):
            e["shell_detail"] = r
            e["shell_gold_tail"] = tail(logs / f"{iid}.fixed.gold.log")
            e["shell_nogold_tail"] = tail(logs / f"{iid}.fixed.nogold.log")
        if e["grader"] == "fail":
            e["grader_tail"] = tail(grader / iid / "test_output.log")
        out[iid] = e
    dst = ROOT / "results" / f"env_oracle_{a.name}.json"
    dst.write_text(json.dumps(out, indent=1))
    for col in ("shell", "grader"):
        print(f"{col:7}", {v: sum(e[col] == v for e in out.values()) for v in ("pass", "fail", "error", "missing")})
    for iid, e in out.items():
        if (e["shell"], e["grader"]) != ("pass", "pass"):
            print(f"  {iid:36} shell={e['shell']:8} grader={e['grader']}")
            for w in e.get("why", []):
                print(f"      {' '.join(w.split())[-220:]}")
    print(f"wrote {dst.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", default=",".join(DEFAULT_IDS))
    ap.add_argument("--modes", default="broken,fixed")
    ap.add_argument("--sif-dir", default=os.environ.get("SWEBENCH_SIF_DIR", ""))
    ap.add_argument("--dataset", default="SWE-bench/SWE-bench_Verified")
    ap.add_argument("--skip-root-cause", action="store_true")
    ap.add_argument("--name", default="", help="run or report a whole task list under this name")
    ap.add_argument("--instance-file", default="configs/verified_strat_100.txt", help="used with --name")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th task starting at k")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    listed = (ROOT / a.instance_file).read_text().replace(",", "\n").split() if a.name else []
    if a.report:
        return report(a, listed) if a.name else sys.exit("--report needs --name")
    if not EXE:
        sys.exit("no singularity/apptainer on PATH (module load apptainer?)")
    if a.name:
        return run_list(a, listed)
    from swebench.harness.utils import load_swebench_dataset, make_test_spec
    ids = [i for i in a.ids.split(",") if i]
    rows = {r["instance_id"]: r for r in load_swebench_dataset(a.dataset, "test", ids)}
    logs = ROOT / "logs" / "env_oracle"
    logs.mkdir(parents=True, exist_ok=True)
    out = {"executable": EXE, "parity": check_mswea_parity(), "exec_args": MSWEA_EXEC_ARGS, "tasks": {}}
    print(out["parity"])
    if not a.skip_root_cause:
        try:
            out["root_cause"] = root_cause(rows[ids[0]], a.sif_dir)
        except Exception as e:  # noqa: BLE001
            out["root_cause"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        print(f"\n== root cause matrix on {ids[0]}")
        for k, v in out["root_cause"].items():
            print(f"  {k:48} {json.dumps(v)[:260]}")
    print(f"\n== oracle ({TESTBED_PREFIX} expected in fixed mode)")
    for iid in ids:
        spec = make_test_spec(rows[iid])
        for mode in a.modes.split(","):
            try:
                r = oracle(rows[iid], spec, mode, a.sif_dir, logs)
            except Exception as e:  # noqa: BLE001  (one bad image must not lose the other tasks)
                r = {"probe": {}, "nogold": {}, "gold": {}, "oracle_pass": False,
                     "error": f"{type(e).__name__}: {str(e)[:300]}"}
            out["tasks"].setdefault(iid, {})[mode] = r
            print(f"  {iid:28} {mode:6} prefix={r['probe'].get('prefix')!s:32} sourced={r['probe'].get('sourced')} "
                  f"nogold f2p {r['nogold'].get('f2p_pass')}/{len(spec.FAIL_TO_PASS)} | gold resolved={r['gold'].get('resolved')} "
                  f"(p2p_fail={r['gold'].get('p2p_fail')}) -> ORACLE {'PASS' if r['oracle_pass'] else 'FAIL'} {r.get('error', '')}", flush=True)
            (ROOT / "results" / "env_oracle.json").write_text(json.dumps(out, indent=1))
    verdict = {m: all(out["tasks"][i][m]["oracle_pass"] for i in ids) for m in a.modes.split(",")}
    print(f"\nVERDICT: {verdict}   (expected: broken False, fixed True)")


if __name__ == "__main__":
    main()
