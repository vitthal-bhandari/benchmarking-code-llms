#!/usr/bin/env python3
"""WRONG_ENV incident scan (Dec 17 2026).

The agent's shell ran on conda base Python 3.11, not the task's `testbed` env (see
report.md, "WRONG_ENV incident"). This scans the raw step outputs of every run that
kept raw_messages.json and measures how far the bug reached and what it did:

  * reach:   which runs show the base interpreter, missing modules, pip installs
  * tests:   how many test commands actually ran (printed a test summary) vs died on import
  * cost:    share of steps spent fixing the environment
  * bias:    the same numbers per arm, to see whether the bug favours one arm

  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 eval-venv/bin/python scripts/env_incident.py

Joins results/flaw_features.jsonl (run flaw_table.py first) for resolved/arm/code.
Writes results/env_incident.jsonl (one row per run x task).

  ... env_incident.py --ab     # pre-registered 20-task A/B (docs/preregistration_flaws.md, Amendment 2):
                               # fixed runs (runs/qwen35-9b-v2.1env_ab_*) vs the broken v2.1 s1-3 runs
"""
import collections, glob, json, re, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_v21 as av  # noqa: E402

ROOT = av.ROOT
BASE_PY = re.compile(r"/opt/miniconda3/(bin/python|lib/python3\.\d+)")
TESTBED_PY = re.compile(r"/opt/miniconda3/envs/testbed/(bin/python|lib/python3)")
MISSING = re.compile(r"No module named '?([A-Za-z0-9_\.]+)")
IMPORT_ERR = re.compile(r"ModuleNotFoundError|ImportError|numpy\.core\.multiarray failed|"
                        r"undefined symbol|incompatible with|requires Python")
PIP = re.compile(r"\b(pip3?|python3? -m pip|conda) install\b")
TEST_RUN = av.TEST_RUN
# a command that EXECUTES a test runner (TEST_RUN also matches `cat tests/runtests.py`, grep, ...)
TEST_EXEC = re.compile(r"(^|&&|;|\|)\s*(timeout \d+\s+)?(python3?\s+(-m\s+pytest|\S*runtests\.py|-m unittest|"
                       r"\S*manage\.py\s+test)|pytest\b|\./\S*runtests\.py)")
# a test command that actually ran prints one of these (also after `| grep OK|FAIL` or `| tail`)
TEST_SUMMARY = re.compile(r"^Ran \d+ tests? in [\d.]+s|^=+ .*\b(passed|failed|error|errors|no tests ran)\b.* in [\d.]+s"
                          r"|^\d+ (passed|failed)|^OK\b|^FAILED \(", re.M)
# test failed because of the interpreter/env: missing deps, or old repo code on Python 3.11 / new numpy
ENV_FAIL = re.compile(r"Django module not found|No module named '?(django|pytz|asgiref|sqlparse|erfa|numpy|hypothesis|"
                      r"extension_helpers|setuptools|astropy|jinja2|yaml|PIL|docutils)\b|has no attribute 'Mapping'|"
                      r"cannot pickle 'traceback'|numpy\._core|numpy\.core\.multiarray failed|ImportError while loading "
                      r"conftest|undefined symbol|incompatible with|requires Python|has no attribute 'Iterable'")
PYTEST_MISSING = re.compile(r"No module named '?pytest\b|pytest: command not found")
# the agent invoked the runner wrongly: these fail in the right env too
MISUSE = re.compile(r"doesn't declare an explicit app_label|No such file or directory|settings\.configure\(\)|"
                    r"DJANGO_SETTINGS_MODULE|expected str, bytes or os\.PathLike|error: argument|"
                    r"No module named '?tests?\.|No module named '?test_sqlite|Conflicting '.*' models")


def test_outcome(cmd, out, repo):
    if not TEST_EXEC.search(cmd):
        return None
    if TEST_SUMMARY.search(out):
        return "ran"
    if ENV_FAIL.search(out):
        return "env"
    if PYTEST_MISSING.search(out):
        return "pytest_django" if repo == "django" else "env"   # django testbed may lack pytest too
    if MISUSE.search(out):
        return "misuse"
    return "other"
FOUND_TESTBED = re.compile(r"envs/testbed/bin/python|activate testbed")


def scan(path, repo):
    steps = av.steps_of(json.load(open(path))["instance_messages"])
    r = dict(n_steps=len(steps), base_py=False, testbed_py=False, first_base=None, n_pip=0,
             pip_pkgs=[], missing=[], env_steps=0, n_test_cmd=0, n_test_ran=0, n_test_import_err=0,
             tests=collections.Counter(), first_test_ran=None,
             found_testbed=None, used_testbed_after=0)
    for i, s in enumerate(steps, 1):
        cmd, out = s["cmd"], s["out"][:40000]
        env = False
        if BASE_PY.search(out):
            r["base_py"] = True
            r["first_base"] = r["first_base"] or i
        if TESTBED_PY.search(out):
            r["testbed_py"] = True
        if PIP.search(cmd):
            r["n_pip"] += 1; env = True
            r["pip_pkgs"] += [p for p in re.findall(r"install\s+(?:-[-\w=]+\s+)*([^\s;&|]+(?:\s+[^\s\-;&|][^\s;&|]*)*)", cmd)][:3]
        for m in MISSING.findall(out):
            r["missing"].append(m.split(".")[0]); env = True
        if IMPORT_ERR.search(out):
            env = True
        if FOUND_TESTBED.search(cmd):
            if r["found_testbed"] is None:
                r["found_testbed"] = i
            r["used_testbed_after"] += 1
        oc = test_outcome(cmd, out, repo)
        if oc:
            r["n_test_cmd"] += 1
            r["tests"][oc] += 1
            r["n_test_ran"] += oc == "ran"
            r["n_test_import_err"] += oc == "env"
            if oc == "ran" and r["first_test_ran"] is None:
                r["first_test_ran"] = i
        r["env_steps"] += env
    r["missing"] = sorted(set(r["missing"]))
    return r


def main():
    feats = {}
    for line in open(ROOT / "results/flaw_features.jsonl"):
        d = json.loads(line)
        feats[(d["run"], d["task"])] = d
    rows = []
    for p in sorted(glob.glob(str(ROOT / "runs/*/*/raw_messages.json"))):
        run, task = p.split("/")[-3], p.split("/")[-2]
        r = scan(p, task.split("__")[0])
        f = feats.get((run, task), {})
        r.update(run=run, task=task, repo=task.split("__")[0], group=f.get("group"), arm=f.get("arm"),
                 seed=f.get("seed"), res=f.get("res"), code=f.get("code"), empty=f.get("empty"),
                 tested_after=f.get("tested_after"), via=f.get("via"))
        rows.append(r)
    with open(ROOT / "results/env_incident.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    report(rows)


def pct(a, b):
    return f"{100 * a / b:4.0f}%" if b else "   -"


def report(rows):
    print("REACH: every run with raw messages, grouped by run")
    print(f"{'run':48} {'n':>3} {'basePy':>6} {'tbPy':>5} {'pip':>5} {'miss':>5} {'testRan/cmd':>12} {'envShare':>8}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["run"]].append(r)
    for run, rs in by.items():
        n = len(rs)
        tc = sum(x["n_test_cmd"] for x in rs); tr = sum(x["n_test_ran"] for x in rs)
        es = sum(x["env_steps"] for x in rs) / max(1, sum(x["n_steps"] for x in rs))
        print(f"{run[:48]:48} {n:3} {pct(sum(x['base_py'] for x in rs), n):>6} {pct(sum(x['testbed_py'] for x in rs), n):>5} "
              f"{pct(sum(x['n_pip'] > 0 for x in rs), n):>5} {pct(sum(bool(x['missing']) for x in rs), n):>5} "
              f"{tr:5}/{tc:<6} {es:8.2f}")

    v21 = [r for r in rows if r["group"] == "qwen-64k-v2.1"]
    print("\nBIAS: Qwen 64k v2.1, per arm (297 runs each)")
    print(f"{'arm':10} {'res':>5} {'envShare':>8} {'envSteps':>8} {'anyTestRan':>10} {'testRan/cmd':>12} {'envDied':>8} {'pyDj':>5} {'misuse':>6} "
          f"{'res|ran':>8} {'res|noRan':>9} {'foundTB':>7}")
    for arm in ("none", "summarize", "acm", "mask"):
        rs = [r for r in v21 if r["arm"] == arm]
        if not rs:
            continue
        ran = [r for r in rs if r["n_test_ran"] > 0]; nor = [r for r in rs if r["n_test_ran"] == 0]
        tc = sum(x["n_test_cmd"] for x in rs); tr = sum(x["n_test_ran"] for x in rs)
        ti = sum(x["n_test_import_err"] for x in rs)
        pdj = sum(x["tests"]["pytest_django"] for x in rs); mu = sum(x["tests"]["misuse"] for x in rs)
        es = sum(x["env_steps"] for x in rs) / sum(x["n_steps"] for x in rs)
        print(f"{arm:10} {pct(sum(bool(r['res']) for r in rs), len(rs)):>5} {es:8.2f} {st.median(x['env_steps'] for x in rs):8.0f} "
              f"{pct(len(ran), len(rs)):>10} {tr:5}/{tc:<6} {pct(ti, tc):>8} {pct(pdj, tc):>5} {pct(mu, tc):>6} "
              f"{pct(sum(bool(r['res']) for r in ran), len(ran)):>8} {pct(sum(bool(r['res']) for r in nor), len(nor)):>9} "
              f"{pct(sum(r['found_testbed'] is not None for r in rs), len(rs)):>7}")

    print("\nBy repo (v2.1, all arms): missing modules and test runs")
    for repo in ("django", "astropy"):
        rs = [r for r in v21 if r["repo"] == repo]
        mods = collections.Counter(m for r in rs for m in r["missing"])
        tc = sum(x["n_test_cmd"] for x in rs); tr = sum(x["n_test_ran"] for x in rs)
        print(f"  {repo:8} runs={len(rs)} testRan/cmd={tr}/{tc} ({pct(tr, tc).strip()}) top missing: {mods.most_common(8)}")

    print("\nCODEBOOK x env burden (v2.1 failed runs): median env steps and share with a test that ran")
    codes = collections.defaultdict(list)
    for r in v21:
        if not r["res"]:
            codes[r["code"]].append(r)
    for c, rs in sorted(codes.items(), key=lambda kv: -len(kv[1])):
        print(f"  {str(c):22} n={len(rs):3} envSteps med={st.median(x['env_steps'] for x in rs):4.0f} "
              f"envShare={sum(x['env_steps'] for x in rs) / max(1, sum(x['n_steps'] for x in rs)):.2f} "
              f"anyTestRan={pct(sum(x['n_test_ran'] > 0 for x in rs), len(rs)).strip()}")

    print("\nAgents that found testbed themselves (v2.1): resolve rate")
    ft = [r for r in v21 if r["found_testbed"]]; nf = [r for r in v21 if not r["found_testbed"]]
    print(f"  found={len(ft)} res={pct(sum(bool(r['res']) for r in ft), len(ft)).strip()} "
          f"| not found={len(nf)} res={pct(sum(bool(r['res']) for r in nf), len(nf)).strip()}")


AB_TASKS = ROOT / "configs/env_ab_20.txt"
AB_GLOB = "qwen35-9b-v2.1env_ab_*"
CTL_GLOB = "qwen35-9b-v2.1envoff_ab_*"   # Amendment 3: broken env on the same hardware (dumpling)
# pre-registered (Amendment 2, written Dec 17 2026 before any fixed run)
AB_PRED = {"canary_ok": ">= 99%", "pip_runs": "<= 10% (from ~85%)", "missing_dep_runs": "<= 5%",
           "env_died_share": "<= 2% of executed test commands (from 11-17%)",
           "ran_share": "none >= 65% (from 42%)", "any_test_ran": "none 18% -> 35% (25-50)",
           "resolve_delta": "none +5 pts (-5..+15), summarize +3 (-7..+13); summarize-none gap stays > 0"}
DEP = {"pytz", "asgiref", "sqlparse", "django", "erfa", "numpy", "extension_helpers", "hypothesis", "astropy"}


def ab():
    import glob as g
    tasks = set(AB_TASKS.read_text().split())
    rows = [json.loads(l) for l in open(ROOT / "results/env_incident.jsonl")]
    fixed_runs = sorted(Path(x).name for x in g.glob(str(ROOT / "runs" / AB_GLOB)))
    if not fixed_runs:
        print("no fixed A/B runs yet (runs/" + AB_GLOB + ")"); return
    # rescan the fixed and control runs (they may be newer than env_incident.jsonl)
    ctl_runs = sorted(Path(x).name for x in g.glob(str(ROOT / "runs" / CTL_GLOB)))
    fx, ctl = [], []
    for run in fixed_runs + ctl_runs:
        dest = ctl if run in ctl_runs else fx
        for t in sorted(tasks):
            p = ROOT / "runs" / run / t / "raw_messages.json"
            if not p.exists():
                continue
            r = scan(p, t.split("__")[0])
            pr = ROOT / "runs" / run / t / "env_probe.json"
            r.update(run=run, task=t, arm=av_arm(run),
                     canary=json.loads(pr.read_text()).get("ok") if pr.exists() else None)
            # per-task grader report, as analyze_v21.py does: local-eval-reports/<run>.json holds only the
            # last scoring split, so it undercounts any run that was scored in parallel jobs
            rep = ROOT / "logs" / "apptainer_eval" / run / t / "report.json"
            scored_run = (ROOT / "logs" / "apptainer_eval" / run).is_dir()
            if rep.exists():
                j = json.loads(rep.read_text()); r["res"] = bool(j.get(t, j).get("resolved"))
            else:
                r["res"] = False if scored_run else None   # scored run, no report: empty patch
            dest.append(r)
    br = [r for r in rows if r["group"] == "qwen-64k-v2.1" and r["task"] in tasks]
    print("pre-registered:", json.dumps(AB_PRED, indent=1))
    print(f"\n{'arm':10} {'env':7} {'n':>4} {'canary':>7} {'pipRuns':>7} {'depMiss':>7} {'envDied':>7} "
          f"{'ran/exec':>9} {'anyRan':>6} {'res':>6}")
    for arm in ("none", "summarize"):
        for name, rs in (("broken", [r for r in br if r["arm"] == arm]), ("brk-dl", [r for r in ctl if r["arm"] == arm]),
                         ("fixed", [r for r in fx if r["arm"] == arm])):
            if not rs:
                continue
            n = len(rs)
            ex = sum(r["n_test_cmd"] for r in rs)
            scored = [r for r in rs if r["res"] is not None]
            can = [r for r in rs if r.get("canary") is not None]
            print(f"{arm:10} {name:7} {n:4} {pct(sum(bool(r['canary']) for r in can), len(can)):>7} "
                  f"{pct(sum(r['n_pip'] > 0 for r in rs), n):>7} {pct(sum(bool(DEP & set(r['missing'])) for r in rs), n):>7} "
                  f"{pct(sum(r['n_test_import_err'] for r in rs), ex):>7} {pct(sum(r['n_test_ran'] for r in rs), ex):>9} "
                  f"{pct(sum(r['n_test_ran'] > 0 for r in rs), n):>6} {pct(sum(bool(r['res']) for r in scored), len(scored)):>6}")
    print("\nbroken = Tillicum v2.1 seeds 1-3 on the same 20 tasks (3 runs per task); brk-dl = broken env on the "
          "fixed runs' hardware (Amendment 3), seed 1: fixed vs brk-dl is the same-hardware effect, brk-dl vs broken "
          "is the hardware check. fixed = 1 seed. 20 flip tasks are "
          "not a random sample of the 99: read the resolve delta as direction, not size.")


def av_arm(run):
    for a in ("summarize", "mask", "acm", "none"):
        if f"_{a}_" in run or f"_{a}-" in run:
            return a


if __name__ == "__main__":
    ab() if "--ab" in sys.argv else main()
