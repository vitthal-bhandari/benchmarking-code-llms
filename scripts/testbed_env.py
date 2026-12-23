"""Run the agent's shell in the task's `testbed` conda env, and prove it (Dec 17 2026).

The bug (report.md, "WRONG_ENV incident"): mini-swe-agent runs each command as
`singularity exec --contain --cleanenv --fakeroot ... bash -c CMD` and relies on
BASH_ENV=/root/.bashrc to run the image's `conda activate testbed`. If that file is not
visible in the container, bash silently skips it and every command runs on conda's base
Python 3.11. The grader is unaffected: its eval script activates testbed itself.

The fix does what the grader does, without depending on HOME: write the same activation
line to a file outside HOME inside the (persistent, writable) sandbox and point BASH_ENV
at it. bash skips an unreadable BASH_ENV file without a word (that is the original bug),
so the testbed PATH and conda variables are also set directly, and the activation file
exports a marker so the probe can tell whether it was sourced. Then a canary asks the
shell which Python it runs and stops the task if it is not testbed.

No dependencies, so the oracle check (scripts/env_oracle.py) imports the same code that
production runs (scripts/run_memory_swebench.py).
"""
from __future__ import annotations

import os
import re

TESTBED_PREFIX = "/opt/miniconda3/envs/testbed"
# the line SWE-bench's images put in /root/.bashrc, plus a marker the probe reads
ACTIVATE_LINE = ("source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed"
                 " && export SWE_TESTBED_SOURCED=1")
# what `conda activate testbed` sets, for when BASH_ENV is skipped
FALLBACK_ENV = {
    "PATH": f"{TESTBED_PREFIX}/bin:/opt/miniconda3/condabin:/opt/miniconda3/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "CONDA_PREFIX": TESTBED_PREFIX,
    "CONDA_DEFAULT_ENV": "testbed",
}
ACTIVATE_FILE = "/opt/swe_activate_testbed.sh"   # /opt is in the image, never a bind mount

# Second bug (Dec 19 2026): apptainer mounts the host's /etc/localtime into the container. In these
# images that path is a link to /usr/share/zoneinfo/Etc/UTC, so the mount lands on the UTC file and
# "UTC" becomes Seattle time (date tests are 8 h off, e.g. matplotlib-22871). Docker has no such mount.
CLOCK_ARGS = ["--no-mount", "/etc/localtime"]

PROBE = ('echo "HOME=$HOME"; echo "HOME_LS=$(ls -A "$HOME" 2>&1 | tr "\\n" " ")"; '
         'echo "BASHRC=$(if [ -f /root/.bashrc ]; then head -c 300 /root/.bashrc | tr "\\n" ";"; else echo MISSING; fi)"; '
         'echo "BASH_ENV=${BASH_ENV:-}"; echo "SOURCED=${SWE_TESTBED_SOURCED:-0}"; echo "PY=$(command -v python)"; echo "UTC=$(TZ=UTC date +%z)"; '
         'echo "PREFIX=$(python -c \'import sys; print(sys.prefix)\' 2>&1)"')


def check_flags(replay: bool, fix: bool) -> None:
    """A replay re-runs a broken-env source run's commands and expects the same outputs."""
    if replay and fix:
        raise SystemExit("REPLAY_MANIFEST and TESTBED_ENV=1 cannot be combined: replay sources ran in "
                         "the broken env, so a fixed env changes every prefix output (see "
                         "docs/preregistration_flaws.md, Amendments).")


def activate_testbed(env) -> None:
    """Write the activation file into the sandbox and make every later command source it."""
    out = env.execute({"command": f"printf '%s\\n' '{ACTIVATE_LINE}' > {ACTIVATE_FILE} && cat {ACTIVATE_FILE}"})
    if out.get("returncode") != 0 or ACTIVATE_LINE not in out.get("output", ""):
        raise RuntimeError(f"could not write {ACTIVATE_FILE}: {out.get('output', '')[:300]}")
    env.config.env.update(FALLBACK_ENV)
    env.config.env["BASH_ENV"] = ACTIVATE_FILE
    env.config.exec_args = [*env.config.exec_args, *CLOCK_ARGS]   # a new list: never change a shared default


def probe(env) -> dict:
    out = env.execute({"command": PROBE}).get("output", "")
    p = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k in ("HOME", "HOME_LS", "BASHRC", "BASH_ENV", "SOURCED", "PY", "UTC", "PREFIX"):
                p[k.lower()] = v.strip()
    p["ok"] = p.get("prefix") == TESTBED_PREFIX and p.get("utc") == "+0000"
    return p


# Two more gaps against a normal Docker setup (Dec 22 2026, report.md "Failure analysis of 662057"):
#   KEEP_TMP=1     every command is its own `singularity exec --contain`, which gives it an empty /tmp, so files
#                  the agent wrote there were gone at its next command. Bind one host folder per task instead.
#   NO_INTERNET=1  the agent could read the original pull request online. With no network the container has only
#                  its own localhost. Model calls, image builds and grading run elsewhere and keep theirs.
NET_ARGS = ["--net", "--network", "none"]

ISOLATION_PROBE = """python - <<'PY'
import socket
def reach(host):
    try:
        socket.create_connection((host, 443), 5).close(); return 1
    except Exception:
        return 0
def local():
    try:
        a = socket.socket(); a.bind(("127.0.0.1", 0)); a.listen(1)
        socket.create_connection(a.getsockname(), 5).close(); return 1
    except Exception:
        return 0
try:
    routes = len(open("/proc/net/route").read().splitlines()) - 1
except Exception:
    routes = -1
print("ISO routes=%d web=%d local=%d" % (routes, reach("1.1.1.1") or reach("github.com"), local()))
PY"""


def isolate(env, no_internet: bool, tmp_dir: str | None) -> dict:
    """Turn on the internet block and/or the kept /tmp for every later command, then prove both work.
    tmp_dir: a private folder (tempfile.mkdtemp) that the caller deletes; /tmp is a folder inside it, so
    other users of the node cannot reach it even though /tmp itself is open to every user of the container.
    Raises if either does not: a task must not run believing it is isolated when it is not."""
    args = list(env.config.exec_args)
    if tmp_dir:
        inner = os.path.join(tmp_dir, "tmp")
        os.mkdir(inner)
        os.chmod(inner, 0o1777)     # what /tmp has everywhere
        args += ["--bind", f"{inner}:/tmp"]
    if no_internet:
        args += NET_ARGS
    env.config.exec_args = args     # a new list: never change a shared default
    got = {"no_internet": no_internet, "keep_tmp": bool(tmp_dir)}
    if tmp_dir:
        env.execute({"command": "echo kept > /tmp/.swe_tmp_check"})
        out = env.execute({"command": "cat /tmp/.swe_tmp_check; rm -f /tmp/.swe_tmp_check"})
        got["tmp_ok"] = out.get("output", "").strip() == "kept"
    if no_internet:
        out = env.execute({"command": ISOLATION_PROBE}).get("output", "")
        m = re.search(r"ISO routes=(-?\d+) web=(\d) local=(\d)", out)
        got["net"] = m.group(0) if m else out[-300:]
        got["net_ok"] = bool(m) and m.groups() == ("0", "0", "1")
    if not (got.get("tmp_ok", True) and got.get("net_ok", True)):
        raise RuntimeError(f"isolation check failed: {got}")
    return got


def canary(env, fixed: bool) -> dict:
    """Record which Python the agent's shell runs. With the fix on, a wrong env is fatal."""
    p = probe(env)
    if fixed and not p["ok"]:
        raise RuntimeError(f"env canary failed: agent shell runs {p.get('prefix')!r}, not {TESTBED_PREFIX}, or its UTC is off ({p})")
    return p
