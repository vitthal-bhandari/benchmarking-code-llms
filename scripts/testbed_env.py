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


def canary(env, fixed: bool) -> dict:
    """Record which Python the agent's shell runs. With the fix on, a wrong env is fatal."""
    p = probe(env)
    if fixed and not p["ok"]:
        raise RuntimeError(f"env canary failed: agent shell runs {p.get('prefix')!r}, not {TESTBED_PREFIX}, or its UTC is off ({p})")
    return p
