#!/usr/bin/env python3
"""Zip old runs out of the repo, one .tar.xz per run, checked file by file.

  python3 scripts/archive_old_runs.py plan             # which run goes where
  python3 scripts/archive_old_runs.py build [--jobs 4] # write archive/*.tar.xz and archive/MANIFEST.tsv
  python3 scripts/archive_old_runs.py verify           # every file in every archive against its git checksum

Archives are made from the files committed in REV (default HEAD), never from loose local files, and
each holds the run's folder, its score logs and its job logs under their original paths. To put a run
back, extract its archive at the repo root (scripts/fetch_run.sh does the download and the extraction).
"""
import argparse, collections, concurrent.futures as cf, hashlib, re, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "archive"
# The current setup: these stay in the repo, with their trajectories zipped in place (scripts/traj.py).
CURRENT = re.compile(r"^qwen35-9b-128k-v2\.1env-pc-rs-ss-hf(-tr|-tr-ed)?_(none|acm)_s\d_tillicum_(67615[012]|680117|680118|680340)$")
KEEP_EVAL = {"gold_strat100", "env_oracle_strat100"}      # environment checks for the 100 tasks in use


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True).stdout


def groups(rev):
    """archive name -> {path: (blob, size)}; the name None holds what stays in the repo."""
    files = {}
    for l in git("ls-tree", "-r", "-l", "-z", rev, "runs", "logs").decode().split("\0"):
        if l:
            meta, p = l.split("\t", 1)
            _, _, sha, size = meta.split()
            files[p] = (sha, int(size))
    traj = collections.Counter(p.split("/")[1] for p in files if p.startswith("runs/") and p.endswith(".traj.json"))
    runs = {p.split("/")[1] for p in files if p.startswith("runs/")}
    real = {r for r in runs if traj[r] and not CURRENT.match(r)}
    jobs = collections.defaultdict(set)
    for r in runs:
        m = re.search(r"_(\d{6})$", r)
        if m:
            jobs[m.group(1)].add(r)
    g = collections.defaultdict(dict)
    for p, v in files.items():
        q = p.split("/")
        if q[0] == "runs":
            r = q[1]
            name = None if CURRENT.match(r) else r if r in real else "small-and-aborted-runs"
        elif len(q) == 2:                                  # job logs
            m = re.search(r"(\d{6})", q[1])
            if m and any(CURRENT.match(r) for r in jobs.get(m.group(1), ())):
                name = None
            else:
                name = "job-logs"
        elif q[1] == "apptainer_eval":
            r = q[2]
            name = None if CURRENT.match(r) or r in KEEP_EVAL else r if r in real else "other-score-logs"
        else:
            name = None if q[1] in KEEP_EVAL else "other-score-logs"
        g[name][p] = v
    return g


def check(tar, want):
    """Every wanted file is in the archive with git's own checksum, and nothing else is."""
    seen, bad = set(), []
    with tarfile.open(tar, "r|xz") as t:
        for m in t:
            if not m.isfile():
                continue
            data = t.extractfile(m).read()
            sha = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            seen.add(m.name)
            if m.name not in want or want[m.name][0] != sha:
                bad.append(m.name)
    return bad + sorted(set(want) - seen)


def build(name, want, rev):
    dst = OUT / f"{name}.tar.xz"
    if not dst.exists() or check(dst, want):
        tmp = dst.with_suffix(".part")
        # read blobs in path order so a task's near-identical files sit next to each other
        paths = sorted(want)
        cat = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        with open(tmp, "wb") as f:
            xz = subprocess.Popen(["xz", "-6", "-T2", "-c"], stdin=subprocess.PIPE, stdout=f)
            with tarfile.open(fileobj=xz.stdin, mode="w|", format=tarfile.PAX_FORMAT) as t:
                for p in paths:
                    cat.stdin.write(want[p][0].encode() + b"\n"); cat.stdin.flush()
                    size = int(cat.stdout.readline().split()[2])
                    ti = tarfile.TarInfo(p); ti.size = size; ti.mode = 0o644
                    t.addfile(ti, cat.stdout)
                    cat.stdout.read(1)
            xz.stdin.close()
            if xz.wait():
                raise SystemExit(f"xz failed on {name}")
        cat.stdin.close(); cat.wait()
        tmp.rename(dst)
        bad = check(dst, want)
        if bad:
            raise SystemExit(f"{name}: {len(bad)} files differ, first {bad[:3]}")
    raw = sum(v[1] for v in want.values())
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    return name, len(want), raw, dst.stat().st_size, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "build", "verify"])
    ap.add_argument("--rev", default="HEAD"); ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    g = groups(a.rev)
    stay = g.pop(None, {})
    if a.cmd == "plan":
        for n, w in sorted(g.items(), key=lambda x: -sum(v[1] for v in x[1].values())):
            print(f"{sum(v[1] for v in w.values())/1e6:8.1f} MB {len(w):5d} files  {n}")
        print(f"stays: {len(stay)} files, {sum(v[1] for v in stay.values())/1e6:.1f} MB,",
              ", ".join(sorted({p.split('/')[1] for p in stay if p.startswith('runs/')})))
        return
    OUT.mkdir(exist_ok=True)
    if a.cmd == "verify":
        with cf.ProcessPoolExecutor(a.jobs * 2) as ex:
            res = dict(zip(g, ex.map(check, [OUT / f"{n}.tar.xz" for n in g], g.values())))
        bad = {k: v for k, v in res.items() if v}
        print(f"{len(res)} archives, {sum(map(len, g.values()))} files, {len(bad)} archives with a problem", bad or "")
        sys.exit(bool(bad))
    rows = []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f in cf.as_completed([ex.submit(build, n, w, a.rev) for n, w in g.items()]):
            rows.append(f.result()); print(f"{rows[-1][3]/1e6:7.2f} MB from {rows[-1][2]/1e6:7.1f} MB  {rows[-1][0]}", flush=True)
    rows.sort()
    rev = git("rev-parse", a.rev).decode().strip()
    (OUT / "MANIFEST.tsv").write_text(f"# built from commit {rev}\narchive\tfiles\traw_bytes\tbytes\tsha256\n"
                                      + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    print(f"{len(rows)} archives, {sum(r[1] for r in rows)} files, {sum(r[2] for r in rows)/1e9:.2f} GB -> {sum(r[3] for r in rows)/1e6:.0f} MB")


if __name__ == "__main__":
    main()
