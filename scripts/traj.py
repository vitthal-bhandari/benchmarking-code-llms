#!/usr/bin/env python3
"""Zip a run's trajectories for git, and unzip them for analysis.

  python3 scripts/traj.py pack   runs/<run> [...]   # writes runs/<run>/trajectories.tar.xz, checked
  python3 scripts/traj.py unpack runs/<run> [...]   # puts the files back; no arguments = every run

One 100-task run has 200 files and about 170 MB of trajectories (*.traj.json and raw_messages.json).
They repeat each other, so together they zip to about 3 MB. Git stores files separately and cannot
use that, so only the zip is committed. The loose files stay on disk and are ignored by git.
"""
import hashlib, io, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "trajectories.tar.xz"


def loose(run):
    return sorted([*run.glob("*/*.traj.json"), *run.glob("*/raw_messages.json")])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pack(run):
    files = loose(run)
    if not files:
        return print(f"  {run.name}: no trajectories")
    dst, tmp = run / NAME, run / (NAME + ".part")
    want = {}
    with tarfile.open(tmp, "w:xz", preset=6) as t:
        for f in files:
            data = f.read_bytes()
            rel = f.relative_to(run).as_posix()
            want[rel] = sha(data)
            ti = tarfile.TarInfo(rel); ti.size = len(data); ti.mode = 0o644
            t.addfile(ti, io.BytesIO(data))
    with tarfile.open(tmp, "r|xz") as t:
        got = {m.name: sha(t.extractfile(m).read()) for m in t}
    if got != want:
        raise SystemExit(f"{run.name}: the zip does not match the files, kept as {tmp}")
    tmp.replace(dst)
    print(f"  {run.name}: {len(files)} files, {sum(f.stat().st_size for f in files)/1e6:.0f} MB -> {dst.stat().st_size/1e6:.1f} MB")


def unpack(run):
    if not (run / NAME).exists():
        return print(f"  {run.name}: no {NAME}")
    n = 0
    with tarfile.open(run / NAME, "r|xz") as t:
        for m in t:
            p = run / m.name
            if not m.isfile() or run.resolve() not in p.resolve().parents:
                raise SystemExit(f"unexpected entry {m.name}")
            if p.exists():                      # never overwrite a file that is already there
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(t.extractfile(m).read()); n += 1
    print(f"  {run.name}: {n} files restored")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("pack", "unpack") or (sys.argv[1] == "pack" and len(sys.argv) < 3):
        sys.exit(__doc__)
    dirs = [Path(d) for d in sys.argv[2:]] or sorted(p.parent for p in (ROOT / "runs").glob(f"*/{NAME}"))
    for d in dirs:
        (pack if sys.argv[1] == "pack" else unpack)(d)
