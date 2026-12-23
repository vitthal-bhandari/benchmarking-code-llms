#!/usr/bin/env bash
# Commit a finished run, including the trajectory files.
#
#   bash scripts/commit_run.sh runs/qwen35-9b_acm_350424 [more dirs...]
#   bash scripts/commit_run.sh runs/qwen35-9b*_3504*
#
# The trajectories (*.traj.json, raw_messages.json) are committed as one zip per run,
# runs/<run>/trajectories.tar.xz: about 3 MB instead of 170 MB for 100 tasks.
# .gitignore keeps the loose files out. Unzip with: python3 scripts/traj.py unpack runs/<run>
# --sparse: the Klone/dumpling clones are sparse (runs/*/*/ excluded). Without it,
# git refuses those paths and the "|| true" below hides the refusal.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { echo "usage: commit_run.sh <run_dir> [...]" >&2; exit 1; }

n=0
for d in "$@"; do
  [ -d "$d" ] || { echo "skip (not a dir): $d" >&2; continue; }
  python3 scripts/traj.py pack "$d"      # stops here if the zip does not match the files
  git add --sparse "$d" 2>/dev/null || true
  t=$(ls "$d"/*/*.traj.json 2>/dev/null | wc -l | tr -d ' ')
  echo "  $(basename "$d"): $t traj files, zipped and staged"
  n=$((n+1))
done
git add --sparse logs/ 2>/dev/null || true
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -m "Add $n run(s): $(for d in "$@"; do basename "$d"; done | tr '\n' ' ')"
echo ">>> committed. push with: git push origin \$(git rev-parse --abbrev-ref HEAD)"
