#!/usr/bin/env bash
# Bring back an old run that was zipped out of the repo.
#
#   bash scripts/fetch_run.sh                         # list the archives
#   bash scripts/fetch_run.sh qwen35-9b_acm_353104    # one or more names, or "all"
#
# Archives are files on the GitHub release "run-archive". Each one is checked against
# archive/MANIFEST.tsv, then extracted to its original paths under runs/ and logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
M=archive/MANIFEST.tsv
URL="${ARCHIVE_URL:-https://github.com/vitthal-bhandari/benchmarking-code-llms/releases/download/run-archive}"
if [ $# -eq 0 ]; then
  awk -F'\t' '!/^#/ && $1!="archive" {printf "%8.1f MB  %5d files  %s\n", $4/1e6, $2, $1}' "$M"; exit 0
fi
[ "$1" = all ] && set -- $(awk -F'\t' '!/^#/ && $1!="archive" {print $1}' "$M")
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
for n in "$@"; do
  want=$(awk -F'\t' -v n="$n" '$1==n {print $5}' "$M")
  [ -n "$want" ] || { echo "not in $M: $n" >&2; exit 1; }
  f="archive/$n.tar.xz"
  if [ ! -f "$f" ]; then curl -fL --retry 3 -o "$f.part" "$URL/$n.tar.xz"; mv "$f.part" "$f"; fi
  [ "$(sum "$f")" = "$want" ] || { echo "checksum does not match: $f" >&2; exit 1; }
  tar -xJkf "$f" 2>/dev/null || tar -xJf "$f" --skip-old-files    # keep any file that is already there
  echo "restored $n"
done
