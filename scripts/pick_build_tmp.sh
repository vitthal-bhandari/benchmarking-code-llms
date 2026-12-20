# pick_build_tmp.sh — sourced by the Klone jobs. Sets BUILD_TMP to a private folder for
# unpacking container images (BUILD_TMP_LOCAL=1 if on the node's own disk), and removes it when the job ends.
#
# Unpacking one SWE-bench image writes tens of thousands of small files. On the shared
# /gscratch disk the matplotlib and xarray images took over 30 min each (Dec 18 2026), so
# use the compute node's own disk when it has room. Skipped: RAM-backed folders (they eat
# the job's memory) and disks where programs cannot run.
#   BUILD_TMP_BASES="/scr /tmp"   folders to try, in order
#   BUILD_TMP_MIN_GB=60           free space needed
_pick_build_tmp() {  # $1 = fallback folder on the shared disk
  local b d avail
  for b in ${BUILD_TMP_BASES:-${SLURM_TMPDIR:-} /scr /tmp}; do
    [ -d "$b" ] && [ -w "$b" ] || continue
    case "$(stat -f -c %T "$b" 2>/dev/null)" in tmpfs|ramfs) continue;; esac
    avail=$(df -Pk "$b" | awk 'NR==2 {print int($4 / 1048576)}')
    [ "${avail:-0}" -ge "${BUILD_TMP_MIN_GB:-60}" ] || continue
    d=$(mktemp -d "$b/${USER}_sweb_XXXXXX" 2>/dev/null) || continue
    if printf '#!/bin/sh\nexit 0\n' > "$d/x" && chmod +x "$d/x" && "$d/x" 2>/dev/null; then
      rm -f "$d/x"; BUILD_TMP="$d"; BUILD_TMP_LOCAL=1; echo ">>> unpacking images on the node's own disk: $d (${avail} GB free)"; return 0
    fi
    rm -rf "$d"
  done
  BUILD_TMP="$1/job_${SLURM_JOB_ID:-$$}"; BUILD_TMP_LOCAL=0
  rm -rf "$BUILD_TMP"; mkdir -p "$BUILD_TMP"
  echo ">>> no usable disk on the node, unpacking images on the shared disk: $BUILD_TMP (slow)"
}
_drop_build_tmp() { [ -n "${BUILD_TMP:-}" ] && { chmod -R u+rwX "$BUILD_TMP" 2>/dev/null; rm -rf "$BUILD_TMP"; }; return 0; }
