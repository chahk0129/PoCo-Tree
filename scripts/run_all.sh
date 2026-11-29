#!/usr/bin/env bash
# Runs every experiment in scripts/experiments/ in turn (or those named in EXPERIMENTS), passing the
# environment through -- e.g.
#   DISKS="/hdd/bench /ssd/bench" scripts/run_all.sh
#   EXPERIMENTS="two_round buffer_pool" DISKS=/ssd/bench scripts/run_all.sh
# Each experiment's settings and log layout are described at the top of its script; shared settings
# (DISKS, DATA_DIR, RESULTS_DIR, ...) in lib/common.sh. A failing experiment doesn't stop the rest.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ALL="bulkload insertload two_round buffer_pool compression scan_sensitivity factor_analysis redistribution max_pages_sweep key_stats"
read -r -a EXPS <<< "${EXPERIMENTS:-$ALL}"
for e in "${EXPS[@]}"; do
    [ -x "$HERE/experiments/$e.sh" ] || { echo "unknown experiment: $e (choose from $ALL)" >&2; exit 1; }
done
failed=()
for e in "${EXPS[@]}"; do
    "$HERE/experiments/$e.sh" || failed+=("$e")
done
[ ${#failed[@]} -eq 0 ] || { echo "experiments that exited with an error: ${failed[*]}" >&2; exit 1; }
