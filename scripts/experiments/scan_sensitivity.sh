#!/usr/bin/env bash
# Scan-range sensitivity. For every disk x dataset x index, one process bulk loads the dataset's
# first LOADNUM keys (fillFactor 1.0), then runs
#   SCANNUM scans at each range in SCAN_RANGES
#   insert of INSERTNUM keys (the file's next keys, appended in order)
#   SCANNUM scans at each range in SCAN_RANGES again
# Scans start at keys sampled from every key present when their phase starts; each scan phase's
# summary reports its range. No buffer pool (disk only); the OS page cache is left as is.
#
# Settings (environment): DISKS, DATASETS, INDEXES, DATA_DIR, RESULTS_DIR (see lib/common.sh),
# LOADNUM (50M), INSERTNUM (50M), SCANNUM (10K scans per range),
# SCAN_RANGES ("100 1000 10000 100000 1000000").
# Logs: RESULTS_DIR/scan_sensitivity/<disk>/<dataset>/<index>.log
source "$(dirname "$0")/../lib/common.sh"

to_array DATASETS "${DATASETS:-fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64}"
to_array INDEXES "${INDEXES:-pocotree btree alex lipp pgm fitingtree}"
to_array SCAN_RANGES "${SCAN_RANGES:-100 1000 10000 100000 1000000}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-50000000}"
SCANNUM="${SCANNUM:-10000}"
OUT="$RESULTS_DIR/scan_sensitivity"

check_disks
check_datasets "${DATASETS[@]}"
BIN="$(build_variant default)" || exit 1

scan_phases=()
for range in "${SCAN_RANGES[@]}"; do scan_phases+=("scan:$SCANNUM@$range"); done
SCANS="$(join_phases "${scan_phases[@]}")"
PHASES="$SCANS,insert:$INSERTNUM,$SCANS"
start_experiment "$OUT" scan_sensitivity "LOADNUM=$LOADNUM PHASES=$PHASES"
run_matrix "$BIN" "$OUT" --phases "$PHASES"
finish "$OUT" scan_sensitivity
