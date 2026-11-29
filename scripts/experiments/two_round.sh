#!/usr/bin/env bash
# Two-round benchmark. For every disk x dataset x index, one process bulk loads the dataset's first
# LOADNUM keys (fillFactor 1.0), then runs
#   round 1: insert -> lookup -> scan -> balanced
#   bulk insert of BULKINSERTNUM keys (default sized so the index holds 100M keys at round 2)
#   round 2: insert -> lookup -> scan -> balanced
# Inserts take the file's next keys, appended in order; lookups/scans sample from every key present
# when their phase starts. Every phase prints elapsed time, throughput, I/O stats, height and
# footprint. No buffer pool (disk only); the OS page cache is left as is.
#
# Settings (environment): DISKS, DATASETS, INDEXES, DATA_DIR, RESULTS_DIR (see lib/common.sh),
# LOADNUM (50M), INSERTNUM (10M), LOOKUPNUM (10M), SCANNUM (1M), SCANRANGE (10K), BALANCEDNUM (10M),
# BULKINSERTNUM (35M), BALANCED_RATIOS ("--insert 0.5 --lookup 0.2 --scan 0.3").
# Logs: RESULTS_DIR/two_round/<disk>/<dataset>/<index>.log
source "$(dirname "$0")/../lib/common.sh"

to_array DATASETS "${DATASETS:-fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64}"
to_array INDEXES "${INDEXES:-pocotree btree alex lipp pgm fitingtree}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
LOOKUPNUM="${LOOKUPNUM:-10000000}"
SCANNUM="${SCANNUM:-1000000}"
SCANRANGE="${SCANRANGE:-10000}"
BALANCEDNUM="${BALANCEDNUM:-10000000}"
BULKINSERTNUM="${BULKINSERTNUM:-35000000}"
to_array BALANCED_RATIOS "${BALANCED_RATIOS:---insert 0.5 --lookup 0.2 --scan 0.3}"
OUT="$RESULTS_DIR/two_round"

check_disks
check_datasets "${DATASETS[@]}"
BIN="$(build_variant default)" || exit 1

ROUND="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM balanced:$BALANCEDNUM)"
PHASES="$ROUND,insert:$BULKINSERTNUM,$ROUND"
start_experiment "$OUT" two_round "LOADNUM=$LOADNUM PHASES=$PHASES SCANRANGE=$SCANRANGE"
run_matrix "$BIN" "$OUT" --phases "$PHASES" "${BALANCED_RATIOS[@]}" --scanRange "$SCANRANGE"
finish "$OUT" two_round
