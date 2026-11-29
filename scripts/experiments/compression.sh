#!/usr/bin/env bash
# Two-round benchmark of the compressed indexes under each key codec. The codec is a compile-time
# choice (cmake -DKEY_CODEC=...), so each codec is its own build:
#   FOR -> frame of reference + bit packing     DBP -> delta + bit packing
# For every codec x disk x dataset x index, one process bulk loads the dataset's first LOADNUM keys
# (fillFactor 1.0), then runs
#   round 1: insert -> lookup -> scan
#   bulk insert of BULKINSERTNUM keys (default 40M, so the index holds 100M keys at round 2)
#   round 2: insert -> lookup -> scan
# No buffer pool (disk only); the OS page cache is left as is.
#
# Settings (environment): CODECS ("FOR DBP"), DISKS, DATASETS, INDEXES, DATA_DIR, RESULTS_DIR (see
# lib/common.sh), LOADNUM (50M), INSERTNUM (10M), LOOKUPNUM (2M), SCANNUM (200K), SCANRANGE (10K),
# BULKINSERTNUM (40M).
# Logs: RESULTS_DIR/compression/<codec>/<disk>/<dataset>/<index>.log
source "$(dirname "$0")/../lib/common.sh"

to_array CODECS "${CODECS:-FOR DBP}"
to_array DATASETS "${DATASETS:-fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64 timestamp}"
to_array INDEXES "${INDEXES:-pocotreecompressed btreecompressed}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
LOOKUPNUM="${LOOKUPNUM:-2000000}"
SCANNUM="${SCANNUM:-200000}"
SCANRANGE="${SCANRANGE:-10000}"
BULKINSERTNUM="${BULKINSERTNUM:-40000000}"
OUT="$RESULTS_DIR/compression"

for codec in "${CODECS[@]}"; do
    case "$codec" in FOR|DBP) ;; *) die "unknown codec: $codec (expected FOR or DBP)";; esac
done
check_disks
check_datasets "${DATASETS[@]}"
declare -A BIN
for codec in "${CODECS[@]}"; do
    BIN[$codec]="$(build_variant "codec_${codec,,}" -DKEY_CODEC="$codec")" || exit 1
done

ROUND="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM)"
PHASES="$ROUND,insert:$BULKINSERTNUM,$ROUND"
start_experiment "$OUT" compression "CODECS=${CODECS[*]} LOADNUM=$LOADNUM PHASES=$PHASES SCANRANGE=$SCANRANGE"
for codec in "${CODECS[@]}"; do
    mkdir -p "$OUT/$codec" && : > "$OUT/$codec/failures.log"
    run_matrix "${BIN[$codec]}" "$OUT/$codec" --phases "$PHASES" --scanRange "$SCANRANGE"
    cat "$OUT/$codec/failures.log" >> "$OUT/failures.log" 2>/dev/null
done
finish "$OUT" compression
