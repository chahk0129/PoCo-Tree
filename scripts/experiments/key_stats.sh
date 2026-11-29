#!/usr/bin/env bash
# Per-level key stats (benchmark --keyStatsAfter: nodes / pages / entries per tree level) for the
# B+-tree and PoCo-Tree, uncompressed and under each key codec, measured once the index holds 100M
# keys (right after the bulk insert):
#   uncompressed  pocotree, btree: two_round.sh's phases through its bulk insert (phase 5)
#   per codec     pocotreecompressed, btreecompressed: compression.sh's phases through its bulk
#                 insert (phase 4)
# Later phases are dropped. Lookup/scan phases don't change the tree, so they run with 1 op each
# (and --scanRange 1) to save time; they are kept so each phase's seed (42 + phase index) matches
# the full experiments. The balanced phase keeps its full count because its inserts change the tree.
#
# Settings (environment): CODECS ("FOR DBP"), DISKS, DATASETS, DATA_DIR, RESULTS_DIR (see
# lib/common.sh), LOADNUM (50M), and the phase sizes, matching the two experiments' defaults:
# INSERTNUM (10M), BALANCEDNUM (10M), BALANCED_RATIOS ("--insert 0.5 --lookup 0.2 --scan 0.3"),
# BULKINSERTNUM (35M, uncompressed), COMPRESSED_BULKINSERTNUM (40M).
# Logs: RESULTS_DIR/key_stats/<config>/<disk>/<dataset>/<index>.log, config = uncompressed | FOR | DBP
source "$(dirname "$0")/../lib/common.sh"

to_array CODECS "${CODECS:-FOR DBP}"
to_array DATASETS "${DATASETS:-timestamp books_800M_uint64 fb_200M_uint64 osm_cellids_800M_uint64}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
BALANCEDNUM="${BALANCEDNUM:-10000000}"
to_array BALANCED_RATIOS "${BALANCED_RATIOS:---insert 0.5 --lookup 0.2 --scan 0.3}"
BULKINSERTNUM="${BULKINSERTNUM:-35000000}"
COMPRESSED_BULKINSERTNUM="${COMPRESSED_BULKINSERTNUM:-40000000}"
OUT="$RESULTS_DIR/key_stats"

# two_round.sh's phases through the bulk insert; lookups/scans cut to 1 op
UNCOMPRESSED_ARGS=(--phases "insert:$INSERTNUM,lookup:1,scan:1,balanced:$BALANCEDNUM,insert:$BULKINSERTNUM"
                   "${BALANCED_RATIOS[@]}" --keyStatsAfter 5)
# compression.sh's phases through the bulk insert; lookups/scans cut to 1 op
COMPRESSED_ARGS=(--phases "insert:$INSERTNUM,lookup:1,scan:1,insert:$COMPRESSED_BULKINSERTNUM" --keyStatsAfter 4)

for codec in "${CODECS[@]}"; do
    case "$codec" in FOR|DBP) ;; *) die "unknown codec: $codec (expected FOR or DBP)";; esac
done
check_disks
check_datasets "${DATASETS[@]}"
declare -A BIN
BIN[uncompressed]="$(build_variant default)" || exit 1
for codec in "${CODECS[@]}"; do
    BIN[$codec]="$(build_variant "codec_${codec,,}" -DKEY_CODEC="$codec")" || exit 1
done

start_experiment "$OUT" key_stats "CODECS=${CODECS[*]} LOADNUM=$LOADNUM"
for cfg in uncompressed "${CODECS[@]}"; do
    if [ "$cfg" = uncompressed ]; then
        INDEXES=(pocotree btree); run_args=("${UNCOMPRESSED_ARGS[@]}")
    else
        INDEXES=(pocotreecompressed btreecompressed); run_args=("${COMPRESSED_ARGS[@]}")
    fi
    mkdir -p "$OUT/$cfg" && : > "$OUT/$cfg/failures.log"
    run_matrix "${BIN[$cfg]}" "$OUT/$cfg" "${run_args[@]}" --scanRange 1
    cat "$OUT/$cfg/failures.log" >> "$OUT/failures.log"
done
finish "$OUT" key_stats
