#!/usr/bin/env bash
# Factor analysis of PoCo-Tree's split/redistribution design: how much each optimization adds to
# footprint and to insert, lookup and scan throughput. Configs are cumulative, each adding one
# optimization to the previous one, and each is its own build (the policies are compile-time
# CMake options, see CMakeLists.txt):
#   baseline              -DPOCO_SPLIT_POLICY=FULL           -DPOCO_REDISTRIBUTION=NONE
#   split_small_migrate   -DPOCO_SPLIT_POLICY=SMALL_MIGRATE  -DPOCO_REDISTRIBUTION=NONE
#   rebalance_adaptive    -DPOCO_SPLIT_POLICY=SMALL_MIGRATE  -DPOCO_REDISTRIBUTION=ADAPTIVE
# For every config x disk x dataset, one process bulk loads LOADNUM keys (fillFactor 1.0), then runs
#   round 1: insert -> lookup -> scan
#   bulk insert of BULKINSERTNUM keys
#   round 2: insert -> lookup -> scan
#
# Settings (environment): CONFIGS (default all three), DISKS, DATASETS, DATA_DIR, RESULTS_DIR (see
# lib/common.sh), LOADNUM (50M), INSERTNUM (10M), LOOKUPNUM (10M), SCANNUM (10M), SCANRANGE (10K),
# BULKINSERTNUM (35M).
# Logs: RESULTS_DIR/factor_analysis/<disk>/<dataset>/<config>.log
source "$(dirname "$0")/../lib/common.sh"

declare -A CFG_FLAGS=(
    [baseline]="-DPOCO_SPLIT_POLICY=FULL -DPOCO_REDISTRIBUTION=NONE"
    [split_small_migrate]="-DPOCO_SPLIT_POLICY=SMALL_MIGRATE -DPOCO_REDISTRIBUTION=NONE"
    [rebalance_adaptive]="-DPOCO_SPLIT_POLICY=SMALL_MIGRATE -DPOCO_REDISTRIBUTION=ADAPTIVE"
)
to_array CONFIGS "${CONFIGS:-baseline split_small_migrate rebalance_adaptive}"
to_array DATASETS "${DATASETS:-timestamp fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
LOOKUPNUM="${LOOKUPNUM:-10000000}"
SCANNUM="${SCANNUM:-10000000}"
SCANRANGE="${SCANRANGE:-10000}"
BULKINSERTNUM="${BULKINSERTNUM:-35000000}"
OUT="$RESULTS_DIR/factor_analysis"

for cfg in "${CONFIGS[@]}"; do
    [ -n "${CFG_FLAGS[$cfg]:-}" ] || die "unknown config: $cfg (choose from ${!CFG_FLAGS[*]})"
done
check_disks
check_datasets "${DATASETS[@]}"
declare -A BIN
for cfg in "${CONFIGS[@]}"; do
    to_array flags "${CFG_FLAGS[$cfg]}"
    BIN[$cfg]="$(build_variant "$cfg" "${flags[@]}")" || exit 1
done

ROUND="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM)"
PHASES="$ROUND,insert:$BULKINSERTNUM,$ROUND"
start_experiment "$OUT" factor_analysis "CONFIGS=${CONFIGS[*]} LOADNUM=$LOADNUM PHASES=$PHASES SCANRANGE=$SCANRANGE"
for cfg in "${CONFIGS[@]}"; do
    for disk in $DISKS; do
        for ds in "${DATASETS[@]}"; do
            mapfile -t key_args < <(phase_key_args "$ds")
            run_one "${BIN[$cfg]}" "$OUT/$(disk_tag "$disk")/$ds/$cfg.log" \
                "$disk/poco_factor_analysis_${ds}_${cfg}" "$OUT/failures.log" \
                --index pocotree "${key_args[@]}" --loadNum "$LOADNUM" --fillFactor 1.0 \
                --phases "$PHASES" --scanRange "$SCANRANGE"
        done
    done
done
finish "$OUT" factor_analysis
