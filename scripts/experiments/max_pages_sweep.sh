#!/usr/bin/env bash
# kMaxPages sensitivity sweep for PoCo-Tree. kMaxPages (max pages per node block, default 32) is a
# compile-time constant, so each value is its own build (-DPOCO_MAX_PAGES=N, see CMakeLists.txt);
# every binary is built before the first run, so a compile failure shows up right away. The other
# PoCo-Tree policies keep their defaults.
#
# Two workloads, the same as the experiments they are named after:
#   two_round        round = insert -> lookup -> scan -> balanced, SCANNUM_TR scans (1M),
#                    balanced ratios BALANCED_RATIOS
#   factor_analysis  round = insert -> lookup -> scan, SCANNUM_FA scans (10M), no balanced phase
# Both: bulk load LOADNUM keys (fillFactor 1.0), round 1, bulk insert of BULKINSERTNUM keys,
# round 2. Loop order is workload -> disk -> dataset -> kMaxPages, so each finished
# (workload, dataset) pair is a complete sweep. RESUME=1 picks up an interrupted sweep.
#
# Settings (environment): MAX_PAGES ("1 2 4 8 16 32 64 128"), WORKLOADS ("two_round factor_analysis"),
# DISKS, DATASETS, DATA_DIR, RESULTS_DIR, RESUME (see lib/common.sh), LOADNUM (50M),
# INSERTNUM (10M), LOOKUPNUM (10M), SCANRANGE (10K), BULKINSERTNUM (35M), SCANNUM_TR (1M),
# SCANNUM_FA (10M), BALANCEDNUM (10M), BALANCED_RATIOS ("--insert 0.5 --lookup 0.2 --scan 0.3").
# Logs: RESULTS_DIR/max_pages_sweep/<workload>/<disk>/<dataset>/max_pages_<N>.log
source "$(dirname "$0")/../lib/common.sh"

to_array MAX_PAGES "${MAX_PAGES:-1 2 4 8 16 32 64 128}"
to_array WORKLOADS "${WORKLOADS:-two_round factor_analysis}"
to_array DATASETS "${DATASETS:-timestamp fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
LOOKUPNUM="${LOOKUPNUM:-10000000}"
SCANRANGE="${SCANRANGE:-10000}"
BULKINSERTNUM="${BULKINSERTNUM:-35000000}"
SCANNUM_TR="${SCANNUM_TR:-1000000}"
SCANNUM_FA="${SCANNUM_FA:-10000000}"
BALANCEDNUM="${BALANCEDNUM:-10000000}"
to_array BALANCED_RATIOS "${BALANCED_RATIOS:---insert 0.5 --lookup 0.2 --scan 0.3}"
OUT="$RESULTS_DIR/max_pages_sweep"

for p in "${MAX_PAGES[@]}"; do
    [[ "$p" =~ ^[1-9][0-9]*$ ]] || die "bad kMaxPages value: $p"
done
for wl in "${WORKLOADS[@]}"; do
    case "$wl" in two_round|factor_analysis) ;; *) die "unknown workload: $wl (choose from two_round factor_analysis)";; esac
done
check_disks
check_datasets "${DATASETS[@]}"
declare -A BIN
for p in "${MAX_PAGES[@]}"; do
    BIN[$p]="$(build_variant "max_pages_$p" -DPOCO_MAX_PAGES="$p")" || exit 1
done

workload_args() { # prints one benchmark flag per line
    local round
    case "$1" in
        two_round)
            round="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM_TR balanced:$BALANCEDNUM)"
            printf '%s\n' --phases "$round,insert:$BULKINSERTNUM,$round" "${BALANCED_RATIOS[@]}" ;;
        factor_analysis)
            round="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM_FA)"
            printf '%s\n' --phases "$round,insert:$BULKINSERTNUM,$round" ;;
    esac
}

start_experiment "$OUT" max_pages_sweep "MAX_PAGES=${MAX_PAGES[*]} WORKLOADS=${WORKLOADS[*]} LOADNUM=$LOADNUM SCANRANGE=$SCANRANGE"
for wl in "${WORKLOADS[@]}"; do
    mapfile -t wl_args < <(workload_args "$wl")
    for disk in $DISKS; do
        for ds in "${DATASETS[@]}"; do
            mapfile -t key_args < <(phase_key_args "$ds")
            for p in "${MAX_PAGES[@]}"; do
                run_one "${BIN[$p]}" "$OUT/$wl/$(disk_tag "$disk")/$ds/max_pages_$p.log" \
                    "$disk/poco_max_pages_${wl}_${ds}_$p" "$OUT/failures.log" \
                    --index pocotree "${key_args[@]}" --loadNum "$LOADNUM" --fillFactor 1.0 \
                    "${wl_args[@]}" --scanRange "$SCANRANGE"
            done
        done
    done
done
finish "$OUT" max_pages_sweep
