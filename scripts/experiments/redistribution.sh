#!/usr/bin/env bash
# Redistribution-policy comparison for PoCo-Tree: no redistribution vs fair vs adaptive, under a
# monotonic insert workload (timestamp keys, every insert an append) and a uniformly random one.
# Everything but the redistribution policy is fixed (all configs use -DPOCO_SPLIT_POLICY=
# SMALL_MIGRATE), so differences come from redistribution alone. Each config is its own build:
#   no_redistribution   -DPOCO_REDISTRIBUTION=NONE
#   fair                -DPOCO_REDISTRIBUTION=FAIR
#   adaptive            -DPOCO_REDISTRIBUTION=ADAPTIVE
#
# Workloads:
#   timestamp   synthetic rdtsc() keys, monotonically increasing -- every insert lands on the
#               rightmost leaf
#   uniform     UNIFORM_INPUT (default DATA_DIR/uniform_200M_uint64, made by
#               scripts/gen_uniform_dataset.py, keys stored shuffled): the benchmark reads the
#               file's first LOADNUM + <total inserts> keys, shuffles them (fixed seed) and holds
#               back <total inserts> of them as the insert keys, inserted in that order; the rest
#               are sorted and bulk-loaded
#
# For every config x disk x workload x repeat, one process bulk loads LOADNUM keys (fillFactor
# 1.0), then runs PHASES, by default
#   round 1: insert -> lookup -> scan,  bulk insert of BULKINSERTNUM keys,  round 2: same as round 1
# Insert phases always run with the buffer pool off, so their write counters are the inserts' real
# device writes. With SMO_STATS=1 the phase summaries also print grow / split / redistribute counts.
#
# Settings (environment): CONFIGS (default all three), WORKLOADS ("timestamp uniform"),
# UNIFORM_INPUT, DISKS, DATA_DIR, RESULTS_DIR, SMO_STATS (see lib/common.sh), LOADNUM (50M),
# INSERTNUM (10M), LOOKUPNUM (10M), SCANNUM (10M), SCANRANGE (10K), BULKINSERTNUM (35M), REPEATS (1),
# PHASES (replaces the default phase list, e.g. "insert:10000000,insert:35000000,insert:10000000";
# balanced phases are not supported).
# Logs: RESULTS_DIR/redistribution[_smo]/<disk>/<dataset>/<config>.log (<config>_r<k>.log when
# REPEATS > 1).
source "$(dirname "$0")/../lib/common.sh"

declare -A CFG_REDIST=([no_redistribution]=NONE [fair]=FAIR [adaptive]=ADAPTIVE)
to_array CONFIGS "${CONFIGS:-no_redistribution fair adaptive}"
to_array WORKLOADS "${WORKLOADS:-timestamp uniform}"
UNIFORM_INPUT="${UNIFORM_INPUT:-$DATA_DIR/uniform_200M_uint64}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-10000000}"
LOOKUPNUM="${LOOKUPNUM:-10000000}"
SCANNUM="${SCANNUM:-10000000}"
SCANRANGE="${SCANRANGE:-10000}"
BULKINSERTNUM="${BULKINSERTNUM:-35000000}"
REPEATS="${REPEATS:-1}"
OUT="$RESULTS_DIR/redistribution"
[ "$SMO_STATS" = 1 ] && OUT="${OUT}_smo"

ROUND="$(join_phases insert:$INSERTNUM lookup:$LOOKUPNUM scan:$SCANNUM)"
PHASES="${PHASES:-$ROUND,insert:$BULKINSERTNUM,$ROUND}"
# keys held back for the inserts: the sum of the insert:N phases
TOTAL_INSERTS=0
IFS=, read -r -a phase_list <<< "$PHASES"
for p in "${phase_list[@]}"; do
    case "$p" in
        insert:*) TOTAL_INSERTS=$((TOTAL_INSERTS + ${p#insert:})) ;;
        balanced:*) die "balanced phases are not supported in PHASES" ;;
    esac
done

for cfg in "${CONFIGS[@]}"; do
    [ -n "${CFG_REDIST[$cfg]:-}" ] || die "unknown config: $cfg (choose from ${!CFG_REDIST[*]})"
done
for wl in "${WORKLOADS[@]}"; do
    case "$wl" in
        timestamp) ;;
        uniform)
            [ -f "$UNIFORM_INPUT" ] || die "dataset not found: $UNIFORM_INPUT (make it with scripts/gen_uniform_dataset.py)"
            have=$(od -An -t u8 -N 8 "$UNIFORM_INPUT" | tr -d ' ')
            [ "$have" -ge $((LOADNUM + TOTAL_INSERTS)) ] || die "$UNIFORM_INPUT has $have keys, need $((LOADNUM + TOTAL_INSERTS))" ;;
        *) die "unknown workload: $wl (choose from timestamp uniform)" ;;
    esac
done
check_disks
declare -A BIN
for cfg in "${CONFIGS[@]}"; do
    BIN[$cfg]="$(build_variant "redistribution_$cfg" -DPOCO_SPLIT_POLICY=SMALL_MIGRATE \
        -DPOCO_REDISTRIBUTION="${CFG_REDIST[$cfg]}")" || exit 1
done

start_experiment "$OUT" redistribution "CONFIGS=${CONFIGS[*]} WORKLOADS=${WORKLOADS[*]} LOADNUM=$LOADNUM PHASES=$PHASES SCANRANGE=$SCANRANGE REPEATS=$REPEATS"
for cfg in "${CONFIGS[@]}"; do
    for disk in $DISKS; do
        for wl in "${WORKLOADS[@]}"; do
            if [ "$wl" = timestamp ]; then
                ds=timestamp
                key_args=(--keyDistribution timestamp --loadNum "$LOADNUM")
            else
                # without --appendInserts the insert keys are carved out of the --loadNum keys
                # read, so read LOADNUM + TOTAL_INSERTS to load exactly LOADNUM
                ds="$(basename "$UNIFORM_INPUT")"
                key_args=(--keyDistribution random --input "$UNIFORM_INPUT" --loadNum $((LOADNUM + TOTAL_INSERTS)))
            fi
            for ((rep = 1; rep <= REPEATS; rep++)); do
                log="$cfg"
                [ "$REPEATS" -gt 1 ] && log="${cfg}_r$rep"
                run_one "${BIN[$cfg]}" "$OUT/$(disk_tag "$disk")/$ds/$log.log" \
                    "$disk/poco_redistribution_${ds}_${cfg}" "$OUT/failures.log" \
                    --index pocotree "${key_args[@]}" --fillFactor 1.0 \
                    --phases "$PHASES" --scanRange "$SCANRANGE"
            done
        done
    done
done
finish "$OUT" redistribution
