# Shared by experiments/bulkload.sh and experiments/insertload.sh: load an index (bulkLoad() or a
# per-key insert() loop), then run one mixed operations phase. Source it after lib/common.sh.
#
# Workloads (the operations phase after the load; ratios are of RUNNUM operations):
#   only        no operations phase (load only)
#   search      100% lookup
#   insert      100% insert
#   scan_short  100% scan, 100 entries per scan
#   scan_long   100% scan, 1000 entries per scan
#   balanced    50% insert, 20% lookup, 20% short scan (100 entries), 10% long scan (1000 entries)
#
# Settings (environment): WORKLOADS (default all six), DISKS, DATASETS (default "timestamp"),
# INDEXES, DATA_DIR, RESULTS_DIR (see lib/common.sh), NUM (10M), LOADNUM / RUNNUM (keys loaded /
# operations run, each default NUM), EXTRA_ARGS (extra benchmark flags, e.g. "--bufferPool
# --bufferPoolPages 131072"). LOADNUM is always the number of keys loaded: for a file dataset the
# benchmark shuffles the keys it reads and holds back ceil(insert ratio * RUNNUM) of them as the
# insert keys, so the script reads LOADNUM + that many keys from the file.

workload_args() { # prints one benchmark flag per line
    case "$1" in
        only)       printf '%s\n' --loadOnly ;;
        search)     printf '%s\n' --insert 0.0 --lookup 1.0 --scan 0.0 ;;
        insert)     printf '%s\n' --insert 1.0 --lookup 0.0 ;;
        scan_short) printf '%s\n' --scan 1.0 --scanRange 100 --lookup 0.0 ;;
        scan_long)  printf '%s\n' --scan 1.0 --scanRange 1000 --lookup 0.0 ;;
        balanced)   printf '%s\n' --insert 0.5 --lookup 0.2 --scan 0.2 --scanRange 100 \
                                  --scanRatio2 0.1 --scanRange2 1000 ;;
        *) return 1 ;;
    esac
}

# Keys a file-dataset run holds back for its inserts: ceil(insert ratio * RUNNUM).
workload_holdback() {
    case "$1" in
        insert)   echo "$RUNNUM" ;;
        balanced) echo $(( (RUNNUM + 1) / 2 )) ;;
        *)        echo 0 ;;
    esac
}

# run_load_workloads MODE: MODE is bulkload or insertload.
run_load_workloads() {
    local mode="$1" load_args=()
    [ "$mode" = insertload ] && load_args=(--insertLoad)
    to_array WORKLOADS "${WORKLOADS:-only search insert scan_short scan_long balanced}"
    to_array DATASETS "${DATASETS:-timestamp}"
    to_array INDEXES "${INDEXES:-pocotree btree pgm fitingtree alex lipp}"
    to_array EXTRA "${EXTRA_ARGS:-}"
    NUM="${NUM:-10000000}"
    LOADNUM="${LOADNUM:-$NUM}"
    RUNNUM="${RUNNUM:-$NUM}"
    local out="$RESULTS_DIR/$mode" wl disk ds idx key_args wl_args

    for wl in "${WORKLOADS[@]}"; do
        workload_args "$wl" > /dev/null || die "unknown workload: $wl (choose from only search insert scan_short scan_long balanced)"
    done
    check_disks
    check_datasets "${DATASETS[@]}"
    local bin
    bin="$(build_variant default)" || exit 1

    start_experiment "$out" "$mode" "WORKLOADS=${WORKLOADS[*]} DATASETS=${DATASETS[*]} LOADNUM=$LOADNUM RUNNUM=$RUNNUM"
    for disk in $DISKS; do
        for ds in "${DATASETS[@]}"; do
            for wl in "${WORKLOADS[@]}"; do
                if [ "$ds" = timestamp ]; then
                    key_args=(--keyDistribution timestamp --loadNum "$LOADNUM")
                else
                    key_args=(--keyDistribution random --input "$DATA_DIR/$ds"
                              --loadNum $((LOADNUM + $(workload_holdback "$wl"))))
                fi
                mapfile -t wl_args < <(workload_args "$wl")
                for idx in "${INDEXES[@]}"; do
                    run_one "$bin" "$out/$(disk_tag "$disk")/$ds/$wl/$idx.log" \
                        "$disk/poco_${mode}_${ds}_${wl}_${idx}" "$out/failures.log" \
                        --index "$idx" "${key_args[@]}" --runNum "$RUNNUM" \
                        "${load_args[@]}" "${wl_args[@]}" "${EXTRA[@]}"
                done
            done
        done
    done
    finish "$out" "$mode"
}
