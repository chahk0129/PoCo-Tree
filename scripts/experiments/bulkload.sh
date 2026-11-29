#!/usr/bin/env bash
# Load each index with bulkLoad() (sorted keys, fillFactor default 1.0), then run one operations
# phase per workload. For every disk x dataset x workload x index, one benchmark process.
# Workloads and settings: see lib/load_workloads.sh.
# Logs: RESULTS_DIR/bulkload/<disk>/<dataset>/<workload>/<index>.log
source "$(dirname "$0")/../lib/common.sh"
source "$(dirname "$0")/../lib/load_workloads.sh"
run_load_workloads bulkload
