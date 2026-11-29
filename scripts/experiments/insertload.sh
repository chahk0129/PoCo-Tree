#!/usr/bin/env bash
# Load each index with a per-key insert() loop (--insertLoad) instead of bulkLoad(), then run one
# operations phase per workload. For every disk x dataset x workload x index, one benchmark process.
# Workloads and settings: see lib/load_workloads.sh.
# Logs: RESULTS_DIR/insertload/<disk>/<dataset>/<workload>/<index>.log
source "$(dirname "$0")/../lib/common.sh"
source "$(dirname "$0")/../lib/load_workloads.sh"
run_load_workloads insertload
