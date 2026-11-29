#!/usr/bin/env bash
# Buffer-pool benchmark: lookups and scans measured once the index holds 100M keys, cold and then
# warm. For every disk x dataset x index, one process bulk loads the dataset's first LOADNUM keys
# (fillFactor 1.0), then runs
#   phase 1: insert INSERTNUM keys (default sized so the index holds 100M keys) -- buffer pool off,
#            so every insert goes straight to the index file; not a measurement
#   phase 2: cold_lookup  phase 3: cold_scan -- each starts with an empty buffer pool (the OS page
#            cache is left as is, so buffer-pool misses may be served from it)
#   phase 4: lookup       phase 5: scan      -- warm: the pool keeps what phases 2-3 cached
# Inserts take the file's next keys, appended in order; lookups/scans sample from all keys.
# BUFFER_POOL_PAGES (default 8388608 = 32GB of 4KB pages) is meant to exceed every index's whole
# footprint, so nothing is evicted; a run whose log shows evictions is listed in failures.log.
# Pool memory is only allocated for pages actually cached.
#
# Settings (environment): DISKS, DATASETS, INDEXES, DATA_DIR, RESULTS_DIR (see lib/common.sh),
# LOADNUM (50M), INSERTNUM (50M), LOOKUPNUM (10M), SCANNUM (1M), SCANRANGE (10K),
# BUFFER_POOL_PAGES (8388608), EXTRA_ARGS (extra benchmark flags, e.g. --bufferPoolNonLeafOnly).
# Logs: RESULTS_DIR/buffer_pool/<disk>/<dataset>/<index>.log
source "$(dirname "$0")/../lib/common.sh"

to_array DATASETS "${DATASETS:-fb_200M_uint64 books_800M_uint64 osm_cellids_800M_uint64}"
to_array INDEXES "${INDEXES:-pocotree btree alex lipp pgm fitingtree}"
LOADNUM="${LOADNUM:-50000000}"
INSERTNUM="${INSERTNUM:-50000000}"
LOOKUPNUM="${LOOKUPNUM:-10000000}"
SCANNUM="${SCANNUM:-1000000}"
SCANRANGE="${SCANRANGE:-10000}"
BUFFER_POOL_PAGES="${BUFFER_POOL_PAGES:-8388608}"
to_array EXTRA "${EXTRA_ARGS:-}"
OUT="$RESULTS_DIR/buffer_pool"

check_disks
check_datasets "${DATASETS[@]}"
BIN="$(build_variant default)" || exit 1

PHASES="$(join_phases insert:$INSERTNUM cold_lookup:$LOOKUPNUM cold_scan:$SCANNUM lookup:$LOOKUPNUM scan:$SCANNUM)"
start_experiment "$OUT" buffer_pool "LOADNUM=$LOADNUM PHASES=$PHASES SCANRANGE=$SCANRANGE BUFFER_POOL_PAGES=$BUFFER_POOL_PAGES"
run_matrix "$BIN" "$OUT" --phases "$PHASES" --scanRange "$SCANRANGE" \
    --bufferPool --bufferPoolPages "$BUFFER_POOL_PAGES" "${EXTRA[@]}"
grep -l "evictions=[1-9]" -r "$OUT" --include='*.log' 2>/dev/null | sed 's/$/: buffer pool evicted pages/' >> "$OUT/failures.log"
finish "$OUT" buffer_pool
