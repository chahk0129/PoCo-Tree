# Shared helpers for scripts/experiments/*.sh. Source it; don't run it.
#
# Every experiment reads its settings from the environment, with defaults set here and in the
# experiment script itself. Common settings:
#   DISKS        space-separated existing directories the index files are written under -- point
#                them at mounts on the disks to benchmark, e.g. "/hdd/bench /ssd/bench"
#                (default: <repo>/scratch, created if missing)
#   DATASETS     space-separated dataset names: SOSD files in DATA_DIR, or "timestamp" for
#                synthetic, monotonically increasing rdtsc() keys (no file needed)
#   DATA_DIR     where the SOSD datasets live (default: <repo>/data, where download.sh puts them)
#   INDEXES      space-separated --index names
#   RESULTS_DIR  root of all logs (default: <repo>/results); each experiment writes under
#                RESULTS_DIR/<experiment>/
#   BUILD_ROOT   one build directory per variant (default: <repo>/build_bench)
#   SMO_STATS=1  build every variant with -DSMO_STATS=ON (phase summaries also print
#                grow / split / redistribute counts)
#   RESUME=1     skip runs whose log already ends with "exit=0"
set -uo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$LIB_DIR/../.." && pwd)"

DATA_DIR="${DATA_DIR:-$REPO/data}"
RESULTS_DIR="${RESULTS_DIR:-$REPO/results}"
BUILD_ROOT="${BUILD_ROOT:-$REPO/build_bench}"
SMO_STATS="${SMO_STATS:-0}"
RESUME="${RESUME:-0}"
NCPU="$(nproc 2>/dev/null || echo 4)"
if [ -z "${DISKS:-}" ]; then
    DISKS="$REPO/scratch"
    mkdir -p "$DISKS"
fi

# Words of a space-separated string into the named array: to_array ARR "$STRING".
to_array() { read -r -a "$1" <<< "$2"; }

die() { echo "error: $*" >&2; exit 1; }

# Fails unless every DISKS entry is an existing, writable directory.
check_disks() {
    local d
    for d in $DISKS; do
        [ -d "$d" ] && [ -w "$d" ] || die "disk directory missing or not writable: $d"
    done
}

# Fails unless every named dataset (other than "timestamp") exists in DATA_DIR.
check_datasets() {
    local ds
    for ds in "$@"; do
        [ "$ds" = timestamp ] && continue
        [ -f "$DATA_DIR/$ds" ] || die "dataset not found: $DATA_DIR/$ds (see scripts/download.sh)"
    done
}

# "/ssd/bench" -> "ssd_bench": names a disk's log subdirectory.
disk_tag() { local t="${1#/}"; echo "${t//\//_}"; }

# Key flags for the phase-based (--phases) experiments: file datasets load their first --loadNum
# keys and append the following keys in file order on insert; "timestamp" uses fresh rdtsc() keys
# (every insert an append too). Prints one flag per line: mapfile -t ARGS < <(phase_key_args ds).
phase_key_args() {
    if [ "$1" = timestamp ]; then
        printf '%s\n' --keyDistribution timestamp
    else
        printf '%s\n' --keyDistribution sequential --input "$DATA_DIR/$1" --appendInserts
    fi
}

# Comma-joins a phase list into one round: join_phases insert:10 lookup:5 -> insert:10,lookup:5.
join_phases() { local IFS=,; echo "$*"; }

# build_variant NAME [cmake -D args...]: configures and builds the benchmark binary in
# BUILD_ROOT/NAME (a no-op rebuild if nothing changed) and prints its path. Sources are never
# edited: every compile-time knob is a CMake option (see CMakeLists.txt).
build_variant() {
    local name="$1"; shift
    local smo=()
    if [ "$SMO_STATS" = 1 ]; then
        smo=(-DSMO_STATS=ON)
        name="${name}_smo"
    fi
    local dir="$BUILD_ROOT/$name"
    mkdir -p "$dir"
    echo "##### building $name ($*${smo:+ ${smo[*]}}) $(date) #####" >&2
    if ! { cmake -S "$REPO" -B "$dir" -DCMAKE_BUILD_TYPE=Release "$@" "${smo[@]}" > "$dir/configure.log" 2>&1 &&
           cmake --build "$dir" --target benchmark -- -j"$NCPU" > "$dir/build.log" 2>&1; }; then
        die "build of $name failed -- see $dir/configure.log and $dir/build.log"
    fi
    echo "$dir/benchmark"
}

# run_one BIN LOGFILE DATADIR FAILURES [benchmark args...]: one benchmark process with its index
# files under DATADIR (wiped before and after) and all output in LOGFILE, framed by start/finish
# lines. A nonzero exit is appended to FAILURES. With RESUME=1, a log that already ends in
# "exit=0 ===" is kept and the run skipped.
run_one() {
    local bin="$1" logfile="$2" datadir="$3" failures="$4"; shift 4
    local label="${logfile#"$RESULTS_DIR"/}"
    if [ "$RESUME" = 1 ] && [ -f "$logfile" ] && tail -1 "$logfile" | grep -q "exit=0 ===$"; then
        echo "=== $label already done, skipping ==="
        return 0
    fi
    mkdir -p "$(dirname "$logfile")"
    rm -rf "$datadir"
    mkdir -p "$datadir"
    echo "=== $label starting $(date) on $(df --output=source "$datadir" | tail -1) ===" | tee "$logfile"
    echo "args: $*" >> "$logfile"
    local start rc
    start=$(date +%s)
    "$bin" "$@" --output "$datadir" >> "$logfile" 2>&1
    rc=$?
    echo "=== $label finished in $(( $(date +%s) - start ))s, exit=$rc ===" | tee -a "$logfile"
    [ $rc -ne 0 ] && echo "$label exit=$rc" >> "$failures"
    rm -rf "$datadir"
    return 0
}

# run_matrix BIN OUTDIR [benchmark args...]: run_one for every DISKS x DATASETS x INDEXES, loading
# --loadNum LOADNUM keys with --fillFactor 1.0 and the phase_key_args for the dataset. Logs go to
# OUTDIR/<disk_tag>/<dataset>/<index>.log, failures to OUTDIR/failures.log. Uses the caller's
# DATASETS / INDEXES arrays and LOADNUM.
run_matrix() {
    local bin="$1" outdir="$2"; shift 2
    local disk ds idx key_args
    mkdir -p "$outdir"
    for disk in $DISKS; do
        for ds in "${DATASETS[@]}"; do
            mapfile -t key_args < <(phase_key_args "$ds")
            for idx in "${INDEXES[@]}"; do
                run_one "$bin" "$outdir/$(disk_tag "$disk")/$ds/$idx.log" \
                    "$disk/poco_$(basename "$outdir")_${ds}_${idx}" "$outdir/failures.log" \
                    --index "$idx" "${key_args[@]}" --loadNum "$LOADNUM" --fillFactor 1.0 "$@"
            done
        done
    done
}

# start_experiment OUTDIR NAME [settings...]: creates OUTDIR, clears its failures.log and prints a
# starting banner with the given settings.
start_experiment() {
    local outdir="$1" name="$2"; shift 2
    mkdir -p "$outdir"
    : > "$outdir/failures.log"
    echo "##### $name starting $(date) (DISKS=$DISKS $*) #####"
}

# Prints the experiment's failures (if any) and a final banner.
finish() {
    local outdir="$1" name="$2"
    if [ -s "$outdir/failures.log" ]; then
        echo "##### $name: FAILURES #####"
        cat "$outdir/failures.log"
    fi
    echo "##### $name: ALL DONE $(date) #####"
}
