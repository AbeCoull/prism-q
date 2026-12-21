#!/usr/bin/env bash
# Same-binary interleaved A/B benchmark comparison.
#
# For a change that can be switched at a coarse point (a fusion pass, a routing
# decision, a kernel choice), build one binary holding both implementations behind
# `prism_q::__bench::bench_variant_b()` and measure the two variants from that one binary.
# There is one build instead of two and one copy of the executable, so a copy that
# lands in a slow layout slows both variants alike instead of one lane.
#
#   1. Build the working tree once (or take --exe).
#   2. Run every row once per variant in Criterion's test mode, and stop before
#      any measurement if either fails.
#   3. Run one discarded invocation per variant, then ROUNDS rounds of four short
#      Criterion invocations over the filter, ordered A B B A in odd rounds and
#      B A A B in even ones. Each invocation is its own process with
#      PRISM_BENCH_VARIANT set to a or b. With --variants b,c,... a round runs
#      a b c ... c b a in odd rounds and b c ... a a ... c b in even ones, so every
#      variant sits at the same mean position and each is compared with a.
#   4. Per row and round, take the paired change (B1 + B2) / (A1 + A2) - 1 of
#      each invocation's estimate, by default its fastest sample per iteration.
#      Linear drift across the four invocations cancels exactly in that ratio,
#      and alternating the order cancels any cost tied to a position in the round.
#   5. Drop a round as disturbed when, on the median row, the two invocations of
#      any one variant disagree by more than --disturbed-threshold (default twice
#      the regression threshold, 10% at a 5% gate). Load from other work shows up
#      there, and the test never compares A with B, so dropping a round cannot
#      bias the change. Replacement rounds run until ROUNDS undisturbed ones are
#      in, up to half as many again.
#   6. Report each row's median paired change across the undisturbed rounds with
#      a distribution-free 95% confidence interval for that median (order
#      statistics of the rounds), for the filter rows and the control rows.
#   7. From the sixth undisturbed round on, compute the verdicts after each round
#      and stop early once every one is settled: each target interval lies wholly
#      on one side of the threshold, and each control row either sits inside the
#      threshold with its median inside half the threshold or is wide but
#      resolved by effect size (every target |change| at least
#      WIDE_CONTROL_EFFECT_RATIO times the control half-width, with the control
#      not off zero). An effect ten times the gate settles in six rounds;
#      --no-early-stop runs the full count regardless.
#
# Verdicts, per row:
#   target rows   FAIL when the interval lies wholly above the threshold,
#                 undecided when it straddles the threshold, otherwise within
#                 the gate (named faster, slower, or flat).
#   control rows  rows the switch does not reach. FAIL when the interval lies
#                 wholly above the threshold (the change reached further than
#                 intended); off zero when it lies wholly outside half the
#                 threshold either way; wide when it reaches past the threshold
#                 either way. A wide control is resolved by effect size, and
#                 forces no rerun, when every target row's |change| is at least
#                 WIDE_CONTROL_EFFECT_RATIO times the control's half-width (half
#                 the span of its interval): noise on that scale cannot carry a
#                 target across the gate. Off zero is a lane effect and is never
#                 resolved this way.
# The run is RERUN when a control is off zero or wide and unresolved, when a
# target row is undecided and nothing failed, or when fewer than six rounds were
# undisturbed. With several variants each gets its own table and verdict, and the
# run takes the worst: FAIL, then NO DATA, then RERUN, then PASS.
#
# Two-binary mode (--base-exe) runs the same engine on two executables: variant a
# runs --base-exe and variant b runs --exe, every invocation with
# PRISM_BENCH_VARIANT=a and otherwise the same environment. Two binaries carry two
# code layouts, which one binary cancels and this mode cannot, so a binary that
# sits in a slow layout shows up only on rows the change does not reach. The mode
# therefore requires --control, and a control off zero reads RERUN as usual.
# scripts/bench_ab.sh --interleave measures through this mode.
#
# Usage:
#   scripts/bench_interleave.sh -f '^statevector/qft_textbook/(16|20)$' -c '^stabilizer/scaling/500$'
#   scripts/bench_interleave.sh -f '^sparse/' -c '^statevector/random_d10/20$' --exe /tmp/circuits-switch --rounds 12
#   scripts/bench_interleave.sh -f '^sparse/' --light               # triage, about a fifth of the time
#   scripts/bench_interleave.sh --build-only /tmp/circuits-switch   # for --exe or a queue
#   scripts/bench_interleave.sh -f '^sparse/' -c '^statevector/random_d10/20$' \
#       --base-exe /tmp/circuits-main --exe /tmp/circuits-change    # two binaries
#
# Options:
#   --filter,   -f  Criterion filter regex for the rows the switch changes (required)
#   --control,  -c  Criterion filter regex for rows the switch does not reach. Run
#                   in the same rounds, in their own invocation per slot. Prefer
#                   millisecond rows (`statevector/random_d10/20`,
#                   `stabilizer/scaling/500`) over sub-millisecond ones.
#   --variants      comma-separated letters compared with a, each a change behind
#                   `prism_q::__bench::bench_variant(letter)` (default b). One build carries
#                   them all; each extra variant adds two invocations per round.
#                   Read from the table under --from-tsv.
#   --bench,    -b  bench target (default: circuits)
#   --profile       cargo profile: bench (default, fat LTO) or bench-triage
#                   (thin LTO, allowed only with --light; output is stamped
#                   TRIAGE ONLY (thin LTO, non-gating) and cannot gate a PR)
#   --features      cargo feature list (default: "parallel bench-internal"; the
#                   switch only exists under bench-internal). With bench-fast the
#                   report names the bench-fast tier at 10 samples.
#   --exe           prebuilt bench executable; skips the build. The caller owns the
#                   claim that it was built from the tree under test.
#   --base-exe      prebuilt executable for variant a, which turns on two-binary
#                   mode: --exe is then variant b and required, --control is
#                   required, and --variants must stay b.
#   --build-only    build the working tree's bench binary, copy it to this path,
#                   and exit. Delegates to scripts/bench_ab.sh, so a binary cached by
#                   either script is what the other expects.
#   --build-dir     with --build-only, build this checkout instead
#   --project-dir   checkout the run reports on and writes bench_results/ into
#   --rounds        A B B A rounds (default 16, light 6, floor 6), the ceiling when
#                   the verdicts do not settle earlier. Six is the fewest whose
#                   extreme order statistics still give 95%. Sixteen held a
#                   same-code run of six circuits rows to within about 2% (3.7% on
#                   a 190 us row) in 17 minutes on the reference host.
#   --no-early-stop run every round even once the verdicts have settled
#   --samples       Criterion samples per row (default 10, the floor)
#   --window        Criterion measurement window in seconds (default 1, light 0.5),
#                   after a warm-up of half the window. Groups that pin their own
#                   keep it.
#   --light         triage tier: 6 rounds at a 0.5s window. The verdict line names
#                   the tier.
#   --estimate      per-invocation estimate: min (default), median, or mean.
#                   min is the fastest of the Criterion samples per iteration:
#                   load from other work only ever adds time, and on the reference
#                   host it read a third to half the round-to-round spread of the
#                   mean. Use mean for a change that alters the spread of
#                   iteration times rather than their floor.
#   --min-rows      fail when fewer than this many filter rows appear in every
#                   invocation (default 1)
#   --out           markdown output path (default bench_results/ix-<stamp>.md).
#                   The raw per-invocation table is written beside it as .tsv.
#   --from-tsv      skip building and measuring and report from the raw table a
#                   previous run wrote, busy rounds included. Settings recorded
#                   only at run time read "from tsv".
#   --threshold, -t regression gate in percent (default: REGRESSION_THRESHOLD or 5.0)
#   --disturbed-threshold
#                   same-variant spread cutoff in percent on the median row above
#                   which a round is dropped as disturbed (default: 2 * threshold)
#
# Host guards, as in scripts/bench_ab.sh:
#   --max-host-load percent of all CPUs other work may hold (default 25, 0
#                   disables). Read before the first invocation, where a busy host
#                   stops the run, and before each round, where a nonzero
#                   --wait-idle pauses until the spike clears or the wait budget
#                   runs out. A desktop with chat and editor apps open idles at
#                   12% to 19%, so a lower default never clears there.
#   --wait-idle     seconds to wait for an idle host before giving up at preflight
#                   (default 0), per busy round before proceeding, and for another
#                   measurement's MEASURING marker to clear before the build
#   --settle        seconds the host must stay under --max-host-load without a
#                   break before the first invocation (default 0), as in
#                   scripts/bench_ab.sh
#   --force-lock    build and measure even while a live process holds the
#                   MEASURING marker. Run alone, the script writes the marker
#                   (see bench_lock.sh) before the host load check and removes it
#                   on exit; under bench_queue.sh it inherits the queue's.
#
# Exit status: 0 PASS, 1 FAIL, 2 host too busy to start or another measurement
# holding the marker, 3 RERUN, 4 a variant failed the smoke test, 5 NO DATA or
# any other error. Exit 1 always means FAIL.
#
# Environment:
#   REGRESSION_THRESHOLD   regression gate in percent (default: 5.0)
#   PRISM_BENCH_HOST_LOAD  fixed host load reading in percent, for the script's tests

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
# shellcheck source=scripts/bench_lock.sh
source "$SCRIPT_DIR/bench_lock.sh"
# shellcheck source=scripts/bench_common.sh
source "$SCRIPT_DIR/bench_common.sh"

FILTER=""
CONTROL_FILTER=""
BENCH="circuits"
PROFILE="bench"
FEATURES="parallel bench-internal"
EXE=""
BASE_EXE=""
BUILD_ONLY=""
BUILD_DIR=""
ROUNDS=""
SAMPLES=10
WINDOW=""
LIGHT=""
MIN_ROWS=1
ESTIMATE="min"
OUT=""
FROM_TSV=""
THRESHOLD="${REGRESSION_THRESHOLD:-5.0}"
DISTURBED_THRESHOLD=""
MAX_HOST_LOAD=25
WAIT_IDLE=0
SETTLE=0
NO_EARLY_STOP=""
FORCE_LOCK=""
VARIANT_LIST="b"
# A wide control is resolved when every target |change| is at least this many
# control half-widths.
WIDE_CONTROL_EFFECT_RATIO=3

while [[ $# -gt 0 ]]; do
    case "$1" in
        --filter|-f)    FILTER="$2"; shift 2 ;;
        --control|-c)   CONTROL_FILTER="$2"; shift 2 ;;
        --variants)     VARIANT_LIST="$2"; shift 2 ;;
        --bench|-b)    BENCH="$2"; shift 2 ;;
        --profile)      PROFILE="$2"; shift 2 ;;
        --features)     FEATURES="$2"; shift 2 ;;
        --exe)          EXE="$2"; shift 2 ;;
        --base-exe)     BASE_EXE="$2"; shift 2 ;;
        --build-only)   BUILD_ONLY="$2"; shift 2 ;;
        --build-dir)    BUILD_DIR="$2"; shift 2 ;;
        --project-dir)  PROJECT_DIR="$(cd "$2" && pwd)"; shift 2 ;;
        --rounds)       ROUNDS="$2"; shift 2 ;;
        --samples)      SAMPLES="$2"; shift 2 ;;
        --window)       WINDOW="$2"; shift 2 ;;
        --light)        LIGHT=1; shift ;;
        --min-rows)     MIN_ROWS="$2"; shift 2 ;;
        --estimate)     ESTIMATE="$2"; shift 2 ;;
        --out)          OUT="$2"; shift 2 ;;
        --from-tsv)     FROM_TSV="$2"; shift 2 ;;
        --threshold|-t) THRESHOLD="$2"; shift 2 ;;
        --disturbed-threshold) DISTURBED_THRESHOLD="$2"; shift 2 ;;
        --max-host-load) MAX_HOST_LOAD="$2"; shift 2 ;;
        --wait-idle)    WAIT_IDLE="$2"; shift 2 ;;
        --settle)       SETTLE="$2"; shift 2 ;;
        --no-early-stop) NO_EARLY_STOP=1; shift ;;
        --force-lock)   FORCE_LOCK=1; shift ;;
        -h|--help)      awk 'NR > 1 && !/^#/ { exit } NR > 1' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 5 ;;
    esac
done

case "$PROFILE" in
    bench|bench-triage) ;;
    *) echo "Error: --profile is '$PROFILE'; supported profiles are bench and bench-triage." >&2; exit 5 ;;
esac
if [[ "$PROFILE" == "bench-triage" && -z "$LIGHT" ]]; then
    echo "Error: --profile bench-triage is allowed only with --light (TRIAGE ONLY, non-gating)." >&2
    exit 5
fi

if [[ -n "$BUILD_ONLY" ]]; then
    exec bash "$SCRIPT_DIR/bench_ab.sh" --project-dir "${BUILD_DIR:-$PROJECT_DIR}" \
        --build-only "$BUILD_ONLY" --build-dir "${BUILD_DIR:-$PROJECT_DIR}" \
        --bench "$BENCH" --profile "$PROFILE" --features "$FEATURES" ${LIGHT:+--light}
fi
if [[ -z "$FILTER" && -z "$FROM_TSV" ]]; then
    echo "Error: --filter is required. Name the rows the switch changes." >&2
    exit 5
fi

if [[ -n "$LIGHT" ]]; then
    TIER="light (triage)"
    ROUNDS="${ROUNDS:-6}"
    WINDOW="${WINDOW:-0.5}"
else
    TIER="full"
    ROUNDS="${ROUNDS:-16}"
    WINDOW="${WINDOW:-1}"
fi
WARM_UP="$(awk -v w="$WINDOW" 'BEGIN { printf "%g", w / 2 }')"
CRITERION_ROW="$SAMPLES samples, ${WARM_UP}s warm-up, ${WINDOW}s measurement"
# A bench-fast binary pins 10 samples and 0.2s and 1s windows on every group that
# benches/common configures, over the command line and PRISM_BENCH_SAMPLES. The
# tier is read from --features; a prebuilt binary is not inspected.
FAST=""
if [[ ",${FEATURES// /,}," == *",bench-fast,"* ]]; then
    FAST=1
    TIER="bench-fast (triage)"
    SAMPLES=10
    CRITERION_ROW="10 samples, 0.2s warm-up, 1s measurement, pinned by bench-fast"
fi
TIER_ROW="$TIER"
if [[ -n "$EXE" || -n "$BASE_EXE" ]]; then
    TIER_ROW+=", taken from --features and not read from the prebuilt binary"
fi
case "$ESTIMATE" in
    mean) EST_COL=6 ;; median) EST_COL=7 ;; min) EST_COL=8 ;;
    *) echo "Error: --estimate is mean, median, or min." >&2; exit 5 ;;
esac
if (( ROUNDS < 6 )); then
    echo "Error: --rounds is $ROUNDS; fewer than 6 rounds cannot give a 95% interval." >&2
    exit 5
fi
if (( SAMPLES < 10 )); then
    echo "Error: --samples is $SAMPLES; Criterion's floor is 10." >&2
    exit 5
fi
if [[ -z "$DISTURBED_THRESHOLD" ]]; then
    DISTURBED_THRESHOLD="$(awk -v t="$THRESHOLD" 'BEGIN { printf "%g", t * 2 }')"
fi
IFS=',' read -r -a VARIANTS <<< "$VARIANT_LIST"
if [[ -z "$FROM_TSV" ]]; then
    if (( ${#VARIANTS[@]} == 0 )) || [[ -n "$(printf '%s\n' "${VARIANTS[@]}" | grep -vx '[b-z]')" ]] ||
       [[ -n "$(printf '%s\n' "${VARIANTS[@]}" | sort | uniq -d)" ]]; then
        echo "Error: --variants is '$VARIANT_LIST'; name distinct letters b to z, comma separated." >&2
        exit 5
    fi
    if [[ -n "$BASE_EXE" ]]; then
        if [[ "$VARIANT_LIST" != b ]]; then
            echo "Error: --base-exe compares two executables, a and b, so --variants must stay b (got '$VARIANT_LIST')." >&2
            exit 5
        fi
        if [[ -z "$EXE" ]]; then
            echo "Error: --base-exe needs --exe, the executable variant b runs." >&2
            exit 5
        fi
        if [[ -z "$CONTROL_FILTER" ]]; then
            echo "Error: --base-exe needs --control. Two binaries differ in code layout, and" >&2
            echo "  only rows the change does not reach can show a binary sitting in a slow one." >&2
            exit 5
        fi
        [[ -f "$BASE_EXE" ]] || { echo "Error: --base-exe '$BASE_EXE' does not exist." >&2; exit 5; }
    fi
fi

cd "$PROJECT_DIR"
WORKDIR="$(mktemp -d)"

# The bench binary running now, so a signal ends it before the marker goes. FINAL
# is set just before the verdict exit; any other exit 1 becomes 5, so 1 reaches a
# caller only as FAIL.
CHILD_PID=""
FINAL=""
cleanup() {
    local status=$?
    if [[ -n "$CHILD_PID" ]]; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    bench_lock_release
    rm -rf "$WORKDIR"
    if (( status == 1 )) && [[ -z "$FINAL" ]]; then
        status=5
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Run a command in the background and wait for it, so a signal to this script
# reaches its trap at once and the trap can end the command.
run_child() {
    local status=0
    "$@" &
    CHILD_PID=$!
    wait "$CHILD_PID" || status=$?
    CHILD_PID=""
    return "$status"
}

# `full_id<TAB>mean_ns<TAB>median_ns<TAB>min_ns` for every row an invocation
# measured: Criterion's mean and median point estimates, and the fastest sample
# per iteration from sample.json.
snapshot() {
    find "$1" -path "*/new/estimates.json" -print 2>/dev/null | while IFS= read -r est; do
        local dir="${est%estimates.json}"
        [[ -f "$dir/benchmark.json" ]] || continue
        local id stats files=("$est")
        [[ -f "$dir/sample.json" ]] && files+=("$dir/sample.json")
        id="$(awk 'match($0, /"full_id":"[^"]*"/) {
                print substr($0, RSTART + 11, RLENGTH - 12); exit
            }' "$dir/benchmark.json")"
        stats="$(awk '
            function point(obj,    seg) {
                seg = substr(est, index(est, "\"" obj "\":{"))
                if (match(seg, /"point_estimate":[-0-9.eE+]+/)) {
                    return substr(seg, RSTART + 17, RLENGTH - 17)
                }
                return ""
            }
            FILENAME ~ /estimates\.json$/ { est = est $0; next }
            {
                if (match($0, /"iters":\[[^]]*\]/)) { ni = split(substr($0, RSTART + 9, RLENGTH - 10), it, ",") }
                if (match($0, /"times":\[[^]]*\]/)) { nt = split(substr($0, RSTART + 9, RLENGTH - 10), tm, ",") }
                for (i = 1; i <= ni && i <= nt; i++) {
                    if (it[i] > 0 && (low == "" || tm[i] / it[i] < low)) { low = tm[i] / it[i] }
                }
            }
            END { printf "%s\t%s\t%s", point("mean"), point("median"), low }' "${files[@]}")"
        [[ -n "$id" && -n "$stats" && "$stats" != $'\t'* ]] && printf '%s\t%s\n' "$id" "$stats"
    done
}

# The executable and PRISM_BENCH_VARIANT value of an invocation of variant $1, in
# INV_EXE and INV_VARIANT. Under --base-exe the variant picks the executable and
# the environment stays the same for both.
invocation_of() {
    INV_EXE="$RUN_EXE"; INV_VARIANT="$1"
    if [[ -n "$BASE_EXE" ]]; then
        INV_VARIANT=a
        if [[ "$1" == a ]]; then INV_EXE="$BASE_EXE"; fi
    fi
}

# Run every row of the filters once per variant in Criterion's test mode; the
# last `Testing` line in a failing log names the row.
smoke_test() {
    local variant="$1" filter log status row rows label="variant $1"
    invocation_of "$variant"
    if [[ -n "$BASE_EXE" ]]; then label="variant $variant ($INV_EXE)"; fi
    for filter in "$FILTER" ${CONTROL_FILTER:+"$CONTROL_FILTER"}; do
        log="$WORKDIR/smoke-$variant.log"
        status=0
        PRISM_BENCH_VARIANT="$INV_VARIANT" CRITERION_HOME="$(native_path "$WORKDIR/smoke-home")" \
            run_child "$INV_EXE" --test "$filter" > "$log" 2>&1 || status=$?
        rows="$(grep -c '^Testing ' "$log" || true)"
        if (( status != 0 )); then
            row="$(awk '/^Testing / { id = substr($0, 9) } END { print id }' "$log")"
            echo "" >&2
            echo "Error: smoke test failed on $label: it exited $status on row '${row:-unknown}'." >&2
            echo "  Filter: $filter" >&2
            tail -n 15 "$log" | sed 's/^/    /' >&2
            echo "  No measurement ran. Fix the row or leave it out of the filter." >&2
            exit 4
        fi
        echo "    $label: $rows row(s) ran once under '$filter'"
    done
}

# One Criterion invocation per segment of a slot, appended to the raw table as
# `round slot variant segment id mean_ns`.
RAW="$WORKDIR/raw.tsv"
: > "$RAW"
run_slot() {
    local round="$1" slot="$2" variant="$3"
    local seg filter home log rows
    for seg in target control; do
        filter="$FILTER"
        if [[ "$seg" == control ]]; then
            [[ -n "$CONTROL_FILTER" ]] || continue
            filter="$CONTROL_FILTER"
        fi
        home="$WORKDIR/crit-$round-$slot-$seg"
        log="$WORKDIR/run-$round-$slot-$seg.log"
        mkdir -p "$home"
        invocation_of "$variant"
        if ! PRISM_BENCH_VARIANT="$INV_VARIANT" CRITERION_HOME="$(native_path "$home")" \
            PRISM_BENCH_SAMPLES="$SAMPLES" run_child "$INV_EXE" --bench \
            --warm-up-time "$WARM_UP" --measurement-time "$WINDOW" "$filter" > "$log" 2>&1; then
            tail -n 15 "$log" >&2
            echo "Error: the bench binary failed in round $round, variant $variant, '$filter'." >&2
            exit 5
        fi
        rows="$(snapshot "$home" | awk -v r="$round" -v s="$slot" -v v="$variant" -v g="$seg" '
            BEGIN { OFS = "\t" } { print r, s, v, g, $1, $2, $3, $4 }' | tee -a "$RAW" | wc -l | tr -d '[:space:]')"
        if (( rows == 0 )); then
            echo "Error: no Criterion estimates for '$filter' in round $round, variant $variant." >&2
            exit 5
        fi
        rm -rf "$home"
    done
}

# Rounds whose same-variant invocations disagree past DISTURBED_THRESHOLD on the
# median row, as `round spread_percent`, from the raw table so far. A row's
# spread in a round is the largest over its variants.
disturbed_rounds() {
    awk -F'\t' -v col="$EST_COL" -v threshold="$DISTURBED_THRESHOLD" '
        function abs(x) { return x < 0 ? -x : x }
        NF >= 6 && $1 > 0 {
            k = $1 SUBSEP $5 SUBSEP $3
            if (k in first) { second[k] = $col + 0 } else { first[k] = $col + 0 }
            ids[$5] = 1; vs[$3] = 1
            if ($1 + 0 > rounds) { rounds = $1 + 0 }
        }
        END {
            for (r = 1; r <= rounds; r++) {
                n = 0
                for (id in ids) {
                    worst = -1; pairs = 0
                    for (v in vs) {
                        kv = r SUBSEP id SUBSEP v
                        if (!(kv in second) || first[kv] <= 0) { continue }
                        s = abs(second[kv] / first[kv] - 1)
                        if (s > worst) { worst = s }
                        pairs++
                    }
                    if (pairs < 2) { continue }
                    x[++n] = 100 * worst
                }
                for (i = 2; i <= n; i++) {
                    t = x[i]; j = i - 1
                    while (j >= 1 && x[j] > t) { x[j + 1] = x[j]; j-- }
                    x[j + 1] = t
                }
                if (n > 0) {
                    med = (n % 2) ? x[(n + 1) / 2] : (x[n / 2] + x[n / 2 + 1]) / 2
                    if (med > threshold) { printf "%d %.1f\n", r, med }
                }
            }
        }' "$RAW"
}

run_round() {
    local round="$1" load slot order waited=0
    if (( MAX_HOST_LOAD > 0 )); then
        load="$(host_load)"
        while [[ -n "$load" ]] && (( load > MAX_HOST_LOAD && waited < WAIT_IDLE )); do
            echo ">>> host ${load}% busy before round $round, waiting (${waited}s of ${WAIT_IDLE}s)"
            sleep 8
            waited=$(( waited + 10 ))
            load="$(host_load)"
        done
        if [[ -n "$load" ]] && (( load > MAX_HOST_LOAD )); then
            echo ">>> host ${load}% busy before round $round, over ${MAX_HOST_LOAD}%"
            LOADED_ROUNDS="${LOADED_ROUNDS}${LOADED_ROUNDS:+, }round $round at ${load}%"
        fi
    fi
    local fwd=() back=() i
    for (( i = ${#VARIANTS[@]} - 1; i >= 0; i-- )); do back+=("${VARIANTS[i]}"); done
    fwd=("${VARIANTS[@]}")
    if (( round % 2 == 1 )); then order=(a "${fwd[@]}" "${back[@]}" a); else order=("${fwd[@]}" a a "${back[@]}"); fi
    echo ">>> round $round (${order[*]})"
    for (( slot = 1; slot <= ${#order[@]}; slot++ )); do
        run_slot "$round" "$slot" "${order[slot - 1]}"
    done
}

# The disturbed rounds as one line of `round:spread` words.
disturbed_text() {
    disturbed_rounds | awk '{ printf "%s%s:%s", (NR > 1 ? " " : ""), $1, $2 }'
}

# Per-row medians, intervals, and verdicts from the raw table, with the rounds
# named in `disturbed` left out. `report` prints the markdown table and the
# verdict and exits with the run's status; `decide` prints `stop` when every
# verdict is settled under the early-stop rule and `go` otherwise.
analyze() {
    awk -v mode="$1" -v disturbed="$2" -v var="${3:-b}" -v threshold="$THRESHOLD" -v min_rows="$MIN_ROWS" \
        -v loaded="$LOADED_ROUNDS" -v light="${LIGHT:-0}" -v fast="${FAST:-0}" \
        -v triage_profile="$([[ "$PROFILE" == "bench-triage" ]] && echo 1 || echo 0)" -v col="$EST_COL" \
        -v wide_ratio="$WIDE_CONTROL_EFFECT_RATIO" -v two_binary="${TWO_BINARY:-0}" '
BEGIN {
    FS = "\t"; SEP = "\x1f"
    nd = split(disturbed, dl, " ")
    for (i = 1; i <= nd; i++) {
        split(dl[i], dp, ":"); drop[dp[1] + 0] = dp[2]
        dropped_text = dropped_text (i > 1 ? ", " : "") "round " dp[1] " at " dp[2] "%"
    }
}

{
    round = $1; variant = $3; seg = $4; id = $5; ns = $col + 0
    if (!(id in kind)) { kind[id] = seg; order[++n] = id }
    sum[id SEP round SEP variant] += ns
    cnt[id SEP round SEP variant]++
    j = ++vals[id SEP variant]
    all[id SEP variant SEP j] = ns
    if (round > rounds) { rounds = round }
}

function abs(v) { return v < 0 ? -v : v }
function fmt(ns) {
    if (ns >= 1000000000) { return sprintf("%.3f s", ns / 1000000000) }
    if (ns >= 1000000)    { return sprintf("%.2f ms", ns / 1000000) }
    if (ns >= 1000)       { return sprintf("%.2f us", ns / 1000) }
    return sprintf("%.1f ns", ns)
}
function pct(v) { return sprintf("%+.1f%%", v) }

function sort_n(a, m,    i, j, t) {
    for (i = 2; i <= m; i++) {
        t = a[i]; j = i - 1
        while (j >= 1 && a[j] > t) { a[j + 1] = a[j]; j-- }
        a[j + 1] = t
    }
}
function median_of(a, m) { return (m % 2) ? a[(m + 1) / 2] : (a[m / 2] + a[m / 2 + 1]) / 2 }

# Largest k with P(Binomial(m, 1/2) <= k - 1) <= 0.025: the interval
# [x(k), x(m + 1 - k)] then covers the median with at least 95%.
function ci_rank(m,    k, c, tail, total) {
    total = 2 ^ m; c = 1; tail = 0; k = 0
    while (k < m / 2) {
        tail += c
        if (tail / total > 0.025) { break }
        k++
        c = c * (m - k + 1) / k
    }
    return k
}
function coverage(m, k,    i, c, tail) {
    c = 1; tail = 0
    for (i = 0; i < k; i++) { tail += c; c = c * (m - i) / (i + 1) }
    return 100 * (1 - 2 * tail / 2 ^ m)
}

END {
    targets = 0
    for (i = 1; i <= n; i++) {
        id = order[i]
        m = 0
        for (r = 1; r <= rounds; r++) {
            if (r in drop) { continue }
            ka = id SEP r SEP "a"; kb = id SEP r SEP var
            if (cnt[ka] != 2 || cnt[kb] != 2 || sum[ka] <= 0 || sum[kb] <= 0) { continue }
            x[++m] = (sum[kb] / sum[ka] - 1) * 100
        }
        if (m < 6) { short_rows = short_rows "\n- `" id "` (" m " complete rounds)"; continue }
        sort_n(x, m)
        k = ci_rank(m)
        if (k < 1) { k = 1 }
        done[id] = m; med[id] = median_of(x, m); lo[id] = x[k]; hi[id] = x[m + 1 - k]
        cov = coverage(m, k)
        if (cov < min_cov || min_cov == 0) { min_cov = cov }
        if (kind[id] != "control") {
            if (targets == 0 || abs(med[id]) < min_effect) { min_effect = abs(med[id]) }
            targets++
        }
    }

    if (mode == "decide") {
        settled = (targets > 0 && short_rows == "")
        for (i = 1; i <= n && settled; i++) {
            id = order[i]
            if (kind[id] == "control") {
                if (lo[id] > threshold || lo[id] > threshold / 2 || hi[id] < -threshold / 2) {
                    settled = 0
                } else if (hi[id] > threshold || lo[id] < -threshold) {
                    settled = (min_effect >= wide_ratio * (hi[id] - lo[id]) / 2)
                } else {
                    settled = (abs(med[id]) < threshold / 2)
                }
            } else {
                settled = lo[id] > threshold || hi[id] <= threshold
            }
        }
        print (settled ? "stop" : "go")
        exit 0
    }

    print "| Benchmark | A | " toupper(var) " | Change | 95% interval | Rounds | Verdict |"
    print "| --- | ---: | ---: | ---: | :---: | ---: | --- |"
    compared = 0; ctl_rows = 0; wide_rows = 0
    for (i = 1; i <= n; i++) {
        id = order[i]
        if (!(id in done)) { continue }
        na = vals[id SEP "a"]; nb = vals[id SEP var]
        for (j = 1; j <= na; j++) { va[j] = all[id SEP "a" SEP j] }
        for (j = 1; j <= nb; j++) { vb[j] = all[id SEP var SEP j] }
        sort_n(va, na); sort_n(vb, nb)
        abs_a = median_of(va, na); abs_b = median_of(vb, nb)

        if (kind[id] == "control") {
            ctl_rows++
            if (lo[id] > threshold) {
                verdict = "control moved"; regressed[++regressions] = id
            } else if (lo[id] > threshold / 2 || hi[id] < -threshold / 2) {
                verdict = "control off zero"; off[++offs] = id
            } else if (hi[id] > threshold || lo[id] < -threshold) {
                wide_rows++
                if (targets > 0 && min_effect >= wide_ratio * (hi[id] - lo[id]) / 2) {
                    verdict = "control wide, resolved by effect size"
                } else {
                    verdict = "control wide"; off[++offs] = id
                }
            } else {
                verdict = "control"
            }
        } else {
            compared++
            if (lo[id] > threshold) {
                verdict = "regressed"; regressed[++regressions] = id
            } else if (hi[id] > threshold) {
                verdict = "undecided"; undecided[++undecideds] = id
            } else if (lo[id] > 0) {
                verdict = "slower"
            } else if (hi[id] < 0) {
                verdict = "faster"
            } else {
                verdict = "flat"
            }
            if (hi[id] - lo[id] > widest) { widest = hi[id] - lo[id] }
        }
        printf "| `%s` | %s | %s | %s | %s to %s | %d | %s |\n",
            id, fmt(abs_a), fmt(abs_b), pct(med[id]), pct(lo[id]), pct(hi[id]), done[id], verdict
    }

    print ""
    V = toupper(var)
    printf "A and %s are the median of each variant over its invocations. Change is the median over\n", V
    printf "rounds of (%s1 + %s2) / (A1 + A2) - 1; the interval covers it with at least %.1f%%.\n", V, V, min_cov
    printf "%d filter row(s) and %d control row(s); widest filter interval %.1f points.\n",
        compared, ctl_rows, widest
    if (wide_rows > 0) {
        printf "A wide control forces a rerun only when some filter row has |change| under %gx the\n", wide_ratio
        printf "control half-width; the smallest filter |change| here is %.1f points.\n", min_effect
    }
    if (nd > 0) {
        printf "Dropped as disturbed (same-variant spread on the median row): %s.\n", dropped_text
    }
    if (loaded != "") {
        printf "The host read busy before %s.\n", loaded
    }
    if (short_rows != "") {
        printf "\nRows left out for missing invocations:%s\n", short_rows
    }
    print ""

    tier_note = light ? " Light tier, triage only: run the full tier before claiming a number." : ""
    if (fast) tier_note = " bench-fast tier, triage only: run without bench-fast before claiming a number."
    if (triage_profile) tier_note = " TRIAGE ONLY (thin LTO, non-gating): re-run with --profile bench on the full tier before claiming a number."
    if (rounds >= 6 && rounds - nd < 6) {
        printf "**Regression verdict**: RERUN. Only %d of %d rounds were undisturbed, too few for a 95%% interval. The host was too busy to measure.%s\n",
            rounds - nd, rounds, tier_note
        exit 3
    }
    if (compared == 0 || compared < min_rows) {
        printf "**Regression verdict**: NO DATA. %d filter row(s) completed at least 6 rounds, expected at least %d.\n",
            compared, (min_rows > 1 ? min_rows : 1)
        exit 5
    }
    if (offs > 0 && two_binary) {
        printf "**Regression verdict**: RERUN. %d control row(s) did not read flat, so the two binaries differ on rows the change should not reach, as one sitting in a slow code layout does, or the rounds were too noisy to tell.%s\n\n",
            offs, tier_note
    } else if (offs > 0) {
        printf "**Regression verdict**: RERUN. %d control row(s) did not read flat, so the two variants differ on rows the switch should not reach, or the rounds were too noisy to tell.%s\n\n",
            offs, tier_note
    }
    if (offs > 0) {
        for (i = 1; i <= offs; i++) { printf "- `%s`\n", off[i] }
        if (regressions > 0) {
            print "\nRows past the gate in this run, not a result:\n"
            for (i = 1; i <= regressions; i++) { printf "- `%s`\n", regressed[i] }
        }
        exit 3
    }
    if (regressions > 0) {
        printf "**Regression verdict**: FAIL. %d row(s) regressed with the whole interval past %s%%.%s\n\n",
            regressions, threshold, tier_note
        for (i = 1; i <= regressions; i++) { printf "- `%s`\n", regressed[i] }
        exit 1
    }
    if (undecideds > 0) {
        printf "**Regression verdict**: RERUN. %d row(s) have an interval that straddles %s%%, too wide to decide. Add rounds or narrow the filter.%s\n\n",
            undecideds, threshold, tier_note
        for (i = 1; i <= undecideds; i++) { printf "- `%s`\n", undecided[i] }
        exit 3
    }
    printf "**Regression verdict**: PASS at %s%%.%s\n", threshold, tier_note
    exit 0
}
' "$RAW"
}

all_settled() {
    local v
    for v in "${VARIANTS[@]}"; do
        [[ "$(analyze decide "$1" "$v")" == stop ]] || return 1
    done
}

# One table and verdict per variant, then the run's verdict, the worst of them:
# FAIL, then NO DATA, then RERUN, then PASS.
report_variants() {
    local v section status verdict rank worst_rank=0 worst_word="" worst_status=0 summary=""
    for v in "${VARIANTS[@]}"; do
        echo "### Variant $v against a"
        echo ""
        section="$(analyze report "$DISTURBED" "$v")"
        status=$?
        verdict="$(grep -m1 -oE '^\*\*Regression verdict\*\*: [A-Z ]+' <<< "$section" | sed 's/.*: //; s/[ .]*$//')"
        printf '%s\n\n' "${section/'**Regression verdict**'/**Variant $v verdict**}"
        case "$verdict" in
            FAIL) rank=4 ;; "NO DATA") rank=3 ;; RERUN) rank=2 ;; *) rank=1 ;;
        esac
        if (( rank > worst_rank )); then
            worst_rank="$rank"; worst_word="$verdict"; worst_status="$status"
        fi
        summary+="${summary:+, }$v $verdict"
    done
    echo "**Regression verdict**: $worst_word. Each variant against a: $summary."
    return "$worst_status"
}

# --- Measure ---

LOADED_ROUNDS=""
STOPPED_EARLY=""
STARTED="$(date +%s)"
TWO_BINARY=""
KIND="same-binary"
if [[ -n "$BASE_EXE" ]]; then
    TWO_BINARY=1
    KIND="two-binary"
fi
if [[ -z "$FROM_TSV" ]]; then
    echo "=== PRISM-Q interleaved $KIND A/B ==="
    echo "  bench:     $BENCH"
    echo "  filter:    $FILTER"
    [[ -n "$CONTROL_FILTER" ]] && echo "  control:   $CONTROL_FILTER"
    echo "  features:  $FEATURES"
    [[ -n "$TWO_BINARY" ]] && echo "  binaries:  a $BASE_EXE, b $EXE"
    echo "  tier:      $TIER, $ROUNDS rounds, $SAMPLES samples, ${WARM_UP}s + ${WINDOW}s windows"
    echo "  threshold: ${THRESHOLD}%"
    echo ""

    if [[ -n "$EXE" ]]; then
        [[ -f "$EXE" ]] || { echo "Error: --exe '$EXE' does not exist." >&2; exit 5; }
        RUN_EXE="$EXE"
        PROVENANCE="supplied via \`--exe\`, not built here"
    else
        # bench_ab.sh --build-only waits on the MEASURING marker itself; it gets
        # this run's --wait-idle and --force-lock, and exits 2 if still held.
        RUN_EXE="$WORKDIR/exe"
        build_status=0
        bash "$SCRIPT_DIR/bench_ab.sh" --project-dir "$PROJECT_DIR" --build-only "$RUN_EXE" \
            --build-dir "$PROJECT_DIR" --bench "$BENCH" --profile "$PROFILE" \
            --features "$FEATURES" --wait-idle "$WAIT_IDLE" \
            ${LIGHT:+--light} ${FORCE_LOCK:+--force-lock} || build_status=$?
        if (( build_status != 0 )); then
            exit "$(( build_status == 2 ? 2 : 5 ))"
        fi
        PROVENANCE="built from the working tree"
    fi
    COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]] && COMMIT="$COMMIT with uncommitted changes"

    echo ">>> smoke test: every row once per variant in Criterion's test mode"
    for v in a "${VARIANTS[@]}"; do smoke_test "$v"; done
    echo ""

    if [[ -z "$OUT" ]]; then
        OUT="$PROJECT_DIR/bench_results/ix-$(date +%Y-%m-%d_%H%M%S).md"
    fi
    bench_lock_acquire "$PROJECT_DIR" bench_interleave.sh "$FILTER" "$OUT" "$FORCE_LOCK" || exit 2
    preflight
    echo ">>> warmup: one discarded invocation per variant"
    warm_start="$(date +%s)"
    slot=0
    for v in a "${VARIANTS[@]}"; do slot=$(( slot + 1 )); run_slot 0 "$slot" "$v"; done
    : > "$RAW"
    per_slot=$(( ($(date +%s) - warm_start + 1) / slot ))
    printf '>>> projected: about %d min for %d rounds\n\n' $(( (per_slot * 2 * slot + 2) * ROUNDS / 60 + 1 )) "$ROUNDS"

    round=1
    while :; do
        run_round "$round"
        disturbed="$(disturbed_text)"
        undisturbed=$(( round - $(wc -w <<< "$disturbed") ))
        (( undisturbed < ROUNDS && round < ROUNDS + ROUNDS / 2 )) || break
        if [[ -z "$NO_EARLY_STOP" ]] && (( undisturbed >= 6 )) && all_settled "$disturbed"; then
            STOPPED_EARLY="$undisturbed"
            echo ">>> every verdict settled after $undisturbed undisturbed round(s); stopping early"
            break
        fi
        (( round < ROUNDS )) || echo ">>> $(( round - undisturbed )) round(s) disturbed so far; running a replacement"
        round=$(( round + 1 ))
    done
    ROUNDS_RUN="$round"
    WALL="$(( ($(date +%s) - STARTED) / 60 )) min $(( ($(date +%s) - STARTED) % 60 )) s"
else
    [[ -f "$FROM_TSV" ]] || { echo "Error: --from-tsv '$FROM_TSV' does not exist." >&2; exit 5; }
    awk -F'\t' 'NF >= 6' "$FROM_TSV" > "$RAW"
    IFS=',' read -r -a VARIANTS <<< "$(awk -F'\t' '$3 != "a" { print $3 }' "$RAW" | sort -u | paste -sd, -)"
    LOADED_ROUNDS="$(awk -F'\t' '$1 == "#loaded" { print $2 }' "$FROM_TSV")"
    if grep -q $'^#two-binary\t' "$FROM_TSV"; then
        TWO_BINARY=1
        KIND="two-binary"
    fi
    PROVENANCE="from tsv"; COMMIT="from tsv"; WALL="from tsv"
    ROUNDS="$(awk -F'\t' '$1 > m { m = $1 } END { print m + 0 }' "$RAW")"
    ROUNDS_RUN="$ROUNDS"
fi
DISTURBED="$(disturbed_text)"

# --- Report ---

if [[ -z "$OUT" ]]; then
    OUT="$PROJECT_DIR/bench_results/ix-$(date +%Y-%m-%d_%H%M%S).md"
fi
mkdir -p "$(dirname "$OUT")"
if [[ -z "$FROM_TSV" ]]; then
    cp "$RAW" "${OUT%.md}.tsv"
    [[ -z "$LOADED_ROUNDS" ]] || printf '#loaded\t%s\n' "$LOADED_ROUNDS" >> "${OUT%.md}.tsv"
    [[ -z "$TWO_BINARY" ]] || printf '#two-binary\t%s\t%s\n' "$BASE_EXE" "$EXE" >> "${OUT%.md}.tsv"
fi

set +e
{
    if [[ "$PROFILE" == "bench-triage" ]]; then
        echo "## Interleaved $KIND A/B: \`$BENCH\` [TRIAGE ONLY (thin LTO, non-gating)]"
    else
        echo "## Interleaved $KIND A/B: \`$BENCH\`"
    fi
    echo ""
    echo "| Setting | Value |"
    echo "| --- | --- |"
    echo "| Filter | \`${FILTER:-from tsv}\` |"
    [[ -n "$CONTROL_FILTER" ]] && echo "| Control filter | \`$CONTROL_FILTER\` |"
    if [[ -n "$TWO_BINARY" ]]; then
        echo "| Mode | two binaries: a runs \`--base-exe\`, b runs \`--exe\`, every invocation with \`PRISM_BENCH_VARIANT=a\` and otherwise the same environment |"
        echo "| Layout check | two binaries carry two code layouts, which this mode cannot cancel; the control rows carry the check, and a control off zero reads RERUN |"
        if [[ -n "$FROM_TSV" ]]; then
            echo "| Binaries | from tsv |"
        else
            echo "| Binaries | a \`$BASE_EXE\`, b \`$EXE\`, both supplied, not built here; checkout at commit $COMMIT |"
        fi
        echo "| Variants | a and b, one process per invocation |"
    elif (( ${#VARIANTS[@]} == 1 )); then
        echo "| Binary | $PROVENANCE, commit $COMMIT |"
        echo "| Variants | a and ${VARIANTS[0]} of \`PRISM_BENCH_VARIANT\`, one process per invocation |"
    else
        echo "| Binary | $PROVENANCE, commit $COMMIT |"
        echo "| Variants | a against each of $(IFS=,; echo "${VARIANTS[*]}" | sed 's/,/, /g') of \`PRISM_BENCH_VARIANT\`, one process per invocation |"
    fi
    echo "| Features | \`$FEATURES\` |"
    if [[ "$PROFILE" == "bench-triage" ]]; then
        echo "| Bench profile | \`bench-triage\` (\`lto = \"thin\"\`, \`codegen-units = 16\`, \`debug = \"line-tables-only\"\`), TRIAGE ONLY (thin LTO, non-gating) |"
    else
        echo "| Bench profile | \`bench\` (\`lto = \"fat\"\`, \`codegen-units = 1\`, \`debug = \"line-tables-only\"\`) |"
    fi
    echo "| Tier | $TIER_ROW |"
    echo "| Rounds | $ROUNDS_RUN run toward $ROUNDS undisturbed, A B B A then B A A B, after one discarded invocation per variant |"
    if [[ -n "$FROM_TSV" ]]; then
        echo "| Early stop | from tsv |"
    elif [[ -n "$NO_EARLY_STOP" ]]; then
        echo "| Early stop | off (\`--no-early-stop\`) |"
    elif [[ -n "$STOPPED_EARLY" ]]; then
        echo "| Early stop | Stopped after $STOPPED_EARLY undisturbed rounds, every verdict settled |"
    else
        echo "| Early stop | not taken |"
    fi
    echo "| Criterion | $CRITERION_ROW (groups that pin their own keep it) |"
    echo "| Estimate | \`$ESTIMATE\` of each invocation; median paired change across rounds, 95% interval from order statistics |"
    if (( MAX_HOST_LOAD > 0 )); then
        echo "| Host load guard | ${MAX_HOST_LOAD}% of all CPUs, read before each round |"
        (( SETTLE > 0 )) && echo "| Settle | ${SETTLE}s under the guard before the first invocation |"
    else
        echo "| Host load guard | off |"
    fi
    echo "| CPU | $(host_cpu) |"
    echo "| OS | $(uname -srm) |"
    echo "| Toolchain | $(rustc --version 2>/dev/null || echo unknown) |"
    echo "| Wall time | $WALL |"
    echo "| Threshold | ${THRESHOLD}% |"
    echo "| Disturbed cutoff | ${DISTURBED_THRESHOLD}% same-variant spread on the median row |"
    echo ""
    if (( ${#VARIANTS[@]} == 1 )); then
        analyze report "$DISTURBED" "${VARIANTS[0]}"
    else
        report_variants
    fi
} > "$OUT"
STATUS=$?
set -e

echo "=== report: $OUT ==="
cat "$OUT"
FINAL=1
exit "$STATUS"
