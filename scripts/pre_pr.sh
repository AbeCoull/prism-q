#!/usr/bin/env bash
# Run the local gate plus the extra checks a branch's diff owes before it becomes a
# pull request.
#
# The standard gate builds `parallel` with the local toolchain on one platform. Each
# extra check below mirrors a CI job that has gone red after that gate passed, and
# runs only when the diff can reach it. The diff is read against the merge base of
# HEAD with origin/main and covers committed, staged, unstaged and untracked files.
#
# Checks and what triggers them:
#
#   audit-layout       every run; warns, never fails. A new #[path] module attribute or
#                      a `_ =>` arm added to a match over Gate variants.
#   audit-arch         any .rs file or scripts/arch_audit.py
#                      baseline. Enforces the internal src/ module DAG, the 1,500-line
#                      file and 600-line mod.rs ratchets across src/ and
#                      bindings/python/src/, the bench-internal pub boundary, and
#                      Backend trait hygiene for pub modules under src/backend/.
#   audit-*            every run. A bench_variant switch left in src/ or benches/;
#                      an edit to CHANGELOG.md, which git-cliff writes at release.
#   local-hook         when .git/hooks/pre-pr-local exists, runs it with the diff
#                      records file and main checkout path.
#   fmt                a .rs file
#   clippy, tests      a Rust input: .rs, Cargo manifests, src/, tests/, benches/,
#                      examples/, tools/, bindings/, lint or toolchain config
#   doctest            src/, the manifests, or a page src/lib.rs includes for doctests
#   doc-build          a `///` or `//!` line under src/
#   public-api, semver, parity, clippy-py
#                      a `pub` item line under src/, or a line inside a `pub` enum,
#                      struct, trait or union; parity also on public-api.txt or
#                      parity.toml, clippy-py also on bindings/
#   clippy-tools       a change under tools/ or a public item change under src/
#   clippy-no-default  a .rs file
#   clippy-<target>    a target_os, target_arch, target_feature or similar cfg line;
#                      the Linux and macOS targets the host has installed
#   check-gpu-dist     src/sim/dispatch.rs, a cfg(feature) line, Cargo.toml, a GPU or
#                      distributed path below, or a changed file gated on gpu or
#                      distributed: one that carries `feature = "gpu"` or
#                      `feature = "distributed"`, or a manifest target requiring either
#   check-bench-internal
#                      Cargo.toml or a changed file gated on bench-internal, the same
#                      way; no other check enables that feature
#   nextest-dist       src/distributed/ or src/backend/distributed_statevector/
#   clippy-pulse, nextest-pulse, doc-pulse
#                      src/pulse/ or tests/pulse_compile.rs, built with the
#                      unstable-pulse feature no other check enables
#   test:<script>      scripts/X.sh or scripts/X_test.sh, for each of scripts/X_test.sh
#                      and scripts/X_*_test.sh that exists
#   py-tools           a Python file under scripts/
#   sh-syntax          a .sh file
#   owed-gpu, owed-mpi printed, never run, since they need the card or the MSVC and
#                      MS-MPI environment. owed-gpu: a GPU path (src/gpu/, a source
#                      file with gpu in its name, the GPU golden and census tests, and
#                      what scripts/test-gpu.ps1 names: the gate set in src/gates/mod.rs
#                      and data.rs, src/circuit/fusion.rs and its _phase, _rzz and
#                      _stage passes, the diagonal batch tables), or a changed line
#                      naming gpu or device
#                      in a file that carries `feature = "gpu"`. owed-mpi: the MPI
#                      surface
#
# PRE_PR_CHANGED_FILES, with --plan only, names a file of changed paths, one per line,
# read in place of the diff. No line is read then, so triggers on line content stay
# quiet. scripts/pre_pr_plan_test.sh drives the plan through it.
#
# The public-api and semver checks skip, saying why, when the pinned nightly or the
# tool is missing. Their pins and feature lists are read from .github/workflows/ci.yml.
#
# Usage:
#   scripts/pre_pr.sh [options]
#
# Options:
#   --base REF     diff against REF instead of the merge base with origin/main
#   --plan         list every check, whether it runs, and what triggered it, then stop
#   --skip-gate    run the audits and the extras, not fmt, clippy, tests or doctest
#   --isolated     run the tests under nextest, one process per test, as CI does; slower,
#                  and tells a real failure from one test disturbing another
#   --fail-fast    stop at the first failing check
#   --run-owed     run owed-gpu and owed-mpi checks when triggered instead of only printing them
#   --title TEXT   the pull request title, counted with the commit subjects when
#                  semver-checks resolves the release type, as CI does
#
# Exit status: 0 when every check passed or was skipped, 1 when any failed, and 2
# when a benchmark measurement holds the host (see bench_lock.sh) and --plan is not set.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
# shellcheck source=scripts/bench_lock.sh
source "$SCRIPT_DIR/bench_lock.sh"

BASE=""
PLAN=""
SKIP_GATE=""
FAIL_FAST=""
ISOLATED=""
RUN_OWED=""
TITLE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base)      BASE="$2"; shift 2 ;;
        --plan)      PLAN=1; shift ;;
        --skip-gate) SKIP_GATE=1; shift ;;
        --fail-fast) FAIL_FAST=1; shift ;;
        --isolated)  ISOLATED=1; shift ;;
        --run-owed)  RUN_OWED=1; shift ;;
        --title)     TITLE="$2"; shift 2 ;;
        -h|--help)   awk 'NR > 1 && !/^#/ { exit } NR > 1' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)           echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

cd "$PROJECT_DIR" || exit 1

if [[ -n "${PRE_PR_CHANGED_FILES:-}" && -z "$PLAN" ]]; then
    echo "Error: PRE_PR_CHANGED_FILES is read with --plan only; unset it to run the checks" >&2
    exit 1
fi

LOCK="$(bench_lock_path "$PROJECT_DIR")"
if [[ -z "$PLAN" && -f "$LOCK" ]]; then
    lock_pid="$(awk '/^pid: / { print $2; exit }' "$LOCK")"
    if [[ -n "$lock_pid" ]] && kill -0 "$lock_pid" 2>/dev/null; then
        echo "Error: a measurement is running on this host. $LOCK says:" >&2
        sed 's/^/    /' "$LOCK" >&2
        echo "  Run this once it is gone." >&2
        exit 2
    fi
fi

if [[ -n "$BASE" ]]; then
    BASE_SHA="$(git rev-parse --verify --quiet "$BASE^{commit}")" || {
        echo "Error: unknown ref $BASE" >&2; exit 1; }
else
    BASE_SHA="$(git merge-base HEAD origin/main)" || {
        echo "Error: HEAD has no merge base with origin/main; pass --base" >&2; exit 1; }
fi

GIT_COMMON_DIR="$(git rev-parse --path-format=absolute --git-common-dir)"
MAIN_DIR="$(dirname "$GIT_COMMON_DIR")"
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

# --- Read the diff ---

mapfile -t UNTRACKED < <(git ls-files --others --exclude-standard)
mapfile -t CHANGED < <({ git diff --name-only "$BASE_SHA"; printf '%s\n' "${UNTRACKED[@]}"; } \
    | sed '/^$/d' | sort -u)

# One record per added or removed line, fields joined on the unit separator: + or -,
# the file, its line number on that side, the hunk's context line, and the text.
RECORDS="$SCRATCH/records"
{
    git diff -U0 --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ "$BASE_SHA"
    for f in "${UNTRACKED[@]}"; do
        git diff --no-index -U0 --no-color --src-prefix=a/ --dst-prefix=b/ -- /dev/null "$f"
    done
} | LC_ALL=C awk -v US=$'\x1f' '
    /^diff / { header = 1; next }
    header && /^--- / { old = substr($0, 5); sub(/^a\//, "", old); next }
    header && /^\+\+\+ / {
        new = substr($0, 5); sub(/^b\//, "", new)
        file = (new == "/dev/null") ? old : new
        next
    }
    /^@@ / {
        header = 0
        split($0, h, " ")
        o = h[2]; sub(/^-/, "", o); sub(/,.*/, "", o); oline = o + 0
        n = h[3]; sub(/^\+/, "", n); sub(/,.*/, "", n); nline = n + 0
        ctx = $0; sub(/^@@ [^@]* @@ ?/, "", ctx)
        next
    }
    header { next }
    /^\+/ { print "+" US file US nline US ctx US substr($0, 2); nline++; next }
    /^-/  { print "-" US file US oline US ctx US substr($0, 2); oline++; next }
' > "$RECORDS"

if [[ -n "${PRE_PR_CHANGED_FILES:-}" ]]; then
    UNTRACKED=()
    mapfile -t CHANGED < <(tr -d '\r' < "$PRE_PR_CHANGED_FILES" | sed '/^$/d' | sort -u)
    : > "$RECORDS"
fi

# The first changed file matching the regex.
first_file() {
    printf '%s\n' "${CHANGED[@]}" | grep -m1 -E -- "$1"
}

# The first line matching kinds $1, file $2 and text $3 (regexes), as file:line: text.
first_hit() {
    K="$1" F="$2" T="$3" LC_ALL=C awk -F $'\x1f' '
        $1 ~ ENVIRON["K"] && $2 ~ ENVIRON["F"] && $5 ~ ENVIRON["T"] {
            t = $5; sub(/^[[:space:]]+/, "", t)
            printf "%s:%s: %s\n", $2, $3, substr(t, 1, 70); exit
        }' "$RECORDS"
}

# Like first_hit, matching the hunk's context line instead of a file, and only lines
# that carry code.
first_hit_in_context() {
    F="$1" C="$2" LC_ALL=C awk -F $'\x1f' '
        $2 ~ ENVIRON["F"] && $4 ~ ENVIRON["C"] && $5 !~ /^[[:space:]]*(\/\/.*)?$/ {
            t = $5; sub(/^[[:space:]]+/, "", t)
            printf "%s:%s: %s (in %s)\n", $2, $3, substr(t, 1, 50), substr($4, 1, 40); exit
        }' "$RECORDS"
}

# Manifest targets with required features, as `path<TAB>feature feature ...`.
parse_manifest_targets() {
    local manifest="$1" prefix="$2"
    [[ -f "$manifest" ]] || return 0
    tr -d '\r' < "$manifest" | LC_ALL=C awk -v prefix="$prefix" '
        function flush() {
            if (kind != "" && req != "") print prefix (path != "" ? path : dir[kind] "/" name ".rs") "\t" req
            kind = ""; name = ""; path = ""; req = ""
        }
        BEGIN { dir["bench"] = "benches"; dir["example"] = "examples"; dir["test"] = "tests"; dir["bin"] = "src/bin" }
        /^\[\[(bench|example|test|bin)\]\]/ { flush(); kind = $0; gsub(/[][]/, "", kind); next }
        /^\[/ { flush(); next }
        kind != "" && /^(name|path|required-features)[[:space:]]*=/ {
            key = $0; sub(/[[:space:]]*=.*/, "", key)
            value = $0; sub(/^[^=]*=[[:space:]]*/, "", value); gsub(/[]["]/, "", value); gsub(/,[[:space:]]*/, " ", value)
            if (key == "name") name = value; else if (key == "path") path = value; else req = value
        }
        END { flush() }'
}
MANIFEST_TARGETS="$(parse_manifest_targets Cargo.toml ""; parse_manifest_targets tools/Cargo.toml "tools/")"

# The first changed file gated on feature $1: a .rs file that carries
# `feature = "$1"`, or a manifest target that requires it. Prints the file and why.
gated_file() {
    local feature="$1" f
    for f in "${CHANGED[@]}"; do
        if [[ "$f" == *.rs && -f "$f" ]] && grep -q -E "feature[[:space:]]*=[[:space:]]*\"$feature\"" "$f"; then
            printf '%s (carries feature = "%s")\n' "$f" "$feature"; return
        fi
        if F="$f" X="$feature" awk -F '\t' '$1 == ENVIRON["F"] && (" " $2 " ") ~ (" " ENVIRON["X"] " ") { hit = 1 }
            END { exit !hit }' <<< "$MANIFEST_TARGETS"; then
            printf '%s (a target that requires %s)\n' "$f" "$feature"; return
        fi
    done
}

# The first added or removed line naming gpu or device, in its text or its hunk's
# context line, in a changed file that carries `feature = "gpu"`.
gpu_line_hit() {
    local f files=""
    for f in "${CHANGED[@]}"; do
        [[ "$f" == *.rs && -f "$f" ]] && grep -q -E 'feature[[:space:]]*=[[:space:]]*"gpu"' "$f" \
            && files+="$f"$'\n'
    done
    [[ -z "$files" ]] && return 0
    FILES="$files" LC_ALL=C awk -F $'\x1f' '
        BEGIN { n = split(ENVIRON["FILES"], list, "\n"); for (i = 1; i <= n; i++) gated[list[i]] = 1 }
        ($2 in gated) && ($5 ~ /[Gg][Pp][Uu]|[Dd]evice/ || $4 ~ /[Gg][Pp][Uu]|[Dd]evice/) {
            t = $5; sub(/^[[:space:]]+/, "", t)
            printf "%s:%s: %s\n", $2, $3, substr(t, 1, 70); exit
        }' "$RECORDS"
}

ci_env() {
    sed -n "s/^  $1: //p" .github/workflows/ci.yml | head -1
}

find_python_stdlib() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
            printf '%s' "$candidate"
            return 0
        fi
    done
    return 1
}

find_python() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import pytest' >/dev/null 2>&1; then
            printf '%s' "$candidate"
            return 0
        fi
    done
    return 1
}

LOCAL_HOOK=""
if [[ -f "$GIT_COMMON_DIR/hooks/pre-pr-local" ]]; then
    LOCAL_HOOK="$GIT_COMMON_DIR/hooks/pre-pr-local"
fi

LINT=(-- -D warnings -D clippy::undocumented_unsafe_blocks)
DOC_FEATURES="$(ci_env CI_DOC_FEATURES)"
DOC_FEATURES="${DOC_FEATURES:-parallel,gpu,distributed}"
API_NIGHTLY="$(ci_env API_NIGHTLY)"
API_TOOL_VERSION="$(ci_env API_TOOL_VERSION)"
# Under PRE_PR_CHANGED_FILES no toolchain is read: a rustc or rustup call can make
# rustup install the pinned toolchain on a runner that has none.
HOST_TARGET=""
RUSTC_VERSION="not read under PRE_PR_CHANGED_FILES"
if [[ -z "${PRE_PR_CHANGED_FILES:-}" ]]; then
    HOST_TARGET="$(rustc -vV 2>/dev/null | sed -n 's/^host: //p')"
    RUSTC_VERSION="$(rustc --version 2>/dev/null). CI takes the newest stable."
fi

# --- Checks ---

run_local_hook() {
    bash "$LOCAL_HOOK" "$RECORDS" "$MAIN_DIR"
}

audit_bench_switch() {
    local hits
    hits="$(git grep -n --untracked -e bench_variant -- src benches \
        | grep -v -E '^(src/env_knobs\.rs|benches/README\.md):' \
        | grep -v -E '^src/lib\.rs:[0-9]+:[[:space:]]*(pub (use|fn) |crate::env_knobs::)')"
    [[ -z "$hits" ]] && return 0
    echo "A bench_variant switch is still in the tree. A default build runs variant A,"
    echo "so the measured change never ships until the switch is gone:"
    printf '  %s\n' "$hits"
    return 1
}

audit_changelog() {
    echo "CHANGELOG.md is written by git-cliff at release from the commit subjects."
    echo "Revert the edit; a user-visible change goes in the PR title, with ! when breaking."
    return 1
}

audit_arch() {
    "$PYTHON_STDLIB" scripts/arch_audit.py --base "$BASE"
}

# Warnings for the code organization rules, one per line. Never fails the run.
layout_warnings() {
    local f n gate_arm
    # A #[path] line counts as new unless the same text was removed elsewhere (a move).
    LC_ALL=C awk -F $'\x1f' '
        $5 !~ /^[[:space:]]*#\[(cfg_attr\(.*,[[:space:]]*)?path[[:space:]]*=/ || $2 !~ /^src\/.*\.rs$/ { next }
        { t = $5; gsub(/^[[:space:]]+|[[:space:]]+$/, "", t) }
        $1 == "-" { gone[t] = 1; next }
        { added[$2 ":" $3] = t }
        END {
            for (k in added) if (!(added[k] in gone))
                printf "%s: new #[path] module; give the module a directory and a sibling tests.rs\n", k
        }' "$RECORDS" | sort
    # Exit 0 when line n sits at the arm depth of the innermost enclosing match and an
    # earlier arm pattern of that match opens with Gate::. Strings, chars and line
    # comments are blanked first so their brackets do not count.
    gate_arm="$(cat <<'AWK'
function strip(s) {
    gsub(sprintf("%c%c.", 92, 92), "", s)
    gsub(/"[^"]*"/, "\"\"", s)
    gsub(/'[^']'/, "' '", s)
    sub(/\/\/.*/, "", s)
    return s
}
NR == n { hit = sp > 0 && body[sp] == depth && gate[sp]; done = 1; exit }
{
    s = strip($0)
    if (sp > 0 && depth == body[sp] && !arrow \
        && s ~ /^[[:space:]]*(\|[[:space:]]*)?&?([a-z_][a-z0-9_]*[[:space:]]*@[[:space:]]*)?(Some\([[:space:]]*)?&?((crate::)?gates::)?Gate::[A-Z]/) gate[sp] = 1
    depth += gsub(/[{([]/, "&", s) - gsub(/[})\]]/, "&", s)
    while (sp > 0 && depth < body[sp]) sp--
    if (s ~ /(^|[^A-Za-z0-9_])match[[:space:]].*\{[[:space:]]*$/) { body[++sp] = depth; gate[sp] = 0 }
    if (s ~ /[^[:space:]]/) arrow = s ~ /=>[[:space:]]*$/
}
END { exit !(done && hit) }
AWK
)"
    LC_ALL=C awk -F $'\x1f' '$1 == "+" && $2 ~ /^src\/.*\.rs$/ && $5 ~ /^[[:space:]]*_[[:space:]]*=>/ {
        print $2 " " $3 }' "$RECORDS" | while read -r f n; do
        if LC_ALL=C awk -v n="$n" "$gate_arm" "$f"; then
            echo "$f:$n: \`_ =>\` arm in a match over Gate; list the variants so a new one fails to compile"
        fi
    done
}

check_fmt()          { cargo fmt --all -- --check; }
check_clippy()       { cargo clippy --all-targets --features parallel "${LINT[@]}"; }
# One process per test binary: starting a process per test costs several times the
# tests themselves on Windows. A test that changes process-wide state has its own binary.
check_tests() {
    if [[ -n "$ISOLATED" ]]; then
        cargo nextest run --features parallel
        return
    fi
    cargo test --lib --bins --tests --no-fail-fast --features parallel && return 0
    echo "Rerun with --isolated: a test that passes there is disturbed by another test."
    return 1
}
check_doctest()      { cargo test --doc --features parallel; }
check_no_default()   { cargo clippy --all-targets --no-default-features "${LINT[@]}"; }
check_gpu_dist() {
    cargo check --all-targets --features "parallel gpu distributed" || return 1
    [[ -z "$TOOLS_HIT" ]] || cargo check -p prism-q-tools --all-targets --features "parallel gpu distributed"
}
check_bench_internal() {
    cargo check --all-targets --features "parallel gpu distributed bench-internal" || return 1
    [[ -z "$TOOLS_HIT" ]] || cargo check -p prism-q-tools --all-targets --features "parallel gpu distributed bench-internal"
}
check_clippy_py()    { cargo clippy -p prism-q-py --all-targets "${LINT[@]}"; }
check_clippy_tools() { cargo clippy -p prism-q-tools --all-targets --features parallel "${LINT[@]}"; }
check_nextest_dist() {
    cargo nextest run --cargo-profile dev --features "parallel distributed" \
        --lib --test integration --test prob_output_cap -E 'test(distributed)'
}
check_clippy_pulse() { cargo clippy --all-targets --features "parallel unstable-pulse" "${LINT[@]}"; }
check_nextest_pulse() {
    cargo nextest run --cargo-profile dev --features "parallel unstable-pulse" \
        --lib --test pulse_compile -E 'not kind(lib) or test(/^pulse::/)'
}

check_doc_build() {
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features "${DOC_FEATURES//,/ }"
}

check_doc_pulse() {
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features "${DOC_FEATURES//,/ } unstable-pulse"
}

# stacker's build script assembles for the target, so a cross check needs a C
# toolchain for it. On Windows the clang and llvm-ar that Visual Studio bundles serve.
check_cross() {
    local tools=() bin var="${1//-/_}"
    for bin in "/c/Program Files"{," (x86)"}/"Microsoft Visual Studio"/*/*/VC/Tools/Llvm/x64/bin; do
        [[ -x "$bin/clang.exe" ]] && tools=("CC_$var=$bin/clang.exe" "AR_$var=$bin/llvm-ar.exe")
    done
    env "${tools[@]}" cargo clippy --target "$1" --lib --features parallel "${LINT[@]}"
}

check_public_api() {
    local now="$SCRATCH/public-api.txt"
    cargo +"$API_NIGHTLY" public-api --features "$DOC_FEATURES" -sss > "$now" || return 1
    diff -u --strip-trailing-cr docs/architecture/public-api.txt "$now" && return 0
    echo "The public API changed. If intended, regenerate the snapshot with"
    echo "  cargo +$API_NIGHTLY public-api --features \"$DOC_FEATURES\" -sss > docs/architecture/public-api.txt"
    return 1
}

check_semver() {
    local tag subjects bodies level
    tag="$(git describe --tags --abbrev=0 --match 'v[0-9]*')" || return 1
    subjects="$(git log --format=%s "$tag..HEAD")"$'\n'"$TITLE"
    bodies="$(git log --format=%b "$tag..HEAD")"
    level="$(bash -c 'source scripts/release_bump_level.sh && conventional_bump_level "$1" "$2"' \
        _ "$subjects" "$bodies")" || return 1
    level="${level/none/patch}"
    echo "semver-checks against $tag as a $level release"
    cargo semver-checks --package prism-q --baseline-version "${tag#v}" --release-type "$level" \
        --only-explicit-features --features "$DOC_FEATURES"
}

check_parity() {
    "$PYTHON" -m pytest -q bindings/python/tests/test_parity.py -k "not resolves"
}

check_py_tools() {
    "$PYTHON_STDLIB" -m unittest discover -s scripts -p 'test_*.py'
}

check_script_test() { bash "$1"; }

check_sh_syntax() {
    local f status=0
    for f in "${SH_FILES[@]}"; do
        [[ -f "$f" ]] || continue
        bash -n "$f" || status=1
    done
    return "$status"
}

check_owed_gpu() {
    if command -v powershell.exe >/dev/null 2>&1; then
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/test-gpu.ps1
    elif command -v pwsh >/dev/null 2>&1; then
        pwsh -NoProfile -File scripts/test-gpu.ps1
    else
        echo "Error: powershell.exe or pwsh is required to run scripts/test-gpu.ps1" >&2
        return 1
    fi
}

check_owed_mpi() {
    if command -v powershell.exe >/dev/null 2>&1; then
        powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \
            '$ErrorActionPreference = "Stop"; . .\scripts\mpi-env.ps1; cargo clippy --all-targets --all-features -- -D warnings -D clippy::undocumented_unsafe_blocks; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; cargo nextest run --all-features -E "test(distributed)"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; & .\scripts\test-mpi.ps1'
    elif [[ -f scripts/test-mpi.sh ]]; then
        cargo clippy --all-targets --features "parallel distributed-mpi" "${LINT[@]}" \
            && bash scripts/test-mpi.sh --require
    else
        echo "Error: no MPI test runner available for this host" >&2
        return 1
    fi
}

# Checks that never invoke Cargo can run concurrently without target directory contention.
is_parallel_safe() {
    case "$1" in
        local-hook|audit-bench-switch|audit-changelog|audit-arch|parity|py-tools|sh-syntax|test:*)
            return 0 ;;
        *)  return 1 ;;
    esac
}

# --- Plan ---

NAMES=()
ACTIONS=()
REASONS=()
COMMANDS=()

add() {
    NAMES+=("$1"); ACTIONS+=("$2"); REASONS+=("$3"); COMMANDS+=("${*:4}")
}

run_if() {
    local name="$1" trigger="$2" quiet="$3"
    shift 3
    if [[ -n "$trigger" ]]; then
        add "$name" run "$trigger" "$*"
    else
        add "$name" skip "$quiet"
    fi
}

if [[ -n "$LOCAL_HOOK" ]]; then
    add local-hook run "every run" run_local_hook
else
    add local-hook skip "no local pre-pr hook"
fi
PYTHON_STDLIB="$(find_python_stdlib)"
ARCH_HIT="$(first_file '^src/.*\.(rs|cu)$|^bindings/python/src/.*\.rs$|^scripts/arch_audit\.py$')"
if [[ -z "$ARCH_HIT" ]]; then
    add audit-arch skip "no src/, bindings/python/src/, or arch audit change"
elif [[ -z "$PYTHON_STDLIB" ]]; then
    add audit-arch skip "no Python on PATH"
else
    add audit-arch run "$ARCH_HIT" audit_arch
fi
add audit-bench-switch run "every run" audit_bench_switch
run_if audit-changelog "$(first_file '^CHANGELOG\.md$')" "CHANGELOG.md untouched" audit_changelog
LAYOUT_WARNINGS="$(layout_warnings)"
if [[ -n "$LAYOUT_WARNINGS" ]]; then
    add audit-layout warn "$(grep -c . <<< "$LAYOUT_WARNINGS") code organization warning(s), listed above the summary"
else
    add audit-layout skip "no code organization warning"
fi

RS_FILE="$(first_file '\.rs$')"
RUST_INPUT="$(printf '%s\n' "${CHANGED[@]}" | grep -v -E '\.md$' \
    | grep -m1 -E '\.rs$|(^|/)Cargo\.(toml|lock)$|^(src|tests|benches|examples|tools|bindings)/|^(clippy|rustfmt|rust-toolchain)\.toml$|^\.cargo/|^\.config/')"
mapfile -t DOC_PAGES < <(sed -n 's/.*include_str!("\.\.\/\([^"]*\.md\)").*/\1/p' src/lib.rs)
DOCTEST_INPUT="$(first_file '^src/|(^|/)Cargo\.(toml|lock)$')"
if [[ -z "$DOCTEST_INPUT" ]]; then
    for page in "${DOC_PAGES[@]}"; do
        DOCTEST_INPUT="$(printf '%s\n' "${CHANGED[@]}" | grep -m1 -x -F -- "$page")" && break
    done
fi

if [[ -n "$SKIP_GATE" ]]; then
    for name in fmt clippy tests doctest; do add "$name" skip "--skip-gate"; done
else
    run_if fmt "$RS_FILE" "no .rs file changed" check_fmt
    run_if clippy "$RUST_INPUT" "no Rust input changed" check_clippy
    run_if tests "$RUST_INPUT" "no Rust input changed" check_tests
    run_if doctest "$DOCTEST_INPUT" "no src/, manifest or doctested page changed" check_doctest
fi

run_if clippy-no-default "$RS_FILE" "no .rs file changed" check_no_default

CROSS_HIT="$(first_hit '^[+-]$' '\.rs$' 'target_(os|arch|feature|family|env|vendor|pointer_width)|cfg!?\((unix|windows)')"
INSTALLED_TARGETS=""
[[ -n "$CROSS_HIT" ]] && INSTALLED_TARGETS="$(rustup target list --installed 2>/dev/null)"
for target in x86_64-unknown-linux-gnu aarch64-apple-darwin; do
    name="clippy-${target%%-*}-${target#*-*-}"
    if [[ -z "$CROSS_HIT" ]]; then
        add "$name" skip "no platform cfg line changed"
    elif [[ "$target" == "$HOST_TARGET" ]]; then
        add "$name" skip "host target, covered by clippy"
    elif ! grep -qx -- "$target" <<< "$INSTALLED_TARGETS"; then
        add "$name" skip "target missing: rustup target add $target"
    else
        add "$name" run "$CROSS_HIT" check_cross "$target"
    fi
done
CROSS_UNBUILT="$(first_hit '^[+-]$' '^(examples|tools|tests|benches|bindings)/' 'target_(os|arch)')"

# What scripts/test-gpu.ps1 says owes a device run: device code, plus the gate set,
# the fusion passes the device profile runs, and the diagonal batch tables the
# device kernels read.
GPU_PATHS='^src/gpu/|^src/(.*/)?[^/]*gpu[^/]*\.rs$|^tests/(golden_gpu[^/]*\.rs|gpu_pass_census\.rs|gpu_device/)'
GPU_PATHS+='|^src/gates/(mod|data)\.rs$|^src/circuit/fusion/(mod|phase|rzz|stage/mod)\.rs$'
GPU_PATHS+='|^src/backend/statevector/kernels/batch_tables/mod\.rs$'
GPU_PATHS+='|^src/engines/(spectral_dm|supersite|unified_pauli|adjoint_gradient)/|^src/backend/real_statevector/'
DIST_PATHS='^src/(distributed|backend/distributed_statevector)/'
GPU_DIST_HIT="$(first_file '^src/sim/dispatch(/|\.rs$)')"
GPU_DIST_HIT="${GPU_DIST_HIT:-$(first_hit '^[+-]$' '\.rs$' 'cfg(_attr)?!?\(.*feature')}"
GPU_DIST_HIT="${GPU_DIST_HIT:-$(first_file "^(tools/)?Cargo\.toml$|$GPU_PATHS|$DIST_PATHS")}"
GPU_DIST_HIT="${GPU_DIST_HIT:-$(gated_file gpu)}"
GPU_DIST_HIT="${GPU_DIST_HIT:-$(gated_file distributed)}"
run_if check-gpu-dist "$GPU_DIST_HIT" "no dispatch, cfg(feature), GPU or distributed change" \
    check_gpu_dist

BENCH_INTERNAL_HIT="$(first_file '^(tools/)?Cargo\.toml$')"
BENCH_INTERNAL_HIT="${BENCH_INTERNAL_HIT:-$(gated_file bench-internal)}"
run_if check-bench-internal "$BENCH_INTERNAL_HIT" "no bench-internal change" check_bench_internal

PUB_HIT="$(first_hit '^[+-]$' '^src/.*\.rs$' '^[[:space:]]*pub[[:space:]]+((unsafe|async|const|extern)[[:space:]]+)*(fn|struct|enum|trait|type|const|static|mod|use|union)[[:space:]]|^[[:space:]]*pub[[:space:]]+[a-z_][a-z0-9_]*[[:space:]]*:')"
PUB_HIT="${PUB_HIT:-$(first_hit_in_context '^src/.*\.rs$' '^pub (enum|struct|trait|union) ')}"

if [[ -z "$PUB_HIT" ]]; then
    add public-api skip "no public item changed"
elif [[ -z "$API_NIGHTLY" ]] || ! rustup toolchain list 2>/dev/null | grep -q "^$API_NIGHTLY"; then
    add public-api skip "toolchain missing: rustup toolchain install $API_NIGHTLY"
elif ! installed="$(cargo public-api --version 2>/dev/null)"; then
    add public-api skip "tool missing: cargo install cargo-public-api --locked --version $API_TOOL_VERSION"
elif [[ "$installed" != *" $API_TOOL_VERSION"* ]]; then
    add public-api skip "cargo-public-api is ${installed##* }, CI pins $API_TOOL_VERSION"
else
    add public-api run "$PUB_HIT" check_public_api
fi

if [[ -z "$PUB_HIT" ]]; then
    add semver skip "no public item changed"
elif ! cargo semver-checks --version >/dev/null 2>&1; then
    add semver skip "tool missing: cargo install cargo-semver-checks --locked"
else
    add semver run "$PUB_HIT" check_semver
fi

PYTHON="$(find_python)"
PARITY_HIT="${PUB_HIT:-$(first_file '^(docs/architecture/public-api\.txt|bindings/python/parity\.toml)$')}"
if [[ -z "$PARITY_HIT" ]]; then
    add parity skip "no public item changed"
elif [[ -z "$PYTHON" ]]; then
    add parity skip "no Python with pytest on PATH"
else
    add parity run "$PARITY_HIT" check_parity
fi

PY_BINDINGS_HIT="${PUB_HIT:-$(first_file '^bindings/')}"
run_if clippy-py "$PY_BINDINGS_HIT" "no public item or bindings/ change" check_clippy_py

TOOLS_HIT="${PUB_HIT:-$(first_file '^tools/')}"
run_if clippy-tools "$TOOLS_HIT" "no public item or tools/ change" check_clippy_tools

run_if nextest-dist "$(first_file "$DIST_PATHS")" \
    "no distributed change" check_nextest_dist

PULSE_HIT="$(first_file '^(src/pulse/|tests/pulse_compile\.rs$|benches/bench_pulse\.rs$)')"
run_if clippy-pulse "$PULSE_HIT" "no pulse change" check_clippy_pulse
run_if nextest-pulse "$PULSE_HIT" "no pulse change" check_nextest_pulse
run_if doc-pulse "$PULSE_HIT" "no pulse change" check_doc_pulse

run_if doc-build "$(first_hit '^[+-]$' '^src/.*\.rs$' '^[[:space:]]*//[/!]')" \
    "no docstring changed under src/" check_doc_build

SCRIPT_TESTS=()
for f in "${CHANGED[@]}"; do
    [[ "$f" =~ ^scripts/(.+)\.sh$ ]] || continue
    stem="${BASH_REMATCH[1]%_test}"
    for test_script in "scripts/${stem}_test.sh" "scripts/${stem}"_*_test.sh; do
        [[ -f "$test_script" ]] || continue
        [[ " ${SCRIPT_TESTS[*]} " == *" $test_script "* ]] && continue
        SCRIPT_TESTS+=("$test_script")
        name="${test_script#scripts/}"
        add "test:${name%_test.sh}" run "$f" check_script_test "$test_script"
    done
done

PY_TOOLS_HIT="$(first_file '^scripts/[^/]*\.py$')"
if [[ -n "$PY_TOOLS_HIT" && -z "$PYTHON_STDLIB" ]]; then
    add py-tools skip "no Python on PATH"
else
    run_if py-tools "$PY_TOOLS_HIT" "no Python tooling changed" check_py_tools
fi

mapfile -t SH_FILES < <(printf '%s\n' "${CHANGED[@]}" | grep -E '\.sh$')
run_if sh-syntax "${SH_FILES[0]:-}" "no shell script changed" check_sh_syntax

GPU_HIT="$(first_file "$GPU_PATHS")"
GPU_HIT="${GPU_HIT:-$(gpu_line_hit)}"
if [[ -n "$GPU_HIT" ]]; then
    if [[ -n "$RUN_OWED" ]]; then
        add owed-gpu run "$GPU_HIT" check_owed_gpu
    else
        add owed-gpu owed "$GPU_HIT" \
            "scripts/test-gpu.ps1 on a host with a card; the GPU goldens fail without one"
    fi
fi
MPI_HIT="$(first_file '^src/(.*/)?([^/]*_)?mpi[^/]*$|^src/distributed/comm\.rs$|^tools/dist_mpi_check\.rs$')"
MPI_HIT="${MPI_HIT:-$(first_hit '^[+-]$' '\.(rs|toml)$' 'MpiComm|distributed-mpi')}"
if [[ -n "$MPI_HIT" ]]; then
    if [[ -n "$RUN_OWED" ]]; then
        add owed-mpi run "$MPI_HIT" check_owed_mpi
    else
        add owed-mpi owed "$MPI_HIT" \
            "--all-features clippy and nextest after . scripts/mpi-env.ps1, then scripts/test-mpi.ps1"
    fi
fi

echo "=== pre-PR checks: $(git rev-parse --short HEAD) against $(git rev-parse --short "$BASE_SHA") ==="
echo "  rustc: $RUSTC_VERSION"
echo "  files: ${#CHANGED[@]} changed, ${#UNTRACKED[@]} untracked"
for f in "${UNTRACKED[@]}"; do echo "    untracked: $f"; done
echo ""
for (( i = 0; i < ${#NAMES[@]}; i++ )); do
    printf '  %-24s %-5s %s\n' "${NAMES[i]}" "${ACTIONS[i]}" "${REASONS[i]}"
done
if [[ -n "$CROSS_UNBUILT" ]]; then
    echo ""
    echo "  A platform gate outside src/ is changed, which --lib does not build. Read its arms:"
    echo "    $CROSS_UNBUILT"
fi
print_layout_warnings() {
    [[ -z "$LAYOUT_WARNINGS" ]] && return 0
    echo ""
    echo "  Code organization warnings (do not fail the run):"
    sed 's/^/    /' <<< "$LAYOUT_WARNINGS"
}
print_layout_warnings
[[ -n "$PLAN" ]] && exit 0

# --- Run ---

fmt_time() { printf '%dm%02ds' $(( $1 / 60 )) $(( $1 % 60 )); }

STATUS=()
TIMES=()
any_failed=0
stopped=""

# Overlap independent checks outside Cargo (audits, script tests, parity, shell syntax)
# when --fail-fast is unset so they complete in one short wave before Cargo runs.
PAR_INDICES=()
PAR_PIDS=()
if [[ -z "$FAIL_FAST" ]]; then
    for (( i = 0; i < ${#NAMES[@]}; i++ )); do
        [[ "${ACTIONS[i]}" == run ]] && is_parallel_safe "${NAMES[i]}" && PAR_INDICES+=("$i")
    done
    if (( ${#PAR_INDICES[@]} > 1 )); then
        for i in "${PAR_INDICES[@]}"; do
            (
                read -r -a command <<< "${COMMANDS[i]}"
                t0=$SECONDS
                "${command[@]}" > "$SCRATCH/par-$i.log" 2>&1
                rc=$?
                printf '%d\n' "$rc" > "$SCRATCH/par-$i.rc"
                printf '%d\n' "$(( SECONDS - t0 ))" > "$SCRATCH/par-$i.sec"
            ) &
            PAR_PIDS+=("$!")
        done
        for pid in "${PAR_PIDS[@]}"; do
            wait "$pid"
        done
    else
        PAR_INDICES=()
    fi
fi

for (( i = 0; i < ${#NAMES[@]}; i++ )); do
    if [[ -n "$stopped" || "${ACTIONS[i]}" != run ]]; then
        STATUS+=("$([[ -n "$stopped" && "${ACTIONS[i]}" == run ]] && echo "-" || echo "${ACTIONS[i]^^}")")
        TIMES+=("")
        continue
    fi
    echo ""
    echo "=== ${NAMES[i]} (${REASONS[i]})"
    if [[ -f "$SCRATCH/par-$i.rc" ]]; then
        cat "$SCRATCH/par-$i.log"
        rc="$(cat "$SCRATCH/par-$i.rc")"
        elapsed="$(cat "$SCRATCH/par-$i.sec")"
        if (( rc == 0 )); then
            STATUS+=(PASS)
        else
            STATUS+=(FAIL)
            any_failed=1
        fi
        TIMES+=("$(fmt_time "$elapsed")")
        continue
    fi
    read -r -a command <<< "${COMMANDS[i]}"
    start=$SECONDS
    if "${command[@]}"; then
        STATUS+=(PASS)
    else
        STATUS+=(FAIL)
        any_failed=1
        [[ -n "$FAIL_FAST" ]] && stopped=1
    fi
    TIMES+=("$(fmt_time $(( SECONDS - start )))")
done

print_layout_warnings
echo ""
echo "=== Summary ==="
for (( i = 0; i < ${#NAMES[@]}; i++ )); do
    note=""
    [[ "${ACTIONS[i]}" != run ]] && note="${REASONS[i]}"
    [[ "${ACTIONS[i]}" == owed ]] && note="${COMMANDS[i]}"
    printf '  %-24s %-5s %7s  %s\n' "${NAMES[i]}" "${STATUS[i]}" "${TIMES[i]}" "$note"
done
[[ -n "$stopped" ]] && echo "  Stopped at the first failure (--fail-fast)."
exit "$any_failed"
