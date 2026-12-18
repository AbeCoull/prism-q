#!/usr/bin/env bash
# Usage: bash scripts/kani.sh [--list | --check | LEG...]
#
# Run the Kani legs of .github/workflows/ci.yml with the command line CI uses, on Linux
# (WSL2 or a container) with kani-verifier installed and `cargo kani setup` done. The
# legs come from the `kani` and `kani-index` matrices on x86_64 and `kani-neon` on aarch64.
# With no LEG every leg for this machine runs; `--list` prints their names; `--check`
# verifies that every `#[kani::proof]` harness in src/ is wired into CI and matched by
# the corresponding `changes` path filter.
set -euo pipefail
cd "$(dirname "$0")/.."

extract_legs() {
    local job="$1"
    tr -d '\r' < .github/workflows/ci.yml |
        awk -v job="  $job:" '
            $0 == job { inside = 1; next }
            inside && /^  [a-z]/ { exit }
            inside && /- \{ name:/ { print }
        ' |
        sed -E "s/.*name: ([^,]+), harness(es)?: '([^']*)', jobs: ([0-9]+).*/$job|\1|\3|\4/"
}

if [[ "${1:-}" == --check ]]; then
    ci_jobs_all=(kani kani-index kani-neon)
    job_filters=()
    for job in "${ci_jobs_all[@]}"; do
        legs="$(extract_legs "$job")"
        if [[ -z "$legs" ]]; then
            echo "kani.sh: parsed no legs for $job from .github/workflows/ci.yml" >&2
            exit 2
        fi
        while IFS='|' read -r j _ filters _; do
            for token in $filters; do
                job_filters+=("$j|$token")
            done
        done <<< "$legs"
    done

    kani_simd_re="$(tr -d '\r' < .github/workflows/ci.yml | sed -nE "s/.*emit kani_simd '([^']+)'.*/\1/p")"
    kani_index_re="$(tr -d '\r' < .github/workflows/ci.yml | sed -nE "s/.*emit kani_index '([^']+)'.*/\1/p")"
    kani_neon_re="$(tr -d '\r' < .github/workflows/ci.yml | sed -nE "s/.*emit kani_neon '([^']+)'.*/\1/p")"
    if [[ -z "$kani_simd_re" || -z "$kani_index_re" || -z "$kani_neon_re" ]]; then
        echo "kani.sh: failed to extract changes filter regexes from .github/workflows/ci.yml" >&2
        exit 2
    fi

    missing=0
    while IFS='|' read -r file fn_name; do
        matched_jobs=()
        for entry in "${job_filters[@]}"; do
            j="${entry%%|*}"
            token="${entry#*|}"
            if [[ "$fn_name" == *"$token"* ]]; then
                matched_jobs+=("$j")
            fi
        done
        if (( ${#matched_jobs[@]} == 0 )); then
            echo "kani.sh: orphaned Kani harness: $file ($fn_name)" >&2
            missing=1
            continue
        fi
        for j in "${matched_jobs[@]}"; do
            case "$j" in
                kani) pat="$kani_simd_re" ;;
                kani-index) pat="$kani_index_re" ;;
                kani-neon) pat="$kani_neon_re" ;;
            esac
            if ! grep -Eq "$pat" <<< "$file"; then
                echo "kani.sh: $file ($fn_name) runs in $j but does not match its changes filter" >&2
                missing=1
            fi
        done
    done < <(
        awk '
            FNR == 1 { want = 0 }
            /^[[:space:]]*\/\// { next }
            /#\[kani::proof\]/ { want = 1; next }
            want && /^[[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+\$/ { want = 0; next }
            want && /^[[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+[A-Za-z0-9_]+/ {
                line = $0
                sub(/^[[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+/, "", line)
                sub(/[^A-Za-z0-9_].*/, "", line)
                print FILENAME "|" line
                want = 0
                next
            }
            /^[[:space:]]*rowmul_words_(avx2|neon)_[A-Za-z0-9_]*:[[:space:]]*[0-9]+,/ {
                line = $0
                sub(/^[[:space:]]*/, "", line)
                sub(/:.*/, "", line)
                print FILENAME "|" line
            }
        ' $(find src -name '*.rs' | sort)
    )

    exit "$missing"
fi

case "$(uname -m)" in
    x86_64) ci_jobs=(kani kani-index) ;;
    aarch64 | arm64) ci_jobs=(kani-neon) ;;
    *) echo "kani.sh: no Kani job for $(uname -m)" >&2; exit 2 ;;
esac

# One line per leg, "job|name|harness filters|jobs", read from each matching matrix.
# Carriage returns are stripped so a checkout with CRLF line endings parses the same.
all_legs=""
for job in "${ci_jobs[@]}"; do
    legs="$(extract_legs "$job")"
    if [[ -n "$legs" ]]; then
        all_legs+="${all_legs:+$'\n'}$legs"
    fi
done
if [[ -z "$all_legs" ]]; then
    echo "kani.sh: parsed no legs for (${ci_jobs[*]}) from .github/workflows/ci.yml" >&2
    exit 2
fi

if [[ "${1:-}" == --list ]]; then
    cut -d'|' -f2 <<< "$all_legs"
    exit 0
fi

for leg in "$@"; do
    cut -d'|' -f2 <<< "$all_legs" | grep -qx -- "$leg" ||
        { echo "kani.sh: no leg $leg in (${ci_jobs[*]})" >&2; exit 2; }
done

failed=()
while IFS='|' read -r job name filters jobs; do
    [[ $# -eq 0 || " $* " == *" $name "* ]] || continue
    args=()
    for h in $filters; do args+=(--harness "$h"); done
    echo "== $job ($name)"
    cargo kani --no-default-features -Z stubbing -Z unstable-options \
        "${args[@]}" --harness-timeout 8m \
        --jobs "$jobs" --output-format terse < /dev/null || failed+=("$name")
done <<< "$all_legs"

if (( ${#failed[@]} )); then
    echo "kani.sh: failed legs: ${failed[*]}" >&2
    exit 1
fi
