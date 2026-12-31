#!/usr/bin/env bash
# Isolate device errors. A regression run succeeds only when all six cases pass.
set -eu
cd "$(dirname "$0")"
status=0

run_case() {
    printf '\n=== python repro.py %s ===\n' "$*"
    if ! python -u repro.py "$@"; then
        status=1
    fi
}

run_case
run_case --rows 2
run_case --no-scan
run_case --width 8
run_case --no-flatten
run_case --rows 2 --no-flatten
exit "$status"
