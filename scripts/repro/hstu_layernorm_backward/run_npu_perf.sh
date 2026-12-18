#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    printf 'Usage: %s <script.py> [args...]\n' "$0" >&2
    exit 1
fi

cann_root="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}"
mspti_lib="${cann_root}/tools/mspti/lib64/libmspti.so"
if [[ ! -r "${mspti_lib}" ]]; then
    printf 'Cannot read MSPTI library: %s (set ASCEND_HOME_PATH)\n' "${mspti_lib}" >&2
    exit 1
fi

export INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1
export LD_PRELOAD="${mspti_lib}${LD_PRELOAD:+:${LD_PRELOAD}}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export TORCHNPU_PRECOMPILE_THREADS="${TORCHNPU_PRECOMPILE_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

exec python "$@"
