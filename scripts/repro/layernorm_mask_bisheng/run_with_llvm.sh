#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf 'Usage: %s [--data FILE] [--device npu:0]\n' "$(basename -- "$0")"
    exit 0
fi

run_args=()
while (( $# )); do
    case "$1" in
        --data)
            data_path=$(realpath -e -- "${2:?--data requires a file path}")
            run_args+=(--data "$data_path")
            shift 2
            ;;
        --device)
            run_args+=(--device "${2:?--device requires an NPU device}")
            shift 2
            ;;
        *)
            printf '未知参数 %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

repro_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
llvm_run=$(mktemp -d "$(realpath "${TMPDIR:-/tmp}")/layernorm-llvm.XXXXXXXX")
baseline="$llvm_run/baseline"
cd "$llvm_run"

export TRITON_INTERPRET=0 TORCHINDUCTOR_COMPILE_THREADS=1
printf '基线日志 %s\n' "$llvm_run/baseline.log"
baseline_status=0
INDUCTOR_ASCEND_DEBUG=0 TRITON_DEVICE_PRINT=0 \
TORCHINDUCTOR_CACHE_DIR="$llvm_run/cache-baseline/inductor" TRITON_CACHE_DIR="$llvm_run/cache-baseline/triton" \
python "$repro_dir/compare_eager_compile.py" --artifacts "$baseline" "${run_args[@]}" \
    > "$llvm_run/baseline.log" 2>&1 || baseline_status=$?

# Accuracy mismatches return 1 after saving the baseline for mask replay.
if (( baseline_status > 1 )) || [[ ! -s "$baseline/output_code_0.py" || ! -s "$baseline/outputs.pth" ]]; then
    tail -n 20 "$llvm_run/baseline.log" >&2
    exit 1
fi

printf '重放日志 %s\n' "$llvm_run/replay.log"
status=0
INDUCTOR_ASCEND_DEBUG=1 TRITON_DEVICE_PRINT=1 \
TRITON_DUMP_DIR="$llvm_run/dump" TRITON_CACHE_DIR="$llvm_run/triton" TORCHINDUCTOR_CACHE_DIR="$llvm_run/inductor" \
python "$repro_dir/replay_reduction_masks.py" "$baseline" --print-sums centered-squared "${run_args[@]}" \
    > "$llvm_run/replay.log" 2>&1 || status=$?

ll=$(find "$llvm_run" -type f -name kernel.ll -size +0c | sort)
if [[ -z $ll ]]; then
    tail -n 20 "$llvm_run/replay.log" >&2
    exit 1
fi
printf 'kernel.ll 路径\n%s\n' "$ll"
printf '\nBiSheng 编译命令\n'
sed -n '/^\[DEBUG\] cmd_list: .*bishengir-compile/s/^\[DEBUG\] cmd_list: //p' "$llvm_run/replay.log"
exit "$status"
