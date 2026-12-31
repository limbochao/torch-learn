#!/usr/bin/env bash
# Replay the same Ascend950 TTAdapter input twice without launching a device kernel.
set -eu
if [[ $# != 2 || ! -s "$1" ]]; then
    echo "Usage: bash replay_ir.sh count_zeros.ttadapter NEW_OUTPUT_DIR" >&2
    exit 2
fi
input=$(realpath "$1")
mkdir -- "$2"
output=$(realpath "$2")

if [[ -z "${ASCEND_BACKEND:-}" ]]; then
    ASCEND_BACKEND=$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

print(Path(find_spec("triton").origin).parent / "backends" / "ascend")
PY
)
fi
backend=$(realpath "$ASCEND_BACKEND")
export PATH="$backend/bishengir/bin:$PATH"
args=(
    --target=Ascend950
    --enable-auto-multi-buffer=False
    --enable-auto-bind-sub-block=True
    --enable-optimized-metaop=True
    --custom-aic-number=28
    --custom-aiv-number=56
    --disable-ffts
    --limit-auto-multi-buffer-of-local-buffer=no-limit
    --enable-auto-blockify-loop
    --enable-hfusion-compile=true
    --enable-triton-kernel-compile=true
    "--append-bisheng-options=-cce-link-aicore-ll-module $backend/lib/libdevice.10.bc"
    --enable-vf-merge-level=1
    --mlir-print-ir-before=hivm-enable-stride-align
    --mlir-print-ir-after=hivm-enable-stride-align
)

compile_case() {
    local dest="$output/$1"
    shift
    mkdir -p "$dest/temps"
    echo "Compiling $dest"
    (
        cd "$dest"
        "$backend/bishengir/bin/bishengir-compile" "$input" "${args[@]}" "$@" \
            --save-temps="$dest/temps" -o "$dest/kernel" > compile.log 2>&1
    )
    test -s "$dest/kernel.o"
    grep -F 'hivm.hir.vcumsum ins(' "$dest/compile.log" || true
}

compile_case default
compile_case no-flatten --enable-flatten=false
