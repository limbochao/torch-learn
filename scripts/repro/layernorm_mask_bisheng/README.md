# LayerNorm 归约 mask 精度复现

用同一组 FP32 输入比较 eager 和 `torch.compile` 的残差、均值、归一化输出及 `rstd`。脚本固定使用
`X0BLOCK=X0BLOCK_SUB=16`、`R1BLOCK_SUB=768` 的 `simd_simt_template` 配置。默认在 CPU 上用 seed 0
生成输入，也可以用 `--data` 读取原始 `data.pth` 中索引 1–4 的张量。

验证环境为 Ascend 950（A5）、PyTorch 2.13、Triton 3.6.0、CANN 9.3.0-beta.1 和 Ascend/pytorch
提交 `e22e270852` 的 Inductor Python 源码。
[问题 DSL 和 Bisheng 地址取证](../../../docs/issue-logs/codegen/layernorm-mask-bisheng-ub-address.md)

## 运行 eager 与 torch.compile 对比

在 `torch-learn` 根目录运行。生成的 kernel、缓存和张量保存在仓库外的运行目录。

~~~bash
layernorm_repro="$PWD/scripts/repro/layernorm_mask_bisheng"
layernorm_run=$(mktemp -d /tmp/layernorm-mask.XXXXXXXX)
export TORCHINDUCTOR_COMPILE_THREADS=1

TORCHINDUCTOR_CACHE_DIR="$layernorm_run/cache-baseline/inductor" \
TRITON_CACHE_DIR="$layernorm_run/cache-baseline/triton" \
python "$layernorm_repro/compare_eager_compile.py" --artifacts "$layernorm_run/baseline"
~~~

遇到该回归时，脚本会报告归一化输出和 `rstd` 超差并返回 1，同时保存 `output_code_0.py` 和 `outputs.pth`。
用 `--device` 可以指定当前进程可见的 NPU 设备，默认值为 `npu:0`。

## 重放 mask 对照和错地址校验

在同一 shell 中使用上一步生成的基线。重放脚本会验证原样 DSL 与基线输出一致，并检查仅恢复均值、仅恢复方差、
同时恢复两处 mask 三种对照是否通过。错地址校验在 CPU 上读取基线输出，从输入张量重建正向计算结果。

~~~bash
TORCHINDUCTOR_CACHE_DIR="$layernorm_run/cache-replay/inductor" \
TRITON_CACHE_DIR="$layernorm_run/cache-replay/triton" \
python "$layernorm_repro/replay_reduction_masks.py" "$layernorm_run/baseline"

python "$layernorm_repro/check_ub_address.py" "$layernorm_run/baseline"
~~~

使用原始输入时，三条 Python 命令都附加同一个 `--data /path/to/data.pth`。

## 打印两次归约的结果

在同一份基线上用 `--print-sums centered-squared`，让四种 mask 对照打印第二次归约的中心化平方和。
用 `--print-sums residual` 查看第一次归约的残差和，单独传入 `--print-sums` 打印两处。

~~~bash
TRITON_DEVICE_PRINT=1 \
TORCHINDUCTOR_CACHE_DIR="$layernorm_run/cache-print/inductor" \
TRITON_CACHE_DIR="$layernorm_run/cache-print/triton" \
python "$layernorm_repro/replay_reduction_masks.py" "$layernorm_run/baseline" --print-sums centered-squared
~~~

用原始数据重放时同样附加 `--data`。插桩产物按打印位置写入 `baseline/sum-print-replay/` 下的子目录。
用 `unmasked outputs match original baseline` 核对两处 mask 均消减的输出是否与未插桩的基线一致。

## 保留 `kernel.ll` 并打印路径

在 NPU_A5 上激活 `pta_213_case` 并加载 CANN 后，从 `torch-learn` 根目录复制运行整段命令。
命令会在新的临时目录生成基线，然后重放四种 mask 配置，在 `replay.log` 中记录第二次归约的打印结果。
如需使用原始数据，将 `data_args=()` 改成 `data_args=(--data /绝对路径/data.pth)`。

~~~bash
(
  set -euo pipefail
  layernorm_repro="$PWD/scripts/repro/layernorm_mask_bisheng"
  if [[ ! -f "$layernorm_repro/compare_eager_compile.py" ]]; then
    printf '请从 torch-learn 根目录运行。\n' >&2
    exit 1
  fi
  llvm_run=$(mktemp -d "$(realpath "${TMPDIR:-/tmp}")/layernorm-llvm.XXXXXXXX")
  baseline="$llvm_run/baseline"
  data_args=()
  cd "$llvm_run"

  export TRITON_INTERPRET=0 TORCHINDUCTOR_COMPILE_THREADS=1
  printf '基线日志 %s\n' "$llvm_run/baseline.log"
  baseline_status=0
  INDUCTOR_ASCEND_DEBUG=0 TRITON_DEVICE_PRINT=0 \
  TORCHINDUCTOR_CACHE_DIR="$llvm_run/cache-baseline/inductor" TRITON_CACHE_DIR="$llvm_run/cache-baseline/triton" \
  python "$layernorm_repro/compare_eager_compile.py" --artifacts "$baseline" "${data_args[@]}" \
    > "$llvm_run/baseline.log" 2>&1 || baseline_status=$?
  if (( baseline_status > 1 )) || [[ ! -s "$baseline/output_code_0.py" || ! -s "$baseline/outputs.pth" ]]; then
    tail -n 20 "$llvm_run/baseline.log" >&2
    exit 1
  fi

  printf '重放日志 %s\n' "$llvm_run/replay.log"
  status=0
  INDUCTOR_ASCEND_DEBUG=1 TRITON_DEVICE_PRINT=1 \
  TRITON_DUMP_DIR="$llvm_run/dump" TRITON_CACHE_DIR="$llvm_run/triton" TORCHINDUCTOR_CACHE_DIR="$llvm_run/inductor" \
  python "$layernorm_repro/replay_reduction_masks.py" "$baseline" --print-sums centered-squared "${data_args[@]}" \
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
)
~~~

基线复现精度超差时会返回 `1`。只要已生成 `output_code_0.py` 和 `outputs.pth`，命令就会继续重放。
终端会列出 `kernel.ll` 的绝对路径和完整的 BiSheng 编译命令。每条命令里的 `--save-temps` 指向对应 `kernel.ll` 的目录。
LLVM IR 保存在本次 `layernorm-llvm.*` 目录下的 `dump/<hash>/bishengir-*/kernel.ll`。
