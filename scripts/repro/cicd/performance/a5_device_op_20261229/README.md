# A5 上三个 TorchBench 场景的设备 OP 诊断

以下脚本只改变当前 Python 进程，适用于 Python 3.11、PyTorch 2.13 和 torch_npu 2.13.0.dev20261229。
它们依赖具体版本的内部函数、生成代码格式与输入形状。每个方案使用独立的进程和缓存。

## 保留 Triton 的整网对照

`compiler_probe.py` 在执行原始 runner 前挂接需要观察的编译阶段。

| 编号 | PERF_TEST_CHANGE | 只在目标模型上验证的改动 | 核对项 |
| --- | --- | --- | --- |
| E2 | `rand4x` | 将两个二维整行归约形状的随机数生成替换为四路实现 | 日志 `RNG_PROBE` 和生成内核中的 `tl.rand4x` |
| G2 | `reuse` | 索引读取前物化节点结果，保留原分解 | `INDEX_PROBE`、`INDEX_SOURCE` 和三次取行的输入 |
| G3 | `select_rows` | 保留 index_select，复用节点结果，按行生成索引 | `SELECT_PROBE`、边界断言及 Triton 取行内核 |

E2 会改变固定种子生成的掩码。G3 只处理这个模型的二维输入和一维非负节点编号，移除通用的负索引折返。
脚本用于验证耗时差距的来源。请勿将这些替换直接用于训练或其他模型。

## 复测环境

准备好 CANN、TorchBench 数据集及模型依赖，选定空闲卡，设置 `ASCEND_RT_VISIBLE_DEVICES`。
`RUNNER` 指向 Ascend/pytorch 提交 `73df3ef04e` 下的 `benchmarks/torchbench`，
`BENCHMARK` 指向 pytorch/benchmark 提交 `e348378473` 的仓库根目录。
从本目录运行以下 Bash 命令，`RESULTS` 指向文档仓库外的独立输出目录。三个目录应使用绝对路径。

```bash
set -eo pipefail
probes="$PWD"
mkdir -p "${RESULTS:?}"
run_op_diagnostic() (
    local variant=$1 entry=$2 mode=$3 model=$4
    local diagnostic="$probes/compiler_probe.py"
    case "$variant" in
        degree|agg|both|combined|loss|direct|directloss|online) diagnostic="$probes/l20_probe.py" ;;
        dropout|lossgrad|index_select) diagnostic="$probes/diagnose.py" ;;
    esac
    local out="${RESULTS:?}/$variant"
    local mspti="${ASCEND_HOME_PATH:?}/tools/mspti/lib64/libmspti.so"
    mkdir "$out"
    cp "${RUNNER:?}"/*.* "$out/"
    cd "$out"
    export PYTHONPATH="$PWD:${BENCHMARK:?}:${PYTHONPATH:-}"
    export TORCHINDUCTOR_NPU_BACKEND=default TORCH_COMPILE_DEBUG=1
    export TORCHINDUCTOR_COMPILE_THREADS=6 TORCHNPU_PRECOMPILE_THREADS=3
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton"
    unset NPU_INDUCTOR_FALLBACK_LIST
    if [[ $variant = index_select ]]; then
        export NPU_INDUCTOR_FALLBACK_LIST=aten.index_select.default
    fi
    env PERF_TEST_CHANGE="$variant" INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 \
        LD_PRELOAD="$mspti${LD_PRELOAD:+:$LD_PRELOAD}" \
        python "$diagnostic" "$entry" --performance --cold-start-latency --repeat 30 --iterations 2 \
        "--$mode" --float32 --backend inductor --npu-backend triton --disable-aclgraph \
        --only "$model" --dump-compile-time --enable-profiler --output 22.csv 2>&1 | tee "$model.log"
    python extract_log.py --log_file "$model.log"
)

run_op_diagnostic rand4x huggingface.py training ElectraForCausalLM
run_op_diagnostic reuse torchbench.py inference basic_gnn_sage
run_op_diagnostic select_rows torchbench.py inference basic_gnn_sage
```

使用 `extract_log.py` 提取的 `eager_OP_avg_time` 和 `compile_OP_avg_time` 核对均值。
将同一采样步内的内核时长求和，逐步对齐 `step_trace_time.csv` 中的 Computing。
报告按 25 步取中位数。分析融合区间时，先在每步内合计相应内核的耗时，再跨步取中位数。
原始基线请直接运行报告中的命令。

## 从 L20 对照验证分解与 lowering

`l20_ops.py` 按所提供的 L20 目录和 Kineto 字段格式读取 trace。
参数指向包含三个模型子目录的 `L20_perf`。脚本会核对每个模型的 GPU 内核总数和总耗时与原 CSV 一致。

```bash
python3 "$probes/l20_ops.py" "$L20_PERF" > "$RESULTS/l20_ops.csv"
```

`l20_probe.py` 通过上面的 `run_op_diagnostic` 启动，仅用于指定版本、模型及形状。
每组都使用原始输入，先读取整网的 `output_code.py` 确认路径，再比较设备 OP。

| 编号 | PERF_TEST_CHANGE | 需要确认的变化 |
| --- | --- | --- |
| E3 | `loss` | `LOSS_PROBE` 中四个损失算子，反向归约读取 `tangents_2` |
| G4 | `degree` | 只对一维入度走 `scatter_add` lowering |
| G5 | `agg` | 只对二维特征走 `scatter_add` lowering，取行和原子加融合 |
| G6 | `both` | 同时匹配两种形状，三次入度原子加在同一个内核里 |
| G7 | `combined` | G6 加上节点结果复用，检查 `INDEX_SOURCE` |
| C2 | `online` | 动态 Softmax 匹配和 lowering 都命中，逐个检查 `online_softmax_reduce` 与循环次数 |
| E4 | `direct` | 备选 SDPA，检查 `SDPA_PROBE 12` 及前向、反向各 12 个融合算子 |
| E5 | `directloss` | 备选 SDPA 和 E3 同时生效 |

```bash
run_op_diagnostic loss huggingface.py training ElectraForCausalLM
for v in degree agg both combined; do
    run_op_diagnostic "$v" torchbench.py inference basic_gnn_sage
done
run_op_diagnostic online torchbench.py inference cm3leon_generate
run_op_diagnostic direct huggingface.py training ElectraForCausalLM
run_op_diagnostic directloss huggingface.py training ElectraForCausalLM
```

`a5_op_groups.py` 读取 runner 的单模型 profile 目录，按 `task_time.csv` 补齐内核名后核对 Computing。
参数目录应包含 eager 和 compile 两侧各一份采样记录。脚本依赖本文所列的内核顺序和名字。
`attention_total`、`loss_path`、`edge_path` 是合计区间，已经包含对应的子项。

```bash
python3 "$probes/a5_op_groups.py" "$RESULTS/combined/profile/basic_gnn_sage" > "$RESULTS/combined/groups.csv"
python3 "$probes/a5_op_groups.py" "$RESULTS/online/profile/cm3leon_generate" --cm3-layers > "$RESULTS/online/layers.csv"
```

`--cm3-layers` 逐层汇总同一位置 25 次设备耗时的中位数，排除最初的静态部分。
每层的 `sum_position_medians_ms` 与 `eager_position_ms` 对应后续 64 个长度，`final_call_us` 是最后一次编译态内核耗时。
逐层按 `output_code.py` 中真实调用的顺序关联内核全名，检查内核体中的归约方法、循环数和选定分块。

### 输出对比与动态 Softmax 小形状实验

下面的检查与整网性能实验各自独立。沿用同一套 runner、依赖、单卡设置和缓存隔离方式。

```bash
run_op_check() (
    local output="$RESULTS/$1" script="$probes/$2"
    shift 2
    mkdir "$output"
    cd "$output"
    export PYTHONPATH="${RUNNER:?}:${BENCHMARK:?}:${PYTHONPATH:-}"
    export TORCHINDUCTOR_NPU_BACKEND=default TORCH_COMPILE_DEBUG=1
    export TORCHINDUCTOR_COMPILE_THREADS=6 TORCHNPU_PRECOMPILE_THREADS=3
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton"
    unset NPU_INDUCTOR_FALLBACK_LIST
    local mspti="${ASCEND_HOME_PATH:?}/tools/mspti/lib64/libmspti.so"
    env INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD="$mspti${LD_PRELOAD:+:$LD_PRELOAD}" \
        python "$script" "$@" 2>&1 | tee check.log
)

run_op_check g5_check check_gnn.py agg
run_op_check g6_check check_gnn.py both
run_op_check g7_check check_gnn.py combined
run_op_check loss_check check_loss.py
run_op_check online_check check_online.py
run_op_check online_hint check_online.py 385
run_op_check sdpa_check check_sdpa.py
code=$(find "$RESULTS/online" -path '*/cm3leon_generate__6_inference*/output_code.py' -print -quit)
test -n "$code"
run_op_check replay_cm3 replay_cm3.py "$code"
```

- `check_gnn.py` 用 runner 的 10 倍输入补丁，在固定模型权重下比较三组图输入。
- `check_loss.py` 使用与整网同尺寸的词表以及两种 logits 梯度，检查损失、logits 和输入、偏置的梯度。
- `check_online.py` 复用下方子图采样方法，同一动态输入分别测两种归约，输出 `comparison.csv`。
  默认首次输入长度是 25。参数 385 只改变预热时第一次编译的输入，之后按相同顺序测试六个长度。
  在各自的缓存目录中检查 `*.best_config`，通过 `triton_cache_hash` 对应的内核 JSON 核对名字。
  `R0_BLOCK` 或 `R0_1BLOCK_SUB` 表示一次处理的列数。整网使用的临时缓存应在进程退出前读取。
- `check_sdpa.py` 检查关闭 Dropout 时的输出和梯度，并用均匀注意力和特殊 V 检查丢弃率与反向掩码。
  统计量写入 `precision.csv`。它不检验整网训练收敛或固定种子下的跨实现掩码一致性。
- `replay_cm3.py` 会执行指定文件中的 Triton 函数，只能传入本次实验自己生成且已检查过的 `output_code.py`。
  脚本要求第 18 层生成的内核名以 `unsqueeze_58` 结尾。按顺序连续执行 64 次，每个长度使用独立输入。
  通过所有设备内核的时长之和核对 Computing 总量，再按每 64 次一组计算中位数。

## CM3 动态归约和缓存拼接

`cm3_positive.py` 使用 runner 的 `NPUProfiler`，要求单卡可见。沿用上面的环境和 `probes` 变量。
为每组用例核对输出，先预热再采集 25 步，每步 10 次。结果写入 `comparison.csv`。

```bash
(
    mkdir "${RESULTS:?}/cm3"
    cd "$RESULTS/cm3"
    export PYTHONPATH="${RUNNER:?}:${BENCHMARK:?}:${PYTHONPATH:-}"
    export TORCHINDUCTOR_NPU_BACKEND=default TORCH_COMPILE_DEBUG=1
    export TORCHINDUCTOR_COMPILE_THREADS=6 TORCHNPU_PRECOMPILE_THREADS=3
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton"
    unset NPU_INDUCTOR_FALLBACK_LIST
    mspti="${ASCEND_HOME_PATH:?}/tools/mspti/lib64/libmspti.so"
    env INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD="$mspti${LD_PRELOAD:+:$LD_PRELOAD}" \
        python "${probes:?}/cm3_positive.py" 2>&1 | tee cm3_positive.log
)
```

- `dynamic` 和 `static` 分别使用符号长度和静态长度执行同一 Softmax 子图。
- `regular` 和 `pointwise` 分别使用默认策略和逐点拼接策略。计入两次拼接和中间的批矩阵乘。
- `stride` 和 `dense` 只改变 V 的存储布局。连续副本提前准备，单测不含制作副本的代价。

按执行顺序检查 250 次调用的内核序列，核对全部内核时长之和与 Computing 总和。
`median_us` 为每次调用的所有内核时长之和的中位数，单位 µs。该结果仅表示子图耗时。

## 备选 CANN 对照

`diagnose.py` 用于单独验证原生算子边界。沿用上面的 Bash 函数，在不同进程中执行。

```bash
run_op_diagnostic dropout huggingface.py training ElectraForCausalLM
run_op_diagnostic index_select torchbench.py inference basic_gnn_sage
run_op_diagnostic lossgrad huggingface.py training ElectraForCausalLM
```

`dropout` 和 `index_select` 分别对应 EA 和 GA。后者同时移除索引分解并设置原生回退。
`lossgrad` 在 EA 基础上分离返回的 logits 梯度，只用于检查 runner 仅对 `pred[0]` 求导的场景。
若其他损失使用 logits，分离会改变训练语义。
