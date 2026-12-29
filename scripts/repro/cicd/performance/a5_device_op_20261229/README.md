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
