# 三个 A5 设备 OP 诊断对照

`diagnose.py` 是本次测试的进程内诊断入口。它接收原始 runner 脚本和参数，退出后不会保留改动。
使用 Python 3.11、PyTorch 2.13、torch_npu 2.13.0.dev20261229 和报告中的模型依赖。
它调用了该版本的内部接口。用新版本复测时，先核对分解注册方式。

| 报告编号 | PERF_TEST_CHANGE | 改动 | 应核对的设备行为 |
| --- | --- | --- | --- |
| E2 | `dropout` | 注册原生 Dropout 分解 | 每步 37 次 DropoutV3 和 37 次 DropoutDoMask |
| E3 | `lossgrad` | 在 E2 基础上对返回的 logits 调用 detach | 反向不再出现词表大小的额外加法和清零 |
| G3 | `index_select` | 移除索引分解并配合下方环境变量走原生实现 | 每步 3 次 GatherV2 |

E3 仅适用于 runner 只对 `pred[0]` 求导的性能实验。使用 logits 构造额外损失时，分离梯度会改变训练结果。
G3 的分解表改动作用于整个进程，测试时只指定 `basic_gnn_sage`。运行基线应另启进程。

## 复测

准备好 CANN、TorchBench 数据集及模型依赖，选定空闲卡，设置 `ASCEND_RT_VISIBLE_DEVICES`。
`RUNNER` 指向 Ascend/pytorch 提交 `73df3ef04e` 下的 `benchmarks/torchbench`，
`BENCHMARK` 指向 pytorch/benchmark 提交 `e348378473` 的仓库根目录。
从本目录运行以下 Bash 命令，`RESULTS` 指向文档仓库外的独立输出目录。三个目录应使用绝对路径。

```bash
set -eo pipefail
diagnostic="$PWD/diagnose.py"
mkdir -p "${RESULTS:?}"
run_op_diagnostic() (
    local variant=$1 entry=$2 mode=$3 model=$4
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

run_op_diagnostic dropout huggingface.py training ElectraForCausalLM
run_op_diagnostic lossgrad huggingface.py training ElectraForCausalLM
run_op_diagnostic index_select torchbench.py inference basic_gnn_sage
```

查看提取表中的 `eager_OP_avg_time`、`compile_OP_avg_time` 和 `OP_speed_up_rate`。
每轮先检查 `step_trace_time.csv` 的 `Computing` 分布，再按计算区间核对 `kernel_details.csv`。
两次测量如有明显波动，保留各轮的原始均值和中位数。
