# A5 上复现 v2.10.0 的 Welford 跨行块读取

`eager_forward.py` 提供固定输入和 ATen 子图。`profile_welford.py` 在同一进程中对照 eager、上游生成的
融合核和当前分支生成的融合核，校验输入、输出并汇总设备耗时。[问题分析与结果](../../../docs/issue-logs/codegen/welford-periodic-load-a5.md)

## 准备环境

在 A5 容器的实验目录加载 CANN `9.3.0-beta.1`，使用已安装 PyTorch `2.10.0+cpu` 及依赖的 Python 3.11。
用 `npu-smi info` 确认设备空闲。将 `selected_card` 设为物理卡号，`learn` 设为 torch-learn 绝对路径，
`repo` 设为包含优化提交 `dd82813082` 的 pytorch_new 仓库绝对路径。对应的远端分支为
`luqichao/pytorch_new` 的 `perf/inductor-welford-block-load-v2.10.0`。

以下命令锁定实测构建。获取新版本可将两处 `--build` 改为 `latest`，更新基线时需重新核对源码提交。

```bash
set -e
repro_dir="$learn/scripts/repro/welford_periodic_load_a5"
run_dir=$(mktemp -d "$PWD/welford-a5.XXXXXXXX")
cd "$run_dir"
python3.11 -m venv --system-site-packages venv
py="$run_dir/venv/bin/python"
"$py" "$learn/scripts/tools/download_torch_npu_daily.py" v2.10.0 --build 20261212.3 \
    --python-version 3.11 --arch x86_64 --output-dir wheels
"$py" "$learn/scripts/tools/download_triton_ascend_daily.py" --source nightly --build 20261211 \
    --python-version 3.11 --arch x86_64 --output-dir wheels
"$py" -m pip install --ignore-installed --no-deps wheels/*.whl
export ASCEND_RT_VISIBLE_DEVICES="${selected_card:?}" ASCEND_DEVICE_ID=0 DEVICE_ID=0
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_ENABLE_WELFORD=1
export TORCHINDUCTOR_ASCEND_WELFORD_TWO_PASS=1 TORCHINDUCTOR_ENABLE_LAYERNORM_V4=1
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING=1
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
"$py" -c 'import torch_npu as n; assert n.version.git_version.startswith("d190e04094")'
```

## 采集

在同一个 Bash 会话执行。第一次用原始 wheel 生成基线。第二次只将优化提交的两个 Python 文件放入新建的
虚拟环境，各轮使用独立编译缓存。基线 wrapper 没有周期元数据，加载它时不会增加块读候选。

```bash
profile_welford_run() (
    mkdir "$run_dir/$1"
    cd "$run_dir/$1"
    shift
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor-cache" TRITON_CACHE_DIR="$PWD/triton-cache"
    "$py" "$repro_dir/profile_welford.py" "$@"
)

export VALIDATED_CODEGEN_REVISION=d190e04094
profile_welford_run baseline --only-compile
export VALIDATED_CODEGEN_REVISION=dd82813082
site="$run_dir/venv/lib/python3.11/site-packages"
for file in torch_npu/_inductor/{codegen/triton,runtime/triton_heuristics}.py; do
    git -C "$repo" show "$VALIDATED_CODEGEN_REVISION:$file" > "$run_dir/overlay.py"
    cp "$run_dir/overlay.py" "$site/$file"
    cmp "$run_dir/overlay.py" "$site/$file"
done
profile_welford_run optimized --baseline-wrapper "$run_dir/baseline/generated_output_code.py" --iterations 32
profile_welford_run default --mode default --iterations 32
```

- `generated_output_code.py` 中的 `WELFORD_BLOCK_LOAD` 表明生成了两条读取路径。在
  `inductor-cache` 下检查 `*.best_config` 的选择器和 `X1BLOCK_SUB`，确认实际选择。
- `results.json` 记录版本、精度、输入校验及每次 forward 的设备耗时。三路对照应检查
  `inputs_verified_unchanged` 和 `compiled_vs_baseline`。默认模式只比较 eager 和编译结果。
- `kernel_details.csv` 来自 `torch_npu.profiler`。`--iterations 32` 对应每路正序与逆序各 32 次。
  先排除分隔用的 `aclnnNeg`，再对一次 forward 内的 `Duration(us)` 求和，最后取 64 次的中位数。

只检查子图和布局时，可单独运行 `python3 "$repro_dir/eager_forward.py" --device cpu`。
