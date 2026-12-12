# A5 Welford 跨行块读复现

`eager_forward.py` 还原从重排、残差相加到 LayerNorm 的 ATen 子图，固定 seed 生成 FP16 输入。
`profile_welford.py` 对比 eager、基线生成物和当前 Inductor 生成物，并检查输出精度及输入的值和布局。
[问题分析和实测数据](../../../docs/issue-logs/codegen/welford-periodic-load-a5.md)

## 环境

在 A5 容器中加载 CANN 环境并选择一张空闲卡。实测使用 Python 3.11、CANN `9.3.0-beta.1`、PyTorch
`2.16.0.dev20261102+cpu`、torch_npu `2.16.0.dev20261211`（wheel 提交 `21fd878d18`）和 Triton Ascend
`3.6.0+dev20261210182109`。torch_npu 与 Triton Ascend wheel 使用仓库的 daily 下载工具获取。
[下载工具用法](../../tools/README.md)

基线与优化环境使用相同的 wheel。分别让 `torch_npu._inductor` 加载基线
`7385c4c9e56e8ce11296d7073fc41f9e94ca913f` 和优化提交
`7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111` 的 Python 源码。
将 `baseline_python` 和 `optimized_python` 设为对应环境的 Python 绝对路径，`repro_dir` 设为本复现目录的
绝对路径，`selected_card` 设为本轮选择的物理卡号。在容器内的实验工作目录运行命令。

## 运行

```bash
export ASCEND_RT_VISIBLE_DEVICES="$selected_card" ASCEND_DEVICE_ID=0 DEVICE_ID=0
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_ENABLE_WELFORD=1
export TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING=1
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1
run_dir=$(mktemp -d "$PWD/welford-a5.XXXXXXXX")
mkdir "$run_dir/baseline" "$run_dir/optimized"

(
    cd "$run_dir/baseline" || exit
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor-cache" TRITON_CACHE_DIR="$PWD/triton-cache"
    VALIDATED_CODEGEN_REVISION=7385c4c9e5 "$baseline_python" "$repro_dir/profile_welford.py" --only-compile
)
(
    cd "$run_dir/optimized" || exit
    export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor-cache" TRITON_CACHE_DIR="$PWD/triton-cache"
    VALIDATED_CODEGEN_REVISION=7dbdfbd1fe "$optimized_python" "$repro_dir/profile_welford.py" \
        --baseline-wrapper "$run_dir/baseline/generated_output_code.py" --iterations 32
)
```

脚本在当前实验目录生成 `generated_output_code.py`、`kernel_details.csv` 和 `results.json`。
启用 `--only-compile` 时只生成代码和精度结果。三路对照的 `results.json` 应记录
`inputs_verified_unchanged: true` 和 `compiled_vs_baseline: 0.0`，每路 64 次 forward。
优化后的 generated DSL 含 `WELFORD_BLOCK_LOAD` 和 `tl.reshape(tl.load(...))`。
计时汇总取自 profiler 的 device `Duration(us)`，生成物保存在实验工作目录。

复测默认模式时，在一个新的输出目录用优化环境运行相同脚本，参数改为
`--mode default --iterations 32`，采集 eager 和优化后 `torch.compile` 两条路径。

只运行提取出的 eager forward 时，可执行 `python "$repro_dir/eager_forward.py" --device cpu`。
