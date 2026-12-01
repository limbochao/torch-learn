# 大规约 Norm 性能用例

本目录保留原始 NPU 脚本，并提供固定场景、集成用例的 CUDA 对照和 NPU 结果核验入口。
这里关注的 12 个固定场景均为连续 FP32 输入，`R > 4096`，只测试 forward。

[RTX 4090 实测分析](../../../docs/issue-logs/codegen/welford-large-reduction-cuda-performance.md)
记录 12 项性能、精度、实际 kernel 与计时核验结果。
[A5 实测分析](../../../docs/issue-logs/codegen/welford-large-reduction-npu-performance.md)
记录 10 项 Welford 用例的开关对照、计时修正、逐项优化实验与 tail_block 的精度检查。
[Welford 全量复测](../../../docs/issue-logs/codegen/welford-norm-matrix-performance.md)
记录多轴 mask 修复与 75 个固定和集成用例的 A5、RTX 4090 对照。

| 文件 | 用途 |
| --- | --- |
| `test_welford_norm_perf.py` | 原始 NPU 测试，包含 12 个固定场景和其他参数化场景 |
| `test_welford_norm_ori.py` | 支持手动切换 Welford 的 NPU 测试，按有效 forward 数汇总设备耗时 |
| `test_welford_norm_perf_cuda.py` | 12 个固定场景的 CUDA 版本，复用 `scripts/tools/cuda_profiler.py` |
| `test_welford_norm_matrix_cuda.py` | 直接复用原始脚本中 65 个集成用例的 forward 和输入构造 |
| `run_welford_norm_audit.py` | 单独执行一个原始 NPU 用例，保留计时字段、生成代码和输出校验结果 |

两个 RMSNorm 测试计算平方和，不使用 Welford。两个 LayerNorm 的 `M=8192,R=8192` 相同，
仅前导维度的分组方式不同。具体覆盖范围以输入 shape 和规约轴为准。

## CUDA

需要 CUDA 版 PyTorch、Triton、pytest 和可用的 CUDA profiler。先选择空闲 GPU，
再从仓库根目录串行执行：

```bash
python -m pytest -q -s scripts/tests/welford/test_welford_norm_perf_cuda.py
```

运行 Welford 全量对照，覆盖 10 个固定场景和 65 个集成用例。

```bash
python -m pytest -q -s \
    scripts/tests/welford/test_welford_norm_perf_cuda.py \
    scripts/tests/welford/test_welford_norm_matrix_cuda.py -k 'not rmsnorm'
```

集成用例可能含多个归约，汇总中的 `R` 使用原始脚本的标注，`M` 留空。计时记录在精度校验前写入。

仅执行全规约：

```bash
python -m pytest -q -s scripts/tests/welford/test_welford_norm_perf_cuda.py -k full_reduction
```

默认输出位于系统临时目录下的 `welford_norm_perf_cuda/`，可用 `WELFORD_CUDA_OUTPUT_DIR`
指定仓库外目录。输出包含每项的 Chrome trace、kernel 明细、按 kernel 分组的统计、
`run_info.json` 和 `perf_summary.csv`。

计时为 active 阶段 CUDA kernel 总 duration 除以 10 次 forward，不包括 CPU 提交和 memcpy。
默认校验精度与采集有效性；需要原始脚本的 5% 性能门槛时，设置
`WELFORD_CUDA_MAX_DEGRADE_PCT=5`。CUDA 路径使用上游 Inductor 默认策略，
不设置 NPU 的 Welford 开关，也不将 `R > 4096` 视为 CUDA 非 persistent 的判定条件。

## NPU 单项核验

需要目标环境的 PyTorch、torch_npu、Triton 和 pytest。先在允许的空闲物理卡上设置
`ASCEND_RT_VISIBLE_DEVICES`，映射后脚本使用逻辑卡 0。在仓库外工作目录执行：

```bash
python <repo>/scripts/tests/welford/run_welford_norm_audit.py \
    --case full_reduction --output-dir <outside-repo>/full_reduction
```

`--case` 可选值：

```text
layernorm layernorm_large rmsnorm rmsnorm_large
batchnorm batchnorm_large groupnorm groupnorm_large
instancenorm instancenorm_large full_reduction tail_block
```

### 用 `test_welford_norm_ori.py` 运行 10 个固定用例

在 A5 容器中激活 `pta_213_case`，设置 `ASCEND_RT_VISIBLE_DEVICES`，从仓库外目录运行。
文件开头只保留一组开关赋值。开启组设 `TORCHINDUCTOR_ENABLE_WELFORD=1`、`TORCHINDUCTOR_ENABLE_LAYERNORM_V4=0`，
采集 eager 和开启数据。关闭组设 `TORCHINDUCTOR_ENABLE_WELFORD=0`、`TORCHINDUCTOR_ENABLE_LAYERNORM_V4=1`，
单独采集关闭数据。每次切换后启动新的 pytest 进程。

```bash
test_file=/path/to/torch-learn/scripts/tests/welford/test_welford_norm_ori.py
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q -s "$test_file" \
    -k 'TC_LN_PERF_ or TC_BN_PERF_ or TC_GN_PERF_ or TC_IN_PERF_ or TC_FULL_PERF_ or TC_TAIL_PERF_'
```

选择式覆盖四类 Norm 各两项、全规约和尾块。每轮汇总写到当前目录的 `result_*/perf_summary.csv`。
开启组会把超过同轮 eager 5% 的用例记为失败，已采集时间仍写入汇总。
全量 Welford 复测使用 `-k 'not rmsnorm'`，保留上述固定场景和全部集成用例。

### 核验入口输出

每次必须使用全新的输出目录。需要 Welford 关闭的诊断对照时，增加 `--welford off`；
脚本会显式设置实际使用的 `torch_npu._inductor.config.enable_welford`。

NPU 的最终设备耗时为 `sum(Total Time(us)) / active forward 次数`，当前采集 10 次 forward。
每类算子的单次调用均值为该行的 `Total Time(us) / Count`。一类算子每个 forward 调用多次时，
这些调用的耗时都计入设备总耗时。控制台、`perf_summary.csv` 和 5% 性能断言使用同一公式。

核验入口将性能断言的结果记录在 `audit.json`，其中 `device_time_us` 为每次 forward 的设备耗时，
同时保留原始 Count、Total、Avg 和精度证据。
普通输入使用 `rtol=1e-4, atol=1e-5` 比较 compiled 与 eager；
`tail_block` 额外对完整输入分块计算 FP64 CPU 参考，分别检查两条路径，
使用显式压力用例容差 `rtol=1e-3, atol=5e-3`。精度检查不在计时范围内。

`kernel_total_per_forward_us` 记录原始 kernel 明细总和除以 active forward 次数，供核对采集边界。
明细行数可能多于统计表的 Count，最终结果以 `op_statistic.csv` 的 Total 为准。

输出目录还包含生成代码、编译缓存和 profiler 原始数据。这些产物应保留在仓库外；
仓库只归档最终结果表和分析文档。精度不通过会记录在 `audit.json`，
进程成功退出本身不代表精度通过。
