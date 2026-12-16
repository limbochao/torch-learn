# 大规约 Norm 性能用例

NPU 和 CUDA 性能脚本各有 85 个 forward 用例，包括 10 个固定 FP32 场景、65 个规约宽度为
8192 的集成用例，以及 10 个保留原始规约宽度的 LayerNorm 用例。
固定场景覆盖 LayerNorm、BatchNorm、GroupNorm、InstanceNorm 各两项，以及全归约和尾块各一项。

[A5 Welford 七项优化与 85 例验收](../../../docs/notes/compiler/codegen/welford-a5-95.md)
逐项链接到代码提交、分项文档和实测对照。每种模式统计 10 次完整 forward 的平均设备耗时。

[RTX 4090 实测分析](../../../docs/issue-logs/codegen/welford-large-reduction-cuda-performance.md)
记录 12 项性能、精度、实际 kernel 与计时核验结果。
[A5 实测分析](../../../docs/issue-logs/codegen/welford-large-reduction-npu-performance.md)
记录 10 项 Welford 用例的开关对照、计时修正、逐项优化实验与 tail_block 的精度检查。
[Welford 全量复测](../../../docs/issue-logs/codegen/welford-norm-matrix-performance.md)
记录此前测试尺寸下的 A5 与 RTX 4090 对照。
[PR50830 通用优化与 A5 全量实测](../../../docs/notes/compiler/debugging/welford-pr50830-generic-a5-20261208.md)
记录此前 86 项 NPU 用例的基线与优化对照、提交归因及超阈值用例的定向复测。

| 文件 | 用途 |
| --- | --- |
| `test_welford_norm_matrix.py` | CUDA 和 NPU 共用的 Norm 精度矩阵，对比 Inductor 与 eager |
| `test_welford_norm_perf.py` | 原始 NPU 测试，包含 12 个固定场景和其他参数化场景 |
| `test_welford_norm_ori.py` | 75 项 NPU 性能基线，供五类用例的对照脚本使用 |
| `test_welford_norm_perf_npu.py` | NPU 性能用例，85 项，支持 Welford 开关对照 |
| `test_welford_norm_perf_cuda.py` | CUDA 性能用例，独立运行相同的 85 项 |
| `run_welford_norm_audit.py` | 单独执行一个原始 NPU 用例，保留计时字段、生成代码和输出校验结果 |
| `run_welford_generic_study.py` | 使用独立 compiler overlay 对照五类原始用例，交替采集 eager/compiled |

两个固定 LayerNorm 都有 8192 行，每行归约 8192 个元素。NPU 和 CUDA 使用相同的输入布局与算子链。
modelA 由 `(y0, 512, 64, 16)` 视图转为 `(y0, 64, 8192)` 做 LayerNorm。
modelE1 和 qcv3 dual 以 `(y0, 1024, 80, 8)` 重排归约数据，LayerNorm 的输入为 `(y0, 80, 8192)`。
cvr_stack 和 union 系列的 LayerNorm 宽度同为 8192，union_ln_mm 的权重以 `(768, 8192)` 存储，转置后参与矩阵乘。
用例名保留原始模型标识，实际输入形状和归约长度以构造函数及汇总表为准。

四个 DJW 用例在两端都启用 `fullgraph=True`，分别是 `zj_djw_multi2ln_64_1`、`zj_djw_multi2ln_64_64`、`zj_djw_multi4ln_32_32`、`zj_djw_multi4ln_64_64`。

## 精度矩阵

在安装了 CUDA 版 PyTorch、Triton 和 pytest 的 GPU 环境中，从仓库根目录运行。

```bash
WELFORD_TEST_DEVICE=cuda python -m pytest -q scripts/tests/welford/test_welford_norm_matrix.py
```

默认按 CUDA、NPU 的顺序选择可用设备。使用 `WELFORD_TEST_DEVICE=npu` 可指定 NPU，脚本会开启 NPU 的 Welford 配置。
CUDA 使用上游 Inductor 的归约策略。配置检查 `TC_ENV_001` 仅在 NPU 执行，CUDA BF16 用例需要设备原生支持 BF16。

## CUDA

需要 CUDA 版 PyTorch、Triton、pytest 和可用的 CUDA profiler。选择空闲 GPU 后，在仓库根目录执行以下命令。
测试在仓库旁的临时目录运行 85 项。

```bash
(
    test_file="$PWD/scripts/tests/welford/test_welford_norm_perf_cuda.py"
    run_dir=$(mktemp -d "$PWD/../welford-norm.XXXXXX") || exit
    cd "$run_dir" || exit
    python -m pytest -q -s "$test_file"
)
```

CUDA 始终采集 eager 和 Inductor。Welford 由 CUDA Inductor 选择，日志和汇总列记录为 `默认`。
仅执行全规约时改用 `-k full_reduction`。只运行 10 个固定场景时使用 `-k 'not TC_LNINT_PERF_'`。

两端都在当前目录的 `result_*/` 下按相同的列写 `perf_summary.csv`，逐算子日志使用相同的字段。
CUDA 从 Chrome trace 生成 `op_statistic.csv` 和 `kernel_details.csv`，将 10 次有效 forward 的设备 kernel 耗时之和除以 10。

## NPU

在 A5 容器中激活 `pta_213_case`，设置 `ASCEND_RT_VISIBLE_DEVICES`，从仓库外目录运行。
脚本顶部默认设置 `TORCHINDUCTOR_ENABLE_WELFORD=1` 和 `TORCHINDUCTOR_ENABLE_LAYERNORM_V4=0`。
关闭组需切换脚本中的两行赋值为 Welford=0、LayerNorm V4=1，再启动新的 pytest 进程。

```bash
test_file=/path/to/torch-learn/scripts/tests/welford/test_welford_norm_perf_npu.py
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q -s "$test_file"
```

默认执行全部 85 项。只运行 10 个固定用例时追加 `-k 'not TC_LNINT_PERF_'`。
开启组采集 eager 和 Inductor，若 Inductor 耗时比同轮 eager 高出 5% 以上，用例记为失败并照常写入汇总。
关闭组只采集 Inductor。Profiler 预热 5 次后采集 10 次 forward，单次设备耗时为
`op_statistic.csv` 的 `Total Time(us)` 之和除以 10。
脚本设置 `TORCH_COMPILE_DEBUG=1`，每个用例使用独立的临时编译缓存。单图用例的结果目录如下。

```text
result_<时间戳>/
├── perf_summary.csv
└── <用例名>/
    ├── prof/
    │   ├── kernel_details.csv
    │   ├── op_statistic.csv
    │   └── eager/
    │       ├── kernel_details.csv
    │       └── op_statistic.csv
    └── debug_trace/
        ├── fx_graph_readable.py
        ├── fx_graph_runnable.py
        ├── fx_graph_transformed.py
        ├── output_code.py
        ├── ir_pre_fusion.txt
        ├── ir_post_fusion.txt
        └── <kernel>.ttadapter
```

`prof/` 中的两份 CSV 来自 Inductor，文件名沿用 CANN profiler。开启组额外写入 `prof/eager/`。
设置 `WELFORD_KEEP_FULL_PROFILE=1` 时，每次采集还会在相应的 profiler 目录内保留 `trace_*/`。
多图用例的 FX、IR 和生成代码分别保存在 `debug_trace/` 下的原始图目录中。

### 收集 ttadapter

在 `default` NPU 后端设置 `WELFORD_COLLECT_TTADAPTER=1`，用新的 pytest 进程运行需要分析的用例。
例如，在仓库外的工作目录收集 5036 列 LayerNorm 的编译产物。

```bash
WELFORD_COLLECT_TTADAPTER=1 python -m pytest -q -s "$test_file" -k M384_N5036
```

开关默认关闭。开启后，脚本在最后一次预热记录实际执行的 Triton launcher，并按 launcher 的缓存哈希复制
对应的原始 `.ttadapter` 到 `result_*/<用例名>/debug_trace/`。同一 forward 发射多个 Triton kernel 时，
每个实际使用的编译产物各保留一份。若实际选中的文件同名，脚本在文件名中加入缓存哈希。
无法取得 launcher 或对应 IR 时，控制台会提示。此开关可与 `WELFORD_KEEP_FULL_PROFILE=1` 一起使用。

## NPU 单项核验

### PR 分支通用优化对照

在 NPU_A5 容器的 `pta_213_case` 中，从工作目录运行。`--source-tree` 指向已拉取明确提交的
Ascend/pytorch checkout；脚本复用已安装的 native wheel，复制该 checkout 的 compiler Python 文件到独立 overlay。
它直接调用 `test_welford_norm_ori.py` 的原始构造函数和 forward，并记录源提交和文件哈希。

```bash
python <repo>/scripts/tests/welford/run_welford_generic_study.py \
    --source-tree <pytorch-checkout> --output-dir <outside-repo>/five-cases \
    --device 6 --rounds 3
```

`--device` 是已检查占用情况的物理卡编号，脚本设置可见设备后使用逻辑卡 0。
`--cases` 可选 `groupnorm groupnorm_large instancenorm full_reduction tail_block`。
每轮各采集 10 次 forward 的设备 kernel 总时间，交替执行 eager/compiled，
并核对 OP Count、物理卡及 kernel 明细总和。性能统计不包含编译、输入创建和精度比较。
普通输入比较 eager；tail 另检查全量 CPU FP64 参考。异常或精度失败会非零退出。

每次使用新输出目录。仓库只保留最终表格；完整 `report.json`、profiler、DSL/IR 和缓存保存在仓库外。
[五类用例分析](../../../docs/notes/compiler/debugging/welford-generic-five-cases.md)记录基线、优化归因与验证范围。

### 候选扩展的冷编译成本

`audit_welford_compile_cost.py` 对同一批 `output_code.py` 切换候选生成函数，
逐项统计调优候选、去重后的编译变体、编译任务耗时和并行编译墙钟时间。
生成 DSL 保持原样；各进程使用新的 Triton/Inductor 缓存，第二轮倒置策略顺序。

```bash
python <repo>/scripts/tests/welford/audit_welford_compile_cost.py \
    --source-tree <pytorch-checkout> --overlay <study-run>/overlay \
    --debug-root <study-run>/torch_compile_debug \
    --output-dir <outside-repo>/compile-cost --device 0 --rounds 2 --compile-only
```

`--debug-root` 应是五项原始用例按默认顺序执行后生成的 debug 目录。
`--baseline-revision` 与 `--candidate-revision` 指定候选函数所在提交；其余 compiler 代码使用 `--overlay`。
`--count-only` 只枚举候选，不编译或执行 kernel。完整测量用 wrapper 的 `get_args()` 建立输入，
启动器创建、调优和首次调用单独计时，不将 Python/NPU 初始化、图捕获、AOT 或 codegen 算入后端编译。
`--count-only` 和 `--compile-only` 复用 DSL 中记录的 NPU 向量核数，避免候选枚举时查询设备属性。
`--compile-only` 只编译，不创建输入或执行调优，适合只量化后端编译成本。
编译后端自身仍可能查询硬件核数；可附加 `--device-info <profiler>/device_N/info.json.N`，
将后端核数查询替换为该记录的 `ai_core_num`、`aiv_num`，并检查向量核数与 DSL 一致。
该选项只用于编译对照；不会改写生成 DSL、tile 或编译选项。
`compile_work_s` 是各并行任务耗时之和，不能当成用户实际等待时间；实际等待看 `compile_wall_s`。

### 原始单项核验入口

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
