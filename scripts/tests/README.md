# tests

本目录存放功能验证、实验验证或回归测试脚本。

建议区分：

- 单点验证脚本。
- 批量扫描脚本。
- 性能或行为对比脚本。

需要远程 NPU 环境验证的脚本，应在文档中标明运行前提和环境变量。

## 当前脚本

- [npu_split_calibration/](npu_split_calibration/README.md)：NPU split reduction 固定 S 策略与 S=1 的配对性能标定，
  覆盖六类普通归约，自动追加 R/上下文并逐规则 holdout；支持百分比区间采集、指定多卡均分、跨机器离线合并、
  续跑和动态 shape 诊断，保存 lowering/tiling/grid 证据。
- [run_torchbench.py](../torchbench.md)：自动准备所选模型的数据，开关 Inductor 和精度测试。
- [run_torchbench_matrix.sh](../torchbench_matrix.md)：读取模型 CSV，串行运行静态/动态 shape、推理/训练、
  性能/精度的八种组合，保留逐项日志并生成结果宽表。
- [pta_case/](pta_case/README.md)：triu 与 quantile 系列 NPU 回归用例，按 PyTorch 版本选择预期 FX 图。
- [npu_inductor_213_retry/](npu_inductor_213_retry/README.md)：PyTorch 2.13 NPU Inductor 失败与跳过重跑；
  [最新 331 行总表](../../artifacts/npu-inductor-213-retry-20261011/results.csv) 保留上轮结果、重跑处理及最新结果。
- `elementwise_dynamic_perf/`: 配套提供 elementwise 性能采集和宽表 CSV 对比脚本；支持 CUDA/NPU，按
  `EXECUTION=eager|static|dynamic|group` 分进程采集，再将相同场景的 execution 和设备结果横向合并；
  `group` 为启用 Ascend symbolic group autotune 的 dynamic 编译路径。
- `dynamic_ub_tiling/`: 从 `group_kernel/all_case/` 挑选并改造的动态 UB tiling 性能 case，覆盖
  pointwise、broadcast、transcendental、reduction 和多输入 live-value 场景；使用
  `scripts/tools/compile_mode_perf.py --dynamic-ub WATERMARK [WATERMARK ...]` 开启并设置一个或多个 UB
  水位；每个水位使用独立 worker 和 artifact 目录，结果表会为每个水位生成独立的性能、比例和 tiling 列；不传
  该参数则只采集普通 dynamic 并使用 Legacy 路径。
- `run_model_profile_rounds.sh`: 重复执行完整模型测试命令，从命令和日志定位 compile、profile 目录，
  汇总 kernel 耗时并保存每轮产物。测试命令在脚本内配置，用法：`bash run_model_profile_rounds.sh [rounds]`。

## 统一轴性能对比

在目标机加载 CANN、torch 和 torch-npu 环境后，从 `torch-learn` 仓库根目录运行。
脚本用当前环境中的 torch-npu，默认用逻辑 `npu:0` 测 `mean + cat` 前向与 DenseNet `repro_model_y4.py` 前向加反向。
对比 PR 版本时，在各自装好对应 torch-npu 的环境里执行同一条命令。

```bash
python scripts/tests/npu_unified_axis_perf.py
python scripts/tests/npu_unified_axis_perf.py --case mean-cat --device 1 --steps 10 --captures 1
```

`--device` 使用进程内逻辑编号。设置 `ASCEND_RT_VISIBLE_DEVICES` 后，可以用 `--device 0` 选择第一张可见卡。
`--case densenet` 单独测 DenseNet。默认 `mean-cat` 采 3 段，每段 30 次，DenseNet 采 1 段 12 次。

`device_mean_us` 是每步 `kernel_details.csv` 的 `Duration(us)` 之和的平均值，`kernels_per_step` 是每步 kernel 数。
`profile_dir` 指向本次独立的采集目录，默认建在系统临时目录，可用 `--out` 指定父目录。
[性能脚本](npu_unified_axis_perf.py)
