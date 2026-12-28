# dynamic_shape_symbolic_cases_review

本目录存放动态 shape 符号重构版（`test_r1`～`test_r7`）11 类共 37 条失败用例的完整复现脚本，以及旧版 `test_ds_*`（15 条）测试源码归档。

## 文件说明

- `test_repro_dynamic_shape_37.py`：按原始测试步骤还原的 37 条单元级失败复现集。脚本保留全部原始失败断言，以及审查判定为需要调整的类别 11、类别 1 `sum_with_*` 共 4 条 Invalid 用例，便于在同一基线上复测。
- `legacy_cases/`：重构前旧版 `test_ds_*` 测试源码归档（依赖已移除的旧 `ir.py` 接口，仅供历史对照）。

这份脚本覆盖原日志中的全部 37 条失败。原 `test_r1_*`～`test_r7_*` 测试文件及其余通过用例没有随日志提供，因此当前归档范围为 37 条失败复现集。

## 最新环境与结果

在 `NPU_A5` 的 `pta_213_case` 环境中，通过 `scripts/tools/download_torch_npu_daily.py` 安装 `torch_npu 2.13.0.dev20261228`（`v2.13.0` 分支 build `20261228.2`，内部 `git_version=2d5543030497003e4d5d44513958d538145cdf62`），配套 `torch 2.13.0+cpu`、`triton 3.6.0`、`triton-ascend 3.6.0+dev20261219`。安装 wheel 为 `torch_npu-2.13.0.dev20261228-cp311-cp311-manylinux_2_28_x86_64.whl`，SHA-256 为 `5d88be1bbd9de5a1e030203c44b276e7660a14425c73b197b3a99e6f4176e85f`。

清理旧编译缓存并改用全新缓存目录后的结果为 **37 failed, 0 passed, 14 warnings in 5.98s**。这 37 条覆盖内部函数和代码生成结果的单元级复现。

## 运行方式

在已安装上述 `torch`、`torch_npu` 和 `pytest` 的 NPU 环境中执行：

```bash
conda activate pta_213_case
rm -rf /tmp/torchinductor*
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_dynamic_shape_recheck_v213_20261228
pytest -v --tb=line scripts/repro/dynamic_shape_symbolic_cases_review/test_repro_dynamic_shape_37.py
```

相关自然可达性结论、P0 修复评估、上游 GPU 对照与逐条用例分析见：
[动态 shape 符号用例审查报告](../../../docs/issue-logs/dynamic-shape/dynamic-shape-symbolic-cases-review/index.md)。
