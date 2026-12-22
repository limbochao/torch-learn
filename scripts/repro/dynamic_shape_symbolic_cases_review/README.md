# dynamic_shape_symbolic_cases_review

本目录存放动态 shape 符号重构版（`test_r1`～`test_r7`）11 类共 37 条失败用例的复现脚本，以及旧版 `test_ds_*`（15 条）测试源码归档，供与分析报告对照复测。

## 文件说明

- `test_repro_dynamic_shape_37.py`：重构版 11 类（37 条）失败用例的最小 pytest 复现集（按原始测试步骤还原，含类别 11 和类别 1 `sum_with_*` 等审查中指出的待调整用例）。
- `legacy_cases/`：重构前旧版 `test_ds_*` 测试源码归档（依赖已移除的旧 `ir.py` 接口，仅供历史对照）。

## 运行方式

在已安装 `torch`、`torch_npu`（重构版 `master`）和 `pytest` 的 NPU 环境中执行：

```bash
pytest -v --tb=line scripts/repro/dynamic_shape_symbolic_cases_review/test_repro_dynamic_shape_37.py
```

相关审查结论、上游 GPU 对照与修复优先级见：
`docs/issue-logs/dynamic-shape/dynamic-shape-symbolic-cases-review/index.md`
