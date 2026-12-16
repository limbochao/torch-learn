# 学习笔记

本目录存放 PyTorch 相关学习笔记、源码阅读记录和机制分析。

## A5 Inductor Welford 优化

[七项改动的效果与 85 例验收](compiler/codegen/welford-a5-95.md)按完整 forward 比较 eager 和 Inductor 的设备耗时。

- 归约与融合 · [全归约共享计数](compiler/codegen/welford-a5-full-reduction.md)、
  [GroupNorm 后处理融合](compiler/codegen/welford-a5-view.md)、
  [QCV3 合并连续维](compiler/codegen/welford-a5-fold.md)
- 分块与调优 · [交错计时选块](compiler/codegen/welford-a5-timing.md)、
  [补充整除候选](compiler/codegen/welford-a5-divisors.md)
- 参数跨行复用 · [非对齐列宽](compiler/codegen/welford-a5-preload.md)、
  [对齐列宽](compiler/codegen/welford-a5-aligned.md)

## 建议分类

- `frontend/`: Dynamo、FX、export 等前端机制。
- `compiler/codegen/`: Inductor codegen 学习路线、基础概念和 kernel 分类。
- `compiler/symbolic-group/`: symbolic grouped autotune 线上机制。
- `compiler/debugging/`: runnable 适配和通用调试方法。
- `runtime/`: dispatcher、executor、device runtime 等运行时内容。
- `ops/`: 算子语义、shape、dtype、layout 等专题记录。

新增笔记时可以参考仓库中的 [学习笔记模板](../../templates/note.md)。
