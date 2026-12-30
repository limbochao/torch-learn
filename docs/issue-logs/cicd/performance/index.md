---
title: CICD 性能分析
---

# CICD 性能分析

## A5 设备 OP 与 Eager 对比

- [master 单项验证与 fallback 历史（2026-12-30）](a5-master-op-20261230.md)
  核对特征和入度融合、损失反向、独立 LogSoftmax 及动态 Softmax 的放开范围。
- [从 L20 生成代码到 A5 的整网实测（2026-12-29）](a5-l20-op-20261229.md)
  取行与原子累加融合、词表损失分解、动态 Softmax 归约及 SDPA 备选路径。
- [Electra 训练、GraphSAGE 和 CM3 推理（2026-12-29）](a5-device-op-20261229.md)
  定位随机数生成、索引重算和动态归约的开销，验证保留 Triton 的优化方案与缓存布局。

## 其他模型与后端对照

提升比采用 `(Eager 单步耗时 - Inductor 单步耗时) / Eager 单步耗时`。
优化目标为 NPU 的编译提升比持平或超过 GPU。
逐项比较同一语义计算的局部提升比，不用 NPU/GPU Inductor 绝对耗时差给问题排序，
也不用整网 Eager 比例缩放单个 kernel。

- [全量分析与共性问题：40 个模型、78 个场景](full-survey.md)：按模型分别记录 Infer / Train，
  具体列出 kernel、代码边界、GPU 做法、优化模块、耗时占比与整网贡献预算。
- [ElectraForCausalLM](models/ElectraForCausalLM.md)、[LayoutLMForMaskedLM](models/LayoutLMForMaskedLM.md)：
  保留首层 attention 和 FMA 已定位点，补充符合新口径的具体问题。
- [Train 首层 attention 的 constexpr/checker 根因](electra-layoutlm-train-first-attention-20261031.md)：
  历史源码与 checker 定位证据。
- [Index seed constexpr 修复与性能验证](../fixes/index-triton-seed-constexpr-fix.md)：
  最新 master 修复分支、修复前后完整 kernel、Electra 整步收益和精度证据。
- [两模型绝对耗时差历史分析](electra-layoutlm-train-gpu-inductor-gap-20261102.md)：
  已标记口径被替代，MM/AddMM 70.049 ms 不再作为编译优化依据。

- [MobileBertForMaskedLM](models/MobileBertForMaskedLM.md#train)：
  Train 第一项按 Inductor IR、runtime 候选生成、等价归约复用分别解释 outer reduction 问题，附 DSL 与收益估算；
  `_20` 保留 GPU 收益核验边界，`_0` 分段无收益。
- [NPU_A5 7 个 CICD 模型、10 场景 `triton` vs `triton_experimental` 性能分析与优化（2026-12-24）](a5-triton-vs-triton-experimental-20261224.md)：
  覆盖 `BertForMaskedLM`、`DistilBertForMaskedLM`、`ElectraForCausalLM`、`GPT2ForSequenceClassification`、`GoogleFnet`、`LayoutLMForMaskedLM`、`repvgg_a2`；包含实测基准、优化/精度边界、CNN 布局源码证据和 83 个独立 kernel 复现入口。
