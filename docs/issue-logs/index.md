---
title: 问题定位日志
---

# 问题定位日志

<section class="tl-note-band" markdown="1">
本分区记录 PyTorch、torch_npu 和 Inductor 相关问题的定位过程。重点不是只保存结论，而是保留复现方式、证据链、关键代码路径和验证结果。
</section>

<div class="tl-section-heading" markdown="1">
## 日志列表

按问题域归档，优先展示能复用排查方法的记录。
</div>

<div class="tl-card-grid tl-card-grid-two" markdown="1">
<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">FX Pass</span>
  <span class="tl-badge">FBGEMM</span>
  <span class="tl-badge">NPU</span>
</div>

### [dtype_optimal_pass 静默降级 to(int64) 导致 fbgemm.bounds_check_indices 类型不匹配](codegen/dtype-optimal-pass-int64-downgrade.html)

通过 NPU_A5 最小复现和 Dynamo/AOT 图对照，定位 `torch_npu` `pre_grad` pass 无条件改写 `to(torch.int64)` 为 `int32` 的根因，并对比上游 GPU 实现给出绕过与修复方案。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">MT</span>
  <span class="tl-badge">Performance</span>
  <span class="tl-badge">NPU</span>
</div>

### [MT 训练单步性能现状与 88 ms 优化目标](codegen/mt/index.html)

对照 Eager 和 Inductor 的整网单步耗时，汇总三类外归约的优化方向、预计收益及距 88 ms 目标的剩余差距。

[HSTU LayerNorm 反向](codegen/mt/hstu-layernorm-backward-v210-analysis.html) ·
[投影、Cast 与稀疏算子](codegen/mt/mt-non-layernorm-hotspots.html)
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">

### [Index codegen 归约循环中未定义的 R0_BLOCK 和 R1_BLOCK](codegen/index-codegen-reduction-block-advance.html)

用二维 argmax 和 scatter 融合归约解释指针步长与循环坐标如何对应，附 A5 修复前后生成代码和复测命令。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">

### [RFC #6045 Index codegen 的 8 条 NPU 用例失败复盘](codegen/index-codegen-rfc6045-case-failures.html)

通过用例与编译器版本对照，定位 block pointer 步长、分核边界和归约 dtype 问题，记录 A5 回归结果。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">

### [A5 上 cumprod 反向计算中的 UB 未对齐与静默精度错误](codegen/cumprod-backward-a5-cumsum-alignment.html)

独立复现两种分块的设备异常与精度错误，核对 BiShengIR 展平前后的行距，区分版本回归和候选编译失败。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Welford</span>
  <span class="tl-badge">NPU</span>
</div>

### [A5 上单行 Welford 的 BiShengIR 编译崩溃](codegen/welford-a5-bishengir-flatten.html)

固定 4226、5036 和 8192 列的输入，对照展平与多缓冲开关，给出独立编译命令和回归条件。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Welford</span>
  <span class="tl-badge">NPU</span>
</div>

### [A5 上 Welford 融合 LayerNorm 的跨行块读取](codegen/welford-periodic-load-a5.html)

用生成的 DSL 和 profiler 数据定位跨物理行读取的回退，验证整周期块读在相同输入下的性能和 codegen 适用条件。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Welford</span>
  <span class="tl-badge">NPU / GPU</span>
</div>

### [Welford 多轴 mask 修复与 A5、RTX 4090 性能复测](codegen/welford-norm-matrix-performance.html)

记录长表达式来源与共享 mask 修复，汇总原始 Welford 用例的 A5、RTX 4090 对照及劣化用例逐项分析。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Welford</span>
  <span class="tl-badge">NPU</span>
</div>

### [A5 大规约 Norm 的 Welford 性能与计时、精度核验](codegen/welford-large-reduction-npu-performance.html)

记录 12 项实测与关闭对照，定位全规约并行不足、四项 eager 计时漏计和大均值输入的精度失败。
补充 NPU 分块与合并的能力缺口、`num_splits` 适配入口及验证方案。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">

### NPU 归约的 mask 优化与 codegen 回退修复

- [PR !51443 的三类回退](codegen/npu-codegen-autotune-fallbacks-51443.html) 追踪归约编译失败、cat 行尾截断和计时警告，说明如何验证原生路径。
- [PR #50781：整除 tile 的 mask 与共享 tl.where 条件](codegen/welford-divisible-mask-and-shared-where.html) 对照同一 `var_mean` 的原始和优化后 Triton DSL。
- [PR #50782：NPU 归约 codegen 回退](codegen/npu-reduction-codegen-fallback-fixes.html) 复现 LayerNorm 的两层编译故障，并展示索引、布局、写回及 combine 的修复。

</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Welford</span>
  <span class="tl-badge">CUDA</span>
</div>

### [RTX 4090 大规约 Norm 的 Welford 路径与性能](codegen/welford-large-reduction-cuda-performance.html)

记录 12 项实测、精度和计时核验，按实际 kernel 拆分解释默认 Welford 与 eager 的差距。
汇总并行拆分、融合与线程布局的收益证据，明确尚未分离的算法贡献。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">BF16</span>
  <span class="tl-badge">Accuracy</span>
</div>

### [BF16 融合计算的中间舍入与 emulate_precision_casts](codegen/bf16-pointwise-rounding-emulate-precision-casts.html)

用连续加法解释 eager 与融合计算的舍入差异，记录源码边界、Triton 产物及 combo 精度复测。
</article>

<article class="tl-feature tl-card-accent-amber" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">CICD</span>
  <span class="tl-badge">Performance</span>
  <span class="tl-badge">NPU / GPU</span>
</div>

### [CICD 性能分析](cicd/performance/index.html)

记录 Eager / Inductor 的提升比对比，明确劣化 kernel、耗时差距、责任模块和验证范围。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">CICD</span>
  <span class="tl-badge">Fix</span>
  <span class="tl-badge">Validation</span>
</div>

### [CICD 问题修复](cicd/fixes/index.html)

记录具体问题的修复方案、代码改动、修复前后 kernel 和模型验证结果。
</article>

<article class="tl-feature tl-card-accent-rose" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">SIMD</span>
  <span class="tl-badge">Accuracy</span>
</div>

### [RMSNorm SIMD 多 reduction 轴 codegen 问题复盘](codegen/rms-norm-simd-multi-reduction-codegen.html)

记录 RMSNorm weight grad 在 `torch.compile` 后出现 NPU Inductor 精度错误的定位过程，包含错误 DSL、axis flatten、mask/value 坐标和 store 位置分析。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Dynamic Shape</span>
  <span class="tl-badge">Case Review</span>
  <span class="tl-badge">NPU / GPU</span>
</div>

### [动态 shape 符号用例（重构版）37 条失败审查与自然可达性](dynamic-shape/dynamic-shape-symbolic-cases-review/index.html)

按“正常入口能否自然触发”重新分级，结论为 2 个 P0、当前 P1 为 0、25 条 P2 防御项和 4 条 Invalid；同时记录 `NPU_A5` 上 `torch_npu 2.13.0.dev20261228` 清理 Triton 缓存后的 37 条失败复测结果与[原始失败分析](dynamic-shape/dynamic-shape-symbolic-cases-review/original-failure-analysis.html)。
</article>

<article class="tl-feature tl-card-accent-blue" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Codegen</span>
  <span class="tl-badge">Dynamic Shape</span>
  <span class="tl-badge">DLRM</span>
</div>

### [DLRM dynamic 与 static codegen 对比分析](dynamic-shape/dlrm-dynamic-vs-static-codegen-analysis.html)

对比 `dynamic=True` 与 `dynamic=False` 下的 FX graph 和 generated code，解释 dynamic shape、kernel type、
SIMT 切分及后续 concat lowering 的差异。
</article>

<article class="tl-feature tl-card-accent-amber" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Performance</span>
  <span class="tl-badge">DLRM</span>
  <span class="tl-badge">NPU</span>
</div>

### [DLRM embedding kernel 性能复现与收益口径](dynamic-shape/dlrm-embedding-kernel-performance-repro.html)

提供 `embedding_select` 与 `embedding_dense_backward` 前处理的最小 repro，区分 ATen fallback 本体和 fused 小 kernel 的性能影响。
</article>

<article class="tl-feature tl-card-accent-amber" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Symbolic Group</span>
  <span class="tl-badge">Performance</span>
  <span class="tl-badge">Observation</span>
</div>

### [relu_40 / relu_42 性能差异记录](symbolic-group/inductor-symbolic-group-relu-40-42-performance.html)

仅保存非线上代码产物中的性能现象和 kernel 信息，不把待验证推测写成根因。
</article>

<article class="tl-feature tl-card-accent-green" markdown="1">
<div class="tl-meta">
  <span class="tl-badge">Symbolic Group</span>
  <span class="tl-badge">Pointwise</span>
  <span class="tl-badge">Implementation</span>
</div>

### [Pointwise default symbolic group 分组策略实现说明](symbolic-group/pointwise-default-grouping-strategy.html)

说明动态 split、静态 split 前后关系、tiling product、`C_prefix * D` bucket normalization、
代表 shape 以及后续 elementwise 扩展边界。
</article>
</div>

<div class="tl-section-heading" markdown="1">
## 记录结构

新增日志建议尽量覆盖这些信息，便于后续复现、审阅和复用。
</div>

<ul class="tl-index-list">
  <li>
    <div><strong>问题背景</strong></div>
    <div>
      <p>说明触发场景、用户可见现象、影响范围，以及为什么需要定位。</p>
    </div>
  </li>
  <li>
    <div><strong>复现信息</strong></div>
    <div>
      <p>记录环境、输入规模、运行命令、最小复现脚本和必要的日志开关。</p>
    </div>
  </li>
  <li>
    <div><strong>证据链</strong></div>
    <div>
      <p>保留报错栈、中间产物、关键生成代码、源码分析路径和对照实验。</p>
    </div>
  </li>
  <li>
    <div><strong>结论验证</strong></div>
    <div>
      <p>说明根因、修复方向、验证命令、验证结果，以及仍需关注的风险。</p>
    </div>
  </li>
</ul>
