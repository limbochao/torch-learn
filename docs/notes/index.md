---
title: 学习笔记
---

# 学习笔记

<section class="tl-note-band" markdown="1">
本分区存放 PyTorch 相关学习笔记、源码阅读记录和机制分析。内容优先沉淀可复用概念、关键代码路径、实验结论和与 NPU/Inductor 相关的差异点。
</section>

<div class="tl-section-heading" markdown="1">
## 已整理内容

当前以编译和 codegen 方向为主，后续可继续扩展到前端捕获、runtime 和算子语义。
</div>

<ul class="tl-index-list">
  <li>
    <div>
      <strong>Compiler / Inductor</strong>
      <p>codegen 基础概念</p>
    </div>
    <div>
      <a href="compiler/codegen/inductor-codegen-terms.html">Inductor Codegen 术语说明</a>
      <p>解释 DSL、reduction lane、tile、stride、tiling 等阅读生成 kernel 时常见的术语。</p>
    </div>
    <div>
      <a href="compiler/codegen/inductor-pointwise-vs-elementwise.html">Inductor Pointwise 与 Elementwise 范围区别</a>
      <p>说明 Triton pointwise 为什么大于狭义 elementwise，并列出 broadcast、view/reindex、mask、copy、fill 等子类。</p>
    </div>
    <div>
      <a href="compiler/codegen/torch-npu-master-npu-kernel-type.html">torch_npu master 的 npu_kernel_type 选择逻辑</a>
      <p>按源码说明四种 type 的适用场景、赋值覆盖、索引回退，以及 autotune 最终编译模式。</p>
    </div>
    <div>
      <a href="compiler/codegen/welford-pr51564-design-and-validation.html">PR 51564 · Welford 整块掩码消减、条件复用与 A5 验证</a>
      <p>从整块判定和 tl.where 条件复用追到 ttadapter，区分标量时间、整核耗时和完整整块路径的收益，附两项 PR 联合对照。</p>
    </div>
    <div>
      <a href="compiler/codegen/welford-rsqrt-pr51565.html">PR 51565 · Welford 行级 rsqrt 外提与 A5 验证</a>
      <p>对照 11 例设备耗时与编译产物，用 Triton Ascend 源码和逐步编译结果说明外提条件，另看 85 例对照和均值复用。</p>
    </div>
    <div>
      <a href="compiler/codegen/welford-a5-95.html">A5 Inductor Welford 七项优化与 85 例验收</a>
      <p>对照各项的代码变化、完整 forward 的设备耗时和全量结果。</p>
      <p>
        归约与融合 ·
        <a href="compiler/codegen/welford-a5-full-reduction.html">全归约共享计数</a> ·
        <a href="compiler/codegen/welford-a5-view.html">GroupNorm 后处理融合</a> ·
        <a href="compiler/codegen/welford-a5-fold.html">QCV3 合并连续维</a>
      </p>
      <p>
        分块与调优 ·
        <a href="compiler/codegen/welford-a5-timing.html">交错计时选块</a> ·
        <a href="compiler/codegen/welford-a5-divisors.html">补充整除候选</a>
      </p>
      <p>
        参数跨行复用 ·
        <a href="compiler/codegen/welford-a5-preload.html">非对齐列宽</a> ·
        <a href="compiler/codegen/welford-a5-aligned.html">对齐列宽</a>
      </p>
    </div>
    <div>
      <a href="compiler/codegen/gpu-config-npu-impact.html">GPU 配置在 Ascend NPU 中的影响</a>
      <p>补全 48 项配置的默认状态、功能与性能影响，标明 NPU 不支持项及 FakeTensor、NPUGraph 的实际生效条件。</p>
    </div>
    <div>
      <a href="compiler/codegen/roadmap/">PyTorch Inductor Codegen 学习路线</a>
      <p>按八个目标系统学习 Dynamo、FX、Inductor IR、scheduler、backend codegen、dynamic shape 和 Ascend NPU；每章包含源码范围、架构总览和技术点专题。</p>
    </div>
    <div>
      <a href="compiler/symbolic-group/inductor-symbolic-group-v2.10.html">torch_npu v2.10.0 Symbolic Group 实现</a>
      <p>仅依据 v2.10.0 线上代码说明准入、代表 shape、candidate plan、autotune 和 dispatch。</p>
    </div>
    <div>
      <a href="compiler/debugging/npu-fx-graph-runnable-adaptation.html">NPU FX Graph Runnable 通用适配</a>
      <p>说明输入符号化、自定义算子占位、static/dynamic/group 模式和产物收集的通用边界。</p>
    </div>
    <div>
      <a href="compiler/debugging/torchbench-213-setup-and-test.html">TorchBench 2.13 环境准备与模型测试</a>
      <p>直接安装配套软件，测试时自动准备模型数据，默认使用 Inductor + Triton 检查精度。</p>
    </div>
  </li>
</ul>

<div class="tl-section-heading" markdown="1">
## 建议分类

新增笔记可以先按主题落到下列方向，等内容变多后再拆更细的导航。
</div>

<div class="tl-card-grid" markdown="1">
<article class="tl-card tl-card-accent-blue" markdown="1">
### Frontend

Dynamo、FX、export、graph break、guard 和 shape capture 等前端机制。
</article>

<article class="tl-card tl-card-accent-teal" markdown="1">
### Compiler

Inductor、codegen、scheduler、autotune、generated DSL 和后端 lowering。
</article>

<article class="tl-card tl-card-accent-amber" markdown="1">
### Runtime

dispatcher、executor、device runtime、stream、event 和 profiling 相关机制。
</article>

<article class="tl-card tl-card-accent-green" markdown="1">
### Ops

算子语义、shape、dtype、layout、stride 和精度行为专题记录。
</article>
</div>
