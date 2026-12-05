---
title: PR !51009：先统一结果坐标，再决定 NPU 分块
published: false
---

# PR !51009：先统一结果坐标，再决定 NPU 分块

这篇文档讨论一个编译顺序问题：融合后的 NPU kernel 已经能用一条展平轴表示 `b` 及其在 `joined` 中对应切片的位置，但旧流程仍然先按原来的行号选择分块，生成代码时才换成展平轴。历史故障最终表现为启动时缺少 `X5BLOCK_1`；`!51001` 直接修复它，`!51009` 则从顺序上避免它再次出现。

**系列边界**：`!51001` 是在展平已经发生后，把 split 轴、签名、grid、autotune 和 mask 拉回一致，直接修复缺参和越界风险；`!51009` 则把坐标统一提前到第一次分块之前，消除“先按 `x5` 分工、再改 `x3`”的阶段依赖。本文讨论后者；故障解剖、普通 kernel 影响和逐行修复证据见 [PR !51001 重写版](npu-unified-axis-block-mismatch-rewritten.md)。

`!51009` 基于 `master` `fd356da850` 独立实现，提交为 `a2a7f93b5b`。本文回答三个问题：

1. 为什么一个平均值会同时出现在两张输出表里？
2. 为什么“先分工、后统一坐标”会出错？
3. `!51009` 改了哪些环节，验证覆盖了什么？

**读者**：需要定位 Inductor、torch_npu codegen 或 NPU 分块问题的工程师。

**结论先行**

| 问题 | 结论 |
| --- | --- |
| 表层报错 | launcher 缺少 `X5BLOCK_1`，autotune 试运行提供的却是 `X3BLOCK_1`。 |
| 真正原因 | 分块轴仍按行 `x5`（长度 199）规划，生成读写地址时却改用展平轴 `x3`（长度 127360）。 |
| 为什么不能只补参数 | 设备代码仍按旧轴计算 grid 和起点，`x3` 循环会覆盖该成员的 127360 个位置，尾块也没有正确的 mask。 |
| `!51001` 的作用 | 展平后把 split 轴迁移到 `x3`，并同步 autotune、签名、grid 和 mask；这是对历史故障的直接修复。 |
| `!51009` 的作用 | 把 `x3` 的识别和统一提前到首次 split/tiling 前，用真实访问 stride 和长度决定任务大小、grid、签名与调优候选；这是顺序重构，不是第二个缺参补丁。 |
| 验证结果 | ComboKernel 路径直接检查输出、`X3BLOCK_1` 和 `x3_mask`；普通路径检查输出、`GridNpu` 和派生坐标；具体见第 8 节。 |

注：`X3BLOCK_1` 末尾的 `_1` 是 ComboKernel 成员编号；`x3` 覆盖的是 `b` 的 127360 个位置，以及 `joined` 中 `b` 段对应的同一批 127360 个逻辑结果，不是整个 `joined`（199 × 3200）。

## 1. 用例：一个平均值，为什么要写两处

回归用例先对两路输入按列求平均，再把结果拼进一张更宽的表。

```python
import torch


def fn(x, y, pad):
    aten = torch.ops.aten
    mean_x = aten.mean.dim(x, [2])                 # [199, 10, 64]
    a = aten.reshape.default(mean_x, [199, 640])   # [199, 640]
    mean_y = aten.mean.dim(y, [2])                 # [199, 10, 64]
    b = aten.reshape.default(mean_y, [199, 640])   # [199, 640]
    joined = aten.cat.default([pad, a, b, pad, pad], 1)  # [199, 3200]
    return a, b, joined


generator = torch.Generator().manual_seed(0)
shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
x, y, pad = (torch.randn(shape, dtype=torch.float16, generator=generator) for shape in shapes)

# 把 y 的第 2 批、第 2 张小表、第 3 列设成 1 到 10，方便观察这个平均值。
y[1, 1, :, 2] = torch.arange(1, 11, dtype=y.dtype)

a, b, joined = fn(x, y, pad)
print(tuple(a.shape), tuple(b.shape), tuple(joined.shape))  # (199, 640) (199, 640) (199, 3200)
print(b[1, 66].item(), joined[1, 1346].item())              # 5.5 5.5
```

`x` 和 `y` 都有 199 批数据，每批 10 张小表；`x` 的小表是 `6 × 64`，`y` 的小表是 `10 × 64`。`y[1, 1, :, 2]` 取第 2 批、第 2 张小表、第 3 列的全部 10 个数，平均值是 `5.5`。

这个 `5.5` 会出现在三个位置：

| 代码位置 | 含义 |
| --- | --- |
| `mean_y[1, 1, 2]` | 按小表行号求平均后，第 2 张小表的第 3 个平均值。 |
| `b[1, 66]` | `mean_y` reshape 成 `[199, 640]` 后，第 2 行第 `64 + 3 = 67` 列。 |
| `joined[1, 1346]` | `b` 前面有 `pad` 和 `a` 两段，所以是第 2 行第 `640 + 640 + 67 = 1347` 列。 |

代码下标从 0 开始；表中说“第 2 行”“第 1347 列”时按从 1 开始计数。

求平均时用 `(批号, 小表号, 列号)` 描述位置，拼接时用 `(行号, 列号)` 描述位置。调度器在 `reorder` 融合轮把两边都折算成从 `b` 开头数起的偏移，确认它们指向同一个元素，于是把求平均和“把 `b` 写进 `joined`”放进同一个 kernel。这样算出一次 `5.5`，就能同时写到两个输出。

[PR !51009 的原始回归用例](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_combo_kernel_codegen.py#L435-L476)

[调度器比较两种位置写法的代码](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

## 2. 这段代码在 codegen 的什么位置

一句话定位：故障发生在 **NPU kernel 对象的轴规划层**，不是 Scheduler 的融合判定，也不是最后拼接 Triton 字符串的发射阶段。它位于“调度器已经交付融合节点”之后、“metadata、函数签名、grid 和设备源码被固定”之前。

从这个位置往上看，Scheduler 已经完成 `reorder` 融合，`mean` 和 `cat` 是同一个 node group；往下看，后端还没有生成最终的 metadata 和 wrapper。中间这段由 `NPUIndexTritonKernel` 把 node schedule 转成一组迭代轴，并决定哪根轴负责 program 之间的 split、哪些轴负责 program 内部的 tiling。`!51009` 改的不是地址表达式本身，而是这组轴的**确定顺序**。

| 阶段 | 入口 | 产物 | 本例中的含义 |
| --- | --- | --- | --- |
| 1 | Scheduler | `FusedSchedulerNode` / ComboKernel node | `mean_y` 和 `cat` 已经融合；本文不改变这一步 |
| 2 | NPU 后端入口 | `NPUCombinedScheduling.codegen_node()` / `codegen_combo_kernel()` | 把融合节点交给 NPU scheduling |
| 3 | node schedule 与初始 tiling | `generate_node_schedule()`、`select_tiling()`、`create_kernel_choices()`；Combo 走 `NPUComboKernel.create_triton_kernel()` | 生成读写顺序和初始 tiling；最终的 split/tiling 轴此时还没有决定 |
| 4 | **轴规划** | `NPUIndexTritonKernel.__init__()` → `decide_codegen_dims_in_kernel()` → `_finalize_kernel_codegen_dims()` → `SplitTiling.select_split_tiling_axis()` | **问题与 `!51009` 修复都在这里**：决定 `x5` 还是 `x3` 负责分工 |
| 5 | 产物固定 | `create_inductor_meta()`、`get_block_args()`、`_calculate_split_blocks()`、`codegen_body()` / `indexing()` | 把第 4 步的轴状态写成 metadata、签名、grid、循环和 mask；这里只消费，不再选轴 |
| 6 | 运行前 | autotune / launcher | 参数名对不上时在这里报错，但根因在第 4 步 |

这里的“`select_tiling()`”是 kernel 构造前的通用初始 tiling，不等于 NPU 最终的轴选择；真正的 split/tiling 决策在 `NPUIndexTritonKernel` 构造函数的末尾。

```mermaid
flowchart TB
    S["Scheduler：融合已完成"] --> A["NPUCombinedScheduling.codegen_node<br/>或 codegen_combo_kernel"]
    A --> B["NPUTritonScheduling<br/>generate_node_schedule + select_tiling"]
    B --> C["构造 NPUIndexTritonKernel"]
    C --> D["decide_codegen_dims_in_kernel"]
    D --> E["_finalize_kernel_codegen_dims<br/>NPU 最终轴规划入口"]
    E --> F["!51009：_unify_codegen_axes<br/>先识别 x3 并重写索引"]
    F --> G["select_split_tiling_axis<br/>第一次选轴就使用 x3"]
    G --> H["create_inductor_meta / get_block_args<br/>_calculate_split_blocks / codegen_body"]
    H --> I["autotune / launcher"]
    E -.旧流程.-> J["先按 x5 选 split/tiling"]
    J -.之后布局分析.-> K["才发现 x3<br/>但选轴已经完成"]

    classDef fixed fill:#eaf8f0,stroke:#398269,color:#194239
    classDef old fill:#fff4eb,stroke:#a76639,color:#522812
    classDef neutral fill:#eff6ff,stroke:#4672a9,color:#183153
    class F,G fixed
    class J,K old
    class A,B,C,D,E,H,I,S neutral
```

对应的执行栈是：

```text
NPUIndexTritonKernel.__init__()                         triton.py:1026
└─ decide_codegen_dims_in_kernel()                      triton.py:1249
   ├─ _mark_store_index_keys()
   ├─ _transform_schedule_indexing()
   ├─ ...
   └─ _finalize_kernel_codegen_dims()                   triton.py:1570
      ├─ SplitTiling(self)                              split_tiling.py:44
      ├─ _unify_codegen_axes(split_tiling.indexing)     triton.py:3607  ← !51009
      └─ select_split_tiling_axis(planning_indexing)    split_tiling.py:325
```

`select_split_axis()` 会读取 `sorted_axis` 的长度、当前索引的 stride 和低维信息，然后把结果写进 `kernel.split_axis`。一旦它按 `x5` 的 199 行完成选择，后续的 metadata、签名、grid 和设备循环都会把 `x5` 当作既成事实。`!51009` 把 `_unify_codegen_axes()` 放在这次选择之前，使 `select_split_axis()` 第一次看到的就是 `x3` 和真实地址，而不是“先选 `x5`、再在布局分析中改 `x3`”。

这不是可以只在末尾补一个参数的问题：`split_axis` 是 kernel 的轴契约，后面至少有四个独立消费者。

| 下游消费者 | 读取的轴状态 | 如果轴状态错位 |
| --- | --- | --- |
| `create_inductor_meta()` | `sorted_axis` 的活动轴名和 `split_axis` 槽位 | autotune 生成 `X3BLOCK_1`，但运行时仍可能要求旧轴参数 |
| `NPUComboKernel.get_block_args()` | 每个成员的 `split_axis` 对象 | launcher 签名仍拼出 `X5BLOCK_1` |
| `SIMDDispatch._calculate_split_blocks()` | `split_axis[0].length` | grid 按 199 行而不是 127360 个元素划分 |
| `codegen_body()` / `indexing()` | 坐标变换、活动轴和 mask 映射 | 设备循环使用 `x3`，但 program 起点或尾块 mask 仍按旧轴生成 |

所以修复位置不能放在 `create_inductor_meta()`（它只序列化现状），也不能放在 launcher（那时签名和 grid 已经生成）。`!51009` 在 `select_split_tiling_axis()` 之前提交统一坐标，等于在任何下游产物生成之前把“哪根轴负责分工”的唯一事实源改正。

[轴规划入口](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py#L1026-L1087)、[`_finalize_kernel_codegen_dims()`](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py#L1570-L1597)、[`_unify_codegen_axes()`](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py#L3607-L3638)、[`select_split_tiling_axis()`](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/split_tiling.py#L325-L333) 可以直接对照提交 `a2a7f93b5b` 阅读。

## 3. 关键矛盾：先分工，还是先统一坐标

旧流程和新流程的差别不在某一行参数，而在两个阶段的先后顺序。

| 阶段 | 旧流程 | `!51009` 后的流程 |
| --- | --- | --- |
| 1 | `SplitTiling` 先按 `b` 的 199 行选择分块轴 `x5`。 | 先收集输入读取、结果写出的位置，识别能统一表示这些位置的 `x3`。 |
| 2 | 后续布局分析发现可以用长度 `127360` 的 `x3` 表示 `b` 的全部位置，以及 `joined` 中 `b` 段对应的同一批逻辑结果。 | 记录 `x3` 到 `x0/x1/x4/x5` 的变换关系，并保留 store 索引作为证据。 |
| 3 | 启动代码和 kernel 签名仍使用 `X5BLOCK_1`，autotune 试运行按 `X3BLOCK_1` 评估。 | 把 `x3` 交给分块器，让 split/tiling、grid、签名和调优计划使用同一套坐标。 |
| 4 | 设备循环按 `x3` 覆盖该成员的 127360 个位置，但 program 起点仍来自旧轴，尾块 mask 不完整。 | 每个 program 从自己的 `x3` 起点开始，load/store 共用 `x3_mask`。 |

旧代码的报错是：

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
```

这个报错在 [故障解剖篇](npu-unified-axis-block-mismatch-rewritten.md) 中会拆成签名、grid/循环和 mask 三层。这里只需要抓住与本篇有关的结论：

- `SplitTiling` 先按 `x5` 选择长度 199 的行轴；`select_golden_varlist()` 后续才发现长度 `127360` 的 `x3`。
- 启动代码和 kernel 签名仍按 `x5` 生成 `X5BLOCK_1`，autotune 试运行却按 `x3` 生成 `X3BLOCK_1`。
- 设备循环已经使用 `x3`，但 program 起点和尾块 mask 没有同步；补参数不能修复分工。

因此，`X5BLOCK_1` 只是最外层的症状。根因是“哪个轴负责分块”这个信息在流程中被拆成了两份：分块阶段认 `x5`，代码生成阶段认 `x3`。

`!51001` 解决的是展平已经发生之后的错位：把已选分块轴迁到 `x3`，清掉旧轴的分块标记，并让派生坐标使用 `x3_mask`。`!51009` 继续向前一步：既然最终地址一定会用 `x3` 表示，就不要先用 `x5` 做一次分块再回来修，而是第一次分块就用 `x3`。前者回答“已经错位时怎么修”，后者回答“怎样让错位不发生”。

`!51001` 这组修复的合理性也应从不变式理解：它没有伪造一个 `X5BLOCK_1`，而是在统一轴已经替换活动轴之后，把 split 角色迁到表示同一迭代空间的 `x3`，重新编号，清理按旧轴建立的调优计划，并用 `x3_mask` 保护由 `x3` 派生的坐标。这样签名、grid、设备循环和 mask 才是同一轴契约的投影；只补参数或只补 mask 都会留下其余阶段的错位。详细论证和反事实检查见 [PR !51001 重写版的“合理性判断”](npu-unified-axis-block-mismatch-rewritten.md#合理性判断为什么这不是补参数)。

## 4. `!51009` 的执行流程

下图从编译器检查读写位置开始。它确认 `x3` 能表示 `b` 的所有结果位置后，先记下如何从 `x3` 还原输入下标和拼接位置，再用这些实际地址决定每份任务负责多少个平均值。每个任务内部还会分批计算；代码中的 `split` 和 `tiling` 分别负责这两层分工。对于运行时才确定大小的程序，满足条件时还会为不同 shape 准备 `grouped autotune` 方案。

![PR !51009 的流程图。先确定结果编号和实际读写位置，再给 NPU 分工，最后生成启动参数和边界检查。](assets/npu-unified-axis/pr-51009-tiling-order.png)

<details>
<summary>Mermaid 源码</summary>

```mermaid
flowchart TD
    A["收集输入读取的位置<br/>以及结果写出的位置"] --> B{"同一组位置有不同下标，<br/>且写出结果的代码里<br/>能找到唯一的编号方式？"}
    B -->|满足条件| C["x3 为 b 与 joined 中 b 段<br/>共 127360 个逻辑结果编号<br/>记下如何还原原来的下标"]
    B -->|不满足| D["按原来的下标<br/>计算读写位置"]
    C --> E["用 x3 计算读写位置<br/>把 x3 交给分块器"]
    E --> F["按实际读写位置分工<br/>决定任务大小和块内计算<br/>按条件准备调优方案"]
    D --> F
    F --> G["生成启动参数和设备循环<br/>每份任务从自己的位置开始"]
    F --> H["生成读取和写入的下标<br/>按实际编号检查边界<br/>本例使用 x3_mask"]

    classDef shared fill:#eff6ff,stroke:#4672a9,color:#183153
    classDef unified fill:#eaf8f0,stroke:#398269,color:#194239
    classDef original fill:#f4f5f7,stroke:#647285,color:#29384b
    class A,B,F,G,H shared
    class C,E unified
    class D original
```

</details>

识别统一轴需要满足两个条件：

1. 同一组位置存在不同的下标展开方式，例如一边按 `(批号, 小表号, 列号)` 写，另一边按 `(行号, 列号)` 读。
2. 写出结果的代码里存在一个唯一候选，其长度等于第一种展开方式的维长乘积，并且位于子轴集合之外。本例中这个候选就是长度为 `127360` 的 `x3`。

确认之后，编译器会记录类似下面的坐标变换：

| 用途 | 从 `x3` 还原位置 |
| --- | --- |
| 读取要平均的输入 | `x0 = x3 % 64`，`x1 = x3 // 64`，偏移 `x0 + 64*r2 + 640*x1` |
| 写入平均值到 `b` | 连续写入，偏移 `x3` |
| 写入同一个值到 `joined` | `x4 = x3 % 640` 是列号，`x5 = x3 // 640` 是行号；从 `b` 这一段开头算，偏移 `x4 + 3200*x5` |

`r2` 仍用于遍历规约维，所以 `r2_mask` 保留；`x4` 和 `x5` 都由 `x3` 派生，边界只检查一次 `x3_mask`。

## 5. 为什么 stride 必须在选块前知道

统一轴不一定在输入和输出上都连续。分块器如果只看旧轴，容易把跨行跳读取成连续访问，进而选错向量宽度或省掉尾块循环。

一个普通 pointwise 例子很直观：某个输入每行有 83 项，只切出前 80 项再展平。用 `u` 表示展平位置，相对切片首地址的偏移是：

```text
83 * (u // 80) + u % 80
```

`u = 79` 对应地址 `79`，下一个 `u = 80` 对应地址 `83`，中间跳过 3 项；输出仍然可以直接写 `u`。同一个展平轴在输入上有跳跃，在输出上连续。把这个输入和输出一起交给分块器，它才能根据真实 stride 选择 block 大小和切分优先级。

这也是 `!51009` 不只是“把轴名从 `x5` 改成 `x3`”的原因。轴名变化会同时改变：

- 相邻 program 的工作边界；
- 一个 program 内的向量化维度；
- 设备循环的起点、长度和剩余元素处理；
- mask 由哪根轴生成。

## 6. 代码改动：把坐标关系交给后续阶段

下表按提交 `a2a7f93b5b` 说明主要改动。行号对应
[triton.py](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py)
和
[split_tiling.py](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/split_tiling.py)。

| 位置 | 改动 | 为什么需要 |
| --- | --- | --- |
| `triton.py:1057–1058, 1532–1539` | `unified_axes` 保存展平轴对象，`coordinate_transforms` 保存每个子坐标的 SymPy 表达式；提前保留 store 索引。 | `x3` 负责迭代，`x4 = x3 % 640` 等表达式负责生成地址和推导边界；store 是确认统一轴的依据。 |
| `triton.py:3422–3504, 3574–3638` | 同一轴前缀下发现不同的维度拆法时，检查 store 中长度等于第一种拆法维长乘积、又在子轴集合外的候选；只有唯一候选才记为统一轴。 | 以现有 store 的一维迭代坐标为基准，用整除和取模描述子坐标，再代回地址式并按统一轴长度简化。 |
| `triton.py:1570–1596` | `_finalize_kernel_codegen_dims()` 先执行 `_unify_codegen_axes()`，再调用 `select_split_tiling_axis()`，随后执行规约布局、no-loop 和 Welford 分析。 | 后续规划拿到已确认的坐标，首次选轴就能使用 `x3` 的真实长度和地址式。 |
| `split_tiling.py:50–67, 325–345` | 从活动轴列表中移除子坐标并加入统一轴，按最终索引分析 stride 和规约，选择 split、tiling，并按条件构建 grouped 计划。 | metadata 通过 `sorted_axis` 给活动轴编号；分块轴、调优参数和 grid 必须使用同一份索引。 |
| `split_tiling.py:237–246, 295–307, 991–1014` | 统一轴即使存在跨行跳跃也进入向量 tiling，并保留处理剩余元素的循环；只有纯统一轴项可以按 stride 1 处理。 | 统一轴给派生下标提供向量 lane；有跨行跳跃时，启发式必须按真实的非连续访存判定。 |
| `triton.py:2683–2691, 3682–3687, 4976–4983` | 布局选择从 tiling 轴取维序，Triton 代码把变换表达式写成派生坐标赋值，`indexing()` 用这些表达式的自由符号找 mask 所属轴。 | `cat` 的写入仍按 `x4 + 3200*x5` 定址，`x4` 和 `x5` 都依赖 `x3`，所以只需要一份 `x3_mask`；归约输入继续叠加 `r2_mask`。 |

## 7. 与 PyTorch 2.13 CUDA 的对照

对照使用上游 v2.13.0（`cf30153c4c1`）的 `sm_89` FakeTensor 源码检查。这里的 FakeTensor 检查只做编译期生成代码分析，不执行 GPU kernel；`sm_89` 是 CUDA 架构目标。两边最终都要让分块使用融合组选定的输出坐标，但决策入口不同。

CUDA 默认的 `max_complex_pointwise_cat_inputs` 是 `8`，五段 `cat` 默认走 pointwise 表达式，生成独立的 `mean` 和 `cat` kernel。NPU 的阈值是 `4`，五段 `cat` 走 `ConcatKernel`，每段 copy 可以单独作为融合候选。为了对齐比较，CUDA 的两类 pointwise cat 阈值被设为 `0`，让它也生成分段 copy。上游 `reorder` 轮的共享访存得分从 `0` 升到 `254720` 字节，第二路 `mean` 和 copy 融合。

上游 `SIMDScheduling` 先为融合组调用 `get_tiling_and_scores()`，选择长度 `127360` 的 `x`，再用 `split_and_set_ranges()` 把各节点的访存映射到该 tiling。`Grid1D` 用 `ceildiv(xnumel, XBLOCK)` 决定 program 数，`tl.program_id(0) * XBLOCK` 决定块起点，两个 store 通过同一个 `xindex < xnumel` 保护尾块。

```python
xoffset = tl.program_id(0) * XBLOCK
xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
xmask = xindex < xnumel
# ...
x3 = xindex
x4 = xindex % 640
x5 = xindex // 640
# ...
tl.store(out_ptr1 + x3, tmp8, xmask)
tl.store(out_ptr2 + (x4 + 3200*x5), tmp8, xmask)
```

`!51009` 对齐的是“坐标确定”与“分块决策”之间的依赖关系。CUDA 让各节点映射到融合组已选的 `x`，NPU 在后端发现唯一的 store 统一轴后把它交给分块器。NPU 继续使用自己的 split/tiling 规则、ComboKernel 成员分派和 grouped autotune，并没有复制 CUDA 的调度器。

[上游 cat lowering](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/lowering.py#L2278-L2342)

[CUDA tiling](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3036-L3054)

[CUDA 索引映射](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3150-L3168)

[CUDA 起点与 mask](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/triton.py#L329-L343)

[CUDA Grid1D](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/runtime/triton_heuristics.py#L5269-L5272)

## 8. 影响范围与验证

| 路径 | 影响 |
| --- | --- |
| ComboKernel 成员命中展平 | 构造成员时先完成坐标及分块规划，再让 ComboKernel 读取 split 轴做分派；grid、签名和调优候选都以 `X3BLOCK_1` 为准。成员在构造时设置 `allow_grouped_autotune=False`，表示成员内部不再单独生成 grouped autotune 计划，分派仍由外层 ComboKernel 处理。 |
| 普通 pointwise 和普通 reduction 命中展平 | 与 ComboKernel 成员共用 `NPUIndexTritonKernel` 的选轴流程。轴迁移完成后，普通 `GridNpu` 可以按最终候选分工；迁移前若所选 split 轴被移除，则会因旧轴参数无法解析而在启动前失败。分块轴长度和访问 stride 可能改变 program 数、向量宽度或设备循环。 |
| 动态普通 kernel 命中展平 | 满足 grouped autotune 条件时，用最终的轴、长度与 block 参数构建计划，按实际 shape 选配置。 |
| 其它坐标 | 展平检查没有找到唯一候选时，以原轴和原地址参与规划；多个规约轴的连续性检查也经过这次整理，缺少可用的规约布局时按非连续处理。 |

[ComboKernel 成员构造及分派](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton_combo_kernel.py#L54-L81)

验证环境为 Ascend 950PR、PyTorch `2.13.0+cpu`、torch_npu `2.13.0.dev20261129`、Triton `3.6.0`、CANN `9.1.0`，使用提交 `a2a7f93b5b` 的 Python 改动。

- `test_combo_kernel_codegen.py` 的 19 项通过。`mean + cat` 以 `combo_kernels=True/False` 分别跑数值校验；开启时检查成员的 `X3BLOCK_1`、块内循环、load 和 store 的 `x3_mask`，关闭时该图走普通的分轴布局。
- `test_unified_axis_codegen.py` 的普通 pointwise、普通 reduction 两个子用例都触发展平。测试在 `select_split_axis()` 入口检查子坐标已从候选中移除、所有统一轴已进入候选，再检查生成了 `GridNpu` 和派生坐标，且结果与 eager 逐元素一致。这条测试直接断言的是坐标生成和数值，不额外检查 mask 字符串。
- 动态普通 pointwise 探测关闭 ComboKernel，用同类切片和 reshape 图运行 batch `17`、`23`、`79`。三个 shape 均匹配 eager，生成了基于 `y4, y5, x1` 的 grouped 计划，block 参数为 `Y4BLOCK, Y5BLOCK, X1BLOCK`。
- 15 项连续规约布局、1 项动态 sum grouped autotune、2 项 Welford 代码生成或融合回归通过。验证覆盖数值、生成代码，以及分块和调优配置的可用性。

| 验证路径 | 直接断言 |
| --- | --- |
| ComboKernel 开 | 3 个输出数值；`X3BLOCK_1` 起点；块内循环；load/store 的 `x3_mask`。 |
| ComboKernel 关 | 3 个输出数值；该图走普通分轴布局；不检查 `X3BLOCK_1`。 |
| 普通 pointwise/reduction | 输出数值；普通 `GridNpu`；坐标变换标记；子轴已从候选移除。 |
| 动态 pointwise 探测 | 3 个 shape 的输出数值；grouped 计划的 `y4, y5, x1` 和对应 block 参数。 |

这里的 19 项是 `test_combo_kernel_codegen.py` 本轮通过数；后文 47 项是更大范围的回归统计，两者口径不同。

在 Ascend/pytorch checkout 中可分别运行原图和普通 kernel 回归：

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```

## 9. 两篇文档的边界与排查清单

遇到类似问题时，可以按下面的顺序判断是不是同一类缺陷：

1. 报错或签名里出现的 block 参数，是否对应一个已经被移除的轴？
2. 生成代码里的 grid、program 起点和循环长度，是否来自同一组活动轴？
3. 由统一轴派生的 load/store 是否使用统一轴的 mask，而不是已删除子轴的 mask？
4. 如果存在 grouped autotune 计划，它是否仍然引用展平前的轴和分块参数？
5. 分块决策是否已经看到统一轴在输入和输出上的真实 stride？

第 1–4 项描述的错位由 `!51001` 在展平后兜底修复。其中第 1、2、4 项的生成时点也受 `!51009` 影响：`!51009` 让 grid、签名和调优候选从一开始就基于 `x3`，而不是先生成再迁移。第 5 项是 `!51009` 特有的收益。两者不是互斥分类：`!51001` 回答“已经错位时怎么修”，`!51009` 回答“怎样让分块器一开始就看到最终坐标”。

**证据边界**：现有材料没有提供只应用 `!51001` 后仍会失败的独立案例，也没有性能对比。`!51009` 的增量价值是结构性的：消除阶段依赖，避免先按 `x5` 选块再迁移；其正确性由 ComboKernel 和普通 kernel 回归覆盖，而不是由另一个缺参错误证明。
