---
title: PR !51009：先统一结果坐标，再决定 NPU 分块
published: false
---

# PR !51009：先统一结果坐标，再决定 NPU 分块

这个用例先算出两张平均值表 `a`、`b`，再把它们拼进宽表 `joined`。旧流程先按 `b` 的行给 NPU 分工，
后来改用整张表的元素编号生成读写代码，两步用的编号对不上。!51009 先确定元素编号和实际读写位置，再让分块器决定
各个设备程序（program）从哪里开始、各自处理多少个结果。

!51009 的提交 `a2a7f93b5b` 直接基于 `master` `fd356da850`。!51001 则在换用元素编号时迁移已经选定的分块轴，
同时更新读写边界。
[Ascend/pytorch PR !51009](https://gitcode.com/Ascend/pytorch/merge_requests/51009) ·
[!51001 的故障与修复](npu-unified-axis-block-mismatch-rewritten.md)

## 1. 同一个平均值写进两张表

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

`x` 和 `y` 都有 199 批数据，每批 10 张小表，每张小表的最后两维分别是行、列。PyTorch 从 0 开始给维度编号，
所以 `mean.dim(y, [2])` 取形状 `[199, 10, 10, 64]` 的第三个数字对应的维度，沿每张小表的 10 行按列求平均。
`x` 的同一步每列用 6 个数。接着 `reshape` 把同一批的 10 组平均值接成一行，共 `10 × 64 = 640` 列。
`cat(..., 1)` 沿第二个维度拼接，把五段对应的行从左到右接起来，得到 199 行、3200 列的 `joined`。

`y[1, 1, :, 2]` 取第 2 批、第 2 张小表、第 3 列的全部 10 个数，平均值是 `5.5`。

这个 `5.5` 会出现在三个位置：

| 代码位置 | 含义 |
| --- | --- |
| `mean_y[1, 1, 2]` | 按小表行号求平均后，第 2 张小表的第 3 个平均值。 |
| `b[1, 66]` | `mean_y` reshape 成 `[199, 640]` 后，第 2 行第 `64 + 3 = 67` 列。 |
| `joined[1, 1346]` | `b` 前面有 `pad` 和 `a` 两段，所以是第 2 行第 `640 + 640 + 67 = 1347` 列。 |

代码下标从 0 开始；表中说“第 2 行”“第 1347 列”时按从 1 开始计数。

求平均时用 `(批号, 小表号, 列号)` 描述位置，拼接时用 `(行号, 列号)` 描述位置。编译器第一轮比较时，
没有匹配到这两种写法。它在代码中称为 `reorder` 的一轮检查里，把两边折算成从 `b` 开头数起的偏移，确认它们
指向同一个元素。这样，编译器可以把第二路求平均和「把 `b` 写进 `joined`」这段拷贝合成一个设备 kernel，
算一次 `5.5` 就能写到两个输出。

[PR !51009 的原始回归用例](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_combo_kernel_codegen.py#L435-L476)

[调度器比较两种位置写法的代码](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

## 2. 分工前先确定结果编号

把 `b` 按行从头数一遍，可以用 `0…127359` 给每个结果编号。例如 `b[1, 66]` 的编号是
`1 × 640 + 66 = 706`。用一个编号表示整张表的位置叫作展平。生成代码用 `x3` 表示这个编号，也用它
算出同一个结果在 `joined` 的 `b` 段中的位置。

| 步骤 | 旧流程 | !51009 |
| --- | --- | --- |
| 确定编号和分工 | 先用行号 `x5` 按 199 行分工。后续布局分析才改用 `x3` 生成读写地址。 | 先找出 `x3`，算出它对应的实际读写地址，再沿最终的轴分工。 |
| 生成启动参数 | 启动函数仍要求 `X5BLOCK_1`。自动调优按 `x3` 生成了 `X3BLOCK_1`，试运行时报缺参。 | 本例从首次分块起就用 `x3`。启动函数和自动调优都用 `X3BLOCK_1` 指定一块有多少个结果。 |

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
```

`_1` 是 ComboKernel 成员编号。这个成员负责 `b` 和 `joined` 中对应的同一批 127360 个结果。
排查这个历史报错时，可在基线 `4f57da690b` 上运行 !51001 文档中开启 ComboKernel 的 NPU 复现命令。
定位到首次选轴之后才发现 `x3` 时，可以沿下文的 !51009 流程检查分块器拿到的地址。
[!51001 的参数生成过程](npu-unified-axis-block-mismatch-rewritten.md#4-旧代码的状态错位) ·
[基线复现步骤](npu-unified-axis-block-mismatch-rewritten.md#8-复现和验证)

## 3. !51009 的分块流程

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

确认之后，编译器记录怎么从每个结果编号还原读写位置。

| 用途 | 从 `x3` 还原位置 |
| --- | --- |
| 读取要平均的输入 | `x0 = x3 % 64`，`x1 = x3 // 64`，偏移 `x0 + 64*r2 + 640*x1` |
| 写入平均值到 `b` | 连续写入，偏移 `x3` |
| 写入同一个值到 `joined` | `x4 = x3 % 640` 是列号，`x5 = x3 // 640` 是行号；从 `b` 这一段开头算，偏移 `x4 + 3200*x5` |

`r2` 仍用于遍历规约维，所以 `r2_mask` 保留；`x4` 和 `x5` 都由 `x3` 派生，边界只检查一次 `x3_mask`。

<details>
<summary>从调度器到分块器的源码入口</summary>

调度器先把第二路求平均和对应的拼接拷贝交给 NPU 后端。普通路径从 `codegen_node()` 进入，组合路径从
`codegen_combo_kernel()` 进入。`select_tiling()` 提供构造 kernel 时使用的初始维度和长度。构造
`NPUIndexTritonKernel` 时，编译器据此建立迭代坐标，再沿着下面的调用链确定最终分块轴。

```text
NPUIndexTritonKernel.__init__()
└─ decide_codegen_dims_in_kernel()
   └─ _finalize_kernel_codegen_dims()
      ├─ SplitTiling(self)
      ├─ _unify_codegen_axes(split_tiling.indexing)
      └─ select_split_tiling_axis(planning_indexing)
```

`_unify_codegen_axes()` 将子坐标变换代入索引表达式，供分块器分析。分块器更新候选轴后选择程序之间的
`split_axis` 和程序内部的 `tiling_axis`。生成设备代码时，编译器仍用原来的地址式，通过整除和取模得到其中的子坐标。

[轴规划入口](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py#L1570-L1597)
· [索引变换](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py#L3607-L3638)
· [分块入口](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/split_tiling.py#L325-L333)

</details>

## 4. 为什么要在分块前检查跨行访存

同一个结果编号推进一格，输入和输出的地址可能走出不同的距离。分块器会根据这些地址判断连续性。

一个普通 pointwise 例子很直观：某个输入每行有 83 项，只切出前 80 项再展平。用 `u` 表示展平位置，相对切片首地址的偏移是：

```text
83 * (u // 80) + u % 80
```

`u = 79` 对应地址 `79`，下一个 `u = 80` 对应地址 `83`，中间跳过 3 项；输出仍然可以直接写 `u`。同一个展平轴在输入上有跳跃，在输出上连续。把这个输入和输出一起交给分块器，它才能根据真实 stride 选择 block 大小和切分优先级。

源码会让统一轴参与向量 tiling，保留处理剩余元素的循环。跨行跳跃的索引仍按非连续访存参与分块判断。

## 5. 代码改动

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

## 6. 与 PyTorch 2.13 CUDA 的对照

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

`!51009` 对齐的是“坐标确定”与“分块决策”之间的依赖关系。CUDA 让各节点映射到融合组已选的 `x`，NPU 在后端发现唯一的 store 统一轴后把它交给分块器。NPU 继续使用自己的 split/tiling 规则、ComboKernel 成员分派和 grouped autotune。

[上游 cat lowering](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/lowering.py#L2278-L2342)

[CUDA tiling](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3036-L3054)

[CUDA 索引映射](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3150-L3168)

[CUDA 起点与 mask](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/triton.py#L329-L343)

[CUDA Grid1D](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/runtime/triton_heuristics.py#L5269-L5272)

## 7. 影响范围与验证

| 路径 | 影响 |
| --- | --- |
| ComboKernel 成员命中展平 | 构造成员时先完成坐标及分块规划，再让 ComboKernel 读取 split 轴做分派；grid、签名和调优候选都以 `X3BLOCK_1` 为准。成员在构造时设置 `allow_grouped_autotune=False`，表示成员内部不再单独生成 grouped autotune 计划，分派仍由外层 ComboKernel 处理。 |
| 普通 pointwise 和普通 reduction 命中展平 | 与 ComboKernel 成员共用 `NPUIndexTritonKernel` 的选轴流程。分块器从一开始就使用最终候选。普通 `GridNpu` 读取这次选择的结果。分块轴长度和访问 stride 可能改变 program 数、向量宽度或设备循环。 |
| 动态普通 kernel 命中展平 | 满足 grouped autotune 条件时，用最终的轴、长度与 block 参数构建计划，按实际 shape 选配置。 |
| 其它坐标 | 展平检查没有找到唯一候选时，以原轴和原地址参与规划；多个规约轴的连续性检查也经过这次整理，缺少可用的规约布局时按非连续处理。 |

[ComboKernel 成员构造及分派](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton_combo_kernel.py#L54-L81)

验证环境为 Ascend 950PR、PyTorch `2.13.0+cpu`、torch_npu `2.13.0.dev20261129`、Triton `3.6.0`、CANN `9.1.0`，使用提交 `a2a7f93b5b` 的 Python 改动。

`test_combo_kernel_codegen.py` 的 19 项通过。各相关用例和额外探测的检查内容如下。

| 验证路径 | 源码断言或实测 |
| --- | --- |
| `mean + cat`，ComboKernel 开 | 校验三个输出。检查 `X3BLOCK_1` 起点、块内循环、`x3_mask` 的条件，以及指定 load 和 store 使用该 mask。 |
| `mean + cat`，ComboKernel 关 | 校验三个输出。分轴布局来自生成代码的观察。 |
| 普通逐元素、规约 | 进入 `select_split_axis()` 时检查旧子轴已从候选移除、统一轴已进入候选。检查 `GridNpu`、坐标变换标记和零容差数值比对。 |
| 动态逐元素探测，ComboKernel 关 | batch `17`、`23`、`79` 均匹配 eager。记录到基于 `y4, y5, x1` 的 grouped 计划，block 参数为 `Y4BLOCK, Y5BLOCK, X1BLOCK`。 |

15 项连续规约布局、1 项动态 sum grouped autotune 和 2 项 Welford 代码生成或融合回归也通过。

[ComboKernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_combo_kernel_codegen.py#L434-L476)
· [普通 kernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_unified_axis_codegen.py#L17-L58)

确认测试环境导入了目标提交的 Python 源码后，在 Ascend/pytorch checkout 中分别运行原图和普通 kernel 回归。

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```

现有结果支持 !51009 在首次分块时使用展平后的坐标，并在上述路径上保持数值正确。
性能对比以及仅应用 !51001 后仍失败的用例暂无验证记录。
