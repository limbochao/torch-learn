---
title: PR !51009 在选分块轴前完成 NPU 坐标展平
published: false
---

# PR !51009 在选分块轴前完成 NPU 坐标展平

分块器需要知道每个设备 program 负责处理哪些元素。融合后的多个访存如果能用同一个展平坐标表示，
就先确定这个坐标，再决定怎么把工作分给各个 program。这样 stride、分块参数、动态调优计划和访存边界
都按同一套坐标计算。!51009 基于 `master` 的 `fd356da850` 独立实现，提交为 `a2a7f93b5b`。
[Ascend/pytorch PR !51009](https://gitcode.com/Ascend/pytorch/merge_requests/51009)

## 为什么要调整顺序

原始用例有两个输入，形状分别为 `[199, 10, 6, 64]` 和 `[199, 10, 10, 64]`。两者沿第 2 维求均值，
把结果都 reshape 成 `[199, 640]`，单独返回两路结果，并在第 1 维拼接 `[pad, a, b, pad, pad]`。
调度器的 reorder 融合轮发现第二路归约的结果和 `cat` 的一段 copy 访问同一块数据，允许一次计算同时写出两个结果。
融合后的设备 kernel 仍要为输入和两个输出生成各自正确的地址。

取第二路归约，`x3` 可以统一表示 `199 × 640 = 127360` 个输出元素中的任意一个。
`r2` 遍历长度为 `10` 的归约维。三个地址可以从同一个 `x3` 还原。

| 访存 | 坐标和地址 |
| --- | --- |
| 读取第二路归约输入 | `x0 = x3 % 64`，`x1 = x3 // 64`，偏移 `x0 + 64*r2 + 640*x1` |
| 写第二路均值结果 | 连续写入，偏移 `x3` |
| 写入 cat 的对应切片 | `x4 = x3 % 640`，`x5 = x3 // 640`，切片内偏移 `x4 + 3200*x5` |

原来 `SplitTiling` 先按 `x5` 的 199 行分工。后续 `select_golden_varlist()` 在计算布局时识别出统一轴 `x3`，
并把 `x5` 等轴移出活动轴。这样 grid 和 kernel 签名继续要求 `X5BLOCK_1`，autotune 却按新的活动轴提交
`X3BLOCK_1`。即便事后把 block 名迁到 `x3`，分块器在做决定时看到的仍是按行拆开的地址，
已有的 stride 分类和 grouped autotune 计划也来自旧坐标。!51001 通过迁移 split 轴、清理受影响的计划和修复 mask 处理这个问题。
[原来的选轴入口](https://gitcode.com/Ascend/pytorch/blob/fd356da8503d22cabd89e148d660bc94df9efdf5/torch_npu/_inductor/codegen/triton.py#L1568-L1593)
[原来的布局入口](https://gitcode.com/Ascend/pytorch/blob/fd356da8503d22cabd89e148d660bc94df9efdf5/torch_npu/_inductor/codegen/triton.py#L3918-L3936)
[PR !51001 的分块迁移和 mask](npu-unified-axis-block-mismatch.md)

## !51009 的执行流程

分块选择前，编译器先从真实的输出 store 找到可作为基准的轴，再把常用的访存式换成这个轴的表达式来分析。
在 `mean + cat` 中，分块器直接看到 `x3` 的 127360 个元素。图中的 `split` 决定各 program 的分工，
`tiling` 决定一个 program 内的向量维和循环。合格的动态普通 kernel 可以在此基础上生成 grouped autotune 计划，
按运行时形状区间选用相应的分块配置。

![PR !51009 的流程图。先确认统一轴并改写分块规划使用的访存式，再从确定的活动轴选择分块，最后生成坐标和边界检查。](assets/npu-unified-axis/pr-51009-tiling-order.png)

<details>
<summary>Mermaid 源码</summary>

```mermaid
flowchart TD
    A["收集 load 和 store 索引"] --> B{"同一轴有多种拆法，且有<br/>唯一同长度的 store 轴？"}
    B -->|命中| C["确定统一轴 x3<br/>记录子坐标表达式"]
    B -->|未命中| D["以原始坐标和<br/>访存表达式规划分块"]
    C --> E["用 x3 改写规划用地址<br/>以 x3 替换子坐标候选"]
    E --> F["分析 stride 和规约布局<br/>选 split、tiling 和调优计划"]
    D --> F
    F --> G["生成 grid、签名和设备循环"]
    F --> H["生成访存下标及 mask<br/>派生坐标沿用统一轴边界"]

    classDef shared fill:#eff6ff,stroke:#4672a9,color:#183153
    classDef unified fill:#eaf8f0,stroke:#398269,color:#194239
    classDef original fill:#f4f5f7,stroke:#647285,color:#29384b
    class A,B,F,G,H shared
    class C,E unified
    class D original
```

</details>

### 代码怎么改

| 位置 | 改动 | 为什么需要 |
| --- | --- | --- |
| `triton.py:1057–1058, 1532–1539` | `unified_axes` 保存展平轴对象，`coordinate_transforms` 保存每个子坐标的 SymPy 表达式。提前保留 store 索引。 | `x3` 负责迭代，`x4 = x3 % 640` 等表达式负责生成地址和推导边界。store 提供确认统一轴的依据。 |
| `triton.py:3422–3504, 3574–3638` | 同一轴前缀下发现不同的维度拆法时，检查 store 中长度等于第一种拆法的维长乘积、又在子轴集合外的候选。只有匹配出唯一候选时才记为统一轴。 | 以现有 store 的一维迭代坐标为基准。用整除和取模描述子坐标，把它们代回规划用的地址式，再按统一轴长度简化。 |
| `triton.py:1570–1596` | `_finalize_kernel_codegen_dims()` 先执行 `_unify_codegen_axes()`，再调用 `select_split_tiling_axis()`。随后执行规约布局、no-loop 和 Welford 相关分析。 | 后续规划拿到已确认的坐标，首次选轴就可以用 `x3` 的真实长度和地址式。 |
| `split_tiling.py:50–67, 325–345` | 在活动轴列表中移除子坐标并加入统一轴，按最终索引分析 stride 和规约，选择 split、tiling，按条件构建 grouped 计划。 | metadata 通过 `sorted_axis` 给活动轴编号。分块轴、调优参数和 grid 根据这份索引使用同一组名称。 |
| `split_tiling.py:237–246, 295–307, 991–1014` | 统一轴即使存在跨行跳跃也进入向量 tiling，并保留处理剩余元素的循环。只有纯统一轴项可以将它计为 stride 1。 | 统一轴给派生下标提供向量 lane，有跨行跳跃时，启发式需要按真实的非连续访存判定。 |
| `triton.py:2683–2691, 3682–3687, 4976–4983` | 布局选择从 tiling 轴取维序，Triton 代码把变换表达式写成派生坐标赋值。`indexing()` 用这些表达式的自由符号找 mask 所属轴。 | `cat` 的写入仍按 `x4 + 3200*x5` 定址，`x4` 和 `x5` 都依赖 `x3`，所以只需要一份 `x3_mask`。归约输入继续叠加 `r2_mask`。 |

行号对应 `a2a7f93b5b`。[triton.py](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton.py)
[split_tiling.py](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/split_tiling.py)

普通 pointwise 回归能说明为什么要在选轴前算 stride。某个输入从每行 83 项中切出前 80 项，再把它展平。
用 `u` 表示展平位置，相对切片首地址的元素偏移为 `83*(u//80) + u%80`。`u=79` 对应地址 `79`，
下一个 `u=80` 对应地址 `83`，中间跳过 3 项。输出仍可以直接写 `u`。把这个输入和输出同时交给分块器，
它就能看到展平轴在输入上有跳跃，在输出上连续。block 大小和切分优先级可以据此选择。

## 和 PyTorch 2.13 CUDA 的对照

同一个图用上游 v2.13.0（`cf30153c4c1`）做 `sm_89` 的 FakeTensor 源码检查。CUDA 默认的 `max_complex_pointwise_cat_inputs`
为 `8`，五段 `cat` 默认走 pointwise 表达式，生成独立的 `mean` 和 `cat` kernel。NPU 的阈值为 `4`，
五段 `cat` 走 `ConcatKernel`，每段 copy 可单独作为融合候选。因此，对齐比较时把 CUDA 的两类 pointwise cat 阈值设为 `0`，
使它也生成分段 copy。上游 reorder 轮的共享访存得分从 `0` 升到 `254720` 字节，第二路 `mean` 和 copy 融合。
[上游 cat lowering](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/lowering.py#L2278-L2342)

上游 `SIMDScheduling` 先为融合组调用 `get_tiling_and_scores()`，选择长度 `127360` 的 `x`，然后用 `split_and_set_ranges()`
把各节点的访存映射到该 tiling。`Grid1D` 用 `ceildiv(xnumel, XBLOCK)` 决定 program 数，
`tl.program_id(0) * XBLOCK` 决定块起点。两个 store 通过同一个 `xindex < xnumel` 保护尾块。
[CUDA tiling](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3036-L3054)
[CUDA 索引映射](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/simd.py#L3150-L3168)
[CUDA 起点与 mask](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/codegen/triton.py#L329-L343)
[CUDA Grid1D](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/runtime/triton_heuristics.py#L5269-L5272)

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

!51009 对齐的是坐标确定与分块决策之间的依赖关系。CUDA 让各节点映射到融合组已选的 `x`，NPU 在后端发现唯一的
store 统一轴后把它交给分块器。NPU 继续使用自己的 split/tiling 规则、ComboKernel 成员分派和 grouped autotune。

## 影响范围和验证

| 路径 | 影响 |
| --- | --- |
| ComboKernel 成员命中展平 | 构造成员时先完成坐标及分块规划，再让 ComboKernel 读取 split 轴做分派。这里 grid、签名和调优候选都以 `X3BLOCK_1` 为准。成员在构造时设置 `allow_grouped_autotune=False`。 |
| 普通 pointwise 和普通 reduction 命中展平 | 与 ComboKernel 成员共用 `NPUIndexTritonKernel` 的选轴流程。普通 `GridNpu` 可以按最终候选分工。分块轴的长度和访问 stride 可能与原方案不同，改变启动的 program 数、向量宽度或设备循环。 |
| 动态普通 kernel 命中展平 | 满足 grouped autotune 条件时，用最终的轴、长度与 block 参数构建计划。按实际 shape 选配置时可以直接使用规划结果。 |
| 其它坐标 | 展平检查没有找到唯一候选时，以原轴和原地址参与规划。多个规约轴的连续性检查也经过这次整理，缺少可用的规约布局时按非连续处理。 |

[ComboKernel 成员构造及分派](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/torch_npu/_inductor/codegen/triton_combo_kernel.py#L54-L81)

验证使用 `a2a7f93b5b` 的 Python 改动，环境为 Ascend 950PR、PyTorch `2.13.0+cpu`、torch_npu
`2.13.0.dev20261129`、Triton `3.6.0`、CANN `9.1.0`。

- `test_combo_kernel_codegen.py` 的 19 项通过。`mean + cat` 以 `combo_kernels=True/False` 分别跑数值校验。
  开启时同时检查成员的 `X3BLOCK_1`、块内循环、load 和 store 的 `x3_mask`。关闭时该图走普通的分轴布局。
  [ComboKernel 回归](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_combo_kernel_codegen.py#L435-L476)
- `test_unified_axis_codegen.py` 的普通 pointwise、普通 reduction 两个子用例都触发展平。测试在 `select_split_axis()`
  入口检查子坐标已从候选中移除，所有统一轴已进入候选，再检查生成了 `GridNpu` 和派生坐标，且结果与 eager 逐元素一致。
  [普通 kernel 回归](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_unified_axis_codegen.py#L17-L58)
- 动态普通 pointwise 探测关闭 ComboKernel，用同类切片和 reshape 图运行 batch `17`、`23`、`79`。
  三个形状均匹配 eager，生成了基于 `y4, y5, x1` 的 grouped 计划，block 参数为 `Y4BLOCK, Y5BLOCK, X1BLOCK`。
- 15 项连续规约布局、1 项动态 sum grouped autotune、2 项 Welford 代码生成或融合回归通过。
  这轮验证覆盖数值、生成代码、以及分块和调优配置的可用性。

在 Ascend/pytorch checkout 中可分别运行原图和普通 kernel 回归。

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```
