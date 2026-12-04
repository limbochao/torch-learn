---
title: PR !51009 先给结果统一编号，再给 NPU 分工
published: false
---

# PR !51009 先给结果统一编号，再给 NPU 分工

这个用例要算出两张平均值表，再把它们与另一张表横着拼起来。!51009 改的是 NPU 开始计算前，
编译器怎样把这些工作分给多个任务。
[Ascend/pytorch PR !51009](https://gitcode.com/Ascend/pytorch/merge_requests/51009)

## 为什么要调整顺序

### 用例

下面是回归用例里的计算。直接在 CPU 上运行，可以看到三张输出表的大小，以及同一个平均值在两张表里的位置。
[PR !51009 的原始回归用例](https://gitcode.com/Ascend/pytorch/blob/a2a7f93b5b48f3a7119ed0997d18a53eb0519f8e/test/_inductor/test_combo_kernel_codegen.py#L435-L476)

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

### 先算两张平均值表，再横着拼

`x` 和 `y` 都是 199 批数据，每批有 10 张小表。`x` 的每张小表有 6 行、64 列，`y` 的有 10 行、64 列。
在 `y[1, 1, :, 2]` 里，下标从 0 开始，开头两个 `1` 指第 2 批、第 2 张小表，末尾的 `2` 指第 3 列。
中间的 `:` 取这一列的全部 10 行。用例把它们设成 `1` 到 `10`，方便在结果里跟着这个平均值看。

1. **`mean.dim(y, [2])` 按列求平均。** 编号从 0 开始，参数 `2` 选中 `[199, 10, 10, 64]` 的第三个数字，
   也就是每张小表的行数。把每列的 10 个数算成 1 个平均值，所以每张小表剩 64 个数。
   刚才放进去的 `1` 到 `10` 在 `mean_y[1, 1, 2]` 变成 `5.5`。`x` 的同一步每列用 6 个数。
2. **`reshape.default(mean_y, [199, 640])` 把一批的数据接成一行。** 同一批有 10 组，每组 64 个平均值，
   接起来就是 `10 × 64 = 640` 列。这个操作只改变怎么看这些数。由 `x`、`y` 算出来的表分别叫 `a` 和 `b`。
3. **`cat.default([pad, a, b, pad, pad], 1)` 把五段横着拼。** 参数 `1` 选中 `[199, 640]` 的第二个数字，也就是列数。
   取 `pad`、`a`、`b`、`pad`、`pad` 的第 1 行从左到右接起来，再照这个顺序拼其余各行。
   `joined` 仍有 199 行，每行变成 `5 × 640 = 3200` 列。最后同时返回 `a`、`b` 和 `joined`。

### 为什么算完一个数就能写进两张表

| 代码里的位置 | `5.5` 在哪里 |
| --- | --- |
| `mean_y[1, 1, 2]` | 第 2 批、第 2 张小表的第 3 列算出的平均值 |
| `b[1, 66]` | 第 2 行第 `64 + 3 = 67` 列。这一行先放了第 1 张小表的 64 个平均值。 |
| `joined[1, 1346]` | 第 2 行第 `640 + 640 + 67 = 1347` 列。`b` 前面还有 `pad` 和 `a` 两段。 |

求平均这一步用 `mean_y[1, 1, 2]` 来描述位置，拼接步骤则从 `b[1, 66]` 取数。
编译器第一次直接比较这两种写法，没看出它们指向同一个数。后来它把两边都换算成从 `b` 开头要数过多少个位置，
就能确认拼接要读的数正是求平均写出的数。这次重新比较就是文档里说的 `reorder` 融合轮。
编译器把求平均和「把 `b` 放进 `joined`」合进同一段 NPU 代码。它算出 `5.5` 后，直接写到 `b[1, 66]` 和 `joined[1, 1346]`。
[编译器比较两种位置写法的代码](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

### 先分工再改编号，为什么会出错

给 `b` 里的数编号时，可以从第一行左边开始，按 `0、1、2……` 一直数到 `127359`。
刚才的 `5.5` 在 `b` 的第 2 行第 67 列，所以编号是 `1 × 640 + 66 = 706`。
知道这个编号，就能算回行和列，找到要写进 `b` 和大表的位置。
用这一个编号表示整张表，叫作**展平**。

旧代码先按 `b` 的 199 行给 NPU 分工，生成读写代码时才改用整张表的编号。启动程序还在等「每个任务处理多少行」，
试运行传入的是「每个任务处理多少个平均值」。日志里的 `X5BLOCK_1` 就是缺少的「多少行」参数。

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
```

!51009 把展平提前，让编译器先知道实际要按什么编号遍历结果，再决定一个任务负责几个数、从哪个位置开始。
按行分工时，任务从行首开始。按编号分工时，任务也可以从一行中间开始。提前定好编号，编译器就能根据实际的读写位置来选每份任务的大小。

<details>
<summary>在 NPU 上运行同一个用例</summary>

在 Ascend 950 的 PyTorch 2.13 环境，把这段接在上面的用例后面。编译的还是 `fn`，这里打开了原来触发报错的 ComboKernel 设置。

```python
import torch_npu
from torch._inductor import config


inputs = tuple(tensor.npu() for tensor in (x, y, pad))
expected = fn(*inputs)
with config.patch(
    combo_kernels=True,
    combo_kernel_per_subkernel_blocks=True,
    max_autotune=True,
    cpp_wrapper=False,
    compile_threads=1,
    force_disable_caches=True,
):
    actual = torch.compile(fn, fullgraph=True, dynamic=False)(*inputs)
torch.npu.synchronize()
torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
```

</details>

<details>
<summary>对应的代码、参数和地址</summary>

!51009 基于 `master` 的 `fd356da850` 独立实现，提交为 `a2a7f93b5b`。
旧代码中 `SplitTiling` 先选择长度为 `199` 的行号 `x5`。`select_golden_varlist()` 随后发现可以用长度为 `127360`
的 `x3` 表示所有输出位置。启动代码和 kernel 签名还在用 `X5BLOCK_1`，autotune 试运行传的是 `X3BLOCK_1`。
!51001 在这一步把已选分块轴迁到 `x3`，并更新读写边界检查。!51009 在首次分块前就把 `x3` 交给分块器，
让它按最终的地址选择从哪里切开数据、每次处理多少，并据此生成调优计划。
[原来的选轴入口](https://gitcode.com/Ascend/pytorch/blob/fd356da8503d22cabd89e148d660bc94df9efdf5/torch_npu/_inductor/codegen/triton.py#L1568-L1593)
[原来在布局分析中执行展平的位置](https://gitcode.com/Ascend/pytorch/blob/fd356da8503d22cabd89e148d660bc94df9efdf5/torch_npu/_inductor/codegen/triton.py#L3918-L3936)
[PR !51001 的分块迁移和边界检查](npu-unified-axis-block-mismatch.md)

表里的 `x3` 就是从 0 开始的输出编号，`r2` 从 `0` 到 `9`，用于读出要平均的 10 个输入数。

| 操作 | 如何从 `x3` 找到读写位置 |
| --- | --- |
| 读第二份输入里要平均的数 | `x0 = x3 % 64`，`x1 = x3 // 64`，偏移 `x0 + 64*r2 + 640*x1` |
| 写平均值到 `b` | 连续写入，偏移 `x3` |
| 把同一个平均值写到大表 | `x4 = x3 % 640` 是列号，`x5 = x3 // 640` 是行号。从大表中 `b` 这一段的开头算，偏移 `x4 + 3200*x5`。 |

</details>

## !51009 的执行流程

这张图从编译器检查读写位置开始。它确认 `x3` 能表示 `b` 的所有结果位置后，先记下如何从 `x3` 还原输入下标和拼接位置，
再用这些实际地址决定每份任务负责多少个平均值。每个任务内部还会分批计算；代码中的 `split` 和 `tiling` 分别负责这两层分工。
有些程序的数据大小在运行时才知道，满足条件时还会为不同的大小准备分工方案，代码中称为 `grouped autotune`。

![PR !51009 的流程图。先确定结果编号和实际读写位置，再给 NPU 分工，最后生成启动参数和边界检查。](assets/npu-unified-axis/pr-51009-tiling-order.png)

<details>
<summary>Mermaid 源码</summary>

```mermaid
flowchart TD
    A["收集输入读取的位置<br/>以及结果写出的位置"] --> B{"同一组位置有不同下标，<br/>且写出结果的代码里<br/>能找到唯一的编号方式？"}
    B -->|满足条件| C["x3 为 b 的所有结果编号<br/>共有 127360 个位置<br/>记下如何还原原来的下标"]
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
