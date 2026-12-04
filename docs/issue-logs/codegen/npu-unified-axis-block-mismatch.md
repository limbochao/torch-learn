---
title: PR !51001 修复 NPU 分块缺参和最后一块的读写边界
published: false
---

# PR !51001 修复 NPU 分块缺参和最后一块的读写边界

编译器会把一张表里的计算分给多个 NPU 任务，这里称为分块。编译这个用例时，旧代码先决定每个任务算几行，
生成读写代码时却改用整张表里的编号。
!51001 在换编号时一起更新分工，并检查每个任务读写的编号是否有效。
[Ascend/pytorch PR !51001](https://gitcode.com/Ascend/pytorch/merge_requests/51001)

## 用例

在 CPU 上运行这段代码会打印两张平均值表 `a`、`b` 和拼接结果 `joined` 的大小，以及同一个平均值在两张表里的值。
[PR !51001 的回归用例](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_combo_kernel_codegen.py#L441-L476)

```python
import torch


def fn(x, y, pad):
    aten = torch.ops.aten
    mean_x = aten.mean.dim(x, [2])  # [199, 10, 64]
    a = aten.reshape.default(mean_x, [199, 640])  # [199, 640]
    mean_y = aten.mean.dim(y, [2])  # [199, 10, 64]
    b = aten.reshape.default(mean_y, [199, 640])  # [199, 640]
    joined = aten.cat.default([pad, a, b, pad, pad], 1)  # [199, 3200]
    return a, b, joined


generator = torch.Generator().manual_seed(0)
shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
x, y, pad = (torch.randn(shape, dtype=torch.float16, generator=generator) for shape in shapes)

# 把 y 的第 2 批、第 2 张小表、第 3 列设成 1 到 10，方便观察这个平均值。
y[1, 1, :, 2] = torch.arange(1, 11, dtype=y.dtype)

a, b, joined = fn(x, y, pad)
print(tuple(a.shape), tuple(b.shape), tuple(joined.shape))  # (199, 640) (199, 640) (199, 3200)
print(b[1, 66].item(), joined[1, 1346].item())  # 5.5 5.5
```

### 从输入的一列跟到两张输出表

`x`、`y` 都有 199 批数据，每批有 10 张小表。`x` 的小表有 6 行、64 列，`y` 的小表有 10 行、64 列。
PyTorch 的下标从 0 开始。`y[1, 1, :, 2]` 取第 2 批、第 2 张小表、第 3 列的全部 10 个数。

1. **`mean.dim(y, [2])` 对每列里的 10 个数求平均。** `2` 选中 `[199, 10, 10, 64]` 里的第三个数字，也就是小表行数。
   用例设进去的 `1` 到 `10` 在 `mean_y[1, 1, 2]` 变成 `5.5`。`x` 的同一步每列用 6 个数。
2. **`reshape.default(mean_y, [199, 640])` 把同一批接成一行。** 每批有 10 张小表，每张算出 64 个平均值，接起来就是 640 列。
   第 2 张小表的第 3 个平均值放在第 `64 + 3 = 67` 列，写成代码就是 `b[1, 66]`。
3. **`cat.default([pad, a, b, pad, pad], 1)` 把五段横着拼。** `1` 选中 `[199, 640]` 的第二个数字，也就是列数。
   `b` 前面有 `pad` 和 `a` 两段，所以那一个 `5.5` 放在拼接结果第 2 行第 `640 + 640 + 67 = 1347` 列，
   写成代码就是 `joined[1, 1346]`。

求平均时用三个下标找这个数，拼接时用两个。编译器重新检查两种写法时，发现它们指向 `b` 里的同一个位置。
这轮检查叫 `reorder`。通过后，编译器把求平均和「把 `b` 放进 `joined`」编到一起，算出 `5.5` 就能写到两个位置。
[重新比较读写位置的代码](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

## 为什么会缺少 `X5BLOCK_1`

编译器原先按 `b` 的 199 行分工，用 `x5` 表示行号。后来它改用 `x3` 从表的开头给每个结果编号，一共有
`199 × 640 = 127360` 个位置。比如 `b[1, 66]` 的编号是 `1 × 640 + 66 = 706`。这样只知道 `706`，也能算回
原来的行和列，找到要读的 10 个输入数以及要写的两个位置。把多个下标合成一个编号叫**展平**。

换成新编号后，启动代码还在等 `X5BLOCK_1`，也就是每个任务分到几行。试运行用于挑选合适的分块大小，
它已经按新编号给出 `X3BLOCK_1`，也就是每个任务分到多少个平均值。旧参数没收到，平均值还没开始算，启动就报错了。
在 Ascend 950 上，`master` `4f57da690b` 打开 ComboKernel 时复现了这个错误。ComboKernel 会把多个设备计算放到一次启动里。
当时的 798 次试运行都因为同一个缺参失败。

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
RuntimeError: No compatible measured subkernel configurations
```

!51001 在展平时把原来分给 `x5` 的工作改按 `x3` 分配。启动和试运行都用 `X3BLOCK_1`，设备上的每个任务也用同一个参数
算自己的起点。图左边是出错的过程，右边是修复后的过程。

![PR !51001 的流程图。换成整体编号时同步修改分工，启动和试运行使用同一个参数，并检查块尾的读写。](assets/npu-unified-axis/pr-51001-block-mismatch.png)

<details>
<summary>Mermaid 源码</summary>

```mermaid
flowchart TD
    A["先按 b 的 199 行分工<br/>x5 表示行号"] --> B["生成读写代码时改用 x3<br/>为 b 的 127360 个位置编号"]
    B -->|修复前| C["已改用 x3 找位置<br/>分工仍按旧行号 x5"]
    B -->|PR 51001| F["把分工从 x5 改到 x3<br/>清除按行分工的调优计划"]
    C --> D["启动要每份任务的行数<br/>试运行给的是平均值个数"]
    F --> G["启动和试运行都用<br/>X3BLOCK_1<br/>指定每份任务的平均值个数"]
    D --> E["启动缺少 X5BLOCK_1<br/>读写代码也缺少边界检查"]
    G --> H["每份任务从自己的编号开始<br/>x3_mask 检查块外的读写"]

    classDef shared fill:#eff6ff,stroke:#4672a9,color:#183153
    classDef old fill:#fff4eb,stroke:#a76639,color:#522812
    classDef fixed fill:#eaf8f0,stroke:#398269,color:#194239
    class A,B shared
    class C,D,E old
    class F,G,H fixed
```

</details>

### 为什么最后一块还要检查边界

假设每个任务分到 4096 个位置，前 31 个任务一共覆盖 `31 × 4096 = 126976` 个位置。第 32 个任务只剩
`127360 − 126976 = 384` 个结果要算。编号 `127360` 已经是第 200 行的开头，可 `b` 和 `joined` 都只有 199 行。
修复后的 `x3_mask` 会检查编号是否到了当前任务或整张表的末尾。这个例子里，它会挡住从 `127360` 起的读写。

<details>
<summary>2.10 的处理方式以及编译器怎么比较位置</summary>

2.10 上，PR !50311 的 `e25b5880fe` 让 `fuse_nodes_once()` 的最后一次 `can_fuse()`
复查也带上了 `is_reorder_round`。PR !50500 的 `026bb30dd1` 撤回这处传参，
该次复查恢复使用默认的 `False`，因此可以避开这次融合。2.13 的
`torch_npu/_inductor/scheduler.py::fuse_nodes_once()` 在复查时传入了这个标志，
修复落在后续的设备代码生成。
[2.10 PR !50311](https://gitcode.com/Ascend/pytorch/pull/50311)
[2.10 PR !50500](https://gitcode.com/Ascend/pytorch/pull/50500)

`mean_y` 的结果在编译器的中间表示里是 `buf2`，形状为 `[199, 10, 64]`。
求平均后按批号 `i`、小表编号 `g`、列号 `k` 写入。`cat` 读同一块内存时按行号 `i` 和列号 `p` 读取。
上面的 `5.5` 对应 `i=1, g=1, k=2`，合成列号是 `p=66`，最终都访问距离 `buf2` 开头 706 个元素的位置。

| IR 节点 | 对 `buf2` 的访问 | 物理偏移 |
| --- | --- | --- |
| `op2`，归约结果 | 写 `[199, 10, 64]` | `640*i + 64*g + k` |
| `op5`，cat 的其中一段 | 读 `[199, 640]` | `640*i + p` |

`MemoryDep` 记录 buffer 名、访存表达式和每个变量的取值范围。
常规融合轮直接匹配依赖，`op1_op2` 和 `op5` 的表达式和变量范围不同，日志记录 `no shared data`。
reorder 轮把 `is_reorder_round=True` 传到最终的 `can_fuse()` 复查，允许重新计算共享访存得分。
[`can_fuse()` 中的共享访存评分](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7589-L7605)

`_try_reorder_loops_for_candidates()` 先找共同 buffer，按 stride 排序并合并连续维，筛出等价访问的候选。
这对依赖分别有 3 个和 2 个变量，随后对两者调用 `normalize()`，按原有循环顺序合并连续维。
对写侧，`64 = 1 × 64`，所以 `g` 和 `k` 可以合成 `p = 64*g + k`，范围为 `[0, 640)`。
对读侧和合并后的写侧，行 stride `640 = 1 × 640`，再把行和列合并成长度 `127360` 的一维。
用 PyTorch 2.13 的 `MemoryDep.normalize()` 直接计算，两边均得到 `MemoryDep('buf2', c0, {c0: 127360})`。
这个分支用等价的依赖参与比较，保留原节点的循环。归约的求和维仍由归约计算单独迭代。
[`_try_reorder_loops_for_candidates()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)
[`MemoryDep.normalize()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/dependencies.py#L167-L179)
[`can_merge_dims()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/sizevars.py#L463-L493)

等价访问计入 `127360 × 2 = 254720` 字节的共享数据。纵向融合检查也会用合并后的依赖核对读写，
并检查依赖环和后端迭代范围。NPU 的 ComboKernel 开关两侧都记录了 `fusing op1_op2 with op5`。
融合后，同一个 program 计算均值，并把同一个值写进均值输出和 `cat` 的对应切片。
[`fusable_read_and_write()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7825-L7859)

</details>

<details>
<summary>旧代码怎样分配任务和生成读写地址</summary>

`NPUCombinedScheduling.codegen_combo_kernel()` 为 ComboKernel 成员把迭代组转为
乘积。出错成员的输出据此选用长度 `127360 = 199 * 640` 的展平轴 `x3`。
`NPUIndexTritonKernel._apply_guarded_expansions()` 发现同一维有两套展开方式，
并且有一个直接使用 `x3` 的归约结果 store，便以它为基准重建访问地址。
设备上用 `x3 // 64` 和 `x3 % 64` 得到输入的 `x1`、`x0`，用 `x3 // 640`
和 `x3 % 640` 得到 `cat` 的行 `x5`、列 `x4`。
`cat` 共五段，每行 `3200` 项，所以切片内的写回偏移是 `x4 + 3200*x5`。

| 状态 | 工作分块轴 `split_axis` | 活动轴 `sorted_axis` |
| --- | --- | --- |
| 展平前 | `x5`（199，行数） | `x5, x3, x1, x4, x0, r2` |
| 展平后，修复前 | `x5`（旧索引仍为 0） | `x3, r2` |
| 展平后，修复后 | `x3`（127360，元素数） | `x3, r2` |

`create_inductor_meta()` 把分块轴序号和活动轴名称分别写入 metadata。
展平后 `split_axis=[0]`、`axis_names=['x3', 'r2']`，autotune
的 `_block_keys()` 按序号取出 `X3BLOCK`，拼上成员编号后得到 `X3BLOCK_1`。
ComboKernel 的 `get_block_args()`
和设备侧分发逻辑仍读到旧 `split_axis`，生成的签名和 grid 需要 `X5BLOCK_1`。
例如预跑候选 `c0` 的配置带有 `X3BLOCK_1=3984`，传给 launcher 的
`runtime_blocks` 只有第一个成员的 `(256,)`。
下面是同一个 wrapper 中的设备代码节选。

```python
num_blocks_1 = num_blocks_0 + tl.cdiv(199, X5BLOCK_1)
# ...
pid_offset_x5 = local_pid
base_x3= tl.arange(0, X3BLOCK_SUB_1)
loops_x3 = (x3_numel + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
# ...
tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask, other=0.0).to(tl.float32)
# ...
tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, None)
```

这里 `pid_offset_x5` 没有参与 `x3` 的计算，`loops_x3` 对每个 program
都覆盖整个输出轴。索引使用重建出来的子轴，旧的子轴 mask 被 `filter_masks()`
丢弃，输入 load 只检查规约维，写入 `cat` 的 store 没有 mask。
给 launcher 补一个同名实参仍会让 program 重复处理全量元素，
尾块的无效位置也可能越界读写。

</details>

## 普通 kernel 的影响

普通 kernel 在别的用例里也可能把几种下标合成一个编号，导致分块参数还引用旧的下标。

在同一 Ascend 950PR 和 PyTorch 2.13 环境下，`master` `6ef85dc4bf` 的两张独立小图
均用 `combo_kernels=False` 和默认 tiling 自然触发。输入是连续 FP16 Tensor，
形状为 `[4, 5, 126, 83]` 和 `[4, 7, 105, 99]`。切片后做 reshape 和加法生成普通
pointwise kernel，沿第 0 维再求和则生成普通 reduction kernel。

```python
def add(a, b):
    a = a[:, :3, :, :80].reshape(12, 10080)
    b = b[:, :3, :, :96].reshape(12, 10080)
    return a + b


def add_and_sum(a, b):
    return add(a, b).sum(0)
```

输出的 `10080` 个位置在两路输入里分别按 `126 × 80` 和 `105 × 96` 解释。
普通 `NPUIndexTritonKernel` 也会合并这两套坐标，让连续输出的这一维只保留一个轴。
修复前，生成的签名仍带 `X6BLOCK`。`GridExprNpu.from_meta_and_set_numel()`
按 `runtime_block_arg_names` 查找活动轴，在设备 kernel 启动前就因找不到已移除的 `x6` 报错。

```text
RuntimeError: runtime block grid path could not resolve runtime block axis x6
```

| 普通 kernel | `master` 的活动轴 | `master` 的分块参数 | 修复后的分块参数和结果 |
| --- | --- | --- | --- |
| 切片、reshape、加法 | `y4, y5, x1` | `Y4BLOCK, Y5BLOCK, X6BLOCK` | `Y4BLOCK, Y5BLOCK, X1BLOCK`，与 eager 逐元素一致 |
| 再沿第 0 维求和 | `x0, r4, r5` | `X6BLOCK` | `X0BLOCK`，与 eager 逐元素一致 |

前一个 kernel 用 `tl.program_id(2) * X1BLOCK` 计算块起点，后一个使用
`tl.program_id(0) * X0BLOCK`。两者的输入 load 都带展平轴的边界 mask。
原始 `mean + cat` 图关闭自动 ComboKernel 后，保留了 `z0, y1, x2, r3` 四个下标。
普通 kernel 仍按 `Z0BLOCK` 分行，所以这张图在修复前也能跑通。

## 分块轴迁移和 mask 修复

PR 基于 Ascend/pytorch `master` `2e2122114e`。`fix/inductor-combo-unified-axis` 上，
`d9e9b5fab2` 包含生产改动和 `mean + cat` 回归，`13472e4cec` 增加普通 kernel 回归。
生产改动集中在 `torch_npu/_inductor/codegen/triton.py`。

1. `_apply_guarded_expansions()` 用展平轴接替被移除的 split 轴，同时清除旧轴的
   split 标志，按顺序去重并重排 `split_order`、`tiling_order`。
   签名、grid、autotune 和设备循环从同一组活动轴推导。
   如果之前已经生成了按旧轴构建的 grouped autotune 计划，则丢弃该计划，
   让该 kernel 使用常规选块流程。
2. `indexing()` 为由展平轴重建的子坐标使用展平轴的 mask。
   例如 `x4` 和 `x5` 一起用于计算 `cat` 的写回地址，边界由 `x3_mask` 检查一次。
   物理读写地址继续使用各自的行距，规约维的 mask 仍按原条件生成。

修复后的生成代码同时体现了按 program 划分工作、按当前块限制循环、按块尾和总长度
保护读写。这个改动位置使两个入口复用同一套分块规则，也保留了当前用例的纵向融合。

```python
num_blocks_1 = num_blocks_0 + tl.cdiv(127360, X3BLOCK_1)
# ...
x3_offset = pid_offset_x3 * X3BLOCK_1
loops_x3 = (X3BLOCK_1 + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
# ...
x3_mask = x3 < min(X3BLOCK_1+x3_offset, x3_numel)
# ...
tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask & x3_mask, other=0.0).to(tl.float32)
# ...
tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, x3_mask)
```

### 触发条件和影响范围

| 命中的条件 | 影响 |
| --- | --- |
| 现有展平检查通过，并移除了已选的 split 轴 | 把旧轴换成展平轴。多个旧轴映射到同一根展平轴时，grid 只按这根轴分一次。轴长度可能从行数变为元素数。 |
| 访存引用展平后派生的坐标 | load 和 store 继承展平轴的 mask。即使旧 split 轴碰巧有效，这些地址也需要正确的尾块保护。 |
| 展平时已有动态 grouped autotune 计划 | 清掉按旧轴建立的计划，该 kernel 用常规 autotune 根据新参数选块。 |

这三处都在普通和 ComboKernel 成员共用的 `NPUIndexTritonKernel` 内。它们在
`_apply_guarded_expansions()` 命中时处理轴变换，`indexing()` 用登记的映射取 mask。

### 生产代码逐行解释

下表使用 PR 提交 `13472e4cec` 中 `torch_npu/_inductor/codegen/triton.py` 的行号。
`split_axis` 决定相邻 program 如何分工，`tiling_axis` 决定一个 program 内的数据维度和循环，
`sorted_axis` 是 metadata 用来编号的活动轴。`x4`、`x5` 在展平后用于还原列和行，
它们对应的实际工作区间由 `x3` 持有。
[triton.py 源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py)

| 行号 | 改动 | 含义 |
| --- | --- | --- |
| 1057 | `self.unified_axis_by_sub_axis = {}` | 给每个 kernel 建立“子坐标名 → 展平轴对象”的映射，供 split 和 mask 使用同一份关系。 |
| 3853 | `self.unified_axis_by_sub_axis.clear()` | 每次应用展平前清除上次分析的映射，随后只记录本次确认的展开组。 |
| 3863 | `update(dict.fromkeys(dims_to_remove, unified_axis))` | 为这一组里所有移出活动列表的子轴登记同一个展平轴。例如 `x4` 和 `x5` 都登记为 `x3`。 |
| 3871 | 分块一致性注释 | 说明 launch grid 和设备循环必须从同一组活动轴推导。 |
| 3872 | `split_axes = {}` | 用保序字典收集最终分块轴，按轴名去重。多个旧 split 轴可以合并到一个展平轴。 |
| 3873 | `for axis in self.split_axis:` | 按原分块列表的顺序逐根处理。这个顺序用于分配 grid 的维度。 |
| 3874 | `unified_axis = self.unified_axis_by_sub_axis.get(axis.name)` | 查这根旧分块轴是否已经变成展平轴的子坐标。 |
| 3875 | `if unified_axis is not None:` | 命中映射时执行分块轴迁移。 |
| 3876 | `axis.is_split_axis = False` | 撤销旧子轴作为分块轴的标记，使设备代码按派生坐标使用它。 |
| 3877 | `axis.split_order = None` | 清掉旧轴占用的 grid 维度序号。 |
| 3878 | `axis = unified_axis` | 让后续收集的是展平轴，例如收集 `x3` 以便分发代码和签名取到 `X3BLOCK_1`。 |
| 3879 | `split_axes[axis.name] = axis` | 记录当前活动轴。第二根旧轴映射到同一个名称时更新同一项，grid 只为该轴分块一次。 |
| 3880 | `self.split_axis = list(split_axes.values())` | 把最终列表交给生成分块参数、grid 和设备循环的代码。 |
| 3881 | `for i, axis in enumerate(self.split_axis):` | 从零为最终的 split 轴重新编号。 |
| 3882 | `axis.is_split_axis = True` | 标记每根最终 split 轴。代码生成据此为展平轴加上每个 program 的块起点。 |
| 3883 | `axis.split_order = i` | 保存连续的 split 序号，使普通 kernel 能按顺序选择 `tl.program_id()` 的维度。 |
| 3884 | `for i, axis in enumerate(self.tiling_axis):` | 子轴移除后块内轴也要重新遍历。 |
| 3885 | `axis.tiling_order = i` | 重新保存块内轴序号，块内形状和索引广播可以按最终列表推导。 |
| 3887 | grouped autotune 注释 | 点明旧计划引用了变换前的轴和分块参数。 |
| 3888 | `self.grouped_autotune_meta = None` | 使按旧轴生成的尺寸分组计划失效，metadata 改从最终轴生成常规 autotune 所需的信息。 |
| 5248 | 把 `expand_shape = None if copy_shape else tuple(self.dense_size_list())` 移到收集 mask 前 | `dense_size_list()` 可能按需完成坐标展平。先计算形状，首次收集 mask 时就能读到已经登记的子轴关系。传入 `copy_shape` 时由调用方提供形状。 |
| 5264 | 派生坐标边界注释 | 说明子坐标的有效范围由它们的共同来源决定。 |
| 5265 | `axis = self.unified_axis_by_sub_axis.get(var.name)` | 生成每个 load 或 store 时，根据地址表达式中的变量查它所属的展平轴。 |
| 5266 | `mask_vars.add(f"{axis.name if axis is not None else var.name}_mask")` | 查到映射就使用展平轴的 mask，其他轴使用自己的 mask。地址同时包含 `x4` 和 `x5` 时，两次都添加 `x3_mask`，集合只保留一份。 |

这里的两处查询服务于同一个索引变换。对于 `cat` 的地址 `x4 + 3200*x5`，
`x4 = x3 % 640`、`x5 = x3 // 640` 负责定位元素，`x3_mask` 检查该元素属于当前分块，且位于有效输出范围内。

### 回归测试逐行解释

`test/_inductor/test_combo_kernel_codegen.py` 中的回归使用原图验证 fusion 和分块。
[ComboKernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_combo_kernel_codegen.py#L434-L476)

| 行号 | 含义 |
| --- | --- |
| 434–439 | 给 CI 目标版本标注上限 `2.13`，在 Ascend 950 执行此例，并引入捕获实际生成 kernel 源码的工具。 |
| 441–445 | 对两路输入沿第 2 维取均值，再 reshape 到 `[199, 640]`。分别返回两个均值和五段拼接，保留均值既直接返回又被 `cat` 消费的依赖。 |
| 447–450 | 固定随机种子和输入形状，生成 NPU FP16 输入并计算 eager 参考。 |
| 451–453 | 在开启和关闭 ComboKernel 的两个子用例里用相同的输入编译。 |
| 454 | 开启 ComboKernel 的逐成员分块，使每个成员独立获取块大小。 |
| 455 | 开启 `max_autotune`，覆盖原先暴露缺参的 autotune 预跑。 |
| 456–458 | 使用 Python wrapper、单编译线程、禁用缓存，分别生成本次开关对应的 kernel。 |
| 460–463 | 编译完整静态图，抓取源码并同步设备。检查返回的两个均值和拼接结果都与 eager 一致。 |
| 465–471 | 在 ComboKernel 开启的子用例中，通过坐标变换注释找出目标 kernel，检查只有一个 kernel 命中。 |
| 472 | 检查每个 program 用 `X3BLOCK_1` 计算 `x3` 起点。 |
| 473 | 检查块内循环以当前 `X3BLOCK_1` 的长度为上限。 |
| 474 | 检查 mask 同时使用当前块末端和输出总长度。 |
| 475 | 检查包含 `640*x1` 的输入 load 使用 `x3_mask`。 |
| 476 | 检查包含 `3200*x5` 的 `cat` store 也使用 `x3_mask`。 |

`test/_inductor/test_unified_axis_codegen.py` 使用两个小图直接覆盖普通 kernel 的展平。
[普通 kernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_unified_axis_codegen.py)

| 行号 | 含义 |
| --- | --- |
| 1–9 | 引入 unittest、NPU 注册、Inductor 配置、源码捕获工具和 CI 版本标记。 |
| 12–15 | 在 Ascend 950 可用时，运行标注了 CI 版本上限 `2.13` 的测试。 |
| 16–18 | 两路输入每行的原始跨度分别为 `83` 和 `99`，切片分别取 `80` 和 `96` 列。reshape 后每行都为 `10080` 个元素，再逐元素相加。 |
| 20–21 | 沿第 0 维再求和，覆盖普通归约 kernel。 |
| 23–25 | 用固定种子构造可精确比较的整数值，转为 NPU FP16。 |
| 26–29 | 两个图分别作为子用例，关闭 ComboKernel 和缓存，使用单线程编译及默认 tiling。 |
| 30–34 | 执行 eager 和静态编译结果，抓取生成的 kernel 并同步，按零容差逐元素比较。 |
| 35–39 | 检查生成代码同时包含普通 `GridNpu` 和坐标变换标记，确认测试实际触发展平路径。 |
| 42–43 | 支持将该文件作为脚本用 `unittest.main()` 直接运行。 |

## 复现和验证

验证日期为 2026-12-04，设备为 Ascend 950PR，PyTorch `2.13.0+cpu`，
torch_npu `2.13.0.dev20261129`，Triton `3.6.0`，CANN `9.1.0`。
以同一套 wheel 运行时分别加载基线与修复提交的 `torch_npu._inductor` Python 源码。

下面是 NPU 验证时使用的脚本。它按测试的随机种子生成输入，前面 CPU 示例里指定的 `5.5` 只用于对照位置。
原输入均为连续 FP16 Tensor。`x` 的 stride 为 `(3840, 384, 64, 1)`，
`y` 为 `(6400, 640, 64, 1)`，`pad` 为 `(640, 1)`。
用单独的进程比较开关，避免重新使用已编译代码。
将以下脚本保存为 `repro.py`，分别运行 `python repro.py on` 和 `python repro.py off`。
加上 `TORCH_COMPILE_DEBUG=1 TORCH_LOGS=output_code,fusion` 可保留对应的 IR、DSL 和融合日志。

```python
import sys

import torch
import torch_npu
from torch._inductor import config


def fn(x, y, pad):
    aten = torch.ops.aten
    a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
    b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
    return a, b, aten.cat.default([pad, a, b, pad, pad], 1)


generator = torch.Generator().manual_seed(0)
shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
inputs = tuple(torch.randn(shape, dtype=torch.float16, generator=generator).npu() for shape in shapes)
expected = fn(*inputs)
with config.patch(
    combo_kernels=sys.argv[1] == "on",
    combo_kernel_per_subkernel_blocks=True,
    max_autotune=True,
    cpp_wrapper=False,
    compile_threads=1,
    force_disable_caches=True,
):
    actual = torch.compile(fn, fullgraph=True, dynamic=False)(*inputs)
torch.npu.synchronize()
torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
print("PASS: all three outputs match eager")
```

| 场景 | `master` `4f57da690b` | 修复后 |
| --- | --- | --- |
| 原图，自动 ComboKernel 开 | autotune 缺 `X5BLOCK_1` | 3 个输出通过，DSL 用 `X3BLOCK_1` |
| 原图，自动 ComboKernel 关 | 3 个输出通过，归约用 `Z0BLOCK` | 3 个输出通过 |

回归用例为 `test/_inductor/test_combo_kernel_codegen.py::TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis`。
它覆盖开关两条执行路径，检查 3 个输出，并核对展平后生成的分块和读写 mask。
在 Ascend/pytorch checkout 中可用下面的命令运行。

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
```

普通 kernel 回归位于 `test/_inductor/test_unified_axis_codegen.py`。
同一个测试在 `master` `6ef85dc4bf` 上的两个子用例均因 `x6` 无法解析而失败。
把 `5cad388aaa` 的生产代码改动应用到这版 `master` 后均通过，且生成代码仍使用普通 `GridNpu` 和展平路径。

```bash
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```

在 PR 提交 `13472e4cec` 上用同一 Ascend 950PR 环境复跑上述两项回归，均通过。

移到最新 `master` 前，生产改动相同的提交 `5cad388aaa` 还通过了 47 项已有测试，包括 17 项 ComboKernel 代码生成及相邻设备用例、
6 项 Combo 分块、2 项索引位宽、7 项动态 `cat` mask，以及 15 项连续规约布局测试。
本地 `py_compile` 和 `git diff --check` 通过。

展平提前到分块选择之前的实现与 CUDA 对照见 [PR !51009 的选轴流程](npu-unified-axis-tiling-order.md)。
