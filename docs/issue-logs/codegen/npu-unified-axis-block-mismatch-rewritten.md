---
title: PR !51001：展平轴替换后，分块参数和 mask 如何保持一致
published: false
---

# PR !51001：展平轴替换后，分块参数和 mask 如何保持一致

这篇文档从故障现场出发。调度器已经成功把 `mean` 和 `cat` 融合，并把两处对 `b` 的访问统一成一条长度 `127360` 的展平轴 `x3`；这条轴描述 `b` 以及 `joined` 中 `b` 对应切片的同一批位置。NPU 后端也根据 `x3` 重写了读写地址。但分块轴、metadata、autotune 计划、grid 和设备循环没有一起更新。最终，launcher 仍在等 `X5BLOCK_1`，autotune 提供的却是 `X3BLOCK_1`。

`!51001` 的修复不是补一个同名参数，而是让整套分块状态迁移到同一个 `x3` 坐标系，并让由 `x3` 派生的读写使用正确的边界 mask。

**系列边界**：本文聚焦“展平已经发生后，分块状态怎样错位、怎样同步”的故障解剖和直接修复；为什么要把坐标统一提前到分块之前，见 [PR !51009 重写版](npu-unified-axis-tiling-order-rewritten.md)。两篇共用同一个回归图，但回答的问题不同。

本文回答四个问题：

1. 为什么表面上是“缺参”，实际却是分块轴错位？
2. 只补参数为什么仍会重复计算或越界读写？
3. `!51001` 怎样同步签名、grid、循环、调优计划和 mask，验证覆盖了什么？
4. 这组修改为什么是合理的，而不是为了让 launcher 通过而做的临时补丁？

**读者**：需要复现或修复 Inductor/NPU 分块、mask、autotune 问题的工程师。

**结论先行**

| 问题 | 结论 |
| --- | --- |
| 表层报错 | `launcher() missing 1 required positional argument: 'X5BLOCK_1'`，随后是 `No compatible measured subkernel configurations`。 |
| 根因 | 展平后地址改用 `x3`，但 `self.split_axis` 仍指向旧行轴 `x5`；签名、grid、设备起点和 mask 因此各用一套坐标。 |
| 为什么危险 | 即使补上传参，旧 grid 仍按 199 行划分，`x3` 循环却覆盖该成员的 `127360` 个位置；program 会重复处理全量输出，尾块 store 可能越界。 |
| 修复核心 | 迁移 split 轴到统一轴，重排 tiling 顺序，清掉旧轴标记和过期 grouped autotune 计划，按统一轴重新生成签名、grid 和循环，并让派生坐标继承 `x3_mask`。 |
| 影响范围 | 同一套 `NPUIndexTritonKernel` 同时服务 ComboKernel 成员和普通 pointwise/reduction；当所选 split 轴在展平中被移除时，普通 `GridNpu` 也会出现旧轴参数无法解析的问题。 |
| 验证 | ComboKernel 路径直接检查输出、`X3BLOCK_1` 和 `x3_mask`；普通 kernel 路径检查输出、`GridNpu` 和派生坐标；相关 47 项已有测试通过。 |

下文 `X3BLOCK_1` 末尾的 `_1` 是 ComboKernel 成员编号。

## 1. 用例：融合后的一个值，写向两个位置

回归图对两路输入按列求平均，再把结果拼进五段 `cat`：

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

`y[1, 1, :, 2]` 是第 2 批、第 2 张小表、第 3 列的 10 个数，平均值是 `5.5`。它在 `b` 中是 `b[1, 66]`，在拼接结果中是 `joined[1, 1346]`。`b` 里的偏移也可以写成 `1 × 640 + 66 = 706`。

在 Inductor 的中间表示中，`mean_y` 对应 `buf2`，形状为 `[199, 10, 64]`。融合前后，两处访问的表达式并不相同：

| IR 节点 | 对 `buf2` 的访问 | 物理偏移 |
| --- | --- | --- |
| `op2`，归约结果 | 写 `[199, 10, 64]` | `640*i + 64*g + k` |
| `op5`，`cat` 的其中一段 | 读 `[199, 640]` | `640*i + p` |

`op2` 是 mean 结果写入，`op5` 是 `cat` 中 `b` 段的拷贝。

其中 `i` 是批号，`g` 是小表编号，`k` 是列号，`p` 是拼接后一行里的列号。`5.5` 对应 `i=1, g=1, k=2`，合成列号是 `p=66`，两边都访问距离 `buf2` 开头 706 个元素的位置。

常规融合轮直接匹配依赖时，`op1_op2` 和 `op5` 的表达式与变量范围不同，日志记录 `no shared data`。`reorder` 轮把 `is_reorder_round=True` 传到最终的 `can_fuse()` 复查，允许重新计算共享访存得分。

`_try_reorder_loops_for_candidates()` 先找共同 buffer，按 stride 排序并合并连续维，再筛出等价访问的候选：

1. 写侧 `64 = 1 × 64`，把 `g` 和 `k` 合成 `p = 64*g + k`，范围为 `[0, 640)`。
2. 读侧和合并后的写侧都有行 stride `640 = 1 × 640`，再把行和列合并成长度 `127360` 的一维。
3. 两边最终都得到 `MemoryDep('buf2', c0, {c0: 127360})`，这里 `c0` 是 normalize 后的统一索引变量。等价访问计入 `127360 × 2 = 254720` 字节的共享数据（FP16 每元素 2 字节）。

融合后，同一个 program 计算均值，并把同一个值写进均值输出和 `cat` 的对应切片。NPU 的 ComboKernel 开关两侧都记录了 `fusing op1_op2 with op5`。

[调度器重新比较读写位置](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

[`MemoryDep.normalize()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/dependencies.py#L167-L179)

[`can_merge_dims()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/sizevars.py#L463-L493)

[共享访存评分](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7589-L7605)

[`fusable_read_and_write()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7825-L7859)

## 2. 这段代码在 codegen 的什么位置

一句话定位：`_apply_guarded_expansions()` 位于 NPU codegen 的 **kernel 轴规划阶段**，不是 Scheduler 的融合判定，也不是最后把 Triton 语句拼成源码的发射阶段。它在 `NPUIndexTritonKernel` 构造期间运行，负责把“地址已经按统一轴重写”这个事实提交到 kernel 的轴状态；在这条路径上，提交完成后 metadata、函数签名、grid 和设备源码才开始读取这组状态。

把整条链路摊开后，位置关系如下：

| 阶段 | 入口 | 产物 | 与本次问题的关系 |
| --- | --- | --- | --- |
| 1 | Scheduler | `FusedSchedulerNode` / ComboKernel node | `mean` 和 `cat` 已经融合；本文不重新判断是否应该融合 |
| 2 | NPU 后端入口 | `NPUCombinedScheduling.codegen_node()` / `codegen_combo_kernel()` | 把融合节点交给 NPU scheduling |
| 3 | node schedule 与初始 tiling | `generate_node_schedule()`、`select_tiling()`、`create_kernel_choices()`；Combo 走 `NPUComboKernel.create_triton_kernel()` | 生成读写顺序和初始 tiling，但 NPU 的最终 split/tiling 轴还未确定 |
| 4 | **kernel 构造与轴规划** | `NPUIndexTritonKernel.__init__()` → `decide_codegen_dims_in_kernel()` → `_finalize_kernel_codegen_dims()` → `SplitTiling.select_split_tiling_axis()` → `select_golden_varlist()` → `_apply_guarded_expansions()` | **本次故障和 `!51001` 修复都在这里**：地址已切到 `x3`，但 split 轴可能仍停留在 `x5` |
| 5 | 产物固定 | `create_inductor_meta()`、`NPUComboKernel.get_block_args()`、`SIMDDispatch._calculate_split_blocks()`、`codegen_body()` / `indexing()` | 把轴状态写入 metadata、签名、grid、循环和 mask；这里只消费，不再选轴 |
| 6 | 运行前 | autotune / launcher | 参数名不一致在这里报错，但错位在第 4 步已经形成 |

需要特别区分两个“tiling”入口：`NPUTritonScheduling.select_tiling()` 在 kernel 构造前运行，提供的是初始 tiling 字典；NPU 最终的 `split_axis` / `tiling_axis` 是在 `NPUIndexTritonKernel` 构造函数末尾的 `_finalize_kernel_codegen_dims()` 中选出的。`!51001` 修的是后者，而不是 scheduler 或初始 tiling。

```mermaid
flowchart TB
    S["Scheduler：融合已完成"] --> A["NPUCombinedScheduling.codegen_node<br/>或 codegen_combo_kernel"]
    A --> B["NPUTritonScheduling<br/>generate_node_schedule + select_tiling"]
    B --> C["构造 NPUIndexTritonKernel"]
    C --> D["decide_codegen_dims_in_kernel"]
    D --> E["_finalize_kernel_codegen_dims"]
    E --> F["SplitTiling.select_split_tiling_axis<br/>先选出 x5"]
    F --> G["select_golden_varlist<br/>布局分析发现 x3"]
    G --> H["_apply_guarded_expansions<br/>!51001：x5 → x3，清旧计划，登记 mask 映射"]
    H --> I["metadata / 签名 / grid / body"]
    I --> J["autotune / launcher"]

    classDef issue fill:#fff4eb,stroke:#a76639,color:#522812
    classDef fixed fill:#eaf8f0,stroke:#398269,color:#194239
    classDef neutral fill:#eff6ff,stroke:#4672a9,color:#183153
    class F,G issue
    class H fixed
    class A,B,C,D,E,I,J,S neutral
```

在上述用例中，旧基线会先由 `SplitTiling.select_split_tiling_axis()` 按 `x5` 完成分块，之后 `select_golden_varlist()` 才在布局分析中触发 `_apply_guarded_expansions()`。此时地址侧已经能写出 `x3` 和派生坐标，但 kernel 的 `split_axis` 仍指向 `x5`。`!51001` 没有改变这条触发路径，而是在 `_apply_guarded_expansions()` 里把旧 split 轴迁移到统一轴，使同一事务结束时轴状态也变成 `x3`。

对应的执行栈和文件位置是：

```text
NPUIndexTritonKernel.__init__()                         triton.py:1026
└─ decide_codegen_dims_in_kernel()                      triton.py:1248
   ├─ _mark_store_index_keys()
   ├─ _transform_schedule_indexing()
   ├─ _remove_unused_dim_up_axes()
   ├─ _record_store_unified_indexing()
   └─ _finalize_kernel_codegen_dims()                   triton.py:1569
      ├─ SplitTiling(self)                              split_tiling.py:43
      ├─ select_split_tiling_axis()                     split_tiling.py:328
      └─ 后续布局分析
         └─ select_golden_varlist()                     triton.py:3939
            └─ _apply_guarded_expansions()              triton.py:3845  ← !51001
```

在这条路径上，`_apply_guarded_expansions()` 完成后，`kernel.codegen_kernel()` 才会依次生成 metadata、签名、grid 和 body。也就是说，修复点不在最终报错的 launcher，而在 launcher 的上游、所有轴消费者共同依赖的状态提交点。

这可以用一个“一个状态，四个读者”的结构解释。`split_axis` 不是只在某一处使用的局部变量，下面四个下游分别消费它：

| 下游消费者 | 读取的轴状态 | 修复前会得到什么 |
| --- | --- | --- |
| `create_inductor_meta()` | `sorted_axis`、`split_axis` 槽位、`runtime_block_arg_names` | autotune 的 `axis_names` 已经是 `x3`，但签名侧仍可能按旧轴要参数 |
| `NPUComboKernel.get_block_args()` | 每个成员的 `split_axis` 对象 | 函数签名仍拼出 `X5BLOCK_1` |
| `SIMDDispatch.codegen_pid_range()` → `_calculate_split_blocks()` | `split_axis[0].length` | grid 仍按 `x5` 的 199 行划分，而不是 `x3` 的 127360 个元素 |
| `codegen_body()` → `indexing()` | 坐标变换、活动轴和 `unified_axis_by_sub_axis` | 设备循环按 `x3` 覆盖全量元素，尾块却可能没有 `x3_mask` |

因此只在其中一个下游改名字没有用：

- 只补 launcher 参数，grid 和 program 起点仍按旧轴，可能重复处理全量输出。
- 只改 `create_inductor_meta()`，metadata 会变，但签名、grid 和设备循环仍读旧 `split_axis`。
- 只改 `indexing()` 的 mask，分块轴和 grid 仍是旧的，地址范围不会自动变正确。
- 在 Scheduler 关闭融合可以绕开这个图，但会放弃已经合法的融合，也没有修复 codegen 的轴契约。

`_apply_guarded_expansions()` 恰好是能看到旧 `split_axis`、新统一轴和派生坐标的最后共同位置，所以 `!51001` 在这里一次性完成四件事：迁移 split 轴、清除旧轴标记、重排 tiling 顺序、清空按旧轴建立的 grouped autotune 计划。完成后再由 `create_inductor_meta()`、Combo 分块和 `codegen_body()` 消费，四类产物才会使用同一套坐标。

[构造和轴规划入口](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L1026-L1087)、[`_apply_guarded_expansions()`](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L3845-L3895)、[`create_inductor_meta()`](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L1966-L2027)、[`get_block_args()` / `_calculate_split_blocks()`](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton_combo_kernel.py#L463-L574)。

`!51009` 与本文的边界也在这里：本文的 `!51001` 是在 `x5` 已经被选中后，于 `_apply_guarded_expansions()` 内把状态拉回一致；`!51009` 则把 `_unify_codegen_axes()` 提前到 `select_split_tiling_axis()` 之前，避免第一次就选错。前者是“已经错位后的原子修复”，后者是“不要产生这次错位”。

## 3. 故障现象：缺少 `X5BLOCK_1` 只是最后一层

在 Ascend 950 上，`master` `4f57da690b` 打开 ComboKernel 时复现了下面的错误。ComboKernel 会把多个设备计算放进一次启动。

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
RuntimeError: No compatible measured subkernel configurations
```

这一轮复现中，798 次 autotune 试运行都因为同一个缺参失败。这个报错可以拆成三层：

| 层 | 错位表现 | 后果 |
| --- | --- | --- |
| 签名与启动 | launcher 和 kernel 签名仍要求 `X5BLOCK_1`，autotune 试运行传入 `X3BLOCK_1`。 | 参数名对不上，启动直接失败。 |
| grid 与循环 | grid 仍按 `x5` 的长度 199 计算，设备循环却按 `x3` 的 `x3_numel = 127360` 覆盖全量输出。 | 即使补上参数，每个 program 仍会重复处理全量元素。 |
| 读写边界 | 旧的子轴 mask 被丢弃，`cat` 的 store 没有使用 `x3_mask`。 | 最后一个 program 可能读写到有效输出之外。 |

修复前的 wrapper 中可以看到这三层同时存在：

```python
num_blocks_1 = num_blocks_0 + tl.cdiv(199, X5BLOCK_1)
# ...
pid_offset_x5 = local_pid
base_x3 = tl.arange(0, X3BLOCK_SUB_1)
loops_x3 = (x3_numel + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
# ...
tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask, other=0.0).to(tl.float32)
# ...
tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, None)
```

这里 `out_ptr3` 已指向 `joined` 中 `b` 段的基址，所以偏移从 `b` 段开头计算。`X3BLOCK_SUB_1` 是设备循环使用的块内子步长，`runtime_blocks` 是传给 launcher 的运行时 block 参数列表。

这里有两个关键细节：

- `pid_offset_x5` 没有参与 `x3` 的计算，所以 `x3` 的起点不是按 program 推进的。
- `loops_x3` 对每个 program 都覆盖该成员的整个 127360 输出轴，`cat` 的 store 还没有 mask。

**为什么最后一块特别危险？** 下面用 4096 作为解释尾块的假设值；实际候选中的 block 大小是后文提到的 3984。假设每个任务分到 4096 个位置，前 31 个任务覆盖 `31 × 4096 = 126976` 个位置；第 32 个任务只剩 `127360 − 126976 = 384` 个合法结果要算，合法编号是 `126976..127359`。编号 `127360` 对应行号 `199`，也就是从 1 开始数的第 200 行开头，而 `b` 只有 199 行（行号 `0..198`）。没有 `x3_mask` 时，从 `127360` 起的读写就会越界。

下图左边是修复前的错位过程，右边是修复后的流程。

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

## 4. 旧代码的状态错位

`NPUCombinedScheduling.codegen_combo_kernel()` 为 ComboKernel 成员把迭代组转成乘积。出错成员的输出据此选用长度 `127360 = 199 * 640` 的展平轴 `x3`。

`NPUIndexTritonKernel._apply_guarded_expansions()` 发现同一维有两套展开方式，并且存在一个直接使用 `x3` 的归约结果 store，于是以它为基准重建访问地址：

- 用 `x3 // 64` 和 `x3 % 64` 得到输入的 `x1`、`x0`；
- 用 `x3 // 640` 和 `x3 % 640` 得到 `cat` 的行 `x5`、列 `x4`；
- `cat` 共五段、每行 3200 项，所以切片内写回偏移是 `x4 + 3200*x5`。

但分块状态没有跟着变。这里需要先区分三种容易混淆的分块轴表示：

| 表示 | 修复前 | 用途 |
| --- | --- | --- |
| `self.split_axis`（kernel 内保存的轴对象列表） | `[x5]` | 生成签名、grid 和设备侧分派。 |
| `axis_names`（metadata 中的活动轴名称） | `['x3', 'r2']` | autotune 的 block key 命名。 |
| metadata `split_axis`（索引列表） | `[0]` | 指向第 0 个活动轴槽位。 |

`sorted_axis` 是当前活动轴的排序列表；metadata 按这个顺序给轴编号，`axis_names` 则保留轴名。

`split_axis=[0]` 只说明“第 0 个槽位”，并不单独说明该槽位是 `x3`；必须和 `axis_names` 一起看。修复前，metadata 的 `axis_names` 已经更新为 `x3`，但 `self.split_axis[0]` 仍指向旧 `x5` 对象：

| 状态 | `self.split_axis` 对象 | `sorted_axis` / `axis_names` |
| --- | --- | --- |
| 展平前 | `[x5]`（199，行数） | `x5, x3, x1, x4, x0, r2` |
| 展平后，修复前 | `[x5]`（旧对象仍在第 0 槽） | `x3, r2` |
| 展平后，修复后 | `[x3]`（127360，元素数） | `x3, r2` |

`create_inductor_meta()` 把分块轴索引和活动轴名称分别写入 metadata。展平后是 `split_axis=[0]`、`axis_names=['x3', 'r2']`，autotune 的 `_block_keys()` 按索引找到第 0 个活动轴名 `x3`，拼出 `X3BLOCK_1`。

与此同时，ComboKernel 的 `get_block_args()` 和设备侧分发逻辑读取的是 `self.split_axis` 里的旧 `x5` 对象，因此生成的签名和 grid 需要 `X5BLOCK_1`。例如预跑候选 `c0` 的配置带有 `X3BLOCK_1=3984`（表示每块处理 3984 个元素）；这与 launcher 仍在等待 `X5BLOCK_1` 的签名不一致。

这解释了一个容易误判的现象：autotune 的候选看起来已经按 `x3` 构建，launcher 却仍按 `x5` 要参数。不是某一处漏改，而是“分块轴由谁持有”在 metadata 和成员分派之间断开了。

## 5. `!51001` 的三步修复

PR 基于 Ascend/pytorch `master` `2e2122114e`。分支 `fix/inductor-combo-unified-axis` 上，`d9e9b5fab2` 包含生产改动和 `mean + cat` 回归，`13472e4cec` 增加普通 kernel 回归。生产改动集中在 `torch_npu/_inductor/codegen/triton.py`。

### 第一步：把 split 轴迁到统一轴，并重排 tiling 顺序

`_apply_guarded_expansions()` 用展平轴接替被移除的 split 轴，同时清除旧轴的 split 标记，按顺序去重并重排 `split_order`、`tiling_order`。签名、grid、autotune 和设备循环从同一组活动轴推导。

如果多个旧 split 轴映射到同一个展平轴，`split_axes` 字典只保留一项，grid 只为该轴分一次。轴长度可能从 199 行变成 127360 个元素，program 数和起点也随之改变。

### 第二步：让过期的 grouped autotune 计划失效

如果之前已经生成了按旧轴构建的 grouped autotune 计划，修复会把它清空，让该 kernel 使用常规选块流程。否则，计划里仍会引用变换前的轴名和 block 参数，继续制造同类错位。

### 第三步：让派生坐标继承统一轴的 mask

`indexing()` 为由展平轴重建的子坐标使用展平轴的 mask。例如 `x4` 和 `x5` 一起用于计算 `cat` 的写回地址，边界由 `x3_mask` 检查一次。物理读写地址继续使用各自的行距，规约维的 mask 仍按原条件生成。

### 合理性判断：为什么这不是“补参数”

`!51001` 能成立，不是因为它让 launcher 的参数名对上了，而是因为它在轴基已经变化后，把 kernel 的轴状态迁移到了新坐标系。判断这组修改是否合理，可以看四个不变式：

| 不变式 | 修复中的对应动作 | 为什么必须满足 |
| --- | --- | --- |
| 迭代空间等价 | guarded expansion 只在同一前缀出现多套不同 `numels` 的拆法，且 Store 侧存在长度等于展开总长、唯一覆盖整个区域的候选轴时触发；`x3` 通过整除和取模精确还原 `x0/x1/x4/x5` | 替换的是坐标基，不是删掉一段计算。没有 Store 锚点、长度不匹配或多个候选并存时，路径会跳过替换，不会猜测。 |
| 角色落在活动轴上 | 清除旧轴的 `is_split_axis` 和 `split_order`，把 `split_axis` 指向 `x3`，再按最终活动轴去重、重新编号 | `split_axis` 是一组“角色”，不是某个固定符号。`x5` 已从活动轴中移除，继续保留会让活动轴集合和分块轴集合互相矛盾。 |
| 下游同源 | 在 metadata、函数签名、grid 和设备源码生成之前完成迁移；`create_inductor_meta()`、Combo `get_block_args()`、`_calculate_split_blocks()` 和循环体都读取最终 `split_axis` | 这些产物不是彼此独立的字段，而是同一份轴契约的不同投影。只改其中一处，矛盾只会被推迟到运行时。 |
| 边界语义保持 | 由 `x3` 派生的 `x4/x5` 地址使用 `x3_mask`；规约轴 `r2` 继续使用自己的 mask | `x4/x5` 是取模和整除得到的周期坐标。尾块越过 `x3` 的有效范围后，派生坐标可能回绕成看似合法的下标；没有 `x3_mask` 就可能读错或写错。 |

清空 grouped autotune 计划也遵循同一逻辑。计划中缓存了旧轴的名称、静态 split 轴和运行时 block 参数；轴契约变化后，这份计划已经没有继续有效的依据。回退到常规 autotune 会重新按最终轴选块，影响的是性能策略，不是数值正确性，因此这是保守的处理，而不是随意的兜底。

反过来看几个看似更小的替代方案，就能看出为什么必须在轴状态层修：

| 替代方案 | 为什么不够 |
| --- | --- |
| 只把 `X5BLOCK_1` 别名成 `X3BLOCK_1` | launcher 的 ABI 可能暂时对上，但 grid 仍按 `x5` 的 199 行计算，program 起点仍使用旧的 `split_order`，循环体却按 `x3` 覆盖 127360 个位置，可能重复处理、漏算或越界。 |
| 只补 mask | 分块轴、ABI、grid 和循环起点仍然各用一套坐标，缺参问题不会消失。 |
| 只在 launcher 层重排参数 | 签名、grid 和设备代码已经生成，launcher 无法反向修正它们依赖的轴状态。 |
| 关闭这次融合 | 可以绕开一个图，但会放弃已经合法的融合；普通 pointwise/reduction 共用同一套 kernel 轴规划，问题仍可能从别的图出现。 |
| 在 `NPUIndexTritonKernel` 构造完成后再判断“还能不能融合” | 此时输入已经是 Scheduler 交付的融合 node group，缺少完整的 `can_fuse()` 上下文。检查失败应抛异常并让外层回退，而不是改一个标志继续使用已经失效的 kernel 对象。 |

这组修改的合理边界也要说清楚：`!51001` 不是“事后迁移一定优于提前决策”。它是在统一轴已经晚于首次选轴出现的前提下，对既成的轴状态做一次局部、可验证的同步；它保留原 split 决策，只在被移除的轴确实参与 split 时改写角色。更彻底的做法是 `!51009`：让统一轴识别发生在 `select_split_tiling_axis()` 之前，第一次选轴就基于 `x3`，从源头消除“先选 `x5`、再迁移”的时序条件。因此两篇的结论并不冲突：`!51001` 证明事后同步可以恢复一致性，`!51009` 则进一步消除需要事后同步的场景。

修复后的生成代码同时体现按 program 划分工作、按当前块限制循环、按块尾和总长度保护读写：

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

### 生产代码改动

下表使用提交 `13472e4cec` 中 `torch_npu/_inductor/codegen/triton.py` 的行号。`split_axis` 决定相邻 program 如何分工，`tiling_axis` 决定一个 program 内的数据维度和循环，`sorted_axis` 是 metadata 用来编号的活动轴。

| 行号 | 改动 | 含义 |
| --- | --- | --- |
| 1057 | `self.unified_axis_by_sub_axis = {}` | 建立“子坐标名 → 展平轴对象”的映射，供 split 和 mask 使用同一份关系。 |
| 3853 | `self.unified_axis_by_sub_axis.clear()` | 每次应用展平前清除上次分析的映射，只记录本次确认的展开组。 |
| 3863 | `update(dict.fromkeys(dims_to_remove, unified_axis))` | 为这一组里所有移出活动列表的子轴登记同一个展平轴，例如 `x4` 和 `x5` 都登记为 `x3`。 |
| 3871–3888 | 迁移 split 轴、清除旧标志、去重、重新编号、清空 grouped 计划 | launch grid 和设备循环必须从同一组活动轴推导；旧计划不能继续引用变换前的轴。 |
| 5248 | 把 `expand_shape = None if copy_shape else tuple(self.dense_size_list())` 移到收集 mask 前 | `dense_size_list()` 可能按需完成坐标展平，先计算形状后，首次收集 mask 就能读到已经登记的子轴关系。 |
| 5264–5266 | `axis = self.unified_axis_by_sub_axis.get(var.name)`；查到映射就用展开轴的 mask | 地址同时包含 `x4` 和 `x5` 时，两次都添加 `x3_mask`，集合只保留一份。 |

[triton.py 源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py)

### 触发条件

| 命中的条件 | 影响 |
| --- | --- |
| 现有展平检查通过，并移除了已选的 split 轴 | 把旧轴换成展平轴。多个旧轴映射到同一根展平轴时，grid 只按这根轴分一次；轴长度可能从行数变为元素数。 |
| 访存引用展平后派生的坐标 | load 和 store 继承展平轴的 mask。即使旧 split 轴碰巧有效，这些地址也需要正确的尾块保护。 |
| 展平时已有动态 grouped autotune 计划 | 清掉按旧轴建立的计划，该 kernel 用常规 autotune 根据新参数选块。 |
| ComboKernel 成员或普通 kernel 共用 `NPUIndexTritonKernel`，且所选 split 轴在展平中被移除 | 两条路径都在 `_apply_guarded_expansions()` 命中时处理轴变换，`indexing()` 用登记的映射取 mask；仅共用 kernel 并不会自动触发。 |

## 6. 普通 kernel 也会出现同类错位

这不是 ComboKernel 独有的问题。普通 kernel 在切片、reshape 或加法中也可能把几种下标合成一个编号，导致分块参数仍引用旧下标。

在同一 Ascend 950PR 和 PyTorch 2.13 环境下，`master` `6ef85dc4bf` 的两张独立小图均用 `combo_kernels=False` 和默认 tiling 自然触发。输入是连续 FP16 Tensor，形状为 `[4, 5, 126, 83]` 和 `[4, 7, 105, 99]`。

```python
def add(a, b):
    a = a[:, :3, :, :80].reshape(12, 10080)
    b = b[:, :3, :, :96].reshape(12, 10080)
    return a + b


def add_and_sum(a, b):
    return add(a, b).sum(0)
```

输出的 `10080` 个位置在两路输入里分别按 `126 × 80` 和 `105 × 96` 解释。普通 `NPUIndexTritonKernel` 也会合并这两套坐标，让连续输出的这一维只保留一个轴。

修复前，生成的签名仍带 `X6BLOCK`。`GridExprNpu.from_meta_and_set_numel()` 按 `runtime_block_arg_names` 查找活动轴，在设备 kernel 启动前就因找不到已移除的 `x6` 报错：

```text
RuntimeError: runtime block grid path could not resolve runtime block axis x6
```

| 普通 kernel | `master` 的活动轴 | `master` 的分块参数 | 修复后的分块参数和结果 |
| --- | --- | --- | --- |
| 切片、reshape、加法 | `y4, y5, x1` | `Y4BLOCK, Y5BLOCK, X6BLOCK` | `Y4BLOCK, Y5BLOCK, X1BLOCK`，与 eager 逐元素一致 |
| 再沿第 0 维求和 | `x0, r4, r5` | `X6BLOCK` | `X0BLOCK`，与 eager 逐元素一致 |

轴名的具体来源由生成代码中的坐标变换决定；这里只需关注 `X6BLOCK` 是已被移除的旧轴参数，修复后分别变成 `X1BLOCK` 或 `X0BLOCK`。

前一个 kernel 用 `tl.program_id(2) * X1BLOCK` 计算块起点，后一个使用 `tl.program_id(0) * X0BLOCK`。生成代码中，两者的输入 load 都带展平轴的边界 mask；这是源码观察，该测试的直接断言是输出数值、`GridNpu` 和派生坐标，不检查 mask 字符串。

原始 `mean + cat` 图关闭自动 ComboKernel 后，保留了 `z0, y1, x2, r3` 四个下标。普通 kernel 仍按 `Z0BLOCK` 分行，所以这张图在修复前也能跑通。这进一步说明触发条件是“所选 split 轴在展平中被移除”，而不是 ComboKernel 本身。

## 7. 回归测试：让“缺参”不再悄悄通过

回归分两层：一层验证原始 `mean + cat` 图的融合和分块，另一层直接覆盖普通 pointwise/reduction 的展平路径。

### ComboKernel 回归

`test/_inductor/test_combo_kernel_codegen.py` 中的用例：

- 对两路输入沿第 2 维取均值，再 reshape 到 `[199, 640]`，分别返回两个均值和五段拼接，保留“均值既直接返回又被 `cat` 消费”的依赖。
- 固定随机种子和输入形状，生成 NPU FP16 输入并计算 eager 参考。
- 在 `combo_kernels=True/False` 两个子用例里用相同输入编译；开启时同时启用逐成员分块、`max_autotune`、Python wrapper、单编译线程和禁用缓存。
- 编译完整静态图，抓取源码并同步设备，检查三个输出都与 eager 一致。
- 在 ComboKernel 开启的子用例中，通过坐标变换注释找出目标 kernel，检查只有一个 kernel 命中。
- 检查每个 program 用 `X3BLOCK_1` 计算 `x3` 起点、块内循环以当前块长度为上限、mask 同时使用当前块末端和输出总长度。
- 检查包含 `640*x1` 的输入 load 使用 `x3_mask`，包含 `3200*x5` 的 `cat` store 也使用 `x3_mask`。

[ComboKernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_combo_kernel_codegen.py#L434-L476)

### 普通 kernel 回归

`test/_inductor/test_unified_axis_codegen.py` 使用两个小图直接覆盖普通 kernel 的展平：

- 两路输入每行的原始跨度分别为 `83` 和 `99`，切片分别取 `80` 和 `96` 列。reshape 后每行都是 `10080` 个元素，再逐元素相加。
- 沿第 0 维再求和，覆盖普通归约 kernel。
- 用固定种子构造可精确比较的整数值，转为 NPU FP16。
- 两个图分别作为子用例，关闭 ComboKernel 和缓存，使用单线程编译及默认 tiling。
- 执行 eager 和静态编译结果，抓取生成的 kernel 并同步，按零容差逐元素比较。
- 检查生成代码同时包含普通 `GridNpu` 和坐标变换标记，确认测试实际触发展平路径。

[普通 kernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_unified_axis_codegen.py)

| 验证路径 | 直接断言 |
| --- | --- |
| ComboKernel 开 | 3 个输出数值；`X3BLOCK_1` 起点；块内循环；load/store 的 `x3_mask`。 |
| ComboKernel 关 | 3 个输出数值；该图走普通分轴布局；不检查 `X3BLOCK_1`。 |
| 普通 pointwise/reduction | 输出数值；普通 `GridNpu`；坐标变换标记；子轴已从候选移除。 |

<details>
<summary>更细的测试行号说明</summary>

`test_combo_kernel_codegen.py`：

| 行号 | 含义 |
| --- | --- |
| 434–439 | 给 CI 目标版本标注上限 `2.13`，在 Ascend 950 执行此例，并引入捕获实际生成 kernel 源码的工具。 |
| 441–445 | 两路输入沿第 2 维取均值，再 reshape 到 `[199, 640]`；分别返回两个均值和五段拼接。 |
| 447–450 | 固定随机种子和输入形状，生成 NPU FP16 输入并计算 eager 参考。 |
| 451–458 | 在 ComboKernel 开/关两个子用例里编译；开启逐成员分块、`max_autotune`、Python wrapper、单编译线程、禁用缓存。 |
| 460–463 | 编译完整静态图，抓取源码并同步设备，检查三个输出与 eager 一致。 |
| 465–471 | 通过坐标变换注释找出目标 kernel，检查只有一个 kernel 命中。 |
| 472–476 | 检查 `X3BLOCK_1` 起点、块内循环、mask 末端、输入 load 的 `x3_mask` 和 `cat` store 的 `x3_mask`。 |

`test_unified_axis_codegen.py`：

| 行号 | 含义 |
| --- | --- |
| 1–9 | 引入 unittest、NPU 注册、Inductor 配置、源码捕获工具和 CI 版本标记。 |
| 12–15 | 在 Ascend 950 可用时，运行标注了 CI 版本上限 `2.13` 的测试。 |
| 16–18 | 两路输入原始跨度分别为 `83` 和 `99`，切片取 `80` 和 `96` 列；reshape 后每行 `10080` 个元素，再逐元素相加。 |
| 20–21 | 沿第 0 维再求和，覆盖普通归约 kernel。 |
| 23–29 | 用固定种子构造可精确比较的整数值，转为 NPU FP16；两个图分别关闭 ComboKernel 和缓存，使用单线程编译及默认 tiling。 |
| 30–34 | 执行 eager 和静态编译结果，抓取 kernel 并同步，按零容差逐元素比较。 |
| 35–39 | 检查生成代码同时包含普通 `GridNpu` 和坐标变换标记，确认实际触发展平路径。 |
| 42–43 | 支持将该文件作为脚本用 `unittest.main()` 直接运行。 |

</details>

## 8. 复现和验证

验证日期为 2026-12-04，设备为 Ascend 950PR，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261129`，Triton `3.6.0`，CANN `9.1.0`。以同一套 wheel 运行时分别加载基线与修复提交的 `torch_npu._inductor` Python 源码。

本文出现的提交角色如下：

| 角色 | 提交 | 说明 |
| --- | --- | --- |
| 修复前 ComboKernel 复现基线 | `4f57da690b` | 打开 ComboKernel 时复现缺参。 |
| 修复 PR 的基线 | `2e2122114e` | `fix/inductor-combo-unified-axis` 分支的起点。 |
| 生产改动 + ComboKernel 回归 | `d9e9b5fab2` | 包含 `mean + cat` 回归。 |
| 增加普通 kernel 回归 | `13472e4cec` | 在 `d9e9b5fab2` 之后补充普通 kernel 用例。 |
| 普通 kernel 复现基线 | `6ef85dc4bf` | 用后来加入回归的两个子图在该 baseline 上复现，均因 `x6` 无法解析而失败。 |
| 移植验证提交 | `5cad388aaa` | 生产改动相同的提交，应用到 `6ef85dc4bf` 后复跑。 |

`4f57da690b` 和 `6ef85dc4bf` 是故障复现用的 master 基线；`2e2122114e` 是 PR 分支起点；`d9e9b5fab2` 和 `13472e4cec` 是 PR 内提交；`5cad388aaa` 是用于移植验证的等价生产改动。

原输入均为连续 FP16 Tensor：`x` 的 stride 为 `(3840, 384, 64, 1)`，`y` 为 `(6400, 640, 64, 1)`，`pad` 为 `(640, 1)`。用单独进程比较开关，避免复用已编译代码。

<details>
<summary>复现脚本</summary>

将下面内容保存为 `repro.py`，分别运行 `python repro.py on` 和 `python repro.py off`。加上 `TORCH_COMPILE_DEBUG=1 TORCH_LOGS=output_code,fusion` 可保留对应的 IR、DSL 和融合日志。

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

</details>

| 场景 | `master` `4f57da690b` | 修复后 |
| --- | --- | --- |
| 原图，自动 ComboKernel 开 | autotune 缺 `X5BLOCK_1` | 3 个输出通过，DSL 用 `X3BLOCK_1` |
| 原图，自动 ComboKernel 关 | 3 个输出通过，归约用 `Z0BLOCK` | 3 个输出通过 |

回归用例为：

```text
test/_inductor/test_combo_kernel_codegen.py::TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
```

它覆盖开关两条执行路径，检查 3 个输出，并核对展平后生成的分块和读写 mask。在 Ascend/pytorch checkout 中可用下面的命令运行：

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
```

普通 kernel 回归位于 `test/_inductor/test_unified_axis_codegen.py`。把后来加入回归的两个子图放到 `master` `6ef85dc4bf` 上复现时，均因 `x6` 无法解析而失败；把 `5cad388aaa` 的生产代码改动应用到这版 `master` 后均通过，且生成代码仍使用普通 `GridNpu` 和展平路径。

```bash
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```

在 PR 提交 `13472e4cec` 上用同一 Ascend 950PR 环境复跑上述两项回归，均通过。在后续移植到较新 `master` 的验证中，生产改动相同的提交 `5cad388aaa` 还通过了 47 项已有测试，包括 17 项 ComboKernel 代码生成及相邻设备用例、6 项 Combo 分块、2 项索引位宽、7 项动态 `cat` mask，以及 15 项连续规约布局测试。这里的 17 项是 47 项集合中的统计口径，与第一篇的 19 项文件通过数不是同一组统计。本地 `py_compile` 和 `git diff --check` 通过。

## 9. 为什么修复落在设备代码生成，而不是融合判定

2.10 上曾经通过调度器开关绕开这类融合。PR !50311 的 `e25b5880fe` 让 `fuse_nodes_once()` 的最后一次 `can_fuse()` 复查也带上 `is_reorder_round`；PR !50500 的 `026bb30dd1` 撤回这处传参，该次复查恢复使用默认的 `False`，因此可以避开这次融合。

2.13 的 `torch_npu/_inductor/scheduler.py::fuse_nodes_once()` 在复查时传入了这个标志，融合会正常发生。问题于是落在后续的设备代码生成：地址已经按 `x3` 重建，但分块和 mask 仍引用旧轴。`!51001` 选择在 codegen 层同步轴、计划、grid 和 mask，而不是再次关闭融合。

[2.10 PR !50311](https://gitcode.com/Ascend/pytorch/pull/50311)

[2.10 PR !50500](https://gitcode.com/Ascend/pytorch/pull/50500)

## 10. 同类问题排查清单

遇到“分块参数找不到”或“展平后结果异常”时，可以按下面的顺序检查：

1. **参数名是否属于当前活动轴？** 如果签名要求 `X5BLOCK_1`，但 `axis_names` 已经是 `['x3', 'r2']`，说明分块状态没有迁移。
2. **grid 和循环是否使用同一根轴？** grid 按 199 行、循环按 127360 个元素，是最典型的错位组合。
3. **program 起点是否真正参与地址计算？** 如果 `pid_offset_x5` 之类的变量没有进入 `x3`，每个 program 会重复处理全量数据。
4. **派生坐标是否使用统一轴 mask？** `x4`、`x5` 都由 `x3` 派生时，store 应使用 `x3_mask`，而不是丢弃旧子轴 mask 后传 `None`。
5. **grouped autotune 计划是否过期？** 展平前生成的计划如果仍引用旧轴，应清空并重新生成。
6. **普通 `GridNpu` 是否也受影响？** 不要只测 ComboKernel；当所选 split 轴在展平中被移除时，普通 pointwise/reduction 共用 `NPUIndexTritonKernel`，同样可能出现旧轴参数无法解析。

如果第 1–3 项不一致，属于本文讨论的“展平后分块轴错位”；如果第 4 项缺失，属于同一修复中的 mask 传播问题；如果第 5 项未处理，动态 shape 或 grouped autotune 路径仍可能复发。

分块顺序为什么可以进一步前移，以及 `!51009` 如何让分块器在第一次决策时就使用 `x3`，见 [PR !51009 重写版](npu-unified-axis-tiling-order-rewritten.md)。
