---
title: PR !51001：展平轴替换后，分块参数和 mask 如何保持一致
published: false
---

# PR !51001：展平轴替换后，分块参数和 mask 如何保持一致

在 Ascend 950PR 上开启 ComboKernel 后，`mean + cat` 用例在自动调优试运行时报告
`launcher() missing 1 required positional argument: 'X5BLOCK_1'`。生成的设备代码已经用展平轴 `x3`
计算地址，启动接口仍沿旧行轴 `x5` 分块。同一份 DSL 中，`y` 的读取和 `cat` 切片的写入都缺少 `x3` 的边界检查。
!51001 将分块迁到 `x3`，并让这两处访存也使用 `x3_mask`。

!51009 把确定元素编号的时机提前到首次选块前。
[Ascend/pytorch PR !51001](https://gitcode.com/Ascend/pytorch/merge_requests/51001) ·
[!51009 的选轴顺序](npu-unified-axis-tiling-order-rewritten.md)

## 1. Eager forward 和目标 ComboKernel 成员

`x` 和 `y` 分别沿第 2 维取平均（每组 6 行和 10 行），`reshape` 把每批的 10 组均值接成一行。`cat` 按列拼接
五个等宽张量。下面的 eager forward 在 CPU 上就能运行，三个输入均为连续 FP16 张量。

```python
import torch


def eager_forward(x, y, pad):
    aten = torch.ops.aten
    a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
    mean_y = aten.mean.dim(y, [2])
    b = aten.reshape.default(mean_y, [199, 640])
    joined = aten.cat.default([pad, a, b, pad, pad], 1)
    return a, b, joined


generator = torch.Generator().manual_seed(0)
shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
x, y, pad = (torch.randn(shape, dtype=torch.float16, generator=generator) for shape in shapes)

# 改动一列输入，方便跟踪一个均值的读写位置。
y[1, 1, :, 2] = torch.arange(1, 11, dtype=y.dtype)

a, b, joined = eager_forward(x, y, pad)
assert torch.equal(b, joined[:, 1280:1920])
print(b[1, 66].item(), joined[1, 1346].item())  # 5.5 5.5
```

| 输入 | Shape | Stride |
| --- | --- | --- |
| `x` | `(199, 10, 6, 64)` | `(3840, 384, 64, 1)` |
| `y` | `(199, 10, 10, 64)` | `(6400, 640, 64, 1)` |
| `pad` | `(199, 640)` | `(640, 1)` |

`a` 和 `b` 的形状都是 `(199, 640)`，`joined` 的形状是 `(199, 3200)`。

### `op2` 与 `op5` 共用均值 buffer `buf2`

`op2` 将 `mean_y` 的结果写到 `buf2`，`op5` 把同一块 `buf2` 当作 reshape 后的 `b` 来读，再写入 `cat` 的第三段。
原用例在 `3835da23f1` 上生成的 `ir_pre_fusion.txt` 第 103、201 行记录了这两条内存依赖。
同一文件的第 131 行是 `ops.store('buf2', ...)`，第 225、227 行是 `ops.load('buf2', ...)` 和 `ops.store('buf5', ...)`。

```text
op2.writes = [MemoryDep('buf2', 640*d0 + 64*d1 + d2, {d0: 199, d1: 10, d2: 64})]
op5.unmet_dependencies = [MemoryDep('buf2', 640*d0 + d1, {d0: 199, d1: 640})]
```

两处的 `d0` 都是批号。写侧的 `d1`、`d2` 分别是组号和列号，读侧的 `d1` 是合并后的列号
`64 × 组号 + 列号`。例如，写侧的 `buf2[1, 1, 2]` 和读侧的 `b[1, 66]` 都是相对
`buf2` 起点偏移 706 个元素的位置。

### 融合后的均值输出与拼接切片

原用例生成的 `output_code.py` 第 324–326 行分别分配 `buf2` 和 `buf8`，并让 `buf5` 复用 `buf8` 的存储。

```python
            buf2 = empty_strided_npu((199, 10, 64), (640, 64, 1), torch.float16)
            buf8 = empty_strided_npu((199, 3200), (3200, 1), torch.float16)
            buf5 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 1280)  # alias
```

第 330 行调用 `triton_poi_fused_0.run(...)` 时，把 `buf2` 传给 `out_ptr2`，把 `buf5` 传给 `out_ptr3`。
成员 1 直接用计算出的 `tmp28` 完成第 148、149 行的两次 store。`out_ptr2` 写的是均值输出
`b`，`out_ptr3` 写的是 `joined[:, 1280:1920]`。融合前 `op5` 对 `buf2` 的 load 在这里变成了对
`tmp28` 的直接复用。

示例中，`y[1, 1, :, 2]` 的平均值 `5.5` 对应 `x3 = 1 × 640 + (1 × 64 + 2) = 706`。
生成代码用 `x3 // 64` 和 `x3 % 64` 还原输入的组号和列号，读取 `in_ptr1 + 7042 + 64*r2`。
写回时，`x3 // 640` 得到行号 1，`x3 % 640` 得到段内列号 66，所以同一个值落在 `b[1, 66]` 和
`joined[1, 1346]`。`x3_numel = 127360` 覆盖的是 `b` 这段的 199 行 × 640 列。
[独立复现脚本](../../../scripts/repro/npu_unified_axis_mean_cat.py)

<details>
<summary>调度器如何确认对 buf2 的两处访问可以融合</summary>

常规融合轮直接匹配依赖时，`op1_op2` 和 `op5` 的表达式与变量范围不同，日志记录 `no shared data`。`reorder` 轮把 `is_reorder_round=True` 传到最终的 `can_fuse()` 复查，允许重新计算共享访存得分。

`_try_reorder_loops_for_candidates()` 先找共同 buffer，再按 stride 排序并合并连续维。

1. 写侧的组 stride 是 `64 = 1 × 64`，把组号 `g` 和列号 `k` 合成段内列号 `p = 64*g + k`，范围为 `[0, 640)`。
2. 读侧和合并后的写侧都有行 stride `640 = 1 × 640`，再把行和列合并成长度 `127360` 的一维。
3. 两边最终都得到 `MemoryDep('buf2', c0, {c0: 127360})`，这里 `c0` 是 normalize 后的统一索引变量。等价访问计入 `127360 × 2 = 254720` 字节的共享数据（FP16 每元素 2 字节）。

`ir_post_fusion.txt` 第 174、207 行可以分别看到 `op2` 的写依赖和 `op5` 的读依赖归一到了这个索引。
NPU 的 ComboKernel 开关两侧都记录了 `fusing op1_op2 with op5`。

[调度器重新比较读写位置](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L6895-L6975)

[`MemoryDep.normalize()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/dependencies.py#L167-L179)

[`can_merge_dims()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/sizevars.py#L463-L493)

[共享访存评分](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7589-L7605)

[`fusable_read_and_write()`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/scheduler.py#L7825-L7859)

</details>

## 2. 不同索引在什么条件下导致 block 不一致

`buf2` 的读写依赖让 mean 和 `cat` 的这一段可以融合。融合后，`SplitTiling.find_lowest_dimension()`
收集同一 kernel 成员的外部 load 和 store 地址表达式，跳过对成员内生产的 `buf2` 的 load。
因此参与本例判断的是 `y` 的 load 以及均值、拼接等 store。普通逐元素用例里，两块不同的输入 `a`、`b`
也能触发统一轴改写。 [索引收集](https://gitcode.com/Ascend/pytorch/blob/78f17607ac68358193d4d644ee1800e6a6011f27/torch_npu/_inductor/codegen/split_tiling.py#L1019-L1056) · [普通 kernel 用例](#6-普通-kernel-也会出现同类错位)

### 从展开检测到 split 轴错位

1. **同前缀的轴出现不同的展开尺寸。** `_parse_expansion_from_index()` 在每条地址表达式中按轴名前缀分组，
   同组至少需要两根轴。本例按静态 stride 从小到大排列各轴，再取轴长度。`_detect_different_expansions()`
   比较同一前缀下的长度元组，只有 `len(numels_set) > 1` 才继续。例如，`64*x1 + x0` 和
   `64*x1 + x0 + 64` 只差常量偏移，得到同一个长度元组，单凭这两条表达式会跳过改写。
   [展开解析与检测](https://gitcode.com/Ascend/pytorch/blob/78f17607ac68358193d4d644ee1800e6a6011f27/torch_npu/_inductor/codegen/triton.py#L3388-L3548)
2. **Store 中找到唯一的展平轴。** `_build_guarded_expansions()` 取第一组展开的轴长乘积，在 Store
   地址中筛选同前缀、长度匹配且位于待移除子轴集合之外的轴。每条 Store 恰好找到一个候选时才记录该轴。
   汇总后只有一个候选轴的展开组才进入 `_apply_guarded_expansions()`。
   [Store 轴匹配](https://gitcode.com/Ascend/pytorch/blob/78f17607ac68358193d4d644ee1800e6a6011f27/torch_npu/_inductor/codegen/triton.py#L3550-L3594) · [改写前的检查](https://gitcode.com/Ascend/pytorch/blob/78f17607ac68358193d4d644ee1800e6a6011f27/torch_npu/_inductor/codegen/triton.py#L3712-L3743)
3. **改写移除了先前选中的 split 轴。** 本例中 `SplitTiling.select_split_tiling_axis()` 先选了 `x5`。
   后续统一轴改写从活动轴移除了 `x5`，修复前的 `self.split_axis` 仍保存该对象。codegen 从旧对象取名字，
   autotune 用同一个序号去新的 `axis_names` 中取名字，最终得到 `X5BLOCK_1` 和 `X3BLOCK_1`。
   [修复前的轴改写](https://gitcode.com/Ascend/pytorch/blob/78f17607ac68358193d4d644ee1800e6a6011f27/torch_npu/_inductor/codegen/triton.py#L3839-L3869) · [参数如何错位](#4-旧代码的状态错位)

### 本例的两种展开和 Store 展平轴

下表使用成员 1 的 DSL 符号。偏移以各自的指针起点为基准。

| 访存 | 地址偏移 | `x` 轴从内到外的长度 |
| --- | --- | --- |
| 读 `y`（`in_ptr1`） | `x0 + 64*r2 + 640*x1` | `(64, 1990)`。`x1` 合并了 `199 × 10` 个批次和组，`r2` 是单独的归约轴。 |
| 写均值 `b`（`buf2`、`out_ptr2`） | `x3` | 单轴 `x3`，长度 `127360`，是 Store 侧匹配到的展平轴。 |
| 写 `cat` 的 `b` 段（`buf5`、`out_ptr3`） | `x4 + 3200*x5` | `(640, 199)`。`x4` 是段内列，`x5` 是行。`3200` 是 `joined` 的行 stride，`1280` 已包含在视图的起点。 |

两种展开都覆盖 `127360` 个输出位置。写 `buf2` 的 Store 已经用 `x3` 编号，所以 codegen 可以从同一个
`x3` 还原两套坐标。下方 DSL 的 `# Transform for index_0` 用 `// 64` 和 `% 64` 恢复 `y` 的读坐标，
`# Transform for index_3` 用 `// 640` 和 `% 640` 恢复 `cat` 写回的行和列。

!51001 在 `_apply_guarded_expansions()` 登记坐标转换时，同时把已选的分块轴迁到 `x3`。

[先选分块轴的入口](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L1569-L1590)
· [布局分析](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L3939-L3955)
· [应用展平和迁移分块](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L3845-L3895)

## 3. 修复前后的生成 DSL

ComboKernel 把多个成员放进一次启动。在 `master` `4f57da690b` 上，开启 ComboKernel 的 798 次自动调优
试运行均在 Python launcher 处因缺参失败，随后汇总为无可用配置。

```text
launcher() missing 1 required positional argument: 'X5BLOCK_1'
RuntimeError: No compatible measured subkernel configurations
```

以下片段来自同一个用例的 `output_code.py`，保留原始生成行，省略成员 0 和部分计算。
`NPU_SUBKERNEL == 1` 指定成员 1 的调优试运行，`-1` 表示按 `pid` 区间分派完整 ComboKernel。

### 修复前 · `4f57da690b`

```python
def triton_poi_fused_0(in_ptr0, in_ptr1, out_ptr0, out_ptr2, out_ptr3, Y0BLOCK_0, X5BLOCK_1, NPU_SUBKERNEL : tl.constexpr, Y0BLOCK_SUB_0 : tl.constexpr, X3BLOCK_SUB_1 : tl.constexpr):
    pid = tl.program_id(0)
    num_blocks_0 = tl.cdiv(1990, Y0BLOCK_0)
    num_blocks_1 = num_blocks_0 + tl.cdiv(199, X5BLOCK_1)
    if NPU_SUBKERNEL == 0 or (NPU_SUBKERNEL == -1 and pid < num_blocks_0):
        ...  # 省略成员 0
    elif NPU_SUBKERNEL == 1 or (NPU_SUBKERNEL == -1 and pid < num_blocks_1):
        pid_offset = pid if NPU_SUBKERNEL == 1 else pid - num_blocks_0
        x3_numel = 127360
        # ...
        local_pid = pid_offset
        pid_offset_x5 = local_pid
        base_x3= tl.arange(0, X3BLOCK_SUB_1)
        loops_x3 = (x3_numel + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
        # ...
        for loop_x3 in range(loops_x3):
            x3 = (loop_x3 * X3BLOCK_SUB_1) + base_x3[None,:]
            x3_mask = x3 < x3_numel
            for loop_r2 in range(loops_r2):
                # ...
                x1 = x3 // 64
                x0 = (x3 % 64)
                # ...
                x5 = x3 // 640
                x4 = (x3 % 640)
                tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask, other=0.0).to(tl.float32)
                # ...
                tl.store(out_ptr2 + (x3), tmp28, x3_mask)
                tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, None)
```

### 修复后 · `5cad388aaa`

`5cad388aaa` 在同一基线 `4f57da690b` 上应用了与 PR 生产提交 `d9e9b5fab2` 相同的 `triton.py` 补丁。

```python
def triton_poi_fused_0(in_ptr0, in_ptr1, out_ptr0, out_ptr2, out_ptr3, Y0BLOCK_0, X3BLOCK_1, NPU_SUBKERNEL : tl.constexpr, Y0BLOCK_SUB_0 : tl.constexpr, X3BLOCK_SUB_1 : tl.constexpr):
    pid = tl.program_id(0)
    num_blocks_0 = tl.cdiv(1990, Y0BLOCK_0)
    num_blocks_1 = num_blocks_0 + tl.cdiv(127360, X3BLOCK_1)
    if NPU_SUBKERNEL == 0 or (NPU_SUBKERNEL == -1 and pid < num_blocks_0):
        ...  # 省略成员 0
    elif NPU_SUBKERNEL == 1 or (NPU_SUBKERNEL == -1 and pid < num_blocks_1):
        pid_offset = pid if NPU_SUBKERNEL == 1 else pid - num_blocks_0
        x3_numel = 127360
        # ...
        local_pid = pid_offset
        pid_offset_x3 = local_pid
        x3_offset = pid_offset_x3 * X3BLOCK_1
        base_x3= tl.arange(0, X3BLOCK_SUB_1)
        loops_x3 = (X3BLOCK_1 + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
        # ...
        for loop_x3 in range(loops_x3):
            x3 = x3_offset + (loop_x3 * X3BLOCK_SUB_1) + base_x3[None,:]
            x3_mask = x3 < min(X3BLOCK_1+x3_offset, x3_numel)
            # ...
            x1 = x3 // 64
            x0 = (x3 % 64)
            # ...
            x5 = x3 // 640
            x4 = (x3 % 640)
            tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask & x3_mask, other=0.0).to(tl.float32)
            # ...
            tl.store(out_ptr2 + (x3), tmp28, x3_mask)
            tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, x3_mask)
```

| 对照位置 | 修复前 | 修复后 |
| --- | --- | --- |
| 签名和 grid | `X5BLOCK_1` 按 199 行分配 program | `X3BLOCK_1` 按 127360 个元素分配 program |
| `x3` 的工作区间 | `pid_offset_x5` 未参与计算，每个 program 从 0 遍历全轴 | 从 `pid_offset_x3 * X3BLOCK_1` 开始，在分到的块内循环 |
| `y` 的 load | `r2_mask` 只检查归约行 | `r2_mask & x3_mask` 同时检查归约行和输出位置 |
| `b` 的 store | `x3_mask` 检查全轴末尾 | `x3_mask` 检查当前块和全轴的末尾 |
| `joined` 的 store | `None` | 与 `b` 共用 `x3_mask` |

`X3BLOCK_SUB_1` 是每次设备循环处理的元素数。旧候选 `c0` 取 `3984`，旧循环会生成 `32 × 3984 = 127488`
个位置。第一个无效位置 `x3=127360` 得到 `x1=1990` 和 `x5=199`，已越过 `y` 和 `joined` 的边界。
旧 DSL 虽然在随后的 `tl.where` 和 `b` 的 store 使用了 `x3_mask`，但 `tl.where` 在 load 之后执行，
写 `joined` 的 store 也未受该 mask 保护。这次基线运行实际停在缺参处，越界是按 DSL 推导的后果。

修复后，块上限和全轴上限一起约束读写。以 `X3BLOCK_1=4096` 为例，最后一个 program 的起点是
`31 × 4096 = 126976`，mask 的上限为 `127360`，因此这一块只有 384 个位置能参与读写。

下图的两条分支对应修复前后的流程。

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

布局分析在 `b` 的 store 找到长度匹配的展平轴 `x3`，保留 reduction 轴 `r2`，并从活动列表中移除
`x0`、`x1`、`x4`、`x5`。旧代码保留了 `self.split_axis` 里的 `x5` 对象和它原有的 `sorted_order=0`。

| 状态 | `self.split_axis`（轴对象） | `sorted_axis`（活动轴） |
| --- | --- | --- |
| 展平前 | `[x5]`（199，行数） | `x5, x3, x1, x4, x0, r2` |
| 展平后，修复前 | `[x5]`（旧对象的 `sorted_order` 仍为 0） | `x3, r2` |
| 展平后，修复后 | `[x3]`（127360，元素数） | `x3, r2` |

`create_inductor_meta()` 从 `self.split_axis` 取 `sorted_order`，得到序号 `split_axis=[0]`，又从当前
`sorted_axis` 取轴名，得到 `axis_names=['x3', 'r2']`。自动调优用序号 0 在后者中查到 `x3`，为成员 1
生成 `X3BLOCK_1`。`get_block_args()` 直接读取 `self.split_axis` 里的轴对象，因此签名仍要求 `X5BLOCK_1`。
修复前 `output_code.py` 第 70 行同时记录了这两份状态。`combo_subkernel_meta[1]` 的轴名第 0 项是 `x3`，
`combo_grid_meta['subkernel_grids'][1]` 则是 `[(199, 'X5BLOCK_1')]`。

`extract_runtime_blocks_from_cfg()` 按签名需要的名字提取参数。候选 `c0` 包含 `X3BLOCK_1=3984` 和
`X3BLOCK_SUB_1=3984`，缺少 `X5BLOCK_1`，结果只有成员 0 的 `(256,)`。试运行把这组值作为位置参数
追加到 launcher 调用，因成员 1 的 block 参数缺失而报错。

[metadata 的轴名与序号](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L1980-L2012)
· [候选配置按槽位取分块名](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/runtime/tile_generator.py#L137-L145)
· [签名参数](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton_combo_kernel.py#L559-L574)
· [提取运行时参数](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/runtime/triton_heuristics.py#L3807-L3820)
· [ComboKernel 试运行分派](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/runtime/combo_subkernel_autotune.py#L492-L508)
· [运行时调用 launcher](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/runtime/triton_heuristics.py#L1466-L1488)

## 5. `!51001` 的三步修复

生产改动集中在 `torch_npu/_inductor/codegen/triton.py`。

1. **迁移分块轴。** `_apply_guarded_expansions()` 让展平轴接替已移除的 split 轴，清除旧轴的分块标记，
   按轴名去重，并重新编号 `split_order`（grid 维度）与 `tiling_order`（块内维序）。多个旧 split 轴映射到
   同一展平轴时，grid 只对它分块一次。
2. **清空旧的 grouped autotune 计划。** 这个计划用于按动态尺寸选择分块，缓存了展平前的轴名和运行时 block 参数。
   应用展平后，将 `grouped_autotune_meta` 设为 `None`，从当前活动轴生成普通 autotune metadata。
3. **把展平轴的 mask 用于派生地址。** `indexing()` 先确定块内形状，让可能延迟执行的展平有机会登记映射。
   收集 mask 时，凡是由展平轴派生的地址变量，都使用展平轴的 mask。例如写 `joined` 时，`x4` 和 `x5`
   都映射到 `x3_mask`，同一 mask 只加入一次。

[分块迁移与计划清理](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L3853-L3888)
· [mask 收集](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton.py#L5245-L5266)

<details>
<summary>逐行对照生产代码</summary>

行号对应提交 `13472e4cec`。`split_order` 决定分块轴对应的启动维度，`tiling_order` 决定块内坐标的维序。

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

</details>

## 6. 普通 kernel 也会出现同类错位

普通 kernel 和 ComboKernel 成员共用 `NPUIndexTritonKernel`。当展平移除了已选分块轴，普通 kernel 的
`GridNpu` 也可能解析到旧轴名。以下两张小图在 `master` `6ef85dc4bf` 上关闭 ComboKernel、使用默认 tiling 即可复现。
输入是连续 FP16 Tensor，形状为 `[4, 5, 126, 83]` 和 `[4, 7, 105, 99]`。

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

原始 `mean + cat` 图关闭 ComboKernel 后，生成代码保留 `z0, y1, x2, r3` 四个下标，仍沿原分块轴
`z0` 使用 `Z0BLOCK`，因此这张图在修复前也能跑通。

## 7. 回归测试的断言

| 验证路径 | 测试直接断言 |
| --- | --- |
| `mean + cat`，ComboKernel 开 | 三个输出与 eager 一致。恰有一个带坐标变换标记的 kernel。检查 `X3BLOCK_1` 起点、块内循环上限、`x3_mask` 条件及指定 load 和 store 的 mask。 |
| `mean + cat`，ComboKernel 关 | 三个输出与 eager 一致。 |
| 普通逐元素、规约 | 与 eager 做零容差数值比较。至少一个 kernel 同时包含 `GridNpu` 和坐标变换标记。 |

[ComboKernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_combo_kernel_codegen.py#L434-L476)
· [普通 kernel 回归源码](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/test/_inductor/test_unified_axis_codegen.py)

两个回归都以 `dynamic=False` 编译，ComboKernel 成员还显式关闭 grouped autotune。当前回归覆盖了
分块轴迁移和静态访存 mask，已有 grouped autotune 计划的普通动态 kernel 在展平后的行为仍缺少定向覆盖。
[ComboKernel 成员构造](https://gitcode.com/Ascend/pytorch/blob/13472e4cec8bd69652becc4ffecc22c2eb4005f9/torch_npu/_inductor/codegen/triton_combo_kernel.py#L61-L69)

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

在 `torch-learn` 根目录运行同一个 forward。第一条只运行 CPU eager，后两条分别开启和关闭 ComboKernel，
在 NPU 上比较静态 `torch.compile` 的三个输出。开启时同时保存融合日志和生成代码。
[复现脚本](../../../scripts/repro/npu_unified_axis_mean_cat.py)

```bash
python scripts/repro/npu_unified_axis_mean_cat.py
TORCH_COMPILE_DEBUG=1 TORCH_LOGS=output_code,fusion \
    python scripts/repro/npu_unified_axis_mean_cat.py --device npu --compile
python scripts/repro/npu_unified_axis_mean_cat.py --device npu --compile --no-combo
```

2026-12-04 的 NPU 验证使用 Ascend 950PR、PyTorch `2.13.0+cpu`、torch_npu `2.13.0.dev20261129`、
Triton `3.6.0` 和 CANN `9.1.0`。基线和修复使用同一套 wheel，分别部署对应提交的
`torch_npu._inductor` Python 文件。复跑时可在 Ascend/pytorch 的目标 checkout 核对实际导入的文件。

```bash
loaded_triton=$(python -c 'import inspect; from torch_npu._inductor.codegen import triton; print(inspect.getfile(triton))')
cmp torch_npu/_inductor/codegen/triton.py "$loaded_triton"
```

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| `mean + cat`，ComboKernel 开 | `4f57da690b`，试运行缺少 `X5BLOCK_1` | `5cad388aaa`，三个输出与 eager 一致，DSL 使用 `X3BLOCK_1` |
| `mean + cat`，ComboKernel 关 | `4f57da690b`，三个输出与 eager 一致 | `5cad388aaa`，三个输出与 eager 一致 |
| 普通逐元素、规约 | `6ef85dc4bf`，两图均无法解析 `x6` | `5cad388aaa` 的生产代码，两图均与 eager 逐元素一致 |

`5cad388aaa` 基于 `4f57da690b`，通过了 ComboKernel 回归和 47 项相关已有用例，覆盖 ComboKernel
代码生成、分块、索引位宽、动态 `cat` mask 和连续规约布局。普通 kernel 对照验证使用了该提交的生产代码。

PR 分支基于 `2e2122114e`。`d9e9b5fab2` 包含生产改动与 ComboKernel 回归，`13472e4cec` 增加普通
kernel 回归。最终在 `13472e4cec` 上用同一 NPU 环境复跑两项回归，均通过。
在 Ascend/pytorch checkout 中运行对应测试的命令如下。

```bash
PYTHONPATH=test python test/_inductor/test_combo_kernel_codegen.py \
    TestComboKernelNPU.test_reordered_mean_cat_uses_unified_split_axis
PYTHONPATH=test python test/_inductor/test_unified_axis_codegen.py
```

## 9. 2.10 的融合处理

2.10 的 PR !50311 在 `fuse_nodes_once()` 最后一次 `can_fuse()` 复查时传入 `is_reorder_round`。
PR !50500 撤回这处传参，复查恢复使用默认值 `False`，从而避开这次融合。
2.13 的调度器在复查时传入了该标志，!51001 在融合后的 codegen 阶段同步分块轴和 mask。

[2.10 PR !50311](https://gitcode.com/Ascend/pytorch/pull/50311)

[2.10 PR !50500](https://gitcode.com/Ascend/pytorch/pull/50500)

## 10. 同类问题排查清单

1. 将 launcher 签名与 `axis_names[split_axis[i]]` 逐项对应，并检查候选配置是否包含所需 block 参数。
2. 用同一根活动轴核对 grid、program 起点和块内循环，再确认每个 program 都从自己的起点计算索引。
3. 从派生坐标追到对应的展平轴，逐个核对 load 和 store 的 mask，检查尾块是否同时受块长和全轴长度限制。
4. 普通 kernel 从 `GridNpu` 查 `runtime_block_arg_names`。若还有 grouped autotune 计划，核对它是否引用当前活动轴。
