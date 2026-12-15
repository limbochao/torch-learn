---
title: PR 51564 · Welford 整块掩码消减、条件复用与 A5 验证
---

# PR 51564 · Welford 整块掩码消减、条件复用与 A5 验证

[PR 51564][pr] 让 Inductor 生成的循环 Welford 代码少做重复的样本有效性判断。
Welford 的更新公式、合并算法和分块选择都沿用基线。改动集中在两个地方。

- **整块时消除判断。** 编译时能证明每个位置都有效，就省去归约轴的边界比较和三次新旧状态选择。
- **仍需判断时复用条件。** 多轴归约每轮只构造一次有效性条件，交给均值、中心平方和与计数共同使用。

[整体思路](#design) · [完整 kernel 对照](#dsl-diff) · [改动文件](#implementation) · [逐项对照 DSL](#dsl-numels) ·
[独立 PR 回归](#regression) · [11 例设备耗时](#a5-results) · [后端产物](#adapter-diff) ·
[优化方向](#full-path) · [联合对照](#a5-comparison)

<a id="design"></a>

## 整体思路

### 为什么读取时有了掩码，更新时还要再判断

循环 Welford 把参与统计的维度（R 轴）分块，每轮读一块。块内每个位置（lane）跨轮维护一组状态
`(mean, m2, weight)`，分别表示均值、相对均值的平方差之和与有效样本数。
掩码是标记每个位置是否有效的布尔条件。每轮先算出候选新状态，再按掩码决定接受新状态还是保留旧状态。
循环结束后，才把各位置的状态合并成最终结果。
[循环更新][update] · [合并公式][merge]

以 [`torch.var_mean(x, dim=(0, 2), correction=0)`][var-test] 为例。输入形状为 `(16, 8, 257)`，
固定中间一维的一个下标，每个输出要统计 `16 × 257` 个样本。独立 PR 的 A5 对照选中 `16 × 64` 的块。
前四轮处理列 0 到 255，第五轮覆盖列 256 到 319，只有索引 256 有效。

从 16 行里取一行，跟踪每块的前两个位置。假设它们前四轮都读到 5，旧状态都是 `(5, 0, 4)`。
第五轮，索引 256 恰好存了一个零，索引 257 已经越界。`tl.load` 对后一个位置按 `other=0.0` 补零。

<figure>
  <a href="assets/welford-pr51564/tail-mask.svg">
    <img src="assets/welford-pr51564/tail-mask.svg"
         alt="第五轮索引 256 的真实零把状态更新为 (4, 20, 5)，索引 257 的补零让状态保持 (5, 0, 4)。">
  </a>
  <figcaption>图 1　每个小格代表一列。第五轮每行只有第一格贡献样本，另外 63 格都保留旧状态。</figcaption>
</figure>

索引 256 对应的位置接收了第五个样本，均值变为 4，中心平方和为 `4 × (5 − 4)² + (0 − 4)² = 20`。
索引 257 对应的位置仍然只有四个样本。

这解释了同一个边界条件为什么用了两次。**读取时**，`tl.load` 的掩码防止访问越界地址。**更新时**，
`tl.where(valid, next, old)` 决定是否接受这个样本。只看加载后的数值，两个零无法区分。
三项状态必须对应同一批样本，因此三次选择使用完全相同的 `valid`。[基线访存条件][old-mask] · [基线状态更新][old-update]

### 哪些判断可以消除，哪些条件可以共享

基线在循环里逐位置比较 R 轴坐标和上界。多轴归约的 `reduction()` 把各轴掩码广播、相与、变形，
拼成一段条件表达式。`welford_reduce()` 遍历三个累加器，每次调用 `where_cond` 都把这段表达式写进
一个 `tl.where`。即使每轮都装满，生成的源码仍包含这些判断。[基线条件构造][old-cond]

1. **判定整块。** 对长度为已知正整数、参与分块且未跨程序实例切分的 R 轴，Inductor 写出[整除式][condition]。
   Triton 编译每个调优候选时，用该候选的实际块长逐轴取余。所有 R 轴都满足要求且余数都是 0，
   [R 轴掩码][mask]就可以写成全真。若也没有其他限制，[状态更新][where]直接接受三个候选值。
2. **复用条件。** 对有掩码的多轴循环归约，Inductor 把组合条件[写成一个临时变量][setup]。
   `mean`、`m2`、`weight` 分别用它选择新旧值。下一轮坐标变了，条件也要重算。这个优化不依赖整除判定成功。

下面两例都只有 R 轴边界条件。`32 × 512` 按 `32 × 512` 分块时，两轴都整除，直接采用三个新值。
`16 × 257` 按 `16 × 64` 分块时，最后一轮有越界位置，仍需三次选择。
沿图中的箭头看，基线把同一表达式写了三遍。尾块路径把结果存入 `valid`，每轮只生成一次，供三项状态共用。

<figure>
  <a href="assets/welford-pr51564/state-updates.svg">
    <img src="assets/welford-pr51564/state-updates.svg"
         alt="基线内联三份条件。全是整块时直接取三个新值。有尾块时每轮一份 valid 供三个 tl.where 共用。">
  </a>
  <figcaption>图 2　按代入块长后的源码统计每轮的状态选择。图中省略了 tl.where 的新旧值参数，首次采样初始化另算。</figcaption>
</figure>

**整除判定覆盖整个分块方案。** 257 列用例只有第五轮存在越界位置，前四轮的生成代码也保留了边界判断。
把前四轮和最后一轮拆开是[后续优化方向](#full-path)。即使 R 轴全部整除，额外的 `_load_mask` 也可能排除部分样本，
仍须保留状态选择。只有满足[布局要求][guard]的整行条件才可以移到合并之后。

### 哪些判断在设备上真的少了

源码少写两份条件，设备能省多少，取决于后端编译后还剩哪些操作。性能分支上，8192 列 LayerNorm 的整块读取
从动态长度拷贝变成固定宽度拷贝，少了三处分支。`var_257` 选中 `16 × 128`，开启和关闭优化时后端都已复用条件，
后端中间表示 `.ttadapter` 逐字节相同。[选中分块的编译产物](#adapter-diff) · [设备时间](#a5-results)

独立 PR 在 A5 上通过 **15 项回归**。在性能分支上固定分块后，11 例中有 4 例减少边界分支，
1 例简化有效行数计算，6 例的 `.ttadapter` 逐字节相同。**11 例都未测到可确认的单次 forward 加速。**

以 8192 列 LayerNorm 为例，标量处理时间减少 **9.6540 µs**，整核配对节省量为 **−0.1440 µs**，
95% 置信区间覆盖零。另一次实验同时切换计数方式和统计量合并算法，完整整块路径节省 **19.4045 µs**。
这部分收益不能单独归给掩码简化。

<a id="dsl-diff"></a>
<a id="dsl-tail"></a>

## 257 列 var_mean 的完整 kernel DSL 对照

以 `torch.var_mean(x, dim=(0, 2), correction=0)` 为例，从读取输入跟到写出均值和方差。
连续 FP32 输入形状为 `(16, 8, 257)`，每个输出统计 `16 × 257 = 4112` 个样本。
A5 上两版都只生成一个 `triton_red_fused_var_mean_0`。PR 选中 `R2BLOCK_SUB=16`、`R1BLOCK_SUB=64`，
列方向要走五轮，正好能看到尾块保护和条件复用。

**读这段代码时，先找到 `tmp0 = tl.load`，再看它后面的三项状态更新。** 修改前，三条状态选择
各自把同一段 328 个字符的表达式写进 `tl.where` 的首参数。修改后，三个状态都引用本轮的 `tmp2_valid`。
加载地址、候选状态的计算、循环后的合并以及两个输出的写回都相同。

行号沿用 A5 采集的两份 `var-257.py`。修改前为 `c3e87d8f2a`，修改后为 `66509503e5`，
代码生成器分别与独立 PR 的基线和最终提交一致。[采集版本与分块记录](#regression)
这里的 `16 × 64` 用于解释生成代码。后文[性能分支的同形状用例](#adapter-diff)选中 `16 × 128`，
前后两份 `.ttadapter` 逐字节相同。源码中表达式从三份变成一份，不能直接换算成设备耗时。

| 读取顺序 | 修改前 | 修改后 | 对照要点 |
| --- | ---: | ---: | --- |
| 编译入口与签名 | 57–81 | 57–81 | `R2BLOCK_SUB`、`R1BLOCK_SUB` 都是 `tl.constexpr` |
| [轴长与循环](#dsl-numels) | 82–90 | 82–92 | 增加两个轴长常量，保留块长参数 |
| [外层行边界](#dsl-guards) | 87 | 89 | `x0` 只遍历有效行，本例没有独立的 `x0_mask` |
| [边界比较与读取](#dsl-load) | 91–98 | 93–100 | 两个轴掩码增加整除分支，`tl.load` 不变 |
| [组合有效性条件](#dsl-valid) | 内联在 102–104 | 101–110 | 将重复表达式移到本轮第一次使用之前 |
| [候选状态与选择](#dsl-update) | 99–104 | 111–116 | 保留首次采样处理，三项更新共用条件 |
| [统计量合并与写回](#dsl-store) | 105–113 | 117–125 | 分别写出均值和方差 |

### 完整差异

下方从 `async_compile.triton` 的入口一直到调用结束。`-` 只属于修改前，`+` 只属于修改后，
其余行两版共用。所有长行保留生成时的格式，可横向滚动。[单独复制两版源码](#dsl-source) · [逐项解读](#dsl-numels)

```diff
--- master/var-257.py
+++ mask/var-257.py
@@ -57,57 +57,69 @@
 triton_red_fused_var_mean_0 = async_compile.triton('triton_red_fused_var_mean_0', '''
 import triton
 import triton.language as tl

 from torch._inductor.runtime import triton_helpers, triton_heuristics
 from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
 from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

 import torch
 import torch_npu
 if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
     torch_npu.npu._initialized = True
 from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
 from torch_npu._inductor.runtime import triton_helpers
 from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

 @triton_heuristics.reduction(
     size_hints={'x0': 8, 'r2': 16, 'r1': 257},
     reduction_hint=ReductionHint.DEFAULT,
     filename=__file__,
     triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
     inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
 )
 @triton.jit
 def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
+    r2_numel = 16
+    r1_numel = 257
     x0_offset = tl.program_id(0) * X0BLOCK
     base_r2= tl.arange(0, R2BLOCK_SUB)
     loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
     base_r1= tl.arange(0, R1BLOCK_SUB)
     loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
     for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
         tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
         for loop_r2 in range(loops_r2):
             r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
-            r2_mask = r2 < r2_numel
+            r2_mask = tl.full(r2.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r2 < r2_numel
             for loop_r1 in range(loops_r1):
                 r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
-                r1_mask = r1 < r1_numel
+                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                 tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
+                if not (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0):
+                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
+                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
+                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
+                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
+                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
+                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
+                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                 tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                 tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                 tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
-                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
-                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
-                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
+                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
+                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
+                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
         tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
         tmp2 = triton_helpers.promote_to_tensor(tmp3)
         tmp6 = triton_helpers.promote_to_tensor(tmp4)
         tmp7 = triton_helpers.promote_to_tensor(tmp5)
         tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
         tmp8 = tl.full([1], 4112.0, tl.float32)
         tmp9 = (tmp6 / tmp8)
         tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
 ''', device_str='npu')
```

<a id="dsl-source"></a>

<details markdown="1">
<summary>修改前 · c3e87d8f2a · 单独查看或复制完整 DSL（第 58–112 行）</summary>

```python
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.reduction(
    size_hints={'x0': 8, 'r2': 16, 'r1': 257},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r2= tl.arange(0, R2BLOCK_SUB)
    loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
            r2_mask = r2 < r2_numel
            for loop_r1 in range(loops_r1):
                r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
                r1_mask = r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
                tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
        tmp2 = triton_helpers.promote_to_tensor(tmp3)
        tmp6 = triton_helpers.promote_to_tensor(tmp4)
        tmp7 = triton_helpers.promote_to_tensor(tmp5)
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
        tmp8 = tl.full([1], 4112.0, tl.float32)
        tmp9 = (tmp6 / tmp8)
        tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
```

</details>

<details markdown="1">
<summary>修改后 · 66509503e5 · 单独查看或复制完整 DSL（第 58–124 行）</summary>

```python
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.reduction(
    size_hints={'x0': 8, 'r2': 16, 'r1': 257},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'x0_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_var_mean_0', 'mutated_arg_names': [], 'backend_hash': 'E15689D5CC4390DF149F37F563F376CE09D138FAC206888B9D6337552A3CC2CF', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r2', 'r1'], 'axis_static_values': (('x0', 8), ('r2', 16), ('r1', 257)), 'low_dims': {2}, 'num_load': 1, 'num_store': -1, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    r2_numel = 16
    r1_numel = 257
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r2= tl.arange(0, R2BLOCK_SUB)
    loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        tmp2_mean = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_m2 = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        tmp2_weight = tl.zeros([R2BLOCK_SUB* R1BLOCK_SUB], tl.float32)
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
            r2_mask = tl.full(r2.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r2 < r2_numel
            for loop_r1 in range(loops_r1):
                r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
                if not (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0):
                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
        tmp2 = triton_helpers.promote_to_tensor(tmp3)
        tmp6 = triton_helpers.promote_to_tensor(tmp4)
        tmp7 = triton_helpers.promote_to_tensor(tmp5)
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
        tmp8 = tl.full([1], 4112.0, tl.float32)
        tmp9 = (tmp6 / tmp8)
        tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
```

</details>

展开任一版本可看到传给 `async_compile.triton` 的完整 DSL，从 `import triton` 到第二次 `tl.store`。
下文逐项对照同一个 kernel。另用 [512 列整块](#dsl-full)解释编译器何时能消掉三次状态选择。

<a id="implementation"></a>

## PR 改了哪些文件

PR 从 Ascend/pytorch 的 [`530ca48d9d`][base] 出发，在 `perf/inductor-reduction-mask-where` 分支
用[一个提交 `7880f4412e`][commit] 修改 3 个文件，新增 194 行，删除 40 行。[完整差异][diff]

| 文件 | 变更 | 为什么改在这里 |
| --- | ---: | --- |
| [`torch_npu/_inductor/codegen/triton.py`][mask] | +115 / −40 | 这一层同时知道归约轴、分块参数和掩码来源，可以决定哪些比较可省、哪些条件可共享。 |
| [`test/_inductor/test_reduction_mask_codegen.py`][rules] | +44 | 直接构造轴和 kernel，覆盖调优器在设备上未必会选到的边界组合。 |
| [`test/_inductor/test_var_mean.py`][var-test] | +35 | 在 A5 上同时检查方差、均值和生成代码，防止数值正确但条件又被重复展开。 |

这两处修改提取自 [PR 51190][parent] 的[整除判定][proof-origin]和[条件复用][where-origin]。
独立 PR 沿用 master 的逐位置计数、统计量合并与分块选择，未引入原 PR 中的分块中心矩和循环展开。
[PR 50781 的分析][old]使用了更早的基线。同一批改动中的行级算术外提见 [PR 51565][rsqrt]。

### 为什么改在 Inductor 的代码生成层

`triton_helpers.welford_reduce` 收到的是已经加载的数值，无法从一个零反推出这个位置是否合法。
Inductor 生成代码时既知道各轴的索引范围，也知道掩码来自归约轴、外层行还是额外的载入条件。
因此它能在[生成轴掩码][mask]和[生成状态选择][where]时使用同一条[整除式][condition]，
同时单独核对每处还需要哪些保护。具体块长由 Triton 编译每个候选时代入。

## 从 DSL 看 `triton.py` 的改动

<a id="dsl-numels"></a>

### 1. 固定轴长，把块长留给调优器

**修改前 81–86 行，修改后 81–88 行。** 函数签名保留 `r2_numel` 和 `r1_numel`。
基线在循环次数公式中直接使用传入值，PR 在函数体开头把它们写成已知长度。

```diff
 def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
+    r2_numel = 16
+    r1_numel = 257
     x0_offset = tl.program_id(0) * X0BLOCK
     base_r2= tl.arange(0, R2BLOCK_SUB)
     loops_r2 = (r2_numel + R2BLOCK_SUB - 1) // R2BLOCK_SUB
     base_r1= tl.arange(0, R1BLOCK_SUB)
     loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
```

代入选中的分块，`loops_r2 = (16 + 16 - 1) // 16 = 1`，`loops_r1 = (257 + 64 - 1) // 64 = 5`。
签名里的 `R1BLOCK_SUB : tl.constexpr` 仍由候选指定。如果把块长也写成 257，列循环就只走一轮，
后面的整除判断也永远为真。[`codegen_static_numels()`][numels] 因此只给原本无需循环的轴同时写入轴长和块长。

原有 `_has_constant_axis_mask` 处理 persistent 归约，也就是在一个块内完成归约的路径。
循环归约可以沿同一根轴走多轮，轴长与单轮处理的长度可以不同。PR 在 `NPUIndexTritonKernel`
新增 `_welford_full_tiles_condition()`，给循环 Welford 单独生成判断。[已有规则][persistent]、[新增函数][condition]

```python
    def _welford_full_tiles_condition(self) -> str | None:
        if not self.optimize_mask or self.persistent_reduction:
            return None
        reduction = self.find_reduction_node()
        if not is_welford_reduction(getattr(reduction, "reduction_type", "")):
            return None

        checks = []
        for symbol in self.reduction_axis_list():
            axis = self.range_tree_nodes[symbol]
            length = V.graph.sizevars.simplify(axis.length)
            if (
                not axis.is_tiling_axis
                or axis.is_split_axis
                or not isinstance(length, (int, sympy.Integer))
                or length <= 0
            ):
                return None
            checks.append(f"{length} % {axis.name.upper()}BLOCK_SUB == 0")
        # Every R axis must divide exactly by the actual constexpr autotune tile.
        return " and ".join(checks) or None
```

**Inductor 生成源码时**，先确认已启用 `optimize_mask`，且走循环 Welford 路径。
每条 R 轴都要参与分块、长度为静态正整数，且没有跨 program（独立的 kernel 执行实例）切分。
任一条件不满足就返回 `None`。
条件满足时，生成器得到一段非空的表达式字符串，`if full_tiles:` 检查的是这段字符串能否写入源码。

**Triton 编译每组调优候选时**，候选指定的实际块长 `BLOCK_SUB` 已是编译期常量，才算出整除式的真假。
例如对 257 列输入，生成器可以写出整除式。选中 `R1BLOCK_SUB = 64` 时，`257 % 64 = 1`，
编译器会保留尾块路径。整除判断本身不需要在设备循环中反复执行。
如果生成源码时就在 [`filter_masks()`][filter] 中无条件删掉 R 掩码，同一份源码下的非整除候选就会失去尾块保护。

对于长度 `L`、块宽 `B` 的轴，若 `L = q × B`，最后一个块的最大索引为
`(q − 1) × B + (B − 1) = L − 1`。各轴都满足这个式子，整块内每一个坐标才都合法。
如果一条 R 轴还拆给多个 program，局部上界还要考虑分片起点和长度，
全轴整除不足以推出每片都整除。[循环次数][loops]、[分片上界][upper]

用规则测试里的 `32 × 3136` 代入两组示例分块，可以看出为什么必须逐轴取余。

| `R2BLOCK_SUB × R1BLOCK_SUB` | 逐轴判断 | 实际覆盖 |
| --- | --- | --- |
| `16 × 64` | `32 % 16 = 0`，`3136 % 64 = 0` | `2 × 49` 个整块，全部坐标有效。 |
| `16 × 128` | `32 % 16 = 0`，`3136 % 128 = 64` | `2 × 25` 个块，每组最后一块只有 64 列有效。 |

第二组若只看元素总数，`(32 × 3136) ÷ (16 × 128) = 49`，恰好是整数。
嵌套循环实际访问 50 个块。按总数判断会误删两个尾块的保护。

<details>
  <summary>展开看分块图 · 为什么两个半块不能合成一个整块？</summary>
  <p>外层循环每次固定 16 行，内层循环从第 0 列重新开始。两组各有一个只装了 64 列的尾块，
  它们分属不同的外层迭代。一次内层迭代不能用下一组的有效列填满当前组的空位。</p>
  <a href="assets/welford-pr51564/axis-tiles.svg">
    <img src="assets/welford-pr51564/axis-tiles.svg"
         alt="两组各 16 行。块宽 64 时每组有 49 个整块，块宽 128 时每组有 24 个整块和 1 个尾块。">
  </a>
</details>

<a id="dsl-load"></a>

### 2. 改变轴掩码的生成方式，保留读取地址

**修改前 91–98 行，修改后 93–100 行。** 对照两个嵌套循环。`r2_mask` 在外层生成，
`r1_mask` 在内层生成。PR 让两个掩码使用同一条整除式，`tl.load` 仍然接收 `r1_mask & r2_mask`。

```diff
         for loop_r2 in range(loops_r2):
             r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
-            r2_mask = r2 < r2_numel
+            r2_mask = tl.full(r2.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r2 < r2_numel
             for loop_r1 in range(loops_r1):
                 r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
-                r1_mask = r1 < r1_numel
+                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                 tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
```

在这个例子里，`16 % 16 == 0` 成立，`257 % 64 == 0` 不成立。两项合取为假，两个掩码都取
`else` 后的比较式。第五轮的 `r1` 覆盖 256 到 319，只有 256 小于 `r1_numel`。
此时 `tmp0` 每行的第一个位置从输入读取，剩下 63 个位置由 `other=0.0` 补零。[回看两个零的区别](#design)

地址中的 `x0` 是保留的输出维。输入步长（stride）为 `(2056, 257, 1)`，所以固定一个 `x0`，
每增加一行 `r2` 就跨过 `2056` 个元素。PR 未改变地址计算或 `tmp0` 到 `tmp1` 的变形。

`IterationRangesEntryNPUIndex._codegen_mask()` 遍历轴名和 `var_directions` 中的方向别名。
同一坐标参与不同方向的广播时会有 `r1`、`r1_1` 等名字，所有别名都要执行相同的判断。
PR 也把已有的静态向量外轴规则应用到它的别名。[掩码生成][mask]

整除时，`tl.full(r1.shape, True, tl.int1)` 仍保留轴的形状。例如上面 `r2` 的形状为 `[16, 1]`，
`r1` 的形状为 `[1, 64]`。相与后有 `16 × 64` 个位置。若只把 `r1_mask` 换成标量 `True`，
与 `[16, 1]` 的行条件相与就只剩 16 个位置，无法按数据布局直接展平成 1024 个位置。

<a id="dsl-valid"></a>

### 3. 把三次内联的有效性条件提取到当前循环

**修改前 102–104 行。** 先看均值这一行。`tl.where` 的第一个参数从 `tl.reshape` 开始，
一直到 `tmp2_mean_next` 前面才结束。接下来更新 `m2` 和 `weight` 时，基线把这段表达式又写了两遍。

```python
                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
```

**修改后 100–111 行。** 同一段操作放在 `tmp1` 生成之后、调用 `welford_reduce` 之前。
`if not` 里的判断只依赖轴长和编译期块长。257 列不能整除，因而保留以下掩码计算。

```diff
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
+                if not (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0):
+                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
+                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
+                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
+                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
+                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
+                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
+                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                 tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
```

`tmp2_valid_r2` 和 `tmp2_valid_r1` 分别恢复为 `[16, 1]` 和 `[1, 64]`，按位相与并广播后得到 `[16, 64]`。
最后一次 `tl.reshape` 把它展平成与 `tmp1` 一一对应的 1024 个布尔值。`tmp2_valid` 的缩进与循环层级很重要。
**复用发生在同一轮的三个状态之间。** 下一轮 `r1` 改变，`tmp2_valid` 必须跟着重算。

`reduction()` 先收集轴掩码和额外的 `_load_mask`。对于有掩码的多轴循环 Welford，
PR 用 `IndentedBuffer` 暂存将要写入 kernel 的代码，`mask_step` 返回生成的变量名。
其他路径继续返回表达式。用 `result_var` 作为前缀，能区分同一 kernel 中的不同归约。
[收集掩码][collect]、[创建临时变量][setup]

```python
        def mask_step(name, expr):
            if mask_setup is None:
                return expr
            var = f"{result_var}_{name}"
            mask_setup.writeline(f"{var} = {expr}")
            return var
```

生成器把每个轴的掩码恢复成对应的广播方向，逐元素相与，再按数据的排列顺序变形。
遇到额外的载入条件，最后再把它合入掩码。`str(var).startswith("r")` 和 `map(str, masks)`
让生成器在判断名字和拼接源码时也能处理编译器临时变量。归约后的结果继续携带外轴掩码。
[掩码变形][layout]、[结果掩码][result-masks]

能否跳过掩码计算取决于所有剩余条件。生成器在调用 `welford_reduce()` 前才插入
`mask_setup`。可做整块特化时，代码放在 `if not (整除条件)` 内。需要掩码时，在当前循环中构造一次，
下一轮随索引重新计算。[插入位置][emit]

```python
                if mask_setup:
                    if full_tiles:
                        self.compute.writeline(f"if not ({full_tiles}):")
                    with self.compute.indent(int(bool(full_tiles))):
                        self.compute.splice(mask_setup)
```

<a id="dsl-update"></a>

### 4. 区分首次采样和本轮是否有效

**修改前 99–104 行，修改后 111–116 行。** 下方按 `16 × 64` 代入整除式，只列出这组块长选择的分支。
为便于对齐，用 `tl.reshape(…)` 表示[上面那段完整的 328 字符表达式](#dsl-valid)。

```diff
  tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
  tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
  tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
- tmp2_mean = tl.where(tl.reshape(…), tmp2_mean_next, tmp2_mean)
- tmp2_m2 = tl.where(tl.reshape(…), tmp2_m2_next, tmp2_m2)
- tmp2_weight = tl.where(tl.reshape(…), tmp2_weight_next, tmp2_weight)
+ tmp2_mean = tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
+ tmp2_m2 = tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
+ tmp2_weight = tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
```

前两条 `tl.where(tmp2_weight == 0, ...)` 处理首次采样。它们只修正候选均值和候选中心平方和，
两版都保留。后面三条根据本轮的有效性选择新旧状态。PR 将首参数换成 `tmp2_valid`，
仍分别选择均值、中心平方和与计数。

回到[图 1](#design) 中第五轮的两个零。假设前四轮各读到 5，进入本轮时两个位置的状态都是 `(5, 0, 4)`。
此时 `tmp2_weight == 0` 为假，两个位置算出的候选状态相同。顺着三条 `tl.where` 读下去，区别出现在第一个参数 `tmp2_valid`。

| `r1` | `tmp1` 的来源 | `tmp2_valid` | 选择的分支 | 更新后的 `(mean, m2, weight)` |
| ---: | --- | --- | --- | --- |
| 256 | 输入中的 0 | `True` | `*_next` | `(4, 20, 5)` |
| 257 | `other=0.0` | `False` | 旧状态 | `(5, 0, 4)` |

每个输出有 1024 个 lane，前四轮都接受样本。第五轮每行只有列索引 256 有效。
因此 16 个 lane 的计数为 5，1008 个 lane 的计数为 4，
合计 `16 × 5 + 1008 × 4 = 4112`，正好等于 `16 × 257`。若把补零也纳入统计，计数会变成 5120。

**原始 DSL 中的分支。** 修改后第 114 行同时提供直接赋值和带掩码的选择。257 列用例取 `else` 分支。

```python
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
```

以下是 `where_cond` 的实际差异。`tval` 是候选新状态，`fval` 是进入本轮时的旧状态。[状态选择][where]

```diff
-            return TritonKernelOverrides.where(cond, tval, fval)
+            masked = TritonKernelOverrides.where(cond, tval, fval)
+            if full_tiles:
+                return f"{tval} if ({full_tiles}) else {masked}"
+            return masked
```

<a id="dsl-full"></a>

#### 对照 512 列整块，为什么能直接使用 `*_next`

再看独立 PR 的另一例，输入为 `(32, 64, 512)`，归约轴按 `32 × 512` 分块。`512 % 512 == 0` 和 `32 % 32 == 0` 同时成立。
代入块长后，读取地址和 `tl.load` 的参数保持原样，两个轴掩码变成全真。下面仍用 `tl.reshape(…)` 代指基线内联条件。

```diff
- r2_mask = r2 < r2_numel
+ r2_mask = tl.full(r2.shape, True, tl.int1)
- r1_mask = r1 < r1_numel
+ r1_mask = tl.full(r1.shape, True, tl.int1)
  tmp0 = tl.load(in_ptr0 + (r1 + 512*x0 + 32768*r2), r1_mask & r2_mask, other=0.0)

- tmp2_mean = tl.where(tl.reshape(…), tmp2_mean_next, tmp2_mean)
- tmp2_m2 = tl.where(tl.reshape(…), tmp2_m2_next, tmp2_m2)
- tmp2_weight = tl.where(tl.reshape(…), tmp2_weight_next, tmp2_weight)
+ tmp2_mean = tmp2_mean_next
+ tmp2_m2 = tmp2_m2_next
+ tmp2_weight = tmp2_weight_next
```

与 257 列的第 114 行对照，生成器只更换了整除式里的两个轴长。

```python
                tmp2_mean = tmp2_mean_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
```

代入本次块长，`if` 条件为真，取 `tmp2_mean_next`。第 101 行的 `if not (...)` 条件为假，
构造 `tmp2_valid` 的整段代码也随之跳过。`m2`、`weight` 同理。

<details markdown="1">
<summary>展开 512 列用例的原始 DSL 差异 · 修改前第 81–105 行，修改后第 81–117 行</summary>

```diff
--- master/var-512.py
+++ mask/var-512.py
@@ -81,3 +81,5 @@
 def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr2, x0_numel, r2_numel, r1_numel, X0BLOCK, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
+    r2_numel = 32
+    r1_numel = 512
     x0_offset = tl.program_id(0) * X0BLOCK
     base_r2= tl.arange(0, R2BLOCK_SUB)
@@ -91,15 +93,25 @@
         for loop_r2 in range(loops_r2):
             r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
-            r2_mask = r2 < r2_numel
+            r2_mask = tl.full(r2.shape, True, tl.int1) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else r2 < r2_numel
             for loop_r1 in range(loops_r1):
                 r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
-                r1_mask = r1 < r1_numel
+                r1_mask = tl.full(r1.shape, True, tl.int1) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else r1 < r1_numel
                 tmp0 = tl.load(in_ptr0 + (r1 + 512*x0 + 32768*r2), r1_mask & r2_mask, other=0.0)
                 tmp1 = tl.reshape(tmp0, [R2BLOCK_SUB* R1BLOCK_SUB])
+                if not (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0):
+                    tmp2_valid_r2 = tl.ravel(triton_helpers.promote_to_tensor(r2_mask))
+                    tmp2_valid_r2 = (tmp2_valid_r2 & tl.full([R2BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r2 = tmp2_valid_r2.reshape([R2BLOCK_SUB, 1])
+                    tmp2_valid_r1 = tl.ravel(triton_helpers.promote_to_tensor(r1_mask))
+                    tmp2_valid_r1 = (tmp2_valid_r1 & tl.full([R1BLOCK_SUB], True, tl.int1))
+                    tmp2_valid_r1 = tmp2_valid_r1.reshape([1, R1BLOCK_SUB])
+                    tmp2_valid = tmp2_valid_r2 & tmp2_valid_r1
+                    tmp2_valid = tl.broadcast_to((tmp2_valid), [R2BLOCK_SUB, R1BLOCK_SUB])
+                    tmp2_valid = tl.reshape(tmp2_valid, [R2BLOCK_SUB* R1BLOCK_SUB])
                 tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
                 tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                 tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
-                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
-                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
-                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
+                tmp2_mean = tmp2_mean_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
+                tmp2_m2 = tmp2_m2_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
+                tmp2_weight = tmp2_weight_next if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
         tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
```

</details>

<a id="dsl-store"></a>

### 5. 从合并结果跟到两个输出

**修改前 105–112 行，修改后 117–124 行，逐行相同。** 这里已经退出两个归约循环。
PR 改变了循环内判断样本是否有效的方式。循环结束后，两版仍用 `triton_helpers.welford` 合并各位置的状态。

```python
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
        tmp2 = triton_helpers.promote_to_tensor(tmp3)
        tmp6 = triton_helpers.promote_to_tensor(tmp4)
        tmp7 = triton_helpers.promote_to_tensor(tmp5)
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp2, None)
        tmp8 = tl.full([1], 4112.0, tl.float32)
        tmp9 = (tmp6 / tmp8)
        tl.store(out_ptr2 + (x0 + tl.arange(0, 1)), tmp9, None)
```

`tmp3` 是合并后的均值，经 `tmp2` 写入 `out_ptr0`。`tmp4` 是合并后的中心平方和，经 `tmp6` 除以
`4112.0` 得到方差，再经 `tmp9` 写入 `out_ptr2`。`tmp5` 是合并后的计数。这里 `correction=0`，
有效样本数由输入形状确定，因此除数直接写成 `16 × 257 = 4112`。若尾块补零误入统计，均值和中心平方和都可能出错。

**写入顺序和返回顺序如何对应？** 两版的外层 Python 调用也相同，修改前在 139–141 行，修改后在 151–153 行。

```python
            triton_red_fused_var_mean_0.run(arg0_1, buf0, buf3, 8, 16, 257, stream=raw_stream0)
            del arg0_1
        return (buf3, buf0, )
```

对照第 81 行的函数签名，`buf0` 对应 `out_ptr0`，`buf3` 对应 `out_ptr2`。返回 `(buf3, buf0)` 正好是 `(方差, 均值)`。

<a id="dsl-guards"></a>

### 6. 整除以后，哪些掩码仍要保留

**先看完整 kernel 中的行边界。** 修改前第 87 行和修改后第 89 行相同。

```python
    for x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
```

`min(..., x0_numel)` 已经把外层循环限制在有效输出行内。两版的 `tl.load` 都只合并 `r1_mask & r2_mask`，
两次写回的掩码参数都是 `None`。这个用例没有独立的 `x0_mask`，因此不能用它证明外层行掩码已经后移。

即使能把 R 轴的比较折叠为真，`reduction()` 还要检查剩余条件，才能让 `where_cond` 直接采用新值。
PR 给内部的 `welford_reduce()` 传入 `full_tiles` 和 `outer_mask`，把整行条件放到循环结束、
统计量合并并恢复形状之后处理。[条件判断][guard]、[结果处理][finalize]

| 剩余条件 | PR 的处理 | 理由 |
| --- | --- | --- |
| 仅有 R 轴边界 | 全部 R 轴整除时直接更新三个状态 | 每个位置都贡献有效样本。 |
| 还含纯外轴掩码 | 仅限连续多轴 `welford_reduce` 且无需重排，整块时合并后只将无效行的三项结果置零 | 同一行内所有样本的有效性一致。 |
| 有额外 `_load_mask` | 状态更新继续使用完整条件 | 有效的轴坐标也可能落在填充区，或不满足间接索引约束。 |
| 外轴掩码需要跟随数据重排，或归约轴分散 | 保留循环内选择，必要时对条件做相同的 `permute` | 当前规则只能在已证明的行布局上后移条件。 |

这里的连续性检查关注归约轴在访问顺序中是否相邻。即使输入张量本身连续，归约维度也可能隔着输出维。
合并已有统计量的 `welford_combine` 不走外轴条件后移。后移只处理统计结果，输入读取和输出写回
各自仍须满足地址边界。[布局判断][contiguous]、[访存掩码][indexing]

下面这段代码位于循环外。它逐个处理已合并的三个统计量，把整行选择从每轮每个位置移到每个输出行。
有尾块时，循环内已经按完整条件选过状态，合并结果直接沿用。

```python
        for result, reduced_value in zip(results, reduced):
            expanded = self.reduction_resize(reduced_value, dim)
            if outer_mask:
                # On full tiles every R lane participates. Mask whole output rows once.
                expanded = f"tl.where(({outer_mask}), {expanded}, 0.0) if ({full_tiles}) else {expanded}"
            self.post_loop_combine.writeline(f"{result} = {expanded}")
```

<details markdown="1">
<summary>补充 DSL · 有 x0_mask 时，行条件在哪里生效？</summary>

这里用[性能分支][perf-rev]的 `var_512` 对照掩码位置。该分支的 `on` 版本选中 `16 × 256`，
与上面独立 PR 的 `32 × 512` 分开看。第 107 行的读取仍有 `x0_mask`。

```python
                tmp0 = tl.load(in_ptr0 + (r1 + 512*x0 + 32768*r2), r1_mask & r2_mask & x0_mask, other=0.0)
```

第 147–150 行在合并后处理行条件，写回时仍把它传给 `tl.store`。

```python
        tmp1 = tl.where((x0_mask), tmp2.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp2.reshape([X0BLOCK_SUB, 1, 1])
        tmp5 = tl.where((x0_mask), tmp3.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp3.reshape([X0BLOCK_SUB, 1, 1])
        tmp6 = tl.where((x0_mask), tmp4.reshape([X0BLOCK_SUB, 1, 1]), 0.0) if (512 % R1BLOCK_SUB == 0 and 32 % R2BLOCK_SUB == 0) else tmp4.reshape([X0BLOCK_SUB, 1, 1])
        tl.store(out_ptr0 + (x0 + tl.arange(0, 1)), tmp1, x0_mask)
```

这几行展示行保护出现的位置。本次 `X0BLOCK_SUB=1`，64 行可以整除，`x0_mask` 最终为真。
`off_mask` 也保留了外层行条件处理。这个例子没有单独测量行掩码后移的耗时。

</details>

为什么额外载入条件不能这样后移？同一行里的位置可能有不同的有效性。
例如一行宽度和块长都是 4，`_load_mask` 只允许前两个位置参与，读到的值为 `[2, 4, 0, 0]`。
尽管 `4 % 4 == 0`，正确计数仍为 2，均值为 3。省掉载入条件对应的状态选择，计数就会变成 4，
均值变成 1.5。这也解释了为什么 `_codegen_mask()` 能简化 R 轴比较，`where_cond` 还要单独检查剩余条件。

对照[条件构造][layout]和[状态选择][guard]，以下用 `extra_mask` 代表额外载入条件，展示这种情况下的 DSL 等价写法。
这是按生成规则推导的示意，257 列实测用例没有这个额外条件。

```python
tmp2_valid = (tmp2_valid) & (extra_mask)
tmp2_mean = tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
tmp2_m2 = tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
tmp2_weight = tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
```

即使两个 R 轴都整除，`extra_mask` 仍可能只让一行中的部分位置参与统计。此时可复用 `tmp2_valid`，
三条更新仍须分别选择新旧值。[返回完整 kernel](#dsl-diff)

<a id="regression"></a>

## 两个测试文件分别防什么回归

### `test_reduction_mask_codegen.py` 检查生成规则

[第一个新增测试][rules] 构造 `r2=32`、`r1=3136` 的循环归约，断言返回的条件包含两条轴的整除式。
它同时检查 `r1_mask` 和 `r1_1_mask`，并检查生成器写入 `r1_numel = 3136` 后仍给调优器保留
`R1BLOCK_SUB`。随后将外层 R 轴改成切分轴或动态长度，两次都要求返回 `None`。

[第二个新增测试][reject] 分别关闭掩码优化、取消轴分块、设轴长为零、把归约改为 `sum`，
检查四种情况都退出特化。这样即使设备总是选中同一组分块，也能检查不满足条件时的行为。

### `test_var_mean.py` 检查数值和生成代码

[新增的参数化测试][var-test] 在 Ascend 950 上执行 `(16, 8, 257)` 和 `(32, 64, 512)` 两种 FP32 输入。
测试开启 Welford，关闭 persistent 归约与 FX 图缓存，使用 `torch.compile(dynamic=False, fullgraph=True)`。
`run_and_get_code` 同时返回计算结果和源码。方差与均值都要通过 eager 对照，
容差为 `atol=1e-5`、`rtol=1e-3`。

只比较输出无法发现重复生成条件的问题。测试确认使用 `GridNpu`，再从源码中提取实际临时变量名，
检查最终的 `tl.reshape` 只生成一次，并逐一检查三个状态都使用该变量。这样允许临时变量重新编号，
也允许整块分支先取 `*_next`。这一步检查 Triton 源码，最终编译保留了哪些操作还要看后端产物。

```python
            match = re.search(r"(?m)^ +((tmp\d+)_valid) = tl\.reshape\(", code)
            self.assertIsNotNone(match, code)
            valid, result = match.groups()
            self.assertEqual(code.count(f"{valid} = tl.reshape("), 1)
            for field in ("mean", "m2", "weight"):
                target = f"{result}_{field}"
                update = f"tl.where({valid}, {target}_next, {target})"
                self.assertRegex(code, rf"(?m)^ +{target} = (?:{target}_next if [^\n]+ else )?{re.escape(update)}$")
```

### A5 回归结果与复现

2026-12-12，Ascend 950，Python 3.11.15，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261212`，
Triton Ascend `3.6.0+dev20261210182109`。使用默认 NPU 后端，分别加载基线和独立提交的 `_inductor`。

在 A5 上复测 `7880f4412e`，**6 项掩码规则、2 项多轴设备测试、7 项已有循环 Welford 回归全部通过**。
其中新增 2 项规则测试和 2 个参数化设备用例。已有回归覆盖大均值输入的状态合并及旧版原始矩合并。
[已有回归][regression]

使用 PR 对应版本的 `torch_npu`，从 Ascend/pytorch 源码根目录运行下面的测试。

```bash
export PYTHONPATH="$PWD/test:$PWD/test/_inductor${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_welford_persistent_accuracy.py \
  test/_inductor/test_reduction_mask_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestLoopedWelfordAccuracy or TestReductionMaskCodegen or looped_multi_axis_welford_reuses_state_mask'
```

上文独立 PR 的 257 列和 512 列 DSL 及下表分块数据采自更新基线前的 `66509503e5`，对照基线为 `c3e87d8f2a`。
更新基线只新增 `.gitcode/opensource-repo-layout.yaml`，已比对两个版本的源码和测试，内容完全一致。
另用 [BestTilingRecorder][recorder] 在关闭 split reduction 的对照脚本中记录实际选中的配置。
基线与 PR 每种输入各生成一个 kernel，PR 在两种配置下都仅生成一次最终 `tmp2_valid = tl.reshape(...)`。

| 输入形状 | 选中的 `R2BLOCK_SUB × R1BLOCK_SUB` | 对应路径 |
| --- | --- | --- |
| `(16, 8, 257)` | `16 × 64` | `257 % 64 = 1`，第五块每行只有一列有效。三条更新复用条件。 |
| `(32, 64, 512)` | `32 × 512` | 两轴均整除，状态直接采用 `*_next`。 |

这里的块长由当次调优选出，回归只检查条件复用和数值。下文的性能分支对两个输入分别选中
`16 × 128` 和 `16 × 256`。两组实验分别回答生成代码是否正确、后端保留了哪些优化。

**还可以补两类回归。** 新增测试没有直接断言外轴条件后移的边界。可以构造归约轴相邻、最后一组有无效行
的用例，检查整块路径只在合并后按行选择。再给同一形状加上逐元素的 `_load_mask`，
检查循环内三项状态都保留选择，并核对有效样本计数。

<a id="a5-results"></a>

## A5 固定分块对照中，掩码优化节省多少设备时间

2026-12-14 的性能实验使用 [`perf/welford_upper_4096` 的 `4f2f9c8862`][perf-rev]。
该分支已通过[整块掩码消减][p3]和[多轴条件复用][p4]引入对应功能，`7880f4412e` 本身不在其提交历史里。
例如，分支还支持将部分单轴行向量化归约的行掩码后移，独立 PR 将这条规则限制在多轴。
下表衡量**分支上掩码优化的增量**，独立提交相对 master 的设备加速仍待直接测量。[分支判断][branch-guard]

在 NPU_A5 的 `pta_213_case` 环境中，取 [NPU 性能脚本][perf-script] 的 9 个用例，另补 2 例多轴 `var_mean`。
`on` 为分支原实现。`off_mask` 关闭 [R 轴掩码常量化][branch-mask]、[状态直接取新值][branch-where]和[多轴条件复用][branch-share]。
两版都开启 Welford、行级算术外提与整块统计，分块和启动参数固定为 `on` 的选择。

每次 forward 对设备 kernel 的 `Duration(us)` 求和，排除编译和主机耗时。
**配对节省量 Δ** 取同一输入下 72 组 `off_mask − on` 的中位数，正数表示省时。
表中 LN 指 LayerNorm，`.ttadapter` 是 Ascend 后端的中间表示。仅比较选中分块的产物。

| 用例 | 选中 kernel 的 `.ttadapter` 变化 | 关闭 µs | 开启 µs | Δ µs | Δ 的 95% 区间 µs |
| --- | --- | ---: | ---: | ---: | ---: |
| LN 8192 | 少 3 处边界分支 | 373.7580 | 373.9060 | −0.1440 | [−0.5540, +0.3130] |
| `batchnorm` | 少 2 处分支 | 5.3245 | 5.3730 | −0.0545 | [−0.1125, +0.0400] |
| `instancenorm` | 少 2 处分支 | 21.1480 | 21.1715 | −0.0180 | [−0.1385, +0.0830] |
| `var_512` | 少 1 处分支和 1 次逻辑或 | 5.8195 | 5.7940 | +0.0225 | [−0.0320, +0.0860] |
| LN 8976 | 各少 1 次行数上、下界计算 | 6.6690 | 6.6490 | +0.1325 | [−0.0370, +0.1925] |
| LN 4544 | 相同，后端已消去比较 | 7.4740 | 7.4230 | −0.0540 | [−0.2240, +0.0990] |
| `groupnorm_large` | 归约和逐元素两个 kernel 均相同 | 7.5480 | 7.5840 | −0.0495 | [−0.1630, +0.0595] |
| LN 5036 | 相同，尾块有 940 列 | 14.4230 | 14.4055 | +0.0190 | [−0.0355, +0.0940] |
| LN 8191（`tail_block`） | 相同，尾块有 1023 列 | 498.8705 | 498.2210 | +0.0665 | [−1.0950, +1.4650] |
| `full_reduction` | 相同，R 轴按 program 切分 | 3.0745 | 3.0590 | −0.0030 | [−0.0220, +0.0040] |
| `var_257` | 相同，后端已复用条件 | 4.8000 | 4.8045 | −0.0030 | [−0.0155, +0.0070] |

关闭、开启两列各取设备时间中位数，直接相减可能与配对 Δ 不同。表中 11 个区间都包含零。
GroupNorm 的耗时包括归约与逐元素两个 kernel。按文件逐字节核对，12 对中有 7 对相同。
LN 8191 与 eager 对照时有元素超出容差，该例只引用编译和计时结果。
[设备明细][device] · [分块、哈希和操作计数][adapter] · [采样与精度说明](#a5-comparison)

<a id="adapter-diff"></a>

## 哪些掩码工作从 `.ttadapter` 中消失了

下表比较 `off_mask → on`。各列给出整个 `.ttadapter` 文件中**静态操作的净减少数**，每处只数一次。
`cmpi` 做整数比较，`scf.if` 是条件分支，`fill` 填充缓冲区，`subview` 取内存子区域，
`extract_slice` 截取张量的有效范围。

| 用例 | `cmpi` | `scf.if` | `fill` | `subview` | `extract_slice` | 变化位置 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LN 8192 | 1 | 3 | 3 | 7 | 1 | 输出循环的输入、权重、偏置和写回 |
| `batchnorm` | 2 | 2 | 2 | 5 | 1 | 统计、输出各一次输入读取，另有输出写回 |
| `instancenorm` | 2 | 2 | 2 | 5 | 1 | 首块之后的统计循环和输出循环 |
| `var_512` | 2 | 1 | 1 | 2 | 0 | 两轴长度检查及合并条件的 1 条 `arith.ori` 一起消失 |
| LN 8976 | 0 | 0 | 0 | 0 | 0 | 少 1 条 `arith.minsi` 和 1 条 `arith.maxsi`，仍须保护尾行 |

LN 8976 说明整列有效时仍可能有无效行。199 行按每块 2 行处理，最后一块只有 1 行。
原先额外把有效行数限制在 0 到 2 之间的操作被消除，但第 27 行仍要比较行数是否小于 2，
第 31–32 行的读和第 88 行的写仍保留 `?×8976` 的动态行数。直接去掉这些掩码可能越界。

### LN 8192 从动态长度拷贝到固定宽度拷贝

输入是 `4 × 2048 × 8192` 的 FP32 张量，每块处理两行、每行 4096 列。
[选中产物][adapter] 中关闭和开启版本的 SHA-256 前缀分别为 `783a50dd`、`9c3ccabd`。
开启时，DSL 中的 R 轴条件可以在编译时确定。

```python
                r2_mask = tl.full(r2.shape, True, tl.int1) if (8192 % R2BLOCK_SUB == 0) else r2 < r2_numel
                tmp7 = tl.load(in_ptr0 + (r2 + 8192*x1 + 16777216*y0), r2_mask & x1_mask, other=0.0)
```

关闭优化时，`.ttadapter` 第 96 行开始输出循环。第 103–113 行先算出有效列数 `%47`，
再决定是否补零，并按有效列数复制输入。类型中的 `?` 表示运行时才能确定的长度。

```mlir
          %44 = arith.addi %41, %c4096 : index
          %45 = arith.maxsi %41, %c8192 : index
          %46 = arith.minsi %44, %45 : index
          %47 = arith.subi %46, %41 : index
          %48 = arith.cmpi slt, %47, %c4096 : index
          scf.if %48 {
            linalg.fill ins(%cst_3 : f32) outs(%alloc_20 : memref<2x4096xf32>)
          } {hivm.unlikely_condition}
          %subview = memref.subview %reinterpret_cast_19[0, 0] [2, %47] [1, 1] : memref<2x4096xf32, strided<[8192, 1], offset: ?>> to memref<2x?xf32, strided<[8192, 1], offset: ?>>
          %subview_21 = memref.subview %alloc_20[0, 0] [2, %47] [1, 1] : memref<2x4096xf32> to memref<2x?xf32, strided<[4096, 1]>>
          memref.copy %subview, %subview_21 : memref<2x?xf32, strided<[8192, 1], offset: ?>> to memref<2x?xf32, strided<[4096, 1]>>
```

把两次迭代的列偏移 `%41` 代入上面的表达式，可以直接看出为什么分支永远不成立。

| `%41` | `%44 = 起点 + 4096` | `%45 = max(起点, 8192)` | `%46 = min(%44, %45)` | `%47 = %46 - 起点` | `%48` |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4096 | 8192 | 4096 | 4096 | 假 |
| 4096 | 8192 | 8192 | 8192 | 4096 | 假 |

开启后，第 103 行直接复制 `2×4096` 的输入。行跨度仍为 8192，起始地址仍随行和列偏移变化。

```mlir
          memref.copy %reinterpret_cast_19, %alloc_20 : memref<2x4096xf32, strided<[8192, 1], offset: ?>> to memref<2x4096xf32>
```

- 输入、权重和偏置共用第 107 行的 `%48`。原第 108、117、126 行各有一处 `scf.if`。
  开启后，第 103、107、111 行直接复制，每次少构造源和目的两个子视图，合计少 6 处。
- 写回时，原第 142–144 行截取有效输出，再写入目的子视图。开启后第 122 行直接写整块，
  又少 1 处 `subview` 和 1 处 `extract_slice`。
- 两版都保留 5 处 `memref.copy`。整块上原来的 3 处条件填充都不会执行。
  **省下的是长度计算、条件控制和动态切片，不能按少执行 3 次填充或少读 3 块数据估算收益。**

### 标量时间少了 9.6540 µs，为什么整核没有快这么多

LN 8192 的 profiler 结果如下。前两列为各版本中位数，Δ 单独对 72 组配对差取中位数，
所以不一定等于前两列直接相减。单位均为 µs。

| 指标 | `off_mask` | `on` | 配对 Δ | Δ 的 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| AIV 标量处理 `aiv_scalar_time` | 30.0785 | 20.3585 | **+9.6540** | [+9.5680, +9.7945] |
| AIV 向量计算 `aiv_vec_time` | 88.5680 | 88.4625 | +0.0490 | [−0.0270, +0.1855] |
| AIV 数据搬入 `aiv_mte2_time` | 341.1530 | 341.5170 | −0.5325 | [−0.9830, +0.3130] |
| 设备 kernel `Duration` | 373.7580 | 373.9060 | **−0.1440** | [−0.5540, +0.3130] |

AIV 是向量核。标量控制、向量计算和数据搬入可以并行，三个时间不能相加。
边界控制减少与标量时间下降吻合。搬入时间仍约 341 µs，接近整核的 374 µs，输入和输出的有效数据量也未减少。
这支持“部分标量工作与搬运重叠”的解释。仅凭这些指标还不能确定每条指令的耗时或证明带宽已饱和。

其他用例也要区分这两个指标。`instancenorm` 和 `var_512` 的标量时间分别节省
**0.1520 µs** 和 **0.2220 µs**，对应设备总时间差为 −0.0180 µs 和 +0.0225 µs。
`batchnorm` 虽然少了两处条件分支，标量差 +0.0315 µs 的区间仍包含 0。

### 为什么另 6 例的文件相同

| 用例 | 关闭和开启 51564 时观察到的现象 |
| --- | --- |
| LN 4544、`groupnorm_large` | R 可整除。`.ttir` 的 `arith.cmpi` 分别从 1、2 处变成 0，到了 `.ttadapter` 两版均已消除 |
| LN 5036、8191 | R 不能整除。最后一块分别有 940、1023 列有效，两版都必须处理尾块 |
| `full_reduction` | R0 是切分轴，即使 8192 可被 1024 整除也不通过整块判断，DSL 就相同 |
| `var_257` | 257 列按 128 分成 128、128、1。DSL 复用条件，编译器在两版中也都复用了同一条件 |

性能分支对 `var_257` 选中 `16 × 128`，列方向分为 `128 + 128 + 1`。
关闭时三个 `tl.where` 分别内联了条件，开启时先算 `tmp1_valid` 再复用。
两版 `.ttir` 第 58 行都只有一次 `arith.andi` 生成 `%tmp0_48`，第 70–72 行都使用它。

```mlir
        %tmp1_mean_57 = arith.select %tmp0_48, %tmp1_mean_next_56, %tmp1_mean : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc100)
        %tmp1_m2_58 = arith.select %tmp0_48, %tmp1_m2_next, %tmp1_m2 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc101)
        %tmp1_weight_59 = arith.select %tmp0_48, %new_weight, %tmp1_weight_39 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc102)
```

上面三个选择分别更新均值、M2、计数。共用条件后，仍要分别选出三个状态的值。
两版 `.ttir` 全文都含 9 处 `arith.select`，`.ttadapter` 都含 6 处。
两份 `.ttadapter` 的 SHA-256 均以 `4603e3ec` 开头，逐字节相同。
这说明本例没有通过显式复用再省掉两次设备判断。

多轴整块的 `var_512` 则连两个轴的边界条件都可以去掉。
它的两个归约轴分别满足 `32 % 16 == 0` 和 `512 % 256 == 0`。原第 58–61 行的两个比较、
一次逻辑或和一个分支被消除，输入拷贝从动态的 `1×?×?` 变为固定的 `1×16×256`。

<a id="full-path"></a>

## 为什么 19.4045 µs 只能归给完整整块路径

在这个分支，[整块判定][branch-full]还决定[是否使用统一计数和分块中心矩][moments]。所有位置每轮都有效时，
各位置的计数相同，可以用一个标量记录已处理的块数。单 R 轴的行向量化路径还会先在块内求均值和 M2，
然后逐行合并。以 LN 8192 为例，原来跨块保留的均值、M2 和计数各为 `[2,4096]`，
现在均值和 M2 各为 `[2,1]`，计数是一个标量。即使在主实验中切到 `off_mask`，这种统计方式仍然生效。

补充对照 `off_full_path` 让 `_welford_full_tiles_condition()` 直接返回 `None`。
这会同时改变静态 R 长度生成、掩码、计数和部分用例的合并方法，保留多轴条件命名。
以下是独立配对测量，`on` 的采样与主表不同。时间均为 µs。

| 用例 | 关闭整块路径 | 开启整块路径 | 配对 Δ | Δ 的 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| LN 8192 | 393.5000 | 374.0720 | **+19.4045** | [+18.4775, +20.2560] |
| `batchnorm` | 7.7790 | 5.3925 | **+2.2575** | [+2.1935, +2.4175] |
| `instancenorm` | 26.9775 | 20.8530 | **+6.1200** | [+5.9685, +6.3625] |
| `var_512` | 10.4435 | 5.8080 | **+4.6585** | [+4.5835, +4.6815] |
| LN 4544，固定每块 1 行 | 15.6575 | 57.5880 | **−41.9555** | [−42.1365, −41.8235] |

这组数据支持优先研究统计方法与分块的配合。它不能单独量出统一计数、分块合并或 51564 各自占多少。
尤其是 LN 4544，关闭整块路径后每块 2 行超出片上缓冲区（UB）容量，补测把两侧都固定为 1 行。
分支正常选中 2 行时为 **7.4230 µs**。不能把 1 行配置的回退外推到默认分块，也不能用 2 行对 1 行估算 PR 收益。

### 下一步优先验证什么

1. **先检查整块路径的分块选择。** 对 LN 4544 单独核对 1 行、2 行的 UB 占用和实际搬运方式。
   同配置可编译时，分别切换统一计数和分块合并，保留自动选优结果作参照。现有数据还无法解释 1 行配置慢的具体原因。
2. **对 LN 8192 优先检查输入的第二次读取。** `on` 的 `.ttadapter` 第 37、63 行分别读取两块输入做统计，
   第 103 行在输出循环再次读取。按 `4×2048×8192×4` 字节估算，第二遍逻辑读取为 256 MiB，
   本次未采集 L2 命中率，无法据此推算外部内存流量。可以缩小行块以尝试片上复用，
   对比现有两遍读取的耗时，同时检查 UB 容量和并行度。
3. **把尾块单独处理。** LN 5036 的第 103–154 行在同一个输出循环中处理全部 5 块，
   第 113 行每轮都检查有效宽度。可让前 4 块固定宽度，只给最后 940 列保留保护。
   LN 8191 同理拆成 7 个整块和 1023 列，仍需保护最后不满 6 行的行块。先仅改输出循环，
   确认整块内动态切片消失且设备时间下降，再考虑动统计循环。尾块不能把填充值计入样本数。

<a id="a5-comparison"></a>

## 附录 · 51564 与 51565 的联合对照和复核方法

两项独立 PR 都基于 `530ca48d9d`。在 [`perf/welford_upper_4096`][branch] 的 [`4f2f9c8862`][perf-rev] 上，
两个 PR 的头提交均不在该提交的祖先中。该分支通过下列提交实现了相应功能。
[PR 51565 专文][rsqrt]另列了行级 `rsqrt` 的设备耗时、逐例编译差异和 TA 外提证据。

| 独立 PR | 目标分支对应实现 | 主实验如何关闭 |
| --- | --- | --- |
| [51564][pr] · [`7880f4412e`][commit] | [P3 整块掩码][p3]、[P4 条件复用][p4] | `off_mask` 关闭 R 掩码常量化、状态直取和条件复用 |
| [51565][pr65] · [`308cf85ccb`][head65] | [P5 归一化算术外提][p5] | `off_rsqrt` 在写入 `prefix` 前将 `invariant` 设为 `False` |

`on` 使用分支原实现，`off_both` 同时应用两项关闭操作。四个版本都保留[静态 R 长度][static]、
[外层行掩码处理][branch-guard]与整块统计方法。下表的三列 Δ 分别取 `off_mask`、`off_rsqrt`、
`off_both` 与同组 `on` 的耗时差中位数，正值表示开启后省时。单位均为 µs。

| 用例 | 输入 shape | R 长度 / 每块长度 | on | Δ 51564 | Δ 51565 | Δ 两项 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| LN 5036 | 384×5036 | 5036 / 1024 | 14.4055 | +0.0190 | −0.0085 | −0.0375 |
| LN 8191（`tail_block`） | 2×4096×8191 | 8191 / 1024 | 498.2210 | +0.0665 | +0.3400 | +0.2775 |
| LN 8192（`layernorm`） | 4×2048×8192 | 8192 / 4096 | 373.9060 | −0.1440 | +0.0275 | −0.0435 |
| `instancenorm` | 8×64×80×80 | 6400 / 256 | 21.1715 | −0.0180 | −0.0765 | −0.0035 |
| LN 4544 | 384×4544 | 4544 / 4544 | 7.4230 | −0.0540 | −0.0805 | −0.1180 |
| LN 8976 | 199×8976 | 8976 / 8976 | 6.6490 | +0.1325 | +0.0170 | −0.0510 |
| `batchnorm` | 32×64×16×16 | 32×256 / 32×128 | 5.3730 | −0.0545 | +0.0010 | −0.0800 |
| `groupnorm_large` | 8×256×16×16 | 8192 / 4096 | 7.5840 | −0.0495 | −0.0285 | +0.0290 |
| `full_reduction` | 2×4096 | 8192 / 1024 | 3.0590 | −0.0030 | −0.0025 | +0.0030 |
| `var_257`（补充） | 16×8×257 | 16×257 / 16×128 | 4.8045 | −0.0030 | −0.0065 | +0.0045 |
| `var_512`（补充） | 32×64×512 | 32×512 / 16×256 | 5.7940 | +0.0225 | −0.0180 | +0.0025 |

LN 表示 LayerNorm，R 表示归约轴，一块是一次循环处理的元素范围。
LN 4544、5036 对应 [qianchuan_v4952 的 M384 两例][qian]，LN 8976 对应
[ad_noc_ecom_cvr_lrm_v71 的 M199 用例][ad]。这三例输入为 FP16，其余为 FP32。
其余原脚本用例见[基础归一化和全归约][perf-basic]、[大均值尾块][tail]。
两例补充测试均执行 `torch.var_mean(x, dim=(0, 2), correction=0)`。

**33 个设备耗时差的 95% 置信区间都包含 0**。例如 LN 8191 的外提的配对节省量为 0.3400 µs，
但区间为 [−0.7830, +1.1530] µs，且两个版本的 `.ttadapter` 逐字节相同。
[设备统计表][device] 给出每个版本的中位数、分轮结果和区间。[编译对照表][adapter] 给出完整用例名、
分块、哈希、循环位置和操作计数。11 个用例共 12 个 kernel，GroupNorm 单独生成了归约和逐元素两个 kernel。

**四个版本的 `.ttadapter` 全都相同的有 5 例**，即 LN 5036、LN 8191、`groupnorm_large`、
`full_reduction` 和 `var_257`。逐项比较时，无论另一项开关处于什么状态，51565 改变文件的都是同样
4 例，51564 改变文件的都是同样 5 例。两篇专文逐项对照时，另一项均保持开启。

### 实验环境、计时和精度

- **环境**　2026-12-14，NPU_A5 容器，Ascend950PR_9579，物理卡 0 映射为逻辑卡 0。
  Conda `pta_213_case`，Python 3.11.15，PyTorch 2.13.0+cpu，torch_npu 2.13.0.dev20261129，
  Triton Ascend 3.6.0，CANN 9.3.0-beta.1。独立加载目标提交的 `torch_npu/_inductor`。
- **生成**　复用 [test_welford_norm_perf_npu.py][perf-script] 的输入和 forward，固定种子 42。
  `TORCHINDUCTOR_NPU_BACKEND=default`、`TORCHINDUCTOR_ENABLE_WELFORD=1`、
  `TORCHINDUCTOR_ENABLE_LAYERNORM_V4=0`。仅两例补充测试关闭 persistent 和 split reduction。
  各版本沿用 `on` 自动选中的分块与启动参数。主实验全程启用 Welford。
- **文件**　用 `output_code_0.py` 里 `async_compile.triton` 的源码匹配实测缓存，再沿
  `.ttir` 的源码位置找到同目录的 `.ttadapter`。逐字节比较原文件，不消除变量名和空白差异。
  [编译对照表][adapter] 的 `same_as_on` 后缀列中 1 表示相同，0 表示不同。DSL 行号从内嵌源码首行计，
  与整个 wrapper 的行号不同。`.ttadapter` 是中间表示，文件相等本身不能证明最终二进制相等。
- **计时**　预热后在同一进程中对相同输入随机交错执行各版，每轮 24 组，共 3 轮。
  使用 `torch_npu.profiler` 的 `PipeUtilization`，按 HostToDevice 关联到
  `kernel_details.csv`，将一次 forward 中各 kernel 的 `Duration(us)` 相加，不计主机时间和编译。
  GroupNorm 的两个 kernel 分开记录，主表取总和，归约单独耗时见 [设备统计表][device] 的 `Welford` 行。
- **统计与精度**　对 72 个配对差有放回重采样 4000 次，取中位数分布两端各 2.5% 的分位点。
  FP32 用 `atol=1e-4, rtol=1e-3`，FP16 用 `atol=3e-3, rtol=2e-3`。除 LN 8191 外，
  主实验其余 10 例均通过数值对照。结论仅覆盖这些形状、编译版本与所选分块。

**精度例外。** [LN 8191][tail] 使用 `10000 + randn` 的输入，四个主实验版本之间最大绝对差为 0，
但与 eager 相比最大绝对差约 **0.0007555**，约 **2.08%** 元素超过本次 FP32 校验阈值。
复测时仅对该例允许 `on` 在最大绝对差不超过 `8e-4` 时继续计时，其余三版逐一与 `on` 比较。
该例保留性能数据，未计入精度通过。现有结果无法把该偏差归因于这两个开关。

当前脚本的 [`WELFORD_COLLECT_TTADAPTER=1`][collector] 用于收集最终选中分块的产物。
该开关不会自动生成 `off_mask`、`off_rsqrt`、`off_both` 或 `off_full_path`，复测时需要按上述条件分别构造对照。

[pr]: https://gitcode.com/Ascend/pytorch/pull/51564
[base]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4135
[commit]: https://gitcode.com/luqichao/pytorch_new/commit/7880f4412e3d6d14acadecc43c4982df0aea5191
[diff]: https://gitcode.com/Ascend/pytorch/pull/51564/diffs
[mask]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L498
[rules]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_reduction_mask_codegen.py#L105
[var-test]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_var_mean.py#L303
[update]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4296
[merge]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/runtime/triton_helpers.py#L131
[old-mask]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L510
[old-cond]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4542
[old-update]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4293
[persistent]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4137
[condition]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4158
[filter]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4180
[loops]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L711
[upper]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L486
[numels]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L2619
[collect]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4364
[setup]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4568
[layout]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4601
[result-masks]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4553
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4964
[where]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4665
[guard]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4639
[finalize]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4345
[contiguous]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4050
[indexing]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L5392
[reject]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_reduction_mask_codegen.py#L136
[regression]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_welford_persistent_accuracy.py#L131
[perf-rev]: https://gitcode.com/luqichao/pytorch_new/commit/4f2f9c886293ac6212a3f943ec649f205832c053
[p3]: https://gitcode.com/luqichao/pytorch_new/commit/b778031ee4487cb3925a43de0aefa0504f81cac1
[p4]: https://gitcode.com/luqichao/pytorch_new/commit/52e3d53d67571775d7c514e41b821376a80d8a8d
[branch-guard]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4353
[perf-script]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L347
[collector]: https://github.com/limbochao/torch-learn/blob/36647b08f18d9342f696cb63266aeab1f700758b/scripts/tests/welford/README.md#L109
[device]: assets/welford-ttadapter-pr51564-pr51565/device.csv
[adapter]: assets/welford-ttadapter-pr51564-pr51565/ttadapter.csv
[moments]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4499
[parent]: https://gitcode.com/Ascend/pytorch/pull/51190/diffs
[proof-origin]: https://gitcode.com/luqichao/pytorch_new/commit/3cae74a44c14d2ea9e0f4ab37451bab06c0a50fc
[where-origin]: https://gitcode.com/luqichao/pytorch_new/commit/d60bd7778cefc80b1b06ba76b6973a45f0c8cd4d
[old]: ../../../issue-logs/codegen/welford-divisible-mask-and-shared-where.html
[recorder]: https://github.com/limbochao/torch-learn/blob/0e5c525733ed3cad0476e1a1c542f87549d181b9/scripts/tools/autotune_tiling.py#L44
[rsqrt]: welford-rsqrt-pr51565.html
[branch]: https://gitcode.com/luqichao/pytorch_new/tree/perf/welford_upper_4096
[pr65]: https://gitcode.com/Ascend/pytorch/pull/51565
[head65]: https://gitcode.com/luqichao/pytorch_new/commit/308cf85ccbf86762b43175b12c41ab1c82b3e576
[p5]: https://gitcode.com/luqichao/pytorch_new/commit/3ec87f688db867570ebe5d3143b0af957b104f7d
[static]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L2721
[tail]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L506
[qian]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2625
[ad]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2702
[branch-mask]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L522
[branch-where]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4970
[branch-share]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4892
[branch-full]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4331
[perf-basic]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L317
