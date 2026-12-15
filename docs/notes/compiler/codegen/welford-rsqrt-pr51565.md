---
title: PR 51565 · Welford 行级 rsqrt 外提与 A5 验证
---

# PR 51565 · Welford 行级 rsqrt 外提与 A5 验证

同一个归一化 kernel 中可以同时有两个 `rsqrt`。一个读每行的方差，另一个读每列的权重。
当一行拆成多个输出块时，第一项在各块之间保持不变，第二项随列位置变化。
[PR 51565][pr] 用操作数的来源区分这两项，在生成 Triton 源码时将行级 `rsqrt` 写到输出循环之前。

独立 PR 在 A5 上通过 **9 项回归**。在性能分支上固定分块后，11 例中，6 例在 Triton 源码（DSL）里发生外提。
其中 4 例有多个输出块，**Triton Ascend（TA）已在编译时消除重复计算**。另 2 例只有一个输出块，
没有跨块重复。11 例的设备耗时差均未显示可确认的加速。

逐字节对比两版 `.ttadapter`，**7 例文件相同，4 例发生重排**。
另一批独立 PR 对照还观察到均值回读减少，需与 `rsqrt` 外提的收益分开评估。

[实现](#implementation) · [DSL 对照](#dsl) · [独立 PR 回归](#regression) · [11 例设备耗时](#a5-results) ·
[TA 源码与逐步验证](#ta-licm) · [85 例对照与均值复用](#reuse)

<a id="implementation"></a>

## 行级计算为什么可以外提

当 `correction=0` 时，统计结束后每行只需要计算一次 `rstd = 1 / sqrt(M2 / N + eps)`。
M2 是该行各元素与均值之差的平方和，N 是该行的样本数。输出时对每列使用同一个 `rstd`。
如果一行分成 K 个输出块，且整条计算链仍在输出循环内，外提后每个行块最多能省掉 K−1 次向量除法、加法和平方根倒数。
这里的行块是同一次处理的若干行，每行各有一个统计值。

[回归用例][test] 用下面的函数把两种依赖放在一起。`rsqrt(z)` 表示 `1 / sqrt(z)`。
`keepdim=True` 让方差和均值保留形状 `[5, 1]`，同一行的所有列广播使用这两个数。

```python
def fn(x, weight, bias):
    var, mean = torch.var_mean(x, dim=-1, keepdim=True, correction=0)
    normalized = (x - mean) * torch.rsqrt(var + 1e-6)
    return normalized * torch.rsqrt(weight.abs() + 0.1) + bias
```

| 表达式 | 随输出块变化的输入 | 生成位置 |
| --- | --- | --- |
| `rsqrt(var + 1e-6)` | 无，统计量已在第一遍遍历中算完 | 当前行的统计结果之后，输出循环之前 |
| `x - mean` | 当前块的 `x` | 输出循环内 |
| `rsqrt(weight.abs() + 0.1)` | 当前块的 `weight` | 常量可提前生成，读取、取绝对值和平方根倒数留在循环内 |
| 乘权重、加偏置、写回 | 当前块的列索引、权重和偏置 | 输出循环内 |

## PR 改了哪些文件

独立分支 `luqichao/pytorch_new:perf/inductor-hoist-rsqrt` 以 [`530ca48d9d`][base] 为基线。
[提交 `308cf85ccb`][commit] 提取了 [PR 51190][parent] 中[归一化算术外提][origin]的部分。

| 文件 | 变更 | 为什么改在这里 |
| --- | ---: | --- |
| [`torch_npu/_inductor/codegen/triton.py`][seed] | +60 / −3 | 记录已完成的归约结果，沿操作数判断依赖，决定表达式写到哪个循环层级。 |
| [`test/_inductor/test_welford_persistent_accuracy.py`][test] | +37 | 用同一 kernel 中的两个 `rsqrt` 检查行级计算能外提、按列计算仍在循环内。 |

### 为什么需要适配 master

原 PR 通过 `_unpacked_welford_reduction()` 判断是否正在处理带行向量化的循环归约。
[master 的 `_select_vectorized_welford_axis`][select] 在非 persistent 路径会直接返回。
依赖这个标记需要同时引入另一套行向量化逻辑。
独立实现改在[循环归约产出结果的位置][seed]登记可复用的行统计量，继续使用 master 已有的分块和调度策略。
视图重排、融合策略以及 [PR 51564 的掩码和条件复用][mask]独立于本次提交。

## 源码如何确定一个值能否外提

### 1. 只从完成归约的行统计量开始

Welford 每个位置的中间状态会随归约循环变化。循环全部结束后，`welford_reduce` 合并各位置的状态，
恢复输出维度，得到均值、中心平方和与样本数。此时才将符合条件的结果加入
`_welford_epilogue_invariants`。其中 epilogue 指统计结束后消费这些结果的计算，
invariant 指在同一行的输出循环中保持不变的量。

[登记条件][seed]要求 Ascend 950、启用 Welford、采用循环 `welford_reduce`、无额外加载掩码、
只有一条归约轴且所有轴长度是正的静态整数。最后一条分块轴必须是带循环、未按 program 切分的 R 轴。
这里的 R 轴对应输入的最后一维。persistent 归约走另一条生成路径，不在这里登记结果。

### 2. 沿着操作数检查依赖

[`_welford_invariant_compute`][check] 只在已经生成统计循环并重新进入输出阶段时检查，
跳过首轮、额外掩码作用域以及正在使用归约后专用缓冲区的情况。

- 可外提的操作为 `constant`、`to_dtype`、`add`、`sub`、`mul`、`truediv` 和 `rsqrt`。
- 遍历位置参数及关键字参数的每个叶子。临时值必须已经登记，其他操作数只接受数值常量、布尔值、
  数据类型和 `None` 等明确允许的值。
- 新生成的合格结果也登记，后续算术才能继续沿同一条依赖链外提。
  例如 `m2 → m2 / 8192 → var + 1e-6 → rsqrt` 逐步成立。
- 输入、权重和偏置的加载不属于这条链。即使公共子表达式消除（CSE）缓存了加载结果，
  缓存命中本身也无法证明它对所有输出块都相同。

### 3. 把计算和使用放在同一行的作用域

[`CSEProxy.do_cse`][cse] 将合格表达式写入 `prefix`，其他表达式写入 `compute`。
`prefix` 保存循环前的语句，`compute` 保存当前循环的计算。类型断言使用相同的缓冲区，避免先检查后定义。
如果 CSE 命中一个先前在循环内定义的临时值，且它没有登记，代码会保留原来的依赖范围。

[`codegen_body`][emit] 重新进入当前外层行循环后，先写出 `prefix`，再生成输出循环。
完成这一段后，`outside_loop_vars` 只保留与已登记不变量的交集。
这使后续融合节点可以复用同一行的统计结果，并保持不同行之间的独立性。

<a id="dsl"></a>

## 对照 A5 实际生成的代码

### 单个行级 rsqrt

先用 `[5, 8192]` 的连续 FP32 输入和普通仿射权重检查最小场景，输出为
`(x - mean) * rsqrt(var + 1e-6) * weight + bias`。下文均为设备验证时生成的 Triton 代码摘录。
`tmp2` 为当前行均值，`tmp6` 为中心平方和。`correction=0` 时方差等于 `tmp6 / 8192`。

基线在第二个 `for loop_r1` 内完成从除法到 `rsqrt` 的计算。

```python
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
            r1_mask = r1 < r1_numel
            tmp8 = tl.load(in_ptr0 + (r1 + 8192*x0), r1_mask & x0_mask, other=0.0)
            tmp16 = tl.load(in_ptr1 + (r1), r1_mask, other=0.0)
            tmp18 = tl.load(in_ptr2 + (r1), r1_mask, other=0.0)
            tmp9 = tmp8 - tmp2
            tmp10 = tl.full([1, 1], 8192.0, tl.float32)
            tmp11 = (tmp6 / tmp10)
            tmp12 = tl.full([1, 1], 1e-06, tl.float32)
            tmp13 = tmp11 + tmp12
            tmp14 = libdevice.rsqrt(tmp13)
            tmp15 = tmp9 * tmp14
            tmp17 = tmp15 * tmp16
            tmp19 = tmp17 + tmp18
            tl.store(out_ptr2 + (r1 + 8192*x0), tmp19, r1_mask & x0_mask)
```

新分支在统计量合并后生成 `tmp10` 至 `tmp14`，接着才进入输出循环。
`tmp8`、`tmp16`、`tmp18` 分别加载输入、权重和偏置，仍按当前块的 `r1` 寻址。

```python
        tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
        tmp2 = tmp3.reshape(X0BLOCK_SUB, 1)
        tmp6 = tmp4.reshape(X0BLOCK_SUB, 1)
        tmp7 = tmp5.reshape(X0BLOCK_SUB, 1)
        tmp10 = tl.full([1, 1], 8192.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-06, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
            r1_mask = r1 < r1_numel
            tmp8 = tl.load(in_ptr0 + (r1 + 8192*x0), r1_mask & x0_mask, other=0.0)
            tmp16 = tl.load(in_ptr1 + (r1), r1_mask, other=0.0)
            tmp18 = tl.load(in_ptr2 + (r1), r1_mask, other=0.0)
            tmp9 = tmp8 - tmp2
            tmp15 = tmp9 * tmp14
            tmp17 = tmp15 * tmp16
            tmp19 = tmp17 + tmp18
            tl.store(out_ptr2 + (r1 + 8192*x0), tmp19, r1_mask & x0_mask)
```

本次 `X0BLOCK_SUB=1`、`R1BLOCK_SUB=4096`，输出循环在每行执行两轮。
从这份代码的循环层级看，原来每个输出块计算一次的行级 `rsqrt`，现在每行计算一次。
这是生成代码层面的变化，实际指令数和端到端耗时还受后端编译与设备执行影响。

### 同一个 kernel 中的两个 rsqrt

对开头的双 `rsqrt` 函数，`[5, 8201]` 的每行有两个 4096 列的完整块和 9 列尾块。
下面的 `tmp14` 读取已经完成归约的统计量。`tmp20` 依赖 `tmp16` 加载的权重，
即使操作名相同也必须保留在循环内。尾块仍由 `r1_mask` 保护。

```python
        tmp10 = tl.full([1, 1], 8201.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-06, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp18 = tl.full([1, 1], 0.1, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
            r1_mask = r1 < r1_numel
            tmp8 = tl.load(in_ptr0 + (r1 + 8201*x0), r1_mask & x0_mask, other=0.0)
            tmp16 = tl.load(in_ptr1 + (r1), r1_mask, other=0.0)
            tmp22 = tl.load(in_ptr2 + (r1), r1_mask, other=0.0)
            tmp9 = tmp8 - tmp2
            tmp15 = tmp9 * tmp14
            tmp17 = tl_math.abs(tmp16)
            tmp19 = tmp17 + tmp18
            tmp20 = libdevice.rsqrt(tmp19)
            tmp21 = tmp15 * tmp20
            tmp23 = tmp21 + tmp22
            tl.store(out_ptr2 + (r1 + 8201*x0), tmp23, r1_mask & x0_mask)
```

<a id="regression"></a>

## 独立 PR 的精度与生成代码回归

2026-12-12，Ascend 950，Python 3.11.15，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261212`，
Triton Ascend `3.6.0+dev20261210182109`，默认 NPU 后端。分别加载基线和独立提交的 `_inductor`，
用 [BestTilingRecorder][recorder] 记录新分支的实际分块。对照脚本禁用 persistent 和 split reduction，
并关闭 LayerNorm V4，以便检查循环 Welford 生成路径。

上文独立 PR 的 DSL 和分块数据采自更新基线前的 `89e0f409b8`，对照基线为 `c3e87d8f2a`。
更新基线只新增 `.gitcode/opensource-repo-layout.yaml`，已比对两个版本的源码和测试，内容完全一致。

| 场景 | 检查结果 |
| --- | --- |
| 新增设备测试，FP32，`[5, 8192]` 与 `[5, 8201]` | 2 项通过。各生成一个 kernel，统计量合并与输出循环之间有一个 `rsqrt`，输出循环内有另一个。 |
| 改变数据后复用同一编译结果 | 将各行分别放大 1 至 5 倍，重新生成权重，第二次运行仍与 eager 一致。FP32 使用 `atol=1e-5`、`rtol=1e-3`。 |
| 普通仿射与双 `rsqrt` 对照脚本 | 基线与 PR 均通过。新分支两个场景都选到 `R1BLOCK_SUB=4096`，覆盖完整块和尾块。 |
| 返回输出、均值及标准差倒数的 FP16 原生 LayerNorm，`[5, 8201]` | 基线已在输出循环前计算 `rsqrt`。新分支保留该位置，三个输出均与 eager 一致。 |
| 两个独立的 FP16 原生 LayerNorm，长度 8192 和 8201 | 两种长度均通过。交换权重和偏置后分别计算两组结果，再将一组输入改为大偏置小波动、另一组改为常量，六个输出仍与 eager 一致。 |

FP16 对照使用 `atol=1e-3`、`rtol=1e-3`。最终提交 `308cf85ccb` 的 [TestLoopedWelfordAccuracy][suite]
复测 **9 项全部通过**，包括两项新增测试和七项已有回归。
在已安装该提交的 torch_npu 环境中，从测试仓库根目录执行以下命令。

```bash
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_welford_persistent_accuracy.py -k TestLoopedWelfordAccuracy
```

回归断言同时检查结果和两处 `rsqrt` 的相对位置。仅检查数值时，保留循环内重复计算的基线也能通过。

<a id="a5-results"></a>

## A5 固定分块对照中，行级外提节省多少设备时间

2026-12-14，在 NPU_A5 的 `pta_213_case` 环境中使用 Triton Ascend `3.6.0`，测试
[`perf/welford_upper_4096` 的 `4f2f9c8862`][perf-rev]。该分支通过 [P5][p5] 引入了行级算术外提，
独立提交 `308cf85ccb` 不在它的祖先中。以下耗时衡量性能分支上该功能的增量。

分支的[依赖判断][invariant]要求单个 R 轴、按行向量化的非 persistent 归约。
这种归约生成按块遍历 R 轴的循环，实际循环次数由 R 长度和选定的分块决定。操作数只能来自
已完成的归约、常量或已证明不随输出块变化的纯计算。[代码生成][perf-emit]把符合条件的算术写入循环前的
`prefix`。按列读取的输入、权重或偏置仍随列号变化。

- **对照版本**　`on` 使用分支原实现，`off_rsqrt` 将 `invariant` 置为 `False`，让整条算术链回到输出循环。
  两版都开启 Welford 和 51564 的掩码优化，沿用 `on` 选中的分块和启动参数。
- **设备时间**　从 [NPU 性能脚本][perf-script] 取 9 例，另补 2 例多轴 `var_mean`。
  预热后在同一进程内对相同输入随机交错执行 3 轮，每轮 24 组。对一次 forward 的设备 kernel 求 `Duration(us)` 之和。
  表中关闭、开启两列分别取中位数。Δ 取 72 组 `off_rsqrt − on` 配对差的中位数，正数表示省时。
- **编译产物**　LN 指 LayerNorm，`.ttadapter` 是 Ascend 后端中间表示。只比较最终选中分块的文件。
  [输入形状、精度阈值、联合对照和采样方法][study] · [设备明细][device] · [编译产物对照][adapter]

| 用例 | 选中 kernel 的 `.ttadapter` 变化 | 关闭 µs | 开启 µs | Δ µs | Δ 的 95% 区间 µs |
| --- | --- | ---: | ---: | ---: | ---: |
| LN 5036 | 外提后文件相同 | 14.3780 | 14.4055 | −0.0085 | [−0.0710, +0.0500] |
| LN 8191（`tail_block`） | 外提后文件相同 | 498.7495 | 498.2210 | +0.3400 | [−0.7830, +1.1530] |
| LN 8192（`layernorm`） | 均值广播与行级算术重排 | 374.2605 | 373.9060 | +0.0275 | [−0.3795, +0.5180] |
| `instancenorm` | 均值广播与行级算术重排 | 21.0725 | 21.1715 | −0.0765 | [−0.2040, +0.0085] |
| LN 4544 | 单块，加载与行级算术重排 | 7.4425 | 7.4230 | −0.0805 | [−0.2710, +0.1110] |
| LN 8976 | 单块，加载与行级算术重排 | 6.6520 | 6.6490 | +0.0170 | [−0.0780, +0.1540] |
| `batchnorm` | 多轴，文件相同 | 5.3190 | 5.3730 | +0.0010 | [−0.0820, +0.0510] |
| `groupnorm_large` | 跨 kernel，两个文件都相同 | 7.5570 | 7.5840 | −0.0285 | [−0.1230, +0.1140] |
| `full_reduction` | 无 `rsqrt`，文件相同 | 3.0490 | 3.0590 | −0.0025 | [−0.0120, +0.0020] |
| `var_257` | 无 `rsqrt`，文件相同 | 4.8075 | 4.8045 | −0.0065 | [−0.0185, +0.0060] |
| `var_512` | 无 `rsqrt`，文件相同 | 5.7585 | 5.7940 | −0.0180 | [−0.0800, +0.0575] |

11 个 Δ 的 95% 置信区间均包含零。LN 8191 的点估计为 +0.3400 µs，两版 `.ttadapter` 逐字节相同，
数据不足以把该差值归给外提。该例与 eager 对照时有元素超出 FP32 容差，仅保留编译与性能结果，
其余 10 例通过精度对照。

### 6 例在 DSL 中触发外提，编译后还有多少重复计算

沿 DSL、Triton 中间表示（`.ttir`）和 `.ttadapter` 检查同一条行统计量计算。
下表比较 `off_rsqrt → on`。行号从 1 开始，输出循环特指第二遍遍历 R 的
`scf.for`，外层遍历行的循环不计入。

| 用例 | 每块行数 × 输出块数 | `.ttir` 的 rsqrt 行号 | `.ttadapter` 的 rsqrt 行号 | 输出循环起始行 | 文件比较 |
| --- | ---: | ---: | ---: | ---: | --- |
| LN 5036 | 8 × 5 | 113 → 113 | 101 → 101 | 103 | 相同 |
| LN 8191 | 6 × 8 | 124 → 124 | 129 → 129 | 131 | 相同 |
| LN 8192 | 2 × 2 | 109 → 108 | 94 → 92 | 96 | 重排 |
| `instancenorm` | 16 × 25 | 104 → 103 | 103 → 101 | 105 | 重排 |
| LN 4544 | 2 × 1 | 68 → 64 | 55 → 45 | 无 | 重排 |
| LN 8976 | 2 × 1 | 77 → 71 | 76 → 63 | 无 | 重排 |

**“编译器已覆盖理论收益”适用于前 4 个多块用例。** 即使关闭外提，`.ttir` 中的平方根倒数已经在
输出循环之前。后两例每行只有一个块，编译后没有 R 输出循环，本来就没有跨块重复计算。
六例在两版 `.ttadapter` 中都只有一处行级 `rsqrt_fp32`，每个行块只执行一次。

### 4 份有差异的文件重排了哪些操作

| 用例 | `off_rsqrt` 中的顺序 | `on` 中的顺序 |
| --- | --- | --- |
| LN 8192 | 第 89–90 行先压缩、广播均值，第 91–94 行算 `rstd` | 第 89–92 行先算 `rstd`，第 93–94 行处理均值 |
| `instancenorm` | 先广播均值，再做除法、加法和 `rsqrt` | 先算 `rstd`，再广播均值 |
| LN 4544 | 先读权重、偏置并转 FP32，再算 `rstd` | 先算 `rstd`，再读权重和偏置 |
| LN 8976 | 先读权重、偏置并执行 `x - mean`，再算 `rstd` | 把 `rstd` 提前到这些操作之前 |

四例逐一对比，操作类型及各自出现次数一致，值的编号随顺序改变。
例如 LN 8192 两版都在第 95 行广播 `rstd`，第 96 行进入两次迭代的输出循环。
指令顺序可能影响调度，本次计时没有确认这种重排带来稳定收益。

### 还有 5 例没有触发外提

- `batchnorm` 有两个 R 轴，未通过单轴判断。两版 DSL 相同，`.ttadapter` 第 87 行的
  `rsqrt` 都在第 93 行输出循环之前。
- `groupnorm_large` 的归约 kernel 只产出统计量。`rsqrt` 在另一个逐元素 kernel 的第 147 行。
  这次外提无法跨 kernel 移动计算，两个文件分别与对照相同。
- `full_reduction`、`var_257`、`var_512` 只求方差和均值，没有归一化的 `rsqrt`。

单独切换 51565 时，**11 例中 7 例逐字节相同，按 kernel 计是 12 个中 8 个相同**。
其中只有 LN 5036、8191 属于“DSL 外提生效，编译后文件完全相同”。

<a id="ta-licm"></a>

## Triton Ascend 如何在 TTIR 阶段完成外提

### LN 5036 的 4 次重复计算在哪一步消失

以 `layernorm_npu_qianchuan_v4952_M384_N5036` 为例，每次处理 8 行，每行按 1024 列切成 5 块。
关闭外提时，`output_code_0.py` 第 147 行进入输出循环，第 159 行才调用 `libdevice.rsqrt`。
开启后，调用在第 151 行，循环从第 152 行开始。按 DSL 推算，每 8 行能省 4 次向量 `rsqrt`。
下面是 `on` 的第 147–152 行。

```python
        tmp12 = tl.full([1, 1], 5036.0, tl.float32)
        tmp13 = (tmp7 / tmp12)
        tmp14 = tl.full([1, 1], 1e-06, tl.float32)
        tmp15 = tmp13 + tmp14
        tmp16 = libdevice.rsqrt(tmp15)
        for loop_r1 in range(loops_r1):
```

关闭 Inductor 外提后，TA 生成的 Triton 中间表示（`.ttir`）第 111–115 行如下。
`%tmp5` 是统计结束后的中心平方和 M2。将其除以 5036、加上 eps、求平方根倒数后，
编译器把 8 个结果广播给 1024 列。第 133 行的乘法在循环内使用 `%tmp17`。

```mlir
      %tmp13 = arith.divf %tmp5, %cst_6 : tensor<8x1xf32> loc(#loc132)
      %tmp15 = arith.addf %tmp13, %cst_5 : tensor<8x1xf32> loc(#loc133)
      %tmp16 = tt.extern_elementwise %tmp15 {libname = "", libpath = "", pure = true, symbol = "__hmf_rsqrt_fp32"} : (tensor<8x1xf32>) -> tensor<8x1xf32> loc(#loc134)
      %tmp17 = tt.broadcast %tmp16 : tensor<8x1xf32> -> tensor<8x1024xf32> loc(#loc135)
      scf.for %loop_r1 = %c0_i32 to %c5_i32 step %c1_i32  : i32 {
```

两份 `.ttadapter` 的 SHA-256 前 12 位均为 `5814148a484a`。第 101 行是同一条向量操作。

```mlir
      %28 = hivm.hir.custom {bitcode = "", hivm.inline_mode = #hivm.inline_mode<always_inline>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "rsqrt_fp32"} "rsqrt_fp32" ins(%collapsed : tensor<8xf32> {inplace_outs = 0 : i32}) outs(%collapsed : tensor<8xf32>) -> tensor<8xf32>
```

第 102 行把这 8 个值广播成 `8×1024`，第 103 行才进入下列循环。两版都只在循环中使用结果。

```mlir
      scf.for %arg16 = %c0_i32 to %c5_i32 step %c1_i32  : i32 {
        %29 = arith.muli %arg16, %c1024_i32 : i32
```

两份文件[逐字节相同][adapter]。5036 列分成 4 个整块加 940 列，关闭外提时也只为每个行块计算一次，
DSL 中那 4 次重复的 `rsqrt` 已在 `.ttir` 阶段消失。设备耗时的配对节省量为 **−0.0085 µs**，
95% 置信区间为 [−0.0710, +0.0500] µs。LN 8191 的两份文件哈希前缀均为 `9b8c48ba04eb`，
按 DSL 估算的 7 次重复计算同样已消除。

### 哪段代码做了外提

循环不变量外提（Loop-Invariant Code Motion，LICM）把每轮结果相同、允许提前执行的操作移到循环之前。
本例外提越过的是遍历列块的 R 循环。M2 依赖当前行块，所以计算仍在外层行循环内。

1. TA 的 `AscendBackend.add_stages()` 先注册 `ttir → make_ttir`，再为常规 SIMD 路径注册
   `ttadapter → ttir_to_linalg`。在 `make_ttir()` 中，CSE 后紧跟 `passes.common.add_licm(pm)`，
   随后执行 `add_symbol_dce` 和循环展开。该调用独立于 `enable_graph_optimize`。
   [编译阶段][ta-stages] · [v3.6.0 流水线][ta-ttir] · [main 快照 30cfa20e42][ta-main]
2. `python/src/passes.cc` 把 `common.add_licm` 绑定到 MLIR 的 `createLoopInvariantCodeMotionPass`。
   该 pass 从内层向外层遍历实现 `LoopLikeOpInterface` 的循环，包括 `scf.for` 和 `scf.while`，
   对每层调用 `moveLoopInvariantCode`。[Python 与 C++ 绑定][ta-passes] · [TA 对应的 LLVM 版本][ta-llvm] · [循环遍历][mlir-loop]
3. MLIR 检查操作的外部输入在当前循环外是否已定义，并要求
   `isMemoryEffectFree(op) && isSpeculatable(op)`，即无内存副作用，即使循环执行零次也能安全地提前计算。
   一个操作移出后，编译器会重新检查使用其结果的操作，因此可以依次移出整条计算链。[判定与移动逻辑][mlir-licm]
4. 本例的 FP32 `libdevice.rsqrt` 生成 `tt.extern_elementwise`，符号为 `__hmf_rsqrt_fp32`。
   TA 的 `is_pure=True` 对应实测 TTIR 的 `pure = true`。此时 `getEffects()` 不登记内存读写，
   `getSpeculatability()` 返回 `Speculatable`，满足两项安全检查。
   [v3.6.0 的外部调用分支][ta-lib] · [main 的 A5 分支][ta-rsqrt] · [操作语义][ta-pure]

### 逐个 pass 验证移动发生在哪一步

用本地 TA `3.6.0+dev20261104` 离线重放 4 个多块用例的 `off_rsqrt` kernel，沿用 A5 的
`Ascend950PR_9579` 目标、参数类型和选中分块。开启 [`MLIR_ENABLE_DUMP=1`][ta-dump]，截取
`Before LoopInvariantCodeMotion` 和紧随其后的 `Before SymbolDCE` 两份 IR。
前者是 LICM 的输入，后者是它的输出。以下行号从每份 IR 的首行开始，按 **rsqrt 行 / 输出循环起始行**
排列。例如 `130 / 108` 表示先进入循环再计算，`113 / 115` 表示先计算再进入循环。

| 用例 | 输出块数 | LICM 前 | LICM 后 |
| --- | ---: | ---: | ---: |
| LN 5036 | 5 | 130 / 108 | 113 / 115 |
| LN 8191（`tail_block`） | 8 | 140 / 119 | 124 / 126 |
| LN 8192（`layernorm`） | 2 | 122 / 103 | 109 / 111 |
| `instancenorm` | 25 | 112 / 100 | 104 / 106 |

把上述两份 IR 分别存为 `before-licm.ttir` 和 `before-symbol-dce.ttir`，将 A5 选中分块的
`off_rsqrt` 缓存记为 `a5-off-rsqrt.ttir`。对第一份只执行通用 LICM，三份都用同一工具打印，
消除源码路径、位置标记和临时值命名的影响。4 个用例的两次比较均一致，整条
`divf → addf → extern_elementwise → broadcast` 链都由这一轮 LICM 移出了输出循环。

```bash
triton-opt before-licm.ttir --loop-invariant-code-motion -o licm.ttir
triton-opt before-symbol-dce.ttir -o next.ttir
triton-opt a5-off-rsqrt.ttir -o a5.ttir
diff -u licm.ttir next.ttir
diff -u next.ttir a5.ttir
```

这里用本地重放确定具体执行外提的 pass，设备耗时来自[前面的 A5 实测](#a5-results)。
两组数据的对应依据是重放后的 TTIR 与 A5 缓存经同一工具打印后相同。

### 哪些计算能移出循环

51565 在生成 DSL 时检查单轴、静态长度和操作白名单。TA 的通用 LICM 则根据数据依赖和操作语义判断，
可以应用于其他满足条件的循环。它逐层检查循环体顶层的操作及其内部引用的值，移动范围限于同一个 kernel。
例如 `groupnorm_large` 的归约和 `rsqrt` 分属两个 kernel，LICM 无法把后者移入归约 kernel。[实测分工][adapter]

| 计算 | 在当前循环中的处理 |
| --- | --- |
| 最终 M2 除以 N、加 eps、纯函数 `rsqrt`、广播 | 都只依赖本行的最终统计量和常量，可依次移到输出 R 循环前。 |
| 统计循环中的 `mean`、`M2`、`weight` 更新 | 通过 `iter_args` 接收上一轮状态，还要读取当前块，保留在统计循环内。 |
| `x - mean`、按列的 `rsqrt(abs(weight) + 0.1)` | 输入或权重随列块变化，依赖 R 索引的运算留在输出循环内。 |
| `tt.load`、`tt.store`、`pure = false` 的外部调用 | 有内存读写效果，通用 LICM 保留原位置。循环里有写回时，独立的纯算术仍可外提。 |

**仓库还提供了 `triton-licm`。** 它对应 `passes.ttir.add_triton_licm`，上面的 Ascend
`make_ttir` 调用的是 `common.add_licm`。专用 pass 额外允许从 `scf.for` 移出部分 `tt.load`，
要求地址、掩码等操作数循环不变，且能证明整个循环的内存效果至多为读。它将 `下界 < 上界` 与原掩码合并，
保证零次迭代时不产生实际读取。[load 的内存效果][ta-load] · [专用 pass 实现][tt-licm]

用 TA 的 [7 个回归样例][tt-tests] 分别运行两个 pass。通用 LICM 将所有 load 留在循环中。
专用 pass 在前 3 个只读 `for` 样例中外提了 load，含 `print`、`assert`、`store` 的样例和
`while` 样例中的 load 都留在原处。

<a id="reuse"></a>

## 另一组 85 例对照和均值复用

另一次 A5 基线与独立 PR 的 85 例对照中，50 个用例的 56 个 kernel 共在 DSL 中外提了 58 处
行级 `rsqrt`。追踪广播结果到输出循环内的乘法，基线 `.ttadapter` 中这 58 处都已在循环前。
其中 50 个 kernel 只有同一作用域内的算术重排（`reorder`），另外 6 个的分块也变了（`tile`）。
这批用例各自执行 autotune，分块和行号与上面的固定分块实验分开统计。[58 处 rsqrt 的逐项对照][positions]

对照表每行对应一个静态调用点，`site` 从 1 开始，`base` 和 `pr` 分别记录两版的行号。
例如 `layernorm` 基线的 `output_code.py` 第 117 行进入循环、第 128 行调用 `rsqrt`。
在 `.ttadapter` 中，第 141 行计算、第 143 行广播、第 144 行进入循环，第 206 行才乘到当前块上。
要给外提本身计入收益，需要在相同分块下看到基线仍在多轮输出循环中重复计算，且开启后消除了重复。

### 均值复用省掉了一次回读

以 `cvr_stack_61x40x1536` 为例，基线先把均值 `tmp4` 写到
`out_ptr0`，又在输出循环前用 `tl.load` 读回 `tmp17`，循环中执行 `tmp16 - tmp17`。
PR 在同一行作用域保留统计量，后续节点直接生成 `tmp16 - tmp4`，均值写回仍在。
同一分块下 `.ttadapter` 的 `memref.copy` 从 3 次减到 2 次。这里省掉的是已经位于循环外的一次回读，
与行级 `rsqrt` 的执行次数无关。[Inductor 保留可复用的统计量][emit]

这里的 `memref.copy` 是中间表示中的静态操作计数。仅凭少一次拷贝，无法给出它单独节省的微秒数。
要量化均值复用，可在固定分块并保持 `rsqrt` 位置不变的条件下，只切换融合节点是否直接引用已有均值，
同时核对回读是否消失以及设备时间是否下降。

### 是否值得扩大外提范围

当前样本支持保留已有范围。对新的编译版本或输入形状，先检查关闭外提后 `.ttadapter` 的多轮输出循环内
是否仍有重复的 `rsqrt_fp32`。若有，再沿操作数确认它只依赖最终行统计量和常量，排除依赖当前列的计算。
固定分块后比较开启与关闭时的指令位置及设备时间，才能判断扩展规则能否带来收益。

[pr]: https://gitcode.com/Ascend/pytorch/pull/51565/diffs
[parent]: https://gitcode.com/Ascend/pytorch/pull/51190/diffs
[base]: https://gitcode.com/Ascend/pytorch/commit/530ca48d9d917d2eabf28181be251d7554335e8d
[commit]: https://gitcode.com/luqichao/pytorch_new/commit/308cf85ccbf86762b43175b12c41ab1c82b3e576
[origin]: https://gitcode.com/luqichao/pytorch_new/commit/84feade797ca7f51ce6a4c248ad9a0fbc4537bb2
[select]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L1594
[seed]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/torch_npu/_inductor/codegen/triton.py#L4336
[check]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/torch_npu/_inductor/codegen/triton.py#L4352
[cse]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/torch_npu/_inductor/codegen/triton.py#L5705
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/torch_npu/_inductor/codegen/triton.py#L3131
[test]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/test/_inductor/test_welford_persistent_accuracy.py#L163
[suite]: https://gitcode.com/luqichao/pytorch_new/blob/308cf85ccbf86762b43175b12c41ab1c82b3e576/test/_inductor/test_welford_persistent_accuracy.py#L131
[mask]: welford-pr51564-design-and-validation.html
[recorder]: https://github.com/limbochao/torch-learn/blob/0e5c525733ed3cad0476e1a1c542f87549d181b9/scripts/tools/autotune_tiling.py#L44
[study]: welford-pr51564-design-and-validation.html#a5-comparison
[adapter]: assets/welford-ttadapter-pr51564-pr51565/ttadapter.csv
[positions]: assets/welford-ttadapter-pr51564-pr51565/rsqrt-positions-a5.csv
[device]: assets/welford-ttadapter-pr51564-pr51565/device.csv
[ta-stages]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/third_party/ascend/backend/compiler.py#L1637-L1643
[ta-ttir]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/third_party/ascend/backend/compiler.py#L305-L323
[ta-main]: https://github.com/triton-lang/triton-ascend/blob/30cfa20e42/third_party/ascend/backend/compiler.py#L401-L416
[ta-passes]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/python/src/passes.cc#L28-L49
[ta-llvm]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/cmake/llvm-hash.txt
[mlir-loop]: https://github.com/llvm/llvm-project/blob/f6ded0be8/mlir/lib/Transforms/LoopInvariantCodeMotion.cpp#L36-L42
[mlir-licm]:
  https://github.com/llvm/llvm-project/blob/f6ded0be89/mlir/lib/Transforms/Utils/LoopInvariantCodeMotionUtils.cpp#L61
[ta-lib]:
  https://github.com/triton-lang/triton-ascend/blob/v3.6.0/third_party/ascend/language/cann/libdevice.py#L4042-L4056
[ta-rsqrt]:
  https://github.com/triton-lang/triton-ascend/blob/30cfa20e42/third_party/ascend/language/cann/libdevice.py#L4190
[ta-pure]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/lib/Dialect/Triton/IR/Ops.cpp#L1293-L1306
[ta-load]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/lib/Dialect/Triton/IR/Ops.cpp#L17-L24
[tt-licm]:
  https://github.com/triton-lang/triton-ascend/blob/v3.6.0/lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp#L33
[tt-tests]: https://github.com/triton-lang/triton-ascend/blob/v3.6.0/test/Triton/loop-invariant-code-motion.mlir
[ta-dump]: https://github.com/triton-lang/triton-ascend/blob/30cfa20e42/python/src/ir.cc#L1854-L1887
[perf-rev]: https://gitcode.com/luqichao/pytorch_new/commit/4f2f9c886293ac6212a3f943ec649f205832c053
[perf-script]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L347
[p5]: https://gitcode.com/luqichao/pytorch_new/commit/3ec87f688db867570ebe5d3143b0af957b104f7d
[invariant]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4210
[perf-emit]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L6066
