---
title: PR 51565 如何把归一化的行级 rsqrt 移出输出循环
---

# PR 51565 如何把归一化的行级 rsqrt 移出输出循环

同一个归一化 kernel 中可以同时有两个 `rsqrt`。一个读每行的方差，另一个读每列的权重。
当一行拆成多个输出块时，第一项在各块之间保持不变，第二项随列位置变化。
[PR 51565][pr] 用操作数的来源区分这两项，让每个行块只计算一次方差对应的平方根倒数。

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

## 为什么需要适配 master

独立分支 `luqichao/pytorch_new:perf/inductor-hoist-rsqrt` 以 [`530ca48d9d`][base] 为基线。
[提交 `308cf85ccb`][commit] 提取了 [PR 51190][parent] 中[归一化算术外提][origin]的部分，
只改动 `torch_npu/_inductor/codegen/triton.py` 和 `test/_inductor/test_welford_persistent_accuracy.py`。

原 PR 通过 `_unpacked_welford_reduction()` 判断是否正在处理带行向量化的循环归约。
[master 的 `_select_vectorized_welford_axis`][select] 在非 persistent 路径会直接返回。
依赖这个标记需要同时引入另一套行向量化逻辑。
独立实现改在[循环归约产出结果的位置][seed]登记可复用的行统计量，继续使用 master 已有的分块和调度策略。
原 PR 中的视图重排、融合策略以及 [mask 与 tl.where 的改动][mask] 都不在本次提交中。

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

## 验证结果与复现

2026-12-12，Ascend 950，Python 3.11.15，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261212`，
Triton Ascend `3.6.0+dev20261210182109`，默认 NPU 后端。分别加载基线和独立提交的 `_inductor`，
用 [BestTilingRecorder][recorder] 记录新分支的实际分块。对照脚本禁用 persistent 和 split reduction，
并关闭 LayerNorm V4，以便检查循环 Welford 生成路径。

本文的 DSL 和分块数据采自更新基线前的 `89e0f409b8`，对照基线为 `c3e87d8f2a`。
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
[mask]: welford-mask-where-pr51564.html
[recorder]: https://github.com/limbochao/torch-learn/blob/0e5c525733ed3cad0476e1a1c542f87549d181b9/scripts/tools/autotune_tiling.py#L44
