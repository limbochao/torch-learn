---
title: PR 51564 如何消减 Welford 整块掩码并复用 tl.where 条件
---

# PR 51564 如何消减 Welford 整块掩码并复用 tl.where 条件

对连续 FP32 张量 `x[16, 8, 257]` 执行 `torch.var_mean(x, dim=(0, 2), correction=0)`，
每个输出要统计 `16 × 257 = 4112` 个样本。实测内层分块宽度为 64，前四块都装满，
第五块只有列 256 有效。若把其余 63 列补的零也当成样本，均值和方差都会改变。

[PR 51564][pr] 分开处理两个问题。所有归约轴都能整除时，可以省掉边界比较。
仍有尾块时，均值、中心平方和与计数可以共用同一个有效性条件。
整块和尾块两条路径都在 Ascend 950 上对照了 eager 结果和生成的 Triton 代码。

## 改动从哪里来

| 项目 | 对应代码 |
| --- | --- |
| 独立分支 | `luqichao/pytorch_new:perf/inductor-reduction-mask-where` |
| 基线与提交 | [master 的 `530ca48d9d`][base] → [`7880f4412e`][commit] |
| 原始改动 | [PR 51190][parent] 的 [整除判定][proof-origin] 与 [谓词复用][where-origin] |
| 修改范围 | `torch_npu/_inductor/codegen/triton.py` 和两个测试文件 |

原 PR 同一提交还包含分块中心矩、计数简化和循环展开。本次沿用 master 的逐位置计数和统计量合并算法，
也沿用 master 的分块选择。这样可以单独检查掩码和状态更新。此前 [PR 50781 的分析][old] 使用较早的基线，
本文验证的是从 PR 51190 拆出的实现。

## 从地址读出每个 mask 的含义

这里的 R 轴是沿其计算统计量的维度，`x0` 是保留的输出维。tile 指一次循环处理的一块数据，
lane 指块内的一个元素位置。mask 为每个位置给出是否有效的布尔值。
以下各段代码都摘自本次生成的 kernel，保留原始格式。

```python
                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
```

输入 stride 为 `(2056, 257, 1)`。在一个固定的 `x0` 上，`r2` 取 0 到 15，`r1` 取 0 到 256。
`tl.load` 的 `other=0.0` 只规定无效位置的读取结果。Welford 每条 lane 还要维护均值 `mean`、
相对均值的平方差之和 `m2` 与样本计数 `weight`，这三项必须一起跳过无效位置。

### 所有归约轴共同决定是否消减

[`_welford_full_tiles_condition`][condition] 在生成代码时先检查以下条件。

- 启用 `optimize_mask`，归约类型属于 Welford，且采用循环归约。persistent 路径沿用已有的整轴判断。
- 每条 R 轴都是分块轴，长度可以化简为正整数，并且没有再按不同 program 切分。
  program 是一次独立的 kernel 程序实例。按 program 切分时，局部边界还受偏移与分片长度约束。
- 用每个 R 轴的长度分别对它的 `BLOCK_SUB` 取余，再对全部条件取逻辑与。

[`codegen_static_numels`][numels] 把满足前置条件的轴长写进 kernel。循环轴的 `BLOCK_SUB`
仍取自调优候选，是 Triton 编译每个候选时已知的常量。即使输入形状相同，选择不同的块宽也可能改变判定。
[`_codegen_mask`][mask] 为轴及不同广播方向的别名生成同一判断，整块用 `tl.full(axis.shape, True, tl.int1)`
保持张量的维度，后续与其他轴组合时仍能按原布局广播和变形。
原有静态向量外轴的整除判断也覆盖了该轴的方向别名，避免主轴已经省掉比较，别名仍逐位置比较。

## 三个状态为什么可以复用一个条件

基线上，下面是更新 `mean` 的一行。`m2`、`weight` 又各自内联一次同样的首参数。

```python
                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
```

新代码在 [`reduction`][shared] 中给多轴循环 Welford 的掩码计算命名，并在[调用统计量更新之前][emit]
将这些语句写进当前循环。`r2` 掩码恢复成列向量，`r1` 掩码恢复成行向量，逐元素相与后，
再按累加器的形状展平。`tmp2` 是本次归约结果的名字，另一组归约有自己的名字。

```python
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
```

`tl.where(条件, 新值, 旧值)` 对每条 lane 做选择。整除判定为真时直接采用新值。
否则每个 tile 计算一次 `tmp2_valid`，三条更新共同使用它。下面前两条 `tl.where` 仍负责首次有效采样的初始化。

```python
                tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
                tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
```

## 哪些保护必须保留

| 情况 | [生成规则][outer] |
| --- | --- |
| 只有 R 轴边界 | 所有 R 轴整除时可跳过三次状态选择。 |
| 有外层行掩码 | 仅限连续多轴 `welford_reduce`，要求无需重排轴，且剩下的条件全是外轴掩码。整块时在[最终结果][result]上将无效行置零。 |
| 有额外 `_load_mask` | 该条件可能表达填充或索引合法性，整除不足以说明它恒真。保留状态选择和语义掩码。 |
| 需要重排轴 | 条件跟随数据做相同排列，禁止把外层行掩码移到结果端。 |
| 动态长度、零长度、未分块或按 program 切分的 R 轴 | 不生成上述整除特化，保留原边界判断。 |

因此整块优化不会直接删除 `tl.load` 的所有 mask。读取、状态选择、初始样本判断各有自己的生效条件。

## A5 验证与复现

2026-12-12，Ascend 950，Python 3.11.15，PyTorch `2.13.0+cpu`，torch_npu `2.13.0.dev20261212`，
Triton Ascend `3.6.0+dev20261210182109`。使用默认 NPU 后端，分别加载基线和独立提交的 `_inductor`。

最终提交 `7880f4412e` 复测 **15 项全部通过**，包含 [6 项掩码规则测试][unit]、
[2 项多轴 var_mean 设备测试][device]及 [7 项已有循环 Welford 回归][existing]。
多轴测试使用 FP32，禁用 persistent reduction，方差和均值分别与 eager 比较，
`atol=1e-5`、`rtol=1e-3`。

本文的 DSL 和分块数据采自更新基线前的 `66509503e5`，对照基线为 `c3e87d8f2a`。
更新基线只新增 `.gitcode/opensource-repo-layout.yaml`，已比对两个版本的源码和测试，内容完全一致。
另用 [BestTilingRecorder][recorder] 在关闭 split reduction 的对照脚本中记录实际选中的配置。
基线与 PR 每种输入各生成一个 kernel，PR 在两种配置下都仅生成一次最终 `tmp2_valid = tl.reshape(...)`。

| 输入形状 | 选中的 `R2BLOCK_SUB × R1BLOCK_SUB` | 对应路径 |
| --- | --- | --- |
| `(16, 8, 257)` | `16 × 64` | `257 % 64 = 1`，第五块每行只有一列有效。三条更新复用条件。 |
| `(32, 64, 512)` | `32 × 512` | 两轴均整除，状态直接采用 `*_next`。 |

在已安装对应提交的 torch_npu 环境中，从测试仓库根目录运行以下命令。

```bash
export PYTHONPATH="$PWD/test:$PWD/test/_inductor${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_welford_persistent_accuracy.py \
  test/_inductor/test_reduction_mask_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestLoopedWelfordAccuracy or TestReductionMaskCodegen or looped_multi_axis_welford_reuses_state_mask'
```

上面的分块是当次设备选择，回归测试检查数值与生成条件的复用，不固定调优结果。
验证覆盖生成代码和正确性，未测量设备耗时。
同一原始 PR 的另一项独立改动见[将行级 rsqrt 移出输出循环](welford-rsqrt-pr51565.html)。

[pr]: https://gitcode.com/Ascend/pytorch/pull/51564/diffs
[parent]: https://gitcode.com/Ascend/pytorch/pull/51190/diffs
[base]: https://gitcode.com/Ascend/pytorch/blob/530ca48d9d917d2eabf28181be251d7554335e8d/torch_npu/_inductor/codegen/triton.py#L4542
[commit]: https://gitcode.com/luqichao/pytorch_new/commit/7880f4412e3d6d14acadecc43c4982df0aea5191
[proof-origin]: https://gitcode.com/luqichao/pytorch_new/commit/3cae74a44c14d2ea9e0f4ab37451bab06c0a50fc
[where-origin]: https://gitcode.com/luqichao/pytorch_new/commit/d60bd7778cefc80b1b06ba76b6973a45f0c8cd4d
[old]: ../../../issue-logs/codegen/welford-divisible-mask-and-shared-where.html
[condition]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4158
[numels]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L2608
[mask]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L471
[shared]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4576
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4964
[outer]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4649
[result]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/torch_npu/_inductor/codegen/triton.py#L4347
[unit]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_reduction_mask_codegen.py#L105
[device]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_var_mean.py#L305
[existing]: https://gitcode.com/luqichao/pytorch_new/blob/7880f4412e3d6d14acadecc43c4982df0aea5191/test/_inductor/test_welford_persistent_accuracy.py#L131
[recorder]: https://github.com/limbochao/torch-learn/blob/0e5c525733ed3cad0476e1a1c542f87549d181b9/scripts/tools/autotune_tiling.py#L44
