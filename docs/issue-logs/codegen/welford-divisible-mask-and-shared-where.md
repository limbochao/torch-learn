---
title: Welford 整除 tile 的 mask 消除与 tl.where 条件复用
---

# Welford 整除 tile 的 mask 消除与 tl.where 条件复用

`torch.var_mean(x, dim=(0, 2), correction=0)` 对连续 FP32 张量 `x[16, 8, 257]` 的第 0、2 维做统计。输出的 8 组各有 `16 × 257 = 4112` 个样本。NPU Inductor 用两层循环遍历归约轴，每个 tile 内的元素位置称为 lane。每条 lane 维护均值 `mean`、中心化平方差之和 `m2` 和有效样本数 `weight`。尾块中越过边界的 lane 应保留上一轮状态，否则即使读入的是零，计数和方差也会改变。

PR #50781 改了两处生成逻辑。归约长度能被实际 tile 整除时，编译器可以消去 R 轴边界比较。需要 mask 时，三条状态更新可以共用一次计算的条件。下面的 Triton DSL 摘自 2026-12-02 在 Ascend 950 上用相同输入生成的两个 `GridNpu` kernel，基线为 `0198c30dd1`，PR 提交为 `b32a601dfc`。[PR #50781][pr] · [基线 codegen][base]

## 整块也生成了逐元素边界比较

在这个 kernel 中，`x0` 是保留的第 1 维，`r2` 遍历长度 16，`r1` 遍历长度 257。原始 DSL 在两层循环中分别比较索引和轴长，并将结果一起传给 `tl.load`。从地址 `r1 + 257*x0 + 2056*r2` 也可以读出输入的 stride 为 `(2056, 257, 1)`。

```python
        for loop_r2 in range(loops_r2):
            r2 = (loop_r2 * R2BLOCK_SUB) + base_r2[:,None]
            r2_mask = r2 < r2_numel
            for loop_r1 in range(loops_r1):
                r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
                r1_mask = r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
```

修复在 `_welford_full_tiles_condition()` 中逐一检查归约轴。候选 kernel 必须启用 `optimize_mask`、采用 looped Welford，每个 R 轴都是长度已知且大于零的 tiling 轴，并且都没有按 program 切分。`codegen_static_numels()` 把这些轴的实际长度写入 kernel，`BLOCK_SUB` 仍由 autotune 候选决定。下面是 PR 生成的内层 mask 和紧接着的 load，外层 `r2_mask` 使用同一个整除条件。[整除条件][condition] · [生成轴 mask][axis-mask]

```python
                r1_mask = tl.full(r1.shape, True, tl.int1) if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else r1 < r1_numel
                tmp0 = tl.load(in_ptr0 + (r1 + 257*x0 + 2056*r2), r1_mask & r2_mask, other=0.0)
```

`tl.full(r1.shape, True, tl.int1)` 让每条 lane 都有效，同时保留 R 轴的张量形状，后面仍可与其他轴的 mask 广播或展平。下表用同一组 tile 宽度演算两个输入，表中宽度用于说明条件的取值。

| 输入 shape | 假设 `R2BLOCK_SUB=8`、`R1BLOCK_SUB=128` | 最后一块的处理 |
| --- | --- | --- |
| `(32, 64, 512)` | `32 % 8 == 0` 且 `512 % 128 == 0` | 两个 R 轴都恰好切完，可使用全真 mask。 |
| `(16, 8, 257)` | `16 % 8 == 0`，但 `257 % 128 == 1` | 第三个 `r1` tile 只有索引 256 有效，仍用边界 mask 保护读取和状态更新。 |

## 三条 tl.where 重复构造了同一个条件

即使需要尾块检查，`mean`、`m2`、`weight` 的有效 lane 也完全相同。原始 DSL 在三个 `tl.where` 的第一个参数中各自展开了一遍相同的表达式。每一行都将两个轴的 mask 恢复为 `[R2BLOCK_SUB, 1]` 和 `[1, R1BLOCK_SUB]`，组合后再展平为累加器的形状。

```python
                tmp2_mean = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
                tmp2_weight = tl.where(tl.reshape(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(r2_mask)) & tl.full([R2BLOCK_SUB], True, tl.int1)).reshape([R2BLOCK_SUB, 1]) & (tl.ravel(triton_helpers.promote_to_tensor(r1_mask)) & tl.full([R1BLOCK_SUB], True, tl.int1)).reshape([1, R1BLOCK_SUB])), [R2BLOCK_SUB, R1BLOCK_SUB]), [R2BLOCK_SUB* R1BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
```

PR 在 `reduction()` 中为带 mask 的多 R 轴 looped Welford 生成命名中间量。需要调整轴顺序时，mask 跟随 value 的排列，额外的语义 mask 也会并入最终条件。本例中的 `if not (...)` 由 tile 的编译期常量决定，只有存在 R 尾块的候选才需要计算 `tmp2_valid`。[共享条件的生成位置][shared-code]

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

同一 kernel 随后的三条状态更新如下。满足整除条件时直接采用 `*_next`，其余候选都用 `tmp2_valid` 决定每条 lane 是否更新。

```python
                tmp2_mean = tmp2_mean_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_mean_next, tmp2_mean)
                tmp2_m2 = tmp2_m2_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_m2_next, tmp2_m2)
                tmp2_weight = tmp2_weight_next if (257 % R1BLOCK_SUB == 0 and 16 % R2BLOCK_SUB == 0) else tl.where(tmp2_valid, tmp2_weight_next, tmp2_weight)
```

省去状态选择还要求 mask 的语义允许这样做。只含 R 边界时，整除条件已经足够。若还含外层行 mask，只有 `welford_reduce` 的多 R 轴连续布局、无需 permute、且没有额外 `_load_mask` 时，才可将行 mask 移到规约后的三个结果上，无效行在此处置零。有额外 load mask 的路径继续按该条件更新。用于识别首个有效样本的 `tl.where(tmp2_weight == 0, ...)` 仍负责状态初始化。[状态选择与外层 mask][outer-code]

## 设备验证与复现

在 Ascend 950、PyTorch 2.13.0、torch_npu 2.13.0.dev20261129、Triton 3.6.0 环境中，5 个 mask 规则测试和 2 个 `var_mean` 设备测试全部通过。设备用例使用 `dynamic=False`、`fullgraph=True` 并关闭 persistent reduction，对方差与均值分别和 eager 比较（`atol=1e-5`、`rtol=1e-3`）。上述两种 shape 在基线和 PR 都生成了一个 `GridNpu` kernel。基线的三个状态选择各自内联 mask，PR 的每个 kernel 只出现一次 `tmp2_valid = tl.reshape(...)`。这里验证的是生成代码和数值，设备耗时未测。[mask 规则测试][test-mask] · [多轴设备回归][test-var]

在已加载对应版本 CANN 和 torch_npu 的环境中，从 Ascend/pytorch 仓库根目录运行这 7 个用例。

```bash
export PYTHONPATH="$PWD/test${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q test/_inductor/test_reduction_mask_codegen.py test/_inductor/test_var_mean.py \
  -k 'TestReductionMaskCodegen or looped_multi_axis_welford_reuses_state_mask'
```

[pr]: https://gitcode.com/Ascend/pytorch/merge_requests/50781
[base]: https://gitcode.com/Ascend/pytorch/blob/0198c30dd1d65b6170f45842f303da447ac2b24b/torch_npu/_inductor/codegen/triton.py#L4274
[condition]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/torch_npu/_inductor/codegen/triton.py#L4116
[axis-mask]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/torch_npu/_inductor/codegen/triton.py#L472
[shared-code]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/torch_npu/_inductor/codegen/triton.py#L4520
[outer-code]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/torch_npu/_inductor/codegen/triton.py#L4594
[test-mask]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/test/_inductor/test_reduction_mask_codegen.py#L111
[test-var]: https://gitcode.com/luqichao/pytorch_new/blob/b32a601dfc37109a8f75ebd101069ddcaf58dd0b/test/_inductor/test_var_mean.py#L305
