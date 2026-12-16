---
title: A5 Welford 全归约如何证明所有位置的计数相同
---

# A5 Welford 全归约如何证明所有位置的计数相同

[A5 Welford 七项优化][study] · 第 1 项 · [提交 ef79a52d42][commit]

`full_reduction` 对 FP32 的 `[2, 4096]` 输入执行 `torch.var_mean(x, correction=0)`，返回两个标量。
**作用是让 1024 个位置共用一个计数。** 当一个程序按整块处理全部元素时，
各位置的计数总是同步递增。循环只需维护一份计数，也省去了按位置选择是否更新的指令。

## 一次 forward 的设备耗时

| 批次 | Inductor (µs) | eager (µs) | eager / Inductor |
| --- | ---: | ---: | ---: |
| 基线 | 3.035 | 2.416 | 79.59% |
| 早期单项实验 `full1_run` | 2.225 | 2.587 | 约 116.3% |
| 前六项合入 `focus1` | 2.626 | 2.705 | 103.03% |
| 七项合入后全量 | 2.603 | 3.002 | 115.36% |

单项实验相对基线的 Inductor 耗时下降约 26.7%。各批次的 eager 也有变化，
表中每一行都使用本轮 eager 计算比值。单项实验的比值由表内耗时估算。
对照早期 `full1` 代码与[最终判断条件][guard]，提交时增加了对 `welford_reduce` 类型和
归约轴数量的显式检查。下文用合入后的产物核对该用例仍命中优化。

## 标成 split 的轴为什么还能用等计数

`BLOCK` 决定一个 Triton 程序负责多大的范围，`BLOCK_SUB` 决定循环内每次计算多少个元素。
标成 split 说明该轴参与程序的起点计算。单轴全归约中它也可以只分给一个程序。

1. 分核轴的 `BLOCK` 属于运行时参数。[运行时配置][code] 的 `set_reduction_runtime_blocks_to_numel`
   将名称以 `r` 开头且属于运行时参数的分核块设为轴长，并同步 `split_blocks`。
2. 这次用 `BestTilingRecorder` 实际记录到 `R0BLOCK=8192`，`R0BLOCK_SUB=1024`，
   profiler 的 `Block Num` 为 1。程序从 0 开始，共循环 8 次。
3. 令 j 为块内位置，范围是 0 到 1023。位置 j 处理 j、j+1024、…、j+7168，
   每个位置都处理 8 个元素。均值和 M2 仍按位置保存，计数可共用一个标量。
   M2 表示每个观测值与当前均值之差的平方和。

在 [`_welford_full_tiles_condition`][guard] 中，
仅对开启 Welford 的 A5 普通单轴 `welford_reduce` 放宽 split 限制。
协作归约、组合内核的子核和 `welford_combine` 不使用这个例外。
原有的静态正长度、tiling 轴和 `optimize_mask` 检查继续生效。
如果实际编译的 `BLOCK_SUB` 不能整除长度，仍逐元素处理边界。

## 生成产物如何验证

`focus1/full_reduction` 的 `output_code.py` 在循环前选择计数类型，在循环内计算加载掩码。

```python
    if 8192 % R0BLOCK_SUB == 0:
        tmp2_weight = 0.0
    else:
        tmp2_weight = tl.zeros([R0BLOCK_SUB], tl.float32)
    for loop_r0 in range(loops_r0):
        r0 = (loop_r0 * R0BLOCK_SUB) + base_r0
        r0_mask = tl.full(r0.shape, True, tl.int1) if (8192 % R0BLOCK_SUB == 0) else r0 < min(R0BLOCK+r0_offset, r0_numel)
```

在基线与复测选中的 `.ttadapter` 中，循环都以 1024 个位置计算。
比较 `scf.for` 跨迭代携带的状态可直接观察优化是否生效。

| 状态或指令 | 基线 06654998ae | 定向复测 focus1 |
| --- | --- | --- |
| 第一个、第二个状态 | 各为 `tensor<1024xf32>` | 各为 `tensor<1024xf32>` |
| 第三个状态 | `tensor<1024xf32>` | `f32` |
| 整个文件的 `arith.select` 数量 | 4 | 0 |

全量验收与 `focus1` 的 `.ttadapter` 逐字节相同，两次运行的 `Block Num` 都是 1。
因此两轮的比值差异无法归因于新增的编译优化。
固定种子 42 的数值检查中，方差与 eager 相同，均值的绝对误差约为 2.91e-11。

## 回归检查

运行 `test/_inductor/test_reduction_mask_codegen.py` 的
`test_full_welford_split_axis_is_a_single_program`，同时检查运行时块和生成条件。
再运行[性能脚本][perf]的 `test_TC_FULL_PERF_001_full_reduction_perf`，
对照实际分块、程序数、循环状态和两个输出。若以后允许一个归约轴被多个程序共享，
必须重新检查上述起点和计数证明。

[整块 mask 的基础机制](welford-pr51564-design-and-validation.md)

[study]: welford-a5-95.md
[commit]: https://gitcode.com/luqichao/pytorch_new/commit/ef79a52d426b241d3317e85401dd650782505c6f
[code]: https://gitcode.com/luqichao/pytorch_new/blob/ef79a52d42/torch_npu/_inductor/runtime/triton_heuristics.py#L3528
[guard]: https://gitcode.com/luqichao/pytorch_new/blob/ef79a52d42/torch_npu/_inductor/codegen/triton.py#L4303
[perf]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py#L582
