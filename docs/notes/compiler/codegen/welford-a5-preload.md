---
title: A5 Welford 非对齐列向量的整行预加载
---

# A5 Welford 非对齐列向量的整行预加载

[A5 Welford 七项优化][study] · 第 6 项 · [提交 efcbbd9a9b][commit]

**作用是让同一个程序处理的多行共享一次参数加载。** 对静态二维 Welford，
把只依赖列号的图输入放到行循环外。这里的“非对齐”指列数不能被 8 整除，
与输入指针的起始地址是否对齐是两个独立条件。

在 374×5036 上，Inductor 每次 forward 的定向耗时从 11.654 降至 6.768 µs，下降约 41.9%。
同形状在全量验收中却用了 111.682 µs。两次测试的差异需要结合编译结果和设备波动来看。

## 先看 374 × 5036

对连续的二维 LayerNorm，输入的位置为 `5036 × 行号 + 列号`，
权重和偏置的位置都是列号。`head_perf` 选中 `2 × 2518`，
一行归约两段。虽然该配置整除，计算不同段时使用的权重和偏置仍随段起点变化。

改为 `1 × 5036` 后，一个子块覆盖一整行。每个程序可以先各读一次权重、偏置，
再循环处理自己负责的若干行。输入本身仍需根据行号加载。
以下摘自 `focus1` 对应的 `output_code.py`，两行出现在循环之前。

```python
    in_ptr1_row = tl.load(in_ptr1 + tl.arange(0, R1BLOCK_SUB)[None, :]).to(tl.float32) if R1BLOCK_SUB == 5036 and X0BLOCK_SUB == 1 else None
    in_ptr2_row = tl.load(in_ptr2 + tl.arange(0, R1BLOCK_SUB)[None, :]).to(tl.float32) if R1BLOCK_SUB == 5036 and X0BLOCK_SUB == 1 else None
```

循环体内的使用点保留原有读取作为另一个编译分支。

```python
            tmp18 = in_ptr1_row if R1BLOCK_SUB == 5036 and X0BLOCK_SUB == 1 else tl.load(in_ptr1 + (r1), r1_mask, other=0.0).to(tl.float32)
            tmp21 = in_ptr2_row if R1BLOCK_SUB == 5036 and X0BLOCK_SUB == 1 else tl.load(in_ptr2 + (r1), r1_mask, other=0.0).to(tl.float32)
```

两个 `BLOCK_SUB` 都是编译期常量。对于整行单行候选，无掩码读取只覆盖列 0 至 5035。
对于半行或多行候选，原列偏移与尾部谓词仍然生效。

## 怎样证明加载可以提前

[加载入口][load] 先排除间接索引和依赖临时变量的掩码，再由
[`_preload_welford_input`][guard] 判断能否把这次读取提前。

- A5 的向量化非持久化 Welford，恰有两个静态轴，外层行轴参与分核，归约轴不参与分核，
  两个轴均不属于组合子核。列数大于 4096 且不超过 8192。该提交先处理非对齐宽度。
- 读取来自图输入，符号表达式必须等于归约轴本身，生成的索引字符串也必须等于该轴名。
  `2*r1`、`r1+1`、包含行号的地址均不适用。
- 只允许归约轴的边界掩码。不允许额外的 `_load_mask`、`_load_other` 或语义谓词。
  原有的 FP16 到 FP32 转换继续保留。
- 排除有写后修改、原地更新或原地参数映射的 kernel，防止多行之间错误复用旧值。

[生成代码][emit] 按指针变量保存需要提前读取的表达式，放在行循环之前。
确实存在这样的读取才设置 `welford_row_preload` 元数据，供候选生成使用。

## 一个程序负责多少行

[整除候选生成][block] 分开设置两个量。`X0BLOCK_SUB=1` 表示片上每次算一行，
`X0BLOCK=ceil(M / 向量核数)` 表示程序最多处理多少行。两者可以不同。
同步更新 `split_blocks`，分别保留多缓冲开和关，并对这种配置设置 `enable_flatten=False`。
后续调优仍可选其他形状。

以 56 个向量核为例，374 行按每程序 7 行分为 54 个程序。
前 53 个程序处理 371 行，最后一个程序处理剩余 3 行。
理想情况下每条参数向量只需在每个程序入口读取一次。
这个推算描述中间表示中的读取次数，不能直接当作片外总线流量。

在选中的 `.ttadapter` 中，两次拷贝在 `scf.for` 之前，带行偏移的输入拷贝留在循环中。

```mlir
    memref.copy %reinterpret_cast, %alloc : memref<1x5036xf16, strided<[5036, 1]>> to memref<1x5036xf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<1x5036xf16, strided<[5036, 1]>> to memref<1x5036xf16>
    scf.for %arg15 = %7 to %9 step %c1_i32  : i32 {
      memref.copy %reinterpret_cast_4, %alloc_5 : memref<1x5036xf16, strided<[5036, 1], offset: ?>> to memref<1x5036xf16>
```

[独立编译实验][issue]证明 4226 和 5036 列的输入在默认展平配置下可导致 BiShengIR 进程崩溃。
关闭展平后可以编译。该限制只作用于特定候选，未改全局编译器选项。

## 定向验证

下面两批使用相同的四个输入形状，各列为完整 forward 的 Inductor / 同轮 eager，单位为 µs。
两批均采满 10 次。程序数由独立的 `focus1` 编译产物和 profiler 核对。
最后一列是七项合入后全量验收的同轮 eager / Inductor，用来检查定向收益能否复现。

| M × N | head_perf | preload_perf | 定向比值 | 程序数 | 全量比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 374 × 5036 | 11.654 / 7.559 | 6.768 / 7.691 | 113.65% | 54 | **6.69%** |
| 384 × 5036 | 11.614 / 7.558 | 6.562 / 7.758 | 118.23% | 55 | 109.70% |
| 361 × 4924 | 10.005 / 7.227 | 6.544 / 7.356 | 112.41% | 52 | **90.49%** |
| 199 × 4226 | 6.092 / 5.750 | 4.633 / 5.631 | 121.55% | 50 | 101.82% |

四份 `focus1` 的 IR 都有循环前两次拷贝和 `1 × N` 归约。
其中 384 行在 `focus1` 的 eager 少一条记录，原始比值和完整复测见[总结][study]。
374 行在 `focus1` 和全量验收中使用相同的 `.ttadapter` 和 54 个程序，
耗时分别为 7.265 和 111.682 µs。全量时预加载仍生效，现有数据无法解释全部波动。
单独的精度检查中，四例相对 eager 的最大绝对误差均不超过 0.00390625。

运行 [`TestWelfordRowLoadHoisting`][test] 检查合法索引与拒绝路径，
再运行 `TestWelfordAutotune` 检查无预加载标志时不会额外产生非对齐的单行整块，
有标志时分核大小、展平和去重条件均正确。对齐列宽的验证见[下一项优化][aligned]。

[commit]: https://gitcode.com/luqichao/pytorch_new/commit/efcbbd9a9b2652ce528106229236625506a7317f
[load]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/torch_npu/_inductor/codegen/triton.py#L5537
[guard]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/torch_npu/_inductor/codegen/triton.py#L5373
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/torch_npu/_inductor/codegen/triton.py#L2706
[block]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/torch_npu/_inductor/runtime/triton_heuristics.py#L4250
[test]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/test/_inductor/test_looped_welford_codegen.py#L84
[issue]: ../../../issue-logs/codegen/welford-a5-bishengir-flatten.md
[study]: welford-a5-95.md
[aligned]: welford-a5-aligned.md
