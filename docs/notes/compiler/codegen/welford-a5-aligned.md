---
title: A5 Welford 对齐列宽的整行预加载与半行候选对照
---

# A5 Welford 对齐列宽的整行预加载与半行候选对照

[A5 Welford 七项优化][study] · 第 7 项 · [提交 d5c75238ea][commit]

**作用是将[参数跨行复用][preload]扩展到能被 8 整除的列宽。**
[1216 行的测试函数][case] 对 FP16 输入做 `native_layer_norm([8192])`。
虽然用例名保留了原模型中的 256，实际归约长度是 8192。
每一行都使用同一对权重、偏置，列数对齐后仍然存在跨行复用机会。

对比相邻两个提交，1216 行用例选中整行后，Inductor 每次 forward 从 21.814 降至 17.583 µs，
下降约 19.4%。5184 行则仍选半行，未使用新增的预加载。

## 改动范围

[代码生成][guard] 去掉 `red_length % 8 == 0` 这一项排除条件。
仍要求 A5、静态二维、非持久化、归约长度在 `(4096, 8192]`、归约不分核、
图输入地址恰为列号，没有额外谓词、原地更新或组合子核。

[候选生成][tiles] 仅在有 `welford_row_preload` 标志、每块一行且覆盖完整归约轴时，
让 `X0BLOCK` 取行数除以向量核数的上取整，保持 `X0BLOCK_SUB=1` 并关闭展平。
任一条件不满足时，保留原来的分段选择和非对齐单行限制。
对齐宽度仍可选择半行和多行候选。

例如 1216 行在 56 个向量核上每程序最多处理 22 行。
55 个程序处理 1210 行，最后一个处理 6 行。
提前读取的两条 FP16 参数向量各有 8192 个元素。
实际需要的片上存储还取决于类型转换、缓冲与编译器调度，不能只按输入字节数估算。

## 用编译产物确认命中

`focus2` 中 1216 行和 4854 行均选中 `1 × 8192`。
前者的 `.ttadapter` 中，两次参数拷贝在行循环之前，输入的拷贝带偏移并位于循环中。

```mlir
    memref.copy %reinterpret_cast, %alloc : memref<1x8192xf16, strided<[8192, 1]>> to memref<1x8192xf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<1x8192xf16, strided<[8192, 1]>> to memref<1x8192xf16>
    scf.for %arg15 = %7 to %9 step %c1_i32  : i32 {
      memref.copy %reinterpret_cast_4, %alloc_5 : memref<1x8192xf16, strided<[8192, 1], offset: ?>> to memref<1x8192xf16>
```

两例的 profiler `Block Num` 均为 56。
独立的精度运行也记录到 `X0BLOCK` 为 22 和 87、`multibuffer=True`、`enable_flatten=False`。
由于再次编译时调优选择可能变化，性能运行用自身的中间表示确认命中。

## 定向结果

各列给出完整 forward 的 Inductor / 同轮 eager 耗时，单位为 µs。
表中列出 `focus2` 的片上形状和同轮比值，并与独立全量验收的 eager / Inductor 对照。

| 输入行数 | focus1，efcbbd9a9b | focus2，d5c75238ea | 片上形状 | 定向比值 | 全量比值 |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1216 | 21.814 / 24.022 | 17.583 / 24.403 | 1 × 8192 | 138.79% | 143.35% |
| 4854 | 82.167 / 80.306 | 75.778 / 79.721 | 1 × 8192 | 105.20% | 103.69% |
| 5184 | 97.113 / 92.559 | 101.304 / 97.310 | 2 × 4096 | 96.06% | **29.15%** |
| 5856，双 LayerNorm | 281.320 / 282.598 | 279.673 / 282.279 | 2 × 4096 | 100.93% | 100.91% |

前两例由 `2 × 4096` 变为整行，4854 行的 Inductor 耗时下降约 7.8%。
1216 行在全量和 `focus2` 的编译结果一致，全量 Inductor 为 17.170 µs，同轮 eager 为 24.613 µs。
5184 行和 5856 行仍选半行，不能把它们的波动归因于循环外加载。
5856 行一次 forward 包含两次 LayerNorm，两次调用都计入同一次 forward。

## 为什么不强制所有形状使用整行

另做了一次离线实验 `rank1`，用[批量设备 profiler][prof]对不同配置的内核各采 10 次，
取 `kernel_details.csv` 的 `Duration(us)` 平均值。仅对 5184 行补充几个运行时行块作比较。
以下选取多缓冲开启的配置。数值只用于解释候选差异，不参与正式验收。

| 行数 | 整行配置和耗时 | 半行配置和耗时 |
| ---: | --- | --- |
| 4854 | 每程序 87 行，69.810 µs | 每程序 88 行，79.063 µs |
| 5184 | 每程序 93 行，85.896 µs，改为 96 行时 73.850 µs | 每程序 96 行，86.560 µs |
| 5856 | 每程序 105 行，133.247 µs | 每程序 112 行，108.314 µs |

5856 行在这次对照中更适合半行。5184 行的 96 行分核在单独比较时较快，
但把相邻的对齐分核加入搜索后，`focus3` 实际选到了 `4 × 4096`，
该轮 Inductor 为 296.365 µs，eager 为 96.872 µs。
这次运行不足以把慢配置的选择归因于某个新增候选，分支没有保留额外的行块扩展。

## 回归验证

[调优单测][test] 在 56 个向量核和 `[5184, 8192]` 下验证整行配置有两种多缓冲状态，
`X0BLOCK=93` 与 `split_blocks=(93,)` 一致，同时存在 4096 列候选。
[代码生成单测][loadtest] 验证 8192 能进入预加载，8193 仍然回退。

按[验收环境][study]运行上述 4 例，检查选中的形状、加载位置、每次调用数量和计时。
单独精度检查中，四例各个输出相对 eager 的最大绝对误差均为 0.0009765625。
当前设备收益证据集中在 FP16 的 8192 列，其他列宽仍需按实际工作负载复核。

[commit]: https://gitcode.com/luqichao/pytorch_new/commit/d5c75238eaff07316d441b18dbeeef154bc40115
[preload]: welford-a5-preload.md
[case]: https://github.com/limbochao/torch-learn/blob/2795a0c5/scripts/tests/welford/test_welford_norm_perf_npu.py#L1286
[guard]: https://gitcode.com/luqichao/pytorch_new/blob/d5c75238ea/torch_npu/_inductor/codegen/triton.py#L5373
[tiles]: https://gitcode.com/luqichao/pytorch_new/blob/d5c75238ea/torch_npu/_inductor/runtime/triton_heuristics.py#L4252
[prof]: https://gitcode.com/luqichao/pytorch_new/blob/d5c75238ea/torch_npu/_inductor/runtime/triton_heuristics.py#L1503
[test]: https://gitcode.com/luqichao/pytorch_new/blob/d5c75238ea/test/_inductor/test_welford_autotune.py#L93
[loadtest]: https://gitcode.com/luqichao/pytorch_new/blob/d5c75238ea/test/_inductor/test_looped_welford_codegen.py#L84
[study]: welford-a5-95.md
