---
title: A5 上 Welford 融合 LayerNorm 的跨行块读取
---

# A5 上 Welford 融合 LayerNorm 的跨行块读取

在 Ascend 950PR（A5）上，Inductor 将重排、残差相加和 LayerNorm 融合进一个 persistent Welford kernel。
原版生成的 SIMD kernel 在读取跨物理行的输入时退化成逐元素标量读，子图 device 耗时为 **773.317 µs**。
codegen 改成按整周期读取后，耗时降到 **18.751 µs**，比同轮 eager 的 **20.790 µs** 低 **9.8%**。
基线为 Ascend/pytorch `master` 的 `7385c4c9e5`，优化验证提交为 `7dbdfbd1fe`。
[Profiler 汇总](assets/welford-periodic-load-a5/profile-summary.csv) · [优化提交][fix]

## 复现子图和输入

子图对 `a` 执行 `permute(1, 0, 2)`、连续拷贝和 `reshape`，与 `b` 相加后，在最后一维做带
`weight`、`bias` 的 LayerNorm，`eps=1e-6`。Eager 路径产生拷贝、加法和 LayerNorm 三个 device task。
Persistent Welford 在同一个 kernel 内统计每行归一化所需的均值和方差。
[独立 eager forward][eager] · [复现步骤][repro]

| 输入 | Shape | Stride | Dtype | Storage offset |
| --- | --- | --- | --- | ---: |
| `a` | `[32, 99, 870]` | `[86130, 870, 1]` | FP16 | 0 |
| `b` | `[99, 58, 480]` | `[27840, 480, 1]` | FP16 | 0 |
| `weight` | `[480]` | `[1]` | FP16 | 0 |
| `bias` | `[480]` | `[1]` | FP16 | 0 |

## 原版 SIMD 为什么慢

`y0` 选定一组，`x1` 是组内 LayerNorm 行，`r2` 是行内元素。逻辑坐标 `t = 480*x1 + r2` 每走过 870 个元素，
就要跳到 `a` 的下一条物理行。例如 `x1=1` 时，相邻的 `r2=389` 和 `r2=390` 分别落在前一物理行末尾和
下一物理行开头，物理地址相差 `86130 - 869`。行号的整除和列号的取模都依赖 `x1` 和 `r2`。
在这个索引中，`480*x1` 的最大余数是 840，与最大 `r2=479` 相加会跨过除数 870。现有整除拆分要求
各项的余数相加时不会进位。原版 Triton DSL（kernel 的生成代码）保留了这两个轴合在一起的整除和取模。
[基线的整除拆分条件][linearization]

~~~python
tmp0 = tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0).to(tl.float32)
~~~

在 Triton Ascend 的 TTAdapter 中间表示里，内层 `scf.for` 每轮执行 `arith.divsi` 和 `arith.remsi`，
再从只有一个元素的 `memref` 读取 FP16 值。该循环带有 `DiscreteMemAccess` 标记。以下为原版片段。

~~~mlir
            %50 = arith.divsi %49, %c870_i32 : i32
            %51 = arith.muli %50, %c86130_i32 : i32
            %52 = arith.addi %10, %51 : i32
            %53 = arith.remsi %49, %c870_i32 : i32
            %54 = arith.addi %52, %53 : i32
            %55 = arith.index_cast %54 : i32 to index
            %reinterpret_cast_22 = memref.reinterpret_cast %arg2 to offset: [%55], sizes: [1], strides: [1] : memref<?xf16> to memref<1xf16, strided<[1], offset: ?>>
            %56 = memref.load %reinterpret_cast_22[%c0] : memref<1xf16, strided<[1], offset: ?>>
            %inserted = tensor.insert %56 into %arg26[%arg23, %c0, %arg25] : tensor<2x1x480xf16>
            scf.yield {DiscreteMemAccess} %inserted : tensor<2x1x480xf16>
~~~

CANN 的 `aiv_scalar_time(us)` 中位数为 **770.266 µs**，相当于原 kernel 耗时中位数的 99.6%。
在 v2.10.0 上，用同一份索引 DSL 和输入固定分块 `Y0BLOCK=2`、`X1BLOCK_SUB=16` 做对照，
SIMD（`num_warps=1`）为 **831.829 µs**，SIMT_ONLY（`num_warps=32`）为 **42.303 µs**，同期 eager 为
**20.072 µs**。SIMT_ONLY 把离散读取分给线程并行执行。它的 TTIR 仍有 `divsi` 和 `remsi`，每个 lane 仍要
计算自己的物理行号和列号。这组对照使用 PyTorch `2.10.0+cpu`、torch_npu `2.10.0.post8.dev20261209`
和 Triton Ascend `3.6.0+dev20261209182102`，各采集 32 次 forward。
[SIMD 与 SIMT_ONLY 的 device 数据](assets/welford-periodic-load-a5/profile-summary.csv)

## 按物理行读取一个完整周期

设物理行宽为 `P`，同一组内两条物理行的 stride 为 `S`，归约宽度为 `R`，外层组的起点为 `B`。
codegen 匹配以下地址形态。

~~~text
t = R*x + r
index = B + S*(t // P) + (t % P)
~~~

令 `g = gcd(P, R)`。`P/g` 条逻辑行和 `R/g` 条物理行各有 `lcm(P, R)` 个元素。当块从
`x = k*(P/g)` 开始时，`t` 按行优先顺序枚举该周期的连续逻辑坐标。于是 `t // P`、`t % P`
依次对应物理行号和列号，可以先读取 `[R/g, P]` 的 tile，再在 kernel 内 reshape 为原 LayerNorm 布局。

本例 `gcd(870, 480)=30`。每块读取 `16*870 = 29*480 = 13,920` 个元素，58 条逻辑行由两个完整块覆盖。
`y0` 循环只遍历有效组，persistent reduction 覆盖全部 480 个 reduction lane。匹配条件只允许这些轴的边界
mask，因此每个块读取的地址与原 load 的有效地址一一对应。下面是改动后生成的同一条 load。

~~~python
tmp0 = (tl.reshape(tl.load(in_ptr0 + (870*y0 + ((x1_loop_offset // 29) * 16 + tl.arange(0, 16))[:, None] * 86130 + tl.arange(0, 870)[None, :])), [29, 1, 480]) if WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29 else tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0)).to(tl.float32)
~~~

每条物理行中的 870 个元素连续，物理行之间仍按 stride 86130 跳转。TTAdapter 生成二维 `memref.copy`，
原来逐元素做的整除和取模被替换为每块一次 `x1_loop_offset // 29`。随后 `reshape` 将已经读入的
`[16, 870]` tile 变成 `[29, 1, 480]`，供原 FP32 归约使用。两条路径复用相同的输入张量和布局。

~~~mlir
        %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%20], sizes: [16, 870], strides: [86130, 1] : memref<?xf16> to memref<16x870xf16, strided<[86130, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x870xf16>
        memref.copy %reinterpret_cast, %alloc : memref<16x870xf16, strided<[86130, 1], offset: ?>> to memref<16x870xf16>
        %21 = bufferization.to_tensor %alloc restrict writable : memref<16x870xf16>
        %reshape = tensor.reshape %21(%cst_1) : (tensor<16x870xf16>, tensor<3xi64>) -> tensor<29x1x480xf16>
~~~

## Codegen 匹配范围

1. `NPUIndexTritonKernel.load` 复用 `IndexingOptions`。`_codegen_periodic_welford_load` 匹配共享被除数和静态行宽
   的 `FloorDiv`、`ModularIndexing`，以及外层标量轴的静态仿射基址。入口限定在 A5 静态 SIMD persistent
   Welford，单归约轴、32 位索引、FP16 或 BF16 源。归约轴位于 tile 末维，向量化轴在 program 内从零开始循环。
   [地址匹配实现][matcher] · [load 生成入口][load]
2. codegen 用 `gcd(P, R)` 推导周期，要求逻辑行数是周期的整数倍，且提升到 FP32 后的单个 tile 最多占四分之一 UB
   （片上缓冲区）。统一坐标轴、动态轴、有额外 load mask、存在尾块或超出预算的周期走标准 load 路径。
   [安全条件与块读生成][matcher]
3. runtime 从 `welford_load_period` 生成一个启用 `WELFORD_BLOCK_LOAD` 的候选。编译期条件同时检查
   `X1BLOCK_SUB` 是否等于完整周期，常规候选走原索引分支。实测选中 `Y0BLOCK=2`、`X1BLOCK_SUB=29`、
   `R2BLOCK_SUB=480`、`multibuffer=False`。同一块改用双缓冲时，固定配置实验报 UB overflow。
   [候选配置生成][tiling]

## A5 验证

主实验使用 CANN `9.3.0-beta.1`、PyTorch `2.16.0.dev20261102+cpu`、torch_npu `2.16.0.dev20261211`
和 Triton Ascend `3.6.0+dev20261210182109`。torch_npu 和 Triton Ascend wheel 来自
`torch-learn/scripts/tools` 的 daily 下载工具。基线和优化共用相同 wheel，分别加载两个提交的 Python codegen。
[环境和复现命令][repro]

启用 `TORCHINDUCTOR_ENABLE_WELFORD=1`，使用
`torch.compile(fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")`。三个路径在同一张 A5、
同一个 stream 上复用固定种子生成的输入。各预热 40 次，按路径正序和逆序各采集 32 次。
计时使用 `torch_npu.profiler` 导出的 `kernel_details.csv`。用 marker 划分 forward，累加该段内全部算子的
`Duration(us)`，排除 marker，最后取每次 forward 设备耗时之和的中位数。

| 路径 | 每次 forward 的 device task 数 | Device µs/forward | Welford kernel `aiv_scalar_time(us)` |
| --- | ---: | ---: | ---: |
| Eager | 3 | 20.790 | — |
| Master Welford SIMD | 1 | 773.317 | 770.266 |
| 整周期块读 Welford SIMD | 1 | 18.751 | 1.568 |

优化前后输出逐元素相等，两条路径都通过与 eager 的 `assert_close(rtol=5e-3, atol=5e-3)`。
采集前后已校验输入的值、shape、stride、dtype 和 storage offset。默认 `torch.compile` 模式复测时，
优化后为 **18.784 µs**，同期 eager 为 **21.260 µs**，各采集 64 次。两轮主实验采集前后卡上均无其他进程。
设备健康检查记录了互联告警 `8F180A00`，表中是从模型提取的子图在单卡单流上的 device 耗时。
[最终计时汇总](assets/welford-periodic-load-a5/profile-summary.csv)

A5 上的 `TestPersistentWelfordAccuracy` 共通过 18 项测试。新增用例使用物理行宽 432、归约宽度 224，
推导出 27 行的逻辑周期。54 行时生成块读，裁到 53 行时走标准 load，两个结果都与 eager 对齐。
[不同宽度和尾块回归用例][test]

[fix]: https://gitcode.com/luqichao/pytorch_new/commit/7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111
[matcher]: https://gitcode.com/luqichao/pytorch_new/blob/7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111/torch_npu/_inductor/codegen/triton.py#L5002-L5083
[load]: https://gitcode.com/luqichao/pytorch_new/blob/7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111/torch_npu/_inductor/codegen/triton.py#L5168-L5176
[tiling]: https://gitcode.com/luqichao/pytorch_new/blob/7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111/torch_npu/_inductor/runtime/triton_heuristics.py#L4124-L4142
[test]: https://gitcode.com/luqichao/pytorch_new/blob/7dbdfbd1febd11f612fb73a4b02a1d8f61dd7111/test/_inductor/test_welford_persistent_accuracy.py#L124-L153
[linearization]: https://gitcode.com/Ascend/pytorch/blob/7385c4c9e56e8ce11296d7073fc41f9e94ca913f/torch_npu/_inductor/codegen/ir.py#L1305-L1375
[eager]: https://github.com/limbochao/torch-learn/blob/main/scripts/repro/welford_periodic_load_a5/eager_forward.py
[repro]: https://github.com/limbochao/torch-learn/tree/main/scripts/repro/welford_periodic_load_a5
