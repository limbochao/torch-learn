---
title: A5 上 Welford 融合 LayerNorm 的跨行块读取
---

# A5 上 Welford 融合 LayerNorm 的跨行块读取

## 一句话总结

在 Ascend 950PR（A5）上，Inductor 将“重排（`permute` + `reshape`）+ 残差相加 + LayerNorm”融合进一个 persistent Welford SIMD kernel。

- **问题**：`reshape` 后的每一条 LayerNorm 逻辑行（宽 480）会跨越原输入张量的物理行边界（宽 870），导致原版 codegen 无法生成连续向量访存，退化成**逐元素标量读取**，单次子图耗时高达 **773.317 µs**（标量耗时占 99.6%）。
- **解法**：利用物理行宽（870）和逻辑行宽（480）的**最小公倍数周期**（16 条物理行 = 29 条逻辑行 = 13,920 个元素），改为按物理行整块搬运 `[16, 870]` 到片上内存（UB），再在片内 `reshape` 成 `[29, 1, 480]`。
- **效果**：子图 device 耗时从 **773.317 µs** 降到 **18.751 µs**（**加速 41.2×**），比同轮 eager（**20.790 µs**）还快 **9.8%**。

> 基线提交：Ascend/pytorch `master` `7385c4c9e5`；优化验证提交：`7dbdfbd1fe`。

---

## 1. 复现子图与数据布局

子图先对输入 `a` 做 `permute(1, 0, 2)`、连续化拷贝和 `reshape`，再与残差 `b` 相加，最后在最后一维（长度 480）做 LayerNorm（`eps=1e-6`）：

~~~python
def eager_forward(values, residual, weight, bias):
    aten = torch.ops.aten
    permuted = aten.permute.default(values, [1, 0, 2])          # [32, 99, 870] -> [99, 32, 870]
    contiguous = aten.clone.default(permuted, memory_format=torch.contiguous_format)
    reshaped = aten.reshape.default(contiguous, [99, 58, 480])  # 32 * 870 == 58 * 480 == 27840
    summed = aten.add.Tensor(reshaped, residual)                # [99, 58, 480]
    normalized = aten.native_layer_norm.default(summed, [480], weight, bias, 1e-6)[0]
    return (normalized,)
~~~

| 输入 | Shape | Stride | Dtype | Storage offset |
| --- | --- | --- | --- | ---: |
| `a` (`values`) | `[32, 99, 870]` | `[86130, 870, 1]` | FP16 | 0 |
| `b` (`residual`) | `[99, 58, 480]` | `[27840, 480, 1]` | FP16 | 0 |
| `weight` | `[480]` | `[1]` | FP16 | 0 |
| `bias` | `[480]` | `[1]` | FP16 | 0 |

Eager 路径会拆成“拷贝 + 加法 + LayerNorm”共 3 个 device task；Inductor 将它们融合成 1 个 persistent Welford kernel，省掉了中间结果落回显存的开销。

在融合后的 `[99, 58, 480]` 逻辑视图中，kernel 使用三个坐标轴：

- `y0 ∈ [0, 99)`：外层组号（对应 `permute` 后的第 0 维）
- `x1 ∈ [0, 58)`：组内的 LayerNorm 行号（每行独立做一次归一化）
- `r2 ∈ [0, 480)`：行内归约元素下标

---

## 2. 为什么原版 SIMD 这么慢？

### 2.1 物理行与逻辑行错位（跨行问题）

Inductor 融合掉中间 `clone` 后，kernel 直接从原张量 `a`（`[32, 99, 870]`，stride `[86130, 870, 1]`）读数。
固定一个组 `y0` 时，这一组在物理内存里由 **32 条物理行**组成：

- 每条物理行内部有 **870** 个连续元素（stride = `1`）；
- 相邻两条物理行之间隔着其他 98 个组，首地址相差 **86130**（`99 * 870`）。

而融合后的 LayerNorm 要按每行 **480** 个元素来切分这 `32 × 870 = 27840` 个元素（共 58 条逻辑行）。由于 `870` 不是 `480` 的整数倍，逻辑行很快就会**横跨两条不连续的物理行**：

~~~text
物理内存布局（固定 y0）：每条物理行 870 个连续元素，行间跳跃 stride = 86130

物理行 0: [ 0 ......... 479 | 480 ......... 869 ]   ── 跳跃 86130 ──┐
          |<-- 逻辑行 x1=0 ->|<-- x1=1 前半(390) -->|                │
                                                                    ▼
物理行 1: [ 0 ... 89 | 90 .............. 569 | 570 ... 869 ]
          |<- x1=1 ->|<---- 逻辑行 x1=2 ---->|<- x1=3 前半 ->
           后半(90)
~~~

可以看到：

- `x1 = 0`（逻辑偏移 `0..479`）完全落在物理行 0 内；
- `x1 = 1`（逻辑偏移 `480..959`）在 `r2 = 389` 和 `r2 = 390` 之间**跨行了**：前 390 个元素在物理行 0 末尾，后 90 个元素跳到了物理行 1 开头，两处地址相差 `86130 - 869`。

### 2.2 编译器退化为逐元素标量读

为了定位任意元素 `(y0, x1, r2)`，原版索引先算出组内线性偏移 `t = r2 + 480 * x1`，再用商算物理行号、余数算列号：

~~~python
t = r2 + 480 * x1
offset = 870 * y0 + 86130 * (t // 870) + t % 870
~~~

在基线 `torch_npu/_inductor/codegen/ir.py` 中，`_floor_div_terms_do_not_carry` 要求各项对 870 取余之和仍小于 870，才能把整除拆开；而这里 `(480 * x1) % 870` 最大可达 840，加上最大 `r2 = 479` 会进位超过 870，因此 `x1` 和 `r2` 必须耦合在一起做除法和取余。

落到 Triton Ascend 的 TTAdapter IR 时，编译器无法识别出连续块访存，只能生成带 `DiscreteMemAccess` 标记的 `scf.for` 循环：**每个元素单独算一次 `divsi`/`remsi`，再从长度为 1 的 `memref` 里做标量 `memref.load`**：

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

主实验 profiler 数据直接印证了这一点：原版 SIMD kernel 耗时中位数 **773.317 µs**，其中 `aiv_scalar_time(us)` 高达 **770.266 µs**（占比 **99.6%**），几乎全部时间都耗在标量访存上。

### 2.3 对照：如果改用 SIMT_ONLY 会怎样？

在 v2.10.0 上用同一份索引 DSL 和输入（固定 `Y0BLOCK=2`、`X1BLOCK_SUB=16`）做了对照实验：

- `SIMT_ONLY`（`num_warps=32`）把离散读取分摊给多个线程并行执行，标量耗时大幅下降，总耗时从 831.829 µs 降到 **42.303 µs**；
- 但它的 TTIR 里每个 lane 仍然要算 `divsi`/`remsi` 做离散地址读取，依然比 eager（20.072 µs）慢一倍多。

<details markdown="1">
<summary>SIMT_ONLY 对照实验数据与 TTIR 片段</summary>

环境：PyTorch `2.10.0+cpu`、torch_npu `2.10.0.post8.dev20261209`、Triton Ascend `3.6.0+dev20261209182102`，各采集 32 次 forward（中位数）：

| 路径 | `num_warps` | Device µs/forward | `aiv_scalar_time(us)` |
| --- | ---: | ---: | ---: |
| Eager | — | 20.072 | — |
| 索引读取 SIMD | 1 | 831.829 | 827.684 |
| 索引读取 SIMT_ONLY | 32 | 42.303 | 0.965 |

SIMT_ONLY 的 TTIR 仍保留逐 lane 的除法与取余：

~~~mlir
        %input_offset_22 = arith.divsi %input_offset_21, %cst_5 : tensor<16x1x480xi32> loc(#loc87)
        %input_offset_25 = arith.remsi %input_offset_21, %cst_5 : tensor<16x1x480xi32> loc(#loc89)
~~~

</details>

---

## 3. 优化思路：按“整周期”块读，再片内重排

### 3.1 找对齐点：最小公倍数周期

虽然单条逻辑行（480）和单条物理行（870）对不齐，但只要把多条行合在一起看，它们会在**最小公倍数**处重新完美对齐：

- 物理行宽 `P = 870`，逻辑行宽 `R = 480`
- 最大公约数 `g = gcd(870, 480) = 30`
- 最小公倍数 `lcm(870, 480) = 13,920`：
  - 对应物理行数：`R / g = 480 / 30 =` **16 条物理行**
  - 对应逻辑行数：`P / g = 870 / 30 =` **29 条逻辑行**

~~~text
1 个完整周期 = 13,920 个元素：

  显存（按物理行块读）                     片上 UB（零访存重排）
  ┌─────────────────────────┐              ┌───────────────────┐
  │ 16 条物理行 × 870 连续列 │ ──DMA 块读──► │ tl.reshape        │
  │ stride = [86130, 1]     │  memref.copy │ [29, 1, 480]      │
  └─────────────────────────┘              └───────────────────┘
  （每行 870 个元素完全连续）                （正好对应 29 条 LayerNorm 行）
~~~

本例总共有 58 条逻辑行，恰好等于 **2 个完整周期**（`2 × 29 = 58`）。因此，只要让每次循环固定处理 `X1BLOCK_SUB = 29` 条逻辑行：

1. 先用 `x1_loop_offset // 29` 算出当前是第几个周期，直接按二维连续块 `[16, 870]` 从显存搬入 UB（列方向 stride=1，行方向 stride=86130）；
2. 搬进 UB 后，用 `tl.reshape(..., [29, 1, 480])` 重排成 LayerNorm 需要的 tile 形状，完全消除了 `divsi`/`remsi` 和离散标量读。

### 3.2 通用数学形式

设物理行宽为 `P`，同组内物理行步长为 `S`，归约宽度为 `R`，外层组基址为 `B`。当索引符合如下形态：

~~~text
t = R * x + r
index = B + S * (t // P) + (t % P)
~~~

令 `g = gcd(P, R)`。当逻辑行块从 `x = k * (P / g)` 开始、块长等于 `P / g` 时，`t` 按行优先顺序恰好覆盖 `R / g` 条完整物理行（共 `lcm(P, R)` 个元素）。因此可以先读取 `[R / g, P]`（步长 `[S, 1]`），再在片内 reshape 为 `[P / g, 1, R]`。由于 `y0` 只遍历有效组且 persistent reduction 覆盖全部 `R` 个元素，块读覆盖的地址集合与原 load 严格一一对应。

---

## 4. 优化前后的 Triton DSL 与 TTAdapter IR 对比

### 4.1 Triton DSL 对比（等价展开）

**优化前**：每个元素都算一次 `t // 870` 和 `t % 870`，带 mask 逐元素读取。

~~~python
t = r2 + 480 * x1
offset = 870 * y0 + 86130 * (t // 870) + t % 870
tmp0 = tl.load(in_ptr0 + offset, x1_mask & y0_mask, other=0.0).to(tl.float32)
~~~

**优化后**：当编译期选中整周期候选（`WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29`）时，直接二维块读 `[16, 870]` 并 `reshape` 为 `[29, 1, 480]`；其他候选仍回退到原路径。

~~~python
if WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29:
    rows = (x1_loop_offset // 29) * 16 + tl.arange(0, 16)
    cols = tl.arange(0, 870)
    offset = 870 * y0 + rows[:, None] * 86130 + cols[None, :]
    tmp0 = tl.reshape(tl.load(in_ptr0 + offset), [29, 1, 480]).to(tl.float32)
else:
    t = r2 + 480 * x1
    offset = 870 * y0 + 86130 * (t // 870) + t % 870
    tmp0 = tl.load(in_ptr0 + offset, x1_mask & y0_mask, other=0.0).to(tl.float32)
~~~

<details markdown="1">
<summary>展开查看优化前后生成的原始 DSL</summary>

优化前的 `tmp0`：

~~~python
            tmp0 = tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0).to(tl.float32)
~~~

优化后的 `tmp0`：

~~~python
            tmp0 = (tl.reshape(tl.load(in_ptr0 + (870*y0 + ((x1_loop_offset // 29) * 16 + tl.arange(0, 16))[:, None] * 86130 + tl.arange(0, 870)[None, :])), [29, 1, 480]) if WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29 else tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0)).to(tl.float32)
~~~

</details>

### 4.2 优化后的 TTAdapter IR

优化后，TTAdapter 将这处读取直接降为硬件友好的二维 `memref.copy`（`sizes: [16, 870], strides: [86130, 1]`）加片内 `tensor.reshape`：

~~~mlir
        %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%20], sizes: [16, 870], strides: [86130, 1] : memref<?xf16> to memref<16x870xf16, strided<[86130, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x870xf16>
        memref.copy %reinterpret_cast, %alloc : memref<16x870xf16, strided<[86130, 1], offset: ?>> to memref<16x870xf16>
        %21 = bufferization.to_tensor %alloc restrict writable : memref<16x870xf16>
        %reshape = tensor.reshape %21(%cst_1) : (tensor<16x870xf16>, tensor<3xi64>) -> tensor<29x1x480xf16>
~~~

对应的 `aiv_scalar_time(us)` 也从 **770.266 µs** 骤降至 **1.568 µs**。

---

## 5. Codegen 实现与生效条件

入口位于 `torch_npu/_inductor/codegen/triton.py`：`NPUIndexTritonKernel.load` 将已有的 `IndexingOptions` 交给 `_codegen_periodic_welford_load` 尝试改写。

### 生效边界（不满足时自动回退标准 load）

- **硬件与 kernel 类型**：A5 静态 SIMD persistent Welford，单归约轴、32 位索引、FP16 或 BF16 输入。
- **轴布局与索引形态**：归约轴位于 tile 末维，向量化轴在 program 内从零开始循环；索引包含共享被除数和静态行宽的 `FloorDiv`、`ModularIndexing`，以及外层标量轴的静态仿射基址。
- **整周期与 UB 预算**：向量化轴总长度必须是周期的整数倍（不处理尾块），且提升到 FP32 后的单个 tile 大小不超过 UB 的 1/4（给其他操作数和 Welford 中间变量留出空间）。
- **排除项**：统一坐标轴、动态轴、额外 load mask、尾块或超出 UB 预算的周期，均走标准 load 路径。

~~~python
        gcd = math.gcd(int(width), rnumel)
        source_rows, period = rnumel // gcd, int(width) // gcd
        # Budget one quarter of UB for a promoted tile, leaving room for the
        # other operands and Welford temporaries.
        tile_bytes = period * rnumel * torch.float32.itemsize
        if (
            source_rows <= 1
            or period <= 1
            or x_axis.length % period
            or tile_bytes > npu_config.ub_size // 4
        ):
            return None
~~~

### Autotune 候选配置

`torch_npu/_inductor/runtime/triton_heuristics.py` 会根据 `welford_load_period` 生成启用 `WELFORD_BLOCK_LOAD` 的候选配置。本例实测选中：

- `Y0BLOCK=2`、`X1BLOCK_SUB=29`、`R2BLOCK_SUB=480`、`multibuffer=False`
- 注：由于单个整周期 tile 已经较大，同一分块若开启双缓冲（`multibuffer=True`），固定配置实验会报 `All original configs failed with UB overflow`。

---

## 6. A5 实测验证

### 6.1 主实验性能对比

| 路径 | 每次 forward 的 device task 数 | Device µs/forward | Welford kernel `aiv_scalar_time(us)` |
| --- | ---: | ---: | ---: |
| Eager | 3 | 20.790 | — |
| Master Welford SIMD | 1 | 773.317 | 770.266 |
| 整周期块读 Welford SIMD | 1 | 18.751 | 1.568 |

### 6.2 精度与回归测试

- **数值精度**：优化前后输出逐元素相等，均通过与 eager 的 `assert_close(rtol=5e-3, atol=5e-3)`；采集前后已校验输入的值、shape、stride、dtype 和 storage offset。
- **默认模式复测**：使用默认 `torch.compile` 模式（各采集 64 次），优化后为 **18.784 µs**（`aiv_scalar_time(us)` 中位数 **1.602 µs**），同期 eager 为 **21.260 µs**。
- **单元测试**：A5 上 `TestPersistentWelfordAccuracy` 共 18 项测试全部通过。新增的 `test_layer_norm_reshape_across_source_rows`（物理行宽 432、归约宽度 224，推导周期 27 行）验证了 54 行触发块读、裁到 53 行回退标准 load，两者结果均与 eager 对齐。

### 6.3 实验环境与复现方式

- **软件版本**：CANN `9.3.0-beta.1`、PyTorch `2.16.0.dev20261102+cpu`、torch_npu `2.16.0.dev20261211`、Triton Ascend `3.6.0+dev20261210182109`（wheel 来自 `torch-learn/scripts/tools` 的 daily 下载工具；基线和优化共用同一套 wheel，仅切换对应提交的 Python codegen）。
- **采集方法**：启用 `TORCHINDUCTOR_ENABLE_WELFORD=1`，使用 `torch.compile(fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")`。三条路径在同一张 A5、同一个 stream 上复用固定种子输入，各预热 40 次，按正序和逆序各采集 32 次；基于 `torch_npu.profiler` 导出的 `kernel_details.csv`，按 marker 切分每次 forward 并累加算子 `Duration(us)`（排除 marker），取中位数。两轮主实验前后卡上均无其他进程（设备健康检查记录了互联告警 `8F180A00`，本次仅统计单卡单流子图耗时）。
- **复现入口**：先用基线环境生成 `generated_output_code.py`，再用优化环境通过 `--baseline-wrapper` 加载该产物，在同一次 profiler 采集中对照三条路径。详见 [复现脚本和完整命令](https://github.com/limbochao/torch-learn/tree/main/scripts/repro/welford_periodic_load_a5)。
