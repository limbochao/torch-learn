---
title: Welford 在 A5 上的性能分析 · PR 51564 与 51565
---

# Welford 在 A5 上的性能分析 · PR 51564 与 51565

[perf/welford_upper_4096][branch] 在 [`4f2f9c8862`][rev] 已包含两项对应功能。
固定分块后，9 个原脚本用例和 2 个补充用例中，**没有一项能确认这两处修改单独或合起来缩短了设备耗时**。
要决定下一步改哪里，需要把生成代码、编译器中间表示和设备时间对起来看。

| 修改 | 本次编译留下的变化 | 优化建议 |
| --- | --- | --- |
| [51565][pr65] 行统计量外提 | 6 例触发。2 例 `.ttadapter` 相同，4 例有重排。6 例的行级 `rsqrt` 执行次数均未减少 | 暂缓扩大外提范围。先找到编译后仍在循环中重复计算的样本 |
| [51564][pr64] 整块掩码与条件复用 | 4 例减少边界分支，1 例简化行数计算，6 例文件相同。LN 8192 标量时间减少 **9.6540 µs** | 保留整块简化。优先验证尾块分离、分块选择和输入重复读取 |
| 分支中依赖整块判定的统计算法 | 8192 列 LayerNorm 的完整路径节省 **19.4045 µs**，单独简化掩码为 **−0.1440 µs** | 评估完整路径时单列统计算法和分块的影响 |

## 先看每个用例的设备时间

`on` 是分支原样编译的结果。分别关闭掩码简化（`off_mask`）、行统计量外提（`off_rsqrt`）
或两者（`off_both`），其余条件保持一致。每个 Δ 取同组 **关闭耗时减开启耗时** 的中位数，
正值表示开启后省时。下表全部时间单位为 µs，`on` 列是单次 forward 的设备耗时中位数。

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
其余原脚本用例见[基础归一化和全归约][test]、[大均值尾块][tail]。
两例补充测试均执行 `torch.var_mean(x, dim=(0, 2), correction=0)`。

**33 个设备耗时差的 95% 置信区间都包含 0**。例如 LN 8191 的外提看起来快了 0.3400 µs，
但区间为 [−0.7830, +1.1530] µs，且两个版本的 `.ttadapter` 逐字节相同。
[设备统计表][device] 给出每个版本的中位数、分轮结果和区间。[编译对照表][adapter] 给出完整用例名、
分块、哈希、循环位置和操作计数。11 个用例共 12 个 kernel，GroupNorm 单独生成了归约和逐元素两个 kernel。

**四个版本的 `.ttadapter` 全都相同的有 5 例**，即 LN 5036、LN 8191、`groupnorm_large`、
`full_reduction` 和 `var_257`。逐项比较时，无论另一项开关处于什么状态，51565 改变文件的都是同样
4 例，51564 改变文件的都是同样 5 例。下文逐项对照时，另一项保持开启。

## 51565 到底有没有少算 rsqrt

统计结束后，每行只需要计算一次 `rstd = 1 / sqrt(M2 / N + eps)`。
M2 是该行各元素与均值之差的平方和，N 是该行的样本数。输出时对每列使用同一个 `rstd`。
如果一行分成 K 个输出块，且整条计算链仍在输出循环内，每个行块最多能省掉 K−1 次向量除法、加法和平方根倒数。
这里的行块是同一次处理的若干行，每行各有一个统计值。

分支的[依赖判断][invariant]要求单个 R 轴、按行向量化的非 persistent 归约。
这种归约生成按块遍历 R 轴的循环，实际循环次数由 R 长度和选定的分块决定。操作数只能来自
已完成的归约、常量或已证明不随输出块变化的纯计算。[代码生成][emit]把符合条件的算术写入循环前的
`prefix`。关闭时将该判断结果置为 `False`，影响整条计算链。按列读取的输入、权重或偏置仍随列号变化。

### 6 例发生了外提，只有 2 例的文件完全相同

沿着生成的 Triton 代码（DSL）、Triton 中间表示（`.ttir`）、Ascend 后端中间表示（`.ttadapter`）
检查同一条行统计量计算。下表比较 `off_rsqrt → on`。行号从 1 开始，输出循环特指第二遍遍历 R 的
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

### LN 5036 从 5 次变 1 次的机会在哪一步消失

关闭外提时，`output_code_0.py` 第 147 行开始循环，第 159 行才执行 `libdevice.rsqrt`。
开启后，第 147–152 行为

```python
        tmp12 = tl.full([1, 1], 5036.0, tl.float32)
        tmp13 = (tmp7 / tmp12)
        tmp14 = tl.full([1, 1], 1e-06, tl.float32)
        tmp15 = tmp13 + tmp14
        tmp16 = libdevice.rsqrt(tmp15)
        for loop_r1 in range(loops_r1):
```

按 DSL 计算，5036 列分成 4 个整块和 1 个 940 列的尾块，每 8 行看似能少做 4 次向量 `rsqrt`。
但在关闭外提的 `.ttir` 第 111–115 行，除法、加法、`rsqrt` 和广播都已经在循环外。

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

LN 8191 也一样，两个文件的哈希前缀均为 `9b8c48ba04eb`。按 DSL 估出的 7 次重复计算在
`.ttir` 阶段已不存在。现有产物可以确认外提最迟在该阶段完成，无法据此指定某个具体的编译器优化过程。

### 另外 4 份不同的文件改了哪些操作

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

因此，对 51565 单独开关时，**11 例中 7 例逐字节相同，按 kernel 计是 12 个中 8 个相同**。
其中只有 LN 5036、8191 属于“DSL 外提生效，编译后文件完全相同”。

## 51564 在设备上减少了哪些掩码工作

掩码用来表示哪些位置可以访问或参与统计。分支的[整块判断][full]要求每个 R 轴长度为已知正整数，
参与分块、未作为程序间切分轴，且都能被当前编译配置的 `RnBLOCK_SUB` 整除。
满足条件时，[生成的 R 轴掩码][mask]恒为真，[统计状态更新][where]可直接选新值。
不能整除时，仍须区分有效和无效位置，多轴归约可以[共用有效性条件][share]。

下表对照 `off_mask → on`，行统计量外提、统一计数和分块统计算法均保持开启。
计数为整个 `.ttadapter` 文件中**静态操作的净减少数**，每处只数一次。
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

每次处理两行，每行两个 4096 列的块。打开优化时，DSL 中的 R 轴条件可以在编译时确定。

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

以 `var_257` 为例，关闭时三个 `tl.where` 分别内联了条件，开启时先算 `tmp1_valid` 再复用。
两版 `.ttir` 第 58 行都只有一次 `arith.andi` 生成 `%tmp0_48`，第 70–72 行都使用它。

```mlir
        %tmp1_mean_57 = arith.select %tmp0_48, %tmp1_mean_next_56, %tmp1_mean : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc100)
        %tmp1_m2_58 = arith.select %tmp0_48, %tmp1_m2_next, %tmp1_m2 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc101)
        %tmp1_weight_59 = arith.select %tmp0_48, %new_weight, %tmp1_weight_39 : tensor<1x16x128xi1>, tensor<1x16x128xf32> loc(#loc102)
```

上面三个选择分别更新均值、M2、计数。共用条件后，仍要分别选出三个状态的值。
两版 `.ttir` 全文都含 9 处 `arith.select`，`.ttadapter` 都含 6 处，文件逐字节相同。
这说明本例没有通过显式复用再省掉两次设备判断。多轴整块的 `var_512` 则连两个轴的边界条件都可以去掉。
它的两个归约轴分别满足 `32 % 16 == 0` 和 `512 % 256 == 0`。原第 58–61 行的两个比较、
一次逻辑或和一个分支被消除，输入拷贝从动态的 `1×?×?` 变为固定的 `1×16×256`。

## 下一步最值得优化什么

### 先区分掩码简化和完整的整块统计路径

在这个分支，整块判定还决定[是否使用统一计数和分块中心矩][moments]。所有位置每轮都有效时，
各位置的计数相同，可以用一个标量记录已处理的块数。单 R 轴的行向量化路径还会先在块内求均值和 M2，
然后逐行合并。以 LN 8192 为例，原来跨块保留的均值、M2 和计数各为 `[2,4096]`，
现在均值和 M2 各为 `[2,1]`，计数是一个标量。即使关闭主实验中的 51564，这种统计方式仍然生效。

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

### 按优先级安排验证

1. **先检查整块路径的分块选择。** 对 LN 4544 单独核对 1 行、2 行的 UB 占用和实际搬运方式。
   同配置可编译时，分别切换统一计数和分块合并，保留自动选优结果作参照。现有数据还无法解释 1 行配置慢的具体原因。
2. **对 LN 8192 优先检查输入的第二次读取。** `on` 的 `.ttadapter` 第 37、63 行分别读取两块输入做统计，
   第 103 行在输出循环再次读取。按 `4×2048×8192×4` 字节估算，第二遍逻辑读取为 256 MiB，
   实际访问外部内存的量还取决于缓存。可比较减少行块大小后复用片上数据与现有两遍读的耗时，同时检查 UB 容量和并行度。
3. **51564 优先尝试把尾块单独处理。** LN 5036 的第 103–154 行在同一个输出循环中处理全部 5 块，
   第 113 行每轮都检查有效宽度。可让前 4 块固定宽度，只给最后 940 列保留保护。
   LN 8191 同理拆成 7 个整块和 1023 列，仍需保护最后不满 6 行的行块。先仅改输出循环，
   确认整块内动态切片消失且设备时间下降，再考虑动统计循环。尾块不能把填充值计入样本数。
4. **51565 暂时保持现有范围。** 新增编译版本或形状时，先在关闭外提的产物里查找循环内仍重复的
   `rsqrt_fp32`，并核对操作数是否只依赖已完成的行统计量。若引入更宽的外提规则，必须排除依赖当前列的计算。

以上是待验证的方向。特别是 [LN 8191][tail] 使用 `10000 + randn` 的输入，四个主实验版本之间最大绝对差为 0，
但与 eager 相比最大绝对差约 **0.0007555**，约 **2.08%** 元素超过本次 FP32 校验阈值。
复测时仅对该例允许 `on` 在最大绝对差不超过 `8e-4` 时继续计时，其余三版逐一与 `on` 比较。
该例保留性能数据，未计入精度通过。现有结果无法把该偏差归因于这两个开关。

## 对照范围与复核方法

### 分支中已有的功能

两个独立 PR 都基于 `530ca48d9d`。检查提交祖先关系及目标分支源码，两个 PR 的头提交都不在
`4f2f9c8862` 的祖先中，分支通过以下提交包含了对应功能。独立 PR 适配了不同的基线和生效条件，
本文测的是目标分支里各功能开关的影响。

| 独立 PR | 目标分支对应实现 | 主实验如何关闭 |
| --- | --- | --- |
| [51564][pr64] · [`7880f4412e`][head64] | [P3 整块掩码][p3]、[P4 条件复用][p4] | 关闭 R 掩码常量化、`where_cond` 直取和 `mask_setup` 复用 |
| [51565][pr65] · [`308cf85ccb`][head65] | [P5 归一化算术外提][p5] | 在写入 `prefix` 前将 `invariant` 设为 `False` |

`off_mask` 保留[静态 R 长度][static]、[外层行掩码处理][outer]与整块统计方法。
`off_both` 同时应用上述两行。独立 PR 的代码背景参见
[掩码消减与条件复用](welford-mask-where-pr51564.html)和[行级 rsqrt 外提](welford-rsqrt-pr51565.html)。

### 如何复核数据

- **环境**　2026-12-14，NPU_A5 容器，Ascend950PR_9579，物理卡 0 映射为逻辑卡 0。
  Conda `pta_213_case`，Python 3.11.15，PyTorch 2.13.0+cpu，torch_npu 2.13.0.dev20261129，
  Triton Ascend 3.6.0，CANN 9.3.0-beta.1。独立加载目标提交的 `torch_npu/_inductor`。
- **生成**　复用 [test_welford_norm_perf_npu.py][test] 的输入和 forward，固定种子 42。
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
  FP32 用 `atol=1e-4, rtol=1e-3`，FP16 用 `atol=3e-3, rtol=2e-3`。除上述 LN 8191 外，
  主实验其余 10 例均通过数值对照。结论仅覆盖这些形状、编译版本与所选分块。

[device]: assets/welford-ttadapter-pr51564-pr51565/device.csv
[adapter]: assets/welford-ttadapter-pr51564-pr51565/ttadapter.csv
[pr64]: https://gitcode.com/Ascend/pytorch/pull/51564
[pr65]: https://gitcode.com/Ascend/pytorch/pull/51565
[branch]: https://gitcode.com/luqichao/pytorch_new/tree/perf/welford_upper_4096
[rev]: https://gitcode.com/luqichao/pytorch_new/commit/4f2f9c886293ac6212a3f943ec649f205832c053
[head64]: https://gitcode.com/luqichao/pytorch_new/commit/7880f4412e3d6d14acadecc43c4982df0aea5191
[head65]: https://gitcode.com/luqichao/pytorch_new/commit/308cf85ccbf86762b43175b12c41ab1c82b3e576
[p3]: https://gitcode.com/luqichao/pytorch_new/commit/b778031ee4487cb3925a43de0aefa0504f81cac1
[p4]: https://gitcode.com/luqichao/pytorch_new/commit/52e3d53d67571775d7c514e41b821376a80d8a8d
[p5]: https://gitcode.com/luqichao/pytorch_new/commit/3ec87f688db867570ebe5d3143b0af957b104f7d
[invariant]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4210
[emit]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L6066
[full]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4331
[mask]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L522
[share]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4892
[where]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4970
[static]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L2721
[outer]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4353
[moments]: https://gitcode.com/luqichao/pytorch_new/blob/4f2f9c886293ac6212a3f943ec649f205832c053/torch_npu/_inductor/codegen/triton.py#L4499
[test]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L317
[tail]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L506
[qian]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2625
[ad]: https://github.com/limbochao/torch-learn/blob/c3439dbf79e3bb03854afc42f1b8e12e4dec1505/scripts/tests/welford/test_welford_norm_perf_npu.py#L2702
