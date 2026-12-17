---
title: Index codegen 归约循环中未定义的 R0_BLOCK 和 R1_BLOCK
---

# Index codegen 归约循环中未定义的 R0_BLOCK 和 R1_BLOCK

2026-12-17，在 NPU_A5 上用 [HinPeng 原分支的 `1d8e9d9939`][base] 复现了两处编译失败。
归约循环已经用 `BLOCK_SUB` 计算每轮坐标，移动数据块指针的 `tl.advance` 却引用了内核中未定义的变量。
[修复提交 `3ca9c1ed1f`][fix] 让指针与坐标使用同一轴的步长。**同一份用例在默认模式下从两条失败变为两条通过，零跳过。**

| 用例 | 基线编译到 `tl.advance` 时报错 | 修复后的步长 | A5 复测 |
| --- | --- | --- | --- |
| [129 × 129 非连续视图的 argmax][argmax] | `R1_BLOCK is not defined` | 内层 `R1_1BLOCK_SUB`，外层 `R0_0BLOCK_SUB` | 通过 |
| [as_strided_scatter 与求和融合][scatter] | `R0_BLOCK is not defined` | `R0_2BLOCK_SUB` | 通过 |

## 修改位于 codegen 的哪个阶段

**修复发生在 TorchInductor 生成 Triton 函数体的阶段，具体是生成归约循环末尾的 `tl.advance` 时。**
具体位置在 `torch_npu/_inductor/codegen/loop_emitter.py` 的
[`LoopEmitter._axis_scope`][new]，即 `yield` 之后、`kernel.index_to_str(advancement)` 之前。

这里的 DSL 指 Inductor 生成的 Triton Python 源码。`tl.make_block_ptr` 描述一块数据的形状、步幅和起点，
`tl.advance` 按各维给出的元素数移动指针。每轮读完一个数据块后，指针下一次指向的位置应与下一轮的坐标一致。

从 [`NPUTritonScheduling._codegen_schedule_source`][schedule] 进入，可以看到这段 DSL 的生成顺序。
第 3 步写入了未定义的符号，直到第 5 步 Triton 解析源码时才报错。

| 顺序 | 代码路径 | 对两个用例的作用 |
| --- | --- | --- |
| 1. 规划轴和分块 | [`_prepare_execution_plan` 和 `_bind_execution_entries`][plan] | 确定遍历方式、循环顺序和具体轴名。 |
| 2. 计算访存偏移 | [`codegen_block_ptr`][save] 调用 [`advance_roffset`][upstream] | 把非零移动向量存入 `kernel.pointer_advancements`。 |
| **3. 组装归约循环** | [`LoopEmitter.flush`][flush] 调用 `_axis_scope` | 写循环头和坐标，插入访存和计算语句，退出作用域时生成 **`tl.advance`**。 |
| 4. 组装 Triton 源码 | [`NPULinearTritonKernel.codegen_kernel`][kernel] | 根据 [`autotune_tile_args`][args] 声明分块参数，写出函数体。 |
| 5. Triton 编译 | `triton.compile → ast_to_ttir` | 将 Python 语法树转成 Triton 中间表示时解析变量。两条基线用例都在这里报 `NameError`，尚未执行结果比较。 |

第 3 步既可以在切换归约区域时触发，也可以在第 4 步开始时处理剩余内容。
`NPULinearTritonKernel.codegen_body()` 调用 `LoopEmitter.finish()`，后者先调用 `flush()`。
进入 `_axis_scope` 时先写坐标，执行到 `yield` 时由调用者插入循环体。退出时，循环体已经就位，
此时插入的指针移动发生在本轮读取之后、下一轮读取之前。

### 为什么在循环末尾绑定步长

问题来自获取块长的两个入口。PyTorch 的 `advance_roffset` 把同一维的归约偏移分别设为
`TritonSymbols.block_sizes[symt]` 和 0，再将两次计算的偏移相减。`symt` 只表示轴类型，例如第一条归约轴
`R0_INDEX`。直接查表得到的是 `R0_BLOCK`。

生成 [`tl.make_block_ptr` 的块形状][shape] 时，Inductor 会通过 `TritonSymbols.get_block_size`
调用轴对象的 `block_size()`。[NPU 的实现][tile] 读取具体轴名，返回该轴每轮处理的元素数对应的
`BLOCK_SUB` 符号。这样就能解释为什么同一个指针的 `block_shape` 正确，`tl.advance` 却用错了名字。

| 用例和轴 | 通用移动表达式里的符号 | [循环坐标][coord]和 `block_shape` 使用的符号 |
| --- | --- | --- |
| argmax 行轴 `r0_0` | `R0_BLOCK` | `R0_0BLOCK_SUB` |
| argmax 列轴 `r1_1` | `R1_BLOCK` | `R1_1BLOCK_SUB` |
| scatter 融合求和轴 `r0_2` | `R0_BLOCK` | `R0_2BLOCK_SUB` |

选在 `_axis_scope` 的理由有三点。

1. **这里能确定每个符号对应哪条轴。** 同一个 `R0_BLOCK` 在两个内核中对应不同的参数名。
   轴规划已给出正确的名称和块形状。在 NPU 循环里按轴取值，既保留现有分块方案，也无需让上游共用的
   `advance_roffset(symt)` 了解 NPU 的轴编号。
2. **这里能同时看到前进量和回退量。** argmax 的外层表达式同时含 `R0_BLOCK` 和 `R1_BLOCK`。
   [基线][old] 已经按实际内层块长计算循环次数，但乘数仍是通用的 `R1_BLOCK`。
   如果每层只替换当前轴，外层回退项仍会引用未定义的内层符号。
3. **此时仍能按符号精确替换。** `index_to_str` 会把表达式转成源码文本。在此之前调用 SymPy 的
   `xreplace`，只替换映射中完全匹配的符号，保留系数、正负号和向上取整。无需新增内核参数或重写生成的字符串。

修复先为当前作用域内实际移动指针的归约循环建立映射。以下为补丁中的两处摘录。

```python
            block_sizes = {
                TritonSymbols.block_sizes[tree.symt]: tree.block_size()
                for tree in loop_trees if kernel.pointer_advancements[tree.symt]
            }
```

接着沿用原有的回退计算，最后对合成向量的每个分量做替换，再输出 `tl.advance`。

```python
                        advancement = [step.xreplace(block_sizes) for step in advancement]
                        body.writeline(DeferredLine(
                            kernel.block_ptr_to_buffer[pointer],
                            f"{pointer} = tl.advance({pointer}, {kernel.index_to_str(advancement)})",
                        ))
```

## 上游 GPU 会不会生成同样的未定义符号

**按 A5 所用 PyTorch 2.13 提交 `cf30153c4c1` 的源码，GPU 普通循环归约路径没有这处符号错配。**
本次真机结果来自 NPU_A5，GPU 结论来自同版本的源码对照，未在 GPU 上运行这两个节点。

以第二条归约轴为例。上游 [`SymT.R1_INDEX` 的前缀][prefix] 是 `r1_`。
[`TritonSymbols.block_sizes`][symbols] 和 [`IterationRangesRoot.block_size()`][root]
都将前缀大写后拼接 `BLOCK`，得到 `R1_BLOCK`。[GPU 参数生成代码][gargs] 也调用
`add_constexpr_arg(f"{tree.prefix.upper()}BLOCK")`。因此 `[0, R1_BLOCK]` 在这条路径中引用了已声明的参数。

| 检查点 | 上游 GPU 的 Triton 路径 | NPU Index 路径 |
| --- | --- | --- |
| 归约参数 | 循环轴声明 `R0_BLOCK`、`R1_BLOCK` 等编译期常量。 | 按具体轴名声明 `R0_0BLOCK_SUB`、`R1_1BLOCK_SUB` 等编译期常量。 |
| 循环前进 | [`codegen_body`][grange] 用 `R1_BLOCK` 等作为 `tl.range` 的步长。 | 计数器每次加 1，例如列偏移为 `loop_r1_1 * R1_1BLOCK_SUB`。 |
| 指针前进 | [循环末尾][gadvance] 直接输出通用移动向量。 | 将通用符号替换为对应的 `BLOCK_SUB`，再输出移动向量。 |
| 外层回退 | 共用指针时，扣除内层步长乘以内层循环次数。 | 沿用同一公式，两处使用同一个内层块长。 |

另一个容易混淆的情况是 GPU 的持久化归约（persistent reduction）。这种方式一次覆盖归约范围，
上游在 [`codegen_static_numels`][gstatic] 中把归约块长定义成函数内的 `tl.constexpr` 常量。
仅凭参数列表中没有 `R0_BLOCK`，不能判定它未定义，还需要检查函数体。

上游也有对应的 [二维 argmax][garg] 和 [scatter 融合归约][gscatter] 用例。
前者调用的 [二维分块检查][gcheck] 会查找 `R0_BLOCK` 和 `R1_BLOCK`，后者显式关闭持久化归约。
这些检查说明了上游预期的命名和覆盖场景。具体 GPU 上的分块选择仍取决于硬件和配置。

### 本次方案与上游对齐到哪一步

**指针移动的计算方法和生成位置与上游一致。** 两端都复用 `advance_roffset`，在循环末尾从内到外处理指针。
当两层共用同一个指针时，外层实际移动量为 `外层单步向量 − 内层单步向量 × 内层循环次数`。

- 上游用 `CeilDiv(prev_tree.numel, prev_block)` 计算次数。
  其中 [`TritonSymbols.get_block_size(prev_tree)`][getblock] 返回 `prev_tree.root.block_size()`。
- NPU 用 `CeilDiv(inner.numel, inner.block_size())`。两端都按实际块长做向上取整。

**符号替换是 NPU 的额外处理。** 上游可以直接把算好的向量转成源码。NPU 增加 `xreplace`，
让向量里的步长与循环坐标引用同一个参数。原有回退公式、循环顺序和内核参数列表都保持不变。

## A5 修复前后的 Triton DSL

下列差异来自两轮 `output_code.py`。`-` 是基线 `1d8e9d9939`，`+` 是修复提交 `3ca9c1ed1f`。
每个用例都可以展开查看两版归约内核，从 `@triton.jit` 到最后一次 `tl.store` 保留生成原文。
省略了外层编译包装、元数据和其他内核。行号从 `@triton.jit` 算起。

### 用例一 · 129 × 129 的 argmax

输入视图的步幅为 `(258, 1)`。用例将编译得到的最大值展平索引与 eager 比较，要求生成 1 个 Triton
内核、1 个块指针，并检查两个归约轴的分块符号。`triton_red_fused_argmax_0` 用同一指针遍历行块和列块。

先看第 2 行的参数和第 11 行的 `block_shape`，两者都使用 `R0_0BLOCK_SUB`、`R1_1BLOCK_SUB`。
第 15、22 行分别用它们计算行、列偏移。第 6 行定义的 `RBLOCK` 是两者的乘积，只用于展平，
不能代表任一维的步长。两版的差异仅在第 40、41 行。

```diff
-            block_ptr0 = tl.advance(block_ptr0, [0, R1_BLOCK])
-        block_ptr0 = tl.advance(block_ptr0, [R0_BLOCK, (-1)*R1_BLOCK*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
+            block_ptr0 = tl.advance(block_ptr0, [0, R1_1BLOCK_SUB])
+        block_ptr0 = tl.advance(block_ptr0, [R0_0BLOCK_SUB, (-1)*R1_1BLOCK_SUB*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
```

<details markdown="1">
<summary>修复前 DSL · 1d8e9d9939 · argmax，内层和外层步长含未定义符号</summary>

```python
@triton.jit
def triton_red_fused_argmax_0(in_ptr0, out_ptr0, r0_0_numel, r1_1_numel, R0_0BLOCK_SUB : tl.constexpr, R1_1BLOCK_SUB : tl.constexpr):
    r0_numel = r0_0_numel
    r1_numel = r1_1_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_0BLOCK_SUB*R1_1BLOCK_SUB
    base_r0_0= tl.arange(0, R0_0BLOCK_SUB)
    loops_r0_0 = (r0_0_numel + R0_0BLOCK_SUB - 1) // R0_0BLOCK_SUB
    base_r1_1= tl.arange(0, R1_1BLOCK_SUB)
    loops_r1_1 = (r1_1_numel + R1_1BLOCK_SUB - 1) // R1_1BLOCK_SUB
    block_ptr0 = tl.make_block_ptr(in_ptr0, shape=[129, 129], strides=[258, 1], block_shape=[R0_0BLOCK_SUB, R1_1BLOCK_SUB], order=[1, 0], offsets=[0, 0])
    _tmp5 = tl.full([R0_0BLOCK_SUB, R1_1BLOCK_SUB], float("-inf"), tl.float32)
    _tmp5_index = tl.full([R0_0BLOCK_SUB, R1_1BLOCK_SUB], 2147483647, tl.int32)
    for loop_r0_0 in range(loops_r0_0):
        r0_offset = loop_r0_0 * R0_0BLOCK_SUB
        r0_0_index_1d = r0_offset + base_r0_0
        r0_0 = r0_0_index_1d[:, None]
        r0_index = r0_0
        r0_0_mask_1d = r0_0_index_1d < r0_0_numel
        r0_0_mask = r0_0_mask_1d[:, None]
        for loop_r1_1 in range(loops_r1_1):
            r1_offset = loop_r1_1 * R1_1BLOCK_SUB
            r1_1_index_1d = r1_offset + base_r1_1
            r1_1 = r1_1_index_1d[None, :]
            r1_index = r1_1
            r1_1_mask_1d = r1_1_index_1d < r1_1_numel
            r1_1_mask = r1_1_mask_1d[None, :]
            roffset = r1_offset + r0_offset*r1_numel
            rindex = r1_index + r0_index*r1_numel
            tmp0 = tl.load(block_ptr0, boundary_check=[0, 1], padding_option='zero')
            tmp1 = (r1_1 + 129*r0_0).to(tl.int64)
            tmp2 = (tmp1).to(tl.int64)
            tmp3 = tl.broadcast_to(tmp0, [R0_0BLOCK_SUB, R1_1BLOCK_SUB])
            tmp4 = tl.broadcast_to(tmp2, [R0_0BLOCK_SUB, R1_1BLOCK_SUB])
            _tmp5_next, _tmp5_index_next = triton_helpers.maximum_with_index(
                _tmp5, _tmp5_index, tmp3, (tmp4).to(tl.int32)
            )
            _tmp5 = tl.where(r0_0_mask & r1_1_mask, _tmp5_next, _tmp5)
            _tmp5_index = tl.where(r0_0_mask & r1_1_mask, _tmp5_index_next, _tmp5_index)
            block_ptr0 = tl.advance(block_ptr0, [0, R1_BLOCK])
        block_ptr0 = tl.advance(block_ptr0, [R0_BLOCK, (-1)*R1_BLOCK*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
    tmp6 = tl.reshape(_tmp5, [RBLOCK])
    tmp7 = tl.reshape(_tmp5_index, [RBLOCK])
    tmp5_val, tmp5_idx = triton_helpers.max_with_index(tmp6, tmp7, 0)
    tmp5 = tmp5_idx[None, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32)), tmp5, None)
```

</details>

<details markdown="1">
<summary>修复后 DSL · 3ca9c1ed1f · argmax，行列指针分别使用对应的 BLOCK_SUB</summary>

```python
@triton.jit
def triton_red_fused_argmax_0(in_ptr0, out_ptr0, r0_0_numel, r1_1_numel, R0_0BLOCK_SUB : tl.constexpr, R1_1BLOCK_SUB : tl.constexpr):
    r0_numel = r0_0_numel
    r1_numel = r1_1_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_0BLOCK_SUB*R1_1BLOCK_SUB
    base_r0_0= tl.arange(0, R0_0BLOCK_SUB)
    loops_r0_0 = (r0_0_numel + R0_0BLOCK_SUB - 1) // R0_0BLOCK_SUB
    base_r1_1= tl.arange(0, R1_1BLOCK_SUB)
    loops_r1_1 = (r1_1_numel + R1_1BLOCK_SUB - 1) // R1_1BLOCK_SUB
    block_ptr0 = tl.make_block_ptr(in_ptr0, shape=[129, 129], strides=[258, 1], block_shape=[R0_0BLOCK_SUB, R1_1BLOCK_SUB], order=[1, 0], offsets=[0, 0])
    _tmp5 = tl.full([R0_0BLOCK_SUB, R1_1BLOCK_SUB], float("-inf"), tl.float32)
    _tmp5_index = tl.full([R0_0BLOCK_SUB, R1_1BLOCK_SUB], 2147483647, tl.int32)
    for loop_r0_0 in range(loops_r0_0):
        r0_offset = loop_r0_0 * R0_0BLOCK_SUB
        r0_0_index_1d = r0_offset + base_r0_0
        r0_0 = r0_0_index_1d[:, None]
        r0_index = r0_0
        r0_0_mask_1d = r0_0_index_1d < r0_0_numel
        r0_0_mask = r0_0_mask_1d[:, None]
        for loop_r1_1 in range(loops_r1_1):
            r1_offset = loop_r1_1 * R1_1BLOCK_SUB
            r1_1_index_1d = r1_offset + base_r1_1
            r1_1 = r1_1_index_1d[None, :]
            r1_index = r1_1
            r1_1_mask_1d = r1_1_index_1d < r1_1_numel
            r1_1_mask = r1_1_mask_1d[None, :]
            roffset = r1_offset + r0_offset*r1_numel
            rindex = r1_index + r0_index*r1_numel
            tmp0 = tl.load(block_ptr0, boundary_check=[0, 1], padding_option='zero')
            tmp1 = (r1_1 + 129*r0_0).to(tl.int64)
            tmp2 = (tmp1).to(tl.int64)
            tmp3 = tl.broadcast_to(tmp0, [R0_0BLOCK_SUB, R1_1BLOCK_SUB])
            tmp4 = tl.broadcast_to(tmp2, [R0_0BLOCK_SUB, R1_1BLOCK_SUB])
            _tmp5_next, _tmp5_index_next = triton_helpers.maximum_with_index(
                _tmp5, _tmp5_index, tmp3, (tmp4).to(tl.int32)
            )
            _tmp5 = tl.where(r0_0_mask & r1_1_mask, _tmp5_next, _tmp5)
            _tmp5_index = tl.where(r0_0_mask & r1_1_mask, _tmp5_index_next, _tmp5_index)
            block_ptr0 = tl.advance(block_ptr0, [0, R1_1BLOCK_SUB])
        block_ptr0 = tl.advance(block_ptr0, [R0_0BLOCK_SUB, (-1)*R1_1BLOCK_SUB*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
    tmp6 = tl.reshape(_tmp5, [RBLOCK])
    tmp7 = tl.reshape(_tmp5_index, [RBLOCK])
    tmp5_val, tmp5_idx = triton_helpers.max_with_index(tmp6, tmp7, 0)
    tmp5 = tmp5_idx[None, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32)), tmp5, None)
```

</details>

基线先在内层报 `NameError('R1_BLOCK is not defined')`。外层的第一项 `R0_BLOCK` 也未定义，
第二项更能看出问题。`(128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB` 已经算对了内层循环次数，
乘在它前面的 `R1_BLOCK` 却没有定义。修复后，内层每次沿列方向走 `R1_1BLOCK_SUB`，
外层前进 `R0_0BLOCK_SUB` 行，同时将列偏移退回 0。

最后一块即使只有部分元素有效，指针也按完整块长移动。设列块长为 `B`，一共移动 `ceil(129 / B)` 次，
回退量就是 `B × ceil(129 / B)`。用 [循环发射回归测试][unit] 的小例子可以看清这一点。
内层长度 5、块长 4，起点依次为 0 和 4，第二次移动后指针在 8。外层步长为 2，
所以切换行块时需要移动 `[2, -8]`。只退 5 会让下一行块的起始列偏移变成 3。

### 用例二 · as_strided_scatter 与求和融合

用例把索引 `a` 从 `(4, 64, 1)` 扩展到 `(4, 64, 32)`，同时计算两个输出。

- `side` 通过 `as_strided_scatter` 从偏移 1 开始，把 `a` 写入形状为 `(4, 64, 33)` 的零张量。
- `reduced` 通过 `(b + torch.embedding(table, a).unsqueeze(0)).sum(-1)` 对末维 128 个数求和。

用例将两个输出与 eager 比较，设置 `atol=3e-5`，并检查生成了 2 个 Triton 内核。
报错位于 `triton_red_fused_add_embedding_sum_unsqueeze_1` 中读取 `b` 的指针。
第 27 行把 `side` 写入 `out_ptr0`，第 28 行才为输入 `b` 创建 `block_ptr0`，
形状为 `[256, 32, 128]`，步幅为 `[4096, 128, 1]`。第 32 行用 `R0_2BLOCK_SUB` 计算归约偏移，
第 40 行通过该指针读取输入。两版唯一的差异在第 47 行。

```diff
-            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_BLOCK])
+            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_2BLOCK_SUB])
```

<details markdown="1">
<summary>修复前 DSL · 1d8e9d9939 · scatter 融合归约，读指针使用 R0_BLOCK</summary>

```python
@triton.jit
def triton_red_fused_add_embedding_sum_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, y0_numel, x1_numel, r0_2_numel, Y0BLOCK, Y0BLOCK_SUB : tl.constexpr, R0_2BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    X1BLOCK_SUB: tl.constexpr = 32
    r0_numel = r0_2_numel
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_2BLOCK_SUB
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    base_x1= tl.arange(0, X1BLOCK_SUB)
    base_r0_2= tl.arange(0, R0_2BLOCK_SUB)
    loops_r0_2 = (r0_2_numel + R0_2BLOCK_SUB - 1) // R0_2BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None, None]
        xoffset = 0
        x1_index_1d = xoffset + base_x1
        x1 = x1_index_1d[None, :, None]
        xindex = x1
        tmp0 = tl.broadcast_to(tl.load(tl.make_block_ptr(in_ptr0, shape=[256], strides=[1], block_shape=[Y0BLOCK_SUB], order=[0], offsets=[yoffset]), boundary_check=[0])[:, None], [Y0BLOCK_SUB, X1BLOCK_SUB])[:, :, None]
        tl.store(tl.make_block_ptr(out_ptr0 + (1), shape=[256, 32], strides=[33, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB], order=[1, 0], offsets=[yoffset, xoffset]), tl.reshape(tl.broadcast_to(tmp0, [Y0BLOCK_SUB, X1BLOCK_SUB, 1]), [Y0BLOCK_SUB, X1BLOCK_SUB]).to(tl.int64), boundary_check=[0, 1])
        block_ptr0 = tl.make_block_ptr(in_ptr1, shape=[256, 32, 128], strides=[4096, 128, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB], order=[2, 1, 0], offsets=[yoffset, xoffset, 0])
        tmp2 = tl.load(tl.make_block_ptr(in_ptr0, shape=[256], strides=[1], block_shape=[Y0BLOCK_SUB], order=[0], offsets=[yoffset]), boundary_check=[0])[:, None, None]
        _tmp7 = tl.full([Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_2 in range(loops_r0_2):
            r0_offset = loop_r0_2 * R0_2BLOCK_SUB
            r0_2_index_1d = r0_offset + base_r0_2
            r0_2 = r0_2_index_1d[None, None, :]
            r0_index = r0_2
            r0_2_mask_1d = r0_2_index_1d < r0_2_numel
            r0_2_mask = r0_2_mask_1d[None, None, :]
            roffset = r0_offset
            rindex = r0_index
            tmp1 = tl.load(block_ptr0, boundary_check=[0, 1, 2], padding_option='zero')
            tl.device_assert(((0 <= tmp2) & (tmp2 < 1024)) | ~(y0_mask), "index out of bounds: 0 <= tmp2 < 1024")
            tmp4 = tl.load(in_ptr2 + (r0_2 + 128*tmp2), r0_2_mask & y0_mask, other=0.0)
            tmp5 = tmp1 + tmp4
            tmp6 = tl.broadcast_to(tmp5, [Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB])
            tmp8 = _tmp7 + tmp6
            _tmp7 = tl.where(r0_2_mask & y0_mask, tmp8, _tmp7)
            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_BLOCK])
        tmp7 = tl.sum(_tmp7, 2)[:, :, None]
        tl.store(tl.make_block_ptr(out_ptr1, shape=[256, 32], strides=[32, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB], order=[1, 0], offsets=[yoffset, xoffset]), tl.reshape(tl.broadcast_to(tmp7, [Y0BLOCK_SUB, X1BLOCK_SUB, 1]), [Y0BLOCK_SUB, X1BLOCK_SUB]).to(tl.float32), boundary_check=[0, 1])
```

</details>

<details markdown="1">
<summary>修复后 DSL · 3ca9c1ed1f · scatter 融合归约，读指针使用 R0_2BLOCK_SUB</summary>

```python
@triton.jit
def triton_red_fused_add_embedding_sum_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, y0_numel, x1_numel, r0_2_numel, Y0BLOCK, Y0BLOCK_SUB : tl.constexpr, R0_2BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    X1BLOCK_SUB: tl.constexpr = 32
    r0_numel = r0_2_numel
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_2BLOCK_SUB
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    base_x1= tl.arange(0, X1BLOCK_SUB)
    base_r0_2= tl.arange(0, R0_2BLOCK_SUB)
    loops_r0_2 = (r0_2_numel + R0_2BLOCK_SUB - 1) // R0_2BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None, None]
        xoffset = 0
        x1_index_1d = xoffset + base_x1
        x1 = x1_index_1d[None, :, None]
        xindex = x1
        tmp0 = tl.broadcast_to(tl.load(tl.make_block_ptr(in_ptr0, shape=[256], strides=[1], block_shape=[Y0BLOCK_SUB], order=[0], offsets=[yoffset]), boundary_check=[0])[:, None], [Y0BLOCK_SUB, X1BLOCK_SUB])[:, :, None]
        tl.store(tl.make_block_ptr(out_ptr0 + (1), shape=[256, 32], strides=[33, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB], order=[1, 0], offsets=[yoffset, xoffset]), tl.reshape(tl.broadcast_to(tmp0, [Y0BLOCK_SUB, X1BLOCK_SUB, 1]), [Y0BLOCK_SUB, X1BLOCK_SUB]).to(tl.int64), boundary_check=[0, 1])
        block_ptr0 = tl.make_block_ptr(in_ptr1, shape=[256, 32, 128], strides=[4096, 128, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB], order=[2, 1, 0], offsets=[yoffset, xoffset, 0])
        tmp2 = tl.load(tl.make_block_ptr(in_ptr0, shape=[256], strides=[1], block_shape=[Y0BLOCK_SUB], order=[0], offsets=[yoffset]), boundary_check=[0])[:, None, None]
        _tmp7 = tl.full([Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_2 in range(loops_r0_2):
            r0_offset = loop_r0_2 * R0_2BLOCK_SUB
            r0_2_index_1d = r0_offset + base_r0_2
            r0_2 = r0_2_index_1d[None, None, :]
            r0_index = r0_2
            r0_2_mask_1d = r0_2_index_1d < r0_2_numel
            r0_2_mask = r0_2_mask_1d[None, None, :]
            roffset = r0_offset
            rindex = r0_index
            tmp1 = tl.load(block_ptr0, boundary_check=[0, 1, 2], padding_option='zero')
            tl.device_assert(((0 <= tmp2) & (tmp2 < 1024)) | ~(y0_mask), "index out of bounds: 0 <= tmp2 < 1024")
            tmp4 = tl.load(in_ptr2 + (r0_2 + 128*tmp2), r0_2_mask & y0_mask, other=0.0)
            tmp5 = tmp1 + tmp4
            tmp6 = tl.broadcast_to(tmp5, [Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB])
            tmp8 = _tmp7 + tmp6
            _tmp7 = tl.where(r0_2_mask & y0_mask, tmp8, _tmp7)
            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_2BLOCK_SUB])
        tmp7 = tl.sum(_tmp7, 2)[:, :, None]
        tl.store(tl.make_block_ptr(out_ptr1, shape=[256, 32], strides=[32, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB], order=[1, 0], offsets=[yoffset, xoffset]), tl.reshape(tl.broadcast_to(tmp7, [Y0BLOCK_SUB, X1BLOCK_SUB, 1]), [Y0BLOCK_SUB, X1BLOCK_SUB]).to(tl.float32), boundary_check=[0, 1])
```

</details>

基线报 `NameError('R0_BLOCK is not defined')`。第 8 行虽然定义了 `RBLOCK = R0_2BLOCK_SUB`，
但 `RBLOCK` 和 `R0_BLOCK` 是两个不同的名字。修复后，指针只沿末维前进 `R0_2BLOCK_SUB` 个元素。
第 27 行的 scatter 写入和第 49 行的求和结果写入均保持原样。本次没有修改写回边界、归约数据类型或用例断言。

## A5 复测方法与结果

- 源码分支为 `fix/index-codegen-reduction-block-advance`，直接基于 `1d8e9d9939`，只增加 [一个提交][fix]。
- 两轮均用 [用例提交 `b277870`][cases]。这版已恢复 NPU 的 argmax 覆盖，原用例仓 `main` 在此前排查时
  会跳过这一参数。两轮 `test_torchinductor_strided_blocks.py` 的 SHA-256 均为
  `07e06ffa9500b0fd775c6e411769d292d8fb6c926e9bdb125577e8a9998b54cc`。
- NPU_A5 的 `pta_213`，Ascend950PR_9579，物理卡 1 映射到逻辑卡 0。Python 3.11.15，
  CANN 9.3.0-beta.1，PyTorch 2.13.0+cpu，torch-npu 2.13.0+git38817dc，
  triton-ascend 3.6.0+dev20261216，pytest 8.3.2。
- 两个版本分别从 Git 提交导出源码，在独立进程中加载对应的 `torch_npu._inductor` 和
  `torch_npu._compat.inductor`，复用安装包中的二进制。运行前校验文件哈希、模块加载路径和设备映射，
  每轮使用独立的 Inductor、Triton 和 Ascend 缓存。

加载对应版本的 Python 模块后，在用例仓 `v2.13.0/inductor_npu` 下执行以下命令。每轮重新创建缓存目录。

```bash
export TORCHINDUCTOR_NPU_BACKEND=default TORCH_COMPILE_DEBUG=1 TRITON_STORE_BINARY_ONLY=0
cache_root=$(mktemp -d "$PWD/block-advance.XXXXXXXX")
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor" TRITON_CACHE_DIR="$cache_root/triton"
export ASCEND_CACHE_PATH="$cache_root/ascend" TMPDIR="$cache_root/temp"
mkdir "$TMPDIR"
suite=test_torchinductor_strided_blocks.py::TritonBlockPointerTestGPU
argmax=test_2d_reduction_odd_shapes_view_size3_num_block_pointers_1_num_triton_kernels_1_reduction_op3_npu
python -m pytest -vv -ra --tb=short \
    "$suite::$argmax" \
    "$suite::test_reduction_fused_with_as_strided_scatter_broadcast_error_npu"
```

| 验证项 | 结果 | pytest 耗时 |
| --- | --- | --- |
| `1d8e9d9939` 的两个目标节点 | 2 失败，0 跳过 | 24.22 秒 |
| `3ca9c1ed1f` 的相同节点 | 2 通过，0 跳过 | 39.70 秒 |
| `3ca9c1ed1f` 的 `test/_inductor/test_linear_codegen_loop_scope.py::TestLoopEmitter` | 1 通过 | 3.52 秒 |

逐行比较两轮 `output_code.py` 中上述两个归约内核的函数体，差异只出现在列出的三行 `tl.advance`。
再用 Python `ast` 对照引用的变量、函数参数和局部定义，修复前 argmax 有两个未定义的分块符号，
scatter 融合归约有一个。修复后两者均为零。真机复测覆盖这两条默认模式用例和循环发射单测。

[base]: https://gitcode.com/HinPeng/pytorch/commit/1d8e9d993919a1d4774db45201c6479f1777fb16
[fix]: https://gitcode.com/luqichao/pytorch_new/commit/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191
[upstream]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L827
[save]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L3902
[tile]: https://gitcode.com/HinPeng/pytorch/blob/1d8e9d993919a1d4774db45201c6479f1777fb16/torch_npu/_inductor/codegen/triton.py#L135
[old]: https://gitcode.com/HinPeng/pytorch/blob/1d8e9d993919a1d4774db45201c6479f1777fb16/torch_npu/_inductor/codegen/loop_emitter.py#L82
[new]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/loop_emitter.py#L83
[unit]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/test/_inductor/test_linear_codegen_loop_scope.py#L496
[cases]: https://github.com/limbochao/Community-Use-Case-Testing/commit/b2778709d145d688583e490ee4c634965d0297c5
[argmax]: https://github.com/limbochao/Community-Use-Case-Testing/blob/b2778709d145d688583e490ee4c634965d0297c5/v2.13.0/inductor_npu/test_torchinductor_strided_blocks.py#L893
[scatter]: https://github.com/limbochao/Community-Use-Case-Testing/blob/b2778709d145d688583e490ee4c634965d0297c5/v2.13.0/inductor_npu/test_torchinductor_strided_blocks.py#L1519
[schedule]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/scheduling.py#L544
[plan]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/triton.py#L401
[flush]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/loop_emitter.py#L186
[kernel]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/triton.py#L1401
[args]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/triton.py#L1033
[coord]: https://gitcode.com/luqichao/pytorch_new/blob/3ca9c1ed1f77d8314d0dd260c45bd78a8d3af191/torch_npu/_inductor/codegen/loop_emitter.py#L129
[prefix]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/utils/_sympy/symbol.py#L71-L72
[symbols]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L255-L273
[shape]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L3420-L3440
[root]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/simd.py#L217-L218
[gargs]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L6425-L6438
[grange]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L5879-L5898
[gadvance]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L5908-L5937
[getblock]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L324-L326
[gstatic]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L6650-L6660
[garg]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/test/inductor/test_torchinductor_strided_blocks.py#L787-L859
[gscatter]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/test/inductor/test_torchinductor_strided_blocks.py#L1365-L1401
[gcheck]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/test/inductor/test_torchinductor_strided_blocks.py#L116-L124
