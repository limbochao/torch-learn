---
title: Index codegen 归约循环中未定义的 R0_BLOCK 和 R1_BLOCK
---

# Index codegen 归约循环中未定义的 R0_BLOCK 和 R1_BLOCK

## 1. 问题现象与修复前的 DSL

2026-12-17，在 NPU_A5 上用 [HinPeng 原分支的 `1d8e9d9939`][base] 复现了两个编译错误。
Triton 编译到 `tl.advance` 时找不到步长变量，抛出 `NameError`。此时内核尚未执行，用例还没开始与 eager 比较结果。

| 用例 | 块指针指向的输入 | 首个编译错误 |
| --- | --- | --- |
| [129 × 129 非连续视图的 argmax][argmax] | 步幅为 `(258, 1)` 的二维输入 | `R1_BLOCK is not defined` |
| [as_strided_scatter 与求和融合][scatter] | 参与末维求和的输入 `b` | `R0_BLOCK is not defined` |

这里的 DSL 指 Inductor 生成的 Triton Python 源码。`tl.make_block_ptr` 创建一个指向多维数据块的指针，
`tl.advance` 则按各维给出的元素数移动指针。读这段 DSL 时，可以把内核声明的分块参数、
每轮计算坐标的步长、指针移动量放在一起核对。

### argmax 的内外两层都引用了未定义的步长

`triton_red_fused_argmax_0` 用同一指针遍历行块和列块。函数参数和 `block_shape` 都使用
`R0_0BLOCK_SUB`、`R1_1BLOCK_SUB`，循环也分别用它们计算行、列偏移。
下面是基线 `output_code.py` 中两层循环末尾的原文。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, R1_BLOCK])
        block_ptr0 = tl.advance(block_ptr0, [R0_BLOCK, (-1)*R1_BLOCK*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
```

内层先遇到未定义的 `R1_BLOCK`。外层换行时，行方向用了未定义的 `R0_BLOCK`，
列方向的回退量里还引用了 `R1_BLOCK`。函数体中定义的 `RBLOCK` 是两个块长的乘积，用于展平数据，
无法单独表示行步长或列步长。

### scatter 融合用例在移动求和输入的读指针时报错

用例把索引 `a` 从 `(4, 64, 1)` 扩展到 `(4, 64, 32)`，同时计算两个输出。

- `side` 通过 `as_strided_scatter` 从偏移 1 开始，把 `a` 写入形状为 `(4, 64, 33)` 的零张量。
- `reduced` 通过 `(b + torch.embedding(table, a).unsqueeze(0)).sum(-1)` 对末维 128 个数求和。

在 `triton_red_fused_add_embedding_sum_unsqueeze_1` 中，`block_ptr0` 指向 `b`，
形状为 `[256, 32, 128]`，步幅为 `[4096, 128, 1]`。
归约坐标用 `r0_offset = loop_r0_2 * R0_2BLOCK_SUB` 计算，循环末尾却生成了下面这行。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_BLOCK])
```

函数体中有 `RBLOCK: tl.constexpr = R0_2BLOCK_SUB`，没有定义 `R0_BLOCK`。
两个内核的循环坐标都用带编号的 `BLOCK_SUB`，只有移动指针时引用了 `R0_BLOCK` 或 `R1_BLOCK`。

## 2. 上游 GPU 如何处理归约步长

**同版本 PyTorch 的 GPU 普通循环归约路径没有这处符号错配。** 在这条路径中，
`R0_BLOCK`、`R1_BLOCK` 本身就是合法的分块参数。以下结论来自 A5 所用 PyTorch 2.13
提交 `cf30153c4c1` 的源码，未在 GPU 上运行这两个节点。

### GPU 的参数、循环和指针使用同一套名称

以第二条归约轴为例，[`SymT.R1_INDEX` 的前缀][prefix] 是 `r1_`。
[`TritonSymbols.block_sizes`][symbols] 和 [`IterationRangesRoot.block_size()`][root]
都将前缀大写后拼接 `BLOCK`，得到 `R1_BLOCK`。

| 环节 | 上游 GPU 的生成方式 |
| --- | --- |
| 声明参数 | [`codegen_kernel`][gargs] 调用 `add_constexpr_arg(f"{tree.prefix.upper()}BLOCK")`，声明 `R1_BLOCK`。 |
| 计算循环坐标 | [`codegen_body`][grange] 将 `R1_BLOCK` 作为 `tl.range` 的步长。 |
| 计算指针移动量 | [`advance_roffset`][upstream] 分别用通用块长和 0 代入归约偏移，两者之差就是单步移动量。 |
| 移动指针 | [`codegen_block_ptr`][save] 保存非零移动向量，[循环末尾][gadvance] 直接将它写入 `tl.advance`。 |

因此，同样的 `[0, R1_BLOCK]` 在这条 GPU 路径中有明确的定义。
上游的 [二维 argmax][garg] 用例还会[检查两个归约块长的名字][gcheck]，[scatter 融合用例][gscatter] 则显式关闭持久化归约。

对于一次覆盖整个归约范围的持久化归约，上游在 [`codegen_static_numels`][gstatic] 中将块长定义为函数内的常量。
因此，判断一个分块符号是否已定义，需要同时检查参数列表和函数体。

### NPU 为什么会出现两套名称

NPU 复用了上游的指针移动计算，生成分块参数时则使用具体轴名。两条取块长的路径由此产生差异。

- 计算[块形状 `block_shape`][shape] 时，`TritonSymbols.get_block_size` 调用轴对象的
  [`block_size()`][tile]。NPU 根据具体轴名返回带编号的 `BLOCK_SUB` 符号。
  [参数声明][args]和[循环坐标][coord]也按该轴名生成。
- 计算指针步长时，`advance_roffset` 直接查 `TritonSymbols.block_sizes[symt]`。
  `symt` 只表示轴类型，例如 `R0_INDEX`。查表结果是 `R0_BLOCK`，这一步不会调用 NPU 的 `block_size()`。
  [基线循环生成代码][old] 将这份表达式直接写进了 `tl.advance`。

## 3. 解决思路

**保留上游的指针移动算法，让每个归约轴的指针和循环坐标共用同一个块长。**
同一个 `R0_BLOCK` 在两个内核中对应不同的参数，必须根据当前内核的轴来确定映射。

| 用例和轴 | 移动表达式中的通用符号 | 该轴实际的步长 |
| --- | --- | --- |
| argmax 行轴 `r0_0` | `R0_BLOCK` | `R0_0BLOCK_SUB` |
| argmax 列轴 `r1_1` | `R1_BLOCK` | `R1_1BLOCK_SUB` |
| scatter 融合求和轴 `r0_2` | `R0_BLOCK` | `R0_2BLOCK_SUB` |

### 为什么要同时处理前进量和回退量

scatter 融合用例中读取 `b` 的指针只需沿末维移动。argmax 的行、列循环共用一个指针，换行时还要退回内层已经走过的距离。
上游和 NPU 都按 `外层单步向量 − 内层单步向量 × 内层循环次数` 计算实际移动量。

[回归测试][unit]将内层长度设为 5、块长设为 4，指针从 0 走到 4，再走到 8。
最后一块只有 1 个有效元素，但指针仍按完整块长前进。外层步长为 2，切换到下一行块时
应移动 `[2, -8]`。如果只退 5，下一行块的起始列偏移就会变成 3。

对应到 129 列的 argmax，设列块长为 `B`，应回退 `B × ceil(129 / B)`。
基线已经用 `R1_1BLOCK_SUB` 算对了循环次数，乘在前面的块长却仍是 `R1_BLOCK`。
只替换外层自己的 `R0_BLOCK`，就会漏掉回退项里的内层符号。

### 为什么在生成循环末尾的指令时绑定步长

到这一步，轴规划已确定，当前作用域内的全部归约轴、指针和内外层移动量都可用。
此时先合成完整的移动向量，再按轴替换里面的符号，能一次覆盖前进和回退两部分。
表达式还没有转成源码文本，可以精确替换变量并保留系数、正负号和向上取整。

这让 NPU 继续复用上游的访存计算和循环回退公式。适配仅涉及输出步长时的符号选择，
无需调整分块方案、增加内核参数，或让上游的 `advance_roffset` 依赖 NPU 的轴编号。

## 4. 实际实现

[修复提交 `3ca9c1ed1f`][fix] 修改了 `torch_npu/_inductor/codegen/loop_emitter.py` 中的
[`LoopEmitter._axis_scope`][new]，并扩展了嵌套归约的回归测试。

### 在 codegen 的哪个阶段写出指针移动

以 [`NPUTritonScheduling._codegen_schedule_source`][schedule] 为入口追踪这两个内核的生成过程。
**修改点在第 3 步组装归约循环时。** 基线在这一步写入未定义的变量名，到第 5 步 Triton 解析源码时才报错。

| 阶段 | 代码路径 | 作用 |
| --- | --- | --- |
| 1. 规划轴和分块 | [`_prepare_execution_plan` 和 `_bind_execution_entries`][plan] | 确定遍历方式、循环顺序和具体轴名。 |
| 2. 计算访存偏移 | `codegen_block_ptr` 调用 `advance_roffset` | 将非零移动向量存入 `kernel.pointer_advancements`。 |
| **3. 组装归约循环** | [`LoopEmitter.flush`][flush] 调用 `_axis_scope` | 写循环头和坐标，插入访存与计算语句，退出作用域时生成 `tl.advance`。 |
| 4. 组装 Triton 源码 | [`NPULinearTritonKernel.codegen_kernel`][kernel] | 声明参数，写出函数体。 |
| 5. Triton 编译 | `triton.compile → ast_to_ttir` | 解析变量，将 Python 语法树转成 Triton 中间表示。 |

`flush()` 可以在切换归约区域时触发，也可以由 `codegen_body()` 通过 `LoopEmitter.finish()` 调用。
进入 `_axis_scope` 时先写循环头和坐标，执行到 `yield` 时由调用者插入循环体。
补丁放在 `yield` 之后、`kernel.index_to_str(advancement)` 之前，生成的指针移动位于本轮读取和下一轮读取之间。

### 如何把通用符号替换为当前轴的块长

`loop_trees` 收集当前作用域中以循环方式遍历的归约轴。对于需要移动指针的轴，
用 `tree.symt` 取得通用符号，用 `tree.block_size()` 取得该轴的实际块长。下面是补丁中的两处摘录。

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

**与上游对齐的部分**是移动量的计算和写出位置。两端都复用 `advance_roffset`，
由内到外在各层循环末尾移动指针。上游用 `CeilDiv(prev_tree.numel, prev_block)` 计算内层循环次数，
其中 [`TritonSymbols.get_block_size(prev_tree)`][getblock] 返回 `prev_tree.root.block_size()`。
NPU 的 `CeilDiv(inner.numel, inner.block_size())` 使用同样的向上取整规则。

**NPU 额外做的一步**是用 SymPy 的 `xreplace` 替换合成向量中完全匹配的符号。
它只作用于即将写出的表达式，保留了原有循环顺序、回退公式和参数列表。

### 实际生成的 DSL 对照

以下两组差异来自 A5 两轮 `output_code.py`。`-` 是基线 `1d8e9d9939`，`+` 是修复提交 `3ca9c1ed1f`。
展开可查看每版归约内核从 `@triton.jit` 到最后一次 `tl.store` 的原文，省略外层编译包装、元数据和其他内核。
行号从 `@triton.jit` 算起。

#### argmax 的内层前进和外层回退

第 2 行的参数、第 11 行的 `block_shape` 和第 15、22 行的坐标计算都保持原样。
第 40、41 行改用同一组块长。内层沿列方向走 `R1_1BLOCK_SUB`，外层前进 `R0_0BLOCK_SUB` 行，
同时把列偏移退回 0。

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

#### scatter 融合归约的末维读指针

第 28 行为 `b` 创建 `block_ptr0`，第 32 行计算归约偏移，第 40 行读取输入。
唯一变化在第 47 行，指针沿末维前进 `R0_2BLOCK_SUB` 个元素。
第 27 行的 scatter 写入和第 49 行的求和结果写入均保持原样。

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

## 5. NPU_A5 验证结果

**默认模式下，两个节点修复前均失败，修复后均通过，零跳过。** 两轮使用同一份用例，断言保持不变。

- argmax 将编译得到的最大值展平索引与 eager 比较，要求 1 个 Triton 内核、1 个块指针和两个归约轴的分块符号。
- scatter 用例将 `side` 和 `reduced` 都与 eager 比较，设置 `atol=3e-5`，并检查生成了 2 个 Triton 内核。

| 验证项 | 结果 | pytest 耗时 |
| --- | --- | --- |
| `1d8e9d9939` 的两个目标节点 | 2 失败，0 跳过 | 24.22 秒 |
| `3ca9c1ed1f` 的相同节点 | 2 通过，0 跳过 | 39.70 秒 |
| `3ca9c1ed1f` 的 `test/_inductor/test_linear_codegen_loop_scope.py::TestLoopEmitter` | 1 通过 | 3.52 秒 |

逐行比较两轮 `output_code.py` 中上述两个归约内核的函数体，差异只出现在列出的三行 `tl.advance`。
再用 Python `ast` 对照引用的变量、函数参数和局部定义，修复前 argmax 有两个未定义的分块符号，
scatter 融合归约有一个。修复后两者均为零。真机复测覆盖这两条默认模式用例和循环发射单测。

### 环境与复测命令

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
