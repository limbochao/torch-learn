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

## 为什么归因于代码生成

`tl.make_block_ptr` 创建一个指向多维数据块的指针，`tl.advance` 按各维给定的元素数移动这个指针。
每轮循环读完一块数据后，下一次读取的位置必须与下一轮的坐标一致。这里的差异来自步长计算和循环代码生成两个环节。

1. PyTorch 的 [`BlockPtrOptions.advance_roffset`][upstream] 分别把归约偏移设为通用块长和 0，
   用两者的地址偏移差表示一次移动。表达式里的 `TritonSymbols.block_sizes[symt]` 对应 `R0_BLOCK` 或
   `R1_BLOCK`。Inductor 将非零的移动向量[保存在 `kernel.pointer_advancements` 中][save]。
2. NPU 的 [`NPUIterationRangesRoot.block_size()`][tile] 根据当前轴名返回实际分块符号。
   例如轴 `r0_2` 对应 `R0_2BLOCK_SUB`。循环坐标也按这个符号计算。
3. 基线的 [`LoopEmitter._axis_scope`][old] 把包含通用块长的表达式直接写入 `tl.advance`。
   两个内核都只声明了带轴编号的归约块长。Triton 编译时找不到通用变量，抛出 `NameError`，
   用例还没有执行到结果比较。

同一个 `R0_BLOCK` 在这两个内核中对应不同的轴名。修复在 [`_axis_scope`][new] 中为当前有指针移动的
归约循环建立符号映射。先按原逻辑合并外层前进量与内层回退量，再用 SymPy 的 `xreplace` 对每个分量
做精确的符号替换，最后生成 `tl.advance`。这样能同时处理内外两层，也保留了原有的回退公式。

## 129 × 129 的 argmax 为什么需要两次移动

输入视图的步幅为 `(258, 1)`。用例将编译得到的最大值展平索引与 eager 比较，要求生成 1 个 Triton
内核、1 个块指针，并检查两个归约轴的分块符号。`triton_red_fused_argmax_0` 用同一指针遍历行块和列块。

基线 `output_code.py` 中的两行如下。先报错的是内层的 `R1_BLOCK`，外层表达式中还保留了两个未定义的符号。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, R1_BLOCK])
        block_ptr0 = tl.advance(block_ptr0, [R0_BLOCK, (-1)*R1_BLOCK*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
```

修复后，内层沿列方向前进，外层切换到下一行块并把列方向的指针移回起点。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, R1_1BLOCK_SUB])
        block_ptr0 = tl.advance(block_ptr0, [R0_0BLOCK_SUB, (-1)*R1_1BLOCK_SUB*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
```

最后一块即使只有部分元素有效，指针也按完整块长移动。设列块长为 `B`，一共移动 `ceil(129 / B)` 次，
回退量就是 `B × ceil(129 / B)`。用 [循环发射回归测试][unit] 的小例子可以看清这一点。
内层长度 5、块长 4，起点依次为 0 和 4，第二次移动后指针在 8。外层步长为 2，
所以切换行块时需要移动 `[2, -8]`。只退 5 会让下一行块的起始列偏移变成 3。

## scatter 融合用例中哪个指针出错

用例把索引 `a` 从 `(4, 64, 1)` 扩展到 `(4, 64, 32)`，同时计算两个输出。

- `side` 通过 `as_strided_scatter` 从偏移 1 开始，把 `a` 写入形状为 `(4, 64, 33)` 的零张量。
- `reduced` 通过 `(b + torch.embedding(table, a).unsqueeze(0)).sum(-1)` 对末维 128 个数求和。

用例将两个输出与 eager 比较，设置 `atol=3e-5`，并检查生成了 2 个 Triton 内核。
报错位于 `triton_red_fused_add_embedding_sum_unsqueeze_1` 中读取 `b` 的指针。
该指针的形状为 `[256, 32, 128]`，步幅为 `[4096, 128, 1]`。基线中循环坐标已经使用
`r0_offset = loop_r0_2 * R0_2BLOCK_SUB`，指针移动却仍引用 `R0_BLOCK`。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_BLOCK])
```

修复后，指针与循环坐标同步前进。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, 0, R0_2BLOCK_SUB])
```

这里只移动归约维。修复范围限于指针步长，没有修改 scatter 写回边界、归约数据类型或用例断言。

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

对比两轮 `output_code.py` 中上述两个归约内核的 `@triton.jit` 函数体，差异只出现在列出的三行
`tl.advance`。修复后均无独立的 `R0_BLOCK` 或 `R1_BLOCK` 引用。复测覆盖这两条默认模式用例和循环发射单测。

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
