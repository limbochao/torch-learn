---
title: PR !51001 代码检视口述稿
published: false
---

# PR !51001 代码检视口述稿

## 1. 问题现象

这笔 PR 遇到的问题是 codegen 生成的 BLOCK 跟 autotune 候选里的 BLOCK 对不上。原用例在 Ascend 950PR 上
走 `torch.compile`，autotune 试运行一调 Python launcher，就报 `missing 1 required positional argument: 'X5BLOCK_1'`。
BLOCK 决定每个 program 沿切分轴处理多少个位置。候选里有 `X3BLOCK_1`，但 launcher 要的是 `X5BLOCK_1`。
运行时按形参名取值，取不到这个参数，调用在设备 kernel 启动前就失败了。 [报错和候选配置](npu-unified-axis-block-mismatch-rewritten.md#4-旧代码的状态错位)

## 2. 问题出现的场景

这个例子里，`x` 和 `y` 都沿第 2 维做 `mean`，reshape 成两张 `199 × 640` 的表 `a` 和 `b`，再把
`pad, a, b, pad, pad` 按列拼起来。出问题的是 ComboKernel 里算 `b` 的成员。它既要返回 `b`，也要把
这份均值写到拼接结果的第三段。 [Eager forward](npu-unified-axis-block-mismatch-rewritten.md#1-eager-forward-和目标-combokernel-成员)

这个例子共用的 buffer 是 `buf2`，存的是 `y` 的均值。`ir_pre_fusion.txt` 第 103 行是 `op2` 写 `buf2`，
第 201 行是 `op5` 读 `buf2`。

```text
op2.writes = [MemoryDep('buf2', 640*d0 + 64*d1 + d2, {d0: 199, d1: 10, d2: 64})]
op5.unmet_dependencies = [MemoryDep('buf2', 640*d0 + d1, {d0: 199, d1: 640})]
```

写的时候按 `[199, 10, 64]` 算地址，读的时候按 reshape 后的 `[199, 640]`
算地址。比如写侧的 `buf2[1, 1, 2]` 对应读侧的 `b[1, 66]`，相对 `buf2` 起点的元素偏移都是 706。
[IR 里的两条读写依赖](npu-unified-axis-block-mismatch-rewritten.md#op2-与-op5-共用均值-buffer-buf2)

融合以后，这里会直接拿算出来的 `tmp28` 做两次 store。`output_code.py` 第 148、149 行写的是 `out_ptr2`
和 `out_ptr3`，对应 wrapper 传入的 `buf2` 和 `buf5`。第 326 行能看到 `buf5` 是从 `buf8` 列下标 1280 开始的
视图，也就是 `joined[:, 1280:1920]`。 [wrapper 和 DSL 的对应位置](npu-unified-axis-block-mismatch-rewritten.md#融合后的均值输出与拼接切片)

## 3. 问题为什么出现，出在哪个阶段

`buf2` 上的读写依赖让 mean 和这段 cat 拷贝能融合。融合以后，`_detect_different_expansions()` 才看这个成员
收集到的 load 和 store 地址，比的是同前缀的轴有没有不同的长度组合。访问不同 buffer 的地址也参与比较。
如果两条地址只差一个常量偏移，轴长组合相同，单凭这两条地址就不会触发展平。

本例读 `y` 的地址用 `x0 + 64*r2 + 640*x1`，其中 `x` 轴从内到外是 `(64, 1990)`。写 `buf5` 用
`x4 + 3200*x5`，对应 `(640, 199)`。两组都在描述 `127360` 个输出位置。写 `buf2` 的 store 刚好有唯一
匹配的展平轴 `x3`，所以 codegen 统一用 `x3` 编号，再分别用除法和取模算回两套坐标。 [展开检测和地址对照](npu-unified-axis-block-mismatch-rewritten.md#2-不同索引在什么条件下导致-block-不一致)

错位出在融合后的 NPU codegen 阶段。`SplitTiling` 先选了按 199 行切分的 `x5`。后面的统一轴改写把 `x5`
移出活动轴，`self.split_axis` 还拿着原来的 `x5` 对象。修复前 `output_code.py` 第 70 行能看到这个差别。
生成签名和 grid 时直接读取旧轴，grid 就按 `(199, 'X5BLOCK_1')` 分块。给 autotune 的切分轴序号来自旧 `x5`
的 `sorted_order`，还是 0。它用这个序号去新的 `axis_names=['x3', 'r2']` 找第 0 项，于是候选生成了 `X3BLOCK_1`。
[旧状态和元数据](npu-unified-axis-block-mismatch-rewritten.md#4-旧代码的状态错位)

DSL 里也能直接看出来。上面用 `tl.cdiv(199, X5BLOCK_1)` 算 program 数，下面给 `pid_offset_x5` 赋值后，
`x3` 的循环仍然从零开始。这里的 `X3BLOCK_SUB_1` 只管一轮循环处理多少个元素。
[修复前 DSL](npu-unified-axis-block-mismatch-rewritten.md#修复前--4f57da690b)

## 4. 其他场景有没有同样的问题

普通 kernel 也有。原来的 `mean + cat` 关掉 ComboKernel 后走 `Z0BLOCK`，修复前就能跑通。我另外验证了
两路输入的末两维分别切出 `126 × 80` 和 `105 × 96`，reshape 成每行 `10080` 个元素后相加。再把相加结果做一次
归约是第二个用例。这两张图都关了 ComboKernel，旧代码依然把已移除的 `x6` 写成 `X6BLOCK` 参数，
所以 `GridNpu` 在启动前就报找不到轴 `x6`。 [普通逐元素和归约的对照](npu-unified-axis-block-mismatch-rewritten.md#6-普通-kernel-也会出现同类错位)

## 5. 怎么修，改在哪个阶段，有什么影响

生产改动都在 NPU codegen 的 `triton.py`。统一轴改写发生时，`_apply_guarded_expansions()` 把已选的
split 轴从 `x5` 迁到 `x3`，重新编号 split 和 tiling 轴，再清掉引用旧轴的 grouped autotune 计划。后面生成签名和 grid 时会
直接读到 `x3`，autotune 按序号也会找到 `x3`，所以三处都用 `X3BLOCK_1`。生成的 DSL 用
`pid_offset_x3 * X3BLOCK_1` 算每个 program 从哪里开始，再按 `X3BLOCK_SUB_1` 在自己的块里循环。

另一处改在 `indexing()` 生成访存 mask 的时候。像 `x4` 和 `x5` 都从 `x3` 算出来，所以地址用的是
`x3_mask`，读 `y` 时再加上归约轴的 `r2_mask`。比如 `x3=127360` 会算出行号 `x5=199`，已经落在拼接
输出的 199 行之外，mask 会挡住这个位置的读写。 [生产代码的两处改动](npu-unified-axis-block-mismatch-rewritten.md#5-51001-的三步修复) · [修复后 DSL](npu-unified-axis-block-mismatch-rewritten.md#修复后--5cad388aaa)

普通 kernel 和 ComboKernel 成员都用这套 codegen。回归覆盖了 `mean + cat` 的 ComboKernel 开关，以及普通逐元素和
普通归约。NPU 上的输出都与 eager 一致，
用最终提交 `3835da23f1` 跑原脚本时，`test_reduction_cat_runtime_blocks` 也通过了。原脚本另有一项 DSL
文本断言把有归约的 kernel 里 `3200` 行 stride 的 store 判成冲突。这里 `3200` 是 `joined` 的行距，
对应的 store 已经带上 `x3_mask`。 [NPU 对照和回归](npu-unified-axis-block-mismatch-rewritten.md#8-复现和验证)
