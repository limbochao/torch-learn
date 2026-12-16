---
title: "RFC #6045 Index codegen 的 8 条 NPU 用例失败复盘"
---

# RFC #6045 Index codegen 的 8 条 NPU 用例失败复盘

失败清单有 8 条记录。普通 `cumsum` 同一条记录包含 FP16 和 FP32 两个节点，所以共执行 9 个 pytest
节点。编译器基线固定在 `codex/index-codegen-v5-rebase-v2` 的 `074dfe23d9`，用例基线是
`Community-Use-Case-Testing` 的 `main` 提交 `37c7b14`。测试入口为
`v2.13.0/inductor_npu`，保留用例原有的 eager 比较、固定参数和 dtype/shape 断言。
[RFC #6045][rfc] · [编译器基线][code-base] · [用例基线][case-base]

## 逐项判定

| 用例 | 基线表现和判定 |
| --- | --- |
| `test_2d_reduction_odd_shapes`，`129×129` 非连续视图，`argmax` | 用例 `main` 会跳过。恢复执行后，原编译器生成未定义的 `R1_BLOCK`。归因于 codegen，另恢复 NPU argmax 参数的实际测试覆盖。 |
| `test_3d_permute_tiling` | eager 对比、单 Triton kernel 和 3 个 block pointer 检查均通过，最后的 `XBLOCK` 字符串断言失败。只更新用例后，原编译器通过同一节点。 |
| `test_reduction_fused_with_as_strided_scatter_broadcast_error` | 原编译器生成未定义的 `R0_BLOCK`。修复步长后，全局确定性模式还复现了写回越过分核边界。两处均归因于 codegen。 |
| `test_comprehensive_cumsum_npu_float16`、`test_comprehensive_cumsum_npu_float32` | 目标基线在默认和确定性模式均通过。附件中的精度偏差在目标提交和本次环境中未复现。 |
| `test_comprehensive_expand_copy_npu_float16` | sample 4 的反向归约将 FP32 operand reshape 后标成 FP16，Triton 静态断言失败。归因于 codegen。 |
| `test_comprehensive_kron_npu_float16` | sample 0 的反向归约发生相同的 FP32/FP16 标注错误。归因于 codegen。 |
| `test_comprehensive_masked_cumprod_npu_float32` | 目标基线在默认和确定性模式均通过。附件中 sample 1 的精度偏差在目标提交和本次环境中未复现。 |
| `test_comprehensive_masked_cumsum_npu_float32` | 目标基线在默认和确定性模式均通过。附件中 sample 1 的精度偏差在目标提交和本次环境中未复现。 |

用例侧的判据是数值和结构都满足原测试意图，仅生成符号的命名不同。编译器侧的判据是同一输入下实际生成的
DSL 违反自身的变量定义或 dtype 约束，且用例原有检查能在修正后的 DSL 上通过。

## 归约循环的 block pointer 步长

block pointer 描述一个形状固定的访存 tile。每次迭代末尾的 `tl.advance` 将它移到下一块。
PyTorch 2.13 的 `BlockPtrOptions.advance_roffset()` 按社区符号 `R0_BLOCK`、`R1_BLOCK` 推导步长。
Index codegen 的 `NPUIterationRangesRoot.block_size()` 用实际 lane tile 的 `BLOCK_SUB` 符号。
原 `LoopEmitter` 直接打印社区返回的步长表达式，导致 DSL 使用了签名和函数体都未定义的旧变量。
[PyTorch 2.13 BlockPtrOptions][community-triton] · [归约循环发射修复][pointer-fix]

修复后，`as_strided_scatter` 融合归约使用与其循环索引相同的 `R0_2BLOCK_SUB` 作为步长。
`129×129` argmax 的内层按 `R1_1BLOCK_SUB` 前进，外层前移 `R0_0BLOCK_SUB` 并回退内层已经走过的距离。
下面是该 argmax kernel 的两级循环末尾。

```python
            block_ptr0 = tl.advance(block_ptr0, [0, R1_1BLOCK_SUB])
        block_ptr0 = tl.advance(block_ptr0, [R0_0BLOCK_SUB, (-1)*R1_1BLOCK_SUB*((128 + R1_1BLOCK_SUB) // R1_1BLOCK_SUB)])
```

回退距离按实际迭代次数计算，覆盖最后一个不满 tile 的情况。新增的循环发射单测覆盖指针仅随内层轴移动
的情况。长度 5 的轴用步长 4 迭代两次，外层的回退量为 `-8`。
[循环发射回归测试][pointer-fix]

## scatter 的分核尾块

修复归约步长后，默认模式通过。全局确定性模式选中 `Y0BLOCK=5`、`Y0BLOCK_SUB=4` 的候选，
同一用例仍有结果偏差。`Y0BLOCK` 是一个 Triton program 负责的行数，`Y0BLOCK_SUB` 是单次循环处理的行数。
第 0 个 program 负责第 0–4 行，第二次迭代覆盖第 4–7 行。原 block pointer 用 `shape=[256, 32]`
检查全局边界，第 5–7 行也会写回，覆盖第 1 个 program 负责的部分结果。

修复让普通访存 mask 和 block pointer 共用 `y0_end`。当地址按同一逻辑轴线性变化时，block pointer
用它作为该维长度，并开启该维边界检查。当一条分核轴通过除法和取模映射成多个指针维度时，
分核尾部可能落在多维 tile 的中间，社区 indexing 生成逐元素 mask。
候选参数仍是 `Y0BLOCK=5`、`Y0BLOCK_SUB=4`，修复后用例通过。
[分核边界修复][program-bound-fix]

```python
    y0_end = min(Y0BLOCK + y0_offset, y0_numel)
    ...
    for loop_y0 in range(loops_y0):
        ...
        tl.store(tl.make_block_ptr(out_ptr1, shape=[y0_end, 32], strides=[32, 1], block_shape=[Y0BLOCK_SUB, X1BLOCK_SUB], order=[1, 0], offsets=[yoffset, xoffset]), tl.reshape(tl.broadcast_to(tmp7, [Y0BLOCK_SUB, X1BLOCK_SUB, 1]), [Y0BLOCK_SUB, X1BLOCK_SUB]).to(tl.float32), boundary_check=[0, 1])
```

## 多轴归约 reshape 的计算 dtype

`expand_copy` 和 `kron` 的问题都出现在 FP16 输入的反向归约。kernel 已将加载或乘法的中间值提升到 FP32。
把多个归约 tile 轴合并为 `RBLOCK` 时，`reduction_collapse_dims()` 曾沿用调用者传来的归约 dtype。
`tl.reshape` 只改变形状，原先生成的 FP16 静态断言与实际的 FP32 值矛盾。
修复保留 operand 的计算 dtype，归约结果的转换仍由归约结果发射逻辑处理。
[dtype 修复][dtype-fix]

以下是 `kron` 反向 kernel 的修复后摘录。

```python
            tmp3 = tl.broadcast_to(tmp2, [Y0BLOCK_SUB, X1BLOCK_SUB, R0_2BLOCK_SUB, R1_3BLOCK_SUB])
            tl.static_assert(tmp3.dtype == tl.float32)
            tmp5 = tl.reshape(tmp3, [Y0BLOCK_SUB, X1BLOCK_SUB, RBLOCK])
            tl.static_assert(tmp5.dtype == tl.float32)
```

## 用例分支

三维 permute kernel 的三个 lane tile 分别为 `Z0BLOCK_SUB`、`Y1BLOCK_SUB`、`X2BLOCK_SUB`。
`X2BLOCK_SUB` 是 kernel 体内的常量，即使该轴没有运行时分核参数也能证明它参与了三维 tiling。
用例断言识别带编号的 NPU tile 名。odd-shape 测试在 NPU 上恢复两条 argmax 参数，
仍检查 block pointer 数、kernel 数、归约轴和结果。
[用例修复][case-fix]

## 扫描用例的对照

四个扫描节点在目标基线的默认模式和确定性模式均通过。另按附件中的形状和归约轴构造固定 NPU 输入，
分别对照普通 `cumsum` 的 sample 0 和两个 masked scan 的 sample 1。生成代码包含 `tl.associative_scan`，
这组固定输入上 compiled 与 eager 的最大绝对差均为 0。四个节点只做复测，保留原扫描实现和测试精度要求。
附件未注明当时的编译器提交，无法把历史误差归因到某一提交。

## 真机验证

2026-12-15 在 NPU_A5 Docker 工作目录中运行，使用 `pta_213`、Ascend950PR_9579、Python 3.11.15、
PyTorch `2.13.0+cpu`（`cf30153c4c`）、torch_npu `2.13.0+git38817dc`、
Triton 3.6.0、CANN 9.3.0-beta.1、pytest 8.3.2。测试进程从对应 Git 提交加载
`torch_npu._inductor` 和 `torch_npu._compat.inductor` 的 Python 源码，C++ 扩展和设备运行时来自 conda 环境。

编译器修复分支 `fix/index-codegen-rfc6045` 从已推送到 `origin` 的 RFC 分支创建。
用例修复分支 `fix/inductor-npu-rfc6045` 从用例仓的 `main` 创建。
[编译器修复分支][code-branch] · [用例修复分支][case-branch]

| 编译器 | 用例 | 验证范围 | 结果 | 目录 |
| --- | --- | --- | --- | --- |
| `074dfe23d9` | `37c7b14` | 9 个节点，默认模式 | 4 通过、4 失败、1 跳过 | `run-baseline` |
| `074dfe23d9` | `b277870` | 仅 129×129 argmax、3D permute | permute 通过，argmax 生成未定义变量 | `run-case-only` |
| `074dfe23d9` | `37c7b14` | 4 个扫描节点，确定性模式 | 4 通过 | `run-scan-deterministic` |
| `a2db3dd904` | `b277870` | 9 个节点，默认模式 | 9 通过 | `run-final-default` |
| `a2db3dd904` | `b277870` | 9 个节点，确定性模式 | 8 通过、scatter 失败 | `run-final-deterministic` |
| `693f04e37f` | `b277870` | 9 个节点，默认模式 | **9 通过** | `run-693f-default` |
| `693f04e37f` | `b277870` | 9 个节点，确定性模式 | **9 通过** | `run-693f-deterministic` |
| `693f04e37f` | `b277870` | 额外恢复的 3×3 argmax 节点，确定性模式 | 1 通过 | `run-693f-argmax-3x3` |
| `693f04e37f` | — | 循环发射、社区发射适配及同一 DSL 的多配置验证 | 23 通过 | `run-693f-code-tests` |

确定性模式在同一个 pytest 进程同时设置 `TORCHINDUCTOR_DETERMINISTIC=1` 和
`torch.use_deterministic_algorithms(True)`。OpInfo 节点未限制 `PYTORCH_OPINFO_SAMPLE_INPUT_INDEX`。

原始日志、JUnit 和生成代码保存在容器工作目录
`/home/l30023782/PTA_210/codex-rfc6045-20261215`。用例节点清单在该目录的 `launcher/nodeids.txt`。
在目录中执行以下命令可重跑两种模式，`RFC6045_CARD` 指定容器可见的物理卡。

```bash
cd /home/l30023782/PTA_210/codex-rfc6045-20261215
RFC6045_CARD=1 bash launcher/run.sh code-693f04e37f cases-fix recheck-default
RFC6045_CARD=0 RFC6045_DETERMINISTIC=1 bash launcher/run.sh code-693f04e37f cases-fix recheck-deterministic
```

[rfc]: https://gitcode.com/Ascend/pytorch/issues/6045
[code-base]: https://gitcode.com/luqichao/pytorch_new/commit/074dfe23d957ff7fcfad9d13f6c8579a3b147ef6
[case-base]: https://github.com/limbochao/Community-Use-Case-Testing/commit/37c7b147fee0a20a4d6dc23cb7a88ba80ae1978f
[community-triton]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/codegen/triton.py#L828
[pointer-fix]: https://gitcode.com/luqichao/pytorch_new/commit/54e8ffe68f5f8da60856f3ac0feb0b06b0d35a8d
[program-bound-fix]: https://gitcode.com/luqichao/pytorch_new/commit/693f04e37fbbe2e10da4e8a75f916dfe37ab5ef9
[dtype-fix]: https://gitcode.com/luqichao/pytorch_new/commit/a2db3dd904d4eaf039f8d6ba4915fa28fb3088ff
[case-fix]: https://github.com/limbochao/Community-Use-Case-Testing/commit/b2778709d145d688583e490ee4c634965d0297c5
[code-branch]: https://gitcode.com/luqichao/pytorch_new/tree/fix/index-codegen-rfc6045
[case-branch]: https://github.com/limbochao/Community-Use-Case-Testing/tree/fix/inductor-npu-rfc6045
