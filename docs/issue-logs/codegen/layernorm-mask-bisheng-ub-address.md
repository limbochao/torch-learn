---
title: PR 51140 后 LayerNorm 精度回归与 Bisheng UB 地址取证
published: false
---

# PR 51140 后 LayerNorm 精度回归与 Bisheng UB 地址取证

Ascend 950 上的融合 LayerNorm 在中心化时读错了每行前 64 个 FP32 元素。原始两次 `sum` 的 kernel 中，
LLVM IR 为残差写入和读回指定了同一个片上缓冲区（Unified Buffer，UB）基址 `0x19840`。
Bisheng 生成读回指令时漏写地址的高 16 位，实际基址变为 `0x9840`。同一输入上的 Welford SIMD 路径也出现了
UB 基址高位丢失，两条路径都能按错地址逐位重建归一化输出。

PR #51140 的 `_reduction_value_masks()` 在 persistent reduction 的归约轴均满足常量 mask 条件时，省去归约输入上冗余的
轴 mask。这个用例的两处 `tl.where` 因此消失，CANN 将残差写入和后续读取融合进同一个向量函数，触发了错误的地址生成。
[PR #51140](https://gitcode.com/Ascend/pytorch/pull/51140) ·
[验证版本的 mask 消减逻辑](https://gitcode.com/Ascend/pytorch/blob/e22e270852e7872b236e3877b34c0c9921bbfc12/torch_npu/_inductor/codegen/triton.py#L4214-L4238)

## 复现设置

| 项目 | 实测设置 |
| --- | --- |
| 设备和编译器 | Ascend 950（A5），Triton `3.6.0`，CANN `9.3.0-beta.1` |
| PyTorch 和 TorchNPU | PyTorch `2.13.0+cpu`，TorchNPU `2.13.0.dev20261129` |
| Inductor 源码 | Ascend/pytorch `master` 的 `e22e270852`，仅通过导入路径使用该提交的 `torch_npu/_inductor` Python 源码 |
| 残差输入 `lhs, rhs` | FP32，形状 `(1, 512, 768)`，stride `(393216, 768, 1)` |
| 仿射输入 `weight, bias` | FP32，形状 `(768,)`，stride `(1,)`。原始用例中 `weight` 全为 1，`bias` 全为 0 |
| FX 计算和编译选项 | 保留两遍归约及 `eps=1e-12`，`fullgraph=True`，`dynamic=False`，`split_reductions=False`，开启 deterministic algorithms |
| 胜出的分块 | `SIMT_TEMPLATE`，`compile_mode=simd_simt_template`，`X0BLOCK=X0BLOCK_SUB=16`，`R1BLOCK_SUB=768`，`num_warps=1`，`num_stages=2`，`multibuffer=False` |

归档用例固定使用表中的分块，默认用 seed 0 生成相同形状、stride 和 dtype 的输入。
`--data` 可复用原始 `data.pth` 中索引 `1, 2, 3, 4` 的张量。eager 和 `torch.compile` 执行同一张图，
返回残差、均值、归一化输出和 `rstd`。其中 `rstd` 是 `1 / sqrt(variance + eps)`。
FP32 比较使用 `atol=1e-5` 和 `rtol=1.3e-6`。[复现脚本和运行方法](../../../scripts/repro/layernorm_mask_bisheng/README.md)

~~~python
def layernorm(lhs, rhs, weight, bias):
    residual = (lhs + rhs).clone()
    mean = residual.sum(dim=2, keepdim=True) / 768.0
    centered = residual - mean.expand(1, 512, 768)
    variance = centered.square().sum(dim=2, keepdim=True) / 768.0
    rstd = (variance + 1e-12).rsqrt()
    normalized = centered * rstd.expand(1, 512, 768)
    normalized = normalized * weight.expand(1, 512, 768) + bias.expand(1, 512, 768)
    return residual, mean, normalized, rstd.clone()
~~~

## 问题 DSL 和 mask 对照

以下代码块保留 `@triton.jit` 的完整 kernel 签名和函数体。master 的失败版和通过版使用复现设置表中的同一组 launch 参数。

### 原始用例 dump

`triton_per_fused_add_native_layer_norm_3` 对 `tmp2 = lhs + rhs` 先求均值，再对 `tmp8 = tmp2 - tmp7` 的平方求方差。
两个 `tl.sum` 的输入在进入归约前都直接广播。读写仍使用 `x0_mask`。

~~~python
@triton.jit
def triton_per_fused_add_native_layer_norm_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr2, out_ptr3, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 768
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp18 = tl.load(in_ptr2 + (r1), None)
        tmp20 = tl.load(in_ptr3 + (r1), None)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.broadcast_to(tmp2, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp5 = tl.sum(tmp3, 1).reshape(X0BLOCK_SUB, 1)
        tmp6 = tl.full([1, 1], 768.0, tl.float32)
        tmp7 = (tmp5 / tmp6)
        tmp8 = tmp2 - tmp7
        tmp9 = tmp8 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp12 = tl.sum(tmp10, 1).reshape(X0BLOCK_SUB, 1)
        tmp13 = (tmp12 / tmp6)
        tmp14 = tl.full([1, 1], 1e-12, tl.float32)
        tmp15 = tmp13 + tmp14
        tmp16 = libdevice.rsqrt(tmp15)
        tmp17 = tmp8 * tmp16
        tmp19 = tmp17 * tmp18
        tmp21 = tmp19 + tmp20
        tl.store(out_ptr0 + (r1 + 768*x0), tmp2, x0_mask)
        tl.store(in_out_ptr0 + (x0), tmp7, x0_mask)
        tl.store(out_ptr2 + (r1 + 768*x0), tmp21, x0_mask)
        tl.store(out_ptr3 + (x0), tmp16, x0_mask)
~~~

### master 重编译后在 A5 复现的 DSL

`baseline/output_code_0.py` 中的 `triton_per_fused_add_div_expand_mul_pow_rsqrt_s_0` 使用乘倒数实现除以 768。
下面的 TTIR、TTAdapter、LLVM IR、反汇编和错地址校验均以这一份 kernel 为基线。

~~~python
@triton.jit
def triton_per_fused_add_div_expand_mul_pow_rsqrt_s_0(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 768
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp18 = tl.load(in_ptr2 + (r1), None)
        tmp20 = tl.load(in_ptr3 + (r1), None)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.broadcast_to(tmp2, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp5 = tl.sum(tmp3, 1).reshape(X0BLOCK_SUB, 1)
        tmp6 = tl.full([1, 1], 0.0013020833333333333, tl.float32)
        tmp7 = tmp5 * tmp6
        tmp8 = tmp2 - tmp7
        tmp9 = tmp8 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp12 = tl.sum(tmp10, 1).reshape(X0BLOCK_SUB, 1)
        tmp13 = tmp12 * tmp6
        tmp14 = tl.full([1, 1], 1e-12, tl.float32)
        tmp15 = tmp13 + tmp14
        tmp16 = libdevice.rsqrt(tmp15)
        tmp17 = tmp8 * tmp16
        tmp19 = tmp17 * tmp18
        tmp21 = tmp19 + tmp20
        tl.store(out_ptr0 + (r1 + 768*x0), tmp2, x0_mask)
        tl.store(in_out_ptr0 + (x0), tmp7, x0_mask)
        tl.store(in_out_ptr1 + (x0), tmp16, x0_mask)
        tl.store(out_ptr1 + (r1 + 768*x0), tmp21, x0_mask)
~~~

原始 dump 和 master 失败版都使用 `tl.sum(..., 1)` 沿列归约。按本次固定配置，每个 Triton program 处理 16 行，
每行覆盖全部 768 列，共 `512 / 16 = 32` 个 program。对 `program_id = 31`，`x0` 是 `496–511`，上界是 512，因此最后一块的
`x0_mask` 也全为真。`r1_mask` 在 DSL 中已经是常量 `True`。这次对照里的 `tl.where(mask, value, 0)`
对所有归约元素都返回原值。

### master 保留两处归约 mask 后的 DSL（精度正常）

端到端对照让 `_reduction_value_masks()` 返回原 mask，再用相同的输入和分块执行 `torch.compile`。
`keep-masks/output_code_0.py` 中，`tmp5 = tl.where(..., tmp3, 0)` 筛选求均值的残差，
`tmp13 = tl.where(..., tmp11, 0)` 筛选求方差的中心化平方。四个输出均通过 eager 对照。

~~~python
@triton.jit
def triton_per_fused_add_div_expand_mul_pow_rsqrt_s_0(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 768
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp20 = tl.load(in_ptr2 + (r1), None)
        tmp22 = tl.load(in_ptr3 + (r1), None)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.broadcast_to(tmp2, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp5 = tl.where(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(x0_mask)) & tl.full([X0BLOCK_SUB], True, tl.int1)).reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp3, 0)
        tmp6 = tl.sum(tmp5, 1).reshape(X0BLOCK_SUB, 1)
        tmp7 = tl.full([1, 1], 0.0013020833333333333, tl.float32)
        tmp8 = tmp6 * tmp7
        tmp9 = tmp2 - tmp8
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp13 = tl.where(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(x0_mask)) & tl.full([X0BLOCK_SUB], True, tl.int1)).reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp11, 0)
        tmp14 = tl.sum(tmp13, 1).reshape(X0BLOCK_SUB, 1)
        tmp15 = tmp14 * tmp7
        tmp16 = tl.full([1, 1], 1e-12, tl.float32)
        tmp17 = tmp15 + tmp16
        tmp18 = libdevice.rsqrt(tmp17)
        tmp19 = tmp9 * tmp18
        tmp21 = tmp19 * tmp20
        tmp23 = tmp21 + tmp22
        tl.store(out_ptr0 + (r1 + 768*x0), tmp2, x0_mask)
        tl.store(in_out_ptr0 + (x0), tmp8, x0_mask)
        tl.store(in_out_ptr1 + (x0), tmp18, x0_mask)
        tl.store(out_ptr1 + (r1 + 768*x0), tmp23, x0_mask)
~~~

### 固定配置下的三种 mask 恢复

重放直接替换基线 DSL 的两处语句。仅恢复均值时应用第一处替换，仅恢复方差时应用第二处替换，同时恢复时应用两处替换。
四个版本沿用同一组原始输入和相同的 launch 配置。原样重放的四个输出与 `torch.compile` 基线一致。

~~~diff
-        tmp5 = tl.sum(tmp3, 1).reshape(X0BLOCK_SUB, 1)
+        tmp3_masked = tl.where(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(x0_mask)) & tl.full([X0BLOCK_SUB], True, tl.int1)).reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp3, 0)
+        tmp5 = tl.sum(tmp3_masked, 1).reshape(X0BLOCK_SUB, 1)
-        tmp12 = tl.sum(tmp10, 1).reshape(X0BLOCK_SUB, 1)
+        tmp10_masked = tl.where(tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(x0_mask)) & tl.full([X0BLOCK_SUB], True, tl.int1)).reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp10, 0)
+        tmp12 = tl.sum(tmp10_masked, 1).reshape(X0BLOCK_SUB, 1)
~~~

| 版本 | 残差 max abs | 均值 max abs | 归一化输出 max abs | `rstd` max abs |
| --- | ---: | ---: | ---: | ---: |
| 两处 mask 均消减 | 0 | `1.67638e-8` | `4.8469057` | `0.040051997` |
| 仅恢复均值 mask | 0 | `1.67638e-8` | `9.53674e-7` | `1.19209e-7` |
| 仅恢复方差 mask | 0 | `1.67638e-8` | `9.53674e-7` | `1.19209e-7` |
| 同时恢复两处 mask | 0 | `1.67638e-8` | `9.53674e-7` | `1.19209e-7` |

基线归一化输出有 `392985 / 393216` 个元素超差，`rstd` 有 `512 / 512` 行超差。另一个端到端对照只让
`_reduction_value_masks()` 返回原 mask，`torch.compile` 重新生成的两处 `tl.where` 使用 `tmp5` 和 `tmp13`
接收 mask 后的归约输入，该版本四个输出均 PASS。对应日志位于用例证据目录 `<case-dir>/evidence-e22e270852`
中的 `baseline/run.log`、`keep-masks/run.log` 和 `fixed-mask-replay.log`。

归档脚本的 seed 0 合成输入也在同一 A5 环境复现。基线的归一化输出最大绝对误差为 `5.0555433`，
`rstd` 为 `0.032164216`。恢复任一处或同时恢复两处 mask 后，四个输出均 PASS，归一化输出的最大绝对误差为
`7.1525574e-7`。按 `0x9840` 取数重建的归一化输出与基线逐位一致。

## Bisheng 生码的证据

### 1. TTIR 和 TTAdapter 都沿正确的轴归约

TTIR 是 Triton 的中间表示，TTAdapter 是传给 CANN 的 MLIR。失败版 TTIR 的 `%tmp2` 是 `tensor<16x768xf32>`。
第一处 `tt.reduce` 按 `axis = 1` 对 `%tmp2` 求和，
随后 `arith.subf %tmp2, %tmp8` 仍使用同一个残差值。第二处 `tt.reduce` 按相同的轴归约中心化值的平方，
归一化亦使用这一份中心化值。

~~~mlir
      %tmp2 = arith.addf %tmp0_21, %tmp1_23 : tensor<16x768xf32> loc(#loc87)
      %tmp5 = "tt.reduce"(%tmp2) <{axis = 1 : i32}> ({
~~~

~~~mlir
      %tmp8_27 = arith.subf %tmp2, %tmp8 : tensor<16x768xf32> loc(#loc91)
      %tmp9 = arith.mulf %tmp8_27, %tmp8_27 : tensor<16x768xf32> loc(#loc92)
      %tmp12 = "tt.reduce"(%tmp9) <{axis = 1 : i32}> ({
~~~

传给 CANN 的 TTAdapter 仍保持相同的数据依赖。`%22` 是残差，`%reduced` 对残差按行求和，
`%27` 是残差减均值，`%reduced_12` 归约 `%27` 的平方，`%32` 使用 `%27` 做归一化。以下为原文件的非连续摘录。

~~~mlir
      %22 = arith.addf %18, %19 : tensor<16x768xf32>
      %reduced = linalg.reduce ins(%22 : tensor<16x768xf32>) outs(%24 : tensor<16xf32>) dimensions = [1]
      %27 = arith.subf %22, %broadcasted : tensor<16x768xf32>
      %28 = arith.mulf %27, %27 : tensor<16x768xf32>
      %reduced_12 = linalg.reduce ins(%28 : tensor<16x768xf32>) outs(%24 : tensor<16xf32>) dimensions = [1]
      %32 = arith.mulf %27, %broadcasted_15 : tensor<16x768xf32>
~~~

### 2. CANN 向量函数的划分随 mask 变化

`8_outline-vector-function.mlir` 记录 CANN 将一组向量操作组织成独立函数后的形态。对照仅恢复均值 mask 的版本即可看到差别。

| 版本 | `outlined_vf_2` | 后续路径 |
| --- | --- | --- |
| 两处 mask 均消减 | 在同一函数里写残差、按行求均值、重读残差做中心化，并对中心化值的平方求和 | 随后计算 `rstd` 并完成归一化 |
| 仅恢复均值 mask | 计算并写出残差 | 拷贝均值归约的输入后进入 `outlined_vf_3`，计算均值、中心化和中心化值的平方和 |

失败版 `outlined_vf_2` 的第一段循环返回包含写入残差的 `%0#1`，第二段循环从
`tensor.extract_slice %0#1[%arg13, %arg16] [1, 64] [1, 1]` 读出残差，以 `arith.subf %9, %10` 减去均值。
对照版的 LLVM IR 上，调用顺序为 `outlined_vf_2 → copy_ubuf_to_ubuf_1d_float → outlined_vf_3`。
这个对照把下游路径的变化定位到后端融合形态。

### 3. LLVM IR 指定了正确的残差地址

失败版 `kernel.ll` 中，调用方把 UB 地址 `104512`（`0x19840`）传给 `outlined_vf_2` 的第二个参数 `%1`。
在函数内，首个向量的残差写入和中心化读回都用 `%1` 加上 `row * 768` 个 FP32 元素。
读回后的 `%109` 作为减法的左操作数。以下为 `kernel.ll` 的非连续摘录。

~~~llvm
  call ptc_simdvf void @triton_per_fused_add_div_expand_mul_pow_rsqrt_s_0_outlined_vf_2(ptr addrspace(6) inttoptr (i64 104448 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 104512 to ptr addrspace(6)), ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 49152 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 153664 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 153728 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 153792 to ptr addrspace(6)))
~~~

~~~llvm
  %25 = mul i64 %16, 768
  %27 = getelementptr float, ptr addrspace(6) %1, i64 %25
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %24, ptr addrspace(6) %27, i32 0, i32 2, i32 0, <256 x i1> %26)
~~~

~~~llvm
  %107 = mul i64 %104, 768
  %108 = getelementptr float, ptr addrspace(6) %1, i64 %107
  %109 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %108, i32 0, i32 0, i32 0)
  %110 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %111 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %109, <64 x float> %106, <256 x i1> %110)
~~~

### 4. 最终机器指令丢了读回基址的高位

以下指令来自失败版 `.npubin` 经 `llvm-objdump -d` 得到的
`outlined_vf_2.vector.thread`，省略了机器码列及无关指令。

~~~text
7c0: SMOVI     S66, #38976
7c4: SMOVK     S66, #1, #1
7c8: SMUL.b32  S77, S67, S68
7d4: SSHLI.b32 S75, S77, #2
7e4: SADD.b32  S78, S75, S66
7ec: VSTI      V0, [S78], #0, #2, P1, #0

870: SSHLI.b32 S66, S67, #2
880: SMOVI     S66, #38976
8c0: SMOVI     S69, #3072
8ec: SMUL.b32  S78, S67, S69
8f4: SADD.b32  S77, S78, S66
8f8: VLDI      V1, [S77], #0, #0, #0
900: VSUB.f32  V1, V1, V0, P1
~~~

- 写残差时，`0x7c0` 的 `SMOVI` 写入 `0x9840`，`0x7c4` 的 `SMOVK` 将高半字写为 1。
  因此 `0x7ec` 的 `VSTI` 使用 `0x19840 + row * 3072`。
- `0x870` 后 `S66` 已用于其他计算。`0x880` 重建基址时只有低半字，直到 `0x8f8` 的 `VLDI` 都缺少对应的
  `SMOVK`。减法的左操作数因此来自 `0x9840 + row * 3072`，地址少了 `0x10000` 字节。
- 该 load 读取一个由 64 个 FP32 元素组成的向量。后续读残差的指令使用单独构造的基址，例如
  `0x908` 使用的 `S64` 已由 `SMOVI #40512` 和 `SMOVK #1, #1` 构造为 `0x19e40 = 0x19840 + 384 * 4`。

仅恢复均值 mask 的通过版，残差缓冲区位于 `0x25800`。`outlined_vf_2` 写残差和 `outlined_vf_3`
读回首个向量都显式构造了高位。以下是通过版的对应指令。

~~~text
8e8: SMOVI     S66, #22528
904: SMOVK     S66, #2, #1
924: SMOV.b32  S74, S66
93c: VSTI      V1, [S74], #8, #2, P1, #1

9e4: SMOVI     S67, #22528
a0c: SMOVK     S67, #2, #1
a58: SADD.b32  S77, S78, S67
a5c: VLDI      V1, [S77], #0, #0, #0
~~~

### 5. 用实际错地址重新取数，精确复现坏输出

原始 `weight=1`、`bias=0`，可用 `normalized / rstd` 反推出参与计算的中心化值。与
`residual - mean` 比较，超过 `1e-5` 的偏差涉及全部 512 行、共 32734 个元素，列索引全部落在 `0–63`。
从第 64 列起，用板上原有的 `rstd` 乘正确的中心化值，已经可以逐元素重建板上的归一化输出。

失败版 LLVM IR 的两次 `load_gm_to_ubuf_1d_float` 把 `lhs`、`rhs` 的 16 行 tile 分别放到 UB `0x0000`
和 `0xc000`。每个输入 tile 占 `16 * 768 * 4 = 49152` 字节，因此可以将这两个 tile 拼起来模拟对应的 UB 地址范围。
块内第 0 行的错误地址 `0x9840` 换算成 9744 个 FP32 元素，落在 `lhs[12, 528]`。
块内第 4 行加上 `4 * 3072` 后跨过 `0xc000`，落在 `rhs[0, 528]`。

~~~python
# lhs, rhs 来自同一份捕获输入，其他四个变量来自失败版 torch.compile 的输出。
ub_inputs = torch.cat((lhs.reshape(-1, 16 * 768), rhs.reshape(-1, 16 * 768)), dim=1)
offsets = 0x9840 // 4 + torch.arange(16)[:, None] * 768 + torch.arange(64)
wrong_prefix = ub_inputs[:, offsets].reshape_as(residual[..., :64])
centered = residual - mean
centered[..., :64] = wrong_prefix - mean
predicted_normalized = centered * rstd
predicted_rstd = (centered.double().square().mean(-1, keepdim=True) + 1e-12).rsqrt()
assert torch.equal(predicted_normalized, normalized)
print((predicted_rstd - rstd).abs().max().item())
~~~

| 校验 | 实测结果 |
| --- | --- |
| 用错地址的前 64 列重建整张归一化输出，使用板上 `rstd` | `torch.equal=True`，前 64 列最大绝对误差为 0 |
| 用正确残差的前 64 列重建，使用同一个板上 `rstd` | 与坏输出的最大绝对误差为 `4.8066287` |
| 从重建的中心化值重新计算 `rstd` | 与坏输出的最大绝对误差为 `1.5311233e-7` |

错地址的值先进入 `residual - mean`，一支参与平方和并改变每行的 `rstd`，另一支直接参与归一化。
`rstd` 是整行共享的比例，因此中心化只读错前 64 列时，后续列的最终输出也会偏离 eager。
对应记录见证据目录里的 `cann-trace/first-divergence.log` 和 `cann-trace/ub-address-check.log`。

### 原始产物位置

以下路径均相对于用例证据目录 `<case-dir>/evidence-e22e270852`。

| 证据 | 文件和定位方式 |
| --- | --- |
| 归约轴和中心化的数据依赖 | `baseline/triton_per_fused_add_div_expand_mul_pow_rsqrt_s_0.ttir` 第 68–89 行及同名 `.ttadapter` 第 58–85 行 |
| 向量函数划分 | `cann-trace/cann_unmasked` 和 `cann-trace/cann_mean_mask` 下的 `passes/builtin_module_no-symbol-name/8_outline-vector-function.mlir`，对比 `outlined_vf_2` 及其调用点 |
| 残差基址和读写偏移 | `cann-trace/cann_unmasked/temps/kernel.ll` 第 89–92、186–193、500 行 |
| 地址构造指令 | `cann-trace/cann_unmasked/temps/kernel.disasm` 的 `0x7c0–0x7ec`、`0x880–0x900`，对照 `cann-trace/cann_mean_mask/temps/kernel.disasm` 的 `0x8e8–0x93c`、`0x9e4–0xa5c` |

## Welford SIMD 的完整 DSL 对照

用同一份 FP32 输入，将原始用例的 LayerNorm 计算换成
`aten.native_layer_norm.default(residual, [768], weight, bias, 1e-12)`。编译时设置
`TORCHINDUCTOR_ENABLE_WELFORD=1`、`TORCHINDUCTOR_ASCEND_WELFORD_TWO_PASS=1` 和
`TORCHINDUCTOR_ENABLE_LAYERNORM_V4=1`。autotune 选中 `SIMD`。后续重放固定使用该分块，参数为
`compile_mode=simd`、`X0BLOCK=X0BLOCK_SUB=16`、`R1BLOCK_SUB=768`、`num_warps=1`、`num_stages=2`、`multibuffer=False`。

### Welford SIMD 失败版

`tmp4_acc_sum` 对残差求和并计算均值，`tmp4_acc_m2` 对中心化值的平方求和。
两处归约输入都直接进入 `tl.sum`，读写继续使用 `x0_mask`。

~~~python
@triton.jit
def triton_per_fused_add_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr3, out_ptr4, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 768
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    base_r1= tl.arange(0, R1BLOCK_SUB)
    for x0_loop_offset in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel), X0BLOCK_SUB):
        x0 = x0_loop_offset + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        tmp4_acc_m2 = tl.zeros([X0BLOCK_SUB, 1], tl.float32)
        tmp4_acc_sum = tl.zeros([X0BLOCK_SUB, 1], tl.float32)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.reshape(tmp2, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp4_acc_sum += tl.sum(tmp3, axis=1, keep_dims=True)
        tmp5 = tmp4_acc_sum / 768.0
        tmp8 = tmp3 - tmp5
        tmp4_acc_m2 += tl.sum(tmp8 * tmp8, axis=1, keep_dims=True)
        tl.store(out_ptr0 + (r1 + 768*x0), tmp2, x0_mask)
        tmp6 = tmp4_acc_m2
        tmp7 = tl.full([X0BLOCK_SUB, 1], 768.0, tl.float32)
        tmp9 = tmp5.reshape([X0BLOCK_SUB, 1])
        tmp10 = tmp6.reshape([X0BLOCK_SUB, 1])
        tmp11 = tmp7.reshape([X0BLOCK_SUB, 1])
        r1 = base_r1[None,:]
        r1_mask = True
        tmp19 = tl.load(in_ptr2 + (r1), None)
        tmp21 = tl.load(in_ptr3 + (r1), None)
        tmp12 = tmp2 - tmp9
        tmp13 = tl.full([1, 1], 768.0, tl.float32)
        tmp14 = (tmp10 / tmp13)
        tmp15 = tl.full([1, 1], 1e-12, tl.float32)
        tmp16 = tmp14 + tmp15
        tmp17 = libdevice.rsqrt(tmp16)
        tmp18 = tmp12 * tmp17
        tmp20 = tmp18 * tmp19
        tmp22 = tmp20 + tmp21
        tl.store(out_ptr3 + (r1 + 768*x0), tmp22, x0_mask)
        tl.store(out_ptr4 + (x0), tmp17, x0_mask)
        tl.store(out_ptr1 + (x0), tmp9, x0_mask)
~~~

### Welford SIMD 恢复两处归约 mask 后的通过版

固定分块重放失败版，在两处 `tl.sum` 的输入上各补回一个 `tl.where(x0_mask, ..., 0.0)`。
原样重放的四个输出与失败版逐元素一致，补回 mask 后四个输出均通过 eager 对照。

~~~python
@triton.jit
def triton_per_fused_add_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr3, out_ptr4, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 768
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    base_r1= tl.arange(0, R1BLOCK_SUB)
    for x0_loop_offset in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel), X0BLOCK_SUB):
        x0 = x0_loop_offset + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        tmp4_acc_m2 = tl.zeros([X0BLOCK_SUB, 1], tl.float32)
        tmp4_acc_sum = tl.zeros([X0BLOCK_SUB, 1], tl.float32)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + 768*x0), x0_mask, other=0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.reshape(tmp2, [X0BLOCK_SUB, R1BLOCK_SUB])
        tmp4_acc_sum += tl.sum(tl.where(x0_mask, tmp3, 0.0), axis=1, keep_dims=True)
        tmp5 = tmp4_acc_sum / 768.0
        tmp8 = tmp3 - tmp5
        tmp4_acc_m2 += tl.sum(tl.where(x0_mask, tmp8 * tmp8, 0.0), axis=1, keep_dims=True)
        tl.store(out_ptr0 + (r1 + 768*x0), tmp2, x0_mask)
        tmp6 = tmp4_acc_m2
        tmp7 = tl.full([X0BLOCK_SUB, 1], 768.0, tl.float32)
        tmp9 = tmp5.reshape([X0BLOCK_SUB, 1])
        tmp10 = tmp6.reshape([X0BLOCK_SUB, 1])
        tmp11 = tmp7.reshape([X0BLOCK_SUB, 1])
        r1 = base_r1[None,:]
        r1_mask = True
        tmp19 = tl.load(in_ptr2 + (r1), None)
        tmp21 = tl.load(in_ptr3 + (r1), None)
        tmp12 = tmp2 - tmp9
        tmp13 = tl.full([1, 1], 768.0, tl.float32)
        tmp14 = (tmp10 / tmp13)
        tmp15 = tl.full([1, 1], 1e-12, tl.float32)
        tmp16 = tmp14 + tmp15
        tmp17 = libdevice.rsqrt(tmp16)
        tmp18 = tmp12 * tmp17
        tmp20 = tmp18 * tmp19
        tmp22 = tmp20 + tmp21
        tl.store(out_ptr3 + (r1 + 768*x0), tmp22, x0_mask)
        tl.store(out_ptr4 + (x0), tmp17, x0_mask)
        tl.store(out_ptr1 + (x0), tmp9, x0_mask)
~~~

| Welford SIMD 重放 | 残差 max abs | 均值 max abs | 归一化输出 max abs | `rstd` max abs |
| --- | ---: | ---: | ---: | ---: |
| 两处归约输入均无 mask | 0 | `1.4901161e-8` | `4.475325` | `0.039008915` |
| 仅恢复均值 mask | 0 | `1.4901161e-8` | `7.1525574e-7` | `1.1920929e-7` |
| 仅恢复方差 mask | 0 | `1.4901161e-8` | `7.1525574e-7` | `1.1920929e-7` |
| 同时恢复两处 mask | 0 | `1.4901161e-8` | `7.1525574e-7` | `1.1920929e-7` |

失败版的 Bisheng 反汇编也显示首个残差向量回读时丢失了 UB 基址高位。`0x780` 的
`SMOVI S66, #32832` 和 `0x784` 的 `SMOVK S66, #1, #1` 为 `0x7ac` 的残差写入构造了基址
`0x18040`。`0x830` 改写了 `S66`，`0x840` 只将低半字 `0x8040` 写回，导致 `0x8b8`
从 `0x8040 + row * 3072` 读取每行首个 FP32 向量。用该地址重建的归一化输出和板上输出逐位一致，
重算的 `rstd` 和板上输出的最大绝对误差为 `1.3354733e-7`。

Welford 原始产物位于 `<case-dir>/welford-check`，包括 `native/output_code_0.py`、`native/kernel.disasm`、
`mask-replay/both_masks/output_code.py`、`replay_welford_masks.log` 和 `welford-ub-reconstruction.log`。

## 修复位置和验证范围

责任边界定位在 Bisheng 从 LLVM IR 生成 NPU 指令的阶段。后端修复应保证重建首个残差向量的地址时保留完整 UB 基址。
验收时可使用两处 mask 均消减的原始基线，对照 `VSTI` 和 `VLDI` 的基址，并复跑四个输出的 eager 比较。

恢复任一处归约 mask 是在 A5 上验证通过的 Inductor 侧规避方式。端到端 `torch.compile` 也已验证两处均恢复的版本。
当前证据覆盖上述固定分块、输入和 CANN 版本，Bisheng 内部引入异常的具体 pass 及修复版本待确认。
