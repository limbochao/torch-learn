---
title: A5 上单行 Welford 的 BiShengIR 编译崩溃
---

# A5 上单行 Welford 的 BiShengIR 编译崩溃

对 FP16 LayerNorm 生成的同一份中间表示直接运行 `bishengir-compile`，
在 4226 和 5036 列上均能复现 **SIGSEGV**。仅传入 `--enable-flatten=False`，
两份输入都能生成目标文件。8192 列对照在两种设置下均能完成编译。

这个实验将故障定位到 BiShengIR 编译进程。Inductor 在[整行预加载候选][preload]上保留二维布局，
规避已复现的编译崩溃。底层具体出错的 pass 仍待定位。

## 触发场景

2026-12-16 在 Ascend950PR_9579 上测试，使用 `pta_213_case` 环境，Python 3.11.15、
PyTorch 2.13.0+cpu、torch_npu 2.13.0.dev20261129、Triton 3.6.0，CANN 路径为
`/usr/local/Ascend/cann-9.2.0`。容器里映射了 28 个计算核心和 56 个向量核心。

选择 `X0BLOCK_SUB=1` 和 `R1BLOCK_SUB=N`，即每次处理一整行，参数向量在行循环外读取。
`flatten` 是编译器的维度展平选项，关闭时为这个候选保留长度为 1 的行维。
`multibuffer` 控制自动多缓冲。这两项分开扫描，便于判断是否只在某种缓冲方式下出错。

以 4226 列为例，输入 IR 的两次参数拷贝都在 `scf.for` 前，行号决定循环中输入的起点。
下面按原文件顺序摘录关键行，行间有省略。

```mlir
    memref.copy %reinterpret_cast, %alloc : memref<1x4226xf16, strided<[4226, 1]>> to memref<1x4226xf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<1x4226xf16, strided<[4226, 1]>> to memref<1x4226xf16>
    scf.for %arg15 = %7 to %9 step %c1_i32  : i32 {
      %10 = arith.muli %arg15, %c4226_i32 : i32
      %reduced = linalg.reduce ins(%13 : tensor<1x4226xf32>) outs(%15 : tensor<1xf32>) dimensions = [1]
      %reduced_6 = linalg.reduce ins(%19 : tensor<1x4226xf32>) outs(%15 : tensor<1xf32>) dimensions = [1]
```

两次 `linalg.reduce` 都沿长度 4226 的维度归约，分别计算总和与离均差平方和。
参数访问覆盖列 0 至 4225。行循环以实际行数为上界，最后一个程序只处理其范围内的行。
这三个输入均由实测成功的 kernel 导出，保留原始 stride、类型和归约维度。

## 独立编译对照

每份输入各编译四次。表内数字是 shell 退出状态，139 对应信号 11，0 表示成功且有非空目标文件。
“默认”表示省略 `--enable-flatten`，没有假定它等价于显式传入 True。

| 输入 | 默认，多缓冲 False | 默认，多缓冲 True | 关闭展平，多缓冲 False | 关闭展平，多缓冲 True |
| --- | ---: | ---: | ---: | ---: |
| 199 × 4226 | 139 | 139 | 0 | 0 |
| 374 × 5036 | 139 | 139 | 0 | 0 |
| 4854 × 8192 | 0 | 0 | 0 | 0 |

崩溃日志包含 `PLEASE submit a bug report`，回溯首帧位于 `bishengir-compile+0x81660b5`。
单独调整多缓冲未消除崩溃。三个形状不足以推出所有非对齐宽度都会崩溃，
也不能由该开关的相关性断言具体变换内部的错误位置。

## 复现

在 A5 容器的任务目录 `/home/l30023782/PTA_210/w95_1216_qc` 下，
`replay/` 保留三份输入、日志和目标文件，`replay.log` 保存退出状态。
独立复现包 `bishengir-repro.tar.gz` 只含输入、校验清单、说明和脚本。
在新的工作目录解压后运行 `bash bishengir-repro/reproduce.sh`，脚本先核对输入 SHA-256，
再将 12 次的退出状态和是否生成非空目标文件写入 `results-*/results.tsv`。
已在上面的容器环境复验，结果与表中一致。
输入分别来自 `focus1` 的两个非对齐用例和 `focus2` 的 4854 行对照。
也可按[验收说明][study]开启 `WELFORD_COLLECT_TTADAPTER=1` 后，
选取 `debug_trace` 中已确认含循环外两次拷贝和 `1×N` 归约的文件。

| 列数 | 固定输入的 SHA-256 |
| ---: | --- |
| 4226 | `e903d7f02a0d91b697cdc5f6ec41c4226c85b6c9f97b38ad7b76a6df56c01f15` |
| 5036 | `f8fca5e7f7bfece9e038256584de9d36de1ea039559d9f0d7c2d2add1407dcaf` |
| 8192 | `bc1a943a9cd0944482cf46627dc8564a748841c9b98cdc1b23eeb9a1a3f95ae6` |

激活上述环境后，以第一份输入为例执行以下命令。输出写到新目录，保留现有证据。

```bash
tc="$CONDA_PREFIX/lib/python3.11/site-packages/triton/backends/ascend"
input=replay/layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226.ttadapter.mlir
work=$(mktemp -d "$PWD/compile-XXXXXX")
sha256sum "$input"
ulimit -c 0
for mb in False True; do
    for flat in default False; do
        extra=()
        if [[ $flat == False ]]; then extra=(--enable-flatten=False); fi
        out="$work/kernel_${flat}_${mb}"
        rc=0
        "$tc/bishengir/bin/bishengir-compile" "$input" \
            --target=Ascend950 --enable-auto-multi-buffer="$mb" --enable-auto-bind-sub-block=True \
            --enable-optimized-metaop=True --custom-aic-number=28 --custom-aiv-number=56 --disable-ffts \
            --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-auto-blockify-loop "${extra[@]}" \
            --enable-hfusion-compile=true --enable-triton-kernel-compile=true \
            "--append-bisheng-options=-cce-link-aicore-ll-module $tc/lib/libdevice.10.bc" \
            --enable-vf-merge-level=1 -o "$out" > "$out.log" 2>&1 || rc=$?
        echo "$flat $mb rc=$rc"
    done
done
```

编译选项可在 [NPUCachingAutotuner 的选项传递][opts] 和该环境
`triton/backends/ascend/compiler.py` 的 `enable_flatten` 分支核对。
回归时应确保默认展平下三份输入都能编译，再验证实际输出精度及完整 forward 耗时。
只要默认配置仍崩溃，就不能据关闭展平后的成功结果判定底层问题已修复。

[study]: ../../notes/compiler/codegen/welford-a5-95.html
[preload]: ../../notes/compiler/codegen/welford-a5-preload.html
[opts]: https://gitcode.com/luqichao/pytorch_new/blob/efcbbd9a9b/torch_npu/_inductor/runtime/triton_heuristics.py#L1151
