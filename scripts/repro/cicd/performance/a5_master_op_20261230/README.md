# A5 整网单项验证

使用 2.13 日包 20261230.1，`torch_npu/version.py` 中的 `git_version` 必须是
`37d3207454de6cdbee0c04315e499725f7163b0d`。基线和各实验组各用一份独立的 Python 包和缓存。
[分支](https://gitcode.com/luqichao/pytorch_new/tree/perf/inductor-cicd-op-master)
包含所需提交。脚本通过 Git 逐个提取差异，运行时无需切换工作分支或改动公共安装。

## 分组

| 编号 | make_variant.py 参数 | 相对 master 的改动 |
| --- | --- | --- |
| G0 / E0 / C0 | base | 原始日包 |
| GF | gf | 二维取行与特征累加融合 |
| GD | gd | 仅入度累加，移除二维分支 |
| GR | gr | 仅索引前复用，含 mm 和 addmm |
| GFD | gfd | 特征与入度融合 |
| GALL | gall | GFD 叠加复用 |
| EB | eb | 仅损失反向 |
| EF | ef | 仅损失前向，移除反向规则 |
| EBF | ebf | 损失前反向，保留非目标形状原生路径 |
| CO | co | 在线 Softmax 匹配及 lowering |
| CW | cw | CO 叠加动态归约分块下限 |

`GD`、`EF` 保留对应提交依赖的公共判断，只排除另一条规则。
表中列出实验设计。已核验数据见 `artifacts/cicd/performance/a5-master-op-20261230/`。

## 整网采样

在已加载 CANN 和 TorchBench 依赖的专用容器工作目录执行。确认设备空闲、健康和编号映射，
选定一张物理卡后设置 `ASCEND_RT_VISIBLE_DEVICES`，进程内使用逻辑卡 0。
`SRC` 指向含实验分支的 pytorch_new 仓库，`RUNNER` 是基线提交的 `benchmarks/torchbench` 目录，
`BENCHMARK` 是模型仓 `21f5b0685473`，`RUNTIME` 是用 `pip install --no-deps --target` 安装的原始包目录。
`TOOLS` 指向本目录，`OUT` 是仓库外的实验根目录。各目录变量均用绝对路径。
保持同一套数据集和 `TORCHBENCH_DATA_PATH`。下例按组在独立子进程运行。

```bash
function measure_a5_variant() (
    set -eo pipefail
    label=$1
    variant=$2
    model=$3
    case "$model" in
        ElectraForCausalLM) entry=huggingface.py; mode=training ;;
        basic_gnn_sage|cm3leon_generate) entry=torchbench.py; mode=inference ;;
        *) exit 1 ;;
    esac
    test -n "${ASCEND_RT_VISIBLE_DEVICES:?}"
    mkdir "$OUT/$label"
    cd "$OUT/$label"
    python "$TOOLS/make_variant.py" "$SRC" "$RUNTIME" "$PWD/package" "$variant"
    cp "$RUNNER"/*.* .
    mkdir tmp inductor triton debug
    export TMPDIR="$PWD/tmp" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton"
    export PYTHONPATH="$PWD:$PWD/package:$RUNTIME:$BENCHMARK:${PYTHONPATH:-}"
    export TORCH_COMPILE_DEBUG=1 TORCH_COMPILE_DEBUG_DIR="$PWD/debug" TORCHINDUCTOR_NPU_BACKEND=default
    export TORCHINDUCTOR_COMPILE_THREADS=6 TORCHNPU_PRECOMPILE_THREADS=3
    unset NPU_INDUCTOR_FALLBACK_LIST
    mspti="$ASCEND_HOME_PATH/tools/mspti/lib64/libmspti.so"
    test -r "$mspti"
    env INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1 LD_PRELOAD="$mspti${LD_PRELOAD:+:$LD_PRELOAD}" \
        python "$entry" --performance --cold-start-latency --repeat 30 --iterations 2 "--$mode" \
        --float32 --backend inductor --npu-backend triton --disable-aclgraph --only "$model" \
        --dump-compile-time --enable-profiler --output 22.csv 2>&1 | tee "$model.log"
    python extract_log.py --log_file "$model.log"
)

measure_a5_variant G0 base basic_gnn_sage
measure_a5_variant GF gf basic_gnn_sage
measure_a5_variant GFD gfd basic_gnn_sage
measure_a5_variant E0 base ElectraForCausalLM
measure_a5_variant EB eb ElectraForCausalLM
measure_a5_variant C0 base cm3leon_generate
```

## 统计和精度

`summary.py` 复用同级 `a5_device_op_20261229/a5_op_groups.py` 的 `steps`。
按时间戳补全内核名，先验证每步时长和 Computing，再验证内核顺序。
`cm3_layers.py` 要求保留 runner 生成的 `snapshot`、`debug` 和 `profile`。
它用缓存哈希匹配真正选中的分块，用函数体确认是否生成在线归约。

```bash
python "$TOOLS/summary.py" G0="$OUT/G0/profile/basic_gnn_sage" GF="$OUT/GF/profile/basic_gnn_sage" \
    GFD="$OUT/GFD/profile/basic_gnn_sage" E0="$OUT/E0/profile/ElectraForCausalLM" \
    EB="$OUT/EB/profile/ElectraForCausalLM" C0="$OUT/C0/profile/cm3leon_generate"
python "$TOOLS/cm3_layers.py" C0="$OUT/C0/profile/cm3leon_generate"
```

`device.csv` 取报告使用的组别和中位数。GraphSAGE 统一对照 G0 的 Eager，
Electra 的 E0 仅用于损失区间，CM3 额外报告按位置求中位数后累加的结果。

独立脚本在单独的空目录运行。沿用相应组的包、runner 和模型仓搜索路径，并使用新的编译缓存。
每个精度脚本生成自己的 `precision.csv`，这些脚本的存在不代表已完成校验。

- `standalone.py` 使用 EBF 和同样的 MSPTI、自动调优配置，生成 `standalone.csv`。
  三条路径依次为原生算子、应用分解条件的编译版本、显式展开的编译版本。
- `check_gnn.py` 对比 3 组图输入，每组重复 3 次，核对所有节点和列。
- `check_loss.py` 检查真实词表大小下损失、logits 及两份梯度，分别传入零和非零的第二路梯度。
- `check_cm3.py` 覆盖 25 至 1560 的全部长度，核对 Softmax 输出及生成代码。
