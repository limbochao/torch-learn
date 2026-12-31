# Ascend950 上的 int32 前缀和复现

用一个 Triton kernel 复现 `cumprod_backward` 中累计零元素个数的步骤。
只需要 PyTorch、torch_npu、Triton-Ascend 和对应的 CANN 环境，不依赖测试仓、Inductor 或自动调优。
[问题定界、历史版本和验收条件](../../../docs/issue-logs/codegen/cumprod-backward-a5-cumsum-alignment.md)

## 在 A5 上复现

原始验证组合是 Python 3.11.15、PyTorch `2.13.0+cpu`、torch_npu `2.13.0.dev20261230`、
Triton-Ascend `3.6.0+dev20261230182053` 和 CANN `9.3.0-beta.1`。设备是 Ascend950PR_9579。
加载 CANN 和 Python 环境后，在本目录运行。先用 `npu-smi info` 核对空闲物理卡，
将示例中的 5 替换为获准使用的卡号。脚本使用映射后的逻辑卡 0。

```bash
export ASCEND_RT_VISIBLE_DEVICES=5
export TRITON_CACHE_DIR="$(mktemp -d)"
python -u repro.py
```

默认命令在问题版本上于 `torch.npu.synchronize()` 报 `507035`，设备详细错误为
`errcode:(340) The address for VEC to access UB is not aligned`。报错后另起进程运行精度用例。

```bash
python -u repro.py --rows 2
```

输入为连续 FP32 张量 `[4,8,64]`，初值全为 1，`a[:,4,:]` 置零。每个程序处理 2 行及
`width` 列，内部按 `[rows,8,width]` 分块，沿中间维对 `(a == 0).int()` 求前缀和。
CPU 参考值为 `[0,0,0,0,1,1,1,1]`。脚本展示首个切片并精确比较全部 2048 个 int32 元素。
`--no-scan` 仅检查零标记，参考值改为 `[0,0,0,0,1,0,0,0]`。

### 一次运行六组

```bash
bash run_cases.sh
```

每项启动独立 Python 进程。即使第一项触发设备错误，脚本仍会执行后续各项。
所有进程都成功时退出码为 0，任一失败则为 1。切换构建或修改编译器后请使用新的缓存目录。

| `python repro.py` 后的参数 | 问题版本实测 | 修复后要求 |
| --- | --- | --- |
| 不加参数 | UB 地址未对齐 | PASS |
| `--rows 2` | 能完成计算，CPU 对比失败 | PASS |
| `--no-scan` | PASS | PASS |
| `--width 8` | PASS | PASS |
| `--no-flatten` | PASS | PASS |
| `--rows 2 --no-flatten` | PASS | PASS |

## 只运行 BiShengIR 编译器

`replay_ir.sh` 接受一份 TTAdapter IR，即 Triton 传给 BiShengIR 的编译输入。
它不启动设备 kernel，可在具备相同编译工具链的环境中使用。输入有两种获取方式。

- 使用交接包中的 `evidence/count_zeros.ttadapter` 或 `evidence/count_zeros_rows2.ttadapter`。
- 在 A5 上使用全新的 `TRITON_CACHE_DIR` 单独执行一次所需的 `python repro.py` 命令。
  即使运行期报错，编译成功的输入仍保留在缓存里。不要在同一个缓存里混选多种分块。

在本目录执行以下命令。使用交接包时直接将 `input` 设为对应文件路径。

```bash
input=$(find "$TRITON_CACHE_DIR" -name count_zeros.ttadapter -print -quit)
bash replay_ir.sh "$input" replay-out
```

第二个参数应指向尚不存在的目录。脚本默认读取当前 Python 环境的 `triton/backends/ascend`。
也可在环境变量 `ASCEND_BACKEND` 中指定该目录，使用其中的 `bishengir/bin/bishengir-compile`
和 `lib/libdevice.10.bc`。同时需要加载 CANN 以便调用 `bisheng` 等工具。

- `default/compile.log` 和 `no-flatten/compile.log` 包含 `EnableStrideAlign` 前后的 IR。
- 两个子目录的 `temps/kernel.ll` 中，搜索 `call void @cumsum_` 查看实际传入模板的形状和步长。
  例如 `8,4,4,1` 表示形状 `[8,4]`，步长 `[4,1]`，单位为 int32 元素。
- 问题版本在两种配置下都会生成 `kernel.o`。离线编译只验证布局，运行正确性以设备逐元素比对为准。
