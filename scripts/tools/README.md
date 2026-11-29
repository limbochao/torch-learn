# tools

本目录存放可被测试、复现和分析脚本复用的辅助工具。

TorchBench 配套软件安装使用 [torchbench_setup.py](../torchbench.md)，直接执行即可。

## torch_npu 分支日构建包

`download_torch_npu_daily.py` 通过公开的华为云 OBS 对象列表查询指定 torch_npu 分支的 PyTorch
日构建包。仅用于 Linux，默认选择包含当前 Python 版本的最新日构建。下载后自动解压，
按 `--python-version` 和 `--arch` 筛选 `torch_npu` wheel（默认使用当前 Python 版本和机器架构），
将唯一匹配的 `.whl` 文件直接保存到 `--output-dir`（默认当前目录），可用 `pip install` 安装；
压缩包、`torch` wheel、其他架构的 wheel、校验文件及调试符号不保留。
若包内没有匹配的 wheel 或存在多个匹配，则报错并清理临时文件。
输出目录中原有的其他文件不受影响。使用 `--resolve-only` 可以只查看下载地址：

```bash
python scripts/tools/download_torch_npu_daily.py master --python-version 3.11 --resolve-only
```

指定日期时，自动按构建号从大到小查找当天包含目标 Python 包的构建，无需填写 `.N`。
也可以精确指定构建号，或下载滚动更新的分支缓存：

```bash
python scripts/tools/download_torch_npu_daily.py v2.7.1 --build 20260804 --python-version 3.11
python scripts/tools/download_torch_npu_daily.py v2.7.1 --build 20260804.2 --python-version 3.11
python scripts/tools/download_torch_npu_daily.py v2.7.1 \
  --source cache --python-version 3.11 --arch x86_64
```

使用 `--list-branches` 查看分支，使用 `BRANCH --list-builds N` 查看最近 N 个日构建。

## Triton-Ascend 日构建 wheel

`download_triton_ascend_daily.py` 按 Python 版本、架构和日期下载 wheel，仅使用 Python 标准库。
需与同目录的 `download_torch_npu_daily.py` 一起保留，以复用公共对象信息和临时文件下载实现。
Python 版本和架构默认取当前环境，支持与 torch_npu 脚本相同的版本及架构别名。
下载目录默认为当前目录，可用 `--output-dir` 指定；使用临时文件下载，大小校验通过后才替换目标文件。

共用参数与 torch_npu 脚本保持一致：`--source` 默认 `daily`、`--build` 默认 `latest`，
并统一使用 `--python-version`、`--arch`、`--output-dir`、`--list-builds N`、`--resolve-only`
和隐藏的 `--timeout`。Triton 来源没有分支目录，因此不要求 `branch`，也不提供 `--list-branches`；
额外保留 `--source nightly` 和 `--wheel-url`，精确构建号使用来源实际的完整时间戳。

两种来源明确区分，不自动切换：

- `--source daily`（默认）：用户提供的 `ascend-triton-open` 桶，构建目录为 14 位时间戳。
  `--build YYYYMMDD` 优先探测下表中的时间窗口，再查 `22:59:59` 至 `22:00:00`，最后查
  当天其他时段；已检查的秒不重复探测。找到首个匹配包即停止，不保证是当天最后一次构建。
  `--build latest` 对北京时间最近 7 天依次执行这三个阶段，跳过未来时间。
  也支持完整时间戳，直接检查 wheel，无需遍历。
- `--source nightly`：华为云公开的 [nightly 索引](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/triton-ascend/)，
  按索引中的文件名选择日期；它与 OBS 时间戳构建是不同的发布来源，可能存在更新延迟。

从公开 nightly 索引自动选择最新包，或指定历史日期：

```bash
python scripts/tools/download_triton_ascend_daily.py --source nightly --resolve-only
python scripts/tools/download_triton_ascend_daily.py --source nightly \
  --build 20261103 --python-version 3.11 --arch aarch64 --output-dir /tmp/triton_wheels
python scripts/tools/download_triton_ascend_daily.py --source nightly --list-builds 5
```

按日期自动识别 OBS 时间戳，无需列目录权限：

```bash
python scripts/tools/download_triton_ascend_daily.py \
  --build 20261108 --python-version 3.11 --arch x86_64 --resolve-only
python scripts/tools/download_triton_ascend_daily.py --build 20261108 --list-builds 1
```

脚本内置的是构建批次的时间窗口，按用户提供的 2026-10-29 至 2026-11-09 共 28 条记录筛选。
同一批次在不同日期共享时间范围；窗口内从中心开始向前后逐秒扩展，每个候选仍由 OBS 的 `HEAD` 确认。

| 优先级 | 窗口中心 | 范围 | 覆盖历史记录数 |
| --- | --- | --- | --- |
| 1 | 22:04:01 | 22:03:01–22:05:01 | 7 |
| 2 | 22:33:37 | 22:32:37–22:34:37 | 3 |
| 3 | 18:21:03 | 18:20:03–18:22:03 | 11 |

三组窗口共覆盖 21 条记录，优先晚间批次，再查 18 点批次。其余 7 条零散记录未作为固定窗口，
由后续完整遍历覆盖。窗口配置保存在脚本的 `BUILD_TIME_WINDOWS` 常量中，无需额外缓存文件。

脚本以 16 个线程对公开的时间戳目录占位对象发起 `HEAD` 请求；`200` 表示发现目录，
`403/404` 表示该候选不可读，继续尝试。网络异常及 HTTP 429/5xx 最多尝试 3 次，
持续失败或其他 HTTP 错误会终止查询，不会当成缺包。
各线程独占并复用 HTTPS 连接，同时保留标准库的代理、认证和重定向处理。服务端允许 keep-alive 时
复用连接；OBS 的部分 403 响应会指定 `Connection: close`，此时正常重建连接。
探测与下载在本次运行中共享 DNS 解析缓存，首次解析由锁串行执行，避免重建连接时并发重复查询
同一个域名。缓存保存全部解析地址，连接失败时依次尝试；全部连接失败后清除该结果，供下一次请求
重新解析。解析失败不会写入缓存，仍按原有重试规则处理。HTTPS 的目标域名、SNI 和代理配置保持不变。
最多保持 16 个时间戳探测任务在途，完成一个立即补充一个，慢请求不阻塞其他线程继续查询。
发现目标后停止补充任务，取消尚未运行的任务，并中断剩余 HEAD 读取及 TLS 握手；
进度写到 stderr，`--resolve-only` 不下载 wheel。
全天最多探测 86400 个时间戳，22 点无包时可能耗时较长；`--list-builds N` 列出本次遍历
首先发现的最多 N 个构建并按时间倒序输出，可用 `--build` 限定日期。

定位目录后，按目标 Python 版本和架构尝试 wheel 文件名，兼容 manylinux_2_27 +
manylinux_2_34/2_28，以及带或不带 `+dev时间戳` 的版本名。基础包版本默认 `3.6.0`，
发布版本变化时用 `--package-version VERSION` 指定。若上传时没有目录占位对象，
需提供完整时间戳或 `--wheel-url`；仅有日期时的探测依赖此桶现有的目录占位对象。

已知 OBS 完整链接时，可以跳过列目录。脚本从链接提取时间戳，并校验目标 Python 版本和架构，
将文件名中的 `+` 编码为 `%2B` 后请求下载：

```bash
wheel_url='https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261108223337/'
wheel_url+='triton_ascend-3.6.0%2Bdev20261108223337-cp311-cp311-'
wheel_url+='manylinux_2_27_x86_64.manylinux_2_34_x86_64.whl'
python scripts/tools/download_triton_ascend_daily.py --python-version 3.11 --arch x86_64 \
  --wheel-url "$wheel_url"
```

2026-11-09 曾验证 OBS 对象可以直接读取，但 V1/V2 列目录接口均返回 `403 AccessDenied`。
2026-11-10 改为 `HEAD` 遍历后，`--build 20261108` 已能自动定位 `20261108223337` 的
cp311 x86_64 包（347126877 字节），不再请求目录列表。
该日期自动发现后的完整下载、大小校验、ZIP CRC 和包版本检查均已通过。
`--build 20261019` 在 22 点未发现构建后，继续遍历并定位到 `20261019205939`，
成功解析 cp312 x86_64 的 manylinux_2_28 wheel，验证了其他时段回退。
默认 `latest` 查询定位到 `20261109220338`。完整时间戳、架构别名、完整时间戳列构建及
独立 nightly 来源查询也已验证。

加入批次窗口、连接复用和动态补充任务后，本地同环境的一次 `20261108` 查询对比为旧版
44.3 秒、新版 1.1 秒；`20261109` 和 `latest` 约 0.6 秒，`20261107` 约 2.2 秒命中
18 点批次。耗时受网络超时影响，以上为单次观测。新路径已完成 347126877 字节 wheel 的
实际下载，ZIP CRC 和版本 `3.6.0+dev20261108223337` 检查通过；指定日期列两个构建、
完整时间戳、架构别名、nightly 来源及不存在的完整时间戳也已验证。

## Triton kernel extraction

`extract_triton_kernel.py` 从 Inductor `output_code.py` 抽取一个独立 Triton kernel 文件。传入生成文件和 kernel 变量名；同一 kernel 有多次 `.run(...)` 调用时，只使用第一次调用的参数：

```bash
python scripts/tools/extract_triton_kernel.py \
  /path/to/output_code.py \
  triton_poi_fused_add_0 \
  -o /path/to/triton_poi_fused_add_0.py
```

输出包括公共导入、Triton DSL、`async_compile.wait(...)`、输入构造，以及首次调用依赖的局部变量和 launch
语句。输入优先从新版 wrapper 的 `get_args()` 提取，也兼容旧版 `benchmark_compiled_module()`，支持
`Runner.call` 内的 launch。输入按变量赋值关系提取，支持 `arg*`、`primals_*`、`where_*` 等从 `call(args)`
解包出的名称；遇到 `arg0_1 = copy_if_misaligned(arg0_1)` 等同名赋值时保留原始输入及后续处理。
未指定 `-o` 时写到当前目录的 `<kernel_name>.py`。

抽取保留依赖 buffer 的分配语句，不会执行上游 kernel。若 buffer 内容被用作 embedding 等间接索引，需在
独立用例中补齐上游计算或有效索引数据，避免读取未初始化的内存。

使用 `--include-eager` 可以根据 kernel 前的 `Graph fragment` metadata，在结果文件中额外生成
`eager_forward(...)`：

```bash
python scripts/tools/extract_triton_kernel.py \
  /path/to/output_code.py \
  triton_poi_fused_add_0 \
  --include-eager \
  -o /path/to/triton_poi_fused_add_0.py
```

如果只需要把指定 kernel 对应的 Graph fragment 生成通用性能工具使用的 eager case，可以使用
`--only-eager`。该模式不输出 Triton 定义和 launch，只输出 `eager_forward(...)`、`make_inputs(...)`、
`SAMPLE_BINDINGS`、`COMPILE_BINDINGS`、`DYNAMIC_DIMS` 和 `CASE`：

```bash
python scripts/tools/extract_triton_kernel.py \
  /path/to/output_code.py \
  triton_poi_fused_add_0 \
  --only-eager \
  -o /path/to/triton_poi_fused_add_0_case.py
```

`SAMPLE_BINDINGS` 和 `COMPILE_BINDINGS` 使用符号维度的字典列表。工具从首次 launch 的整数赋值链推导
符号基准值，并为每个符号生成基准值前后各一个示例；用户只需修改字典中的数值，不需要同步维护样本名。
包含表达式的维度（例如 `2*s0 + 1`）也按基础符号绑定，生成输入后再由工具记录实际 shape。无法安全推导
符号值时，`--only-eager` 会报错并要求输入文件中存在可解析的整数赋值。

如果符号只出现在输入 shape、但首次 launch 中没有可解析的整数赋值，可以通过 JSON 显式提供基准值：

```bash
python scripts/tools/extract_triton_kernel.py \
  /path/to/output_code.py \
  triton_poi_fused_add_0 \
  --only-eager \
  --symbol-values '{"s11": 64}'
```

生成的函数保留 Graph fragment 中的 placeholder 作为形参，并按 FX node 顺序调用对应的
`torch.ops`。工具根据 placeholder metadata 中的 shape、stride、dtype 和 device，通过 `rand_strided(...)`
构造独立的 eager 输入，不复用 kernel launch buffer。Graph fragment 中原本含符号表达式的 tensor 维度会先
通过 `torch._dynamo.mark_dynamic(...)` 标记，再调用 `torch.compile(eager_forward, dynamic=None)`。生成的
`eager_forward(...)` 和 `run_compiled_eager(...)` 可独立用于 eager 编译性能对比。

Graph fragment 中没有 tensor metadata 的上游 placeholder 会被忽略。对于常见的 metadata 缺失，工具会从
动态 tensor 的首维恢复 shape 标量和 view/logical mask 别名；无 tensor 输入的 `full`/`zeros` 节点则从输出
metadata 反推 shape 表达式，并把基础符号生成为整数形参。无法可靠恢复的节点仍会直接报出缺失名称，不会生成
包含悬空变量的 eager case。生成文件同时补齐 `inf`、`nan`、`nanj` 常量导入。

部分捕获图会把 kernel 之后执行的外部自定义算子一起列入 Graph fragment。例如当前 Qianchuan 用例中的
`qianchuan_triton.softcap` 实际不在对应 Triton kernel 内，工具会把它作为 identity 边界处理，避免 eager case
依赖运行环境中未注册的外部算子。

## Compile mode performance

`compile_mode_perf.py` 接收 `--only-eager` 生成的 case，用一条命令顺序采集编译模式，并自动生成长表、宽表和
XLSX。NPU 默认采集 static、普通 dynamic 和 symbolic group；CUDA 只采集 static 和普通 dynamic，不执行
group，也不与 NPU 结果做对比：

```bash
python scripts/tools/compile_mode_perf.py \
  /path/to/triton_poi_fused_add_0_case.py \
  --device npu:0 \
  --run-id add_relu_001 \
  --output prof_log/compile_mode_perf
```

动态 UB tiling 性能测试使用 `--dynamic-ub`，可在一次运行中传入多个水位：

```bash
# 开启动态 UB tiling，使用多个 UB 水位
python scripts/tools/compile_mode_perf.py \
  scripts/tests/dynamic_ub_tiling \
  --device npu:0 \
  --dynamic-ub 0.8 0.9 0.95 \
  --run-id dynamic_ub_multi_001 \
  --output prof_log/compile_mode_perf
```

不传 `--dynamic-ub` 时，工具只运行关闭动态 UB tiling 的普通 dynamic，使用 Legacy 路径；UB
相关列保持为空。传入多个水位时，工具会为每个水位启动独立的动态 UB worker，`comparison.csv` 和
`comparison.xlsx` 会为每个水位保留独立的耗时、tiling 和性能比例列。

CUDA 用法：

```bash
python scripts/tools/compile_mode_perf.py \
  /path/to/triton_poi_fused_add_0_case.py \
  --device cuda:0 \
  --run-id add_relu_cuda_001 \
  --output prof_log/compile_mode_perf
```

如只采集 eager 执行，可使用 `--only-eager`。该模式不会调用 `torch.compile`，也不会运行 static、dynamic
或 group，而是为每个 `SAMPLE_BINDINGS` 独立采集 eager profile：

```bash
python scripts/tools/compile_mode_perf.py \
  /path/to/triton_poi_fused_add_0_case.py \
  --device npu:0 \
  --only-eager \
  --warmup 5 \
  --active 20 \
  --repeat 1 \
  --run-id add_relu_eager_001
```

`--only-eager` 将每次有效 forward 保存成独立 profiler cycle，因此 `duration_1` 到 `duration_n` 分别表示
第 1 到第 n 次执行中的 device-side 算子耗时，其中 `n = active * repeat`，warmup 不进入结果。同一次
forward 内同名算子对应的多个 device kernel 会合并求和。NPU 优先使用 profiler 生成的
`op_statistic.csv`；缺失时回退到 `kernel_details.csv`。CUDA 通过 trace 中的 `External id` 将 device kernel
关联到 CPU operator。

结果写入 `eager.xlsx`，每个 case 的每个 sample 使用独立 worksheet，列为：

```text
name,duration_1,duration_2,...,duration_n,min,max,diff_abs,diff_ratio
```

其中 `diff_abs = max - min`，`diff_ratio = max / min - 1`，在 XLSX 中显示为百分比。`total` 行表示每次
forward 中所有 device 算子耗时之和。未在某次 forward 中出现的算子对应 duration 填 `0`。该模式还保留
`raw_results.jsonl`、`summary.csv` 和 `artifacts/e/sNNN/profiles/`，但不生成 `comparison.csv` 或
`comparison.xlsx`。

也可以在同一次运行中传入多个 case 文件、case 目录或 glob 通配符。传入目录时会按字典序收集目录下的
`*_case.py` 文件；glob 支持 `*`、`?`、`[]` 和递归匹配 `**`，结果同样按字典序收集并去重。各 case 仍按顺序
独立执行，最终合并写入同一个
`summary.csv`、`comparison.csv` 和 `comparison.xlsx`；批量模式下每个 case 的 artifacts 放在
`cases/<index>_<case>/` 下。每个 case 完成后会立即打印该 case 的 static/group 摘要，全部完成后再打印
一张包含所有成功 case 的 batch 摘要。执行过程中会显示 `[当前序号/总数]` 进度；某个 case 失败时会记录到
`run.json` 和终端失败清单，并继续执行后续 case。批量执行默认在首轮全部 case 结束后，对失败 case
统一延迟重试 3 轮；不会在失败后立即打断当前批次。可通过 `--retries N` 修改重试轮数，传入 `0` 可关闭重试。

也可以传入一个 case 清单文件，文件内容按一行一个路径填写。空行会被忽略；相对路径按启动命令时的当前
目录解析，也支持绝对路径：

```text
scripts/tests/group_kernel/all_case/triton_poi_fused_add_213_case.py
/data/benchmarks/triton_poi_fused_add_217_case.py
```

```bash
python scripts/tools/compile_mode_perf.py cases.txt --device npu:0
```

```bash
python scripts/tools/compile_mode_perf.py \
  scripts/tests/group_kernel \
  --device npu:0 \
  --run-id selected_cases_001 \
  --output prof_log/compile_mode_perf
```

glob 参数建议使用引号，确保由脚本统一展开，而不是由 shell 提前展开：

```bash
python scripts/tools/compile_mode_perf.py \
  'scripts/tests/group_kernel/pointwise_*_case.py' \
  --run-id pointwise_cases_001
```

执行顺序固定为：一轮 static、按 `COMPILE_BINDINGS` 顺序执行的多轮普通 dynamic；指定一个或多个
`--dynamic-ub` 水位时，再按水位和 `COMPILE_BINDINGS` 顺序执行多轮 `dynamic_ub`；NPU 最后再执行一轮 group，CUDA 不会启动 group worker。所有 worker
严格串行，前一个进程退出并清理 cache 后才启动下一个。普通 dynamic 始终关闭动态 UB tiling，
每个 `dynamic_ub` worker 始终启用动态 UB tiling 并使用对应的命令行水位。group 只使用第一个 compile binding 编译一次，
然后运行全部 `SAMPLE_BINDINGS`；汇总时将同一份 group 结果复用到各个 dynamic first shape。CUDA 的
comparison 仅填写 static、dynamic 和 `dynamic_static_ratio`，group 列保持为空；不传 `--dynamic-ub` 时
UB 列为空。

每个 worker 使用本次 run 目录下独立的临时 `TORCHINDUCTOR_CACHE_DIR`。kernel 定义会先复制到对应的
`torch_compile_debug/` 产物目录，worker 退出后立即删除 cache；无论运行成功、失败或中断，控制进程最后都会
再次清理整个临时 cache 根目录，不操作全局 `/tmp/torchinductor_root`。

结果写入 `<output>/<run-id>/`：

```text
run.json
raw_results.jsonl
summary.csv
comparison.csv
comparison.xlsx
artifacts/
  e/sNNN/
  s/sNNN/
  d/fNNN/sNNN/
  ub/w0_8/fNNN/sNNN/
  g/sNNN/
```

为避免 Windows 下载或解压时触发路径长度限制，artifact 使用紧凑目录名：`e`、`s`、`d`、`ub`、`g` 分别表示
`eager`、`static`、普通 `dynamic`、`dynamic UB`、`group`，`fNNN` 表示首次编译 binding 序号，`sNNN` 表示运行样本序号。
完整 shape 仍保存在
`raw_results.jsonl`、`summary.csv` 和 `comparison.*` 中，不再重复写入目录名。

`raw_results.jsonl` 保留 binding 和每个 tensor 的 shape、stride、dtype、device；`summary.csv` 是按执行模式
展开的长表。`comparison.csv` 和 `comparison.xlsx` 在单个水位时使用以下兼容列顺序；多个水位时将水位编码到列名中：

```text
case,first_shape,shape,static_us,static_tiling,dynamic_us,dynamic_static_ratio,dynamic_tiling,
dynamic_ub_us,dynamic_ub_static_ratio,dynamic_ub_dynamic_ratio,dynamic_ub_watermark,dynamic_ub_tiling,
group_us,group_static_ratio,group_buckets,group_tiling
```

例如多个水位会生成 `dynamic_ub_0_8_us`、`dynamic_ub_0_8_static_ratio`、
`dynamic_ub_0_8_dynamic_ratio`、`dynamic_ub_0_8_tiling` 等列。每个水位的 `*_static_ratio = *_us / static_us`，
`*_dynamic_ratio = *_us / dynamic_us`；未传 `--dynamic-ub` 时 UB 列为空。`first_shape` 和 `shape` 来自
`make_inputs(...)` 构造出的实际 tensor；多输入使用
`args[0]=...;args[1]=...;kwargs.name=...` 展示。XLSX 合并 `case`、`first_shape`、`dynamic_tiling`、
各水位的 tiling 列和 `group_buckets`、`group_tiling`，冻结首行、启用筛选并 pretty-print JSON；除表头外的
数据行固定为 40 行高。
`group_buckets` 按 kernel 记录 symbolic group feature 的名称、来源、轴、bucket 边界和
`bucket_factor`，用于结合 `group_tiling` 中的 `feature_inputs` 与 `group_id` 分析当前运行 shape 的分档。
`dynamic_static_ratio` 或
`group_static_ratio` 大于 `1.15` 时标红，小于或等于该值不设置条件格式。

如需单独测量 group 编译和首次 autotune 耗时，可使用 `--group-compile-time`。该模式只运行 group worker，
从 grouped plan 生成结束开始观察并行 binary 编译窗口，以及随后所有 group benchmark 和最优 tiling 选择，
直接在命令行打印阶段耗时和数量，不写入 comparison 表：

编译产物会保留在本次运行目录的 `artifacts/g/torch_compile_debug/` 下。
计时模式会打印 `grouped_kernel_count`、`candidate_count`、`compiled_kernel_count`、
`group_tiers`、`binary_compile_ms` 和 `group_benchmark_ms`。`group_tiers` 给出每个 grouped kernel
的 `group_id`、feature 名称、axis、bucket 边界、代表值和该组 candidate 数。其中 `binary_compile_ms` 是并行 binary 编译窗口中从第一个
binary 开始到最后一个 binary 完成的 wall-clock 时间，不是各 binary 耗时累加；`group_benchmark_ms` 是从最后
一个 binary 完成到所有 group benchmark 完成并选出各组最优 tiling 的时间。

```bash
python scripts/tools/compile_mode_perf.py /path/to/case.py \
  --device npu:0 --group-compile-time
```

## CUDA profiler

`cuda_profiler.py` 提供 `TorchCudaProfiler` 采集 PyTorch CUDA profiler Chrome Trace，并通过
`CudaProfileParser` 解析 JSON。parser 只提取 device 侧满足 `ph="X"` 且 `cat="kernel"` 的完整 kernel
事件，并输出以下 CSV 字段：

- `kernel_name`: kernel 完整名称。
- `duration`: device kernel 执行时间，单位为微秒。
- `grid`: launch grid，例如 `[1,1,1]`。
- `block`: launch block，例如 `[128,1,1]`。

直接通过命令行转换：

```bash
python scripts/tools/cuda_profiler.py trace.json -o cuda_kernels.csv
```

不指定 `-o` 时，默认输出到输入文件同目录下的 `<trace_name>_kernels.csv`。

也可以在其它脚本中调用：

```python
from scripts.tools.cuda_profiler import CudaProfileParser

parser = CudaProfileParser("trace.json")
for record in parser.kernel_records():
    print(record.kernel_name, record.duration, record.grid, record.block)

parser.export_kernel_csv("cuda_kernels.csv")
```

`cuda_runtime`、`ac2g`、CPU operator 等非 kernel 事件不会写入 CSV。`grid` 或 `block` 缺失时对应字段为空。
`cuda_kernel_label` 可为汇总表生成短名称；它不修改 Chrome Trace 或 parser 导出的原始 kernel 名称。

### CUDA op statistic

`cuda_op_statistic.py` 将 CUDA Chrome Trace 中的 device kernel 按关联的 CPU operator 聚合，生成与
torch_npu `op_statistic.csv` 相同的列。CUDA trace 的 kernel 和 CPU operator 通过 `External id` 关联；
`Total/Min/Avg/Max Time(us)` 使用 kernel device duration，`Ratio(%)` 以所有 kernel duration 之和为分母。
默认去掉 `aten::` 前缀，并使用 1-based `Device_id` 和 `CUDA_CORE` 作为 `Core Type`：

```bash
python scripts/tools/cuda_op_statistic.py \
  /path/to/trace.json \
  -o /path/to/op_statistic.csv
```

省略 `-o` 时输出到输入 trace 所在目录的 `op_statistic.csv`。若需要按 CUDA kernel 符号而不是 CPU
operator 聚合，可传入 `--name-by kernel`；无法通过 `External id` 找到 CPU operator 的 kernel 也会
自动回退为 kernel 名称。

## Autotune best tiling

`autotune_tiling.py` 提供 `BestTilingRecorder`，通过运行时 hook 记录 CUDA、NPU 普通 autotune 和 NPU
symbolic group autotune 最终选中的 tiling。工具只返回结构化记录，不落盘、不汇总、不定义业务字段：

```python
from scripts.tools.autotune_tiling import BestTilingRecorder

recorder = BestTilingRecorder("npu")
recorder.install()
try:
    recorder.start_capture()
    try:
        compiled_fn(*args)
    finally:
        tiling_records = recorder.stop_capture()
finally:
    recorder.uninstall()
```

每条记录包含 `device`、`kernel_name`、`selected_config` 和 `runtime_blocks`。NPU group 记录还包含
`group_id`、`feature_inputs` 和 `group_features`。调用方自行决定如何补充场景元数据和保存结果。
recorder 使用 Inductor autotuner
的内部接口，升级 PyTorch 或 torch_npu 后需要通过目标设备测试确认 hook 仍然有效。

## NPU profiler

`npu_profiler.py` 提供两个公共工具：

- `TorchNpuProfiler`: 封装 `torch_npu.profiler.profile`，默认 CPU + NPU activity，`profiler_level=1`。
- `ProfileResultParser`: 解析 profiler 结果中的 `kernel_details.csv` 和 `step_trace_time.csv`。

`ProfileResultParser` 只使用 Python 标准库 `csv` 直接扫描结果文件，不依赖 pandas。

## 采集 profile

```python
import torch

from scripts.tools.npu_profiler import TorchNpuProfiler

profiler = TorchNpuProfiler("./prof_log")

with profiler.profile() as prof:
    for _ in range(10):
        compiled_fn(*args)
        torch.npu.synchronize()
        prof.step()
```

也可以使用 `run_steps`：

```python
profiler.run_steps(lambda: compiled_fn(*args), steps=10)
```

默认配置：

- `activities=("CPU", "NPU")`
- `profiler_level=1`
- `record_shapes=True`
- `with_stack=True`
- `wait=2`
- `warmup=1`
- `active=3`
- `repeat=1`

## 解析结果

```python
from scripts.tools.npu_profiler import ProfileResultParser

parser = ProfileResultParser("./prof_log")

for item in parser.kernel_time_by_name(name_prefix="triton"):
    print(item.key, item.count, item.mean_us)

print(parser.average_step_time_us())
```

按 shape 对比同名 kernel：

```python
for item in parser.kernel_time_by_shape(name_prefix="triton"):
    print(item.key, item.mean_us)
```

`kernel_time_by_shape` 会优先读取 `Input Shapes`、`Shape` 等常见 shape 列；如果结果中没有 shape 列，
则使用 profile 根目录下的一级子目录名作为 shape 标签，例如：

```text
prof_log/
  shape_1x32/ASCEND_PROFILER_OUTPUT/kernel_details.csv
  shape_2x32/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

如果 shape 信息来自其它位置，可以传入回调：

```python
parser.kernel_time_by_shape(shape_key=lambda row: row["__profile_label__"].split("_", 1)[1])
```
