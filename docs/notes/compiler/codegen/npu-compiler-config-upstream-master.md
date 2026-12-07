---
title: NPU 编译配置 upstream master 核查（PyTorch 2.13.0）
---

本次仅核查 **torch_npu upstream master + PyTorch 2.13.0** 下附件中的 21 项配置，结果见
[汇总 CSV](npu-compiler-config-upstream-master.csv)。每项都列出功能与建议启用场景、NPU 生效入口、
作用阶段、融合与 kernel DSL 影响，以及 host、device 执行和 device 内存影响，并附固定提交源码链接。

21 项均找到 NPU 直接读取或共用路径上的有效消费者，但各有生效前提；
`cudagraph_policy` 是共用扩展接口，自定义实现仍须支持 NPU。
“已接入”不是“默认启用”，也不是“任意后端都生效”。父开关关闭或场景不满足时，相应子配置没有实际作用。
若所选入口不消费该项或相应生效前提不满足，则该未触发路径的功能与性能均无影响。

核查日期为 2026-12-07。已从 `https://gitcode.com/Ascend/pytorch.git` 拉取并复核 `upstream/master`，
固定在 `8a495be984b20ce6f25242f1b6bdbea7e3daf363`，提交时间为 2026-12-07 17:28:20 +08:00。
PyTorch 共用逻辑固定使用 `v2.13.0` 标签对应提交
`cf30153c4c131c8164ee7798e5022d810682e2cb`，见[源码基线][pt-source]。
配置默认值、消费者、源码引用及 torch_npu 兼容分支均按 **PyTorch 2.13.0** 核查，
不根据 master 的 requirements 切换分析版本；其他 PyTorch 版本不在本表范围内。
版本兼容层按 `torch.__version__` 的主次版本选择实现，见[版本解析][npu-version]；
图树在 2.13.0 下使用[本地 WrappedFunction 子类][npu-wrapped-function]补充所需字段。

本次完成源码定义、导入来源、NPU 注册与消费者调用链核查，以及 CSV 内容和格式检查。
没有运行 NPU，也没有做端到端或 kernel 性能实测。默认分析 `backend='inductor'` 的 NPU Triton 后端、
Python wrapper，以及显式 `backend='npugraphs'`；不将结论自动扩展到 TorchAir、`npugraph_ex` 或其他 DSL 后端。

CSV 保留附件前六列和 21 项顺序，新增中文功能与启用场景说明，修订功能/性能结论。
原“用途”列中已截断的英文仅作输入记录，完整解释以新增中文列为准。
CSV 使用 UTF-8 BOM、标准引号和单元格内换行，可用 Excel 或 `csv.DictReader` 读取。

表中“功能影响”包含图捕获准入、输入副作用处理、异常、同步和诊断，不等于模型数学结果改变。
“默认是否开启”沿用输入表口径：布尔按值，`None`、空表和禁用阈值 `0` 为否，有效阈值为是。
因此 `capture_sizes=None` 表示未限制尺寸，阈值 `8` 表示告警规则有效；都不表示父图后端已启用。
PyTorch 2.13.0 开源默认 `graph_partition=True`，但 `triton.cudagraphs=False`；
`reduce-overhead` 和 `max-autotune` 可开启父开关。[默认定义][pt-config]、[mode 配置][pt-modes]。

几个术语按以下口径区分：

- **融合**：将多个计算合并到同一个 kernel 中。NPUGraph 将多个既有 kernel 录制为可重放的设备任务图，
  这件事本身不等于融合。
- **kernel DSL**：Inductor 为 NPU 生成的 Triton kernel 源码，包括计算、索引和指针参数；
  **host wrapper** 是调用这些 kernel、分配 tensor 和调用图分区的 Python 包装代码。
  wrapper 改变不能直接当成 kernel DSL 改变。
- **FakeTensor**：在追踪/编译时表示 tensor 的 shape、dtype、stride 等元数据，通常不执行真实 NPU 计算。
  **unbacked SymInt** 是无法从入口 shape 直接确定、需要运行结果提供的符号整数，例如数据相关的输出长度。
- **mutation** 是原地修改；**functionalization** 将这种副作用转成便于分析的函数式图，并安排写回；
  **epilogue** 在这里指编译图外的收尾写回。图池管理的 tensor 与普通外部输入具有不同的地址稳定性保证。
- **host 性能** 包括追踪、编译、下发、图管理和同步等待；**device 执行** 包括 kernel、复制和设备执行重叠。
  device 峰值内存单列，不能把显存占用变化直接说成单个 kernel 加速。

本次确认了几处容易影响表格判断的细节：

1. `npugraphs` 的 mutation 检查调用没有原表所述的参数不匹配。
   NPU 导入 [Dynamo 的两参数函数][npu-import]，该函数定义确实接受
   `(aot_model, num_fixed)`。[定义][pt-mutation]。
   Inductor 中另有一个接受四个参数的同名函数，不能混用其签名判断。
2. `triton.cudagraphs` 不仅控制运行期包装。
   [Dynamo float 参数特化][pt-float] 和 [post-grad CPU 标量迁移][pt-move] 都读取它；
   NPU [加入共用设备集合][npu-gpu-types] 后，符合条件的计算可迁移到 NPU。
   例如动态 Python float 参与 `x * scale` 时，开关可能使 `scale` 改为常量特化；
   CPU 标量 tensor 参与 NPU 计算时，也可能增加搬移并改变后续融合机会。
   因此这类场景必须计入 DSL 和 device 执行影响，不能一律写“仅 host”。
   NPU [FA v3 pass][npu-fav3] 也直接读取该开关：命中捕获限制时将 FX target 改为
   `cudagraph_unsafe` 代理，随后由 Scheduler 排除捕获；[代理仍调用原算子][npu-fav3-proxy]。
3. `fake_tensor_disable_inference_mode=True` 遇到 `tensor.is_inference()` 时会
   [graph break][pt-inference]，`fullgraph=True` 时失败。
   比如 `sin → is_inference 查询 → cos`，查询造成的图边界可能阻止前后计算融合；
   无查询或相关属性变化的普通模型不能据此断言 DSL 必然不同。
4. 分区筛选/重排发生在 [fuse_nodes][pt-fusion] 之后。
   `cudagraph_unsafe_unbacked_ops`、`cudagraph_skip_dynamic_graphs` 和最小分区阈值
   不重新决定融合分组；包含不安全子节点的已融合组整体退出捕获。
   但不能仅由“融合后”推出 DSL 必然逐字一致：
   分区重排会改变节点执行顺序，[原地复用判断][pt-inplace] 会读取已完成节点及剩余消费者，
   NPU [支持该复用能力][npu-inplace]。
   若中间 buffer 同时被普通 pointwise 和不可捕获 fallback 读取，重排改变最后一个消费者时，
   pointwise 是否复用该 buffer 就可能改变，进而改变 kernel 指针参数。
   CSV 将此标为有条件的间接 DSL/device 影响；尚未用具体 NPU 产物对比验证。
5. `cudagraph_policy` 非空会 [绕过默认逐分区包装][pt-policy]，其接口控制的是编译完成后的 callable。
   自定义策略应负责整 callable 或外层区域的捕获安全性，不应自动沿用默认逐分区捕获结论。
6. `triton.cudagraph_trees=False` 对显式 `npugraphs` 不会切换为旧实现，
   但 [共用 mutation 检查][pt-runtime-mutation] 仍读取它并收紧准入。
   `cudagraph_or_error` 也只作用于经过共用 skip 函数的路径，不能覆盖 NPU 所有回退分支。
   例如 2.13.0 的 [CompiledFxGraph 失败分支][pt-skip] 在纯 NPU 情况下只增加计数并关闭捕获。
7. `cudagraph_min_partition_size` 在 2.13.0 的 [graph_partition][pt-min-partition] 中直接计数，
   排除 `NopKernelSchedulerNode`，每个已融合调度节点按 1 计数；阈值不是原始 FX 算子数量。

“性能影响”不表示加速方向或差异大小；有融合/DSL 变化的项均记录 device 执行影响。
图包装类选项还可能改变 [稳定输入复制][npu-copy]，所以即使算术 DSL 不变也不应排除 device 侧成本。
`cudagraph_or_error` 的正常成功路径性能列填否，异常后的提前退出不视为性能收益；
动态 shape 告警则只计少量 host 日志开销。

CSV 中的源码链接包含提交、文件与行号，可脱离本地 checkout 复核。
本地已检查 21 个名称无重复、顺序与原输入一致、24 列无空值、前六列未改动，
21 项默认表达式已与 PyTorch 2.13.0 定义逐项比对，并重新解析确认单元格换行和源码链接完整。

[pt-config]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/config.py#L569
[pt-modes]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/__init__.py#L353
[npu-import]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/utils/_graph_tree.py#L17
[pt-mutation]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_dynamo/backends/cudagraphs.py#L108
[pt-float]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_dynamo/variables/builder.py#L3298
[pt-move]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/fx_passes/post_grad.py#L2218
[npu-gpu-types]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_inductor/utils.py#L16
[pt-inference]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_dynamo/variables/tensor.py#L1132
[pt-fusion]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/scheduler.py#L4139
[pt-inplace]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/scheduler.py#L1466
[npu-inplace]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_inductor/codegen/scheduling.py#L192
[pt-policy]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/output_code.py#L850
[pt-runtime-mutation]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/cudagraph_utils.py#L284
[npu-copy]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/npu/_graph_tree.py#L1222

[pt-source]:
  https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb
[npu-version]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_compat/version.py#L6
[npu-wrapped-function]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_compat/graph_tree.py#L140
[npu-fav3]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_inductor/fx_passes/fav3_partition_pass.py#L46
[npu-fav3-proxy]:
  https://gitcode.com/Ascend/pytorch/blob/8a495be984b20ce6f25242f1b6bdbea7e3daf363/torch_npu/_inductor/fx_passes/_proxy_ops.py#L36
[pt-skip]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/output_code.py#L600
[pt-min-partition]:
  https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/_inductor/scheduler.py#L9113
