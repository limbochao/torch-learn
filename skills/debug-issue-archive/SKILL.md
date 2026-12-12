---
name: debug-issue-archive
description: Use this skill when turning a debugging session, bug investigation, codegen analysis, traceback diagnosis, or repro workflow into a durable issue-log document. 适用于问题复盘、debug 过程归档、最小复现整理、日志去敏、root cause / fix / validation 记录。
---

# Debug Issue Archive

这个 skill 用来把一次 debug 过程整理成可以长期保存的 issue log。目标不是复述聊天记录，而是沉淀一份其他工程师能直接阅读、复现、验证的技术文档。

写作风格采用中文为主、关键技术词保留英文的形式。例如使用 `repro`、`traceback`、`generated DSL`、`root cause`、`fix strategy`、`validation`、`risk` 等英文术语，正文解释用自然中文承接。避免元叙述、过程性说明和模板化表达。

## 准备信息

归档前先收集能支撑结论的最小证据：

- 问题现象和失败阶段，例如 compile-time crash、runtime error、accuracy mismatch。
- 环境类型，例如目标 device、框架版本、是否 `torch.compile`，不要记录个人主机细节。
- 最小复现 `repro`，包括脚本路径、运行命令、输入 shape / stride / dtype / flags。
- 关键日志、`traceback`、generated kernel、FX readable graph 或其他中间产物。
- 支撑 root cause 的源码位置、分支判断、生成逻辑或运行结果。
- 修复思路、影响范围、validation 结果和残余 risk。

如果复现脚本不在目标文档仓库内，优先把最小版本落到仓库中再引用，避免文档链接到本地临时路径。

## 去敏要求

归档内容需要先做 sanitization：

- 移除用户名、home 目录、私有挂载路径、容器名、trace run id、PID。
- 移除完整 `backend_hash`，除非它是识别构建的必要信息。
- 移除内部 URL、token、key、客户数据、私有模型名。
- 不贴无关的环境 dump 或超长原始日志。

需要保留上下文时，用泛化占位：

- `<workspace>`
- `<repo>`
- `<debug-trace>`
- `<container>`
- `<target-device>`

不要引用仓库中不存在的文件路径。若必须描述外部路径，应写成明确的泛化路径。

## 文档结构

使用自然的技术小标题，不需要机械套模板。内容通常覆盖这些点：

- 问题背景和 symptom。
- 最小 `repro` 及运行方式。
- 失败 artifact，例如 generated DSL、traceback、FX graph。
- artifact 行为分析。
- 期望行为。
- root cause 或 fix strategy。
- 修改影响和 risk。
- 修复后的 validation 或 artifact evidence。

相关内容可以合并到同一节，优先保证阅读顺序顺畅。不要把过程性迭代细节全部写进去；复盘文档关注最终问题、证据、结论和修复。

## 正文与证据的衔接

正文应独立交代问题场景、观察结果、判断依据和结论边界。**结论所依赖的证据必须能直接在正文看到。**

- 引入问题举例时，先说明计算场景、输入与预期行为，再描述生成代码、报错或性能现象及其影响。
  不以“本次某 shape 生成了一个 kernel”等脱离场景的实验记录代替问题背景。
- 将分析用于需求文档时，背景中的例子只用于说明特性动机和适用场景；实现与实验细节归入现状/证据，
  对测试用例实现、断言或校验方式是否合理的评价留给专门的测试分析，不混入需求背景。
- 能放进正文的代码、配置、日志摘要和数据表直接写入正文，并解释它们如何支撑结论。
  前文已有关键摘要时，直接承接分析。源码定位通常用文件名、函数名和提交号即可。
- 产物过长时，在正文摘录足以说明现象的片段并注明省略范围。标明哪些是生成原文，哪些是等价展开或统计摘要。
  保留影响结论的输入、配置、单位和适用范围。
- 超链接只用于打开正文无法容纳的补充材料，例如完整复现包或完整日志。把必要入口集中在文末，同一目标只链接一次。
- 交付前忽略所有链接通读正文，核对关键证据和推理能否在本页读懂，再删去正文已充分覆盖或重复的链接。
  缺少证据时写明未知。

## 多模型与分层问题

涉及多个模型或多个修复时，增加能相互对应的概览，按实际复杂度记录：

- 模型与 suite、training/inference、accuracy/performance、static/dynamic、dtype 和关键输入尺寸。
- 稳定的问题 ID、暴露层级、责任模块、实际修复文件/函数。
- 原始基线、独立修复分支/提交、整合分支/提交，以及验证时实际加载的版本。
- 独立复现、原始证据和当前场景是否被阻塞。

“第一层、第二层”只表示同一场景前一阻塞解决后实际暴露的下一问题，不表示编译器组件层级。
标注层级所属模型/场景；只在派生小图或独立回归中确认的问题，不推定为整网已触发。
一个修复覆盖多个模型、多个问题共用同一图时保留这种关系，避免按文件数重复计数。

分别记录模型验证状态和缺陷状态：

| 缺陷状态 | 需要记录什么 |
| --- | --- |
| 已修复并验证 | 修复提交、目标复现/IR/DSL 验证、整网测试范围 |
| 未修复，影响被屏蔽，不阻塞当前模型验证 | 独立复现、屏蔽条件/关联修复、当前通过场景及残余影响 |
| 仍阻塞 | 实际阻塞模型/场景、首个失败阶段和下一步验证依据 |
| 尚未验证或仅推断 | 已有证据、缺失验证和不能下结论的范围 |

上述状态按证据选择，不要求每篇归档都填满四类。历史失败被屏蔽时，不因整网通过而删除记录或改成已修复；
也不让已确认不影响当前场景的独立缺陷自动阻塞模型验证。
失败候选被 autotune 正常淘汰且整网成功时，同时保留候选结果与整网终态。

## 验证来源与版本对应

区分本会话实测、用户此前在其他机器的验证、历史日志和源码推断。
用户说“此前已复测”时记录其提供的范围，不改写为当前环境重新执行。
验证记录注明环境/设备类型、时间、实际代码版本和证据位置；缺失的版本或日志明确标为未知。
CPU 脚本检查、单 kernel 复现、模型整网和 GPU/NPU 对照属于不同验证范围。

独立分支的提交与整合分支的提交可能不同，记录明确映射；混合补丁生成的 DSL 不能全部归因于一个修复。
区分本地修改、已提交、已推送和远程实际加载。没有远程查询证据时，不写“分支已推送”。
若远程运行使用 Python overlay，记录所依据的提交和文件校验结果，避免把工作树 HEAD 当作实际运行版本。

## Repro 写法

一个好的 `repro` 部分应包含：

- 仓库内脚本路径。
- 目标 function / operator / kernel。
- 输入 shape、stride、dtype、dynamic/static 选项。
- 运行命令。
- 预期 pass/fail 行为。
- 脚本依赖的环境变量，例如 `CHECK=1`、`DYNAMIC=1`。

精度问题建议提供 optional eager comparison，例如用 `CHECK=1` 打开 `torch.testing.assert_close`。脚本输出要能帮助后续定位，但不要把个人路径写入输出。

## Artifact 写法

当 artifact 是判断依据时，保存完整原始产物，正文按论点选择关键内容：

- codegen 问题在原始产物中保留完整 generated kernel body。正文将同一输入、同一处操作的优化前后 DSL
  放在同一节，明确标注两版，指出改变的语句、地址或数据形状，并说明对应的验证结果。
- exception 问题保留关键 `traceback`。
- graph 结构问题保留最小 readable graph。

正文可省略无关 metadata 或栈帧，但需标明是摘录；generated DSL 原始产物保持生成时的格式。
优先通过片段选择和上下文解释改善阅读，不为展示而改写原始产物。

## 分析方式

面向没有参与定位过程的技术读者写：

- 对本地术语做一次解释，例如 DSL、reduction lane、tile、mask。
- 先说明 artifact 怎么读，再指出问题。
- 每个结论都连接到代码、生成语句、日志、命令输出或复现行为。
- 区分 fact 和 inference；没有证据时不要写成结论。

表达要直接、工程化：

- 推荐：`tl.store` 位于 `loop_r2` 内部，因此每个 `r2` tile 都会写出 partial result。
- 避免：这里好像 store 有点问题。

## Fix 和 Risk

修复部分需要说清楚：

- 哪个 source component 发生变化。
- generated behavior 如何变化。
- 哪些 case 应被影响。
- 哪些 case 应保持不变。
- 还剩哪些 risk。

描述范围时使用实现条件，例如 `numof_reduction_axis() > 1 and is_contiguous_reduction()`，不要只写宽泛的“multi-reduction”。

## Validation

记录 functional validation 和 artifact validation：

- 运行命令。
- 输出标记，例如 `check=passed`。
- 本地检查，例如 `py_compile`、`git diff --check`。
- 修复后 generated artifact 中对应错误行为已经消失的证据。

如果没有验证，需要明确说明未运行的项和原因。

## 仓库卫生

归档到文档仓库时：

- repro 脚本放到 `scripts` 或 `repro` 目录。
- 需要公开展示的 issue log 才加入 index。
- 内部详解、review 辅助材料可以设置为 `published: false`，并且不要从公开 index 链接。
- 文件名保持描述性和稳定。
- 不覆盖无关用户修改。
- 提交前扫描个人路径和机器信息。

推荐扫描：

```bash
grep -RInE "/home/[^ ]+|/data/[^ ]+|PID|run_[0-9]|root@|localhost|token|secret" docs scripts || true
```

有条件时运行：

```bash
git diff --check
python -m py_compile <repro-script>
```
