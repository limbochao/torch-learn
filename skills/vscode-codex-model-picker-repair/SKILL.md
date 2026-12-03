---
name: vscode-codex-model-picker-repair
description: >-
  Diagnose and repair missing Fast/Ultrafast speed options or reasoning-effort levels in the VS Code Codex extension.
  适用于自定义 provider、本地模型目录、配置被覆盖，以及 Max/Ultra 不显示或思考等级回退的排查与修复。
  不用于推理性能调优或为服务商开通模型权限。
---

# VS Code Codex 模型选项修复

恢复指定模型应有的速度或思考等级选项，用实际 `model/list` 验证修复结果。
用户只问原因时先诊断；已经要求修复时，在授权范围内备份、修改并验证。

## 关键字段

| 含义 | 模型目录 JSON | app-server `model/list` | 配置中的选择 |
| --- | --- | --- | --- |
| 可选速度档位 | `service_tiers` | `serviceTiers` | `service_tier` |
| 可选思考等级 | `supported_reasoning_levels` | `supportedReasoningEfforts` | `model_reasoning_effort` |
| 默认思考等级 | `default_reasoning_level` | `defaultReasoningEffort` | 可被显式选择覆盖 |
| 默认速度档位 | `default_service_tier` | `defaultServiceTier` | 可被显式选择覆盖 |

- Fast 在已验证版本中使用服务档位 ID `priority`，Ultrafast 使用 `ultrafast`。
- `ultra` 是思考等级，`ultrafast` 是速度档位；二者位于不同字段。
- 声明可选项与设置默认选择分别处理。只补菜单选项时，保留用户当前的模型、速度和思考等级。
- 支持等级按模型核实。当前模型的字段名与示例见
  [references/model-catalog.md](references/model-catalog.md)。

## 确认插件与配置来源

1. 确认是本机 VS Code、Remote SSH 还是 WSL。在运行 Codex extension host 的环境检查配置与模型目录。
2. 确认实际使用的插件版本和 Codex binary。常见安装目录为
   `~/.vscode/extensions/openai.chatgpt-*` 与 `~/.vscode-server/extensions/openai.chatgpt-*`。
   读取 `package.json` 的版本，结合运行进程的 executable 确认；目录名排序不能证明哪个版本正在运行。
3. 检查 `$CODEX_HOME`，未设置时使用 `~/.codex`。关注 `config.toml` 中的
   `model`、`model_provider`、`model_catalog_json`、`service_tier`、`model_reasoning_effort` 和所选 profile。
   工作区配置、启动参数或恢复的会话也可能影响选择，用 `config/read` 对照实际生效值。
4. 检查模型目录的来源。它可能是 `model_catalog_json` 指向的文件、provider 提供的目录，或客户端缓存。
   `models_cache.json`、`cc-switch-model-catalog.json`、`model-capabilities.speed.json` 是已见过的文件名，
   不要仅凭文件存在就认定正在使用它。

只输出上述相关字段及目标模型。完整配置可能含凭证，完整模型记录可能包含很长的提示词；
不要直接 `cat config.toml`、整条打印模型记录或复制到仓库。配置和诊断备份保存在仓库外。

## 读取实际模型列表

使用 bundled helper 启动一个临时 app-server，读取配置与目标模型元数据：

```bash
python3 <skill-dir>/scripts/inspect_model_picker.py \
  --codex <extension-dir>/bin/<platform>/codex \
  --cwd <workspace-dir> \
  --model gpt-6.2-sol
```

`--model` 可重复。`--provider` 可用于读取不同于默认配置的会话 provider。
脚本只发出初始化、`config/read`、`model/list` 请求，退出时清理自己启动的进程。
它不创建对话或发起模型推理，app-server 自身仍可能刷新缓存和日志。
独立进程反映当前磁盘配置；不能代替 VS Code 内已有进程或会话状态的检查。

根据结果选择后续操作：

- `serviceTiers` 缺目标速度，或 `supportedReasoningEfforts` 缺目标等级：核对模型能力来源，再补正确的声明。
- JSON 文件已有声明，`model/list` 仍缺失：先检查有效目录、provider、profile 和启动参数，不继续叠加字段。
- `model/list` 正确但界面缺失：检查插件是否读旧进程、缓存、不同 provider 或经过 UI 过滤。
  必要时执行 `Developer: Reload Window`，再选目标模型核对菜单。
- 等级可见但选择后回退：核对保存值是否在该模型的支持列表内，以及已有会话是否保留另一选择。
  单独改 `default_reasoning_level` 不会强制覆盖有效的显式选择。

需要判断客户端逻辑时，在实际插件的 `webview/assets` 和 `out` 中用 `rg -l` 搜索
`serviceTiers`、`supportedReasoningEfforts`、`defaultReasoningEffort`。
对压缩 JS 只提取命中位置附近的短片段；不要固定使用旧版本的文件哈希或压缩函数名。

## 修复模型目录

1. 在 Codex 配置目录下建立本次备份，记录文件路径、原值和修改时间。含凭证的配置备份保持私有权限。
2. 优先修改已生效且由用户维护的模型目录。没有此目录时，可以从当前可信目录或缓存提取完整 `models`
   数组，保存为独立 JSON，再通过 `model_catalog_json` 使用。保留各模型的其他元数据。
   缓存可能被刷新，不把只修改 `models_cache.json` 当作持久修复。
3. 用精确 `slug` 找到模型，仅补本次需要的字段或列表项。保留原有档位、描述和其他模型，避免重复条目。
   速度与思考等级的 JSON 示例见 [references/model-catalog.md](references/model-catalog.md)。
4. 若需要启用模型目录，在配置的正确作用域写入绝对路径。顶层键应位于第一个 `[table]` 之前，避免误写到
   provider、profile 或其它 section 内；已有同名键时就地更新。
5. 如果配置在操作期间被插件或 CC Switch 改写，重新读取当前版本，再合并目标字段。
   不用旧备份整份覆盖新配置。只有复现出切换会丢配置时，再排查实际生成配置的来源。

现有 `additional_speed_tiers: ["fast"]` 是另一字段。已验证版本从 `service_tiers` 提供 Ultrafast，
不要未经 schema 验证就向 `additional_speed_tiers` 填入 `ultrafast`。

官方模型的开通条件变化时，查看
[速度文档](https://learn.chatgpt.com/docs/agent-configuration/speed) 和
[模型文档](https://learn.chatgpt.com/docs/models)。自定义 provider 的实际支持以其接口或验证结果为准。
补本地声明可以恢复菜单；它不能授予服务端权限或证明推理已经加速。

## 验证与交付

- 解析修改后的 TOML、JSON，并对照备份检查语义差异仅限目标字段。
- 对比修复前后的 `model/list`。预期档位应出现在 `serviceTiers[].id`，预期等级应出现在
  `supportedReasoningEfforts[].reasoningEffort`，默认等级应属于支持列表。
- 可以先用 `--catalog <candidate.json>` 验证候选目录。该参数只影响诊断子进程；写入正式配置后，
  必须再运行一次不带 `--catalog` 的检查，确认持久配置生效。
- 说明改动文件、验证到的可选项，以及是否还需重载窗口。区分“元数据验证通过”“界面已确认”
  和“服务商实际执行已确认”，只报告实际完成的部分。

回退时恢复本次改变的字段；若期间发生其他修改，按当前文件合并，保留用户后续选择。
