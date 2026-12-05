---
name: vscode-codex-model-picker-repair
description: >-
  Repair missing Fast/Ultrafast speed options and Max reasoning in VS Code Codex 26.51201.41126.
  适用于该版本自定义 provider 的模型目录丢失、速度选项被登录状态过滤，以及 Max 不显示或选择后回退。
  包含元数据诊断、界面补丁和缓存刷新；不用于开通服务商权限或推理性能调优。
---

# VS Code Codex 模型选项修复

本 skill 只维护当前验证版本 **`openai.chatgpt 26.51201.41126`**，产物为 Linux x64 remote extension。
先确认实际运行版本；其他版本需要重新分析并更新本 skill，不套用此版本的压缩代码补丁。
用户已要求修复时，直接在授权范围内备份、修改和验证。

修复涉及两层：app-server 返回的模型能力，以及插件决定哪些能力能进入菜单的过滤逻辑。
`model/list` 正确不能证明界面已修好。本版本的速度修复覆盖三处登录状态判断；
Max 修复位于全局 `enabledReasoningEfforts`，让模型列表和最终菜单使用相同的启用集合。

## 1. 确认运行环境和有效配置

- 从运行中 Codex 进程的 executable 确定 extension 目录，读取 `package.json` 核对版本。
  常见目录是 `~/.vscode-server/extensions/openai.chatgpt-*` 或 `~/.vscode/extensions/openai.chatgpt-*`；
  目录名排序不能证明哪个正在运行。Remote SSH / WSL 的配置应在实际 extension host 环境读取。
- `$CODEX_HOME` 未设置时使用 `~/.codex`。关注 `model`、`model_provider`、`model_catalog_json`、
  `service_tier`、`model_reasoning_effort`、profile，并用 `config/read` 确认生效值。
- 只输出目标字段和目标模型。完整 TOML 可能有凭证，模型记录可能包含长提示词，
  不打印完整配置或模型记录，不将其复制到仓库。配置备份放在仓库外并限制访问权限。

使用插件自己的 binary 运行诊断：

```bash
python3 <skill-dir>/scripts/inspect_model_picker.py \
  --codex <extension-dir>/bin/linux-x86_64/codex \
  --cwd <workspace-dir> \
  --model gpt-6.2-sol
```

`--model` 可重复，`--provider` 可指定会话 provider。脚本启动临时 app-server，读取
`config/read`、`account/read`、`configRequirements/read` 和 `model/list`，只输出相关字段，退出时清理子进程。
不创建会话或发起推理；app-server 仍可能刷新自身缓存和日志。独立进程反映磁盘配置，不能代表已有窗口状态。

## 2. 按证据修复模型能力和 UI

| 证据 | 处理 |
| --- | --- |
| `model/list` 缺速度或推理等级 | 按 [模型目录](references/model-catalog.md) 修复声明与配置入口 |
| JSON 有声明，`model/list` 缺失 | 核对实际目录、provider、profile、启动参数和配置是否被重写 |
| 模型能力完整，速度菜单缺失 | 检查三个登录状态过滤点以及 `configRequirements/read` |
| 速度恢复，Max 仍缺失 | 修复全局启用集合；只改 `Xvtr` 模型过滤仍会在菜单中被再次过滤 |
| 等级可见，选择后回退 | 检查保存值、模型支持列表、启用集合及 `hI9J.MW` 的选择结果 |

Fast 对应 `priority`，Ultrafast 对应 `ultrafast`；`ultra` 是推理等级。
声明可选项时保留当前模型、速度、推理等级和默认值。详情见
[模型目录](references/model-catalog.md)。

当前自定义 provider 的已观察状态是 `account: null`、`requiresOpenaiAuth: false`，
前端 `authMethod: null`、`requiresAuth: false`。不能把所有自定义 provider 都假设成 `apikey`。
补丁允许 API key 或明确不要求 OpenAI 登录的状态继续检查速度能力，保留管理配置中的速度限制。

执行 UI 修复前阅读 [当前版本的过滤点与验证](references/extension-ui.md)，然后预览补丁：

```bash
python3 <skill-dir>/scripts/patch_picker.py \
  --extension <active-extension-dir> \
  --node <node-executable>
```

脚本校验版本和代码锚点，检查 JS 语法，默认不写文件。匹配后加 `--apply` 执行。
已授权修复时无需为这一步再次请求许可。Node 不在 PATH 时使用 VS Code server 自带的 `node`。

脚本修复 `ipV4`、`G4w3`、`U3e` 的速度过滤和 `Q3tq.pN` 的本地 Max 启用集合；
不会给不支持 Max 的模型添加能力，也不会修改 ChatGPT 账号的云端推理偏好。
该本地补丁会持续将 Max 纳入可见集合。若用户以后要求隐藏 Max，应撤销这项补丁。

补丁会在 Codex 配置目录的 `backups/` 中保存原文件和 manifest，为变更后的 async chunk 生成新哈希文件名，
更新 runtime 映射，再更新 HTML 入口。匹配失败时停止写入并检查实际代码，不做宽泛的字符串替换。

## 3. 验证和交付

1. 如果改过模型目录或配置，解析 TOML/JSON、核对目标差异，再运行不带 `--catalog` 的诊断，
   确认正式配置返回预期速度和推理等级。
2. 用 [verify_picker.mjs](scripts/verify_picker.mjs) 执行插件实际模块，验证速度过滤、Max 菜单和选择：

   ```bash
   <node-executable> <skill-dir>/scripts/verify_picker.mjs <active-extension-dir>
   ```

   脚本从当前 HTML/runtime 找到实际资源；使用合成模型和受控状态，不读取凭证、不发起推理。
   它也检查管理配置仍可禁止速度选项，以及未支持 Max 的模型不会被加上 Max。
3. 执行 `Developer: Reload Window` 后打开目标模型菜单。extension host 缓存了 HTML，
   仅改磁盘文件或关闭侧栏不能保证旧窗口已加载补丁。若无法操作界面，明确请用户重载并确认。
4. 分别报告元数据、实际 UI 函数验证和用户界面确认的结果。函数验证不等同于已看见菜单，
   本地声明和 UI 补丁也不证明服务商已执行相应速度或推理等级。

回退时按补丁 manifest 恢复原 HTML/runtime/chunk 与 host 文件；文件若有后续改动，先核对差异。
模型目录和配置按字段回退，不整份覆盖用户后续选择。扩展更新会替换安装产物，届时重新核对运行版本。
