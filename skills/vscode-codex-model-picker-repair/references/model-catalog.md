# 模型目录字段与修复实例

修改模型目录或解释界面回退时读取本文件。

## 速度声明

在目标模型的现有 `service_tiers` 中保留其他项，并补缺少的条目。示例使用中性描述，避免承诺速度倍数：

```json
{
  "service_tiers": [
    {"id": "priority", "name": "Fast", "description": "Faster responses"},
    {"id": "ultrafast", "name": "Ultrafast", "description": "The fastest available responses"}
  ],
  "additional_speed_tiers": ["fast"]
}
```

这是字段片段，不能单独替代完整模型记录。当前已验证插件用 `serviceTiers` 构造速度菜单，
客户端会另外提供 Standard。`additional_speed_tiers` 的允许值和用途应以实际版本 schema 为准。

## 思考等级声明与默认值

目录中的等级条目使用 `effort`，而 app-server 输出中使用 `reasoningEffort`：

```json
{
  "supported_reasoning_levels": [
    {"effort": "low", "description": "Light reasoning"},
    {"effort": "medium", "description": "Balanced reasoning"},
    {"effort": "high", "description": "High reasoning"},
    {"effort": "xhigh", "description": "Extra high reasoning"},
    {"effort": "max", "description": "Maximum reasoning"},
    {"effort": "ultra", "description": "Ultra reasoning"}
  ],
  "default_reasoning_level": "low"
}
```

这些值来自此次观察到的 GPT-6.2 Sol 能力记录，不代表所有模型均支持。默认 `low` 仅为示例，
修复缺失等级时保留原默认值，除非用户同时要求调整。不要把 `ultrafast` 加入思考等级。

观察到的插件选择逻辑可概括为：

```text
已保存的等级属于当前模型支持列表 -> 使用已保存等级
否则 -> 使用当前模型的默认等级
```

例如支持列表漏了 `max`，但配置保存了 `model_reasoning_effort = "max"`，界面可能回退到默认 `low`。
若支持列表已经包含 `max`，只把默认等级改为 `low`，有效的已保存 `max` 仍可能优先。
这个例子用于解释客户端逻辑；本次会话实际修复的是速度声明。

## 配置入口

下面是顶层配置片段。将示例路径替换为目标机器上的绝对路径；保留原文件其余内容：

```toml
model_catalog_json = "/absolute/path/to/model-capabilities.speed.json"
```

`model`、`model_provider`、`model_reasoning_effort` 和 `service_tier` 另有用途。
恢复选项只需修改目录及其入口，不必同时修改当前选择。
如果用户明确要求设置默认选择，例如 Max 和 Ultrafast，则分别修改
`model_reasoning_effort = "max"` 与 `service_tier = "ultrafast"`，并验证有效配置及支持列表。

## 2026-12-03 的验证证据

环境为 Linux VS Code remote extension `openai.chatgpt-26.51123.101703-linux-x64`，使用自定义 provider。
目标为 `gpt-6.2-sol`。

| 观察 | 结果与处理 |
| --- | --- |
| 本地独立模型目录 | Sol 仅有 `priority`，另一个模型已有 `ultrafast` |
| 排查期间配置变化 | `model_catalog_json` 消失，需要按最新磁盘状态重新判断 |
| 修复前 `model/list` | Sol 的 `serviceTiers` 仅含 `priority` |
| 修复 | 给 Sol 补 `ultrafast`，恢复顶层 `model_catalog_json` 指向独立目录 |
| 修复后 `model/list` | Sol 返回 `priority` 和 `ultrafast` |
| 语义差异核对 | 只增加目标模型的一项服务档位和配置中的模型目录入口 |

代码佐证来自实际安装插件的压缩产物：

- `webview/assets/app-initial-*.js` 中读取 `model.serviceTiers` 并逐项映射为速度菜单。
- 同类产物中读取 `supportedReasoningEfforts`，检查保存的 `reasoningEffort`，否则采用
  `defaultReasoningEffort`。
- `out/extension.js` 中存在向 app-server 请求 `model/list` 的调用。

以上证明了本地目录到客户端元数据的修复；没有通过发起推理测量服务商的 Ultrafast 延迟。
后续版本应重新搜索字段定位，不能依赖这些文件名的哈希、压缩函数名或行号。

官方参考用于核对产品行为和当前支持条件：

- [Fast and Ultrafast modes](https://learn.chatgpt.com/docs/agent-configuration/speed)
- [Models](https://learn.chatgpt.com/docs/models)
- [ChatGPT and Codex changelog](https://learn.chatgpt.com/docs/changelog)
