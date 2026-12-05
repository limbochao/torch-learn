# 26.51201.41126 模型目录

仅在 `model/list` 缺少预期能力或配置入口丢失时修改模型目录。
元数据完整而菜单缺失时，转到 [UI 过滤修复](extension-ui.md)。

## 字段映射

| 含义 | 目录 JSON | app-server `model/list` | 配置中的选择 |
| --- | --- | --- | --- |
| 可选速度 | `service_tiers` | `serviceTiers` | `service_tier` |
| 可选推理等级 | `supported_reasoning_levels` | `supportedReasoningEfforts` | `model_reasoning_effort` |
| 默认推理等级 | `default_reasoning_level` | `defaultReasoningEffort` | 可被显式选择覆盖 |
| 默认速度 | `default_service_tier` | `defaultServiceTier` | 可被显式选择覆盖 |

以下是已观察到的 GPT-6.2 Sol 字段片段，不能替代完整模型记录，也不代表其他模型的能力：

```json
{
  "slug": "gpt-6.2-sol",
  "service_tiers": [
    {"id": "priority", "name": "Fast", "description": "Faster responses"},
    {"id": "ultrafast", "name": "Ultrafast", "description": "The fastest available responses"}
  ],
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

`priority` 显示为 Fast，`ultrafast` 为速度档位，`ultra` 为推理等级。客户端另外提供 Standard。
本版本由 `service_tiers` 提供速度选项；保留原有 `additional_speed_tiers`，无需向其中填 `ultrafast`。
默认 `low` 仅为记录示例，修复缺失等级时保留原默认值和当前选择。

## 目录和配置入口

1. 先备份并确认实际配置来源。优先修改 `model_catalog_json` 指向的用户维护目录。
   若无独立目录，可从当前可信目录或缓存提取完整 `models` 数组，保存为 `{"models": [...]}`。
   不把仅修改 `models_cache.json` 当作持久修复。
2. 按精确 `slug` 只补缺少的条目，保留其他字段和模型，避免重复档位或等级。
3. 顶层配置入口使用绝对路径：

   ```toml
   model_catalog_json = "/absolute/path/to/model-capabilities.speed.json"
   ```

   新增顶层键应位于第一个 `[table]` 前，避免误落入 provider/profile section。
   修改前再次读取配置，防止插件或 CC Switch 刚重写了文件；合并目标字段，不整份恢复旧配置。
4. 可以用诊断脚本的 `--catalog <candidate.json>` 检查候选目录，但该参数只作用于临时子进程。
   正式配置写入后再运行不带该参数的检查，确认 `serviceTiers[].id` 和
   `supportedReasoningEfforts[].reasoningEffort` 正确，默认等级在支持列表中。

用户仅要求恢复选项时，不同时修改 `model_reasoning_effort` 或 `service_tier`。
若已保存 `max`，但客户端过滤后的支持列表或启用集合没有 `max`，选择可能退回模型默认等级。
改变 `default_reasoning_level` 不能解决本版本的 Max 可见性过滤。
