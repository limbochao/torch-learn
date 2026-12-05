# 26.51201.41126 UI 过滤修复

本文只描述 `openai.chatgpt 26.51201.41126` 的当前修复方式。
以下模块 ID、chunk ID 和函数名来自该版本实际安装产物；文件哈希由运行中的 HTML/runtime 解析。
不通过目录里任意同名 chunk 判断生效版本，因为本地修复后可能保留多个资源副本。

## 代码位置与判断

| 位置 | 用途 | 修复或检查 |
| --- | --- | --- |
| async chunk `808178`，`ipV4.U` | 决定速度菜单是否有访问条件 | 接受 `apikey` 或 `requiresAuth === false` |
| async chunk `620631`，`G4w3.q` | 查询速度访问条件 | 空 authMethod 时读取 `account/read` |
| `out/extension.js`，`U3e.readServiceTier` | host 读取当前服务档位 | 接受 `apiKey` 或 `requiresOpenaiAuth === false` |
| async chunk `868997`，`Q3tq.pN` | 全局启用的推理等级集合 | 本地分支加入 `max` |
| async chunk `31059`，`WPra.r` | 本地启用等级的默认数组 | 没有 `max`，是该版本缺失选项的来源 |
| async chunk `620631`，`Xvtr.a` | 按模型能力和启用集合过滤 | 使用修复后的全局集合 |
| async chunk `212434`，`cyhU` | 最终菜单再次过滤推理等级 | 同样检查 `Q3tq.pN` 中是否启用 |
| async chunk `212434`，`hI9J.MW` | 切换模型时保留或回退推理等级 | 选择 Max 必须同时在支持列表和启用集合内 |

对压缩代码用 `rg -l` 定位文件，再截取短片段或用 Node VM 提取模块函数，避免输出整行 JS。

## Fast / Ultrafast

已观察到自定义 provider 直接携带 bearer 的状态为：

```text
account/read: account = null, requiresOpenaiAuth = false
前端 auth state: authMethod = null, requiresAuth = false
configRequirements/read: requirements = null
model/list: serviceTiers 包含 priority 和 ultrafast
```

不能只给 `authMethod === "apikey"` 添加分支；空 authMethod 同样可能是有效的自定义 provider。
三个位置使用的字段不同：前端是 `requiresAuth`，account RPC 是 `requiresOpenaiAuth`；
前端 API key 类型是 `apikey`，host account 类型是 `apiKey`。

补丁的最终逻辑为：

1. `ipV4` 保留已有登录类型分支，额外接受 `apikey` 或明确的 `requiresAuth === false`。
2. `G4w3` 保留已有登录类型，额外接受 `apikey`。若 authMethod 为空，则调用 `account/read`，
   仅在 `requiresOpenaiAuth === false` 时继续；其他未识别类型保持不可用。
3. `U3e` 额外接受 account 类型 `apiKey` 或 `requiresOpenaiAuth === false`，
   让 host 也能读取和保留服务档位。

三者之后继续走已有模型能力与 `configRequirements/read`，不替换成“总是允许”。
`eWgO.W6` 负责 `featureRequirements.fast_mode` / `ultrafast_mode` 以及
`supportsIndependentSpeedModes`；保留它可以继续遵守管理员的速度限制。

## Max

`WPra.r` 的本地默认值为：

```javascript
["low", "medium", "high", "xhigh", "ultra", "persistent"]
```

模型目录包含 Max，但默认启用集合没有它。`Xvtr` 和 `cyhU` 都会检查此集合；
`hI9J.MW` 也以它判断切换模型时是否保留 Max。
因此修复位于 `Q3tq.pN` 的本地偏好分支：

```javascript
new Set([...(0,h.CN)(e,a.KYW.enabledReasoningEfforts),"max"])
```

已登录 ChatGPT 账号的云端偏好分支保持原逻辑。此补丁持续启用本地 Max 可见性；
最终选项仍须属于目标模型支持列表，不能让不支持 Max 的模型获得 Max。
不修改各模型默认等级，也不修改当前 `model_reasoning_effort`。

本版本 `FQih.eE` 和 `dl1g.n` 已认可 `max`，无需再改枚举。
`ultra` 的 `includeUltraReasoningEffort` 是另一条过滤条件，不应为了修复 Max 一并改写。

## 应用补丁与刷新缓存

`scripts/patch_picker.py` 只支持这个版本，默认预览，`--apply` 才写入。
它对每个改动检查“原始锚点唯一”或“最终补丁已存在”，匹配失败则在任何写入前报错。
对已修复资源再次执行不会生成新副本，也不会累积重复分支。

补丁按以下依赖关系更新资源：

```text
webview/index.html
  -> assets/348410.<hash>.js
     -> assets/async/<chunk-id>.<hash>.js
```

修改 async chunk 后，按内容 SHA-256 的前 10 位生成新文件名，更新 runtime 中对应 ID 的映射；
runtime 同样生成新文件名，最后改 HTML 入口。不会删除旧资源，回退依据仓库外备份中的 manifest。

`out/extension.js` 的 HTML 缓存不会因磁盘变更自动失效。完成后执行 `Developer: Reload Window`，
不能以独立 app-server 的正确输出代替旧窗口已加载新 JS 的证据。

## 验证边界

`scripts/verify_picker.mjs` 从当前 HTML/runtime 加载实际模块，用受控依赖验证：

- 自定义 provider 无需 OpenAI 登录、API key、ChatGPT 三种状态可通过速度入口。
- 未登录且仍要求认证的状态不可通过，管理配置仍能关闭速度档位。
- 同时执行模型过滤、最终菜单谓词和选择逻辑，Max 可见且选择后不回退。
- 不支持 Max 的模型仍无 Max，ChatGPT 云端偏好不被本地补丁改写。
- 从 `U3e` 提取的 host 回调同样处理 API key 与无需认证的自定义 provider。

这些检查覆盖实际函数的逻辑，尚不构成浏览器渲染或服务端执行的证明。
界面显示应在重载后确认，交付时如实说明实际完成的验证层次。
