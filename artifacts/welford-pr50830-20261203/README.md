# Welford PR50830 当前结果快照

2026-12-03 两版75项性能结果已完成；精度和12项复测仍在执行。
`status.json` 标明快照时间、精确提交、覆盖范围和未完成项。
`comparison.csv` 保留每版自己的 eager、compiled、5%阈值结果、跨版差距和原始波动标记。
`analysis/` 保存已核验的源码、获胜IR和PMU分析文字。

全量原始日志、profiler、生成代码/IR、源码快照和压缩包保留于项目外：
`<workspace>/tmp/welford/compare-pr50830-20261203`。
从该目录的 `HANDOFF.private.md` 取得实际远程路径与运行任务信息。
此目录不包含原始 trace、二进制缓存或原始证据压缩包。
