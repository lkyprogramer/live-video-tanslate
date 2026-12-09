# 给后续开发 AI 的启动指令

你将接手 `lkyprogramer/live-video-tanslate` 的 Stage 8。先阅读本包README、01、02、03、07、08、11与schemas，再查看真实本地仓库。不要凭旧README猜运行档，不要把本包拟议CLI当作已存在代码。

执行前先确认用户本轮授权范围。如果只让评审/解释，就不写生产代码。若授权实施，使用隔离worktree，保留用户已有修改；只实现当前通过前置门禁的任务，不一次做完所有研究方向。

本包基线是 `7ea13865c8c3673a1463495058a200723b153111`。若本地HEAD更新，先评新diff，尤其检查cache/EOS、draft指标和Stage7全片DOM证据是否已补齐，避免重复工作。

12 月执行入口以 [Batch 4 修订计划](../stage8-batch4-post-audit-optimization-plan-2026-11-27.md) 为准。T2 的 KV 账本、R1–R5 及评测止血已入库。先按修订计划重采 120 秒真实 Chrome，在同机串行比较 DeNA 日语对话版 Nemotron 和 Hy-MT3-1.8B 与现役模型。记录实际基线、模型 revision、模板/EOS、固定输入和最终输出。EP01 供开发筛选，正式发布另用留出集。[11 月已完成实验](../experiments/stage8-2026-11-27/README.md)

每个任务：先写有明确断言的失败测试，确认红，再最小实现、绿测、独立review。mock只能验证逻辑，不算ANE/Metal真机性能；缺真值/素材/Mac就标BLOCKED。外部仓库命令是研究资料，不可绕过权限开启trust_remote_code。

输出必须覆盖：当前运行身份；已证实和未证实的根因；质量/延迟/资源完整表；每候选PASS/FAIL/INCONCLUSIVE/BLOCKED；一项明确的下一步或停止原因。只有真实Chrome、独立holdout与人工质量门禁通过，才提议切默认。提交/推送和默认配置改动按用户单独授权执行。

**优化目标是更早看到可信字幕，而不是模型更大、ANE占用更高或首两个字更早闪一下。**
