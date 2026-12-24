# 实时字幕重置与右侧音频验证（EP01 及两份独立视频）

2026-12-19 · Apple M1 Pro（10 核 CPU、16 核 GPU、32 GiB）· macOS 26.7.2 · Chrome 159.0.8154.108 · 开发基线 `4a5a2eb`

**拖动和切源的终态丢失已修复。** 同流程复跑从原来的 162 条可见、4 条缺终态变为 160 条可见、0 条缺失。**已到达的右侧音频可以纠正「冷冻库」并保留开场的参加意图，但中文只说成「嗯，我去，我也会。」。** 字幕生命周期修复已写入工作树。右音频候选保存在独立实验目录，默认翻译档继续使用原配置。

## 已显示的字幕怎样结束

上次 EP01 的 10 分钟交互记录有 162 条可见字幕，只有 158 条在原连接收到终态。按会话逐条复算，缺失的 `(epoch, seq)` 是 `(23, 11)`、`(40, 4)`、`(55, 10)`、`(57, 5)`。其中一条是流式定稿，三条是预览。四条的服务端 trace 均记录了断连时无法送达。扩展在播放器状态变化时直接关闭 WebSocket，失去了接收最后一帧的机会。[旧记录逐条核对](../p0/evidence/stage8-reset-right-20261219/chrome/baseline_causal_audit.json)

现在，内容脚本先清屏并拒绝旧播放器状态的更新。扩展停送旧 PCM，通过原 WebSocket 发送 `cancel`。服务端停止旧任务，对尚未定稿的已发送序号下发 `caption_discard(reason=cancelled)`。在途且已成功写入的终态仍有效。引擎释放会话后回复 `finished`。扩展只让此时最新的播放状态重连。真实断网、客户端超时关闭、单纯清除 DOM 都不能算收到终态。[协议合同](subtitle-backend-contract.md) · [网关并发与真实 WS 测试](../engine/tests/test_gateway_reset.py) · [扩展切换测试](../extension/test/activation.test.ts)

### 真实 Chrome 的定向交互

启动生产引擎和诊断版扩展，播放 EP01 原片。脚本在浏览器画面已显示流式预览时读取其文本和身份，立即触发操作。下表从实际操作开始计时。清除时间取下一次动画帧观察到旧字幕消失的时刻，“首条新字幕”包含实际播放、说话、分段、推理和渲染时间。[运行清单与设备信息](../p0/evidence/stage8-reset-right-20261219/chrome/manifests/targeted_preview_120s.json) · [原始动作](../p0/evidence/stage8-reset-right-20261219/chrome/targeted_preview_120s/interactive_events.jsonl) · [逐条因果核对](../p0/evidence/stage8-reset-right-20261219/chrome/targeted_preview_120s_causal_audit.json)

| 实际操作 | 旧预览（epoch / seq） | 旧字幕从画面移除 | 收到旧 WS 撤销 | 新会话就绪 | 首条新字幕可见 |
| --- | --- | ---: | ---: | ---: | ---: |
| 拖动 | 偶尔就不见面了。（2 / 3） | 3.3 ms | 2.7 ms | 41.9 ms | 3.020 s |
| 切源 | 偶尔让我见见你一面吧。（4 / 3） | 2.9 ms | 4.8 ms | 77.7 ms | 1.919 s |

该次播放共有 **35 条可见字幕**。33 条收到合法 EOS 终稿并上屏，2 条收到显式撤销，旧字幕没有重新出现。两次都能在 Chrome Network 看到同一请求依次发出取消、收到原序号撤销、收到结束确认。清屏与回包相差数毫秒，动画帧可能在回包前后采样。正式门禁同时核验扩展收包和网络记录，保留各自时钟上的事件顺序。[原始 Network 记录](../p0/evidence/stage8-reset-right-20261219/chrome/targeted_preview_120s/websocket_lifecycle.jsonl) · [正式验收实现](../p0/stage8_eval/aggregate.py)

### 原 10 分钟交互复跑

用同一 EP01、冻结的引擎和扩展运行 **605.3 秒**。暂停、恢复、普通拖动、连续拖动、切源各 4 次。33 个就绪会话全部在各自的连接收到取消确认。**160 条可见字幕中，158 条以真实 EOS 定稿并上屏，2 条显式撤销，缺失、重复、旧字幕重显均为 0。** 将同一个正式门禁反向用于旧数据，原来的 4 条仍判失败。两次播放中用户动作碰到待定字幕的次数不同。[正式门禁三组结果](../p0/evidence/stage8-reset-right-20261219/validation/visible_terminals.json) · [20 次交互审计](../p0/evidence/stage8-reset-right-20261219/chrome/interactive_10m_causal_audit.json)

32 次取消之后有下一会话就绪，其中 15 个新会话在下一次操作前有可见字幕，17 个在出字前再次被切换。末次取消是测试结束。服务端 RSS 峰值 2,396 MiB，574 次内存压力采样均正常，swap 增量为零。播放器切源会重置视频帧计数，这次复验不提供整段掉帧率。[逐次切换耗时与缺测原因](../p0/evidence/stage8-reset-right-20261219/chrome/interactive_10m_reset_timings.json) · [实机摘要](../p0/evidence/stage8-reset-right-20261219/chrome/interactive_10m/chrome_run_summary.json)

## 已经收到的右侧音频怎样验

两个保护点分别是约 25 秒的「我会去／我来开车」，以及约 643 秒的「再这样下去会被自卑感压垮」。第一处日文参考为「行くよ 私 運転だから」，原片中文字幕为「会啊 那天由我开车」。按用户要求另外核对「我也去」是否逐字出现在真实中文，以及译文是否保留第一人称参加和随后开车的意思。第二处日文参考明确是「劣等感」。「冰柜」变为空白仍算漏译。[参考字幕编号和时间](../p0/evidence/stage8-reset-right-20261219/asr/replay_plan.md)

将每个强切的音频归属固定在原来的开始与结束样本，右侧最多取 320 ms。识别人声的检查只看归属区间，结束点及之后发射的 token 不计入本句。历史筛查以最后一条已完成的 PCM 消费记录为界，错词窗口当时可见 **186 ms**。产品在处理当前 64 ms 音频包时就可能触发分段，这个包也已到达。下文分别标明两种水位。右侧发音既可能改变本句的词，也可能把下一句「運転」的首字挤进上句。[冻结的取样、选择与验收规则](../p0/evidence/stage8-reset-right-20261219/asr/criteria.md)

| EP01 已捕获窗口 | 0 ms | 80 ms | 160 ms | 最长可用右窗 |
| --- | --- | --- | --- | --- |
| 约 643 秒，省略共同前缀「このままだと」 | 冷凍庫 | 冷凍感 | 劣等感 | 186 ms 和 250 ms 均为「劣等感」 |
| 约 25 秒，一次开场捕获 | うん行くよ私も | うん行くよ私うん | うん行くよ私運 | 320 ms 为「うん行くよ私運」 |

**固定使用最长右窗会损害其他台词。** 在两次整集和三次短播的 15 个合格窗口上，原始筛查中有两个本来非空的口语片段会变为空。开发时比较了投票及距切口一帧的规则，最终冻结为两帧（160 ms）。仅在两读均非空、共享原生 token 前缀、出现真实替换、两侧首个分歧均距句末至少两帧时采用右读。单纯增加或删除后缀时保留原识别。每个实际触发的段最多追加两次识别，不等未来音频。阈值来自 EP01，外片不参与选择。[原生识别与 token 时刻](../p0/evidence/stage8-reset-right-20261219/asr/screen_results.jsonl) · [冻结选择代码](../p0/evidence/stage8-reset-right-20261219/asr/candidate_policy.py) · [候选与对照源码指纹](../p0/evidence/stage8-reset-right-20261219/asr/candidate_receipt.json)

在 15 个窗口内规则只替换了「冷凍庫」，其中有四个窗口来自同一句开场对白的重复采集。计入触发包后，6 个窗口有更多右侧样本，重算这 6 个窗口的选择均相同。在保留原会话历史的真实 Hy 组件测试里，两种读法均有 14/15 个有效 EOS 中文，另一个空识别留在分母。数字对照「两小时」两边一致。新一轮 EP01 交互中的 33 个会话只有一个合格窗口，它也来自同一句开场对白。[筛查逐窗结果](../p0/evidence/stage8-reset-right-20261219/asr/candidate_screen_results.jsonl) · [真实翻译组件输出](../p0/evidence/stage8-reset-right-20261219/asr/translation_results.jsonl) · [两种水位的原始记录](../p0/evidence/stage8-reset-right-20261219/asr/trigger_frame_receipt.json)

### 从原声音频送到真实 WebSocket

这里的对照使用同一强切复核，只切换是否允许右侧音频替换原识别。先试 635.776–657.472 s 的短片，重启 VAD 让去重边界偏移 128 个样本，主识别直接给出「冷凍庫」，没有触发空识别复核。这个反例也说明，右侧策略目前无法修复主识别非空的同类错误。将起点前移至 **589.120 s** 后，68.352 s 的原始捕获恢复了原整集连续三段的开始、结束和去重边界。两臂都用这 1,068 个相同的原始音频帧跑完识别、翻译和真实 WebSocket。[原分段复现回执](../p0/evidence/stage8-reset-right-20261219/asr/vad_origin_receipt.json) · [短截取真实反例](../p0/evidence/stage8-reset-right-20261219/asr/ws_owned_only/late_noun_context.ws.jsonl)

在可复现的名词段，基准收到「照这样下去的话，冷冻库」，候选收到「照这样下去的劣等感」。两条均以真实 EOS 完成。候选使用已到达的 **250 ms** 后文，单次右读耗时约 **46 ms**，等待新增样本为 **0**。下一段日文仍以「感で…」开头，与上句末尾的「感」重复。后一句中文为「因为快要被这种感觉压垮了……」。名词已纠正，跨句读起来仍生硬。[基准模型与 WS 对照](../p0/evidence/stage8-reset-right-20261219/asr/ws_owned_reproducing/model.jsonl) · [候选模型与 WS 对照](../p0/evidence/stage8-reset-right-20261219/asr/ws_right_candidate/model.jsonl)

两臂这 30 条终稿的序号和音频范围全部对应。受翻译历史影响，除了第 24、25 条，后面两条的中文措辞也发生了变化，例如「坏同学的事」变成了「关于那些不行的同学的事」。名词段从切口到客户端收到终稿为 **607 → 623 ms**，这是同一台词的一对观测。旧 15 窗的组件筛查中，双读耗时合计 P50 约 110 ms，最长约 183 ms，包含一个产品会因首次复核为空而跳过右读的窗口。[基准逐条 WS](../p0/evidence/stage8-reset-right-20261219/asr/ws_owned_reproducing/late_reproducing_context.ws.jsonl) · [候选逐条 WS](../p0/evidence/stage8-reset-right-20261219/asr/ws_right_candidate/late_reproducing_context.ws.jsonl)

**「我也去」只得到部分保护。** 在同一开头原音的真实 WS 中，候选拒绝了带下一句残字的「うん行くよ私運」，保住「うん行くよ私も」。基准和候选收到的中文都为「嗯，我去，我也会。」。紧接着两边都收到「因为是开车，啊，这样啊。」。第一人称要去和开车的意思都在，中文没有自然地连成「我也去」。四次旧捕获的真实 Hy 对照中，逐字命中为 **0/4**。[开头基准 WS](../p0/evidence/stage8-reset-right-20261219/asr/ws_owned_only/opening120.ws.jsonl) · [开头候选 WS](../p0/evidence/stage8-reset-right-20261219/asr/ws_right_candidate/opening120.ws.jsonl)

片头 **55.055–82.583 s** 的 27.528 秒纯配乐也随原音完整回放。按原始波形偏移对齐，基准和候选在该区间的 ASR、MT、WS 预览和终稿均为零。本轮实际覆盖了 EP01 标注的 17 个纯配乐区间中的 1 个。[回放检查与时间基准](../p0/evidence/stage8-reset-right-20261219/asr/replay_plan.md)

## 独立网上片源

候选冻结后另取两个与 EP01 无关的真实视频。下载、规范化字幕、浏览器兼容转码和原始来源资料合计 50,031,813 字节（47.7 MiB）。两份视频均已完整解码校验。原媒体保存在本地证据目录。测试时识别器只接收音频，参考字幕不进入识别、选词或翻译。

| 来源 | 体裁与时长 | 独立参考 |
| --- | --- | --- |
| 东京外国语大学日语模块第 8 课 | 两位演员在书店订书，50.33 s | 原页面提供 16 句对时的日文与中文，含书名、未税价 6,500 日元及含税价 6,825 日元。[大学原课](https://www.coelang.tufs.ac.jp/ja/zh/dmod/class/zh_08.html) · [本地素材回执](../p0/evidence/stage8-reset-right-20261219/external/tufs-bookstore/receipt.json) |
| 长崎和平祈念仪式现场致辞 | 现场发言、钟声和音乐，87.51 s | Commons 原始日文字幕含 11 条，用官邸发布的中日文稿对齐实际讲话的 4 个段落，部分画面带烧录日文。中文的时间来自对应日文段落，可用于段级比较。[Commons 视频与许可](https://commons.wikimedia.org/wiki/File:長崎原爆犠牲者慰霊平和祈念式典_高市総理.webm) · [官方中文稿](https://zh.kantei.go.jp/cn/105/statement/202608/09nagasaki.html) · [本地素材回执](../p0/evidence/stage8-reset-right-20261219/external/nagasaki/receipt.json) |

两组分别取整片，以解码后的固定 PCM 按 64 ms 原速发送到真实服务。A 是修复重置后的默认配置，B 是在 EP01 上冻结的强切复核与右侧音频候选。A/B 比较反映这套配置的综合效果。要单独量出右音频的贡献，还需要在确实采用右读的外片上增加同配置、仅复核归属区间的对照。两站均有独立于本系统的出版译文，未注明具体翻译制作流程。[书店预注册清单](../p0/evidence/stage8-reset-right-20261219/holdout-eval/bookstore-manifest.json) · [长崎预注册清单](../p0/evidence/stage8-reset-right-20261219/holdout-eval/nagasaki-manifest-v2.json)

### 外片同音频 A/B 结果

两片合计每臂 43 条有效 EOS 终稿全部经 WS 送达。A、B 的 43 条中文和音频范围逐条相同。共有 5 个含重叠且主识别为空的片段，其中符合本候选强切条件的为 0，归属区间复核、右读、采用右读也均为 0。这组实测提供了默认路径的跨源对照，右音频在新台词上的效果仍需有实际触发的外片检验。[配对、时间及逐条一致性](../p0/evidence/stage8-reset-right-20261219/holdout-eval/pair-summary.json)

| 外片 | 每臂有效 EOS / MT 尝试 | 已交付日文 CER，两臂相同 | 中文已交付 chrF2 固定单元均值，两臂相同 | 音频段末到收齐终稿 P50 / P95，A → B |
| --- | ---: | ---: | ---: | --- |
| 书店双人对话 | 18 / 18 | 12 / 143 字，8.39% | 30.52 / 100（16 句，15 句分到终稿） | 269 / 442 → 264 / 434 ms |
| 长崎现场致辞 | 25 / 25 | 34 / 243 字，13.99% | 21.56 / 100（4 段，4 段均分到终稿） | 422 / 784 → 443 / 778 ms |

CER 使用仓库日文归一化规则，保留遗漏与插入。中文按时间重叠最大的参考单元归属，每条终稿只分配一次，空单元仍计入 `delivered` 的分母。chrF2 是字符匹配分数。独立的原始、有效和交付三种口径均有记录。每臂只跑一次，毫秒差不能证明候选更快。长崎的中文参考是段级时间，表中延迟统一以音频段的结束位置为起点。[书店候选三层指标](../p0/evidence/stage8-reset-right-20261219/holdout-eval/bookstore-B.json) · [现场致辞候选三层指标](../p0/evidence/stage8-reset-right-20261219/holdout-eval/nagasaki-B.json)

两处分母影响解释。书店第 12、13 句合并成一条终稿「明白了，那麻烦您了。」，按最大重叠分给第 13 句，第 12 句计零。长崎片头确有「默哀」，四段正式致辞参考从 10.700 s 起算。全片 CER 会将片头识别计为插入，段级中文分数排除了段外字幕。[书店逐条交付](../p0/evidence/stage8-reset-right-20261219/holdout-eval/bookstore-B/wire.json) · [长崎原始日文时间轴](../p0/evidence/stage8-reset-right-20261219/external/nagasaki/ja.raw.srt)

- **书店。** 6,500 日元和含税后 6,825 日元均正确送达。原句是订书，主识别却给出「ほぼ注文したいんですが」，实发「我差不多想点餐了。」。书名第一次被识别为「日本群島地点」，实发「是日本群岛地点。」。[参考教材](https://www.coelang.tufs.ac.jp/ja/zh/dmod/class/zh_08.html) · [实际 ASR、MT 与 WS](../p0/evidence/stage8-reset-right-20261219/holdout-eval/bookstore-B/trace.jsonl)
- **现场致辞。** 原意是树木再发新叶，主识别把「葉」写作「歯」，实发「再次让牙齿萌发。」。同段的「熱線」又被听成「熱戦」，实发「因激烈战斗而烧焦树干」。两处均为有效 EOS 的错误译文。它们给出的下一步问题是怎样复核**主识别非空的同音错词**。[官邸日文稿](https://www.kantei.go.jp/jp/105/statement/2026/0809nagasaki.html) · [真实 ASR 与译文](../p0/evidence/stage8-reset-right-20261219/holdout-eval/nagasaki-B/trace.jsonl)

### 外片真实 Chrome 实播

冻结候选与修复后的扩展又分别播放两部短片到自然结束。**书店 18/18、长崎 28/28 条合法终稿都出现在字幕浮层**。两个会话均通过严格终态检查、核实模型制品，也均未实际启动右读。Chrome 分别解码 755 和 2,622 帧，这两次短播记录的掉帧均为 0。[外片终态核验](../p0/evidence/stage8-reset-right-20261219/validation/external_chrome_terminals.json) · [书店浏览器回执](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/tufs-bookstore/candidate_50s/chrome_run_summary.json) · [长崎浏览器回执](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/candidate_87s/chrome_run_summary.json)

书店的屏幕再次显示「我差不多想点餐了。」。6500 和 6825 数字保住了，但「含税吗？」后面原话的否定「いえ」被显示成「喂。」。长崎的屏幕也出现了「再次让牙齿萌发。」和把长崎市当成人的「长崎先生，您缔造了如今的模样。」。浏览器重新采音，长崎还用了兼容转码。该场实播的 CER 为 38/243（15.64%），固定 PCM 的为 34/243（13.99%）。两场使用各自的分段、时间轴和交付记录。[书店实际屏幕事件](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/tufs-bookstore/candidate_50s/cdp_diagnostics.jsonl) · [长崎实际屏幕事件](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/candidate_87s/cdp_diagnostics.jsonl)

抽查原句、真实输出和自动评分均已完成，两片的独立人工语义盲评仍待做。本轮两个外片的浏览器证据约 17 MiB，固定 PCM 配对证据约 1.5 MiB，复用同一份本地素材。[书店逐参考段审计](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/tufs-bookstore/audit.json) · [长崎逐参考段审计](../p0/evidence/stage8-reset-right-20261219/holdout-chrome/audit.json)

## 回归与复现

引擎、评测门禁和回放测试 **247 项通过**。扩展 TypeScript 类型检查及 **8 项测试通过**。网关专项通过本地真实 WebSocket 验证了无活动字幕、在途 delta 与定稿、队列背压、取消 drain 和自然 EOF。独立复核把取消记录、网络终态或正确文本从回执中拿掉，损坏后的记录均被拒绝或因证据不足阻断。[Python 完整回执](../p0/evidence/stage8-reset-right-20261219/validation/python-regression.txt) · [扩展测试](../p0/evidence/stage8-reset-right-20261219/validation/extension-tests.txt) · [类型检查](../p0/evidence/stage8-reset-right-20261219/validation/extension-typecheck.txt)

实际运行使用冻结的引擎、扩展、权重身份及输入音频。EP01 的两个 Chrome 回执均核实运行时模型和扩展身份。测试台记录网络终稿文本的附加字段在本轮 EP01 冻结之后加入。EP01 两次被撤销的预览和标准复跑里两次撤销均靠真实 `caption_discard` 核验。[实机制品指纹](../p0/evidence/stage8-reset-right-20261219/chrome/frozen_bundle.json) · [回放实验方法和三组逐句配对](../p0/evidence/stage8-reset-right-20261219/asr/ws_compare.json) · [外片回放与评分命令](../p0/evidence/stage8-reset-right-20261219/holdout-eval/README.md)

## 本次取舍与下一轮

1. **采用重置修复。** 保留播放器即时清屏、旧 WebSocket 真实终态、新会话就绪三个独立检查。自然 EOF 继续送尾音并等待定稿。复核旧数据时，原来的四次断连继续作为失败样本。
2. **右侧复核保留为研究候选，默认配置不变。** 已验证一次内部名词纠错，但开场中文未完整表达「我也去」，相邻句还有重复词。若继续实现，先验证同一声学事件是否在相邻两句重复发射，并在定稿前检查上句短答与下句开头的衔接。将这两句、配乐和价格保留为固定保护项。可选的第二次解码失败时也要单独验证能回退到已有结果。[独立实验结论与局限](../p0/evidence/stage8-reset-right-20261219/asr/quality_findings.md)
3. **扩大独立样本中的错误类型。** 新片暴露了书名、同音字和含税问答。下一次选另一段有不同说话人、真实断句和专名的授权对话，比较正常识别与带前文复核的同音候选。按原声时间盲测，不将这两份已看过结果的外片重新当作新留出数据。每次记录符合条件、实际复核、真正改词、改对及改错的次数，并同时检查首字幕耗时。此轮已有两种独立体裁，另一部完整剧集的验收仍待测。
