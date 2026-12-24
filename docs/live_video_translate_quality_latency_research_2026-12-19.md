# M1 Pro 日语直播中文字幕的质量与实时性优化方案

2026-12-19 · 项目基线 `4a5a2eb` · 日语音轨 → 本地识别 → 简体中文字幕 → Chrome 浮层

本轮实施和实机验证见[优化测试结果](live_video_translate_optimization_results_2026-12-19.md)。

**这台 M1 Pro 还有提升空间。先修关键台词丢失，再做能提早显示正确中文的断句和预览。** 在本次原始 64 ms 音频分帧的配对里，最新提交让日文整段 CER 从 **29.63% 降至 25.36%**，终稿结构覆盖却从 **26/26 降到 25/26**，参考句末到 WS 终稿 P95 从 **1.83 s 升到 1.96 s**。同机的另一个机会是 Apple 系统翻译，40 条人工日文与 40 条 NeMo 输入的完整响应 P95 分别为 **75 ms 与 65 ms**。建议保留 NeMo ANE + Hy-MT3-1.8B 定稿，先把 Apple 当低延迟对照。用同批盲评比较中文质量，用真实 Chrome 比较交付时间。[本次 WS 配对](../p0/evidence/stage8-research-20261219/paired-replay/original-frames/summary.json) · [本次 Apple MT 对照](../p0/evidence/stage8-research-20261219/apple-mt/summary.json)

下一轮先做按台词对齐的「听到了什么、观众何时读懂、最后译对没有」对照表，再用 Chrome 开关字幕配对定位末段掉帧。稳定性过关后，验证能否只在句意已足够明确时提前断句。

## 1. 当前机器实际在跑什么

本机核到 Apple M1 Pro，CPU 8 个性能核 + 2 个能效核，GPU 16 核，统一内存 32 GiB，macOS 26.7.2。本机配置默认 `m1-pro-nemo-hymt3`。仓库配置样例仍默认 `reazon-hy`，README 首页的推荐数字来自更早的 Qwen 档。实测前应记录实际加载的 profile、权重修订、原生库和扩展摘要。Apple 列出的 200 GB/s 是 M1 Pro 整机内存带宽上限，Chrome、解码器和 MLX 共享这套内存。[配置样例](../engine/config/profiles.example.toml) · [Apple M1 Pro 规格](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/)

| 近期提交 | 已经改变的行为 | 对调研的影响 |
| --- | --- | --- |
| `66015ac`、`b22a141`（12/10） | Hy-MT3-1.8B MLX 8bit 进入本机主档。NeMo-v2 编码走 Core ML，CPU 的 RNN-T predictor/joint 改用 W8A32 NEON 和批量 joint | GPU 主要留给翻译，保留 speech.cpp GPU 降级。重新测试其他 GPU ASR 要连同 MT 与视频一起计时 |
| `fa657d1`（12/14） | 原生解码与 Silero 语音检查抑制稀疏纯音乐幻觉 | 后续看纯乐误上屏及叠乐弱对白召回。四段相邻音乐切片只算一个场景 |
| `5a9b9b4`、`26146e6`（12/18） | 网关接受后再提交翻译历史/KV。草稿与终稿共用历史选取。异常终态、ANE 张量检查、长播分析器与 Chrome 收尾已改。Hy-MT3 真模型缓存历史审计 18/18 token 序列一致 | 旧评审里这些问题已有修复。新的 prompt、量化和草稿策略仍需复核各自的缓存与终态 |
| `4a5a2eb`（12/19） | NeMo 档保留 180 ms 停顿、2.8 s 上限，重叠 350 → 450 ms，新增真实 PCM 前 200 / 后 100 ms 边界补偿、水位与文本去重、孤立尾假名过滤。两端 500 ms 补零供模型使用 | 后补只用已到音频。1.2 s 是草稿间隔配置，代码另要求活跃语音至少 1.6 s。需看短应答有无误杀、重复台词有无误去重，以及最终中文有无更早交付 |

当前 ANE 桥以输出帧位置推算 token 的绝对采样点（每帧 1,280 个 16 kHz 样本），GPU 时间戳路径取 token 中点。两者可用于重叠裁剪。若要用来提前结束一句，还需要记录当时已经收到多少音频、该假设何时可见、哪个部分稳定。单个水位无法证明否定词已经说完。[切分与时间戳实现](../engine/src/subtitle_service/local_pipeline.py) · [原生解码](../engine/native/nemo_ane.mm) · [W0/W1 与长播记录](live_video_translate_optimization_plan_v4_2026-12-14.md)

### 父提交与 HEAD 的实机配对

取同一份 Chrome 捕获的 EP01 开头音频，逐包核对字节，按样本时钟 1× 回放。16 kHz 单声道，1,876 包各 2,048 字节，最后一包 1,876 字节，共 120.123 s。父提交与 HEAD 各自启动对应生产服务及该版 profile，共用已核对的模型、原生库和输入。通过真实 WebSocket 记录预览、合法 EOS 终稿、撤销和 EOF。每个版本在原始分帧下各一轮，本次未启动 Chrome 绘制字幕。[运行与逐单元记录](../p0/evidence/stage8-research-20261219/paired-replay/original-frames/summary.json) · [模型指纹](../p0/evidence/stage8-research-20261219/paired-replay/model_fingerprints.json) · [生产回放入口](../engine/src/subtitle_service/replay.py)

| 原始分帧，按 26 个固定参考单元统计 | 父版 `26146e6` | 当前 `4a5a2eb` |
| --- | ---: | ---: |
| 日文整段拼接 CER，含参考段外输出，分母 351 字 | 29.63%，18 替换 / 68 删除 / 18 插入 | 25.36%，13 / 61 / 15 |
| 能结构匹配到合法 WS 终稿的单元 / 其中在参考末 2 s 内 | 26/26，26/26 | 25/26，25/26 |
| 参考末 → 客户端收到匹配终稿 P50 / P95 | 714 / 1,833 ms | 663 / 1,960 ms |
| 匹配到真正 ASR 预览的参考单元 | 10/26 | 8/26 |
| WS 终稿 / 显式 discard / 已发 delta 却无终态 | 32 / 0 / 0 | 31 / 1 / 0 |

每条参考允许对应多条实际字幕，取匹配的最后一条。固定分母 P95 是 26 条中的第 25 位，缺失排在所有有值之后。只看两臂都有终稿的 25 条，P95 仍由 1,833 升到 1,880 ms，逐条配对有 8 条提前、17 条更晚。两臂实际发送较计划最迟 17/27 ms。参考来自未人工校时的 SRT，波形偏移 −529 样本已校正，观众首次读懂的时间未知。遇到 ≥2 s 的 SRT 参考区间间隙就分组，由此得到两组。按 ASR 窗口中点归属，组首尾各放宽 0.5 s，每个窗口最多属于一组。`diagnostic_raw / valid_only / delivered` 在每臂各有 2/2 段，组内 CER 三层均为父版 27.35%、HEAD 23.08%。两臂各有组外 8 字，已计入上表整段指标。这里的 delivered ASR 指其中文合法终稿已经送达的源日文。[分组与三层分母](../p0/evidence/stage8-research-20261219/speech_group_layers.json) · [分组复算](../p0/evidence/stage8-research-20261219/score_speech_groups.py)

**这两分钟里同时有修好、未修好和新退化的台词。** 「寿命かな」从「是要命吗？」变为「算是寿命吧？」。「もう52分」两版仍译成「已经5点2分了」。「分かった」父版是「知道了」，HEAD 的实际日文变成「あなた」，WS 客户端最后收到「你」。唯一没有匹配终稿的 `ep01-srt-0006` 是关于「遥／我开车」的对白。HEAD 的第 6 段发过预览，ASR 最终为空，随后正确撤销。下一段译出「因为是开车」，仍缺人物与完整意思。形式合法和台词是否交代清楚要分别记录。[逐句与实际 WS 字幕](../p0/evidence/stage8-research-20261219/paired-replay/original-frames/summary.json)

针对第 6 段，另用当前 ANE 桥固定结束样本 428,768、前一段文本/水位及 hybrid 解码。当前左边界 384,768 复现空输出。仅去掉文本去重仍空，连时间裁剪一起去掉也只得到「うん。」。**只把左边界向右移 96 ms** 到父版位置 386,304，保留当前去重条件，得到「うん行くよ私も。」。在当前窗口换纯 greedy 或纯 beam、去掉外层重叠过滤，都只得到「うん。」。这个反例把排查范围收窄到送入模型的左侧上下文及发射位置，也表明单独放宽去重救不回完整台词。下一步在同类强切上扫描左侧上下文，记录漏字与重复的双向代价。[单段六组实测](../p0/evidence/stage8-research-20261219/segment6.json) · [可复算探针](../p0/evidence/stage8-research-20261219/probe_segment6.py)

相同 PCM 改为每 200 ms 一包再回放时，父版 → HEAD 的 P95 却从 1,858 降至 1,532 ms，两臂都覆盖 26/26。分帧方式足以改变 VAD 放行与后续译段，本次两种包长各只有一对运行。后续以真实扩展的 64 ms 帧作主对照，200 ms 仅用于定位分帧敏感性。[200 ms 配对](../p0/evidence/stage8-research-20261219/paired-replay/summary.json)

## 2. 哪些质量损失值得优先修

以下是 12/18–19 本机留下的开发探针。原始 JSON 保存在本机忽略目录，缺少完整提交身份。Dev60 有「按参考句切出再识别」与「按场景流式重切」两种跑法，下表逐项注明。[模型横评](../p0/evidence/stage8-quality-probe-20261218/comparison_report.md) · [流式切分消融](../p0/evidence/stage8-quality-probe-20261218/vad_ablation_report.md)

| 相同输入上的对照 | 实际观察 | 影响决策的细节 |
| --- | --- | --- |
| Dev60，60 句、850 日文字，参考窗 | NeMo 逐句 CER 33.65%，替换/删除/插入 78/193/15，识别 P95 105 ms。Kotoba-v2 faster 37.76% / 2,829 ms。Whisper turbo MLX 35.76% / 1,149 ms | NeMo 最大损失是删除。独白叠乐组 9.43%，多人卡拉 OK 42.68%。后者 Whisper 为 35.98%，有针对同片重叠语音做诊断的价值 |
| 22 条含关键事实的冻结台词 | NeMo 的 `facts_exact_count` 为 6/22。逐条核对，22 个 `exact` 与整句 `edits == 0` 完全一致 | 剩下 16 条的关键事实是否错，要单独判。例如听出「三个人」但漏一个语气词，和把三个人听成两个人，业务影响不同。[事实原始记录](../p0/evidence/stage8-quality-probe-20261218/asr_nemo_ane.json) |
| EP01 开头连续 300 s，83 条参考、1,192 字。旧切分 A0 → 边界补偿加水位 A1b | 全串 CER 25.00% → 24.41%，编辑数 298 → 291。删除 196 → 154，替换 68 → 88，插入 34 → 49。10 个边界短语命中 6 → 7。相同 1.8B 的中文 delivered chrF2 15.29 → 16.24 | 多听到的字有一部分变成了替换或重复。单加边界余量 A1 是 25.17%。A1b 仍把「52分」听成「5時2分」。整体改善和关键错误并存 |
| 同次消融，Dev60 五段场景按流式切分 | A0 → A1b，CER 36.12% → 33.41%，多人卡拉 OK 51.83% → 36.59%，独白叠乐 35.22% → 38.99% | 将上限放宽至 3.2 s 后总体升到 42.00%。4.5 s 加水位虽命中 9/10 边界短语，300 s CER 升至 33.56%。固定难点和完整背景段需要一起保留 |

**翻译侧，已有数据支持在 1.8B 上改输入与上下文。** 下表是同一组 EP01 前五分钟内的 40 个选定单元。clean 为人工日文，NeMo 为该探针的识别文本。分数为固定分母、拼接后的字符 chrF2，时长是 clean 轨组件调用。四个无缓存候选 clean 轨均有 40/40 形式有效输出。参考中可见同一条中文字幕跨两句、同一单元包含两个人的对白，绝对分数受切分与措辞影响。[逐句译文与参考](../p0/evidence/stage8-quality-probe-20261218/comparison_report.md)

| MT 组件 | clean / NeMo chrF2 | clean 总时长 P50 / P95，ms |
| --- | ---: | ---: |
| Hy-MT3-1.8B，无缓存 | 11.01 / 8.09 | 462 / 792 |
| Hy-MT3-7B，无缓存 | 11.06 / 8.38 | 1,811 / 2,382 |
| TranslateGemma-4B，无缓存 | 8.99 / 6.69 | 530 / 794 |
| Qwen3-8B，无缓存 | 11.54 / 7.93 | 2,809 / 3,897 |
| Hy-MT3-1.8B，KV base 探针 | 10.81 / 7.94 | 282 / 402 |
| Hy-MT3-7B，KV base 探针 | 10.70 / 8.38 | 634 / 1,551 |

1.8B 的 KV base 首 token P50/P95 为 120/158 ms。对 18 条困难例与 8 条保护例加固定术语后，困难例 chrF2 由 12.35 降至 11.44，保护例由 16.42 升至 18.33。有一条把「遥」译成「麻美」，当轮自动术语幻觉计数仍为零。值得试的是当前源句命中的少量词条、可信前文与施受关系，且对干净输入和实际识别输入分别打分。仅比平均分会错过这种人名替换。[KV / 术语逐条对照](../p0/evidence/stage8-quality-probe-20261218/kv_glossary_report.md)

### 本机已安装的 Apple 日译简中

沿用仓库 Swift 探针和上表相同的 40 个单元，各轨新建系统翻译会话、预热一次、逐句请求完整译文，不传额外上下文。本次共 **80/80 次 API 完成且通过项目中文字幕形式校验**。复算冻结 Hy 无缓存结果与旧 JSON 一致。Apple 的 `diagnostic_raw / valid_only / delivered` 在两轨上各自相同，分母均为 40。此处 delivered 表示组件输出通过相同文本门卫。[Swift 探针](../p0/apple-translation.swift) · [逐轨评分和计时](../p0/evidence/stage8-research-20261219/apple-mt/summary.json) · [Apple TranslationSession](https://developer.apple.com/documentation/translation/translationsession)

| 固定输入 | Apple 完整响应 P50 / P95 | Apple chrF2 | 历史 Hy-1.8B 无缓存 chrF2 |
| --- | ---: | ---: | ---: |
| 40 条人工日文 | 49.9 / 75.3 ms | 10.51 | 11.01 |
| 同 40 条的 NeMo 日文 | 47.3 / 64.7 ms | 7.51 | 8.09 |

这个速度足以让系统翻译进入下一轮。它也把「運んでもらえて」译成「能帮我搬过来」，剧情中说的是有人载孩子，因此快并没有消除施受与上下文错误。建议先做 Apple 单译全句与 Hy 保持现有 KV 的同批盲测，再按需比较「Apple 预览、Hy 定稿」，分别量首有效中文、修订、终稿及整机资源。当前的时间只覆盖预热后的完整 API 返回。未测首 token、Chrome 共存、冷启动或系统服务的资源归属。系统 API 也没有提供可与 Hy 内部 EOS 等同的 token 信号。[Apple 逐句输出](../p0/evidence/stage8-research-20261219/apple-mt/clean_jp-output.jsonl) · [同输入 Hy 逐句输出](../p0/evidence/stage8-quality-probe-20261218/mt_hy_mt3_1_8b.json)

## 3. 实时性还有多少空间

**历史短播里，7 条慢句全都等过强切。** 同一 120 秒 Chrome 候选的 26 个参考单元中，参考末到终稿可见 DOM 的结构匹配 P50/P95 为 **694/1,790 ms**，其中 7 条超过 1,200 ms。对同条事件逐一缩短 ASR/MT 时间再重算，联合加速两倍可回收 P95 129 ms，即使二者耗时归零也只回收 244 ms。该样本的 P95 由第二慢的一条决定，四条参考还出现负延迟，适合定位慢句。旧版 EP01 全集 654 单元把固定切点 2.8 → 2.0 s，音频放行 P95 从 2,104 降到 1,448 ms。有文本片段 876 → 1,174，也切坏了「52分」和否定。656 ms 是特定切分的音频放行差，中文上屏收益要重新测。[逐单元 CSV](experiments/stage8-review-2026-12-12/chrome-units.csv) · [全片切分与反事实](live_video_translate_review_2026-12-12.md)

**预览约早一秒出现，改写也常见。** 本次对 W1 后已归档的 Chrome CDP 可见事件按 `(session_id, epoch, seq)` 重算。884 个有可见文本的 cue 中，880 个有终稿，348 个出现真正的 ASR 翻译预览。344 个预览随后定稿，另外 4 个收到了 discard。对这 344 对取同页性能时钟，预览领先终稿 P50 **1,164 ms**、P95 **1,280 ms**。含标点原文逐字比较，仅 60 个预览是终稿的完整前缀（含 59 个完全相同）。137 个连首字符都变了。可以优先抽这些 cue，分别标记「意思正确但换说法」「事实翻转」「早期反而更准」。首个 token、字面一致与观众读懂是三种观测。[本次复算摘要](../p0/evidence/stage8-research-20261219/preview_audit.json) · [可见事件采集](../extension/src/content.ts) · [Google 的翻译修订研究](https://research.google/blog/stabilizing-live-speech-translation-in-google-translate/)

**长播门禁仍为 FAIL。** 12/18 的 45 分钟字幕开/关各一轮，全程掉帧 5.729% / 5.526%，差 +0.203 个百分点。末 15 分钟为 6.228% / 5.178%，差 **+1.050 个百分点**，越过原定 1.000 线。同轮 880 条 WS 终稿均有 DOM 终稿，17 段纯 BGM 共 213.68 s 没有非空 ASR。三段 MT P95 为 298/300/289 ms，队列等待 P95 约 0.4 ms，swap 增量为零。10 分钟交互与 60 秒强制降级也已跑通。现有证据把问题收窄到播放表现，掉帧根因仍待配对归因。这批 manifest 标识为 `bf8dcef + patch`，重叠 350 ms。[四臂聚合原件](../p0/evidence/stage8-soak-20261214/soak_report.json) · [已入库的长播结果](live_video_translate_optimization_plan_v4_2026-12-14.md)

## 4. 外部路线如何用在这台机器上

| 路线 | 查到的证据 | 建议投入 |
| --- | --- | --- |
| Apple SpeechAnalyzer / SpeechTranscriber | Apple 提供本地转写、暂态与定稿、音频时间范围。本次在本机调用系统 API，`isAvailable=true`，`ja_JP` 同时出现在支持与已安装清单。社区 LiveSub 已在 Mac 上用暂态文本的句末标点触发翻译 | **优先的流式 ASR 对照**。同一段 PCM 1× 送入，记录首稳日文、真正的 final、后续中文和重置。日语模型由系统管理，记录 OS 与语言资产状态，测长句、无标点及换人。[Apple 示例](https://developer.apple.com/videos/play/wwdc2025/277/) · [LiveSub 实现](https://github.com/lujcmss/LiveSub) |
| Hy-MT3 官方术语与背景模板，MLX 同源量化 | 官方有术语、背景信息等输入格式。转换方给 1.8B 8/4bit 约 1.90/1.04 GB、六方向 chrF++ 41.64/40.91。这六个方向经英语，没有日→中。不同量化也会改变生成长度和词选 | **先做提示，再决定量化**。冻结 greedy、EOS、假名屏蔽、模型和输入。等确认 MT 在目标慢句或渲染争用中占主因，再跑 8/4bit。测事实与真实生成到终止的时长。[官方模型卡](https://huggingface.co/tencent/Hy-MT3-1.8B) · [量化者逐方向表](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-4bit) |
| 稳定前缀与流式修订 | LocalAgreement 在连续识别结果上确认公共前缀。WhisperLiveKit 的 AlignAtt 将已确认源文与暂态尾部分开。社区 Hy-MT3 StreamRevise 明确接收当前 ASR、本句上次译文和结束状态，但其延迟来自 RTX 3080 Vulkan。稳定前缀也可能稳定地保留错译 | **先用现有预览序列检验策略**。保持已上线终稿，只对同一个未结束 cue 改预览准入。如果简单策略不够，再以同量化未微调模型作对照测 StreamRevise。AlignAtt 的注意力接口移植到当前 RNN-T / Hy 需另证。[LocalAgreement 论文](https://aclanthology.org/2023.ijcnlp-demo.3/) · [WhisperLiveKit 实现](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/translation-alignatt.md) · [StreamRevise 作者实测](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF) |
| 轻量 CPU 定稿对照 | Kanaria 是 262M 日语 RNN-T，提供 ONNX。社区 Mojicast 使用 M2M100-418M 的 CTranslate2 INT8 日中翻译制品。两者分别针对 ASR、MT，可分别避开翻译 GPU，也会与现有 CPU 解码和 Chrome 争用 | 在同窗遗漏明显时单测 Kanaria。仅当 MT 的 GPU 竞争被测出，再筛 CPU 翻译与线程数。两项拆开比较，计入实际语言方向、时间戳和无效输出。[Kanaria 模型卡](https://huggingface.co/Parakeet-Inc/kanaria) · [Mojicast 制品](https://huggingface.co/ishiki-emo/mojicast-m2m100-ct2) · [CTranslate2 硬件支持](https://opennmt.net/CTranslate2/hardware_support.html) |
| 新流式 ANE、端到端同传 | FluidAudio 有多语 Nemotron 3.5 Core ML 端口，公开测试在 M5 Pro，维护者记录 560 ms 块的长流标点稀疏。腾讯 LIVoice-Simul-4B 明列日→中，支持 640–2,560 ms 输入步长、默认 1,920 ms，完整权重约 14 GB、需申请访问，官方实时服务使用 BF16 NVIDIA GPU | 作为后续比较对象。先查可用的 M1 Pro 字幕文本路径，再谈速度。流式块长、整机实时率与观众看到正确译文的时间各自记录。既往 DeNA/NVIDIA 定稿筛选的结论仅适用于当时制品。[FluidAudio 转换卡](https://huggingface.co/FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML) · [维护者的长流记录](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/ASR/NemotronMultilingual.md) · [LIVoice 模型与后端要求](https://huggingface.co/tencent/LIVoice-Simul-4B) |

现阶段把额外 Core ML 桶、重复量化编码器、重开 Cohere 定稿和 7B/8B 全量替换放在后面。历史上增加中间桶估算只能省约 2.5 ms，已有同窗 beam 的 CPU 精确路径与 ANE 同为 284 个编辑。在 Dev60 已保存的全 beam 候选上，用参考答案四选一可把 284/850 编辑降到 244/850。这是离线理想选优。只有正确专名确实在候选中，才值得试输入命中词表的廉价重排。[原生优化结论](live_video_translate_optimization_plan_v4_2026-12-14.md) · [N-best 诊断](live_video_translate_review_2026-12-12.md) · [Reazon 团队的解码讨论](https://github.com/NVIDIA-NeMo/Speech/discussions/8473)

## 5. 让评测回答观众的问题

1. **以完整意思为单位。** 先对 EP01 的 7 条慢句、10 条截断例、22 条关键信息例和随机普通句，按原声标发话人、开口、最后可辨音节、所表达的事实。样本去重，允许一对多、多对一及无字幕。两次输入分别喂人工日文与同段线上 ASR，再看实际送达的中文，就能分出听错、切坏、译错、拒收与漏显。保护集包含角色/施受、否定、数量/时间、短应答、换人、弱对白叠乐、纯乐与歌词。可接受的「奶奶／外婆」要结合剧情判定。无法判定的亲属方向单独标歧义。
2. **给每句标三个时间。** 开口 → 首次出现正确且可理解的中文。语义单元起点 → 首次出现且此后保住原义的中文。单元末 → 最终译文可见。后两次中文可能措辞不同。对预览逐次记录擦除字符数、是否改变关键事实、撤回与有效可读时长，区分 `preview` 与 `final_token_stream`，正常换句单列。平台已有 CDP 与媒体时钟映射，`chrome_alignment.py` 的 `first_useful_rate` 目前固定为 `None`。把盲审结果按 cue 身份接入各臂的 `availability` 和 `dom_latency`，并核验两臂使用同一份标注。时钟不合格或未覆盖的样本保留原因。[测量合同](live_video_translate_stage8_plan_20261126/03_measurement_contract.md) · [结构匹配器](../p0/stage8_eval/chrome_alignment.py) · [聚合与人工输入](../p0/stage8_eval/aggregate.py)
3. **每项数字附分母。** CER 同报逐单元 S/D/I/N 与整段拼接，chrF2 固定字符阶数 6、β=2，分别给 `diagnostic_raw`、`valid_only`、固定分母 `delivered`。可听懂却无有效译文的一句算遗漏，延迟原值存 null、固定分母分位排序视作 +∞。成功样本分位另列。纯音乐按无语音分钟报误上屏，弱对白另报召回。有效 EOS、全汉字或 chrF2 上升均不足以判定人名、否定或数字正确。[指标实现](../p0/stage8_eval/bench_mt.py) · [分位与 CER](../p0/stage8_eval/score.py)
4. **冻结一份未见数据。** 现有 EP01 可反复开发。本次沿清单核查的片源目录只找到 EP01 的媒体与字幕，仓内也未见完成的独立盲评。按现有个人档至少冻结另一部节目或另一集的 10 个连续场景、累计 15 分钟，锁定后只给最终候选使用一次。懂日中的评审者盲模型顺序，对重要/严重错误（E3/E4）二次复核。按场景配对重采样，稀少样本或跨零区间写明不确定。想先验证跨域实现，可取 FLEURS 日语音频与简中同句 ID 的交集，核验分片、重复和对应文本，抽听后跑清晰朗读对照。已有论文使用 FLEURS 日→中，此语料不能覆盖影视重叠对白。[仓内留出集约定](live_video_translate_stage8_plan_20261126/08_acceptance_and_rollback.md) · [FLEURS 数据卡](https://huggingface.co/datasets/google/fleurs) · [NAACL 日中实验附录](https://aclanthology.org/2025.naacl-short.4/)

**把两处评测缺口排在候选开发前。** 现有 MT 基准的 30 s 聚合遇到没有 ASR cue 的块会直接跳过。应先按金标冻结有对白的块，整块漏识别仍留在 delivered 分母，场景外误上屏另计。现有普通晋级器也没有逐档实现首有效 P50/P95 的比较，质量分支统一检查 25% 改善及置信下界。本轮先对照「首有效缺测」「整块漏译」「更快且关键错误持平」三个反例，用独立人工结果核准自动结论。长播分析器的通过不能补齐这两个缺口。[30 s 聚合实现](../p0/stage8_eval/bench_mt.py#L182) · [普通晋级判定](../p0/stage8_eval/acceptance.py#L100)

与论文对照时可在长流输出上另算 LongYAAL，注明是否含计算时间、源录音时长和重切分方式。IWSLT 2026 采用这一指标，语对和赛事延迟档位与本项目不同。将两臂的连续输出都重新对齐到同一批参考句，可减少切点不同对比较的干扰。用户体验继续以真实 Chrome 上的首有效、首稳定和终稿为准。若已有可靠的同时间轴字幕，还可计算兼顾文本、切分、时间的 SubER。[IWSLT 2026](https://iwslt.org/2026/simultaneous) · [OmniSTEval 实现与录音末尾计时修复](https://github.com/pe-trik/OmniSTEval) · [SubER](https://github.com/apptek/SubER)

## 6. 实验顺序、预算与停止条件

下列时间是单人准备和分析的粗估，另外列出需独占机器的播放时长。先冻结输入、模型、代码与阈值，保留所有失败臂。各模型串行跑，每个实验只改一项。父版对 HEAD 衡量整包边界改造。后续单因素实验另以 HEAD 为对照。

| 顺序 | 要回答的问题与执行方法 | 达到什么结果再投入 |
| --- | --- | --- |
| ① 建立当前体验基线，约半天 | 以这次 64 ms 重放为起点，固定右边界与水位，在第 6 段及同类强切上对比 350/450 ms 左侧上下文，检查漏词、相邻句合法重复与误删。随后在父版和 HEAD 各录同片 120 s 真实 Chrome，取 cue 修订序列做盲审。用同一批片段分别比较自然停顿、强切、尾段和换人。登记 `source PCM → release → ASR end → MT first token/EOS → WS → DOM`，每个时钟独立锚定 | 产出逐句对照和明确未匹配项。未标首有效、缺 manifest、重复角色、0 视频帧、时钟超差都不能通过相应门禁。区分短播筛选、长播稳定性、未见集质量三个结论 |
| ② 解释掉帧，约半天准备 + 1×播放 | 锁定同媒体、显示器与刷新率、窗口、Chrome 版本、供电和背景负载。重做字幕开/关，调换顺序。每 15 分钟报掉帧数/总帧数、CPU、压力、swap、队列及可见更新数。若差异重现，在相同尾段短窗分别测仅捕获音频、只渲染已录字幕、完整推理。现有 worklet 做声道平均与 16 kHz 重采样，诊断扩展逐帧检查可见性。两项都值得单独计时 | 短窗用于定位，正式 45 分钟开/关、10 分钟交互、60 秒强制降级按既有分析器完整复跑（约 101 分钟播放）。仍有分段差值 >1.000 个百分点则保留 FAIL 和分段原数。按需查播放器合成或采集开销。[长播分析器](../p0/stage8_eval/analyze_soak.py) · [播放帧元数据](https://web.dev/articles/requestvideoframecallback-rvfc) |
| ③ 因果提前断句，约 1–2 天 | 长播通过后按 v4 的 W2 先旁路记录端点决定。在 2.0 s 起检查当时可见的停顿、已出日文及 token 发射位置，遇数字未完、否定/施受尚未落定、换人不明时保留 2.8 s 兜底。比较 A 现行、B 固定 2.0 s 压力对照、C 仅条件满足才提前。记录决定时已收到的最大采样号。候选之后的音频、最终转写及参考只用于事后计分 | 固定分母音频放行 P95 改善 ≥300 ms，且没有新增关键事实切坏，才进入中文与 Chrome 评测。若只是把切点回标得更早，或多出的译段消耗掉节省的时间，在影子阶段停止。[W2 原约定](live_video_translate_optimization_plan_v4_2026-12-14.md) |
| ④ 改善译文，约半天至一天 | 固定 1.8B 8bit 与真实按序识别输入，先试原模板／官方背景模板。用同一模板再比较 0/2/4 轮历史。胜出者单独试仅命中源词的术语。台词顺序、上下文断点保持一致，加入无词条、近音异人、换场、明显错表的反例。先在 18 条难例、8 条保护例及实际 ASR 轨比较，另以 Apple 完整响应为低延迟对照。核验缓存重建及事实 | 每臂清空缓存，用该臂相同模板/历史验证真实模型 cached/fresh 等价，再测长停顿、4→2 滚动、草稿不污染 history 与真实 EOS。新错人、新错否定/数值或幻造场外信息即淘汰对应配置。仅 clean 轨变好，回到 ASR 归因。[缓存审计入口](../p0/stage8_eval/check_mt_cache.py) |
| ⑤ 提早显示可信内容，约一天 | 与端点实验分开。用同一份真实 partial 序列比较目前的预览、只显示有支持的短语、无预览对照。旧日志可给已有预览打标签。测试被旧门控丢掉的草稿时须重新只读采样。无第二次假设时不人为多等 1.2 s。若重复修订仍是主要损失，再用 StreamRevise 或系统流式 ASR 做单臂首筛 | 首有效和首稳定分别报 P50/P95、达标率、翻转率和有效阅读时间。可见时间提前但错义或撤回增多，关闭该策略。进入在线路径要保住每个 draft 的独立取消、代次和队列水位。按 `(session_id, epoch, seq)` 跟踪，seq 唯一递增。每个可见 cue 以一次真实 EOS 终稿或显式 discard 结束。[协议与取消约束](../AGENTS.md) · [前端预览控制](../extension/src/preview_guard.ts) |

**晋级按仓库拟议门限，先复现部署基线并冻结阈值。** 发布比较用 B-deployed，单因素实验用 HEAD 或 B-corrected，报告分别列差值。全部固定单元有效终稿 ≥98%、首有效 ≥95%、2 s 内终稿 ≥95%，覆盖率相对部署基线最多下降 0.5 个百分点。默认质量档要求未见集 E3/E4 单元相对减少 ≥25%，场景配对改善的 95% 区间下界 >0，保护集新增 E4 与关键事实回退均为零，语义反转和遗漏不增。终稿 DOM P95 ≤1,200 ms，且相对增加 ≤min(100 ms, 基线的 10%)。默认实时档要求首有效 P50、P95 均至少快 20%，关键错误、遗漏、撤销、语义反转不增，终稿延迟和资源约束同默认质量档。可选质量档保留准确性、覆盖、完整性和资源要求，终稿 P95 ≤1,500 ms、相对增幅 ≤300 ms。默认质量档首有效 P95 相对恶化最多 min(100 ms, 基线的 10%)，可选质量档最多 300 ms。模型级首筛采用仓内 CER 降 ≥2 个百分点或预登记目标错误减 ≥20%。这一关仅决定是否值得实播。[完整门限、资源退出与回滚](live_video_translate_stage8_plan_20261126/08_acceptance_and_rollback.md)

先 12–24 个保护/失败例筛去明显退化，再跑 Dev60、开头 5 分钟和全片。浏览器胜出候选按既有三轮 5 分钟 ABBA，最后运行未见集与长播，记录冷启动和热稳态。持续黄/红内存压力、swap 或队列增长沿用已有退出线。协议和降级回归须经真实 `on_delta`、WS 和生产前端，覆盖去重后合法空和缺时间戳两种返回，检查 length_limit、cancelled、valid=False 和 repair 无真实 EOS 时已见预览是否撤回，并验证 seek、切源、取消后旧会话不会上屏。回滚单位是已冻结的 engine、原生库、模型、profile 与扩展整组。[Stage 8 浏览器操作与回滚](live_video_translate_stage8_plan_20261126/08_acceptance_and_rollback.md)

## 7. 在本机复核

在仓库根目录运行以下两条命令，可从保存的逐事件记录复算 ASR 三层口径和 Apple 两轨的评分、时延。两条命令均只读已保存的输出。实播音频与逐句数据位于 Git 忽略的本机证据目录，新克隆只包含本文的汇总及仓内评测工具。

```sh
study=p0/evidence/stage8-research-20261219
PYTHONDONTWRITEBYTECODE=1 engine/.venv/bin/python "$study/score_speech_groups.py"
PYTHONDONTWRITEBYTECODE=1 engine/.venv/bin/python "$study/apple-mt/evaluate.py"
```

复跑真实 Chrome 时，显式指定 `TEST_PROFILE=m1-pro-nemo-hymt3`，为每臂生成标明代码、扩展、媒体、输出目录及测试时长的新 manifest，避免启动器默认选到旧档。本次运行了父版和 HEAD 的生产 WS 回放、当前 ANE 的单段消融、Apple 两轨翻译，以及前后文补偿、水位去重、单字尾过滤的三个现有用例，三项均通过。当前 HEAD 的首个可读 DOM 时刻、独立剧集上的双人盲评和 45 分钟掉帧仍待实测。[Chrome 启动器](../p0/stage8_eval/run_chrome.mjs#L71) · [边界用例](../engine/tests/test_m1_pro_hq.py)
