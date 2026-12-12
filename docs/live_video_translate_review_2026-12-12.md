# M1 Pro 本地日中实时字幕审阅与优化方案

2026-12-12 · `main@98faf2c` · 目标为本机播放日剧时，尽早读到可信中文，兼顾完整语义、低改写率和长时间稳定播放。

**建议保留 NeMo-v2 ANE hybrid + W8A32 解码 + Hy-MT3 1.8B MLX 8bit。下一轮先修复字幕终态和验收链路，再做有条件的提前断句与数字、术语保真。** 现有数据指向最值得验证的时延收益，即在句意完整时提前交出音频。质量方面最值得先处理的是漏听、跨段语义和可校验事实。当前没有足够证据支持全局缩短切分、替换定稿模型或宣称正式验收通过。

| 关心的问题 | 现在能量化的空间 | 决策 |
| --- | --- | --- |
| 终稿能快多少 | 历史 Chrome 26 单元定稿 P95 为 1,790 ms。距可选档 1,500 ms 差 290 ms，距默认目标 1,200 ms 差 590 ms。同切分下把 ASR 和 MT 都加速一倍，模拟仅回收 129 ms | 先攻长句终点，保留 2.8 s 兜底。实测 DOM 才能兑现收益 |
| 短窗有多大价值 | 新跑 EP01 全集，2.8 → 2.0 s 使 654 单元的**音频放行** P95 从 2,104 降到 1,448 ms，中位数 215 → 218 ms。有文本片段多 34%，有拆错数字和句意的反例 | 有数百毫秒尾部空间可试。不能把 656 ms 从浏览器成绩上直接扣掉 |
| 识别还能准多少 | Dev60 人工时间窗，193/286 个编辑为删除。若净减 17 个编辑即改善 2 个百分点。旧 beam 用答案选最佳候选，最多可改善 4.71 个百分点 | 优先查声音缺失的位置和候选中是否有正确词。上界有参考答案参与，实际收益待测 |
| 翻译质量能提高多少 | 13 组本机单句配对中，两处术语改善，一处分数仍错。当前没有新栈的独立剧集盲评，不能给整集准确率或预计提升比例 | 先守住数字、否定、施受和专名，以固定语义单元 E3/E4 判断收益 |
| 日常能否稳定运行 | 历史候选自身稳定性通过，三臂短测失败，正式验收阻塞。本次连续 MT 对照两次因持续内存压力中止 | 维持现状，先补测量和失败收口，再做未见剧集及 45+10 分钟实播 |

**阅读入口**　[实验数据、口径与复核命令](experiments/stage8-review-2026-12-12/README.md) · [GitHub / Hugging Face 日语 ASR、VAD 与端点选型](live_video_translate_asr_sources_2026-12-12.md) · [现行 v3.2 台账](live_video_translate_optimization_plan_v3_2026-12-08.md) · [项目验收要求](live_video_translate_stage8_plan_20261126/08_acceptance_and_rollback.md)。审阅涵盖现役浏览器到原生推理链路、降级、相关测试、离线实验与验收代码。历史探索分支以报告、重点实现和保留的原始产物交叉核对。这次只新增审阅材料和数据，没有切换配置或修改运行逻辑。

## 1. 对齐 trans.md 和实际运行版本

本地沟通计划 `codexPlans/trans.md` 记录到 `dd35d7e`。本地源码已包含 `b22a141` 的 W8A32 实现，最近的 Chrome 证据来自 `edec0c3`，到本次 HEAD 只改了方案文档。本机动态库 SHA-256 与该次 Chrome 留档一致。两次 Hy 的历史清单存在制品身份缺口，详见第 3 节。需要保留两种比较对象，调优时对当前 W8A32 + Hy 复跑，正式晋级时对冻结的 B-deployed 及关字幕组复跑。历史报告里的 `deployed` 指 Stage 7 版本，不能和今天配置的默认档互换。

| trans.md 的建议或目标 | 新证据 | 调整 |
| --- | --- | --- |
| P0 做 E02，Joint 改 FP32 SGEMM | 已试，47/168 触发子集 decode P95 223.42 → 224.52 ms。旧路径 predictor / joint / 其余约 65.5% / 30.8% / 3.7% | 关闭重复实验。已采用保留 Q8 权重、FP32 激活、融合 LSTM 和四行批量 Joint |
| ASR Dev60 P95 ≤180 ms，完全保持 token/frame | v3.2 记载 Dev60 和 168 窗文本、token/frame、触发和 N-best 结构一致，分数差 ≤1.3×10⁻⁵。168 窗 hybrid total P95 为 93.90–95.19 ms | 与 Dev60 原目标样本不同。未找到该轮完整逐条 parity 日志。本次另跑 Dev60 时第一次因初始压力阻塞，恢复后重试仍因持续黄压中止，现版 Dev60 P95 未测得 |
| MT P50/P95 ≤160/230 ms，段末到 WS ≤400/650 ms | 当前 182/272 和 371/764 ms。WS 中位目标已达，尾部还差 114 ms | MT 单项可试 1.3 倍。看真实首个有效语义与终稿，停做对两者都无益的加速 |
| 音乐 4/4 → 0/4，算力预算动态调整 | 原来是强送同一段音乐的四个小窗。真实链路同段没有触发。历史短测队列几乎不等 | 弱语音和误报成对测。先改预览准入和语义稳定性，预算按实际排队再调 |
| Holdout、长播优先 | 三臂观察口径不齐，正式统计缺字段，部分非法输入可误过 | 保留最终验收，先修记录与裁决，避免浪费一次性盲测 |

### 从早期试验保留什么

| 阶段 | 已有结果与可继承的判断 |
| --- | --- |
| [0–4](stage0-4-architecture-ceiling-verification-2026-11-24.md) 和 [5](stage5-ane-heterogeneous-verification-2026-11-24.md) | 早期确定 NeMo Q8、错峰推理与草稿路径，再拆为 ANE 编码、CPU 解码、GPU 翻译。早期 HY 1.5、Qwen3.5 和 Kapitsa/KFlash 的结果只适用于当时的模型与实现 |
| [6](stage6-ep01-full-episode-verification-report-2026-11-26.md) 和 [7](stage7-p0-p1-p2-optimization-report-2026-11-26.md) | EP01 历史全片 CER 45.49% → 37.02%，多项改动一起发生。Stage 6 分层抽样的错误率不能当今天用户看到的错误率。五分钟重写指标 47.04% → 31.07% 也有独立口径 |
| [Stage 8 早期实验](experiments/stage8-2026-11-27/README.md) | Qwen 缓存一致性及短终稿保护已有实证。14 场景 168 条，2.8 s / 500 ms CER 31.92%，参考边界 29.07%。长窗 3.6–4.5 s 恶化到 35.78%–38.04%。当时没有排除更短且可撤回的端点策略 |
| [12 月执行记录](experiments/stage8-2026-12-01/README.md)、[v2](live_video_translate_tstt_cohere_integrated_plan_v2_2026-12-08.md) 与 [v3.2 第 6 节](live_video_translate_optimization_plan_v3_2026-12-08.md) | 后续真实产物已覆盖早期停点。Cohere / Nemotron 同集定稿首筛已结束，Hy-MT3 和 W8A32 已进主链。v2 的 TSTT / Core ML 算子探索保留作参考，不再按未执行清单推进 |

## 2. 本机实际路径与资源边界

实机为 Apple M1 Pro，10 核 CPU、16 核 GPU、32 GiB 统一内存，macOS 26.7.2 arm64。Python 3.12.12、MLX 0.32.4、mlx-lm 0.31.3、sherpa-onnx 2.0.1、Node 22.16.0。[Apple 给出的 200 GB/s](https://www.apple.com/newsroom/2021/10/apple-unveils-game-changing-macbook-pro/) 是整机带宽规格。Chrome、视频、CPU 解码、ANE 和 Metal 共用内存资源。没有测出每个算子的放置与独占带宽。

本机未纳入 Git 的 `engine/config/profiles.toml` 默认 `m1-pro-nemo-hymt3`。示例仍以 `reazon-hy` 为默认，[README](../README.md) 和 [安装说明](local-setup.md) 有早期档位。扩展[会优先读取保存的选择](../extension/src/offscreen.ts#L115)。每次留证从握手的有效 profile、模型与库摘要确认，不能据配置推断当前浏览器已选择哪个档。

| 环节和代码 | 当前行为 | 对优化的约束 |
| --- | --- | --- |
| [采集](../extension/src/worklet.ts) · [重采样](../extension/src/resample.ts) · [协议](../extension/src/protocol.ts) | tabCapture、offscreen、AudioWorklet，混音重采样为 16 kHz，1,024 样本即 64 ms 一帧 | 512 样本在理想均匀到达下平均省约 16 ms，消息数约翻倍。[网关](../engine/src/subtitle_service/app.py#L221)只接受 2,048 / 6,400 字节满帧，单改客户端会把 1,024 字节视为尾包并拒绝下一帧。若试须双端支持，回归旧帧、背压、尾包与 seek |
| [切分](../engine/src/subtitle_service/local_pipeline.py#L184) · [预览](../engine/src/subtitle_service/local_pipeline.py#L369) | Silero 阈值 0.5，最短语音 150 ms、静音 180 ms。活动段起点最多回看 500 ms，2.8 s 达限后回找 650–80 ms 内的 160 ms 能量谷，步进 20 ms。下一段左重叠 350 ms | 定位到更早的谷底并不意味着更早交出音频。必须让决策在更早的到达帧发生。1.2 s 草稿间隔下首次还受 1.6 s 下限约束 |
| [NeMo 桥](../engine/src/subtitle_service/local_pipeline.py#L727) · [原生解码](../engine/native/nemo_ane.mm#L617) · [Core ML](../engine/native/nemo_ane.mm#L1517) | NeMo-v2 619M Q8_0，S256/M560/L1024 编码桶、W8A16 编码，CPU 解码 W8A32，四线程大矩阵。hybrid 按需触发 beam，草稿 greedy。定稿两端各补 500 ms 零值 | 补零不等待未来 500 ms。profile 的 threads=6 与四线程内核分开。[CPUAndNeuralEngine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine) 允许 CPU 和 ANE。保留按帧时间去重及 [speech.cpp 降级](../engine/src/subtitle_service/local_pipeline.py#L881)，须区分全部过期合法空和无可用时间戳，异常分支仍有缺口 |
| [调度](../engine/src/subtitle_service/local_pipeline.py#L2058) · [草稿保护](../engine/src/subtitle_service/local_pipeline.py#L150) | ANE ASR 与 MT 各有 worker，定稿优先，草稿有独立 Event 和 draft_gen。短终稿有 beam 重试、草稿拼接或回退 | 提前断句会同时改变预览次数、重试和 MT 到达率。保留代次、水位、独立取消及真实 EOS。离线裸 ASR 缺少这部分影响 |
| [翻译](../engine/src/subtitle_service/local_pipeline.py#L1395) · [缓存](../engine/src/subtitle_service/mt_cache_contract.py) · [字幕网关](../engine/src/subtitle_service/app.py#L104) | Hy 继承 Qwen 的缓存、流式与停止处理。贪心、重复惩罚 1.05、假名屏蔽，EOS 120020，2 token 后首次增量，再每 4 token。历史上限 4 轮，滚动保留最近 2 轮，长间隔定稿重置 | 动态术语放在稳定前缀之后。逐步比较规范 prompt、实际输入、cache offset、可见 delta、停止原因和有效提交，防止上一句污染 |
| [显示](../extension/src/content.ts#L310) · [预览保护](../extension/src/preview_guard.ts#L14) | 短于草稿的流式结果可被暂时压住。DOM 诊断借助 rAF，生产路径调用增量判定，纯状态机测试不涵盖所有实际分支 | [rAF 在绘制前执行](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame)，本文 DOM 时间是显示代理。要另测全文改写、语义反转和首次可读 |

## 3. 代码审阅发现，按影响排序

### 高 · 可见字幕在后台异常时没有终态

[服务端异常路径](../engine/src/subtitle_service/app.py#L108) 和 [连接关闭](../engine/src/subtitle_service/app.py#L397) 在后台失败后停用连接，发错误并关闭。用真实本地 WebSocket、Silero、LocalSession、线程池、`on_delta` 做故障注入，ASR 替身核对首段采样位置后返回历史识别文本，MT 替身经真实回调发出增量，客户端确认收到 seq 1 后才令 MT 抛错。实测到本地协议客户端，未运行浏览器。观察到 `ready → caption_delta(1) → error(backend_error) → close 1011`，中间没有 `caption_discard(1)`。常规 length_limit 保护和这条路径不同。故障由实验注入，线上发生频率未知。

建议由当前连接的发送者维护已经成功发出 delta 且尚未终结的序号。仍可写时，阻止新提交，按发送顺序先撤销这些序号，再发错误并关闭。已发送真实 EOS 的序号不能再次撤销。传输本身已断时记录未完成并由前端清空旧 epoch，不能记为已送达。回归覆盖已发 delta 后异常、合法空、取消、repair 无 EOS、已完成后异常、断网、快速 seek 和迟到回调。必须穿过真实回调、WebSocket 和生产前端。

### 高 · 两次 Hy-MT3 实播清单无法核验翻译模型

历史 `candidate_hymt3` 和 `candidate_w8a32_hymt3` 的 `manifest.json` 定义 `roles.mt=hy-mt3-1.8b-8bit`，但 `models` 仅有 NeMo 和 Qwen3-4B，连模板摘要和停止 ID 也属于 Qwen。独立执行[已有清单校验](../p0/stage8_eval/contracts.py#L155)，两次均报 `roles.mt='hy-mt3-1.8b-8bit' missing from models list`，其他三臂的结构校验无错。[聚合器](../p0/stage8_eval/aggregate.py#L254)直接读取 JSON，G0 仅检查部分身份信息，因此报告中这个 PASS 不能证明模型制品完整。

本文沿用运行标签，依据是随跑 profile、v3.2 报告及当前组合 32 条翻译的复现。配置与复现支持该归属，无法补证旧模型文件的逐字节身份。本次本地权重摘要只用于新探针。后续从实际加载对象写入模型、revision、权重、tokenizer、模板、EOS 和约束身份，采集端校验本机制品，聚合端复用清单结构与角色校验。历史文件保留原样，正式比较重新跑。

### 高 · 正式晋级可能误过，当前真实数据又接不进正式裁决

- 重跑[聚合器](../p0/stage8_eval/aggregate.py#L291)与原报告逐字节一致。`stability_verdict=PASS` 只涵盖 G0/G1/G3，`short_playback_acceptance=FAIL`，正式 `BLOCKED`。旧对照有 32 条 WS 终稿、32 条 final DOM mutation 和 32 条 CDP 记录，但 CDP 缺 `kind`。[采集器](../p0/stage8_eval/run_chrome.mjs#L518)统计出 0 条可确认 final、32 条静默丢失。证据支持观察格式不兼容，实际是否漏显仍未知。
- [对齐器](../p0/stage8_eval/chrome_alignment.py#L174)只要片段中点落入参考或重合达到 100 ms 与参考长度 45% 中较大值，就可入选，最后一条 DOM 计时。例中单元 20 `なかったね` 被配给下一句的“真好啊，能被人带去呢”，21 又配给“嗯。”。26/26 仅是时间匹配。参考 `human_verified=false`，`first_useful_rate` 缺失。
- [聚合输出](../p0/stage8_eval/aggregate.py#L394)保留 `structural_dom`，人工结果只接入 holdout 和 human_review。[G2](../p0/stage8_eval/acceptance.py#L100)读取各臂 `availability` 和 `dom_latency`。只补旧版采集和一份 holdout 仍无法闭环。即便把 1,790 ms 当作有效定稿延迟，也超过两档上限。
- 用[现有通过样例](../p0/stage8_eval/tests/test_acceptance.py#L18)分别注入仅 1 场景 / 0.2 分钟、重复终态 1 次、首个有效字幕 P95 为 9,500 ms，或改选实时档且不提供首有效 P50/P95，[主裁决](../p0/stage8_eval/acceptance.py#L314)仍可返回 `PASS`。补齐短测输入后，重复终态一例呈现主结果 `PASS`、短测 `FAIL`。另有缺对照覆盖率、非有限 P95、未知档位仍可通过。反方向也有问题，实时档即使首有效 420/800 → 310/500 ms 且关键错误持平，[G4](../p0/stage8_eval/acceptance.py#L222)仍套用至少改善 25% 的规则，返回 `INCONCLUSIVE`。这些均为合成反例，历史真实报告仍为阻塞。

**修复顺序**　先用同一只读观察器给两臂记录 session、epoch、seq、kind、译文、事件、时钟和帧数，历史未知项保留缺失。再以人工确认的语义单元及实际可见事件做两臂关联，验证 manifest、模型身份、片源与分母。最后让主裁决拒绝未知档、非有限值与缺失的双臂对照，分别执行质量档的显著改善和实时档的质量不退化要求，逐档检查样本量、重复终态、首有效分位、完整语义遗漏、反转、质量区间与长播结果，并合并短测失败。缺字段、重复角色、零视频帧、无独立样本均不能通过。禁止把结构匹配直接复制成首有效指标。

### 高 · Hy-MT3 分数规则写反，形式有效的译文仍可错关键事实

[现有提示词](../engine/src/subtitle_service/local_pipeline.py#L1631)要求 `X分のY → Y分之X`。正确写法是 `X分之Y`，等价于 `Y/X`。`30分の1` 应为三十分之一。本机旧提示和 `1/30` 两种输入均译成“三分之一”。只修提示的局部探针同样出现该错，不能把所有错误都归因于提示。另有“52分”在 ASR 已变成 `5時2分`，翻译忠实输出“5点2分”。这两种问题要分别计分和处理。

### 中 · 预览会翻转含义，测量只挡住部分视觉变化

[预览准入](../engine/src/subtitle_service/local_pipeline.py#L120)允许以 `ない` 等语尾或足够长度触发。当前片段中 10 条预览有 6 条与终稿首字符就不同。seq 3 从“偶尔就不露面了”变为“偶尔让我见见你一面吧”。首个预览相对终稿通常早约 1.2 s，这是更早可见的时间，不能当成有效语义提前量。seq 20 也有草稿比终稿更贴合参考的情况。短字幕不缩回不代表意思稳定。

[定稿](../engine/src/subtitle_service/local_pipeline.py#L1395)可按采样位置在长停顿后清空历史，[草稿](../engine/src/subtitle_service/local_pipeline.py#L1560)缺相同起点条件。长空白后第一条预览可能带旧上下文，尚无因果对照。建议从同一有效历史快照派生两路，草稿不写正式 KV 或历史。分别统计首有效、首稳定、每百字擦除数、否定/施受翻转、撤销率和稳定可读时长，单独看长停顿与换场。

### 中 · 网关拒绝的翻译可能已经进入下句历史

[缓存校验](../engine/src/subtitle_service/local_pipeline.py#L1377)与[历史提交](../engine/src/subtitle_service/local_pipeline.py#L1459)接受真实 EOS、非空且无假名的输出。[网关](../engine/src/subtitle_service/app.py#L55)还要求有汉字且不含占位标记。例如单独输出 `52` 可以写入历史，随后被网关告警或撤销。这里是代码路径分析，未统计实播命中率。应在正式历史和 KV 提交前复用相同的内容判定，保留原始诊断、真实停止原因和拒绝原因。验证有可见增量后被拒的内容不会进入下一轮的实际 prompt。

草稿会先调用前缀同步，再记录回滚位置。即使文字历史不变，KV 前缀也可能被裁短并需重新 prefill。先用冷、热缓存和取消日志验证正确性及额外工作量，无需预先复制整份 KV。

### 中 · 时间戳读取异常可能被当成去重后合法空

[speech.cpp 降级](../engine/src/subtitle_service/local_pipeline.py#L965)在 token 总数大于零时跳过 getter 失败项，仍设置 `used_timed_filter=True`。若接口报告失败，部分 token 会丢失，全部失败会静默为空。正常的无时间戳回退和完整时间戳全部过期已有区分。另在 [ANE](../engine/src/subtitle_service/local_pipeline.py#L730) 有保留 ID 却 detokenize 失败时也会返回空。[本版原生函数](../engine/native/nemo_ane.mm#L1583)只在无效句柄或输出参数时返回非零，未观察到正常运行触发该路径。

建议只有完整取到时间信息才按水位过滤。接口失败显式走错误或可证明不重复的已有回退，不能直接放回含重叠的整段原文。用完整时间戳全旧、无时间戳、部分读取失败、全部读取失败、保留 ID 反解失败分别测两路与已发草稿的终态。以上是源码条件分析，不据此归因已测删字。

### 中 · 短测看不到的积压和复现缺口

- [音频与 MT 队列](../engine/src/subtitle_service/local_pipeline.py#L1813)中，音频水位在 ASR 取走时下降，已识别待译的 deque 没有相同的 20 s 音频上限。若 GPU 持续落后，音频水位不能代表字幕积压。本次历史到点排队很低。先在长播看最老待译音频年龄和队列趋势，仅在实测增长后考虑限制新草稿和既有过载路径，保持终稿顺序。
- [trace 聚合](../p0/stage8_eval/aggregate.py#L184)对缺会话标识或时间存在空字符串、零值兜底。缺无效性证据时也要检查真实 valid 与 EOS。应按会话隔离，缺关键值就阻塞相应分位。部分[旧实验入口](../p0/stage8_eval/run_p1b_vad_2x2.py#L22)与[预检](../p0/stage8_eval/preflight.py#L31)写有本机路径，后续复跑应改用参数或仓库相对路径。
- [缓存检查](../p0/stage8_eval/check_mt_cache.py)的 Qwen 15/15 不能替代 Hy 的首轮、续轮、4→2 裁剪、长空白、取消、真实 EOS 和回滚检查。将 profile 和模型身份纳入相同输入的冷缓存对照，同时校正示例与实际默认档说明。

## 4. 时延预算，逐条算还能省多少

先分清三个[计时指标](live_video_translate_stage8_plan_20261126/03_measurement_contract.md#L43)。**首有效**从人工标注的开口时刻算到第一次看到正确且可理解的中文。**首稳定**从语义单元起点算到第一次看到此后未被实质撤回的有用内容。**终稿延迟**从语义单元结束算到最终译文显示。早期如果先译对再推翻，前两项会分离。本次 Chrome 数据只能算第三项的结构代理，不能回答前两项究竟多久。

### 三代历史 Chrome 120 秒，口径统一为近秩 P50 / P95，单位 ms

| 组合 | 原生 ASR total | MT | PCM 覆盖段末至 WS | 参考末至终稿 DOM | 2 秒内结构匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 + Qwen3-4B | 52 / 207 | 356 / 540 | 653 / 976 | 836 / 2,097 | 23/26 |
| FP32 + Hy-MT3 | 52 / 186 | 193 / 273 | 440 / 767 | 631 / 1,815 | 26/26 |
| W8A32 + Hy-MT3 | 46 / 106 | 182 / 272 | 371 / 764 | 694 / 1,790 | 26/26 |

v3.2 对原生 ASR 用线性插值，P95 分别为 175.72、184.85、102.92 ms，本次同法可复现。三次 ASR 样本量为 35、34、33，终稿为 32、33、32。切点不完全相同，单轮横向比较不能把每个变化都归到一个组件。最近候选掉帧 247/3,599（6.86%），关字幕 7.36%，RSS 峰值约 3,036 MiB，压力量表正常，swap 增量 0。短测没有观察到掉帧劣化，无法由此推出零资源争用或长播稳定。

### 慢的是哪几句

[逐段明细](experiments/stage8-review-2026-12-12/chrome-segments.csv)中，能量谷强切 15 条等待放行 P50/P95 约 325/514 ms，自然断句 9 条约 128/132 ms，尾段 8 条约 71/133 ms。ASR 和 MT 排队 P95 分别约 0.16、0.20 ms，浏览器接收至 DOM 约 4.8/9.5 ms。还有 1 个 ASR 空段未进入翻译。

[逐单元明细](experiments/stage8-review-2026-12-12/chrome-units.csv)中 7/26 超过 1,200 ms，5/26 超过 1,500 ms，7 条全部对应能量谷。下面各行按同一事件链分解，单位 ms。

| 参考单元 / seq | 参考末至片段末 | 等到切分放行 | ASR | MT | 其余时间约 | 终稿 DOM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07 / 8 | 1,056 | 456 | 102 | 130 | 80 | 1,823 |
| 09 / 11 | 950 | 448 | 44 | 272 | 76 | 1,790 |
| 18 / 21 | 927 | 514 | 47 | 182 | 105 | 1,775 |

参考字幕结束不等于声学说完。本片有 4 条负延迟，时钟不确定度最高约 8.15 ms，仍存在台词边界和配对误差。26 条的 P95 只由第二慢的单元决定。上述三句应优先人工听定最后音节、确认每个译文的语义归属，再判断能提前多少。

### 固定切点与匹配关系，逐事件做反事实

对每条终稿从实际时间扣除对应阶段节省量，再对每个单元的全部候选重新取最晚事件并求分位。未模拟新的队列、切点、文字、预览和资源争用，结果只说明优化杠杆。各列为 ms。

| 假设 | 段末至 WS P50 / P95 | 参考末至 DOM P50 / P95 | DOM P95 回收 |
| --- | ---: | ---: | ---: |
| 观测值 | 371 / 764 | 694 / 1,790 | — |
| MT 1.3 倍 | 326 / 702 | 661 / 1,733 | 57 |
| MT 2 倍 | 279 / 652 | 623 / 1,684 | 106 |
| ASR 2 倍 | 342 / 742 | 672 / 1,768 | 22 |
| 两者 2 倍 | 248 / 629 | 590 / 1,661 | 129 |
| 两者耗时归零 | 133 / 514 | 445 / 1,546 | 244 |
| 仅把放行等待压到最多 200 ms | 371 / 517 | 605 / 1,568 | 222 |
| 仅把放行等待归零 | 232 / 317 | 412 / 1,368 | 422 |

最后两项是诊断假设。有的谷底只能在后续音频到达后确认。若同一帧才决策，往前移动切点只是把时间从第一列分解项挪进第二项。要到 1.2 s，必须改变真正决策时刻或句子归属，同时保住信息。单独换更快的推理实现无法达到该短片目标。

## 5. 本机新增实验与质量归因

### 实验 A，真实捕获音频重切，再用 EP01 全集验证方向

用原 120 s Chrome PCM，真实 Silero + `_SmartSegmenter` + 本机原生 NeMo hybrid，基线重现 33/33 个 ASR 片段的起止及原始文字。为排除最后一句只录到一半，评分统一取中点早于源时间 115 s 的窗口。26 条参考共 351 字。窗口含无文本段，放行时间按触发该片段的音频帧计。下面的 CER 包含全部参考，未译成中文。

| 上限 s / 静音 ms | 窗口 / 有文本 | 替换 / 删除 / 插入 | CER | 参考末至音频放行 P50 / P95，ms |
| --- | ---: | ---: | ---: | ---: |
| 2.8 / 180 | 32 / 31 | 18 / 68 / 10 | 27.35% | 401 / 1,497 |
| 2.8 / 140 | 32 / 31 | 18 / 69 / 10 | 27.64% | 401 / 1,497 |
| 2.6 / 180 | 34 / 32 | 12 / 81 / 6 | 28.21% | 286 / 1,354 |
| 2.4 / 180 | 37 / 35 | 29 / 93 / 7 | 36.75% | 286 / 1,297 |
| 2.2 / 180 | 43 / 38 | 29 / 61 / 6 | 27.35% | 274 / 1,474 |
| 2.0 / 180 | 45 / 39 | 18 / 71 / 6 | 27.07% | 209 / 1,154 |

2.4 s 有明显局部退化，阈值和质量不呈单调关系。另取同集原始 2,690 s PCM 与 654 条参考，跑完整两臂，固定 180 ms 静音、350 ms 重叠、500 ms 零填充。沿用现有时间戳过滤，两个实验均未检出无去重保护的重叠。未启用草稿救回、MT、浏览器和实时节拍。

| EP01 全集 | 2.8 s | 2.0 s | 读法 |
| --- | ---: | ---: | --- |
| 总片段 / 有文本 / 强切 | 947 / 876 / 526 | 1,294 / 1,174 / 873 | 多 298 个潜在翻译请求，尚未计 token 和取消成本 |
| 含场景外文本的全片串接 CER | 3,602/9,874，36.48% | 3,569/9,874，36.15% | 净少 33 个编辑，未达到 2 个百分点的普通 ASR 首筛目标 |
| 82 场景固定分母 CER | 32.21% | 31.85% | 33 场改善、34 场变差、15 场持平 |
| 场景内替换 / 删除 / 插入 | 844 / 2,117 / 219 | 1,071 / 1,791 / 283 | 少删 326，多替换 227、多插 64。更全不等于更忠实 |
| 结构匹配 / 1.2 s 内放行 | 623 / 535 | 625 / 590 | 均以 654 为分母，丢 6 条、补 8 条 |
| 固定分母放行 P50 / P95 | 215 / 2,104 ms | 218 / 1,448 ms | 缺失排在全部有效值之后。只看匹配项时 P95 为 1,646 / 1,225 ms |

按场景配对重采样，CER 变化（短窗减基线）的探索性 95% 区间为 **−2.27 至 +1.58 个百分点**，跨过零。按起点在第 30 分钟及之后的 44 场单看，编辑从 583/1,968 增至 631/1,968。全片平均掩盖了部分场景退化。固定分母 P95 在第 622 位，距 623 个可匹配项的边界很近。两臂分别有 254、241 条在参考末之前放行。不能据此判断语义已经交付。详见[逐场景](experiments/stage8-review-2026-12-12/ep01-scenes.csv)及[逐参考](experiments/stage8-review-2026-12-12/ep01-release.csv)。

### 实验 B，Hy-MT3 输入对照和连续历史

单次加载本机 8bit 制品，每例新会话，用生产 `translate`、真实增量回调、规范 prompt 哈希与 `chinese` 门卫。共 13 对 26 次，全部真实 EOS 且形式有效，55 次增量。6 对分数各自仅 5/6 数值正确，3 对时间为不变输入。3 对术语提示使 `ポケベル` 从“对讲机”变成“寻呼机”，`シャーペン` 从“铅笔”变成“自动铅笔”，“茶杯”保持正确。另一个不带提示的无关词对照不变。这是[定向反例](experiments/stage8-review-2026-12-12/mt-cases.csv)，样本少且有人工指定答案，没有测到整集泛化。

多次加载的提示实验触发内存守卫。随后把重新切分的日文按时序送入同一模型，带历史和实际段起止。2.8 s 臂 32/32 条可复现原翻译，2.0 s 臂两次只完成 28/40 和 22/40。出现 `もう50。` 与 `2分だけど…` 分开译成“已经50了”和“只有2分钟…”，`たまには顔見せない。` 和 `あげな` 分开译成“偶尔就不露面了”和“给吧”。手填中文分数提示可纠正个例，却也出现“翻译成功率”“待十二分之七”等提示残留。

两轮连续实验起始 swap 约 3.5 GiB，新增峰值为 0，系统压力连续达到 level 2，约 21 s 退出。把 [MLX 空闲缓存上限](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html)设为 64 MiB 也没有解除压力。该限制不控制活跃权重及全机工作集。**两轮均中止，不能比较完整中文质量或连续速度**。离线密集提交、已有系统负载和模型占用尚未分离，不能归因于内存泄漏或断言 32 GiB 不够用。

### 旧样本能揭示的质量空间

1. **先查删字。** Dev60 人工参考窗共 850 字，hybrid 分单元 S/D/I 为 78/193/15，CER 33.65%。38/60 有删字，最严重 10 个单元贡献 110/193。多人卡拉 OK 的 12 条 CER 42.68%，其中删 62 字。专名组 37.50%，删 44 字。独白叠音乐组 9.43%，删 4 字。即使喂给参考窗口仍会漏听，需回听分离转写标准、切断、叠人声和模型本身。若其他错误不变，少删约 10% 可回收约 2.27 个百分点。全串 CER 30.82% 会抵消部分跨边界错误，应保留逐条统计。
2. **候选里到底有没有答案。** Batch 4B 全量 beam 的 Dev60 top-1 284/850，参考选 top-4 最优为 244/850，48 个错误中 16 个可改善，仅 2 个能完全修好。168 窗为 800 → 707 个编辑，31.18% → 27.55%。v3.2 另列困难 20 条，6 条部分改善、0 条完全修好。三个集合和 hybrid 主链不同。这是有参考答案的上界，不能与删字潜力相加。优先对已有 beam 候选试小词表，先别给每段增加二次解码。
3. **音乐要看误上屏。** 四个探针是同一 60–70 s 音乐段强制每 2.5 s 送模型。NeMo 4/4 有输出，Cohere 两档 0/4。三代 Chrome 同区间没有重叠的 VAD 放行、预览或 WS 终稿。该段只能锁定单模型负例。另标纯音乐、歌词、对白叠乐、短应答、环境音，测每无语音分钟误上屏次数，同时看弱语音召回、关键删词和合法空。
4. **分开看识别与翻译。** 旧 MT 首筛是 18 条困难加 8 条保护样本，和 Chrome 26 条不同。[脚本](../p0/stage8_eval/run_round1_mt.py#L61)使用冻结历史和旧 Stage 6 ASR。干净日文上 Qwen 的 chrF2 为 11.49，Hy 的原始 / 有效 / 固定分母分别 13.18 / 13.54 / 13.10，交付 25/26。旧识别输入上两者 15.53 / 17.47，均 26/26。输入、提示和缓存策略有差异。v3.2 后续 H2 记录双轨 26/26，未以该数字覆盖原始报告。后续用同一语义单元同时跑参考日文、现役识别、候选识别，盲判每条是源句已错、译错、分段损失还是漏显。

## 6. 外部调研如何落到这台 Mac

筛选依据依次为日语口语和中译能力、公开可固定制品、16 kHz 输入和时间戳、M1 Pro 上能否与视频和译码共存、是否已有同片反证。以下是上游能力及迁移建议，外部数字只作背景。模型卡、源码和论文截至本次检索，部署前需固定实际 revision。

### ASR、端点与预览

| 来源 | 可用部分 | 本地取舍 |
| --- | --- | --- |
| [ReazonSpeech](https://github.com/reazon-research/ReazonSpeech) · [NeMo-v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) · [speech.cpp](https://github.com/nyosegawa/speech.cpp) | 已有 619M 日语 RNN-T、绝对时间去重和硬件拆分 | 保持定稿。DeNA / NVIDIA Nemotron 旧臂固定分母 CER 44.47% / 55.29%，有效仅 53/60 和 43/60，交付 P95 缺失。Cohere Nano / 2B 为 36.35% / 34.71%，均未胜出 |
| [Parapper-ASR](https://github.com/Parakeet-Inc/Parapper-ASR/blob/main/documents/how-to-use.md) · [Kanaria](https://huggingface.co/Parakeet-Inc/kanaria) · [Namo Japanese](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Japanese) | 日语流式草稿、独立定稿、形态素判结束，弱边界可再判 | 首先借断句策略。若只试一个新 ASR，选 Kanaria CPU ONNX 做离线同段对照。查词/帧时间戳与重叠语义后才考虑接入。双模型等单链首有效结果证明确有瓶颈 |
| [Silero](https://github.com/snakers4/silero-vad) · [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD) · [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/endpoint.cc) | 流式语音证据、尾静音与最大话轮组合，非流式音频事件分类可做标注辅助 | 先跑同 PCM 影子对照，保留弱语音反例。NeMo 分段运行无法凭空取得实时 blank 轨迹 |
| [LocalAgreement](https://aclanthology.org/2023.ijcnlp-demo.3/) · [自适应切分](https://aclanthology.org/2022.acl-long.542/) · [SimulStreaming](https://github.com/ufal/SimulStreaming) | 相邻解码共同前缀、语义边界、限制未来依赖 | 日文前缀稳定仍可能在句尾否定或改变施受。只在已经有两次假设时比较，不为每个片段强制等两轮。Whisper 专有的注意力对齐不能直接套给 RNN-T |

更多候选包括 DeNA 抗噪模型、Kotoba、独立日语 Nemotron、TEN VAD 和热词方案，详见[上游证据附录](live_video_translate_asr_sources_2026-12-12.md)。

### MT、MLX 与原生推理

- [腾讯官方说明](https://github.com/Tencent-Hunyuan/Hy-MT3/blob/main/README_CN.md)和 [1.8B 模型卡](https://huggingface.co/tencent/Hy-MT3-1.8B)提供术语和背景输入。先保持当前贪心解码与假名屏蔽，分别测纠正分数示例、无额外系统提示、命中词条和历史长度。官方抽样建议与本库贪心不同，避免同时换采样、模板和量化。固定节目角色别名、称呼及物品译名，只注入当前命中且无歧义的少量词条。加入错词表、同音异人、跨场景未命中和提示泄漏负例。
- [当前 8bit](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-8bit)约 1.90 GB，[4bit](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-4bit)约 1.04 GB，另有 [6bit](https://huggingface.co/translate-studio/Hunyuan-MT3-1.8B-6bit-MLX) 和 [7B 4bit](https://huggingface.co/Xylolabs/Hy-MT3-7B-MLX-4bit) 约 4.35 GB。制品大小只描述文件。若干净负载下仍有内存压力，先在固定 tokenizer、模板与 EOS 的前提下试 1.8B 4bit，退化再测 6bit。7B 先单独离线做难句对照，不让两套大模型常驻。
- 32 个定稿实际送入 token 的 P50/P95 为 23/77，生成 6/11。按缓存命中、上下文裁剪、首 token、后续 token、约束处理和取消浪费拆解。[mlx-lm 0.31.3](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/generate.py#L455-L466)已有异步求值，先核对[模型实现](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/hunyuan_v1_dense.py)与缓存超前位置，再决定是否融合采样。只有新的归因达到关键路径 20% 或 P95 50 ms 量级，再开内核实验，同例目标至少快 15% 且保持精确性。
- [Vesperforge](https://github.com/darkskygit/Vesperforge/blob/main/native/row_exact_qmv.hpp)可参考多行共享权重与精确性验证，[Earshot](https://github.com/rjwittams/earshot/blob/main/src/live.ts)更适合借用实际耗时预算和终稿优先。[NanoAttention](https://github.com/justrach/nanoattention) 与 [cohere-asr.c](https://github.com/antirez/cohere-asr.c) 的模型路径不能直接换算成 Hy 加速。当前原生解码已做多行共享，旧剖析里归一化和排序比重很低。重新归因有证据后才考虑融合，必须保留完整 log-sum-exp、跨假设分数和并列排序。
- [TranslateGemma 4B](https://huggingface.co/google/translategemma-4b-it) 和 [MLX 4bit 转换](https://huggingface.co/mlx-community/translategemma-4b-it-4bit)可作为不同模型家族的日中对照。须按官方翻译模板给出源语言、目标语言和正文，先核对 MLX 转换后的模板与停止符，再比较同一批长尾错译、首 token、内存和假名。若 Hy 的源句已错，不把额外预算花在这条线上。
- [SeamlessStreaming](https://github.com/facebookresearch/seamless_communication/blob/main/docs/streaming/README.md)提供端到端同时翻译的研究对照。现有流水线可单独识别听错、翻错、迟交和重写，直接换端到端模型还须验证日中方向的 Mac 后端、增量归属、终态和时间对齐。当前缺少本机净收益证据。
- [LiveSub](https://github.com/lujcmss/LiveSub)提供同平台日中实时字幕的 UI 与断句参考。其 spoken-end 计时与本库 SRT 末到 DOM、硬件和样本不同。若需低内存备选，先复用[仓库 Apple Translation 探针](../p0/apple-translation.swift)和同一份日文，不迁移整套采集。另对照了[浏览器日语字幕 crisp-caption](https://github.com/CKwasd/crisp-caption)与[Tauri 日中字幕 live-translator](https://github.com/drasnut66/live-translator)，适合比较展示和交互，未找到可直接套用在本机同片的计时证据。
- [chrF](https://aclanthology.org/W15-3049/)、[COMET](https://github.com/Unbabel/COMET) 和 [TransRubric](https://github.com/Tencent-Hunyuan/Hy-MT3/blob/main/TransRubric/README.md)可帮助排查文本差异和错误类别。日剧多省略、意译和角色关系，采用[实时字幕评测](https://aclanthology.org/2021.mtsummit-asltrw.4/)与[改写研究](https://aclanthology.org/2023.eacl-main.270/)的时间和稳定性视角，最终保留人类盲判。没有调用外部付费评审。

## 7. 推荐实施顺序与停止条件

### 第一步，先得到可信的 A/B

1. 修复第 3 节的终态、观察器和门禁。以故障注入及缺字段样例先做红测，覆盖可写异常、真实断连、取消、背压和时间戳合法空。旧对照只增加观察，不改模型、时序策略和语义。
2. 冻结源码、扩展、profile、权重、动态库、音频、参考映射和阈值摘要。每臂记录新 session、epoch 与有效 profile。以 Chrome 相同媒体、播放速率、窗口和惯常系统负载做关字幕、旧基线、当前栈对照。开发集建议同配置交替顺序至少三轮，逐轮报数，避免把同一段重播当成新独立样本。
3. 开发集先听定 7 条慢句和所有配对歧义，再补数字、否定、施受、称呼、短应答、弱语音、纯乐、多人重叠及换场。为每个语义单元标注开口、最后可辨音节、对应可见译文和语义归属。分别记首条正确可理解的中文、首条此后未被实质撤回的有用中文，以及终稿。精确关联一对多、多对一和未覆盖，盲评人同时看视频与字幕时序。

### 第二步，做能提前放行的日语端点

**建议只在现有 `_SmartSegmenter` 和草稿结果之间试一个决策点。** 不引入第二套正式字幕或将整条会话交给新模型。

1. 自然停顿照旧。连续语音从约 2.0 s 开始，使用**此刻已经收到**的音频、已有草稿的末尾 token/frame 和最近能量谷评估候选。若现有草稿只有字符串，先仅记录影子决策，补齐词尾与采样位置的对应后才允许真切。迟到、跨代、在候选谷之后才说完的词均不能给旧切点背书。
2. 证据同时满足时才提前交给定稿 ASR。要求谷前已形成可独立理解的述语，重叠词边界可靠。单独的 `ない`、助词悬空、数字待单位、正在拼人名、否定或授受关系未明都延后。没有及时草稿直接走现有 2.8 s 路径，不为判断追加阻塞。保留 350 ms 左重叠、去重水位、原有 flush 和唯一终态。
3. 比较 A 现状、B 固定 2.0 s 压力对照、C 仅有证据时提前，其他参数不变。再单独比较 D 只改预览准入，避免混淆。建议把开发集 P95 放行改善 ≥300 ms 设为进入实播的探索目标，约为全片固定短窗观测收益的一半。关键漏译、错误事实、语义翻转或积压增长则退回，继续查源句。此目标不替代正式门槛。
4. 实播时若终稿在排队，跳过尚未开始的草稿，并按最近实际耗时估计剩余可用时间。最多保留一个可取消预览，过时结果不交付。若首有效中文没有提前，保留旧调度。无真实排队或浪费证据时不改线程数。

### 第三步，在保持实时性的前提下提升忠实度

- 先独立纠正分数规则，锁定 `30分の1`、`三分の二`、百分比、52 分钟 / 5 点 2 分和否定疑问。对高确定性的值把日中两侧归一为同一数值和单位，先只对照记录。出现可重复错误后，再试在**交付前**局部约束或一次有预算的重译。重译也必须真实 EOS，失败依照已有协议撤销。单独比较阻塞首字与错误率，避免不加区分地替换数字。
- 对同片专名和术语分两处验证。源句已对只加命中译词，源句有错先查 N-best 是否含正确读音，再尝试受限重排。错误词表必须不造成新误插。先对 10 个高删除单元及弱语音回听，依次比较输入是否有声、窗口是否截断、原始解码、时间戳过滤、草稿救回、网关交付，找到首次丢失的位置再改。
- 对译文上下文用相同输入顺序比较 0 / 2 / 4 轮历史，保持模板、解码和缓存一致。保存人称、昵称、敬语、换场污染、长停顿首句与延迟。A/B 只保留有可重复收益的组合。若仍卡在模型本身，再开启上游候选单臂筛选。

### 第四步，按目标验收与回滚

依照[人工判分口径](live_video_translate_stage8_plan_20261126/03_measurement_contract.md#L83)，E3 包括导致误解的关键名词、关系、因果或语气错误，E4 包括主客颠倒、否定翻转、关键数量或时间错误、核心事实编造或遗漏。能听清却完全没有字幕按严重遗漏计。关键错误率以全部可评语义单元为分母，同一单元有多个 E3/E4 只计一次。

下列数字沿用[项目提议门限](live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json)，须在正式候选运行前冻结。当前代码没有完整执行这些要求。

| 项目 | 通过条件 |
| --- | --- |
| 通用 | 全部固定单元有效终稿 ≥98%，首有效 ≥95%，2 s 内定稿 ≥95%，覆盖率相对下降 ≤0.5 个百分点。缺失以 null 保存，延迟排名按正无穷，不能只计成功样本 |
| 默认质量提升 | E3/E4 单元相对减少 ≥25%，场景配对改善 95% 区间下界 >0，新保护 E4 和关键信息回退为 0。终稿 DOM P95 ≤1,200 ms，且增加 ≤min(100 ms, 基线 10%)。首有效 P95 同相对限制，遗漏和反转不升 |
| 默认实时性提升 | 首有效中文 P50、P95 均至少提前 20%，终稿延迟和资源同默认质量档。关键错误、完整语义遗漏、撤销和反转不增加 |
| 可选质量档 | 质量满足默认质量档，终稿 P95 ≤1,500 ms，终稿与首有效 P95 相对增加均 ≤300 ms |
| 资源与稳定 | 压力正常再启动，swap 增长 >256 MiB 或黄/红持续 ≥10 s 即停止。掉帧率相对关字幕增加 ≤1 个百分点，无持续队列或 swap 增长、无错序、漏终态或旧 epoch 提交 |

开发阶段先用同机 1× 连续回放通过资源关。分别保留系统空载、只播视频、视频加当前栈和视频加候选的起始压力及 swap，按分钟比较服务 RSS、MLX 活跃与空闲缓存、队列年龄、掉帧和系统压力。每次只保留一套推理服务，区分全机负载和候选引入的变化。若常用负载下重复触发守卫，先试较小 MT 权重或减少无效草稿，再考虑双 ASR。只把一个冻结候选送到至少 1 部未调参剧集、10 个连续场景、15 分钟的独立留出集。单人盲评后复核，按场景配对重采样 2,000 次，种子 20261126。样本或事件太少就保留不确定结论，不能反复用同一留出集调参。合格后与冻结基线做真实 Chrome 45 分钟 1×，分三段报告，另加 10 分钟暂停、seek、恢复和切视频。覆盖一次强制 ANE 回退、运行中取消、历史裁剪和连续 seek。

先冻结可回退的原有整组制品，默认档切换另须明确授权。出现关键回退或资源异常就停止候选。停止接收、取消旧 epoch、等 worker 收口，恢复整组 engine、native、extension、profile 和模型，再跑短回归。**当前最值得交付的下一个结果是一张能逐句追溯的“首个可信中文、终稿、关键错误”对照表。** 它可以验证这台 Mac 上的短窗收益是否真的传到了用户眼前。
