# 日语 ASR、语音检测与流式端点上游证据

[返回审阅主文档](live_video_translate_review_2026-12-12.md) · [实验口径与数据](experiments/stage8-review-2026-12-12/README.md)

核查日期为 2026-12-12，目标机器为 M1 Pro（10 核 CPU、16 核 GPU、32 GiB）。建议保留 W8A32 NeMo-v2 ANE hybrid 作为定稿基线，先量化纯音乐误报与弱语音漏检，再在同样切分下限量首筛不同模型。若只启动一个新 ASR 对照，优先选 Kanaria v1.0 的 CPU ONNX 制品，理由是日语专用、同属 RNN-T、有发行方导出的可固定制品，且可以在 Metal 运行 MT 时独立测 CPU 代价。

## 本库实测约束

- V3.2 报告记录，Dev60（60 段，850 个参考字符）上 NeMo-v2 hybrid 的 per-unit CER 为 33.65%，DeNA 和 NVIDIA 两个 Nemotron 3.5 定稿臂分别为 44.47% 和 55.29%，均出现更多空输出。Cohere 2.0 Nano 和 2B 分别为 36.35% 和 34.71%，未达晋级条件。维持已做出的定稿裁决。Cohere 两臂在音乐探针均为 0/4 幻觉，而 NeMo 为 4/4。这四个窗口来自同一段纯音乐，足以构成回归用例，覆盖面仍有限。三代 Chrome 在该 10 秒内均未见重叠的放行或字幕事件，不能把 4/4 当作线上误报率。[V3.2 §6.1–6.2](live_video_translate_optimization_plan_v3_2026-12-08.md#61-phase-0stage-8-round-1-实测结果)

- W8A32 + Hy-MT3 的真实 120 秒 Chrome 窗口记录 ASR P95 102.92 ms（线性插值，按近秩为 105.69 ms）、参考单元结束到 DOM 定稿 P95 1789.87 ms、2 秒内 26/26。两次 Hy 实播清单中的 MT 角色引用缺失，历史组合按运行配置标注。整体验收仍为 BLOCKED。两种耗时的计时起点不同，归因时读配对 trace 的 PCM 到达、VAD 放行、排队、ASR、MT、DOM 时间。V3.2 中同一 CER 的早期摘要和后续表格列出不同编辑数，本附录引用 §6 实测表的百分比，编辑数以对应实际产物的口径复核。[V3.2 §6.5](live_video_translate_optimization_plan_v3_2026-12-08.md)

## 本地识别模型

| 模型 | 已核查的上游契约与许可证 | 本库用途 |
| --- | --- | --- |
| ReazonSpeech NeMo-v2 619M | Apache-2.0。FastConformer RNN-T，3000 个 SentencePiece unigram token，编码器配置含局部注意力及全局 token，官方示例是单段或长音频转写。 [官方模型卡](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | 本库的有限分段、重叠、绝对采样位置及去重由 ASR 适配器负责。继续用 ANE 编码与 CPU hybrid 解码进行定稿。 |
| ReazonSpeech K2 v2 159M | Apache-2.0。日语 transducer，官方库通过 sherpa-onnx 使用，本库 P0 走离线识别入口。 [官方仓库](https://github.com/reazon-research/ReazonSpeech) · [权重](https://huggingface.co/reazon-research/reazonspeech-k2-v2) | 已有轻量 CPU 对照和专名实验入口，可复用来验证词表方案，独立核实与当前 ANE 的质量差距。 |
| Kanaria v1.0 262M | Apache-2.0，NOTICE 说明含源自 K2 v2 与 MIT 的 ModernBERT-Ja-70M 的初始化权重。官方提供 16 kHz mono 单句 RNN-T、FP32/INT8 encoder 及同一 predictor/joiner。在作者五套测试中对 K2 v2 有改进，候选表没有本库 NeMo ANE。 [官方模型卡和 ONNX 契约](https://huggingface.co/Parakeet-Inc/kanaria) · [GGUF 端口](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/kanaria.md) | 新的 CPU 首筛选项。先固定 NeMo 同段 PCM 和时钟，核实短窗口的合法空、词级时间戳或 token frame 能否支持重叠去重，再考虑线上 A/B。 |
| DeNA Nemotron 3.5 0.6B ja-dialogue | OpenMDW-1.1。cache-aware RNNT，其 560 ms 模型卡给出了合成应答以及噪声集的读音 CER。80/320/560/1120 ms 是上下文设置对应的时间，完整上屏时间还含收包、端点及后续链路。 [官方模型卡](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue) · [speech.cpp 端口](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/nemotron-asr-streaming.md) | 已筛掉定稿路径。仅当首字延迟有独立改善空间时，才用现成状态式实现验证草稿收益。 |
| Parakeet Inc. Nemotron 3.5 Japanese v0.1 | OpenMDW-1.1。另一个基于 NVIDIA 的日语微调。INT8 ONNX encoder 带缓存，FP32 RNN-T predictor 保存 LSTM 状态，发行规格支持 80/160/320/560/1120 ms。表格是 PyTorch checkpoint 评测。 [官方制品和模型卡](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese) | 候选草稿臂。旧 DeNA 负结果属于另一个权重及本库定稿任务。先证明更快的首个稳定草稿有收益，再承担双 ASR 与撤销复杂度。 |
| DeNA Parakeet-ja-dialogue / Haas-ja-dialogue | 前者 CC-BY-4.0，后者 Apache-2.0。两者加了空标注噪声做微调，作者的 40 段无语音噪声经 Silero 后由 38/40、6/40 幻觉分别降至 0/40，广播参考集读音 CER 则均退化。作者噪声集包含咖啡馆、地铁、街道和厨房。 [Parakeet 模型卡](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) · [Haas 模型卡](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) · [GGUF 端口](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models.md) | 如果本库确认误报来自已通过 VAD 的片段，可用其验证噪声空输出的迁移性。真实剧集 BGM 和弱语音召回须重测。 |
| Kotoba Whisper v2.0 / v2.2 | Apache-2.0。v2.0 是日语 Whisper 蒸馏，官方配置为 2 层 decoder。v2.2 在 v2.0 上集成标点及说话人分离，后者另用 pyannote 制品。一份社区 Core ML 转换声明关闭 token 时间戳。 [v2.0 模型卡](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) · [v2.0 配置](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0/raw/main/config.json) · [v2.2 模型卡](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2) · [MLX 转换](https://huggingface.co/kaiinui/kotoba-whisper-v2.0-mlx) · [Core ML 转换](https://huggingface.co/yslinear/kotoba-whisper-v2.2-coreml#notes) | 需要不同架构的难例对照时，可先以 v2.0 复用相同音频窗口。v2.2 全流水线增加与当前目标无直接关系的组件。 |
| OpenAI Whisper large-v3 / turbo | 官方代码和权重为 MIT。turbo 将 large-v3 的 decoder 从 32 层减到 4 层。whisper.cpp 支持 CPU、Metal 和 Core ML 编码器，有单独的 VAD 与流式样例。 [Whisper 官方仓库](https://github.com/openai/whisper) · [turbo 模型卡](https://huggingface.co/openai/whisper-large-v3-turbo) · [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | turbo 已在本库 G3 淘汰。可以参考官方解码护栏与流式策略。 [G3 结果](experiments/stage8-2026-11-27/README.md) |
| Cohere Transcribe 2.0 Nano / 2B | Apache-2.0。450M / 2B，支持日语与词时间戳。cohere-asr.c 的流式模式先填满切片，再在独立上下文内输出 token，无法回改先前输出。 [官方模型说明](https://docs.cohere.com/v2/docs/transcribe) · [cohere-asr.c 的实时切片](https://github.com/antirez/cohere-asr.c#long-audio-and-streaming) | 保留为误报诊断对照。重新接入全量在线 ASR 会重做已经失败的晋级路线。 |
| Qwen3-ASR 0.6B / 1.7B | Apache-2.0。官方 vLLM 流式接口当前无时间戳。MLX 社区有本地 0.6B / 1.7B 制品，另有 ForcedAligner，流式和时间戳需据实际适配版本验证。 [官方流式契约](https://github.com/QwenLM/Qwen3-ASR#streaming-inference) · [0.6B 权重](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) · [MLX 端口](https://github.com/Neywa-Labs/mlx-audio#qwen3-asr--forcedaligner) | 本库已淘汰 1.7B-8bit。0.6B 尚无本库胜出证据，优先级低于 CPU 对照，也须计入和 Hy-MT3 的 Metal 资源竞争。 |
| Voxtral Mini 4B Realtime 2602 | Apache-2.0，日语在官方覆盖内。原生因果流式，作者以 480 ms 为推荐转写延迟，实测表展示更短延迟时的日语质量代价。ExecuTorch 有 Apple Metal 与 MLX 路径。 [官方模型卡](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) · [ExecuTorch 运行说明](https://github.com/pytorch/executorch/blob/main/examples/models/voxtral_realtime/README.md) | 备选架构对照。其模型延迟参数不能与本库 DOM 指标直接比较。当前可先验证轻量 CPU 路径，避免在实时播放时增加持续 GPU 负载。 |

## 弱语音、音乐与端点

### 上游实现

- Silero VAD 提供 ONNX/JIT 和 16 kHz、8 kHz 路径，MIT。参考 `VADIterator` 提供起止阈值、最短静音与边界补偿，在线状态要按会话维护。当前仓库用固定 SHA 的音频模型和 sherpa-onnx，`silero_config` 设置 `threshold=.5`、`min_speech_duration=.15`，静音时长由 profile 指定。Silero 仓库当前版本的行为不能直接套用到本库固定制品。 [Silero 仓库](https://github.com/snakers4/silero-vad) · [在线迭代器](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py) · [本库管线](../engine/src/subtitle_service/local_pipeline.py#L184)

- FireRedVAD 公开流式 VAD 与非流式音频事件检测，代码和权重均为 Apache-2.0。其语音、歌唱和音乐的事件输出属于非流式 AED。对该项目最直接的价值是做纯音乐、歌曲人声与语音叠 BGM 的离线诊断。仓库已有 Silero v6.2 和 FireRed 流式 ONNX 的对照脚本，历史实验的端点参数与现用 180 ms 不同。 [FireRed 官方仓库](https://github.com/FireRedTeam/FireRedVAD) · [官方权重](https://huggingface.co/FireRedTeam/FireRedVAD) · [仓库实验脚本](../p0/exploration.py#L341)

- TEN VAD 有 16 kHz、10/16 ms hop 的 ONNX 路径，并已获 sherpa-onnx 集成。仓库许可证按 Apache 2.0 加 Agora 竞争及部署用途限制。上游精确率和召回率图不提供本库剧集弱语音/BGM 的切换阈值。 [TEN VAD 契约](https://github.com/ten-framework/ten-vad) · [TEN VAD 许可证原文](https://github.com/ten-framework/ten-vad/blob/main/LICENSE)

- OpenAI Whisper 将 `no_speech_prob` 与平均 logprob 联合判静音，使用压缩比探测重复，支持关掉前文条件以缓解失败循环。基于词时间戳的幻觉静音跳过依赖相应时间属性。可借鉴信号联合判断，阈值与概率只对其自身模型和实现负责。 [Whisper 官方转写源码](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)

### 建议验证

1. 复用 `_SmartSegmenter` 的绝对采样位置和去重，采集端点触发原因、最近一段 VAD 输出以及对应 ASR 结果。把纯 BGM 上屏定位到错误开段、强切尾段、padding 进入模型或模型对已有切片 hallucinate，选一个变量做回放。弱语音则区分没开段、开段后切掉前后缀、实际给足音频仍漏字。
2. 保持同一 ASR、MT 和 PCM，先验证把语音开始确认、持续语音和停止确认分开处理的效果。用低置信度与缺乏持续语音证据形成音乐抑制候选，影子比较已有 VAD 和 FireRed 流式输出。弱语音和叠 BGM 对照中优先保短应答、否定词与数字。单阈值抬高容易同时增加漏检。
3. 端点对照应分别记录首次结果、首次稳定草稿、VAD 放行、模型结束和 DOM 定稿。需要把前端定稿继续提前时，可参考 sherpa-onnx 用尾部静音、是否已解出非 blank 与最大话轮长度组合触发。当前 NeMo 以分段识别为主，只有正在运行的解码器才提供实时 blank 信息。 [sherpa-onnx 端点源码](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/endpoint.cc)
4. 最终比较要覆盖原 60–70 秒探针和独立未见剧集的纯音乐、歌词、音效、弱语音叠音乐和短应答。按冻结样本统计无目标语音的误上屏窗数及次数/分钟，同时报告短应答召回、S/D/I、关键事实、首个稳定结果和 DOM 定稿。没有首次结果、主动丢弃和运行缺测保留在对应交付口径中。

## 专名与上下文偏置

- sherpa-onnx 的 transducer 热词由 tokenizer 对应的 token 序列及分数驱动，文档以 `modified_beam_search` 展示上下文偏置。本库 P0 已有 K2 的 greedy、空 beam、两档偏置及错误词表负例，使用 CJK 字符词表。当前 NeMo-v2 使用 SentencePiece 子词和本库 native 解码，接入前需用自己的 tokenizer 重建上下文状态及对照。 [sherpa-onnx 热词](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html) · [本库 K2 实验](../p0/exploration.py#L429)

- 优先用现有 N-best 做受限候选重排，适用条件是正确专名已经出现在低分候选。历史 Dev60 的 current beam top-1 CER 为 33.41%，用人工参考选 top-4 最优为 28.71%，48 个错误单元中 16 个存在可降低编辑距离的候选。这是离线上界，仍须验证专名覆盖率、低置信样本 VAD 分布以及真实重排收益。 本机明细位于 `p0/evidence/stage8-batch4b-20261127/b4b_asr_diag_summary.json`，摘要见[核查记录](experiments/stage8-review-2026-12-12/summary.json)。

- 建议词表来自节目标题、自选角色表或词典，按会话固定小范围别名和读音。比较无词表、正确词表与不相关词表，统计专名准确率和无词表目标时的误插入。只在已有声学候选与目标读音吻合时加有限分。数字、否定及上一句内容保留原词，除非当前时间窗口有对应证据。译文可应用已确认专名的固定译法，避免让 MT 猜测听写原文。

## 优先参考的 GitHub 实现

- **Parapper-ASR** 发布方的 CPU 应用最接近当前问题。日语流式预设用 320 ms Nemotron 更新草稿、用 Kanaria 定稿，默认用形态素语法边界判断话轮完成。协议支持部分结果的递增 revision、稳定 turn identity、stop drain、cancel 与有界队列。可复用稳定身份及两路输出收口思路。本库可见 cue 的撤销继续走同一 `seq` 的 `caption_discard`，保留真实 EOS 的终态约束。 [Parapper 日本语字幕配置](https://github.com/Parakeet-Inc/Parapper-ASR/blob/main/documents/how-to-use.md#設定プリセット) · [WebSocket 协议](https://github.com/Parakeet-Inc/Parapper-ASR/blob/main/documents/developer/streaming-recognition-protocol-v1.md)

- **Namo Turn Detector Japanese** 是 Apache-2.0 的量化 DistilBERT，输入是已有日语转写，输出继续或结束。Parapper 可选先判语法边界，再把弱边界交给 Namo。可先用形态素判断对本库短停顿有无帮助，有剩余价值再加模型影子决策。限制等待上界并保留声学端点，因为缺字草稿会影响语义端点判断。 [Namo 官方模型卡](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Japanese) · [Parapper 端点设置](https://github.com/Parakeet-Inc/Parapper-ASR/blob/main/documents/how-to-use.md#vad--turn-detector)

- **WhisperLiveKit / SimulStreaming** 可比较 LocalAgreement 的相邻解码窗口共同前缀与 AlignAtt 的声学对齐边界。适合参考滚动窗口裁剪、已确认文字和正在更新文字分开呈现，以及固定节目提示独立于滚动转写。日语前缀比较用 token 或字符边界，并用语尾和重复句做回归。 [WhisperLiveKit 协议](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md) · [LocalAgreement 原论文](https://aclanthology.org/2023.ijcnlp-demo.3/) · [SimulStreaming 作者实现](https://github.com/ufal/SimulStreaming)

- **speech.cpp / NeMo-Speech.cpp** 提供本地 GGUF、不同设备选择与 RNNT 流式缓存实现。speech.cpp 的 Kanaria 支持返回 token frame 时间，该端口的量化制品与发行方 INT8 ONNX 独立，且缺少 Parapper 的热词功能。优先借现有 runner 做同段首筛，先核实实际制品、采样口径、最终状态及时间语义。本库已经有 ANE 与 speech.cpp 降级路径，更换服务层需要重新验证真实回调、超时和时间戳去重。 [speech.cpp Kanaria 端口](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/kanaria.md) · [NVIDIA NeMo-Speech.cpp ASR 模型](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/asr/models.md)

## 验证范围

建议依次验证三种不同的音频输入方式，每一步都保留同一版本的权重、解码策略与输入事实。

| 入口 | 能回答的问题 | 保留的证据 |
| --- | --- | --- |
| 同一冻结单元 PCM | 同样音频上下文下，候选能否补出前缀、语尾、相槌和专名 | 每段输入与模型制品标识、合法空与运行错误、逐段 S/D/I、22 条事实的配对转移 |
| 同一到达节奏的 PCM 回放 | 改切分或流式路由后，哪里产生漏段、重复或额外等待 | 原始样本索引、VAD 放行索引、解码等待、强制结束原因与尾包处置 |
| 真实 Chrome，MT 和视频同时运行 | 推进到 DOM 的延迟和资源是否达到既有验收要求 | 同一 session 的首个稳定 cue、定稿、撤销、过期丢弃、缺测标志与视频掉帧 |

考虑双 ASR 时，要先让两路使用同一个音频窗口身份并检查已消费的绝对采样位置。final 与 interim 文本不一致时只替换相同身份的草稿。ASR 合法空而已经给浏览器发出草稿时，应按本库终态契约撤销。seek、重连和取消的迟到结果都要按 epoch、`draft_gen` 与队列水位拒绝，正常停流则检查尾部是否完成 flush 和 drain。对外时机保留真实 EOS 证据。

已知音乐探针的同一音频只能用作回归，单独的剧集 holdout 承担是否推广的判断。端点门限在 dev 冻结后进入 holdout，根据错误类别决定是否再做下一轮。资源要同场测 Chrome、CPU 线程、ANE 和 Metal 队列、RSS 与 swap，公开的表格 RTF 只用于评估首筛的可行性。

本附录核对上游模型卡、实现和已有实测，未下载或执行新候选模型。主文档另有使用现有本机制品的新增 ASR 与 MT 诊断，没有重新进行浏览器验收。上游公开日语朗读或读音 CER、切片长度、量化文件体积及端侧速度均对应各自数据、设备和软件路径。新候选的 M1 Pro 联合运行 P95、BGM 误报、弱语音召回、时间戳归属和长时资源表现仍需同段配对及真实浏览器确认。
