# 实时翻译项目：Whisper Notes 技术借鉴与后续优化探索方案

**版本：1.0 · 研究日期：2026-12-14（北京时间）**  
**对象：M1 Pro / NeMo-v2 ANE + CPU W8A32 RNN-T / Hy-MT3 1.8B MLX 8bit / Chrome 实时日中字幕**  
**性质：源码审计后的实施方案。文中的候选改造、收益门槛和工程工时是建议，尚未实施或在用户 Mac 上测量。**

**阅读路径：** 决策与投入看第 0、13 节；当前主线改造看第 4–6 节；新增底层技术看第 7–10 节；实验、源码落点和回退看第 11–12 节；全部来源在附录 C。

## 0. 决策摘要

**值得借鉴，但应借鉴“按依赖复用计算、按真实输入选择形状、控制数值误差、验证后提交状态、用完整实验判断收益”的方法。近期投入应集中在已有系统的薄弱边界；其余底层想法先用小探针决定是否继续。**

本方案不新增 ASR 或 MT 模型，不重启已关闭的 Cohere 替换分支。保持现有模型、生产推理环境与 BGM 防线，在独立实验配置中验证技术增量。正式收口仍沿用项目已有 soak、holdout 和验收体系。[P1] · [P2]

### 0.1 真正建议推进的工作

| 工作包 | 价值判断 | 首次投入上限（工程估算） | 达到什么证据后继续 |
|---|---|---:|---|
| W0：补齐本轮实验身份与真实评测入口 | 必要前置；避免把错误结果或不同制品当成优化 | 0.5–1 日，复用已有评测设施 | 当前基线可复现，缺失/失败不能获得 PASS |
| W1：预览/终稿有效历史统一、校验后提交、异常终态 | **近期最值得实施**；源码存在明确边界差异 | 1–2 日先做最小闭环 | 真实 Hy 缓存与生命周期反例通过，错误历史不再传播 |
| W2：因果端点提前放行 | **最值得探索的体验收益**；属于现有项目主线的细化 | 0.5–1 日影子探针；通过后再安排实现 | 真正提前放行，有语义证据，新增请求成本受控 |
| W3：NeMo 导出数值与二次量化审计 | **有新发现、有潜力，但收益未知** | 0.5–1 日诊断；重导出另设预算 | 同源对照显示可复现的用户可见质量改善 |
| W4：同次 hybrid 内的精确 predictor 状态复用 | 算法依赖成立；实际重复成本尚未量化 | 2–4 小时只测重复工作 | 可回收时间明显超过记录、查找与缓存压力 |
| W5：实际形状分布、桶首次调用与一个中间桶 | 有条件的性能机会；已有多桶，不能重复建设 | 2–4 小时记录；一次最多导出一个新桶 | 真实请求大量浪费 padding，预测耗时可回收 |
| W6：草稿输入 KV 保留、共享权重包、局部图融合 | 候选储备 | 本轮不默认实施 | 新剖析达到现有项目开实验门槛 |

**建议顺序：W0 → W1 → W2；W3/W4/W5 只择一进行小诊断。** 第一轮不要同时修改切分、量化、解码缓存和提示词。初轮可控制在约 2–4 个工程日；这只是排期建议，不是所有候选都要做完。后续条件未达到，就关闭对应探索。

### 0.2 本次新增发现与既有待办要分开

本次较有价值的新增源码发现是：

1. 编码器导出中 LayerNorm 的 epsilon 缩放存在可精确推导的数值变化，值得核验实际制品与低方差影响，但不是已确认质量缺陷。
2. Encoder 从 GGUF Q8_0 反量化后又压缩成 Core ML INT8；这与 decoder 保留原 Q8_0 的 W8A32 不同。可借鉴上游的按层精度选择，先用同源 FP16 权重存储作对照。
3. 同一次 hybrid 的 greedy 和 beam 可能重复计算完全相同标签前缀的 predictor 状态；已有 beam cache 没有跨这两个阶段复用。
4. 当前 Hy 缓存审计脚本仍硬编码 Qwen3Translator；历史 Qwen 缓存通过不能直接证明当前 Hy 的模板、EOS 与缓存一致。
5. 生产初始化只预热 S256，M560/L1024 的首次调用应分别观察；已有 keepalive 默认关闭，不能据此直接重新开启持续预热。[P3] · [P4] · [P6] · [P7]

端点提前放行、字幕终态、首有效语义和未见剧集验收，已在 12 月 12 日审阅中提出。本文将它们细化为可实施步骤，不把它们包装成 Whisper Notes 新发明。[P2]

---

## 1. 研究基线、证据等级与适用范围

### 1.1 固定版本

| 对象 | 本次读取版本 | 作用 |
|---|---|---|
| 用户项目 lkyprogramer/live-video-tanslate | bf8dcef6cd93cf05ba188c3318e75e44f158e3ff | 12 月 14 日 BGM 收口后的最新仓库 HEAD |
| 最近运行逻辑提交 | fa657d1faf1e963abb82fb624d52ca67670b4142 | 两层 BGM 幻觉抑制 |
| WhisperNotesHQ/cohere-transcribe-2-nano-coreml | 44f8bd306f2b10470fe2d51ee70580cdd73c0e7e | 本次上游转换与 Swift 源码基线 |
| 当前项目台账 | live_video_translate_optimization_plan_v3_2026-12-08.md，内容到 §6.6 | 文件名日期不是内容截止日 |
| 当前结构审阅 | live_video_translate_review_2026-12-12.md | 延迟、终态、缓存及评测的源码证据 |

本次通过 GitHub 重新核对两边最新提交。网页和 Hugging Face 页面未获得可读取全文，因此技术判断以固定提交的源码、研究说明及项目台账为准。没有把宣传页数字当作本机预期收益，也没有在本轮下载新模型或操作用户 Mac。[P0] · [U0]

### 1.2 三类陈述

- **源码事实**：能在固定版本的函数、参数或调用关系中直接确认。
- **项目已有测量**：来自仓库报告；本文没有重新执行该实验。
- **待验证假设**：由依赖关系、数值公式或成本模型推导，需要目标 M1 Pro 实测。

同一段中若从事实推导出潜力，明确写“可能”“上界”“准入建议”，不写成已实现收益。转换图哈希只能证明身份；中间张量相近不能证明字幕语义正确；相同文字也不能证明缓存时序和 EOS 正确。

### 1.3 运行边界

项目现役为 NeMo-v2 619M 的 Core ML W8A16 encoder、CPU W8A32 predictor/joint、Hy-MT3 MLX 8bit 翻译。目标机为 M1 Pro、32 GiB 统一内存。生产依赖版本、实际 profile 与模型身份，应从本机加载对象和新 run manifest 获取；源码示例配置或早期 README 不能代替握手确认。[P1] · [P2]

本方案只建立独立探索清单；不回填或覆盖旧报告，不修改旧实验的模型身份，不把“观察格式不兼容”直接改成“当年没有漏显”。

---

## 2. 当前系统已完成什么，剩余瓶颈在哪里

### 2.1 已有能力：不要重新投入

| 能力 | 当前源码落点 | 新方案处理 |
|---|---|---|
| 原生 vDSP 音频前端 | Frontend::compute | 保留；不重做 FFT 原生化 |
| S256/M560/L1024 最小可容纳桶 | nemo_ane_create、run_ane_frontend_and_encode | 只研究真实分布与额外一个桶 |
| 每桶持久 MLMultiArray | AneBucket | 不重新提出“大输入缓冲区复用” |
| 有效帧掩码、stride-aware 输出读取 | eval_bucket | 补张量契约，不重写全部复制 |
| 声学 joint.enc 提前投影 | FastConformerEncoder 导出末端 | 已有，不再迁移 Cohere CrossKV 思路 |
| 原 Q8_0 权重、融合 LSTM、四行 Joint | RnntDecoder、matvec_q8_fused2_range、matmul_q8_batch_range | 不再次泛化量化或重做 GEMM 实验 |
| beam 内标签前缀缓存 | decode_beam_ex | 仅审计 greedy→beam 的重复边界 |
| 持久 VAD/ASR/MT 线程池与 ANE/MT 并行 | LocalBackend、LocalSession | 不新增线程架构 |
| final 优先、最新草稿单槽、独立取消事件 | _run_ane_asr、_run_ane_mt_scheduler | 只补真实遗漏边界和任务年龄 |
| MT 精确 token 前缀同步与回滚 | mt_cache_contract.py、_sync_cache_to_target | Hy 已继承，先验证实际 Hy |
| 系统提示预填充、真实 EOS 检查 | Qwen3Translator 基类、HyMt3Translator | 保留现有生成契约 |
| 条件 Silero 复核与 BGM discard | filter_bgm_hallucination、_finalize_asr_result | 作为全部候选不可退化的基线 |

以上由当前原生、实时流水线、缓存契约和导出器确认。[P3] · [P4] · [P5] · [P6]

### 2.2 最新 BGM 后的 ASR 基线

12 月 14 日台账记录：

| 指标 | 当前记录 | 含义 |
|---|---:|---|
| Dev60，850 参考字符 | per-unit CER 33.65%，286 编辑 | S=78、D=193、I=15 |
| 同集 concat CER | 30.82%，262 编辑 | 不能与 per-unit CER 混为同一分数 |
| Dev60 空/失败 | 0 / 0 | 该次冻结集合 |
| Dev60 ASR P50/P95 | 35.13 / 105.50 ms | 当前版本离线测量 |
| 四个纯音乐小窗 | 0/4 有文字 | 不是整集零幻觉证明 |
| 0–600s 真实切分，237 chunks | 场景 CER 0.324657，不变 | 最新滤波没有改变该集合质量 |
| 同 237 chunks ASR P50/P95 | 34.41 / 85.84 ms | 不能与 Dev60 当相同请求分布 |

扩展的 65 个音乐窗口曾由 24 个有文字降至 3 个；其中包含片尾歌声，且该扩展测量在最终小修前进行。因此它是回归线索，不是当前线上误上屏率。[P1]

**推论：现役 ASR 已经很快。新的底层优化必须证明绝对时间或质量价值，不能只报某个微内核百分比。**

### 2.3 当前已知体验瓶颈

历史 120 秒 Chrome 测量（edec0c3，早于 12 月 14 日 BGM 修改）：

- ASR P50/P95 约 46 / 103 ms。
- MT P50/P95 约 182 / 272 ms。
- 参考单元末尾到 final DOM 的结构匹配 P95 约 1,790 ms。
- ASR/MT 排队 P95 仅约 0.16/0.20 ms。
- 26/26 是时间结构匹配，存在语义错配；不是 26 条均正确、及时上屏的证明。[P2]

同一批历史事件逐条重算的反事实是：

| 保持切分不变的假设 | 估算 final DOM P95 | 相对约 1,790 ms 的回收 |
|---|---:|---:|
| ASR 加速 2 倍 | 约 1,768 ms | 约 22 ms |
| MT 加速 2 倍 | 约 1,684 ms | 约 106 ms |
| ASR、MT 都加速 2 倍 | 约 1,661 ms | 约 129 ms |
| ASR、MT 计算时间都为零 | 约 1,546 ms | 约 244 ms |

这不是对新实现的承诺；它说明在该历史样本的切分时序下，单纯加速推理难以解决尾延迟。不能用不同阶段的 P95 相减，也不能把表中收益相加。[P2]

同集全片固定 2.8s→2.0s 切分曾让音频放行 P95 从 2,104 降至 1,448 ms，但有文本片段从 876 增至 1,174，约多 34%，还出现数字和句意拆坏的实例。它支持研究“有条件提前放行”，不支持全局直接改成 2 秒。[P2] · [P8]

---

## 3. 从 Whisper Notes 筛出的技术映射

### 3.1 可借鉴、已有对应、条件储备

| 上游做法 | 原理 | 对本项目的真实落点 | 判断 |
|---|---|---|---|
| 按输入容量选择编码形状 | 减少无用 padding 计算 | 已有 S/M/L，需看实际 mel 分布 | W5 条件探索 |
| encoder EnumeratedShapes 共用权重 | 用一套权重支持多个固定容量 | 当前三个独立模型；先量化加载/驻留成本 | W6 储备 |
| 图结构、权重与量化计划断言 | 避免导出时悄悄改计算或复制权重 | 新导出 receipt、native 张量检查 | W0/W3 前置 |
| epsilon 随幅度缩放保持一致 | 避免半精度范围问题同时改变归一化 | 审计 NeMo LayerNorm 的等效 epsilon | W3 小诊断 |
| 按层保留 FP16 | 不让高敏感层承担不必要量化误差 | NeMo 自身层敏感度；不照搬层号 | W3 条件探索 |
| 预计算本轮不变部分 | 降低重复投影 | joint.enc 已有；新增候选为 predictor 精确前缀 | W4 小诊断 |
| 草稿只作建议，验证后接受 | 推测结果不得污染已提交状态 | 有效历史快照、共享校验与提交边界 | W1 实施 |
| 有界、可取消的增量工作 | 防止旧请求抢占新请求 | 基础已有；只补总工作年龄与压力边界 | W1 附带观测 |
| 输出时间状态与有限值显式检查 | 不把对齐失败当作有效空输出 | 既有 TokenSpan/status 的一致性 | W0/W1 |
| 固定输入 replay 与自由解码分开 | 区分算子收益与搜索路径改变 | predictor replay、encoder 数值审计 | W3/W4 |

上游 encoder 的共享形状具体采用 EnumeratedShapes；decoder 才有 main/prefill/verify 等多函数。不能将两者统称为同一种多函数封装，也不能假设对 NeMo 的相对位置、掩码和固定 trace 可以直接套用。[U2] · [U3] · [U4] · [U5]

### 3.2 不迁移的部分

1. **稀疏 CTC 投影不能直接代替 RNN-T Joint。** 上游在已知目标文本的强制对齐中，只需 blank 与目标标签。当前识别要在未知答案上做全词表竞争；beam 分数还需要完整归一化。裁掉不在草稿中的词会改变搜索，尤其可能加重删除错误。[U6] · [P3]
2. **不复用扩展音频之前的 encoder 输出。** 当前 frontend 按整窗重新计算均值和方差，音频变长会改变旧帧特征；encoder 也有非因果依赖。即使日文前缀没变，旧声学状态也不能直接沿用。[P3] · [P6]
3. **不把 Transformer 多 token verify 原样搬到 RNN-T。** LSTM predictor 的时间依赖、blank 和声学发射路径不同。可借鉴依赖分析，不能借用相同速度数字。
4. **不把整个 CPU decoder 再迁 ANE。** 现有 W8A32 已减少权重带宽和小矩阵开销；每 token 的设备调用成本必须重新论证。
5. **不新增 CTC 对齐模型或边界模型。** 当前目标是字幕延迟与忠实度，已有 emission 时间契约。上游 10ms 边界网格也不等于 10ms 人工标注精度。
6. **不全面 Swift 化，不重新做持久 worker，不重写全套缓存。** 这些不能解决当前主要等待来源。
7. **不默认开启 keepalive。** 当前代码明确默认关闭，并记载 M1 Pro 在既有 2 秒间隔实验中没有唤醒惩罚；持续心跳可能消耗空闲功耗。[P3]

---

## 4. W0：建立足够轻的实验前置，不另造评测平台

### 4.1 为什么仍需这一层

上游提供了图/权重身份、固定输入与自由解码分开的研究组织方式。用户项目本来就有 manifest、事件、聚合器和验收器，应修补它们。

目前存在两个会直接误导新实验的问题：

- check_mt_cache.py 使用 Qwen3Translator，不能替代当前 Hy-MT3 的实际缓存验证。
- bench_asr.py 的命令行只检查 manifest/arm/output 参数后返回 0，**并没有执行推理**。实际执行入口是 run_asr_units。不能在实施文档里把该 CLI 的成功退出当作 ASR 测试通过。[P7] · [P9]

此外，run_asr_units 对 total_ms 缺失取 0，失败识别仅覆盖特定 flags；新状态若不接入，有可能错误计入成功和低延迟。既有 AGENTS.md 已要求缺失、零帧、样本不足不得假绿，应按该契约修补。[P9] · [P10]

### 4.2 最小修改

1. 使用已有批处理入口调用 run_asr_units；若其参数不能表达新实验，再补一个薄 runner。
2. 运行前验证实际 profile、模型角色、权重/编译资产、tokenizer、模板、EOS、动态库身份。
3. total_ms 缺失、非有限或负数标为缺测/失败，不填 0；不从固定分母删除该单元。
4. 合法空、BGM 抑制、取消、超时、过长、native error、输出截断分开记录。必要时扩展内部 flags，但不能把未知状态一律变成成功。
5. 聚合端复用已有 manifest 校验；未知 tier、缺少两臂对照、重复终态、零帧、样本不足按既有契约 BLOCKED/FAIL。
6. actual-Hy factory 替换缓存审计中的硬编码构造，保留 Qwen 的历史测试分支。
7. 在同一只读观察器中记录 WS 与 DOM；结构匹配和人工语义对应分别出表。

### 4.3 导出与运行身份

只对新实验资产增加轻量 receipt。建议字段：

~~~json
{
  "schema_version": "nemo-export-receipt-v1",
  "source_commit": "固定源码提交",
  "gguf_sha256": "实际文件摘要",
  "exporter_sha256": "实际脚本摘要",
  "normalization_policy": "原策略或具名实验策略",
  "quantization_policy": "实际参与量化的张量名单摘要",
  "bucket_frames": [256, 560, 1024],
  "toolchain": {
    "python": "实际版本",
    "torch": "实际版本",
    "coremltools": "实际版本",
    "coremlcompiler": "实际版本",
    "macos": "实际版本"
  },
  "io_contracts": "每个模型/function的输入输出shape、dtype、mask语义",
  "normalized_graph_sha256": "按已定义规范计算",
  "package_tree_sha256": "稳定排序的相对路径及文件内容摘要",
  "compiled_tree_sha256": "本机编译制品摘要",
  "native_library_sha256": "实际加载库摘要"
}
~~~

这是**拟新增格式**，不是当前已有命令或文件。图 fingerprint 的规范化不得删除真实算子属性、量化参数或权重关联。编译资产可能随工具链变化，不能要求所有机器字节相同；必须保留其对应关系和实测结果。

### 4.4 Native 张量检查

eval_bucket 已按实际 strides 复制，但 Float16 以外直接按 Float32 处理。新导出实验前补：

- rank、batch、T、hidden 与 receipt 一致；
- dtype 只接受显式支持的 FP16/FP32；
- valid_enc 不超过输出时间容量；
- stride 合法，读取不越界；
- 诊断构建对有限值做完整检查；
- 失败进入现有 retired/fallback，并保留原因，不能伪装为合法空字幕。[P3] · [U5]

生产是否保留全量 finite 扫描，取决于代价；基本 dtype/shape/边界检查应保留。不要为了减少分配而复用已经被超时异步 Core ML 调用持有的输入内存。

### 4.5 通过条件

新基线完整跑出固定数量的结果、身份可核验、所有不完整状态可解释。输出“PASS”必须依赖真实推理与完整事件；CLI 校验成功、单独模型加载成功或聚合器不报错都不足以证明。

---

## 5. W1：让预览、终稿、缓存和字幕终态共享同一套事实

**这是近期投入确定性最高的改造。** 它借鉴上游“推测状态必须在验证后接受”的原则，落点是现有业务契约，不需要引入新的解码器。

### 5.1 问题一：相同对白的 preview 与 final 可能选择不同历史

当前 final translate 会根据 start_sample 与上一段结束距离，执行超过 12 秒的历史清理；还处理 4→2 滚动和 token 预算。translate_draft 没有 start_sample，直接读取历史。因而换场后 preview 可能使用旧上下文，final 却使用清空后的上下文。[P4]

这能解释一种潜在翻转来源，但尚无线上命中率。不能把全部预览改写归因于它。

**最小实现：**

- 提取纯的有效历史选择函数，让 preview/final 使用同一规则。
- 在现有 RequestKey/TranslationRequest 上携带真实采样范围和历史代次，避免新造平行请求身份。
- 形成只读 HistorySnapshot：committed generation、active turns、reset reason、源音频起止。
- 历史 token 预算从已提交 token ledger 或规范化历史的 token 计数计算，并冻结到快照；不能用可被 draft 裁剪的瞬时 _prompt_cache.offset 决定是否滚动，否则同一历史仍会受 preview 执行顺序影响。
- 同一句的日文草稿可以变化，历史变化必须由明确事件解释。
- preview 不提交文字历史；取消、过期、跨 epoch 结果不改变正式历史。
- 先保留原 KV 同步与回滚，不立即复制整份 KV。

### 5.2 问题二：翻译已进历史，网关才拒绝上屏

当前 translate 在非空、真实 EOS、无假名等条件下写历史。网关 chinese() 另要求有汉字、无占位标记，还校验音频跨度。某些结果可能先写入后续上下文，再被网关拒绝；这是源码可达路径，不是已测线上发生频率。[P4] · [P11]

**分两步实施，避免一次重构过大：**

第一步，提取并复用相同的内容校验。原始结果、stop reason、拒绝原因保留诊断；不符合最终内容规则的结果不写历史、不成为下句上下文。

第二步，明确生成结果与正式接受结果的分界：

| 状态 | 含义 | 能否成为下一句历史 |
|---|---|---|
| generated | 模型返回候选，包括真实停止原因 | 否 |
| accepted | 当前 epoch/请求仍有效，内容与跨度校验通过 | 可以按一次性接受协议提交 |
| emitted | 网关成功完成发送调用 | 记录发送事实；不能等同浏览器显示 |
| displayed | 前端观察到对应事件/DOM | 用于体验计量 |
| rejected/cancelled | 未通过接受条件或已失效 | 否 |

建议单一网关发送者给出带 RequestKey 的接受结果，LocalSession 只提交一次；下一条依赖正式历史的 final 必须看到已完成的接受决定。回执使用现有异步事件链，不能在模型 worker 持锁等待同一 event loop，避免新死锁。

接受边界还必须覆盖 turns、last_end_sample 与候选 KV/token ledger，而不只是移动 history.append。真实 EOS 后产生的这些增量先视为待接受状态；接受时按同一请求一次性更新，拒绝时恢复可证明的缓存基点，或让下一次 canonical 同步从明确基点重建。取消不等于可以保留未接受的状态变化。

网络发送失败、确认丢失可能存在不确定性。应保留 accepted/emitted/displayed 的区别，并在断连或 epoch 变化时清理会话。这里保证的是**本地单次提交和单终态约束**，不宣称网络意义的 exactly-once。

### 5.3 问题三：异常后已有可见草稿缺少终态

当前通用后台异常链仍可产生 delta→error→close，而没有 discard；12 月 14 日修复的是 BGM 等特定路径，不能据此认为通用异常全部闭合。[P2] · [P11]

网关应维护成功发出的未终结 cue。异常时：

1. 停止该 epoch 的新提交；
2. 传输仍可写时，对尚未终结的可见 cue 发送 discard；
3. 再发 error/close；
4. 已经成功 final 的 cue 不再 discard；
5. 传输已断时记录 terminal_unreachable，由前端清理旧 epoch，不能伪记 discard 已送达。

现有 seq/session/epoch 体系继续使用。新代码不得以“同一文字”代替请求身份，也不得把新草稿复用为已结束 cue。

### 5.4 actual-Hy 缓存审计

check_mt_cache 应按实际 role/profile 构造 HyMt3Translator，校验实际 EOS 120020、模板、重复惩罚和 token ledger。[P7]

至少覆盖：

- 正常连续对话与 fresh canonical 对照；
- 4→2 滚动、token 预算裁剪；
- 超过 12 秒空白后的第一条 preview 和 final；
- prefill 中取消、生成中取消、length_limit、异常；
- 输出形式不合格却有 EOS；
- final 到来时草稿尚在运行；
- seek 后旧回调迟到；
- repair 未见真实 EOS；
- 同样可见文本但 token IDs 不同的边界。

比较 canonical IDs、实际 fed IDs、cache offset、EOS、最终序列与业务接受结果。first-logit 近似相同只是诊断，不能替代完整序列和状态验证。

### 5.5 有界工作只做必要补强

现有最新草稿单槽和取消已存在。需要补测的是 MT deque 中的最终任务年龄，以及总未完成工作；当前音频水位不覆盖所有待翻译内容。

建议增加每请求汇总字段：audio_end_age_ms、queue_wait_ms、final_waited_for_draft_ms、cancelled_after_ms、discarded_compute_ms。先不改线程数，也不为“追最新”静默丢 final。达到资源边界时必须有明确过载结果、撤销可见预览，并计入固定交付分母。

历史排队约 0.2ms，因此这主要是长播保护，不是常态加速承诺。若 soak 中也无积压，保留简单边界即可。

### 5.6 验收与退出

- 已有可见 cue 每个只有一个终态；无法送达的事实与已送达分开。
- 被拒绝或取消的翻译不会污染下一条真实 prompt。
- preview/final 的有效历史差异可解释。
- actual-Hy cached/fresh 对照通过，模型身份与 EOS 完整。
- 不增加纯 BGM 误上屏、弱语音遗漏、否定/数字/施受翻转。
- 测试穿过真实 on_delta、WebSocket 与生产前端路径，而不只使用绕过副作用的 mock。[P10]

当前 Hy 提示中的分数规则 X分のY→Y分之X 应修为 X分之Y（即 Y/X）。这是已知小修，纳入事实回归即可；旧实测表明只修提示仍可能译错，不能将它计为已解决所有分数问题。[P2] · [P4]

---

## 6. W2：有条件地更早放行音频，保留 2.8 秒兜底

### 6.1 价值来源

当前 _SmartSegmenter 到达 2.8 秒条件后才回看能量谷。把 cut_sample 记在更早的位置，不等于更早启动 ASR。真正优化要改变 decision/release 的实际时刻。[P4]

Whisper Notes 的短形状说明计算容量应匹配输入，但没有为本项目证明任何端点策略。W2 是结合本项目历史证据作出的工程推导。

### 6.2 影子模式先行

在现有每个 64ms PCM 帧到达时，使用当时已存在的信号更新候选：

- 当前 VAD 状态和尾部能量；
- 已经完成的草稿，带其 source revision 和音频时间；
- 可靠的 token/frame 归属；
- 否定、数字单位、专名、授受/施受结构等尚未闭合的风险信号。

先从约 2.0 秒起观察，不在 production 真切。影子事件至少包括：

~~~text
request_key / epoch
candidate_cut_sample
decision_captured_end_sample
decision_monotonic_ns
feature_available_at_ns
draft_source_end_sample / draft_generation
reason_accept / reason_defer
baseline_release_time
proposed_release_time
~~~

所有特征必须在 decision 时已经可用。不能用事后整段音频、迟到的 draft 或参考答案替影子策略作决定。参考文本只用于事后评价。

### 6.3 先解决时间归属，再使用“稳定前缀”

当前 RNNT emission 是近似发射时刻，不是精确词边界。音频重叠、zero padding 和 valid frames 都必须进入采样坐标转换。

现有 TokenSpan 的 emission_approx/aligned/unknown 继续区分。仅知道日文字符串有相同前缀，不足以证明某个谷底前已经说完；也不足以证明中文含义稳定。

如果当前草稿路径没有可用 token/frame 对应，第一轮只能记录影子判断。补齐必要诊断后，才允许该信号参与真实提前切分；不要引入新的对齐模型作为捷径。[P12]

### 6.4 真切实验

通过影子筛选后比较三臂：

- A：当前 2.8 秒主线。
- B：固定 2.0 秒，作为已有激进切分的压力对照。
- C：只有证据充分才提前，保留 2.8 秒后备路径。

沿用现有 pause、350ms overlap、padding、BGM 门限、decoder、MT 模型和采样配置。不得同臂修改精度或缓存。

自然停顿、短句、flush、seek、多人切换分别回归。候选有数字待单位、专名未完、否定或授受未闭合、草稿过时等情况时延后；不为端点判定额外等待一次昂贵推理。

### 6.5 判断是否值得继续

沿用旧审阅的探索方向，可将固定分母放行 P95 改善至少 300ms 作为进入真实 Chrome 对照的候选门槛，**它只是准入目标，不是预期收益或正式晋级标准**。[P2]

离线准入还要同时看到：

- 关键语义覆盖没有下降；
- 事实错误、重叠重复、句尾删除没有新增明确退化；
- 有文本片段和 MT 总工作量增幅合理；

进入真实 Chrome 对照后，再检查首有效、首稳定中文及 final DOM 是否改善，并联合判断资源、覆盖和语义。离线放行指标不能替代 DOM 验收，也不能只用结构匹配 P95 报喜。

若只有时间戳更早、实际释放没更早，立即结束。若放行改善被新增翻译工作和改写抵消，关闭。若平均 CER 稍好但数字或否定明显更差，候选失败。

W2 的最终效果仍需未见剧集和长播确认；不能把全片离线放行减少的 656ms 从历史 DOM P95 直接扣除。


---

## 7. W3：有时间上限的 NeMo 导出数值审计

**这是本次最值得保留的新底层探索，但优先诊断，不直接替换制品。** 它可能发现可改进的精度折中，也完全可能得到“现状已足够好”的负结果。

### 7.1 发现一：LayerNorm 的等效 epsilon 改变了

当前 ane_layer_norm 先将输入乘以 1/16，再计算均值和方差，epsilon 使用：

~~~python
s = 1.0 / 16.0
epsilon_scaled = max(epsilon_original * s * s, 1e-5)
~~~

忽略浮点舍入，可推导原输入空间中的有效 epsilon：

\[
\epsilon_{\mathrm{effective}}
= \frac{\max(\epsilon_{\mathrm{original}}s^2, 10^{-5})}{s^2}
= \max(\epsilon_{\mathrm{original}}, 0.00256).
\]

也就是说，当原始 epsilon 小于 0.00256 时，这个实现不仅改变数值计算范围，也改变了归一化的数学函数。[P6]

原始 epsilon 从实际 GGUF 元数据读取。本次没有读取用户模型文件，因此不能假定其值一定是 1e-5。

上游 graph.py 中的 RMSNorm 在缩放后精确同步 epsilon，并给 rsqrt 提供 FP32 epsilon。这是值得借鉴的数值保真方法。[U2]

**不能直接照抄：** NeMo 使用含均值中心化、gamma/beta 的 LayerNorm，Cohere 使用 RMSNorm；减少 epsilon 也可能带来半精度下溢、方差不稳定或执行位置变化。更接近数学参考不必然让字幕更好。

### 7.2 先承认已有反证

- 项目此前 Dev60 的 CPU beam 与 ANE beam 都是 284/850 个编辑，56/60 条文本相同。
- 初期 sanity 也做过数值与文本对照。
- 当前 hybrid 的 286/850 是另一条解码路径，不能与旧 beam 的 284/850 直接归因。
- 当前 193 个删除错误可能来自重叠说话、模型能力、转写标准和切分；没有证据证明由 LayerNorm 引起。[P1] · [P2]

因此，本工作不是“修复已确认 bug”，更不能先许诺 CER 提升。

### 7.3 生产来源还需要补一个证据环节

setup_nemo_ane.sh 指向该导出器；导出器的 production 分支生成 S256/M560/L1024，native 加载同名制品。仓库链路吻合，但还不足以证明用户本机正在加载的 mlmodelc 就由本次脚本和对应 GGUF 生成。[P6] · [P13] · [P3]

第一步采集本机资产身份及原 epsilon。若无法建立对应关系，只能输出“源码链路发现”，不能给部署制品下结论。

### 7.4 发现二：Encoder 和 decoder 的量化链不同

| 部分 | 当前路径 | 该怎么理解 |
|---|---|---|
| CPU decoder | 直接保留原 GGUF Q8_0 权重，FP32 激活计算 | W8A32 已有优化，不开启再次量化 |
| Core ML encoder | GGUF Q8_0 → 反量化 F32 → Core ML FP16 → per-channel INT8 压缩 | 存在第二次量化，需要评估是否损失了有用精度 |

当前 encoder 导出使用 global_config，而不是依据 NeMo 层敏感度逐层制定白名单。它表示全局应用量化配置，不应误写成“每个参数都一定变成 INT8”。[P6]

Whisper Notes encoder 则保留前端、首尾块、depthwise 和部分后段 QKV 的 FP16，仅压缩特定大矩阵，并检查量化计划。其图中 172/222 个 conv 被量化。**可以借鉴按敏感度选择，不能复制 Cohere 的层号和比例。**[U3]

### 7.5 对照矩阵：一次隔离一个变量

| 实验臂 | 内容 | 要回答的问题 |
|---|---|---|
| A：实际部署资产 | 当前 W8A16 桶、当前 native 库 | 用户此刻使用什么 |
| R：按现有策略重建 | 同 GGUF、同归一化、同全局量化策略，记录新工具链 | 重建/工具链本身是否改变结果 |
| Q：同源 FP16 权重存储 | 与 R 相同图和归一化，不做第二次 INT8 压缩 | 第二次量化是否影响目标质量 |
| N：归一化参考/候选 | 权重策略与 R 相同，仅比较原始 FP32 LayerNorm 参考或保真 epsilon 候选 | 当前归一化折中是否有可见影响 |
| M：少量敏感层保留 FP16 | 仅在 Q 有收益后建立 | 能否以更小代价保留收益 |

Q 的输入仍然来自原 GGUF Q8_0，**不能称为恢复了原始未量化 checkpoint**。N 的 FP32 参考首先可用于离线诊断；不要求它本身达到生产速度。

A/R 先核对，R/Q 与 R/N 分开比较。Q、N 同时改进时，先分别验证再考虑组合，避免无法定位收益。不要在同臂换桶、改 padding 或改变 beam 门限。

**N 臂必须新增独立 norm_policy。** 当前 use_tanh 同时控制 LayerNorm、SiLU 和 sigmoid 的数值实现，不能直接设置 use_tanh=False 后称为“仅改变 LayerNorm”。保持原激活函数实现，只切换归一化。若构造 Core ML FP32 归一化候选，还须检查导出后实际 MIL dtype，避免被全局 FLOAT16 转换重新降精度；离线 FP32 参考与可部署保真 epsilon 候选分别标识。[P6]

### 7.6 第一个 0.5–1 日诊断要交付什么

选择已经标注的弱语音、词尾、BGM、普通正确样本，以及 Dev60 主要删除案例，先用小集合排除无效方向：

1. 原始 epsilon 与实际资产/工具链身份。
2. 不同层的方差分布，低方差帧占比，正常语音与 padding/静音分开。
3. 参考与当前 enc_proj 的差异，按层/位置定位，不只报告一个全局 cosine。
4. 首次 token 排名或发射帧分叉位置。
5. 同图 FP16 权重存储与 W8A16 的差异。
6. 有无对应到真实的漏词、事实错误或 BGM 变化。
7. 如果需要正式候选，再记录 Core ML 执行位置/回退、predict_ms 与总 ASR 时间。

全量中间层导出可能改变执行图；诊断图的时间不能当作生产时间。设备执行位置必须有工具证据，不能从 CPUAndNeuralEngine 配置名推断每层都在 ANE。

### 7.7 继续探索的门槛

满足以下至少一种质量证据才继续：

- 同源 FP16 参考在独立于选层小集的开发集上有可重复收益；
- 精确 epsilon 参考修复了可定位的弱语音/词尾问题，且没有在其他类型引入代价；
- 某一小组投影的精度敏感性有稳定、局部、可重现的影响。

开发集总体晋级沿用项目已有质量目标：例如 Dev60 per-unit CER 至少改善 2 个百分点，或冻结关键事实错误有足够改善且无关键退化。当前 286/850，减少 17 个净编辑到 269/850，才是 2 个百分点的实际量级。此门槛只用于质量变化候选，不强加给保持输出不变的性能优化。[P1]

不应为了凑够门槛在同一 Dev60 反复选层调参。小集选策略，固定后评估，再保留未见剧集做最终检验。

### 7.8 立即停止的条件

- 只是 hidden 数值更接近参考，字幕没有可复现改善；
- FP16 对照没有净收益，却继续搜索大量混合精度组合；
- 差异集中在被 mask 的无效帧，且不影响有效输出；
- 更精确归一化引入 fallback、明显尾延迟、NaN/Inf 或 BGM 误报；
- 修改弱语音召回同时增加关键事实错误；
- 无法证明 A/R 的资产与工具链差异，导致因果解释不成立。

通过此诊断后也只选择少量 NeMo 自身的敏感算子，不开展整图手写 MIL 或全面重训练。

---

## 8. W4：只复用同一次 hybrid 请求内的精确 predictor 状态

### 8.1 依赖关系成立，收益仍未知

RNN-T predictor 的 pred_step 输入是 label、前一状态和固定权重；不读取当前音频。当前状态包含 LSTM h/c 与 pred_proj。[P3]

若模型、数值实现、初始状态和完整 token-ID 前缀完全相同，则：

\[
P([\mathrm{blank},y_1,\ldots,y_k])
\]

可在同次请求中复用。当前 greedy 会生成这些状态；随后 hybrid 进入 beam 时又建立新的本地 cache，因此可能重算。

这借鉴了上游“预计算本轮不变部分”的思想，是根据本项目源码推导的候选；不是上游给 NeMo 做过的实验。

### 8.2 复用范围表

| 内容 | 能否复用 | 原因 |
|---|---|---|
| 完整相同标签前缀的 h/c、pred_proj | 可以，需同模型/实现/初始状态 | 与声学帧无关 |
| 最后一个 token 对应的完整 h/c | 不可以只用 token 作 key | LSTM 依赖此前全部标签 |
| detokenized 文字作为唯一 key | 不可以 | 相同文字可有不同 token 序列 |
| 当前音频的 joint logits | 不随 predictor 一起缓存 | 还依赖当前声学帧 |
| blank 判定、beam 分数/排序、发射帧 | 不复用 | 与实际搜索路径和声学输入有关 |
| 更长音频的旧 encoder 状态 | 不复用 | frontend 与 encoder 非增量不变 |
| 跨请求/跨会话 predictor cache | 第一版不做 | 生命周期、内存和命中率另需论证 |

初始 key 是当前 beam 使用的 [blank]，不能混同空列表或可见空字符串。

### 8.3 不要直接把 greedy 状态塞进现有 beam map

decode_beam_ex 每轮只保留当前活跃前缀。把所有 greedy 前缀放入该 map，后面才会用到的较长前缀可能很快被剪掉。[P3]

最小设计是：

- 保留现有 beam cache 和剪枝顺序；
- 另有本请求只读 GreedyPrefixTrace；
- beam cache miss 时，检查 hypothesis labels 是否与 trace 的完整前缀完全相等；
- 命中复用 immutable state；否则仍执行 pred_step；
- joint、完整 log-sum-exp、候选扩展、merge/sort、N-best 和 hybrid 选择继续走原逻辑；
- 请求结束、取消或失败后释放 trace。

算法草图，**不是可直接粘贴的现有 API**：

~~~cpp
auto p = beam_local_cache.find(labels);
if (!p) {
    p = greedy_trace.find_exact_prefix(labels);
}
if (!p) {
    p = compute_pred_step_from_parent(labels.back(), parent_state);
}
beam_local_cache.insert(labels, p);
compute_current_acoustic_joint(p);  // 仍按当前帧重新计算
~~~

保留状态时可移动 vector 所有权，减少深复制；但对象分配和更长持有期仍有代价。不可在另一路还使用时修改 state。

### 8.4 内存上限必须先算

当前 layers=2、hidden=640，单状态 float 载荷：

\[
4(2\times2\times640+640)=12{,}800\ \mathrm{bytes}=12.5\ \mathrm{KiB}.
\]

64 项约 800KiB，128 项约 1.56MiB，尚不含容器开销。现有 W8A32 的收益与权重工作集有关，不能为了缓存增加不可控的缓存压力。

建议初版最多 64 项作为实验起点，容量满后继续原计算，不丢 token、不裁搜索。64 只是建议值，要由命中前缀长度和实际成本确定。

### 8.5 先运行只记录、不复用的探针

扩展已有 native timing/diagnostic，不在生产每 token 打大量日志。记录：

- hybrid 是否触发；
- 最新 W8A32 的 pred_step 次数与耗时；
- beam cache miss 中有多少完整前缀与 greedy 相同；
- 这些重复 miss 的累计时间和前缀长度；
- 非触发请求占比；
- 开启探针本身的开销。

上界为：

\[
T_{\mathrm{recoverable}}=\sum_{\text{重复的精确前缀 miss}}t_{\mathrm{pred}}.
\]

净收益还需扣除保存、查找、额外分配、L2/内存压力。

建议只有触发子集可回收时间达到约 5ms 且占该子集当前 decode 至少 10%，并能覆盖非触发请求的保存成本，才进入实现。数值是探索准入建议，不是当前测量。

**旧的 pred_step 占 65.5% 来自 W8A32 之前，不能用于承诺本实验收益。**

### 8.6 固定输入与自由搜索两层验证

第一层：捕获同一 enc_proj，在当前 decoder 下做 replay，隔离 encoder 数值变化。

当前 nemo_ane_inspect_features 只返回统计量和 norm，不导出完整 enc_proj；run_ane_frontend_and_encode 是内部函数。因此需要**拟新增的诊断导出入口或薄 driver**，保存 enc_proj 的 FP32 数据、shape、valid_enc、原始 n_samples、pad_samples、mode、模型/动态库身份及参考 token/frame/N-best。hybrid 触发使用原始 n_samples/16000，不能由 enc_frames 反推时长。逐项比较：

- greedy/beam/hybrid 文本；
- token ID 与发射帧；
- beam 触发、N-best 顺序与分数；
- 原生 best_norm 门限的低置信替换判断；
- 缓存满、全 blank、极短语音、取消；
- 未触发 beam 的普通请求开销。

同一 pred_step 路径应得到相同状态，开发期优先逐字节验证；同构 replay 的 score 也先要求一致。若另设容差，必须预先冻结并解释来源，不能在候选失败后放宽。若不能满足，先查实现，不以“最终文本碰巧相同”放行。

第二层：固定音频的自由解码，含 Dev60、168 窗、最新 BGM 与弱语音保护，再进入当前栈短播。完整 Silero BGM 复核需要原 owned PCM，不能由单独 enc_proj replay 替代。既报触发子集收益，也报所有请求的净收益。任一 token ID、发射帧、N-best 排序或 hybrid 选择变化都应停止本次精确优化验证并定位原因，不以文本相同或差异很小放行。

---

## 9. W5：根据真实输入重选桶，独立观察冷首次成本

### 9.1 容量不是等待时间

Whisper Notes 的 5/15/35 秒容量用于承载输入，短音频可以 padding/mask 后送入。用户当前的 S256/M560/L1024 同理；使用 M560 不代表必须等待 5.6 秒。[U4] · [P3]

当前 16kHz、160-sample hop 下，对进入正常编码路径的输入，native 使用以下长度关系选择：

\[
T_{\mathrm{mel}}=\left\lfloor\frac{N_{\mathrm{input}}+2P}{160}\right\rfloor,\qquad
T_{\mathrm{enc}}=\left\lceil T_{\mathrm{mel}}/8\right\rceil.
\]

N_input 是实际传入长度，已经可能包括 overlap；P 是每侧零填充样本数。draft 每侧 350ms，final 使用 profile 的每侧 500ms。[P3] · [P4]

零填充增加计算，不增加等待未来声音的时间。2.8s 是触发切分检查的条件，受 64ms 帧离散、能量谷回看、首段 lookback、overlap、tail/flush 影响；不能据 2.8+0.35+1.0 推出固定输入上限。

### 9.2 先记录分布

按 preview/final、cut_reason、冷热状态记录：

- n_samples、pad_samples、mel_frames、valid_enc；
- bucket_mel 与利用率 mel_frames/bucket_mel；
- frontend_ms、predict_ms、output_copy_ms、decode_ms、total_ms；
- first-use-per-bucket、idle duration；
- 对应 session/epoch/request、segment 和 source span。

现有 timing 已覆盖不少字段，优先透传并补标签。新事件逐请求汇总；不要把高频 profiling 开销混入正式 A/B 结果。

### 9.3 为什么不直接建议 128/192 桶

首次有效 draft 约 1.6 秒音频，再加两端 350ms，已接近 230 mel 帧。128/192 很可能只覆盖极短自然结束片段，未必比 S256 更值得维护。[P4]

中间容量 384、400、416 只是候选搜索点，不是建议全部生成。先看实际请求是否大量落在 257 到某一容量之间，并验证当前 M560 的计算成本足够大。

### 9.4 一次只加一个候选桶

- 导出器：export_bucket 生成一个容量，使用同源权重、相同 norm 与量化。
- native：处理 buckets[3] 和所有固定 i<3 的选择/加载逻辑；不能只改模型列表漏改第二条 transcribe 路径。
- Python：同步 _ANE_BUCKETS、可用性检查与实际模型目录。
- receipt：桶有序、最小可容纳路由、输入/输出 shape 和掩码契约。
- 保留原 L1024 与已有超长/异常 fallback。
- 必须测新桶前后各 1 帧、非 8 倍数有效长度、不同 padding、短句、重叠和 flush。

最小实验可用一个明确 bucket manifest，避免扩张成通用模型部署平台。

同权重不同 shape 可能改变编译和浮点顺序。若首轮目标是精确性能优化，应严格检查 token/frame/N-best 与选择结果；发现变化先停止，不因为模型名称相同就免做质量验证。

### 9.5 预热与 keepalive 是两回事

native 当前会加载三个模型，但只调用 S256 做初始 warmup。持续 keepalive 虽有实现，默认关闭，并有历史“2 秒空闲无唤醒惩罚”的说明。[P3]

先分别测：

1. 模型加载后该桶第一次 prediction；
2. 同桶热调用；
3. 日常静音后的再次调用；
4. 应用重新启动后的第一次真实 final。

只有 M560 首次调用存在可感知且可重复的代价，才考虑在 ready 前一次性预热常用桶，并把新增启动时间计入成本。不要直接打开持续 keepalive，更不要将首次模型调用与 ANE 休眠唤醒混成一个原因。

### 9.6 验收建议

新增桶应同时给出目标请求子集和全请求结果。可把“目标桶 predict P95 至少改善约 15%，且全量 ASR 尾部有约 5ms 以上可重复改善”作为继续维护的建议门槛；若仅节省很少时间或增加显著内存，不继续。

冷首次优化应报告 ready 时间、first-final 时间和稳态分别变化。若只是把等待搬到启动阶段，要明确记录，不报成无成本加速。

若 W2 改变实际切分分布，先重测桶直方图再作最终选择；不能基于旧请求分布永久加入新桶。

---

## 10. W6：有条件储备，未达到门槛就不启动

### 10.1 草稿仅保留已验证的输入 prompt KV

当前 translate_draft 先同步 canonical token 前缀，再保存回滚点；最后 trim 回基点。因此文字历史没有提交，但新输入日文的 prefill 部分可能在下次 preview/final 重算。[P4] · [P5]

这与“增加正式前缀缓存”不同；后者已经实现。

先记录 fed_tokens、reused_tokens、真实 prefill wall time、每段 draft 次数和 final 可共享的 token 前缀。历史 32 个 final 的 fed token P50/P95 仅 23/77，输出 6/11；短句下收益很可能有限。[P2]

只有重新归因达到项目既有“关键路径约 20% 或 P95 50ms 量级”的开实验标准，再探索：

- 仅保留已完成的输入 token KV；
- 中文输出仍未被接受，不作为下次有效结果；
- 新请求重新求精确 token LCP，不能按字符串长度；
- 模型、模板、约束、历史代次变化失效；
- prefill 中取消退回可证明的基点，不猜 offset；
- 不复制多套完整模型或整段 KV 来换微小收益。

如无显著 prefill 重算，关闭。完整 Hy speculative verify 不在本轮范围。

### 10.2 三桶共享权重封装

准确区分两个可研究的封装：

- 一个 EnumeratedShapes encoder 图；
- 多个静态 function 共享权重的包。

上游已验证自身枚举图没有复制 weight blob；用户的 NeMo 有与长度相关的相对位置和 mask，实现难度不同。[U4] · [P6]

先量化当前磁盘、加载、首次调用、RSS、phys_footprint、全机压力。文件去重不证明运行时物理驻留去重，也不保证推理加速。

只有当前确有重复驻留或加载问题，才用原 S256/M560/L1024 作相同容量对照。共享封装、新桶、精度策略分开实验。若仅减少文件大小，记录为分发/存储收益，不写成实时字幕收益。

### 10.3 局部投影融合

上游 QKV、gate/up 合并和推理 BN 折叠有可借鉴性，但当前导出器已有 attention out 的卷积重写、相对位置预投影与 joint.enc 融合。[U2] · [P6]

若最新图/执行计划确实显示多余投影与搬运，才试一个局部合并，例如 QKV concat/split。先核对编译器是否已经完成等效融合。Macaron 系数折进权重再量化会改变误差顺序，不能宣称字节等价。

完整手写 MIL、全面换布局、多项融合打包的投入不成立。

### 10.4 内存池、输出 FP16 转换与 STFT 缓存

这些在源码上存在可动空间，但已有前端通常不是主要瓶颈。先看 frontend+copy+临时分配是否达到至少约 2ms/request 或 ASR 成本 5%，以及是否有长播尾延迟关联。

缓存未归一化 STFT 还要处理移动窗口、边界与 padding；整个 mel/encoder 不能直接缓存。异步预测超时后仍可能持有输入，不能为了池化提早复用内存。

若没有可归因成本，维持现状。


---

## 11. 实验设计：怎样证明改造真正有价值

### 11.1 两种目标，不能混用门槛

| 改造类别 | 主要要求 | 不能用什么替代 |
|---|---|---|
| 精确实现优化：predictor 复用、缓冲调整、等价封装 | token/frame/决策不变，真实净耗时或资源改善 | 单个内核加速、文字碰巧相同 |
| 数值质量变化：epsilon、权重精度 | 同边界同解码的质量收益，关键事实与资源不退化 | hidden cosine、同名模型 |
| 行为改变：endpoint、历史选择、预览准入 | 人工语义对应、首有效/首稳定、覆盖与 final DOM | 更早出现任意文字、结构匹配 |
| 生命周期/评测修复 | 反例闭合，失败不会误通过，状态可追踪 | 全部 mock、CLI 退出 0 |

只对会改变状态、模型数值、切分或并发边界的工作补有意义的回归。文档、注释和单纯诊断表不需要另写机械测试。

### 11.2 固定比较基线

每次实验同时保留：

- 本轮实际部署基线 A，包含 12 月 14 日 BGM 修复；
- 单变量候选 B；
- 若涉及重导出，额外有同策略重建 R；
- 正式晋级仍按项目已有 baseline roles、关字幕组和候选组执行，不用新 A/B 取代旧验收合同。

使用新的运行目录和新的 run_id。历史 report 不覆盖。实验结束后将结果追加到对应台账支线，不改写“未做”为“通过”。

### 11.3 分层数据与执行顺序

| 层级 | 数据/路径 | 回答的问题 | 进入下一层条件 |
|---|---|---|---|
| L0 | 明确故障与数值小样本 | 设计是否正确，有无立即否决反例 | 不变量通过，能解释结果 |
| L1 | 固定 enc_proj/prompt 的 replay | 哪部分计算真的少了、缓存是否等价 | 净收益超过记录开销 |
| L2 | Dev60、168 窗、BGM+弱语音保护 | 组件质量/性能是否成立 | 固定分母无遗漏，候选符合类别门槛 |
| L3 | 真实 segmenter 的 0–600s 或整集离线重放 | 切分、overlap、调用次数如何联动 | 没有以碎句和额外错误换时间 |
| L4 | 当前栈 Chrome 成对短播 | 真正首有效/首稳定/final DOM | 同时满足质量、时序、资源 |
| L5 | 冻结候选后的未见剧集、45+10 分钟 soak | 泛化与持续运行 | 按已有正式门禁裁决 |

Dev60 是开发回归，不是独立泛化验证。重复播放同一片段只增加时延重复测量，不增加独立语义样本数。旧 65 个音乐窗口需重新区分纯乐、歌声、对白叠乐，不能把片尾人声误归为必须清空的负例。

### 11.4 短播成对方法

- 同机、同应用负载、同媒体、同播放速率与浏览器配置。
- 最少先做 3 个成对块，交替 A/B 顺序；条件允许再按噪声增加，不无限追加测试。
- 启动、首次调用、热态、空闲恢复分别报告。
- 重 profiling 与正式计时分开运行，保持输入身份一致。
- 使用每对差值或比例的分布，不把两个独立中位数之比当作配对统计。
- 质量差异按场景/语义单元配对，避免把同场景多次重播当成独立证据。
- 只在仍有具体疑问时扩展轮数；已明确无价值的候选及时结束。

### 11.5 时间与分母

建议把每个语义单元的延迟表达为：

\[
L_{\mathrm{final}}
= t_{\mathrm{final\ DOM}}-t_{\mathrm{reference\ spoken\ end}}.
\]

同时记录 actual release、ASR start/end、MT start/first useful/end、WS sent、DOM。服务器 monotonic、浏览器 performance clock 和音频 sample axis 通过已有 clock anchors 关联，不能直接相减跨时钟原始值。[P2]

首有效中文必须能表达正确可理解的意思；首稳定中文还要求此后没有实质撤回。参考单元与字幕一对多、多对一、未交付都保留。缺失不能从分母删除；若未交付影响分位，应报告无法满足门槛和覆盖率，不用一个仅成功项 P95 伪装整体性能。

各类结果同时保留项目已有：

- diagnostic_raw；
- valid_only；
- 固定分母 delivered。

per-unit CER、concat CER、scene CER 分别报告。WER、CER、语义正确率不互相替代。

### 11.6 必须覆盖的故障矩阵

| 情况 | 应观察的结果 |
|---|---|
| delta 后 MT 异常，连接可写 | 对可见未终结 cue 有显式 discard，再错误收口 |
| delta 后连接真实断开 | 记录无法送达；前端清理；不伪记已 discard |
| final 已成功后异常 | 不再次撤销已终结 cue |
| prefill/decode 中取消 | 正式历史不变；KV 回到可证明状态 |
| 旧 epoch 回调晚到 | 不进入新会话历史或 DOM |
| 形式无效但真实 EOS | 候选被拒，不污染下一句 |
| BGM 合法空 | 保留抑制原因，不被草稿保护复活 |
| 无可用时间戳 | 与全部 token 过期后的合法空分开 |
| 新桶边界、dtype/shape 不符 | 显式错误/受控回退，不越界、不假空 |
| 缓存容量耗尽 | 退到原计算，不改变搜索与输出 |
| 数值候选更慢或 fallback | 如实报告，不把 CPU 接管误写成 ANE 提速 |
| manifest 缺角色、非有限时间、样本不足 | BLOCKED/FAIL，不能 PASS |

### 11.7 资源与功耗

沿用项目已有资源守卫：启动时内存压力正常；运行中持续黄/红压力达到既有时限或 swap 增长超现有阈值，按规则中止。当前记录的阈值为持续约 10 秒、swap 增长超过 256MiB；以实际运行脚本和冻结 manifest 为准。[P1]

分别记录 RSS、phys_footprint、MLX 活跃/缓存内存、全机压力，不能把不同口径相互减去。上游公开研究没有给出本项目的功耗或电池收益；减少计算时间不能自动写成降低功耗百分比。[U1] · [U7]

---

## 12. 实施拆分、源码落点与验收产物

### 12.1 建议补丁粒度

| 补丁 | 主要文件/函数 | 预期内容 | 依赖 |
|---|---|---|---|
| A：真实评测与身份 | contracts.py、bench_asr.py、acceptance.py、check_mt_cache.py | actual-Hy 构造、缺测阻断、真实 runner、运行身份 | 无 |
| B：统一接受规则 | local_pipeline.py、app.py、quality_types.py | 有效历史选择、共享内容校验、一次性接受与提交 | A |
| C：异常终态 | Connection.emit/stream、LocalSession、前端 preview 路径 | 可写异常 discard、断连清理、过时回调隔离 | B，可拆独立小补丁 |
| D：端点影子事件 | _SmartSegmenter.push、草稿结果桥、已有事件设施 | 记录真正 decision/release 与当时可用证据 | A/B |
| E：数值审计 | verify_stage5a_ane.py、setup_nemo_ane.sh、eval_bucket | receipt、参考臂、最小张量校验 | A |
| F：predictor 重复探针 | RnntDecoder::decode_greedy/decode_beam_ex、诊断入口 | 重复前缀成本；通过后才加入只读 trace | A |
| G：桶分布/候选 | _NemoAneRunner、run_ane_frontend_and_encode、export_bucket | 实际帧分布与可选单桶 | A/E |

新增函数名、receipt 和影子字段属于拟议设计，不表示当前仓库已经存在可执行开关。实现时以当前 HEAD 再确认路径漂移；本方案固定提交只用于审计可复核性。

### 12.2 首轮执行清单

**阶段一：先让结果可信。**

1. 在实际运行机器读取源码、有效 profile、GGUF、Core ML、native、Hy 模板/EOS 身份。
2. 修 actual-Hy cache 审计与本轮会用到的评测假绿入口。
3. 为现役栈复跑最小基线：Dev60+BGM、缓存边界、短播观测。
4. 先解决会污染后续历史或缺终态的 W1 反例。

**阶段二：只选择一个新的实验轴。**

- 体验方向：W2 影子端点；
- 质量方向：W3 数值诊断；
- 性能方向：W4 重复计算，或 W5 真实 shape 分布。

不要同时开展四条实现。用小探针优先排除价值不足的方向。

**阶段三：冻结通过的组合。**

单项有证据后才组合，先确认相互影响，再做一次完整未见剧集与 soak。端点改变请求分布，可能改变桶和 predictor 命中率；组合结果不能用各单项百分比相加。

### 12.3 可以复用的真实命令与不能假装存在的命令

仓库已有的回归命令，可在目标项目根目录与配置正确的本机环境执行：

~~~bash
PYTHONPATH=.:engine/src engine/.venv/bin/pytest engine/tests p0/stage8_eval/tests -rs -q
~~~

它检查现有测试集合；仍需按新改造补齐真实硬件、回调、WebSocket/前端路径。本文没有在远程环境执行该命令，也没有重新得到“127 passed”。

Core ML 重导出应使用独立转换环境、独立输出目录。当前 production exporter 有 --export-prod-only 与 --out-dir，但其默认输入位置和三桶列表是固定实现；新桶、混合精度或 LN 候选必须先增加显式参数/独立实验配置。不能靠运行旧命令就声称已经导出了新方案。

实验导出须保留 FP16/W8A16 源 mlpackage，或在原清理逻辑前完成图、权重及量化计划检查与 receipt。当前 w8a16_only=True 会在编译后删除这两个源包，不能到清理之后才采集图摘要，也不能假定 Q 臂所需的 FP16 包仍在。[P6]

bench_asr CLI 的现状是参数校验；调用 run_asr_units 的实际批处理与 manifest 才构成推理实验。不要提供不存在的“--enable-prefix-trace”等命令让执行者误以为已落地。

### 12.4 每个实验最小产物

建议沿用项目实验目录约定，保留：

| 产物 | 必要内容 |
|---|---|
| plan.md | 假设、唯一变量、冻结门槛、停止条件 |
| manifest.json | 实际资产、代码、工具链、profile、输入身份 |
| rows.jsonl | 每请求结果、状态、耗时、分母归属 |
| events.jsonl | 需要时记录真实生命周期/时钟 |
| summary.json | 全量与子集、缺测/失败、净收益 |
| decision.md | 采用/关闭/证据不足及原因 |
| export_receipt.json | 仅涉及新导出资产时需要 |

这里是建议产物名单，不要求重新创建另一套与现有台账重复的数据平台。音频和大型模型继续遵循项目既有管理方式，不把它们塞进代码补丁。

### 12.5 回退

- 性能候选保留原计算路径；关闭实验配置即可回退。
- 资产候选独立目录与摘要，不覆盖部署桶和动态库。
- 数值/shape 实验回退时核对实际加载资产，而不只改文件名。
- endpoint 回退到当前切分与重叠规则，并清理旧 epoch 的在途结果。
- 历史/终态改造如需回退，先退出当前会话再切换，避免新旧状态混用。
- 已证实的正确性修复与可选性能开关分开提交，避免为了回退微优化撤掉终态防护。

---

## 13. 价值与成本的最终判断

### 13.1 现在值得做

**W0/W1：** 有明确源码和历史反例支撑。它们可能不显著降低单次推理毫秒数，但能防止错误预览残留、无效结果污染下句、以及用错误模型模板证明缓存通过。对连续观看体验，这些比重复做低收益算子更重要。

**W2：** 最接近实际尾延迟来源。保守影子探针成本较小，已有整集数据证明提前放行有空间，也证明激进固定短窗会损害语义。它适合继续现有主线。

### 13.2 值得用小预算换一个明确结论

**W3：** 本次真正深入到转换链的发现。既能借鉴上游严谨的数值策略，也有清楚的反证和停止条件。先证明精度折中与目标错误有关，后谈修复。

**W4：** 依赖关系严格成立，容易设计成同请求、精确、可回退的实验。但是否节省足够时间，只能由最新 W8A32 的重复 miss 证明。

**W5：** 已有桶不必重做。真实分布与冷首次探针能很快判断是否存在廉价机会。若没有，保留现有三桶即可。

### 13.3 暂时不值得投入

- 新 ASR/MT 模型、Cohere 接入、第二个正式 ASR；
- 完整 speculative decoder、跨音频 encoder cache；
- 稀疏 CTC 思路直接裁 RNNT Joint 词表；
- 全 decoder 搬 ANE、整图重写、全面 Swift 化；
- 无测量的持续 keepalive、并行模型实例、无限缓存；
- 仅凭上游 M5/iPhone 数字推算 M1 Pro 净收益。

**建议本轮验收目标：形成一个经过反例验证的状态与评测闭环，再用一个低成本实验回答一个性能或质量问题。** 如果小实验没有证据，记录负结果并结束；项目不需要为了借鉴一个优秀实现而增加长期维护负担。

---

## 附录 A：缓存与预计算的依赖清单

| 被缓存对象 | 必须一致的依赖 | 失效事件 | 本轮策略 |
|---|---|---|---|
| NeMo predictor state | 权重/数值实现、blank 初始状态、完整标签 IDs | 模型/实现改变、前缀不同 | 仅同 hybrid 请求 |
| NeMo encoder output | 完整输入 PCM、padding、frontend 全窗归一化、mask、encoder | 音频追加/裁切、padding/形状/模型变化 | 不跨音频更新复用 |
| 原始 STFT 子帧 | PCM、采样轴、窗函数、边界条件、preemphasis | 窗口边界或前一采样变化 | 仅保留理论候选 |
| Hy prompt KV | 实际 prompt IDs 前缀、模型/模板、位置与缓存实现 | token 前缀分叉、历史/模板变更 | 复用已有 LCP 契约 |
| Hy 生成 token 对应 KV | 同前缀及完整已计算输入 token | 请求取消、前文变更、未验证输出 | 不把旧中文当已接受结果 |
| 提交历史 | 当前 epoch、已接受 final、正确顺序 | seek、换会话、明确重置 | W1 单次提交 |
| 端点判断 | 在 decision 时已到达的音频与草稿 | 新证据、旧草稿过时 | 影子先行，不能用未来信息 |

对“只依赖标签”的数学结论和“当前进程允许安全共享”的工程结论分开验证。即使数学上可缓存，也未必有足够命中率或内存收益。

## 附录 B：建议保留的反例集合

1. 数字分裂：数字与单位落在两段，完整数值含义改变。
2. 日语句尾否定、使役/授受补全，使较早中文翻转。
3. 长空白后第一句 preview 使用旧场景代词或人物关系。
4. EOS 真实但内容被网关拒绝，下一句仍受其历史污染。
5. draft prefill 改动缓存后取消，下一句 canonical IDs 不匹配。
6. 已发送 delta 后后台异常，连接关闭前没有终态。
7. BGM 抑制后被较长草稿复活。
8. short bucket 边界附近的非 8 倍数帧、mask 与发射时间变化。
9. 相同可见文字、不同 token IDs 的“假缓存命中”。
10. predictor trace 容量耗尽、全 blank、beam 分叉和取消。
11. 精确归一化减小误差，却引入半精度溢出/下溢或执行回退。
12. 固定分母漏项被过滤，成功项 P95 改善而交付率下降。

反例来自现有契约、已记录现象和本次候选的具体边界。无需为不在本轮范围的系统增加泛化测试平台。

## 附录 C：来源与复核入口

所有用户项目链接固定在 bf8dcef6cd93cf05ba188c3318e75e44f158e3ff；上游链接固定在 44f8bd306f2b10470fe2d51ee70580cdd73c0e7e。外部研究性能只作方法参考，本文没有将其百分比迁移为用户项目收益。

### 用户项目

- [P0] — 当前仓库提交。
- [P1] — v3.2 台账，特别是 §§6.4–6.6。
- [P2] — 12 月 12 日实际链路审阅、反事实与实验限制。
- [P3] — 原生前端、W8A32、beam cache、Core ML 桶与 warmup。
- [P4] — 实时切分、ASR/MT 调度、Hy、草稿与历史。
- [P5] — 精确 token 前缀与 KV ledger 契约。
- [P6] — Core ML 导出、LayerNorm、量化与生产桶。
- [P7] — 当前缓存审计构造与检查。
- [P8] — 已归档结构、ASR 与场景实验摘要。
- [P9] — ASR runner 与 CLI 实际行为。
- [P10] — 项目 AGENTS.md 生命周期、评测与评审要求。
- [P11] — 网关内容/跨度校验、发送和异常路径。
- [P12] — RequestKey、AudioSpan、TokenSpan 与翻译契约。
- [P13] — ANE 安装和生产导出入口。
- [P14] — 正式验收器。
- [P15] — 现行 profile 示例。

### Whisper Notes

- [U0] — 上游固定提交。
- [U1] — 研究 README、实验边界和局限。
- [U2] — encoder 图构建、RMS 数值缩放与投影融合。
- [U3] — encoder 逐层量化策略与断言。
- [U4] — 枚举 shape、mask 与共享权重验证。
- [U5] — Swift 张量契约、解码状态与验证路径。
- [U6] — 稀疏目标标签 CTC 对齐。
- [U7] — 配对测量、时间边界、内存口径和混杂因素说明。

**执行前最后确认：** 本文是后续实施设计；没有宣称新补丁已存在、Mac 基准已重跑、正式验收已通过。实际执行时若 HEAD 或部署资产变化，应更新基线身份并只复核受影响的部分。

[P0]: https://github.com/lkyprogramer/live-video-tanslate/commit/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff
[P1]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/docs/live_video_translate_optimization_plan_v3_2026-12-08.md
[P2]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/docs/live_video_translate_review_2026-12-12.md
[P3]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/native/nemo_ane.mm
[P4]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/src/subtitle_service/local_pipeline.py
[P5]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/src/subtitle_service/mt_cache_contract.py
[P6]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/p0/perf_probe/verify_stage5a_ane.py
[P7]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/p0/stage8_eval/check_mt_cache.py
[P8]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/docs/experiments/stage8-review-2026-12-12/summary.json
[P9]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/p0/stage8_eval/bench_asr.py
[P10]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/AGENTS.md
[P11]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/src/subtitle_service/app.py
[P12]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/src/subtitle_service/quality_types.py
[P13]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/scripts/setup_nemo_ane.sh
[P14]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/p0/stage8_eval/acceptance.py
[P15]: https://github.com/lkyprogramer/live-video-tanslate/blob/bf8dcef6cd93cf05ba188c3318e75e44f158e3ff/engine/config/profiles.example.toml
[U0]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/commit/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e
[U1]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/README.md
[U2]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/conversion/reproduce/encoder/graph.py
[U3]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/conversion/reproduce/encoder/quantize.py
[U4]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/conversion/reproduce/encoder/flex.py
[U5]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/example/Sources/Model.swift
[U6]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/example/Sources/Alignment.swift
[U7]: https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml/blob/44f8bd306f2b10470fe2d51ee70580cdd73c0e7e/benchmarks/NOTES.md

