# 实时日中字幕翻译：TSTT 与 Cohere Transcribe 2.0 联合探索优化方案

**版本：2.0（完整整合版）**  
**编制日期：2026-12-08（北京时间）**  
**适用项目：`lkyprogramer/live-video-tanslate`；目标设备为 M1 Pro，10 核 CPU、16 核 GPU、32 GiB 内存**  
**文档性质：基于固定版本源码、模型资料和既有项目报告的工程方案；本次未运行目标机器基准，未修改项目代码或默认配置。**

## 阅读与执行说明

本文完整替代 v1.0，保留 TSTT 工作包 E00—E09 的实现细节，并将 Cohere Transcribe 2.0 / Nano 的模型筛选、MLX 适配、时间对齐、现有 Core ML 制品复用和选择性复核纳入同一实施体系。实施者无需阅读此前聊天即可确定现状、改动位置、实验条件和晋级边界。

两条支线解决不同问题：**E 系列减少现有 NeMo 路径的计算和资源成本；C 系列验证新 ASR 能否改善真实日剧识别及中文字幕交付。** 它们共享输入、观测、数据集和生命周期合同，但不共享模型等价结论。不能用原生算子提速证明中文更准确，也不能用公开 ASR 榜单证明本地字幕更实时。

阅读顺序：第 1—4 节明确决策、现状和共同边界；第 5—14 节为 E00—E09；第 15—23 节为 C00—C08；第 24—29 节统一规定接入、实验、门禁、文件改动、执行步骤和交接。附录给出未决事项、固定版本来源和本次修订要点。

全文区分四类证据：

- **源码/制品事实**：已在固定提交、模型 revision、配置或制品元数据核对。
- **项目历史测量**：仓库已有报告的数据，不是此次新跑，不得跨版本、跨数据集合并成新基线。
- **上游自报测量**：模型作者或移植作者在其机器、样本和口径下报告的结果，不代替本项目验证。
- **拟议设计/待验证**：本文新增的实现、参数、阈值选择和工作量估算；只有完成对应实验才成立。

文中“可借鉴”表示已有可核实的计算依赖或工程对应点；“已有制品”表示公开资源存在；两者均不表示已经在本项目可直接运行。所有新路径默认关闭。本文没有承诺 CER 降至某个数值、ASR P50 达到某个毫秒数或算子 100% 在 ANE 执行。

---

## 1. 执行结论

### 1.1 推荐路线：保留现有主链，先完成两条低成本筛选

当前仍以 **NeMo Core ML encoder + native RNN-T decoder + MLX Qwen3 翻译** 为部署与回滚基线。第一阶段同时推进两件事：

1. **E00：冻结真实部署、请求级分段计时和分层 parity。** 与 Batch 4B 的参考后端对齐复用资产。只有 predictor / joint 的关键路径成本足够大，才进入 E01 首层 gate 缓存和 E02 同轮 beam joint 小批量 GEMM。
2. **C00 + C01：冻结 Cohere 资产和能力，完成 Nano / 2B 的离线日语质量首筛。** 使用相同原始 PCM、目标区间、语言 `ja`、`verbatim` 和正确对照集；同时检查错误是否互补、非语音误报是否减少、原本正确的关键事实是否退化。

MLX Audio 已有 2.0/Nano 与时间戳头实现；公开 Core ML 转换也已出现。因此 C02/C05 的起点是审查和复用固定版本，而不是默认从零实现模型。现成实现仍有 EOS 状态、取消、时间轴、短窗口成本及制品契约缺口，需要在本项目适配后验证。[C05] [C06] [F01] [F02] [F04] [F06]

**投入顺序由证据决定。** 若现有 decoder 并非主要成本，停止扩大 E 支线；若 Cohere 在本项目短对白、关键事实与正确对照上没有净收益，停止扩大模型迁移。两种负结果都应保留，不能为继续做 ANE 导出或双模型系统而重新选择有利样本。[P07] [P08]

### 1.2 全部候选与进入条件

| 工作包 | 核心目的 | 与当前项目的关系 | 进入条件 / 顺序 |
| --- | --- | --- | --- |
| E00 | 基线、profiling、native 分层 parity | Batch 4B 共用基础 | P0；先执行 |
| E01 | 首层 LSTM token→input gate 缓存 | 只改现有 NeMo predictor 的可复用项 | predictor 热点成立后，P1 |
| E02 | 同轮 ALSD frontier 的 joint GEMM | 搜索策略不变的计算优化 | beam joint 热点成立后，P1 |
| E03 | greedy blank run joint 批处理 | 需保持逐帧、多符号状态机 | E02 后按证据，P2 |
| E04 | workspace、双缓冲、有限 arena | 已有部分复用，只处理剩余成本 | 分配/复制热点成立 |
| E05 | joint W8A8 / NEON | 同模型数值变化，须质量验收 | FP32 优化仍不足后 |
| E06 | CMVN 前 log-mel 有界复用 | 受音频身份、pad、hop phase 约束 | 重复前端计算值得做 |
| E07 | NeMo Core ML 图与桶检查 | 现有投影和位置常量已融合 | encoder/拷贝成为热点 |
| E08 | 原生线程和长跑资源 | 必须证明线程参数实际作用范围 | CPU 竞争、功耗或热退化成立 |
| E09 | 整体 TSTT / WASM 新后端 | 当前日语字幕主线收益不足 | 有独立产品需求再立项 |
| C00 | 资产、能力与结构化结果合同 | 修复新生成式 ASR 评测的前置缺口 | P0；与 E00 并行 |
| C01 | Nano / 2B 同 PCM 质量首筛 | 判断是否值得增加一个 ASR 模型 | P0；30 条调试、60/168 开发集 |
| C02 | MLX 同模型 parity、真实延迟、终止/取消 | 复用已有实现，补本项目合同 | 首筛与实现检查可交错；量化另臂 |
| C03 | 时间戳与独立强制对齐 | 先诊断边界与漏/重字，后在线归属 | 对齐头、映射和坐标均验证 |
| C04 | 非语音误报与弱语音漏识别 | 不替换现有 VAD；验证双向风险 | 与 C01 共用样本，单列指标 |
| C05 | 复用现有 Core ML 转换 | 先测 FluidInference / FluidVoice 两种契约，再决定重导出 | 本地质量成立、制品可审计 |
| C06 | decoder 部署位置与缓存 | Core ML、MLX、必要时 CPU 的成本比较 | 现成路径分阶段测量后再选 |
| C07 | 选择性复核与有界 shadow | 先离线互补性，后资源干扰，再候选采用 | 质量净收益、deadline 和调度均成立 |
| C08 | 系统组合与路线决策 | 保留 NeMo、换 ASR、少量复核或只作诊断 | 唯一冻结候选通过完整交付门禁 |

优先级不是收益排名。特别是 450M 参数量不能推出比当前优化后的 619M NeMo 更快；高分辨率时间戳也不能推出更准、更省算力或更快上屏。[C01] [C02] [C03]

### 1.3 与 Stage 8 及 Batch 4 的关系

项目已核对的 main 为 `bc6fbe7ef5b6e85c5d37671a525917add994dc6b`，包含 Batch 4A 生命周期、并发和评测修复。旧计划的起点 `a7b0396` 不能用于宣称 R1—R5、V1/V3—V5 仍全部未修；新方案保护这些已完成修复。[P01] [P02] [P06]

Batch 4B 的参考 parity、merge-first beam、N-best 可恢复空间诊断继续推进。Cohere 作为跨模型对照有助于判断错例能否被另一条识别路线解决，但不能替代对当前模型转换/搜索损失的归因。先分别测现有计算优化、搜索变化、新模型和新归属策略，再做组合。

当前 `aggregate.py` 尚未构造完整 units→DOM 的 availability / dom_latency，现有验收器对这些缺失返回 BLOCKED；`bench_asr` CLI 也只校验参数，不实际运行模型。新增 Cohere 不能绕过这些共同缺口。[P09] [P10] [P17]

### 1.4 这份方案最终要回答的四个问题

1. 当前用户可感知的瓶颈主要在 ASR、MT、分段等待、排队还是字幕交付？
2. TSTT 方法能在保持现有 token/frame/状态语义的条件下，净减少多少关键路径或资源成本？
3. Cohere 能否修复当前日剧中的关键错句，同时保护弱语音、短应答、否定、授受、数量和已正确台词？
4. 若答案为是，最经济的落点是直接替换、少量复核，还是仅作为离线对齐/诊断工具？

没有一种结果预设为正确。只有离线质量改善而实时共存失败时，可以保留离线用途；只有 CPU 成本改善而首字幕无显著变化时，按维护收益交付，不扩大产品结论。

---

## 2. 冻结基线与实际系统

### 2.1 版本锁定

| 对象 | 本次静态核查版本 | 用途 |
| --- | --- | --- |
| 翻译项目 main | `bc6fbe7ef5b6e85c5d37671a525917add994dc6b` | 本方案代码定位与适配基线 |
| TSTT main / v0.2.0 | `db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c` | 技术参考源码 |
| 目标设备 | 用户 M1 Pro，10 核 CPU、16 核 GPU、32 GiB 内存 | 实施时在真实机器重新记录 OS、依赖、资源状态 |
| 实际部署 bundle | **待在目标机器采集** | 不能用仓库 HEAD 或历史 Stage 7 SHA 代替正在运行的系统 |

项目与 TSTT 两个 main 的 SHA 已在编制时重新核对。[P01] [T01] 后续执行若 HEAD 变化，先生成“本文基线→当前 HEAD”的相关文件差异，更新定位与实验身份；不得混用不同版本的 native 库、Python 绑定和评分器。

Cohere 官方模型、MLX、两组 Core ML 制品和 Swift 运行时的固定版本见第 15.2 节。它们只是候选资产；目标 Mac 的实际 OS、已安装依赖和已下载制品仍须现场采集。

### 2.2 当前主链路

```mermaid
flowchart TD
    A[Chrome 标签页音频] --> B[16 kHz PCM 与绝对样本坐标]
    B --> C[VAD 切段与草稿快照]
    C --> D[native 声学前端]
    D --> E[Core ML encoder 与 acoustic projection]
    E --> F[CPU RNN-T greedy 或 hybrid beam]
    F --> G[时间戳去重与源文选择]
    G --> H[MLX Qwen3 日中翻译]
    H --> I[合法终态与字幕网关]
    I --> J[WebSocket 与真实 DOM]
    E -->|失败或不可用| K[speech.cpp 回退]
    K --> G
```

这是适配范围图，不表示 Core ML 中每个算子都已证实落在 ANE。`MLComputeUnitsCPUAndNeuralEngine` 是允许的计算单元集合；`cblas_sgemv` 也不能单凭调用名证明某次运算在 AMX 上执行。[P03] [P07]

### 2.3 必须冻结的运行参数

仓库示例中的 `m1-pro-nemo` 档位使用以下设置；该档位在示例中并非启用默认，实施前必须读取目标机器实际配置。[P04]

| 参数 | 仓库基线 | 对优化的影响 |
| --- | --- | --- |
| ASR | ReazonSpeech NeMo-v2 619M；`speech_cpp_nemo`、`device=ane` | 保持模型、tokenizer、GGUF 与 Core ML 制品一致 |
| 解码 | `hybrid`，beam 基线通常为 4 | 必须同时报告 greedy、beam 及 hybrid 触发子集 |
| 分段 | `max_segment_s=2.8` | 不应为制造缓存命中或吞吐收益偷偷加长窗口 |
| VAD pause | 180 ms | 固定，不与 native 优化同轮调整 |
| overlap | 350 ms | 时间戳与已提交区间去重必须保持 |
| final padding | 每侧 500 ms | 影响 mel 帧数、CMVN 和选桶 |
| draft padding | 代码路径使用每侧 350 ms | 与 final 不同；前端缓存不能按同形输入处理 |
| draft interval | 1.2 s | 实际首个快照还要求至少 `max(1.6, interval)` 秒语音，不能解释为 1.2 s 首字幕 |
| Core ML 桶 | S256 / M560 / L1024 | 历史探测中的 M512 不是当前生产桶名 |
| MT | Qwen3-4B-Instruct-2507-4bit，`context_turns=4` | 保持 tokenizer/template/KV/stop 逻辑不变 |
| 配置 `threads=6` | 传给 speech.cpp 加载参数 | **不是已证实的 Accelerate decoder 六线程限制** |

draft 行为、绑定和线程作用域以当前 `local_pipeline.py` 为准；`config.py` 为严格校验模型，不能只在 TOML 里增加未经声明的实验键。[P05] [P11]

### 2.4 已经存在的优化

以下能力不应重新包装成 TSTT 带来的新收益：[P03] [P05] [P07] [P12]

- vDSP FFT、Accelerate SGEMV、静态 Core ML 桶与预分配输入张量。
- `PredScratch`、beam 内按 label prefix 维护的 predictor cache。
- encoder 输出端已合入 acoustic projection；导出器已预投影并保存相对位置常量。
- VAD/低能量边界、重叠音频、绝对样本坐标和 emission-frame 去重。
- ANE ASR 与 GPU MT 分工、回退时的 GPU 互斥、draft 独立取消代与结果提交校验。
- 原生分阶段计时、Core ML watchdog、句子生命周期与显式 discard。

TSTT 的价值是把相近方法进一步细化到当前尚有成本的位置。例如，“已存在 predictor cache”并不意味着第一层 token→input gate 已缓存；前者依赖完整输出历史，后者只依赖 token 和固定权重，两者可以共存。

### 2.5 历史数据：准确性和尾部成本都不能忽略

以下是不同历史 cohort 的记录，全部早于本次方案，不代表 Batch 4A 后的新测量。[P13] [P14]

| 历史集合 | 结果摘录 | 对当前决策的含义 |
| --- | --- | --- |
| Stage 8 固定 60 units，N=850 | NeMo concat CER 30.82%，per-unit 33.65%，ASR P50/P95 43.92/233.77 ms | 当前局部质量与速度对照；不能用全片 CER 直接替代 |
| 同 60 units 的 Qwen3-ASR-1.7B | concat CER 30.00%，per-unit 34.94%，P50 335.81 ms；较 NeMo 16 好、22 差、22 平 | 微小汇总改善曾伴随更多句子退化及较大耗时，因此已拒绝晋级 |
| 同 60 units 的 Whisper turbo | concat CER 33.41%，per-unit 35.76%，P50 713.53 ms | 已有新模型不占优的实例，Cohere 也须过同样本检验 |
| 168 cues / 14 scenes，N=2566 | VAD+pad500 CER 31.92%；oracle+pad500 29.07% | 分段/归属有影响；不证明 29.07% 是模型极限 |
| 历史 120 s Chrome 候选 | ASR P50 51.75 ms；MT P50 297.78 ms；segment-end→WS P50/P95 646.63/987.52 ms | MT 与调度不能忽略；WS 延迟不是语音起点→正确 DOM |
| Stage 5 的 91 片段探测 | greedy 总耗时 P50 54.36 ms；beam 260.43 ms | 值得分开观察 hybrid 触发子集和 beam 尾部 |

旧报告的稳定性/发布文字不能替代当前源码和完整证据，尤其不能用 31 条发送/31 条渲染证明所有语义单元已交付。新的基线、候选、观察器和评分器必须同轮重新运行。[P09] [P10]

本项目的现实不是“ASR 一定最慢”，也不是“ASR 已快到无需优化”。需要看同一请求的成本分解、长尾和错误来源。例如某条 700 ms 路径只有 20 ms decoder，decoder 加速一倍只省 10 ms，约 1.4%；这是上界算例，不是当前测量。不能从不同请求的 P50 相减估算贡献，也不能相加阶段 P95 得到总 P95。

因此本版把准确性筛选与计算热点筛选并列：Cohere 必须证明关键语义净收益；TSTT 方法必须证明真实可省成本。任一条成立，都还要看最终中文和系统共存。

---

## 3. 两类技术来源的参考价值与兼容边界

### 3.1 不直接替换现有模型/引擎

TSTT 当前公开模型路线是英语 Conformer CTC 小模型与英语 FastConformer TDT/CTC 模型；其 CPU 基准不能证明本项目日语 619M 模型、日语会话音频或中文字幕链路的精度与延迟。[T02] [T03]

`tools/convert.py` 对模型结构有明确假设，包括特定 subsampling、80 维前端、相对位置配置和 TDT 单层 predictor。当前项目则是两层 640 维 RNN-T predictor，使用现有 GGUF、Core ML 桶和自定义时间戳契约。把 619M 权重换个文件名交给 TSTT 不构成兼容。[T04] [P03]

新版本 TSTT 已有 `tstt_state` 与 `tstt_transcribe_chunked()`，不应继续沿用旧文档“没有 state/chunking”的描述。但它们分别解决可变工作区隔离和长音频离线切块；并没有把当前完整句推理自动变成带 encoder KV 延续的因果流式 ASR，也没有提供本项目现成的 frame 时间戳和取消回调。[T05] [T06]

### 3.2 逐项映射

| TSTT 技术 | 本项目对应部位 | 迁移方式 | 不能带入的假设 |
| --- | --- | --- | --- |
| embedding 与首层 input gate 折叠 | `RnntDecoder::pred_step` 第一层 | 保留现有权重表示，先惰性缓存，再比较全量表 | 不缓存第二层；不假设 blank embedding 为零 |
| 小批量 joint | `decode_beam` active frontier、`decode_greedy` blank run | 先 beam 同轮行批处理，后 greedy 推测性批处理 | 不迁移 TDT duration 跳帧 |
| W8A8 与 ISA kernel dispatch | `joint_out_w`，条件扩展 predictor projection | 单矩阵、单精度策略消融，FP32 回退 | 不用 x86 VNNI 结果预测 M1 收益 |
| arena / immutable model + mutable state | native scratch、缓存和 Python bridge | 独占工作状态，有限容量，明确生命周期 | 不把可变缓冲放进共享 handle 就视为线程安全 |
| 前端 raw-mel/normalize 分层 | `Frontend::compute` | 先拆分接口再复用稳定内区帧 | 不替换 zero padding、帧数、double CMVN |
| 中间张量 dump / reference parity | Batch 4B 参考后端对齐 | 使用本项目自己的权重、前端和 RNN-T 参考 | TSTT 英语参考不是日语 619M 金标准 |
| LayerNorm/BN/投影融合 | Core ML 导出图 | 仅在未被导出/编译器处理时单独验证 | 不能删除 LayerNorm 统计运算 |
| 相对位置 cache | 导出器位置常量 | 审查现有常量和编译图，通常无需新写一份 | 位置缓存不是 audio encoder KV cache |
| 向量 sigmoid/tanh | `pred_step` 非线性 | 精度变化实验，最后考虑 | 不标成 bit-exact 无损优化 |
| int4 文件压缩 | 模型交付和 CPU 权重表示 | 当前支线不优先 | TSTT 默认路径解包/重定标到 int8，不等于原生 INT4 推理 |
| 自有线程池、短忙等 | CPU 计算调度 | 仅在可测热点和系统共存下试验 | 不直接复制线程数或忙等时间 |
| WASM / chunked CLI | 可选英语或跨平台独立产品 | 单独立项 | 不替代本项目低延迟字幕协议和本地 MT |

TSTT 的 M2 基准属于较早、存在后台负载与 swap 的测量；一小时处理时间是 RTF 外推，模型载入时间也不包含所有冷页首推开销。本文不把这些数字设为 M1 Pro 验收目标。[T03]

---

### 3.3 Cohere 的模型结构与适配含义

| 项目 | 2.0 2B | 2.0 Nano | 对本项目的含义 |
| --- | --- | --- | --- |
| 发布规模 | 约 2B | 约 450M | 2B 先作离线质量对照；Nano 优先端侧筛选 |
| encoder | 48 层，hidden 1280 | 24 层，hidden 768 | 两者均为 FastConformer 家族；不是现有 NeMo 制品兼容格式 |
| frontend / 下采样 | 128 mel / 8× | 128 mel / 8× | 不能重用现有 80 mel tensors；8× 相同不等于帧原点相同 |
| decoder | 8 层 GQA Transformer | 4 层 GQA Transformer | 都需独立 self/cross KV；不是 LSTM predictor |
| decoder hidden / Q / KV heads | 1024 / 8 / 4 | 1024 / 8 / 4 | token 生成、cache 和接口成本须逐阶段测 |
| decoder / alignment vocab | 16384 / 14965 | 16384 / 14965 | 两词表映射不同，不直接传 token ID |
| 配置中的 timestamp / boundary 层索引 | 8 / 24 | 8 / 18 | 需要中间 hidden；最终 projection 输出不够 |

上述结构来自固定配置与实现；所有精度、缓存容量和 runtime 行为仍以具体后端制品为准。[C04] [C07] [C08] Cohere 支持日语语音转原文，后续仍需当前日中 MT；它没有在本项目完成直接语音翻译、说话人分离或原生因果流式能力。[C01] [C02]

### 3.4 借鉴点与明确边界

| 借鉴点 | 项目落点 | 首先验证什么 | 不成立的推论 |
| --- | --- | --- | --- |
| 新日语 ASR 与非语音鲁棒性 | C01/C04 的同 PCM 质量对照 | 关键事实、正确对照、弱语音漏句 | 公共 FLEURS / HushBench 等于日剧结果 |
| CTC + boundary 对齐分支 | C03 边界诊断、后续 ownership | 原文 offset、失败、真实边界与代价 | 10 ms 网格等于 10 ms 误差或低延迟 |
| 现有 MLX port | C02 官方→MLX parity | 权重/前端、EOS、取消、真实计时 | 能 load 就满足生产协议 |
| Core ML 分桶与分段导出 | C05 第三方 bundle 适配 | shape/mask/中间层、设备落点、同模型质量 | 450M 比当前 619M 一定更快 |
| Transformer CrossKV / buffer 复用 | C06 局部成本优化 | 只在同音频和合法 token 前缀内复用 | 可跨追加音频直接延续声学状态 |
| 错误互补与复核 | C07 有界、截止前选择 | 可观测触发、净修复、GPU/MT 干扰 | oracle union 就是可实现线上收益 |

### 3.5 不优先迁移的上游能力

H100/B200 的大 batch、FP8、CUDA graph 与服务吞吐不属于本项目 M1 Pro 的首轮路线；本项目关心 batch=1、短片、首条正确中文、尾延迟和共存资源。35 s 离线分块、VAD WebSocket 和原生因果 streaming 也应区分。先保持当前切段以控制变量，再根据实测决定是否改变窗口。[C01] [C02] [C03]

---

## 4. 必须守住的系统约束

### 4.1 语义与协议

任何优化都必须遵守当前 `AGENTS.md` 的四类工程规则，并把它们映射为真实回归用例。[P02]

1. 保留现有 WebSocket v1 的 `(session_id, seq)` cue 身份，最终以合法 EOS caption 或显式 discard 结案；取消、长度限制和无效结果不能静默留下预览。epoch/generation 用于内部失效与实验关联；当前 wire schema 没有 epoch 字段且禁止额外属性，不能未经协议版本升级就添加到报文。[P29]
2. 每次 draft 的取消事件和 generation 独立，提交前重新核对代际、队列及音频水位。native 缓存命中不豁免这些检查。
3. 时间戳过滤后合法为空就是空；不能将其误判成“没有时间戳”而退回未经去重的整段文本。
4. 缺测、没有媒体、没有真实 DOM、分母不足或缺人工判断必须保留缺失状态；不得默认填零判成功。
5. 新增测试必须打通真实中间回调和状态机；非 trivial 实现合入前做独立只读对抗评审。

### 4.2 音频与搜索

- 保持 `input_span`、`target_span`、`captured_end` 独立；任何候选不得读取尚未捕获的未来音频。
- 保持 16 kHz、样本边界、padding、mel 帧数、有效 encoder 帧及 token/frame 的坐标和去重契约。声称等价的 E01/E02/E03/E04/E06 要逐输出一致；E05 等数值策略候选可以产生输出差异，但必须转入质量非劣评估，不能自称等价。
- 保持 hybrid 触发和择长规则；本轮不把“更长”重新定义为“更正确”。
- 保持 beam 的排序、截断、prefix 合并、`finished` 处理、长度归一化和 tie-break。探索 merge-first 时另立算法实验臂。
- RNN-T nonblank 后通常继续在当前声学帧发射；blank 后前进一帧。TDT 的 duration 输出与推进逻辑不能借用。

### 4.3 工程与资源

- 老 C ABI 不原地扩展结构大小；新诊断与状态接口显式版本化。
- 当前 `eval_mu` 只保护 Core ML 相关共享资源，不覆盖整个前端/decoder；新可变工作区必须独占。
- 超时和取消不意味着已提交的 Core ML 异步任务立即结束；在其安全结束前，不能释放仍被引用的内存。
- CPU 优化要在 Chrome 播放、ANE 推理和 MLX 翻译共存时验证。CPU 时间下降不等于功耗一定下降。
- 不自动开启 keepalive，不修改系统 wired 限制，不删除模型缓存，不扩大 GPU 回退的竞争范围。

这些约束由现有 native 实现、绑定与项目测量合同共同决定。[P03] [P05] [P07] [P08] [P15]

---

### 4.4 三类实验不能共用一种“等价”结论

| 类型 | 示例 | 必需比较 |
| --- | --- | --- |
| 同模型、意图保持行为的实现优化 | E01/E02/E03/E04/E06 | 同权重/输入/轨迹的 tokens、frames、状态与行为一致；再比净成本 |
| 同模型数值或算法变化 | E05、merge-first、MLX/Core ML 转换、量化 | 同模型分层 parity 归因 + 真实质量/关键事实 + 全成本 |
| 跨模型或交付策略变化 | NeMo→Cohere、clean、ownership、reviewer | 同真实 PCM/target/eligibility 的语义与固定分母交付；不要求跨模型 token ID 相同 |

所有路径都遵守生命周期、音频因果性、资源和回滚要求。Cohere 对齐失败可以保留文本质量结果，但不能伪造时间戳；ASR 超限不能冒充自然完成。结构化结果、实际能力和计时缺值处理由 C00 与 E00 共同补齐。[P17] [P31] [P32]

### 4.5 新模型的默认边界

首轮只做离线 adapter，不修改生产默认档位。已知日语使用 `ja`、首轮 `verbatim`；选择性复核和新模型 MT 使用隔离历史。模型、精度、窗口、pad、归属和风格分别建臂；失败不缩小分母，超时不假装计算已停止。全部新增模块遵守“生产不导入 p0”的单向依赖。

---

## 5. E00：先建立可归因的测量与数值对照

### 5.1 工作目标与完成物

E00 不是一次泛化的“跑分”。它要产出三个可复用资产：

1. 同一请求从音频到 DOM 的时间线，以及 decoder 内部成本账本。
2. 固定 PCM、固定 encoder 输出、固定 predictor 状态轨迹组成的最小 replay 集。
3. 能区分前端、Core ML 转换、量化和搜索差异的 parity 报告。

最初沿用 Batch 4B 的 30 条集合：20 条困难错例、10 条已正确对照；另外加入少量针对边界的合成/截取音频。30 条用于调试与定位，不作为最终泛化证明。[P06]

### 5.2 先读已有计时，再加必要细分

现有 `NemoAneTimings` 已包含 `frontend_ms`、`predict_ms`、`output_copy_ms`、`decode_ms`、`total_ms`、桶和帧数。`decode_ms` 可能包含 greedy、hybrid 触发后的 beam 及 detokenize，无法单靠它决定优化某个矩阵。[P03] [P05]

建议新增以下请求级诊断字段。以下均为**待实现字段**，不要原地写入旧结构。

| 类别 | 字段/计数示例 | 回答的问题 |
| --- | --- | --- |
| 身份 | `request_id`、`session_id`、`epoch`、`kind`、`input/target/captured span` | 计算属于哪个字幕版本？ |
| 形状 | `valid_mel`、`bucket_mel`、`valid_enc`、`H/V/layers`、pad | 是否偷偷改变了输入成本？ |
| 前端 | preemphasis、FFT、mel、log、CMVN、allocation 时间 | feature cache 有无值得优化的部分？ |
| 解码模式 | `greedy_ms`、`beam_ms`、hybrid 是否触发、detokenize 时间 | 尾部是否主要由 beam 造成？ |
| predictor | 调用数、prefix cache 命中、逐层 input/recurrent 时间、projection 时间 | E01 的可省部分多大？ |
| joint | 行数、batch 直方图、pack/GEMM/GEMV 总时间 | E02/E03 是否真的摊薄了权重访问？ |
| 搜索 | logsoftmax、top-k、排序/合并、prefix map、hyp 分配 | joint 之外是否才是热点？ |
| 缓存 | hit/miss/evict、有效字节、峰值、被重用帧数 | 命中是否实际省时？ |
| 取消 | 首次观测取消的阶段、退出等待、迟到结果丢弃 | 是否牺牲了 final 响应性？ |
| 状态 | success / legal_empty / cancelled / timeout / error；另记 fallback 及原因 | 是否把失败快速返回当成提速？ |

逐层 dump、逐 token 计时和完整搜索 trace 只用于定位构建。正式速度构建关闭大体量 dump，保留低成本聚合计数；记录 instrumentation 开关和 observer hash。小算子的时钟调用成本可能高于被优化部分，不能拿重型诊断构建报告最终速度。

### 5.3 ABI 与请求级结果

旧 Python `_NemoAneTimings` 是固定大小的 `ctypes.Structure`。只在 C 端追加字段，可能向旧调用者分配的缓冲区末尾之外写数据。推荐新增 v2 符号或独立诊断接口，契约包含：[P03] [P05]

- `abi_version` 与 `struct_size`，双方在读写前校验；未知版本、尺寸不足明确报错。
- 请求自身的 options、status、diagnostics 输出；不要把 handle 的“最近一次成功计时”当作这次错误/取消请求的计时。
- 查询 `effective_config` 的能力：实际启用的 cache、joint backend、batch、workspace 和 frontend 版本均可回读。
- 旧入口继续保持原有功能；调用旧库时，要求新特性的实验臂应 `BLOCKED`，不能静默降回基线后仍标候选已运行。

E00 可以先用单次调用内的 profiling collector 完成最小原型，不必一开始建立复杂公开 SDK。涉及跨请求缓存时再增加显式 request/state API。无论哪种实现，都必须避免旧结构越界和成功计时串用。

### 5.4 四层 parity：不要把不同误差混在一起

| 对照层 | 固定什么 | 比较什么 | 如何解释差异 |
| --- | --- | --- | --- |
| A：输入与前端 | 同 PCM、采样数、pad、FFT/window/mel 参数 | preemphasis、raw log-mel、CMVN、有效帧、桶 | 找采样边界、归一化与精度差异 |
| B：encoder | 同一 normalized mel 和 mask | 对齐有效帧的 encoder/acoustic projection | 单独衡量 Core ML 导出、权重表示与后端数值变化 |
| C：decoder 强制轨迹 | 同 `enc_proj`、同 token 序列、同前态 | gate、每层 h/c、pred_proj、joint logits、分数 | 防止自由解码早期分叉掩盖算子误差 |
| D：自由解码与交付 | 同 `enc_proj` 或同 PCM | tokens、frames、文本、hybrid 分支、dedup、最终 cue | 判断局部误差是否改变用户可见行为 |

参考分两种，不能混名：

1. **工程等价参考**：当前实际加载的 F32 张量，包括 GGUF Q8_0 解码后的权重，和当前 baseline decoder。这是 E01/E02 的第一比较对象。
2. **模型/转换参考**：原 checkpoint 或可信参考运行时，以匹配的前端和解码设置验证转换损失。原始高精度权重与现有 Q8_0 并非同一数值对象，差异要分账。

先进行 baseline→baseline 的重复性检查，再设容差。记录 max-abs、RMS、相对误差、首次分叉位置、blank/非 blank 间隔、top-k 集合和最终 token/frame。不要拍脑袋把某个统一 `1e-4` 用于所有层，也不要用平均误差小掩盖接近决策边界的个例。

强制轨迹再分两种：每步都喂相同 baseline h/c，用于隔离单步算子误差；喂相同 token 序列但让两侧各自滚动 h/c，用于观察累计误差。两者都通过后，再看自由解码首次分叉。

对于声称“仅实现优化”的候选，本方案建议：在冻结的 decoder replay、回归集和待晋级完整评测集上，**token ID 序列、emission frame、dedup 输出和状态一致**。这是一条可验证的门槛，不是对未见输入的数学保证。出现差异时，保存首次分叉并先归因；如决定保留变化，就转入数值/算法候选评估，不能继续称等价优化。

### 5.5 Replay 资产格式与验真

每个样本保存：

- 原 PCM hash、dtype、采样率、样本区间、pad、input/target/ownership。
- `enc_proj` 二进制及 shape `[T_valid, H]`、row-major layout、dtype、endianness、SHA256。
- 当前 baseline 的 token/frame 对、文本、status、hybrid 分支。
- 调试子集中保存 predictor teacher-forced 输入/状态和首次差异所需 logits；无需为整集永久保存全部中间张量。
- 制品来源：GGUF、各 Core ML 桶、native dylib、编译器/flags、repo/patch、observer/scorer hash。

保存和读取都校验字节数与维度，拒绝 NaN/Inf、截断文件、错误 H、非法 token、越界 frame。decoder-only replay 不会经过 Core ML，因此其速度只能解释 decoder；整链路收益另测。

现有 C ABI 只接受 PCM，`RnntDecoder` 又位于 native 实现内部，因此 decoder replay 本身也需要新增入口。建议在同一 `.mm` 内增加受调试构建开关控制的 `nemo_ane_decode_replay_v1`：接受已校验的 enc_proj、有效 T/H、解码模式、原始音频采样数和取消回调，调用同一个 decoder 与提取出的共用 hybrid 选择逻辑。hybrid 的音频长度必须来自原始未加 pad 的请求，不能用 T 或 bucket 容量反推。不得另抄一份搜索实现当参考，也不得在入口缺失时悄悄改跑完整 ASR 后仍标 decoder-only。

replay ABI 明确携带 handle、enc_proj 元素数/字节数、T/H、合法 mode、原始采样数、token/text 输出容量与诊断版本。读数据前检查 `T×H` 溢出、长度一致、H 匹配加载模型、范围和有限值；输出容量不足显式记录，不能以截断文本作成功参考。T=0 返回明确合法空或拒绝纳入性能样本，不能用零计算降低均值。

如复用现有 `nemo_ane_create`，进程仍会加载三个 Core ML 桶并预热 S 桶。“decoder-only”仅指计时区间只执行 decoder，不表示整个进程只持有 decoder 资源；其初始化和 RSS 不能解读为纯 decoder 的加载/内存成本。[P03]

### 5.6 进入下一阶段的决策

既有阈值模板提出：目标部分在困难请求关键路径占比至少 20%，或可归因 P95 达到 50 ms，才值得展开较重的 native 优化；同例 P95 改善目标为 15%。模板仍是 `PROPOSED_LOCK_BEFORE_CANDIDATE_RUNS`，实施前应冻结实际采用版本。[P07] [P08]

这些数值用于控制投入，不禁止廉价、隔离的可行性原型。若热点未达到条件，应记录理由后结束大规模 kernel 改造。对无效实验保留“正确但无净收益”的结论，同样是有用交付。

---

## 6. E01：首层 predictor 输入 gate 缓存

### 6.1 为什么能应用

当前 predictor 是两层 LSTM，典型 `H=640`、`V=3001`，每层 input/recurrent 权重都是 `[4H,H]`，代码先复制 bias，再做 input SGEMV，再做 recurrent SGEMV。[P03]

第一层的输入只由 token 的 embedding 决定，可分解为：

$$
G(k)=b_0+W_{ih,0}e(k),\qquad
g_0=G(k)+W_{hh,0}h_{0,prev}.
$$

缓存 `G(k)` 后，命中时只复制这一行，再执行原 recurrent 计算。第二层输入来自当前第一层输出，依赖历史状态，不能按 token 缓存。完整 predictor h/c 也不能跨不同历史按 token 复用。

TSTT 的 `tdt.gx` 采用相同的计算分解，但其转换器有单层 predictor、blank embedding 零值等前提，并以高精度中间运算构表。本文只借用依赖关系，不照搬这些前提。[T04]

### 6.2 第一版：保持当前求值顺序的惰性缓存

**修改入口：** `RnntDecoder::pred_step`，增加显式传入的 `GateInputCache` 或 `DecodeWorkspace`；模型权重仍只读。

伪代码如下，表示待实现算法，不是可直接编译的补丁：

```text
get_first_layer_input(token):
    if cache contains token:
        copy immutable cached row into scratch.gates
        record hit
    else:
        scratch.gates = copy(current lstm_b[0])
        run current W_ih[0] SGEMV with beta=1 and current embedding[token]
        if capacity permits:
            publish a copy as immutable cache row
        record miss

pred_step(token, previous_state):
    prepare independent output h/c exactly as baseline
    get_first_layer_input(token)
    run baseline W_hh[0] SGEMV
    run baseline first-layer nonlinear/state update
    run all remaining layers and final predictor projection unchanged
```

具体要求：

- cache miss 复用当前 `bias copy → SGEMV` 顺序；不要把 bias 移到矩阵运算之后，也不要重复加入已经合并的 bias。
- blank 行按照实际 embedding 计算，不能因为 TSTT 中 blank 为零就省掉本项目计算。
- cache row 复制到 scratch 后才允许淘汰；不保存指向可能扩容或逐出的 vector 的悬空指针。
- 首版缓存属于一次 decoder 调用，容量 0 完整退回原逻辑。若以后让 hybrid 的 greedy 和 beam 共用，只能共享 token→gate 的只读结果，不能共享两次搜索的 h/c。
- 首版固定为 `first_n_no_evict`：只收录最先遇到的 N 个不同 token，满后继续原计算、不替换旧行。可用长度 V 的 token→slot 整数索引和预分配行数组，避免哈希策略差异；eviction 计数应为 0。LRU 若有必要另做实验，并纳入 effective_config。
- 支持结构校验；`H/V/layers` 从实际加载权重读取并记录，本文数值不是允许忽略元数据的硬编码理由。

即使保持相同算子路径，也应实测数值与输出一致性；数学等价不自动等于所有编译器和 BLAS 后端下逐位一致。

### 6.3 两种生命周期分别测

| 模式 | 首版建议 | 优点 | 成本与风险 |
| --- | --- | --- | --- |
| `off` | 必须保留 | 基线和紧急回退 | 无缓存收益 |
| 单次 decode 有界 lazy | 优先，试 64/256 行 | 所有权简单，miss 复用原算子 | 短句重复 token 少时命中率可能低 |
| handle 初始化全量 F32 表 | 后续独立臂 | 推理时稳定命中，完成后可只读共享 | 启动预计算和常驻内存增加 |
| 跨请求共享 lazy | 首版不做 | 可积累常见 token | publication、锁、回收、模型身份更复杂 |
| F16/I8 表 | 另立精度臂 | 降低表存储 | 额外数值误差和读取转换成本 |

按当前尺寸，单行 10 KiB，64/256 行的数据负载约 0.625/2.5 MiB，另加索引和分配元数据。全量 F32 表为 `3001×2560×4=30,730,240` bytes，即约 **29.31 MiB**；F16 约 14.65 MiB；I8 数据约 7.33 MiB，另有尺度等开销。

全表生成需要约 **4.917G MAC**。逐行 SGEMV 保持求值方式更接近基线，但初始化可能慢于 SGEMM；两种建表路径分别测，不能把预计算成本从冷启动账本删掉。

### 6.4 收益上界与必报数据

当前一次 predictor 的矩阵乘约 6,963,200 MAC，第一层 input 占 1,638,400 MAC，即约 23.53%。这是**满命中时 predictor 矩阵 MAC 的可减少比例**，不是 decoder 或字幕总时延的可保证降幅。

必须报告：命中率、unique token、miss/淘汰、查表与复制时间、input SGEMV 累计时间、pred_step 总耗时、缓存峰值、初始化时间、进程 footprint、取消后回收情况。使用真实连续台词和不同请求，不能只循环同一句制造理想命中。

### 6.5 验收与退出

- 固定状态强制轨迹上，比对每层 gates/h/c/pred_proj；自由运行比较 greedy、beam、hybrid 的 tokens/frames/dedup。
- 测首 token、blank 初始化、全 miss、重复 token、容量耗尽、非法 ID、取消中途、两次不同 session、模型重新加载。
- 若查表/复制抵消节省，或收益落在运行噪声内，保持 `off`。
- 若全表只改善 warm 而明显拖慢 ready/首句，应按真实使用频率作摊销报告，不能只展示 steady-state 最好值。

---

## 7. E02：同轮 beam frontier 的 joint GEMM

### 7.1 项目特有的更稳切入点

TSTT 的 TDT joint batching 利用 predictor 不变时的连续帧计算。当前项目还存在一个更直接的机会：ALSD 每一轮已经构造好 `active` 与对应声学帧 `at[j]`，各行的 predictor 都能先算出。[T06] [P03]

令每行：

$$
Z_j=\operatorname{ReLU}(E_{t_j}+P_j),\qquad
L=ZW_{out}^{T}+b_{out}.
$$

不同 `j` 的 predictor **可以不同**，只要每行输入已确定。`B=active.size()`，上限取实际加载的 beam；当前模型通常为 4。因此可以用一次小 GEMM 代替多次 SGEMV；所有行都将被搜索消费，没有 greedy 跨帧推测浪费。这是针对本项目的适配推导，并非 TSTT 已经实现了本项目的 ALSD beam。若实验 batch 上限小于 active 行数，按原 j 顺序分块，全部 active 处理完后才做原来的剪枝，不能硬编码四行或提前裁剪。

### 7.2 精确修改位置与阶段切割

修改 `RnntDecoder::decode_beam` 的 active 内层，外层 ALSD `i` 循环及 `t=i-(labels.size()-1)` 保持原样。

1. **按原顺序收集。** 对每个 active hypothesis 查已有 prefix cache；miss 时按原规则调用 predictor。保存 `shared_ptr<const PredCacheEntry>`，使本轮输入状态在批处理结束前一直有效。
2. **按原顺序构建行。** 读取各自 `enc_proj[at[j]]` 和 `pred_proj`，用原 ReLU 规则填 `Z[j]`。
3. **一次批量计算。** 输出 `[B,V]` logits，B=1 可继续走原 SGEMV。是否对 B=2/3/4 使用 GEMM由实测决定。
4. **按原顺序继续搜索。** 逐行执行原 double logsoftmax、top-k、blank/token 扩展，保留原 stable_sort、截断后合并、cache 修剪、finishing 和 score_norm。

不能同时调整 beam 数、merge-first、候选去重规则、score 精度、排序稳定性或 timestamp 代表路径。那些变化属于准确性实验，不属于本工作包。

### 7.3 矩阵布局合同

| 张量 | row-major 形状 | leading dimension |
| --- | --- | --- |
| Z | `[B,H]` | H |
| 当前 `joint_out_w` | `[V,H]` | H |
| logits batch | `[B,V]` | V |

对应运算为 `NoTrans(Z) × Trans(W)`，`M=B, N=V, K=H`。先把每一行 logits 填为当前 bias，再使用 `beta=1`，尽量接近现有 SGEMV 的 bias 顺序。不能把 `[V,H]` 当成 `[H,V]` 直接读取；必须以随机小尺寸与实际尺寸对照检测转置错误。

不申请整个 `T×V` logits，只保留本轮 batch。B=4 时 Z 数据约 10 KiB、logits 约 46.89 KiB；这不需要自建线程池。SGEMV→SGEMM 的归约顺序仍可能改变浮点舍入，要通过 E00 的数值与搜索轨迹对照。

### 7.4 取消、尾行和观测

- 在批处理前和消费阶段的安全边界保留取消检查。BLAS 调用本身不能假定可中途抢占；量实际最坏取消等待。
- active 为空按原规则终止；不足 batch 的尾部按真实 B 处理，不创造假 hypothesis。
- 记录 active 行数直方图、joint 次数、有效行数、packing、GEMM/GEMV、搜索其他部分和 hybrid 触发比例。
- 记录首次分叉 `(ALSD i, active j, t, prefix_hash)`、logit 误差、blank margin、top-k 集合及最终 token/frame。

### 7.5 实验与退出

先对同 `enc_proj` 的 beam-only replay 比较 `B=1` 与按实际 active 行批量计算；此处 B=1 仅指单次 joint 处理一行，beam 搜索宽度仍保持原值，不能用 beam=1 冒充计算基线。再测 hybrid 的真实触发子集，最后进入在线 MT 共存。

若 active 大多为 1、joint 不是主要成本，或 packing/BLAS 调度抵消节省，则关闭。若 token/frame 改变但 CER 恰好没变，仍不能标“等价优化通过”；先归因，必要时转为数值策略候选。

---

## 8. E03：greedy 连续 blank 帧批处理

### 8.1 适用前提

当前 greedy 对每个 encoder frame 最多发射 10 个非 blank token。blank 结束当前帧，nonblank 更新 predictor 并继续当前帧；第 10 个 token 也必须先更新 predictor，再推进下一帧。[P03]

在 predictor 不变时，可以预先计算未来几个**已存在于本次 encoder 输出中的**帧的 joint logits。它不需要等待未来音频，但有推测浪费：一旦发出 nonblank，尚未消费的行全部作废。

### 8.2 RNN-T 状态机伪代码

```text
T = valid_encoder_frames
t = 0
symbols_on_frame = 0
pred = baseline_predictor(blank, empty_state)  # includes h/c and pred_proj

while t < T:
    check_cancel()
    batch = joint_for_frames([t, min(t+B, T)), current pred)  # half-open
    row = 0

    while row < batch.rows:
        check_cancel_at_safe_boundary()
        token = baseline_argmax(batch[row])

        if token == blank:
            t += 1
            symbols_on_frame = 0
            row += 1
            continue

        emit(token, frame=t)
        pred = baseline_predictor(token, pred)
        symbols_on_frame += 1
        if symbols_on_frame == 10:
            t += 1
            symbols_on_frame = 0

        discard every remaining row in batch
        break
```

batch 重新生成时，未达到 10 个符号的 nonblank 路径仍停在同一帧。这一点若写错，就会造成漏词、重复、时间戳偏移，且可能在普通短句上不明显。

### 8.3 实验变量与停止标准

从 `B=1/2/4` 开始；只有 B=4 明确有价值才试 B=8。记录：

- 计算行数、消费行数、因 predictor 更新作废行数。
- blank run 长度分布，以及每个 frame 的 nonblank 数量分布。
- 净 joint 时间、全部 decoder 时间、取消等待、tokens/frames。

必测：全 blank、每帧多 token、恰好第 10 个 token、blank/非 blank 交替、最后不足 B 帧、相等 logits 的 argmax、取消、pad 产生的尾部。不要用 TDT 的 duration 跳过 RNN-T 声学帧。

若作废行多、B 增大后 CPU 成本上升，选择 B=1；不要用理论 GEMM 吞吐掩盖实际多算。E02 与 E03 分别开关，任何一个有效都不要求另一个一起启用。

---

## 9. E04：独占工作区、双缓冲与有限 arena

### 9.1 只处理当前剩余成本

`PredScratch` 已存在，但 greedy 每次发射仍构造新的 `PredCacheEntry`，涉及 h/c/pred_proj 的分配与复制；beam 使用 vector 前缀、map、shared_ptr hypothesis 等结构。前端也会创建 preemphasis、FFT、power、raw mel 等数组。[P03]

E04 先测分配次数、复制字节、峰值和对应耗时。若矩阵乘占绝大多数，arena 不应抢在 E01/E02 前面。

### 9.2 分三个小补丁实施

**A：greedy 双缓冲。** 为 `cur/next` 预留固定 h/c/pred_proj 容量，逐次交换角色。写新状态时保持输入与输出不重叠，不能为了少复制把 recurrent 读到的旧 h/c 提前覆盖。保留初始空状态和每次新 decode 的清零行为。

**B：独占 `DecodeWorkspace`。** 收纳前端暂存、encoder 拷贝、joint batch 和 greedy 缓冲。完整调用期间持有独占租约，结束或取消安全回收。首版继续保持现有单 ASR worker；native 层明确拒绝重入或分配独立 workspace，不能仅依赖 Python 调度碰巧串行。

**C：beam 分配优化。** 只有 A/B 之后仍发现明显成本，才尝试有限对象池、reserve 或 prefix 节点索引。保持 label 序列相等定义、score、父状态生命周期和稳定排序。prefix tree 属于更复杂表示变更，单独做 parity，不与 joint GEMM 同补丁上线。

### 9.3 所有权合同

| 对象 | 建议所有权 | 可以跨请求保留什么 | 不能保留什么 |
| --- | --- | --- | --- |
| 权重、词表、完整 gate 表 | model/handle，只读 | 固定模型的不可变数据 | 运行中替换正在被读的表 |
| scratch、logits、FFT、enc copy | 一次调用独占 workspace | 有上限的已分配容量 | 上一次请求的语义状态 |
| h/c、beam hypothesis、prefix state cache | 当前 decode | 不跨不同输入历史复用 | 上次句子的 predictor 状态 |
| feature cache | 显式 session/epoch state | 经身份与依赖区间验证的 raw 特征 | 未验证的 PCM 指针、旧 epoch 数据 |
| Core ML input arrays | 当前 bucket 的既有锁与 in-flight 生命周期 | 安全空闲后复用 | 超时后立即覆盖仍被后台任务读取的数据 |
| metrics | 当前 request | 完整原始记录 | 用 last-success 计时填当前错误 |

TSTT 的 model/state 分离值得借鉴，但本项目已有异步 Core ML、watchdog 和 Python 回退。直接复制其 arena 生存期并不够。[T05] [T06] [P03]

### 9.4 容量、异常与取消

- 按 S256/M560/L1024 和真实 decoder 尺寸计算容量并检查乘法溢出，不把历史 M512 当生产上限。
- 对超过当前 native 能处理的音频保留既有回退行为；不能为了适配 arena 静默截断有效音频。
- 为 beam 最大扩展量、labels/frame 向量和 cache 设置可解释的上限；耗尽时走经过验证的旧分配路径或显式错误，不返回半段成功文本。
- 取消后清理引用与使用长度；容量可保留，内容不得影响下一次结果。
- 验证 worker 完成后再释放 handle；Core ML watchdog 返回超时后不把 still-in-flight 缓冲重新借给下个请求。

内存高水位、live bytes 与保留容量分别报告；“没有内存泄漏”不等于所有大缓存都值得常驻。

---

## 10. E05：joint 优先的 W8A8 与 NEON 实验

### 10.1 明确基线实际上是什么

当前 native GGUF loader 把 Q8_0 张量解码为 F32，decoder 再调用 F32 SGEMV。因此“已有 Q8_0 模型”不等于 decoder 正在执行 INT8 点积。[P03]

把这些实际加载的 F32 数值重新编码为 per-row INT8，是**额外一次量化**。首版保持 h/c、LSTM、sigmoid/tanh、predictor projection 和 beam double 分数不变，仅替换 output joint 矩阵。这样能隔离误差并减少循环状态被量化影响的范围。

### 10.2 矩阵与数值合同

对第 o 个权重行、当前第 j 个 activation 行：

$$
s^W_o=\max_k|W_{o,k}|/127,
\quad q^W_{o,k}=\operatorname{clip}(\operatorname{round}(W_{o,k}/s^W_o),-127,127),
$$

$$
s^Z_j=\max_k|Z_{j,k}|/127,
\quad q^Z_{j,k}=\operatorname{clip}(\operatorname{round}(Z_{j,k}/s^Z_j),-127,127),
$$

$$
L_{j,o}=b_o+s^Z_j s^W_o \sum_k q^Z_{j,k}q^W_{o,k}.
$$

需要在实现中锁定 round 的舍入规则、饱和规则、scale 类型和布局；全零行单独处理，避免除零。NaN/Inf、损坏权重、非法尺寸必须显式错误，不能靠回退掩盖。对于合法输入和完整权重，仅 ISA 不支持或预先定义的可恢复加速路径不可用时允许 F32 回退，并记录原因。

当前 H=640，保守的点积绝对上界是 `640×127×127=10,322,560`，在 signed INT32 范围内。若支持其他形状仍需按实际 K 重新验证，不能因当前 H 安全就省略检查。

### 10.3 实施步骤

1. 先实现可审计的 scalar INT8 参考和 pack/unpack 校验；它只用于数值对照，不用于宣传性能。
2. 权重在模型初始化时预量化并打包，保存原始加载后权重的 hash、量化格式版本、scale 和 kernel layout。
3. 再引入 ARM64 dot-product kernel，并做运行时能力检查；不支持时保留基线。M1 的收益要与 Accelerate 的实际小矩阵路径比较，不能用 x86 VNNI 基准替代。
4. 正确处理 `V=3001` 的输出尾行、batch 尾行、对齐和 padding；补零只用于物理打包，不能增加虚假词表项。
5. 将 activation quantization、packing、integer dot、dequant+bias 全部计入 joint 总时间。
6. 分别跑 greedy、beam、hybrid；beam 的 logsumexp 继续使用当前 double 运算。

E02 的 F32 GEMM 与本节 INT8 先独立对照，然后才组合。不要同时量化 predictor、多项非线性和 encoder attention，否则错误无法归因。

### 10.4 内存账本

`joint_out_w` 的 F32 数据约 7.33 MiB；I8 数据约 1.83 MiB，另加约 3001 个 scale、alignment、packed layout 和临时缓冲。

原型若保留 F32 fallback，实际是同时持有两份权重，不能写成“RSS 减少 75%”。是否释放原 F32、能否快速回滚、失败时如何恢复都属于下一阶段独立决策。对 32 GiB 机器，这一矩阵的存储节省并非首要动机，重点仍是实际计算成本与系统竞争。

### 10.5 精度评估与回退

必须比对全词表 logits、blank/候选 margin、top-k 集合、teacher-forced h/c 轨迹、最终 token/frame、CER S/D/I、短应答、数字、否定和 BGM 插入。量化会改变数值；结果即使整体 CER 相近，也要检查关键事实是否退化。

不能仅以“top1-top2 margin 大”宣称量化决定必然安全，除非有经验证的误差界。首版不加入未经证明的按 margin 混合回退策略，避免又引入一个调参维度。

若相同形状下总 joint 时间不优于 F32、重排序误差导致输出退化、或系统并发下没有净收益，停止此项。TSTT 在英语语料上的量化代价不能代替本项目日语验证。[T03]

---

## 11. E06：CMVN 前 log-mel 缓存

### 11.1 为什么这项要晚做

当前最大分段 2.8 s，draft 至少 1.6 s 才出现、更新间隔 1.2 s，很多句子只会有很少几次可重复前端计算。TSTT web/live 的更频繁整句重算不能直接作为这里的收益依据。[P04] [P05]

先记录每段 draft 次数、相同起点/pad 的重算比例、原始 mel 的可重用帧比例以及前端总耗时；只有查缓存、复制和仍需执行的 CMVN 之后存在净收益才实现跨请求复用。

### 11.2 两套前端不能互换

| 要素 | 当前项目 | TSTT | 本方案要求 |
| --- | --- | --- | --- |
| STFT 边界 | zero padding | reflect padding | 保持项目规则 |
| mel 帧数 | padded 样本数整除 hop | `L/hop+1` | 保持项目有效帧计数 |
| FFT | vDSP，power 有 0.25 修正 | 自有 FFT | 首版不换 FFT |
| raw log-mel | double、中间 double log | float raw / logf | 缓存当前 double 值 |
| CMVN | 当前全段、double 两遍、N−1 | 参数与前端路径不同 | 保持当前计算次序及 guard |
| padding | 请求显式两侧 pad，另有 STFT 越界补零 | 另一套边界处理 | 不混淆两类 padding |

来源：当前 `Frontend::compute` 与 TSTT `frontend.c`。[P03] [T07]

### 11.3 E06-A：先拆职责，不加缓存

把当前前端逻辑拆为两个可测试步骤：

1. `compute_raw_logmel(...)`：完全保留 preemphasis、window、FFT、mel、log、帧数及 double 存储。
2. `normalize_logmel(...)`：读取当前请求的全部 raw 帧，按原有两遍 double 顺序计算 mean/variance、guard 与输出布局。

这里的函数名是拟议接口。第一补丁只重构边界，要求输出一致；不要同时引入累积统计量、Welford 方差、float 缓存、FFT 替换或跨请求数据。

### 11.4 E06-B：受限的 append-only 缓存

先只支持同一 session/epoch、同一音频起点、同一 pad、PCM 前缀不可变的增长 draft。final pad 变化先走全量计算。

定义原音频 `[a,b)`，两侧补 p 个样本，hop=160。第 f 个局部 mel 帧的绝对中心为：

$$
c_f=a-p+160f.
$$

512 点 FFT 的原始采样依赖，加上 preemphasis 的前驱样本，保守覆盖闭区间：

$$
[c_f-257,\ c_f+255].
$$

只有这一区间完全落在两次请求共同且已确认不可变的真实 PCM 内区，才允许复用该帧 raw log-mel。靠近左/右边界、依赖虚拟 pad 或“之前缺失、现在新到达”的样本时全部重算。该规则故意保守；可以牺牲少量命中来减少边界风险。

每次仍对**当前完整有效 mel 序列**重做 CMVN。增长请求改变归一化统计量，旧 normalized mel 不能直接拼接；更不能由 raw-mel cache 推出 encoder 输出/KV 可以无损复用。当前图中的非因果/全局依赖和每段 CMVN 已足以否定这种无条件复用。[P03] [P12]

统计帧数明确为 `T=floor((b−a+2p)/160)`：包括显式两侧 pad 产生的全部 T 帧，排除填满 Core ML bucket 时额外补入的零行。按这 T 帧执行原有 double 两遍统计，保持短输入处理、`T−1` 方差分母与 guard 的实际位置。

### 11.5 缓存键、身份和 API

建议键至少包括：

```text
session_id + epoch
immutable_audio_buffer_generation / verified PCM span identity
frontend_fingerprint
absolute_frame_center + sample_grid_phase
```

`frontend_fingerprint` 覆盖实际采样率、FFT/window/mel 参数、preemphasis、guards、padding/frame 规则、raw dtype 与实现版本；模型或参数改变即失效。

当前 C ABI 没有 session、epoch、绝对起止样本，Python 的 `start_sample` 仅在回传后参与 `frame×1280−pad+start_sample` 去重。要跨请求缓存，必须把所需身份通过新请求接口明确传入，不能用 numpy 地址、长度或单独的 start 值猜测“同一段音频”。[P03] [P05]

这里的新 request/epoch 字段属于 native 内部接口与诊断数据，不意味着扩展当前 WebSocket v1 报文；对外协议保持原契约。[P29]

生产路径不必每次重新 hash 整个增长 PCM；可由拥有不可变音频块的上层提供 generation、连续 span 和校验合同，调试阶段用 PCM hash/抽检证明合同。seek、重连、来源变化或块被覆盖时必须换 generation。

缓存只保留当前 active span，并设 frame/byte 上限。可用当前最大 native 桶的 1024 行作为首轮容量候选：80 维 double 数据约 0.625 MiB，另计索引；超限全算或淘汰过期行，不能截断音频。session finish/close、seek、epoch 或 PCM generation 改变即失效。新行先在任务私有 staging 完整生成，发布前再次核对缓存代际；取消或旧代任务不得填回已失效缓存。首版直接放弃被取消任务新增行即可。

### 11.6 E06-C：跨 pad/overlap 只在后续考虑

350 ms 与 500 ms 相差 2400 个样本，恰好 15 hops。这只说明**相同起点时内部网格存在对齐可能**，不说明边界帧相同，也不保证两次请求起点一致。

跨请求的一般复用要检查 `(a₁−p₁) mod 160 == (a₂−p₂) mod 160`，并按绝对中心和完整依赖区间匹配。切分起点移动一个样本就可能改变 hop phase；不得把旧局部 f 直接映射到新局部 f。

先不缓存虚拟 padding 帧；先不复用跨模型或跨 epoch 特征；先不改变 CMVN 累计顺序。若 E06-B 没有可测收益，不进入这一复杂阶段。

### 11.7 必测集合与停止标准

- 同 start/pad 增长，右边界从缺样本变成真实样本。
- pad350→500、start 移动 1/159/160/2400 个样本。
- 静音、脉冲、短于 FFT 的音频、接近 hop/桶边界的长度。
- overlap 全旧、部分新、已提交区间变化。
- seek/epoch、PCM buffer 复用、模型/参数变化、并发及取消。
- cache 开关前后 raw/CMVN、bucket、token/frame/dedup 的一致性。

净收益需包括 lookup、依赖判断、复制、未命中计算和完整 CMVN。若复杂度高而只省少量不可见 CPU 时间，关闭跨请求缓存，保留无副作用的职责拆分和测试。

---

## 12. E07：Core ML 图、位置常量与融合

### 12.1 先确认已做过的工作

当前导出器已在构建阶段预投影相对位置并注册常量，也已把 `joint.enc` 放入 Core ML 图尾部，native 得到的就是 `enc_proj`。因此这两项不能再作为“新引入 TSTT 技术”的预计收益。[P12]

当前生产 S/M/L 桶是 256/560/1024 mel 帧。若修改导出器，必须同时记录各桶图、权重压缩、精度、compiled artifact 和有效 mask。历史 M512 性能只能帮助理解探测过程，不能替换 M560 的实测。

### 12.2 仅在 encoder 成为热点时启动

按实际 graph 与 profile 检查：未折叠的常量投影、重复布局转换、可合并的线性/BN、CPU fallback 算子、output copy 的 dtype/stride 路径。一次只改一个图变换，按 E00 检查 normalized mel→enc_proj。

LayerNorm 的 gamma/beta 可以在满足结构条件时折进邻接线性层，但其基于当前输入的 mean/variance 计算不能简单删掉。BN 推理期融合也必须使用 frozen running statistics。TSTT 的 C 实现优化并不会自动改变 Core ML 编译结果。[T04] [P12]

未经 Instruments 或可信系统证据，不宣称“整个 encoder 100% 在 ANE”或“空闲 ANE 可以直接分担 MT”。无法采集硬件落点时仍可做功能与时延实验，但硬件利用结论保留 UNKNOWN。

### 12.3 暂不纳入首批的微优化

- 向量 sigmoid/tanh 或近似 exp：影响循环状态，另立数值策略实验；TSTT 的 fast LSTM 也明确允许最后几位变化。[T05]
- 原生替换整个 encoder attention：现有路线已是 Core ML，不是把 TSTT kernel 链接进来就能使用。
- 为减小 bucket 而削减 pad/切断音频：属于输入/质量策略变化，必须走现有 ASR 边界实验。
- 将全段非因果模型当成有缓存的因果模型：需要模型与训练/推理契约支持，本方案不把它作为低层优化。

---

## 13. E08：CPU 调度、MT 共存和热稳定

### 13.1 不把现有线程字段当成 native 控制

当前 `AsrConfig.threads` 在 speech.cpp 加载路径生效；NeMo ANE bridge/create 接口没有对应参数。仅修改 TOML 中的 `threads=1/2/4`，不能证明 Accelerate decoder 并行度改变。[P05] [P11]

第一批保留 Accelerate 当前调度和单 ASR worker。若 E05 引入自有 kernel/worker，则以独立选项控制，并记录 requested/effective/observed worker 数。若未来使用某种 Accelerate 线程控制机制，必须先验证目标 macOS 和框架版本的实际支持与生效，再纳入实验；本文不假设有一个通用设置即可控制所有 BLAS 调用。

### 13.2 三种负载都要有数据

| 负载 | 目的 | 主要观察 |
| --- | --- | --- |
| decoder-only replay | 检查计算/packing 成本 | decoder 分解、输出一致性 |
| ASR 同 PCM replay | 验证前端/encoder/decoder 总成本 | bucket、hybrid、总时间、取消 |
| Chrome 1× + ANE ASR + MLX MT | 验证实际系统收益 | first useful、final DOM、MT 排队、掉帧、内存/热趋势 |

任何增加 CPU worker 或忙等的方案，都要检查是否拖慢 Chrome、MT 的 CPU 提交线程及系统调度。TSTT 的短忙等策略不能直接当作适合本机笔记本的默认值。[T05]

### 13.3 长跑与资源结论

仅对通过局部筛选的最终候选执行较重长跑，按 0—15、15—30、30—45 min 分桶报告 P50/P95、队列、footprint、swap 与掉帧趋势。与相同播放设置的字幕关闭对照、部署基线分别比较。[P15]

没有能源/热传感数据时只报告可观测的性能与资源趋势，不能从 CPU 利用下降推导续航提升。需要额外权限的定量功耗采集，留到对应执行步骤按机器权限处理，不阻塞本方案的静态适配结论。

---

## 14. E09：整体移植、WASM 与独立后端的触发条件

当前不建议为这些微优化引入完整 TSTT runtime、替换 619M 日语 ASR、重写全部解码协议或迁移整个系统到浏览器。必要时可以建立独立实验后端，但要单独满足：[T02] [T04] [T05]

1. 有明确且兼容的日语 checkpoint、结构转换和 tokenizer/前端验证。
2. 支持本项目需要的 emission 信息、取消、session/epoch、合法空和错误语义。
3. 与当前 ANE 路线在相同日语、相同片源、相同目标设备上比较质量、全链延迟和资源。
4. 若采用 WASM，另行验证扩展运行环境、线程/内存/部署约束；ASR 浏览器化并不会自动移除现有 MLX MT 后端。

将来若用户另有英语字幕、Linux CPU 服务或无需安装原生 ASR 的目标，TSTT 作为完整后端的价值会更高。那是独立产品决策，不应通过本次优化支线偷偷扩大范围。

---

## 15. C00：冻结资产、能力与结构化结果合同

### 15.1 为什么先做这一层

当前项目已有 `ASRAdapter.transcribe(pcm_f32, span, options) -> ASRHypothesis`，适合先挂离线候选；但 `ASRHypothesis` 只有文本、tokens、timing、flags 等字段，没有完整的生成终止状态。`run_asr_units()` 主要识别 `error` / `ane_error_*`，并会将缺少的 `total_ms` 取为 0。这对可能超长、截断、取消或对齐失败的生成式 ASR 不足。[P17] [P18] [P31]

先补可观测合同，再做模型比较。否则“很快返回一段截断文本”“没有 timing”“对齐失败后保留空 tokens”都可能被误计为成功。修改评测器后，NeMo 对照也必须用同一新版重新跑，不能只给候选使用新统计口径。

### 15.2 模型与代码身份

| 对象 | 本次固定版本 | 用途 / 限制 |
| --- | --- | --- |
| Cohere 2.0 | `48365bd792a8542f8a833ee468c261106a9dc80d` | 官方 2B 权重、tokenizer、processor 和配置 |
| Cohere 2.0 Nano | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` | 官方约 450M 权重与配置；首选轻量候选 |
| MLX Audio | `602f00a469c025b8f48d6d95565f593aa49e12b6` | `cohere_asr_v2` 实现，独立记录本地适配 patch |
| FluidInference Nano Core ML | `e662d2c9cf781c4a6303f023d99999e8acfcbe87` | FP16 / q8 encoder + FP16 decoder，静态 35 s，文本输出 |
| FluidInference 2B Core ML | `3e9a4f2e3a86282173b26554533434beae79d29e` | FP16 路径，静态 35 s，文本输出 |
| FluidAudio | `5ce731476a5e815c42635ea79e58bf37642fcb5c` | 已合入 2.0 / Nano 的 Core ML 运行时 |
| FluidVoice-Labs Nano Core ML | `50e66994fb31ee6d32d3945ccde0690ecbdcb14f` | 分段 encoder、5/15/35 s 桶、独立 CrossKV 与 timing heads |
| Pipit | `c61e9dab15aa70345101a4ca034d1cc6a62b0d0f` | 可审阅的 FluidVoice 制品运行时，需修正后接入 |

上述是上游快照身份，不替代本地文件校验。加载前登记实际 safetensors / tokenizer / configuration、每个 `.mlmodelc`、词表、运行库和 patch 的 SHA-256。模型 registry 继续要求固定 revision、许可核对和 `trust_remote_code=false`；不要为加载方便打开远程任意代码。使用已支持模型的锁定依赖或审阅后的本地实现。[P33] [C01] [C02] [C05] [F01] [F02] [F03] [F04] [F06]

### 15.3 不同后端的能力必须显式区分

| 能力 | 官方参考 | 当前 MLX Audio | FluidInference + FluidAudio | FluidVoice + Pipit 参考实现 |
| --- | --- | --- | --- | --- |
| 2.0 / Nano 文本识别 | 有 | 有 | 有，两种模型 | 本文核验的是 Nano 制品 |
| 固定语言与风格 | `ja` / verbatim 等 | 已支持 | 2.0 运行时有对应配置 | 当前加载提示词硬编码 auto，需补 `ja` |
| CTC 时间戳 + boundary 细化 | 有 | 已实现 | 此快照未导出这两组头 | 制品中已实际导出 |
| 独立输入已有文本作强制对齐 | 官方 encoder + heads + aligner 可组合 | 无现成独立公开 API | 无上述头 | 不能仅因有 heads 就视为已有合格 API |
| 自然 EOS / token limit 区分 | 可在生成返回/循环中采集 | 当前对外结果未区分，需适配 | 需要审查并映射实际停止原因 | 当前缺显式 EOS 完成状态，需补 |
| 推理中协作取消 | 取决于具体执行循环 | 当前缺本项目所需回调 | 接本项目前逐阶段核验 | 当前主要在窗口间检查 |
| 原生因果流式识别 | 未提供 | 分块不等于因果流式 | 静态块推理 | 分桶/分块不等于因果流式 |

`capabilities.json` 由实际加载代码生成并与制品校验：支持哪些模型、prompt mode、beam、时间戳头、对齐 API、max context、cache slots、取消检查点、stop reason。requested 与 effective 不一致时应 BLOCKED 或建立明确回退臂，不能静默忽略。MLX 的 `**kwargs` 接受参数并不证明参数被消费；例如不能把未实现的 `num_beams` 当成已生效。[C05] [C06] [F03] [F06]

### 15.4 拟议内部结果结构

以下为待实现的内部合同，不向 WebSocket v1 直接添加字段：

```python
AsrExecutionResult(
    request_key, span, model_identity, runtime_identity,
    task_kind, completion_kind,     # transcribe / align；完成证据按实际算法定义
    hypothesis,                    # raw text / tokens 保留原始结果
    status,                        # success / legal_empty / cancelled /
                                   # timeout / length_limit / error / unsupported
    stop_reason,                   # eos / max_tokens / cancel / runtime_error ...
    eos_seen, generated_tokens, token_budget,
    alignment_status,              # not_requested / aligned / partial / failed
    timing_provenance,             # 算法、resolution、文本 offset、时间轴原点
    requested_config, effective_config,
    timing,                        # 缺测为 None，绝不默认 0
    submitted_at, compute_started_at, compute_done_at,
    cancel_requested_at, logical_result_discarded_at,
)
```

字段最终落在版本化类型或 sidecar；这是数据含义，不要求逐字复制该伪代码。`legal_empty` 必须由明确的无交付需求或已验证 ownership 规则解释，不能只因文本为空就成立。真实有语音而模型自然 EOS 后输出空，仍保留自然结束事实，并在固定参考中计删除/漏句。空输出、对齐失败和执行失败分别记录。

统一合同必须按 `task_kind / completion_kind` 解释完成证据。Cohere 自回归转写要求真实 EOS；当前 NeMo RNN-T 以合法的声学帧遍历和返回状态证明完成，例如 `completion_kind=rnnt_frames_exhausted`；仅对齐任务使用 `alignment_completed`。后两者的 `eos_seen=null/N/A`，不得伪造 EOS，也不能因没有 EOS 将合法 NeMo 对照或 alignment-only 结果判失败。所有类型仍分别记录取消、超时和异常。[P03] [P31]

**ASR 的 EOS 与 MT/caption 的合法终态分开。** ASR 自然结束只证明该次 ASR 生成结束，不能据此补造 MT 的 EOS；ASR length limit 的部分文本可保留用于诊断，但不能伪装为完整 final。下游采用条件由用途决定：whole-target 离线 CER 可以保留未对齐文本；需要跨上下文归属时，缺可靠时间戳不得交付。

### 15.5 C00 完成条件

首轮验证当前已实现能力的真实执行及其结构化状态，包括相应完成证据、静音空、超限、异常和不支持参数；取消、对齐失败在具备该能力的 adapter 中验证。每个请求有结果行，计时缺失会阻断速度结论，未启用的模型路径不能 PASS。阶段产物包括 registry、capabilities、effective config、结构化 rows 和统一评分器反例。本步骤不要求上线或下载全部转换格式。

**按 capability 与 scope 区分 N/A、unsupported 和缺失。** 文本首筛无需先实现独立强制对齐或在线取消；缺少这些可选能力只阻断依赖它们的 timed ownership / 在线集成。FluidInference 文本 bundle 的 heads parity 可明确 N/A，不能伪造通过；纯 MLX arm 的实际代码/权重身份也不要求一个不存在的 native dylib。对于该 scope 本应具备却没有记录的证据，仍按 BLOCKED 处理。

---

## 16. C01：先验证真实日语质量与错误互补

### 16.1 本项目为什么值得测 Cohere

Cohere 2.0 / Nano 是多语言语音转写模型，包含日语和中文；它们不直接完成本项目日语→中文翻译。官方 FLEURS 日语结果给出的 2.0 / Nano CER 分别为 2.28% / 4.17%，说明有首筛价值；公开朗读语音、评分规则和上下文与本项目日剧不同，不能拿这些数值减去 Stage 7/8 CER 预测收益。[C01] [C02] [C03]

本项目要验证的是：短语音、背景音乐、重叠、轻声、口语省略、专名和情绪对白。跨模型对照还可帮助识别当前错例的可恢复空间：Cohere 能修复的错句不自动说明 NeMo 的模型上限已到；NeMo 参考实现是否同样能修复，仍需 E00 / Batch 4B 回答。

### 16.2 首轮冻结条件

| 维度 | 首轮条件 | 后续变化方式 |
| --- | --- | --- |
| 数据 | 与 NeMo 相同的真实原始 PCM、`input/target/captured`、固定 eligibility | 独立封存 holdout；不按候选输出重切参考 |
| 语言 | 明确 `ja` | 自动检测单独消融，不作为短句默认 |
| 文本风格 | `verbatim` | clean 单独列为策略变化 |
| 窗口 | D-unit 保留冻结 unit 边界；D-runtime 保留现有 2.8 s VAD 与 overlap | 两套输入构造分开；2.8 s 不是所有模型或所有 unit 的统一长度 |
| 首次 ownership | whole-target，输入不混入待裁剪的额外上下文 | C03 通过后才做带上下文的归属 |
| Cohere 解码 | 明确贪心、固定 token budget、记录自然 EOS | 未实现 beam 就拒绝；NeMo 对照保持冻结的 hybrid |
| 精度 | 官方发布权重/已验证参考精度 | MLX 量化、Core ML 转换各自单因素 |
| MT | 固定当前模型、模板和受控历史 | 不同时更换翻译器/术语策略 |

首筛分两种输入构造，分别冻结 manifest、参考与分母：

- **D-unit 质量对照**：按 30/60/168 集合各自的原始 unit 边界裁出音频，令 `input_span=target_span`，不附加真实上下文；两模型在该专用输入上重新运行。unit 可能长于 2.8 s，不能为贴合生产窗口重切后仍沿用原来的 CER 分母和历史成绩。NeMo 保持原先冻结的 hybrid 与显式 pad 策略；上表 `ja`、verbatim、贪心等 Cohere 参数不反向改写 NeMo。
- **D-runtime 生产切片重放**：保留当前 VAD 的 2.8 s/overlap、真实输入和目标序列，检查短片成本与实际调用行为。C03 完成可靠时间归属后才比较正式 target CER 和交付；text-only 后端可作隔离窗口诊断，不能靠字符串裁剪混入同一归属指标。

若同一份既有集合同时有语义 unit 与生产 VAD 记录，两个构造引用各自清单/hash；缺少一种就明确未测，不凭 cue 序号猜测对应关系。

“相同输入”指相同真实 PCM 与交付目标；各模型必须使用自己正确的 frontend、tokenizer 和内部 mask。NeMo 的 80 mel、CMVN、帧原点不能强塞给 Cohere 的 128 mel。人工零 padding 是显式 adapter 条件：第一轮完整保留并记录各现有参考实现的正确策略；若要比较额外 500 ms padding 的作用，独立设 `C-PAD` 消融。不能将更改 pad、模型与窗口后的收益全部归因于权重。[P03] [P18] [C01] [C02]

官方对短于约 4 s 的已知语言片段建议显式指定语言；本项目 2.8 s 窗口恰好经常落入这个范围。这里使用 `ja` 有实际适配意义，而不是宣称自动语言检测不可用。[C01] [C02]

### 16.3 先小样本、再开发集，最后留出

1. **30 条调试集合**：复用 20 条难例与 10 条正确对照；加入不同长度和真正无语音样本用于接口检查。它用于尽快暴露截断、空输出、prompt 错配和 tokenizer 问题。
2. **既有 60 单元与 168 cues / 14 scenes**：分别按各自原始定义计分，不把两个数据集混成一个分母。分析长度、声学条件、语法和专名类别。
3. **冻结候选后独立留出**：按第 25 节的未调参节目/连续场景合同执行，并保留正确对照与高风险保护集。

顺序执行 Nano、2B 和 NeMo，避免同时加载导致资源污染。2B 首轮定位为离线质量对照：即使其 M1 实时速度不够，也可用于判断 Nano 或当前模型的错例差异。若官方参考在目标设备仅能低速运行，可以对少量固定样本做离线参考，不用其他机器的延迟替代 M1 测量。若目前只有 MLX 结果，标为“该实现的初筛”，在 C02 同模型 parity 完成前不把差异全归因于模型。

### 16.4 必须输出错误转移矩阵

除固定分母 CER 外，每条 protected unit 经人工核对后归入：

| NeMo | Cohere | 解释 |
| --- | --- | --- |
| 正确 | 正确 | 共同正确；用于保护与资源比较 |
| 错误 | 正确 | 可修复空间；判断复核触发是否能命中 |
| 正确 | 错误 | 新退化；关键事实必须单独记录 |
| 错误 | 错误 | 共同困难；可能还需分段、声学或 MT 改进 |

“任一模型正确”的 oracle union 只表示理论互补上界，不是可部署 reviewer 的结果。运行时不知道真值，必须再验证可观测触发规则与选择规则；不能用人工挑正确答案计算线上提升。

输出 `error_transitions.jsonl`：原音频/span、两个 raw hypothesis、归属后文本、S/D/I、关键事实、人工判断、是否原本已正确、对应 MT 结果。至少检查数字/分数、否定、主体受体、授受/被动、专名、短应答与重复感叹，不用“句子更通顺”代替转写正确。

### 16.5 ASR 与 MT 的收益拆开

保留两条翻译评估：**人工正确日文→当前 MT** 用于观察翻译器自身错误；**实际 ASR 选稿→同一 MT** 用于观察上游改善是否转化为中文改善。两条轨道用相同 context 政策和冻结参考，各自记录历史是否包含前序错误。[P15] [P16]

`ポケベル`、`シャーペン`、`30分の1`、`運んでもらえて` 等既有关注类别需要同时检查识别和翻译。若 ASR 已正确而中文仍错，应归因到 MT/上下文，不继续通过叠加 ASR 模型解决。多模型输出不得未经选择就进入真实 Qwen 历史。

### 16.6 C01 的继续与退出条件

在开发集上只有 CER 小幅变化、关键错误没有净改善或正确对照出现新关键退化时，先报告 INCONCLUSIVE / FAIL，不扩大在线双模型投入。若 Nano 明显不如 2B，不自动加大 Nano 量化或强行移植 ANE；先判断差异来自实现、窗口还是模型能力。进入 C05/C07 需要可解释的净收益和预注册目标，最终产品门槛沿用第 26 节。

---

## 17. C02：复用 MLX 实现，同时补齐终止、计时与取消

### 17.1 已有能力与真正的缺口

固定版本 MLX Audio 已有 `mlx_audio/stt/models/cohere_asr_v2/`，支持官方 2.0 / Nano 权重、语言、verbatim/clean，以及 CTC + boundary 时间戳。其当前实现以贪心逐段生成为主，不提供本项目可直接使用的 beam、批处理或独立 forced-alignment 公共入口。[C05] [C06]

因此首轮不重写完整 FastConformer / Transformer；优先复用已有实现，建立一个小的可审阅适配层或固定 patch。所有参数通过能力握手；不能只因为函数有 `**kwargs` 就假设 `num_beams`、取消回调或内部缓存参数生效。

### 17.2 同模型 parity 必须先于量化结论

按以下层级比较官方参考与 MLX，使用同一官方 revision 和实际权重映射：

1. PCM、长度、pad、128 mel features、有效 mask、归一化与 subsampling 帧数。
2. encoder 输出和两类 timing head 所需中间层；将最终 encoder 差异与对齐分支差异分开。
3. 给定相同 decoder token 前缀的 logits、KV / cross-attention 状态和下一 token；记录首次分叉。
4. 自由贪心解码的 token 序列、原文、自然 EOS 与 token budget；浮点差异导致分叉时定位 margin，不以 CER 相同代替分析。
5. 对相同给定文本单测 CTC/boundary logits、词表映射与对齐输出，避免把转写差异误作时间戳误差。

数值容限由参考精度、算子和数据冻结；不要求不同硬件位级相同，也不能容忍未解释的系统性漂移。跨 NeMo/Cohere 不做 encoder 或 token ID parity，两者的 token 体系与模型定义不同。

首次基线保持 loader 的头部精度策略。当前 MLX 实现排除 alignment heads 的常规量化并保持其高精度处理；不能全模型一键量化后仍声称时间头未改变。4-bit / 8-bit 权重属于新实验臂，记录 group size、排除模块、权重来源和转换脚本 hash。[C06]

### 17.3 自然 EOS 与超限必须来自真实循环

当前 `generate()` 在见到 EOS 或达到 token 上限后返回同类输出，对外没有充分区分 stop reason。适配时在实际 token 生成循环记录 `eos_seen`、结束 token、generated count、per-chunk budget 和 stop reason；不能以“文本非空”或“长度刚好小于上限”猜测。EOS 恰好出现在最后一次允许迭代也要正确区分。[C06]

按当前 tokenizer 的定义区分 prompt token 与新生成 token。长音频的每段 budget 与整次调用总 budget 分开统计；分段中的任一截断不能被后续自然结束掩盖。新模型 EOS token ID 由固定 config 读取并核验，不沿用 NeMo blank、旧 Cohere 或 MT 的 ID。

### 17.4 延迟必须包含真正完成的计算

MLX 可能延迟求值，计时应在所测边界确保相关数组实际完成；保存 encoder、decoder、timing heads、CPU alignment、detokenize、同步/拷贝、queue 和 total wall。同步本身影响执行，正式比较双方使用同一观测策略。

分开冷加载、首推、预热后不同请求、同句重复、不同长度和 token 数。报告 batch=1 的服务时间与 RTF；“一段音频能快于其时长完成”只说明吞吐可行，不能证明首字幕足够快。按真实 2.8 s 及更短输入比较，不能仅报告 35 s 长块吞吐。

### 17.5 与现有 GPU owner 合作

项目在 `backend.mt_pool` 的同一个持久线程中初始化、运行和释放 MLX ASR / MT。离线实验可以独占该进程；一旦接生产，Cohere 必须服从同一资源 owner 和既有 `_gpu_fallback_lock` 协调，不能另建 executor 或 `asyncio.to_thread()` 抢 GPU。[P05]

当前调度优先级只在任务边界生效，不能抢占已提交的 encoder / GPU 工作。新增协作取消可在 encoder 前后、decoder 迭代之间、alignment 前后检查；记录最长不可抢占阶段。`timeout` 放弃输出和 `compute_done` 分别记时，运行中的数组与模型不能因逻辑取消立即释放。没有本项目所需取消能力时，只进入离线实验。

### 17.6 C02 交付

交付固定代码 patch、权重映射覆盖表、reference→MLX parity、真实 stop reason、明确取消点、cold/warm 分组成本和能力 JSON。纯识别、CTC 时间戳、boundary 细化各自单列成本；未实现独立 alignment API 就标 unsupported，不通过重新 ASR 后偷偷替换文本伪装成“对给定文本对齐”。

---

## 18. C03：时间戳与强制对齐先服务于边界诊断

### 18.1 可借鉴的是独立对齐分支

官方 2.0 系列有用于已知转录文本的 CTC 对齐头和 boundary 头：前者提供约 80 ms 网格，后者利用更高分辨率边界信号细化到 10 ms 网格。日语/中文输出单位按 tokenizer pieces 处理，不能一概称为自然语言词或逐字时间戳。[C01] [C02] [C03]

10 ms 是输出/特征网格分辨率，**不是 10 ms 真实边界误差保证，也不是总对齐耗时**。本项目是否改善 overlap 去重、短应答归属和字幕时序，要用人工标注的目标领域边界验证。

### 18.2 不把 CTC 头当成已经成立的独立识别器

技术报告区分两个训练阶段：第一阶段在 ASR 的交叉熵训练之外加入辅助 CTC encoder head；第二阶段冻结 encoder 和 decoder，以 Bayes-risk 目标专门改善已知文本的时间边界，**这一阶段**不再加入标准 CTC 识别损失。官方未报告最终时间戳头作为独立 CTC 日语识别器的质量，不能用完整自回归模型的 CER 为它背书。[C03]

因此本方案撤下默认的“CTC-only 直接替换自回归 decoder”路线。若未来另行研究，必须独立证明识别质量与训练适用性，不能用对齐头存在或 logits 维度推导成熟的低延迟 ASR 路径。

### 18.3 对齐给定文本仍有完整成本

官方可通过 encoder 的中间 hidden states、`get_alignment_logits` 和 `processor.align_word_timestamps` 为外部给定文本对齐，不必运行其自回归 decoder。但仍要运行 **Cohere 自己的 encoder + 时间戳头 + CPU 对齐算法**。不能重用当前 NeMo encoder 输出，也不能将成本当作零。[C01] [C02] [C03]

**给定文本必须覆盖实际 input PCM 中的全部语音。** 输入含上下文时，应使用 input 全段转录，或者把 PCM 裁到与给定文本对应的范围。不能拿 target-only 参考或经 ownership 裁过的 NeMo 文本，直接对齐带有未转录前文的整段输入，再将结果视作可靠边界；强制对齐接口不是片段文本检索接口。错字、缺字、漏句仍须分别保留文本错误与 partial/failed alignment。[C01] [C02]

时间头依赖中间层：配置中的 `word_timestamp_layer=8`，boundary 层 full 为 24、Nano 为 18；具体层索引语义依照实现，不凭口头层号转换。boundary 分支还需要原始 feature 路径。仅导出 encoder 的最终 projected output 不足以复现这套对齐能力。[C04] [F04]

### 18.4 三组互不混淆的实验

| 实验 | 给定文本 | 目的 | 是否能直接决定转写正确 |
| --- | --- | --- | --- |
| A-align-ref | 人工核准日文 | 时间边界和算法准确性基准 | 文本真值来自人工，不来自对齐器 |
| A-align-nemo | 同一段 NeMo 原文 | 诊断当前 emission-frame 与更细对齐的差异 | 不能；错误词也可能被对齐到音频 |
| A-align-cohere | 同次 Cohere 原文 | 评价完整候选的时间归属 | 需独立检查文本与边界 |

每组再比较 none / CTC-only timestamps / CTC+boundary。这里的 CTC-only 指**对齐方式**，不是 CTC-only ASR。固定输入和给定文本，分别记录 alignment success、未对齐 pieces、首尾误差、跨 target 归属、CPU 成本和端到端额外延迟。

### 18.5 词表、文本 offset 与错误处理

decoder 词表为 16,384；对齐词表为 14,965，包含规范化映射与 blank，不能直接用 decoder token ID 索引 CTC 类别。建立并版本化原始文本→对齐规范化文本→token piece→原文 offset 的映射，保留 NFKC、大小写、标点等处理的对应关系。对齐内部规范化不得悄悄替代项目 CER 的评分规范化。[C03] [C04]

官方返回的 `unaligned_words` / `alignment_error` 要进入结构化诊断；MLX 当前对齐异常可能以 `ValueError` 抛出，需要区分“已有文本但对齐失败”与“ASR 整次失败”。第三方均匀分配时间的降级不能登记为 `aligned`，不能用于关键 ownership。原文与失败原因保留，按用途决定拒绝 timed delivery 或只作离线文本评估。[C01] [C06] [F06]

### 18.6 与本项目 sample clock 的转换

为每个实现声明：输入波形在会话中的 `input_start`、实际人工左 pad、时间返回相对该次调用还是相对内部子块、chunk offset 是否已经计入。通用映射形式为：

\[
s_{session}=input\_start+\operatorname{round}(t\cdot16000)-actual\_left\_pad\_samples
\]

若上游返回已含 chunk offset 的录音相对秒数，不能再加一次；MLX 此快照的长音频合并结果需要据此核验。未加人工 pad 时不减 500 ms。NeMo 的 `frame×1280−pad+start` 只适用于其 emission frame，不可原样用于 Cohere。[P32] [C05] [C06]

adapter 在真实音频坐标内验证端点、顺序、范围和 target/captured 关系；明显越界应失败或保留异常，不能通过粗暴 clip 伪造有效时间戳。零宽标点、词内 pieces、相邻重复短应答分别测试；不要按字符数平均分摊时间。

当前 `TokenSpan.time_kind` 只支持 `emission_approx / aligned / unknown`。先使用合法枚举并增加版本化 provenance：`method=ctc80` 或 `ctc_boundary10`、网格、对齐文本 hash、来源、置信/失败信息。未经 schema 变更，不新增一个随意的枚举字符串。[P31]

### 18.7 归属政策与延迟不能偷偷一起改变

现有离线 `owned_tokens()` 使用 start_sample 归属；生产 speech.cpp fallback 的去重使用 midpoint；ANE 主路径使用 emission frame。三者不是同一政策。首个 Cohere timed arm 明确选定一种，并将 start / midpoint 政策比较另列为 `ownership_policy` 消融；不能把换归属的收益全部算作模型更准。[P05] [P32]

只接受 `input_start ≤ target_start < target_end ≤ input_end ≤ captured_end` 的真实已捕获音频。需要右侧语音完善边界时，它是新增等待成本，不能在离线回放偷偷取未来音频后宣称实时无延迟。没有可靠 alignment 时，允许 whole-target 文本初筛，禁止对含左侧上下文的全文用字符串相似度截掉“旧台词”。

### 18.8 优先落地方式

先制作离线诊断报告：同一句原音频、NeMo emission、Cohere CTC、boundary 和人工真值并列，查清漏字/重复是识别错误还是归属错误。至少同时报告按 token 和按语义边界的分组误差，尤其关注短应答与句边。只有边界质量和净成本同时成立，再讨论替换在线去重，不能仅因网格更细就上线。

---

## 19. C04：非语音鲁棒性、弱语音与文本风格

### 19.1 非语音表现值得验证，但不能取消 VAD

官方在 HushBench 的 659 条非语音音频上，Auto language 条件下报告 2.0 / Nano 的“产生任何输出”比例为 0.00% / 0.61%；Given English 则为 0.46% / 0.76%。这是有限基准与特定语言设置下的上游结果；本项目固定 `ja` 不能直接继承 Auto 指标，更不能由此取消 VAD。[C01] [C02] [C03]

本项目的价值是可能减少 BGM 后突然生成台词、噪声触发 MT、重复旧字幕等问题。相应风险是模型更倾向输出空，从而漏掉轻声、哭腔、单字短应答和音乐中的真实对白。两个方向必须同时计量。

### 19.2 本地数据与指标

| 分组 | 必须包含 | 报告指标 |
| --- | --- | --- |
| 纯非语音 | 静音、片头/片尾、纯 BGM、门声/环境声 | 非空输出率、插入字符/分钟、虚假 cue、无用 MT 请求 |
| 弱语音 | 小声、耳语、远处对白、哭腔、低声日语短答 | 漏句率、删除错误、关键事实、首次 useful 覆盖 |
| 混合 | BGM + 正常/弱对白、重叠说话 | CER、漏/插入、误归属与迟到 |
| 重复口语 | うん、え、否定重复、犹豫、自我修正 | 是否错误删除有语用意义的内容 |

有语音组和 N=0 非语音组分开评分；固定各自分母、持续时长和阈值。VAD、音量处理、段长和后处理先保持不变，避免多项策略一起降低输出率。不能用所有 empty 都算“成功抑制幻觉”的计法。

### 19.3 verbatim 与 clean 的选择

首轮 `verbatim` 保留口语内容，最利于对齐、可审计 CER 和忠实翻译。clean 可能删除填充、重复等表达，应作为单独风格实验，检查否定重复、犹豫、情绪和句意是否被改变；不能用 clean 文本与 verbatim 参考直接比较后宣称模型识别更差或更好。[C01] [C02]

两个模式都是上游定义的有限控制项，不是自由提示词接口。官方模型不支持任意上下文 prompt / custom vocabulary 的承诺；不要把历史台词或日语术语列表拼进未定义的 decoder prompt。项目术语增强仍可在独立、已验证的 MT/后处理策略中研究，并与 ASR 原文保留分离。[C01] [C02]

### 19.4 完成条件

提供 false speech 与 missed speech 双向结果、真实 cue/MT 浪费变化，以及 style 模式对关键语义的影响。若只改善纯噪声，却显著漏掉弱对白，不能晋级为默认 ASR；可以在明确、独立验证的适用场景中保留研究结果。

---

## 20. C05：先复用现有 Core ML 制品，再决定是否自行导出

### 20.1 当前已有两种不同契约的候选

截至本次核查，不能再把“Cohere 2.0 没有 Core ML，只能从零移植”作为投入前提。两组第三方制品都已公开，所需工作是验证与适配；它们不是 Cohere 官方端侧性能保证，也不能交叉混用。[F01] [F02] [F03] [F04] [F05]

| 维度 | FluidInference + FluidAudio | FluidVoice-Labs + Pipit 参考代码 |
| --- | --- | --- |
| 已核模型 | 2.0 Nano、2.0 2B | 2.0 Nano 8-bit |
| encoder | 单个固定形状模型 | 四段 encoder |
| 输入布局 | `[1,128,3500]`，mel-major | `[1,T,128]`，time-major |
| 有效长度 | `feature_length`，3500 mel bucket | `feature_mask`，501/1501/3501 mel bucket |
| encoder 输出长度 | 438；有效帧另由长度计算 | 63/188/438，按 5/15/35 s 桶 |
| decoder self cache | 256 slots | 352 slots |
| decoder cross 长度 | 固定 438 | 固定 438；短桶 CrossKV 需填充与 mask |
| timing heads | 此版本没有导出 | 中间 hidden + FP32 timing heads 已导出 |
| 公开运行时 | FluidAudio 已合入相应模型选项 | Pipit 有对应实现，但有语言/取消/假时间戳降级问题 |
| 制品最低系统 | macOS 14 / iOS 17 | 元数据标 macOS 15 / iOS 18 |
| 适合的首轮用途 | whole-target 文本质量与实际成本 | 短桶、文本及真实时间戳头实验 |

OS 是制品元数据门槛；运行时 SDK/依赖可能另有要求，现场同时核对。两条路线使用不同帧数、布局、mask、cache 和量化形式，不做“取 A 的前端 + B 的 encoder + A 的 decoder”组合。每个完整 bundle 单独登记和验证。

### 20.2 路线 A：FluidInference 的文本后端

Nano q8 encoder 卡片约 345 MB，FP16 decoder 约 160 MB；另有 FP16 encoder 约 685 MB。这些是作者给出的制品大小，不是项目进程 RSS、系统统一内存峰值或运行中成本。q8 指权重策略，不能写成所有算子都做 INT8 运算。[F01]

FluidAudio 已支持 `.transcribe2Nano` / `.transcribe2`，encoder 与 decoder 的 compute units 可分别设置，默认允许 CPU + Neural Engine。运行时支持不是实际算子落点证明；也不能把源码中旧版 Cohere 的内存注释套用到 Nano。[F03] [F08]

先用 whole-target 文本比较，明确 `timestamp_capability=none`。作者的 Nano FP16 与 q8 参考对照各为 26/28 完全相同，且分歧样本不同；这是少量多语样本的上游 parity，不是无损转换结论或完整日剧质量测试。2B 的作者结果、M5 Pro 延迟也不能替代 Nano 或 M1 Pro 的测量。[F01] [F02]

固定 35 s 形状不要求等待 35 s 音频，短片可填充输入；但 `feature_length` 能正确屏蔽无效帧，不代表算子自动免算填充部分。测 0.5/1/2.8 s 和本项目实际分布，记录有效帧与 bucket 帧。若短输入仍付出过高固定成本，先看路线 B 的现成短桶，不立即维护另一套自制导出。

256 cache slots 同时约束 prompt 与生成。按实际 token 写入顺序校验容量、最后合法 position 和 EOS；不能把官方 `max_position_embeddings=4096` 当成这个编译制品的容量。预算耗尽必须返回 `length_limit`，而不是伪完整文本。[C04] [F01]

### 20.3 路线 B：FluidVoice 的短桶与对齐头

该制品包含 Encoder1—4、CrossKV、DecoderStep、TimingHeads 和 CTC 词表。元数据确认 Encoder2 输出 timestamp hidden，Encoder4 输出 boundary hidden；TimingHeads 读取两路中间值、原 mel 与 mask，输出 CTC/boundary logits。因此它的时间戳能力有制品证据，不能与路线 A 的“未导出 heads”混为一谈。[F04] [F05] [F07]

现成 5/15/35 s 桶可以减少部分 encoder 与 CrossKV 成本；5 s 桶同样不要求等待满 5 s。decoder 的 cross slots 仍为 438，self cache 为 352，短桶不是整条链路按比例缩小。分别测四段 encoder、一次 CrossKV、decoder 每步、缓存更新/填充、TimingHeads、CPU 对齐与同步。[F05] [F07]

作者报告的时间戳“99.7% 在 40 ms 内”是相对原模型输出的一致性，不是与人工真值的 40 ms 准确率。其量化方案与路线 A 的每通道 INT8 不同；公开 parity、日语样本与长音频试验仍只代表作者测试范围。[F04]

该卡片明确指出 CPU-only 执行 8-bit encoder 可能产生错误文本。不能将 `.cpuOnly` 作为安全自动回退；实际设备路径不满足已验证合同就明确拒绝该候选，并按项目既有策略回到经验证的 NeMo bundle。是否发生设备分配变化和数值漂移需要现场验证，不能只看 requested compute units。[F04]

这里针对的是整套制品与执行配置的有效性，不要求每个算子都只能在 ANE。CPU + Neural Engine 的合法图分区可能包含 CPU 算子；不能仅因观察到 CPU 工作就误判为非法回退。若运行时无法可靠观测实际落点，保留这项证据缺失，使用受验证的配置和输出 parity；不要编造逐请求设备识别能力或“100% ANE”指标。

### 20.4 重用 Pipit 代码前必须修正的行为

Pipit 的固定源码提供了对应 Features / Contract / Tokenizer / Aligner / Engine，可选择性借用其制品连接方式。但至少要处理以下事项：[F06]

1. 将硬编码 `language="auto"` 改为经过验证的模型参数，第一轮明确 `ja`。
2. 在真实 decoder 循环区分自然 EOS、cache/输出预算耗尽、异常和主动取消；不能只返回 token 数组。
3. 将窗口间取消扩展为可审计的段间/解码步检查，记录不能打断的 Core ML 调用时间；不承诺内核抢占。
4. 去掉或明确标为 `unknown` 的 `evenlySpaced` 对齐降级。对齐失败不能平均分配时间后充当真实 timestamp，也不能用于 overlap 去重。
5. 将 loop guard 的切半重试登记为独立、有限重试策略，记录额外 encoder 调用、总 work budget 和尾延迟。默认首筛关闭隐式重试，避免把重试算法与模型变化混在一起。
6. 按本项目 request/session/epoch/generation 校验提交，模型状态与 cache 不跨未授权请求复用。

复用的是相关模块及其方法，不是引入整个桌面应用。先形成独立、可测的 adapter；任何 Swift worker / C bridge 都要声明协议版本、制品身份、单并发和真实终止语义。

### 20.5 接入本项目的最小工程形态

离线首轮可使用常驻 Swift worker 或小型原生库，通过版本化请求协议接收 PCM、span、options，返回结构化结果和计时；IPC 编解码与拷贝进入总成本。不要每个 2.8 s 请求新启进程和重载模型，也不要一开始把第三方框架侵入现有 `nemo_ane.mm`。

若后续进入生产，沿现有 ASR adapter / factory 增加明确 Cohere backend，保持前端/模型/decoder/timing 一体化身份；Core ML worker 的模型句柄与 mutable buffers 独占。watchdog 超时后仍在运行的 prediction，必须等其安全结束才回收共享内存，或采用完整受控的进程生命周期方案，不能只丢 Future 就复用缓冲区。[P03] [P05]

first screen 只保留一个最有希望的转换 bundle 进入后续测试，避免两套 Swift runtime、两套 frontend 和两个量化格式长期并行维护。

### 20.6 只有测出缺口才自行导出

可能值得自行补的缺口包括：现有桶太大、需要一种不同长度的 bucket、缺少所需中间输出、缓存复制占比过高、运行时无法提供必要状态。先说明缺口及其净成本，再做导出。

导出合同必须同时覆盖 frontend、encoder 输出长度、两组中间 hidden、decoder cross mask/cache、位置编码、dtype 与 tokenizer；不能只改 3500 为更小形状后假定 decoder 仍匹配。若已有 5 s 桶满足 2.8 s + 实际 padding 的请求，就先测它，不为了数字整齐另外导出 2.8 s 桶。

作者在 FP16 转换中处理过 RMSNorm 中间值溢出：先平方可能超出 FP16 范围，输入缩放和更稳定的归一化表达可以避免这一类问题。若自行修改，保持数学定义和 epsilon 的缩放：对于正数 `s`，令 `x'=x/s`，则应计算 `x'/sqrt(mean(x'^2)+epsilon/s^2)`；还需处理零输入、极小 `s`、dtype 和下溢。不能只将输入缩小而原样保留 epsilon 后宣称严格等价。[F01] [F02]

本次没有复现上游导出脚本；模型卡对稳定化的描述是实现参考，不是该转换在所有设备的正确性证明。每次重导出重新跑同模型逐层 parity、自然 EOS、头部输出、实际设备和完整本地质量。

### 20.7 本项目的借鉴重点

最有价值的是**静态桶、encoder 分段中间输出、CrossKV 一次计算、外部有限 cache、RMSNorm 数值防护和模型/运行时成套契约**。这些方法与项目既有 ANE 经验相接，但 NeMo 的 encoder 制品、80 mel 前端和 RNN-T predictor 不能直接复用。所有外部速度数字只作为可行性线索，本方案不将其写入 M1 Pro 的硬性目标。

---

## 21. C06：根据实测选择 Transformer decoder 的位置与缓存

### 21.1 Cohere 与当前 decoder 的计算结构不同

Nano decoder 是 4 层、hidden 1024、8 个 query heads / 4 个 KV heads 的 GQA Transformer；2B 是 8 层。当前 NeMo 是两层 hidden 640 的 LSTM RNN-T predictor + joint，两者的状态和依赖不同。[C04] [C08] [P03]

TSTT 的首层 token gate 缓存与同 frontier RNNT joint GEMM 继续服务 E01/E02，不能直接搬到 Cohere。可共同使用的是分阶段 profiling、只读权重/可变状态隔离、预分配、有限缓存、单变量量化和失败可追踪。

### 21.2 先比较现成部署，再考虑 CPU 重写

| 方案 | 可复用基础 | 主要待测成本 / 风险 |
| --- | --- | --- |
| 全 MLX | 已有 2.0/Nano 实现 | 与 Qwen GPU 争用、长 encoder 不可抢占、头物化/同步 |
| Core ML encoder + Core ML decoder | 已有两套转换候选 | 实际 ANE/CPU 落点、每 token 调用与 cache/跨设备成本 |
| Core ML encoder + MLX decoder | 需要独立验证 bridge | encoder 输出拷贝/布局转换、GPU owner、模型驻留 |
| Core ML encoder + 自研 CPU decoder | 暂无本项目实现 | 权重流量、batch=1 GEMM/GEMV、KV、线程竞争与维护成本 |

CPU/Accelerate 路径只在已测瓶颈和资源收益支持时立项，不能因 GPU 负责 MT 就推导 CPU decoder 必然最佳。调用 Accelerate 不保证实际走 AMX；较低 GPU 利用率也不是值得增大 CPU 工作量的理由。2B 初期保留为离线参考，除非目标机器证明其质量收益和共存资源均值得。

### 21.3 缓存的合法复用范围

对同一冻结 encoder 输出，cross-attention K/V 可以在该次文本生成中预计算并复用；self-attention KV 按该次 decoder token 前缀递增。缓存 key 至少绑定模型/权重/实现、真实 input PCM hash/span、mask/有效帧、语言/风格、prefix 与 request generation。

音频追加会改变非因果 encoder 输出，不能把上次 cross KV 当新音频的正确结果。seek、重连、换视频、模型变化、pad 变化或 EOS/错误结束后，清理/失效相应状态；只能按被证明的同输入条件复用。一般分段、静态 bucket 和 self KV 都不构成原生声学流式能力。

mutable cache 由一次请求独占；只读模型可共享，不代表 decoder KV 可以被两个请求同时更新。容量和最后合法位置从实际制品读取，不能用另一家的 cache 大小或上游 config 上限替代。

### 21.4 值得测的局部优化

先测 prefill、单 token、cross KV、cache 复制、softmax/argmax、头部计算和 CPU 对齐。只有热点成立，再研究 buffer 重用、消除无谓格式转换、缓存写入位置化、一次性 CrossKV 或将必要中间特征交给 CPU 计算头。

技术报告讨论过减少传向 CPU 的大词表 logits、改传较小中间表示的服务优化；Apple 统一内存不等于没有同步和物化成本，但也不能照搬独立显卡上的传输缩减倍数。需实测 MLX/Core ML→CPU 的物化、带宽与额外 CPU 计算，按净成本选。[C03] [C06]

独立 forced alignment 理论上可能只计算到最深所需中间层；当前已核路径并未提供本项目可直接使用的截断执行合同。它属于对齐成本足够高之后的单独优化，不能在首轮预算里预先扣除后续 encoder 层。

### 21.5 完成条件

给出同一个 Nano bundle 在目标机器上至少一种可运行后端的完整成本账本；只有需要决策时才比较第二种部署。以 final MT 排队、真实 DOM、资源和模型质量共同选择，避免先造多套 backend 后再寻找用途。

---

## 22. C07：选择性复核先离线证明，再进入有界 shadow

### 22.1 何时值得保留两个 ASR

只有 C01 显示“现有 NeMo 错、Cohere 对”的可识别子集，且收益大于新增退化与资源成本时，双模型才可能有价值。首先离线重放，不改变生产选稿、MT 历史或字幕；输出净修复、正常句破坏、复核比例和延迟成本。

可研究的触发特征包括可验证的 native 质量诊断、边界异常、模型输出重复、真实低置信信号与预先登记的难例类别。它们必须在开发集建立并冻结，且在运行时可观测。不能用人工真值或另一模型已经识别正确作为触发条件；原生 RNNT score 与 Cohere logits 也不是天然可比较的置信概率。

### 22.2 三个阶段严格分开

| 阶段 | 输入与资源 | 是否影响实际交付 | 主要判据 |
| --- | --- | --- | --- |
| R0 离线互补重放 | 已保存 PCM，独占计算 | 否 | 净修复、关键事实保护、触发可预测性 |
| R1 在线 shadow | 有界、受调度的额外计算 | 文本不参与选稿；资源会产生干扰 | 与 shadow-off 比较 MT/DOM/掉帧和成本 |
| R2 截止前选择性采用 | 经 R1 验证的有限任务 | 仅合法、及时、同代结果可以采用 | 质量、固定分母交付、终态和回滚 |

shadow 只是“不采用候选文本”，不是“不影响主链资源”。R1 自身仍需准入与停止条件。低优先级任务不能在 GPU kernel 执行中被任意抢占。[P05]

### 22.3 首个在线版本的队列与 deadline 合同

拟议首版设置 `pending + in_flight ≤ 1`，不堆积复核队列；无法准入的请求记录 `review_not_admitted`，继续原有主链，不为跑满模型而追赶过期音频。若以后需要一个等待槽，作为新的队列策略独立验证。

准入前和真正 launch 前各检查一次：final MT/ASR 是否待处理、最近资源压力、GPU fallback 状态、当前 epoch/generation、剩余 deadline 和模型是否就绪。模型加载不能临时插到一个即将交付的句子关键路径。

review deadline 根据该目标单元允许的实际交付预算计算，预算至少覆盖：当前排队、最长不可抢占计算段、候选剩余识别/对齐、可能重做的 MT、网关与 DOM。预算用本机分布及不确定性估计，不能把各阶段 P95 直接相加当统计保证。deadline 到期时输出放弃与 compute 真正结束分别记账；已经发出的计算仍可能延误 MT。

MLX 复核仍在唯一 `mt_pool` owner 执行。若 final 任务到来，按已实现的协作检查尽快结束 reviewer；不能另建高优先级线程绕开 MLX 线程约束。Core ML reviewer 同样要验证其 CPU/ANE/内存干扰，不能因为不在 GPU 就免做 shadow-off/on 对照。[P05]

### 22.4 选择和提交规则

候选必须满足完整生成、同音频/目标、同 session/epoch/generation、合法 ownership、未过截止以及已验证选择规则。可以先将“保持 NeMo”作为默认，只有可解释且经过开发集验证的条件才选择 Cohere；不默认以更长、更流畅或更高未校准分数择优。

被采用的 source revision 才进入生产 Qwen history/KV。离线或 shadow 比较两个 ASR 的翻译时，使用隔离的历史与 KV 或独立离线重放；未采用候选不能污染未来几轮翻译。已合法 final 的 caption 不因迟到 reviewer 再改写，旧代输出只归档诊断。[P02] [P05]

如果采用候选会触发重新 MT，该额外耗时、已产生 draft 的撤回和可读性变化都进入真实交付评估；不能只看最终中文正确却忽略用户先读到的错误字幕。

### 22.5 容量和收益报告

至少报告 eligible、triggered、admitted、started、naturally_completed、timely、adopted、helpful、harmful 的各级分母；附 over-budget、late、cancelled、alignment_failed 和空结果。主产品指标仍对全部冻结 eligible units 计分，不能只算“及时复核成功”的子集。

做同片 shadow-off/on ABBA，观察 ASR/MT queue、MT TTFT/完成、first useful/final DOM P95、丢帧、常驻内存、热状态和长跑。只有收益覆盖干扰且满足门禁，再进入 R2；若 R1 已造成尾部恶化，保留 R0 离线用途，不强行上线双模型。

---

## 23. C08：把实验结果收敛成一种可维护的系统路线

### 23.1 不预设“换模型”是唯一成功结果

| 实验结果 | 采用路线 | 后续工作 |
| --- | --- | --- |
| NeMo 计算优化有净收益，Cohere 质量不占优 | 保留 NeMo，选择已通过 E 臂 | 完成性能维护版本门禁 |
| Cohere 质量改善，单模型实时/资源也达标 | 独立 Cohere ASR 候选 | 完整 runtime 与 DOM 验收后再替换 |
| Cohere 只对部分难例更好，有限复核也达标 | NeMo 主链 + 选择性复核 | 冻结触发、预算、选择规则与回滚 |
| 时间戳/对齐有帮助，实时成本不合算 | 离线诊断或数据标注辅助 | 用于边界分析、参考构建与回归样本 |
| ASR 改善但中文无改善 | 保持 ASR/MT 分层诊断 | 用 oracle 日文轨道定位 MT 问题 |
| 优势不稳定、干扰或维护成本高 | 停止对应模型支线 | 保留可复现负结果和基线 |

### 23.2 组合实验的边界

E01/E02 的组合先在同 NeMo 上验证；Cohere 一旦替换 RNNT，这两项不再位于它的 decoder 路径，不能把二者节省百分比叠加给新模型。NeMo 作为主链、Cohere 仅复核时，E 优化可能释放 CPU/排队预算，但需要对最终组合重新测。

依次锁定模型、runtime/精度、窗口/pad、时间戳/ownership、风格、复核触发和 MT 策略。最终只选一个完整 bundle 进入 holdout/soak。任何组合改变候选身份，不能借用单项通过结果直接发布。

### 23.3 本方案不承诺的数值

不设“CER 从约 37% 必降至 25%/30%”“Nano ASR P50 必低于 80 ms”“100% ANE 覆盖”或“10 ms 时间戳误差”作为已证实事实。不同历史 cohort 的 CER 不能充当统一起点；模型规模、公开榜单和外部机器结果也不能推出这些目标。

可以事前登记探索假设，但其依据、目标数据、硬件与失败条件必须写清。正式质量/实时性升级遵循第 26 节的完整 gate；任何没有真实 DOM 与 fixed-denominator 证据的结果，仅能报告其局部范围。

---

## 24. 实验接入：配置、runner、manifest 与输出

### 24.1 现有入口的真实能力

| 入口 | 当前实际行为 | 本方案如何使用 |
| --- | --- | --- |
| `p0.stage8_eval.preflight` | 有 CLI，可验证 manifest | 验证已填真实制品身份的 manifest；生成器输出仍需复核 |
| `p0.stage8_eval.bench_asr` 的 CLI | 校验 arm/out 后返回；不执行 ASR | **不得以退出码 0 宣称跑完基准** |
| `bench_asr.run_asr_units()` | 逐 unit 调用 adapter、收集并返回结果和 CER | 新 runner 负责持久化并补足 diagnostics/交付口径 |
| `NeMoAneASRAdapter` | 直接调用 native C ABI，构造时预热 1 s 静音 | 适合隔离 native；不是完整生产 fallback/cancel 验证 |
| `aggregate_runs()` | 已有聚合函数，无当前 CLI；拒绝重复 baseline_role | 新 wrapper 导入调用；ABBA 逐对聚合 |
| `evaluate_gates()` | 已有验收函数，无当前 CLI | 保持既有门禁，另加明确的等价性能评估范围 |
| `score.summarize_run()` | 可汇总带 unit_id/延迟字段的 canonical events | 不会自动完成原始 DOM 与语义单元映射 |
| `run_chrome.mjs` | 真实 Chrome harness，支持 manifest 和环境覆盖 | 使用新输出目录、显式路径；补齐观测后用于晋级 |

这些结论来自当前代码，而不是旧交接文档中的拟议命令。[P09] [P10] [P17] [P18] [P19] [P20] [P22]

### 24.2 建议新增窄工具，共用评分与数据合同

以下路径是**待新增设计**，不是已经存在的命令：

- `p0/stage8_eval/run_tstt_native.py`：校验输入、加载指定制品、运行单个 arm、保存原始结果。
- `p0/stage8_eval/tstt_native_eval.py`：比较 parity、成本、固定分母和实验范围，生成带 scope 的结论。
- `p0/stage8_eval/run_cohere_screen.py`：通过统一 adapter 运行官方/MLX/Core ML 单个候选臂，保存完整状态、原文与时间戳来源。
- `p0/stage8_eval/cohere_eval.py`：同模型 parity、错误转移、alignment 与 shadow 证据；共用 CER、固定分母和 gate 模块，不另写一份有不同分母的评分器。

避免另建一套通用评测平台。复用现有模型适配器、hash、score 和事件类型，但对现存缺口显式补足。

运行模式：

| 模式 | 输入 | 真正执行 | 不允许声称 |
| --- | --- | --- | --- |
| `decoder_replay` | 固定 enc_proj 与参考 trace | native decoder | encoder 或 E2E 已提速 |
| `asr_replay` | 同 PCM、unit/span、pad | frontend + encoder + decoder | 真实 Chrome/MT 共存已通过 |
| `chrome_finalize` | 实际 Chrome 原始事件、units、judgments、anchors | 补全对齐、聚合和门禁 | 在无 DOM/人工语义证据时自动推断“正确可用” |

runner 必须拒绝：缺制品、占位符、hash 不符、未知选项、要求的 native 功能未生效、已有输出目录、零实际推理而请求 PASS。测量 scope 和请求身份一并保存。

### 24.3 实验开关必须真正生效

新增选项从 `config.py` 的严格字段定义，经生产 bridge 和评测 adapter，传入 native，再由 `effective_config` 回读。当前 adapter options 只处理 `decoding/pad_ms/committed_until`；把新键放进字典并不能让 kernel 自动启用。[P11] [P18]

下列 JSON 是**拟议的独立选项 sidecar 示例**，需要实现 validator/传参后才可运行，不是可以直接粘进当前 TOML 的配置：

```json
{
  "schema_version": "tstt-native-options-v1",
  "gate_mode": "off",
  "gate_capacity_rows": 0,
  "gate_policy": "first_n_no_evict",
  "beam_joint_backend": "baseline_f32_sgemv",
  "beam_joint_batch_cap": 1,
  "greedy_joint_backend": "baseline_f32_sgemv",
  "greedy_joint_batch_cap": 1,
  "workspace_mode": "baseline",
  "frontend_mode": "baseline",
  "diagnostics_mode": "aggregate"
}
```

每个字段的合法枚举、组合约束和回退行为都要定义。例如 `beam_joint_batch_cap=4` 不能隐式改 beam 宽度；`gate_mode=off` 时容量应为 0；INT8 实验若实际回到 F32，要标 `backend_fallback` 并阻止将该次结果归为 INT8 成功。

source/sidecar、requested config、effective config 的 hash 都进入实验身份。优先复用现有合法扩展点：Manifest 的 `arm.parameters` 是 object，当前 `experiment_key()` 已编码整个 parameters。可将 `native_options` 的版本化内容/sidecar digest 和已验证 effective options 写入其中，并由新增窄 validator 严格检查枚举、未知键及组合；无需仅为这项元数据重写整个 schema。[P21] [P30]

若以后改用新的顶层字段，必须同步版本化 schema 和 key 计算，不能假设任意 JSON 键会自动进入 hash。effective options 在正式计时前通过库握手确定；若运行中发生 backend fallback，作为逐请求状态记录，不能悄悄改写已冻结候选身份。

### 24.4 最小调用骨架

以下展示当前可复用函数关系；省略的是**必须新增的** options 透传、raw token/diagnostics、身份验证和文件保存，不是一个已经可完成本实验的脚本：

```python
adapter = NeMoAneASRAdapter(
    ane_dir, gguf_path, decoding="hybrid", pad_ms=500
)
try:
    result = run_asr_units(
        adapter,
        pcm,
        fixed_units,
        left_context_s=0,
        right_collar_ms=0,
        options={"decoding": "hybrid", "pad_ms": 500},
        session_id=run_id,
    )
finally:
    adapter.close()
```

生产代码不可反向 import `p0`。共用的请求类型和配置放在 `subtitle_service` 下，评测代码单向导入。[P15]

### 24.5 冷启动、预热与调用次数

当前 adapter 构造会执行 1 s 静音预热，native `nemo_ane_create` 本身还会预热 S 桶。要测 cold-first，必须把 create 内首推/编译和 adapter 预热都记录；仅跳过 Python 的静音请求仍不是完全未预热。需要拆开 load 与首个 prediction 时，在隔离测量入口中增加显式的预热控制，保持生产默认行为。构造后的第一条数据不能标为冷推理。[P03] [P18]

至少分开：模型/库加载、Core ML 首次编译或冷页、gate/INT8 初始化、预热、不同真实请求的 warm 推理、重复请求 cache-hit。记录预热次数和所用 PCM，不能把 warmup 造成的缓存优势藏掉。

计数至少包括：expected request、attempted request、native transcribe call、encoder eval、decoder invocation、warmup call、success/error/cancelled。hybrid 一次请求可能调用 greedy 和 beam 两次，计数必须按定义分层。对于需要推理的冻结输入，零调用不能 PASS；异常提前返回的请求仍保留结果行。

### 24.6 每次运行的最小产物

| 文件 | 必需内容 |
| --- | --- |
| `manifest.json` | repo/patch、真实 profile、dylib、模型和每个桶、observer/scorer/thresholds、媒体/PCM/units hash |
| `native_options.json` / `cohere_options.json` | 本 arm 的完整实验选项；不适用的后端明确 N/A |
| `effective_config.json` | 实际库能力、ABI、启用选项、形状、backend 与回退 |
| `environment.json` | M1 Pro/内存、OS、编译器、Python/MLX/CoreML 相关版本、初始负载、预热策略 |
| `rows.jsonl` | 每个固定 unit/request 的输入 span、状态、raw/selected 文本、tokens/frames、计时与缺失原因 |
| `native_events.jsonl` / `runtime_events.jsonl` | 请求级阶段计时、调用计数与取消/错误；按后端选用，不混 session |
| `capabilities.json` | 实际模型/运行时支持的语言、模式、头、cache、stop reason、取消点和不支持能力 |
| `alignment.jsonl` | 对齐文本 hash、原文 offset、坐标原点、网格、错误与人工边界；未请求时明确 N/A |
| `error_transitions.jsonl` | 同 PCM 的正确/错误转移、关键事实、reviewer 触发与采用证据 |
| `parity.json` | 对齐层、数值误差、首次分叉、输出一致性，未测项为 null |
| `summary.json` | 按模式、bucket、draft/final、hybrid 子集、cold/warm 分组的成本与固定分母指标 |
| `failures.jsonl` | 全部失败与异常；即使为空也有明确生成记录 |
| `checksums.json` | 运行输入和产物的校验清单 |
| `decision.json` | scope、四态 status、reason_codes、证据路径、是否允许进入下一步 |

文件名是本方案建议，最终可沿用项目命名习惯，但必需内容不能省略。原始音频、台词与模型本体按现有数据管理保留在本地；仓库提交可用 hash、摘要和不含大模型的复现脚本。

---

### 24.7 Cohere 参数与工件必须进入同一身份闭环

当前 `AsrConfig.type` 的严格枚举没有 Cohere，model registry 也没有相应条目。首轮由离线 adapter 接入；生产阶段才增加受验证的 backend 枚举、factory、能力和实验 profile，不能只往 TOML 写一个模型名。[P11] [P18] [P33]

拟议的 `cohere-options-v1` 至少包含以下参数，放独立 sidecar 并将 digest/effective config 记入 `arm.parameters`：

| 参数组 | 必填内容 |
| --- | --- |
| 模型/运行时 | 官方 model revision、转换发布方/revision、runtime commit/patch、实际各文件 hash |
| 推理 | language、transcript_mode、真实 decoding、per-window/output budget、EOS ID、cache capacity |
| 音频 | frontend/version、原始 PCM/span、actual padding、bucket、有效帧、chunk/retry 策略 |
| 时间戳 | none/ctc80/ctc_boundary10、alignment 文本来源、坐标 origin、offset 映射、ownership policy |
| 数值与设备 | 各模块 precision/quantization、requested/effective compute units、fallback 状态 |
| 资源 | GPU owner/队列策略、pending/inflight cap、取消点、deadline/work budget |
| 测量 | warmup、同步策略、输出 scope、observer/scorer/thresholds 身份 |

固定 snapshot 路径先解析并验 hash 再加载，不能在测量时让通用 loader 拉取浮动 `main` 或最新量化版本。若 runtime 缺必需 stop reason / alignment provenance，能力应 BLOCKED；字段存在但实际未消费也不算实现。

### 24.8 统一错误与计时，避免新模型的假绿

扩展当前 `run_asr_units()` 的失败判断，不再只识别 `ane_error_*`；将 C00 结构化状态贯穿 adapter、rows、聚合与门禁。缺 timing 返回 `None + reason`，阻断该速度结论；空文本按固定参考计删除或合法无交付，不以 `ok=true` 免计。

原始文本、有效完成文本、归属后文本和真实交付四层结果都保留。对齐异常不抹去原始 ASR，但 timed ownership 不可借机退回整段；未成功完成的请求不能只出现在 failures 文件而从主 rows 消失。记录 encoder/head/decoder/重试真实调用数，避免更少执行或省略头计算冒充同能力提速。[P17] [P31]

---

## 25. 实验设计与测量口径

### 25.1 三条基线明确分开

| 身份 | 本轮定义 | 比较作用 |
| --- | --- | --- |
| B-deployed | 目标机器实际部署的完整兼容 bundle，现场读取 hash | 发布和回滚对照 |
| B-corrected | 完成必要正确性修复后、模型/搜索固定的计算对照 | 单变量优化归因 |
| C-candidate | 某个唯一 options/代码/制品组合 | 候选整体效果 |

`bc6fbe7` 是本文静态基线，不自动等同任一台机器的 B-deployed。若 Batch 4B parity 又修正了前端或 decoder，先形成新的 B-corrected，重新运行两侧，再评估 TSTT 技术收益，不能把正确性修复与计算优化混算。[P15]

### 25.2 数据分层

| 数据集 | 组成 | 用途与限制 |
| --- | --- | --- |
| D-parity | 20 难例 + 10 正确对照，增加边界合成输入 | 算子和路径调试，不证明泛化 |
| D-dev | 已使用的 EP01、现有固定 unit/scene | 参数筛选；允许反复试，但不称留出集 |
| D-regression | 正确短句、否定/授受/被动、数字/专名、BGM、重叠与交互 | 零新关键退化保护 |
| D-holdout | 事前封存、至少 1 个未调参节目/集、10 个连续场景、15 min | 最终冻结候选一次比较；少场景结论仍有统计限制 |
| D-soak | 完整约 45 min + 10 min pause/seek/resume/换视频交互 | 长时间资源、顺序与字幕生命周期；不替代 holdout |

这些留出/长跑要求来自现有测量合同；缺数据标 BLOCKED，不用 EP01 后半段冒充未见数据。若根据 holdout 输出继续调参，该集合变为开发数据，重新声明独立验证需另封存数据。[P15] [P16]

### 25.3 单因素实验矩阵

| Arm | 相对 B-corrected 唯一变化 | 首轮条件 | 通过后才做 |
| --- | --- | --- | --- |
| A0 | 无 | 同一观测器、重复性 | 后续全部对照 |
| A1a | E01 lazy F32，64 行 | 同 SGEMV、first-N | 256 行或全量表 |
| A1b | E01 lazy F32，256 行 | A1a 正确且值得继续 | 按命中率选一个候选 |
| A1c | E01 全量 F32 | 明确 ready/RSS 预算 | 可选持久化设计；不先做表量化 |
| A2 | E02 beam joint F32 GEMM | 搜索宽度/规则不变 | 与最佳 A1 组合 |
| A3 | E03 greedy B=2/4 | predictor 变化立即作废 | B=8，仅在前者有效时 |
| A4 | E04 一个子步骤 | 已证明分配/复制热点 | 下一个 workspace 子步骤 |
| A5 | E05 output joint INT8 | 原 LSTM/分数精度不变 | 通过后再扩大矩阵范围 |
| A6 | E06-A 职责拆分 | 无跨请求缓存 | A6b 同 start/pad 缓存 |
| A6b | E06-B append-only | 实际重复计算足够 | 跨 pad/overlap，条件触发 |
| N-COMB1 | 已分别通过的 A1+A2 | 两项各自有证据 | 对组合重新测，不能相加百分比 |

最多保留少量有证据的候选进入在线阶段。E02 的 batch=1 是 joint 行批大小基线；beam 仍为实际冻结的宽度。A5 的输出变化会改变 hybrid 触发频率，必须报告，不能只比较触发 beam 的幸存交集。

### 25.4 配对、预热和统计

- 对同 PCM、同 span、同配置进行 A-B-B-A，至少 3 轮短测；每轮重建 session，候选按顺序跑，避免同时争用 GPU/ANE。
- 冷初始化单列；warm-distinct-request 与同句 cache-hit 分开。持续工作区是否保留是实验条件，不可在 A/B 间偷偷不同。
- 当前 `aggregate_runs()` 不接受重复 `baseline_role`。ABBA 的每个 A/B 对分别聚合，再按 scene/round 计算配对差值；不能把四个角色重复的 run 一次传入后删掉报错。[P09]
- 以场景为主要统计单位，保留运行轮次；同一句重复 100 次不是 100 个独立语义场景。沿用固定 seed 的 scene bootstrap，报告 95% CI 和原始分布。
- 对小样本、噪声大、背景负载变化或相同 baseline 自身波动较大的结果，标 INCONCLUSIVE。缺测和未完成不能当零。

### 25.5 正确性指标

ASR 主指标使用当前 `cer_v2=(S+D+I)/N`，固定参考、规范化版本和 N；保留长音符号、否定、数字。额外报告 raw ASR、selected ASR、去重后 ASR 和上屏源文的分层结果。空输出要体现删除错误，重复历史要体现插入；N=0 的纯静音集单独报幻觉/插入，不随意除零或并入有语义分母。[P16] [P22]

量化和数值变化候选另看短应答、主体/受体、否定、数量、专名、语态、关键漏句及 BGM 幻觉。MT 保持同模型仍不等于最终中文必然相同，因为时序、源文和历史可能变化；最终候选仍做中文语义保护评估。

纯实现候选的 token/frame parity 不以 CER 相同代替。两条 transcript 可以 CER 相同而词错在不同位置；相同文本也可能因 frame 改变而破坏 overlap 去重。

### 25.6 延迟定义

| 指标 | 起止 | 用途 |
| --- | --- | --- |
| native decoder | decoder 开始→完成 | 定位局部收益 |
| ASR queue / compute | enqueue→start / start→真实完成 | 区分排队与推理 |
| `utterance_first_visible_dom` | 人工语音起点→首非空可见 DOM | 何时看到文字；不保证正确 |
| `utterance_first_useful_dom` | 人工语音起点→首条正确可理解中文 | 主要用户体验指标 |
| `unit_first_stable_dom` | 语义单元起点→正确且后续未实质撤回的内容 | 避免用更早错误草稿充提速 |
| `unit_end_to_final_dom` | 人工语义单元结束→合法最终 DOM | 主要定稿指标 |
| `segment_end_to_final_ws` | 系统切片结束→WS 发送 | 保留旧诊断，不能当语音起点首字幕 |
| MT TTFT / complete | MT start→首 token / 完整合法终态 | 检查 CPU 改动是否影响 GPU MT 调度 |

时间域遵循现有合同：server monotonic、browser performance、media sample 分开；以 anchor 估计 offset 和不确定性，不直接拿 Date.now 与 native 时钟相减。拟议跨域不确定性上限为 20 ms，超过时跨域发布延迟 INCONCLUSIVE。[P15] [P16]

### 25.7 固定分母与合法空

eligibility 在运行前冻结，预定播放范围内全部 eligible unit 都保留一行。需要字幕但 empty/rejected/timeout/error/未显示时，交付延迟记正无穷；JSON 使用 `null` 加显式状态表达。分位采用固定 N 的 nearest-rank，另附 success-only 数据但不用于门禁。[P15]

运行提前中断时，未观测单元保留 `missing_playback` 等原因，不能事后缩减分母或编造已测质量：缺运行资产为 BLOCKED，无法归因的外部中断为 INCONCLUSIVE，候选自身崩溃/资源耗尽为 FAIL。仅事前登记、两臂一致的 seek/交互 censor 可按现有合同处理；不完整运行不能通过发布验收。

区分三个容易混淆的情况：

1. 真正无语音的静音/BGM：正确空输出，按预注册 eligibility 处理，不要求出现字幕。
2. overlap 中所有 token 已归属旧 target：合法空，不能回退整段文本；是否还有应交付新 unit 由冻结 ownership 决定。
3. 存在应交付新台词却没有文本或上屏：计漏句和无穷交付时延，不能因返回很快改善 P95。

现有 `run_asr_units()` 的 attempt/ok 延迟属于诊断；无 error 也不保证有效交付。新 wrapper 要保留原诊断，同时增加固定分母的 delivered 指标。[P17]

### 25.8 units→DOM：生产晋级前的必需补链

当前 aggregate 对 units 记录了 hash/count，但没有完成 `availability/dom_latency` 的真实对齐。当前验收器对缺这些数据返回 BLOCKED，是正确行为。[P09] [P10]

补链应按以下顺序实现：

1. 冻结 `unit_id`、scene、人工语音起止、eligible 与 protected facts。
2. 从生产诊断关联 source request、caption/revision、现有 wire `(session_id, seq)`；内部 epoch 用于区分 seek，不擅自改变 v1 报文。
3. 记录真实 `dom_visible/update/remove` 和对应文本版本，而不是仅记录 WS 发送。
4. 用可验证时钟映射和音频/媒体位置关联 unit→一个或多个 cue；不要按输出序号和参考行号强行一一对应。
5. 判断 first useful/stable 需要可追溯的人类语义审阅；LCP、长度和事件计数只能作代理。
6. 对全部 unit 左连接结果，补齐未显示/错误/超时；生成 availability、固定分母分位和每条证据。
7. 用缺 DOM、缺 clock、重复 role、跨 session、全超时、N=0 的反例锁定门禁，缺证据不得绿灯。

既有 31 条发送/31 条渲染只能说明该批消息的记录关系，不能替代固定语义单元覆盖率。

---

### 25.9 Cohere 的独立实验臂与对照关系

工作包 C00—C08 是任务编号，以下 `C-*` 才是实验 arm；不要与原 NeMo 的组合臂 `N-COMB1` 混用。

| Arm 家族 | 变化 | 比较对象 / 适用 scope |
| --- | --- | --- |
| C-N-REF / C-F-REF | Nano / 2B 官方参考，ja + verbatim，whole-target | 同 PCM NeMo；跨模型质量首筛 |
| C-N-MLX / C-F-MLX | 同官方权重经 MLX 实现 | 对应 REF；同模型 runtime parity 和本机成本 |
| C-N-MLX-Q | 明确的 MLX 量化策略 | 同模型未量化 MLX；数值与质量变化 |
| C-N-FI-F16 / C-N-FI-Q8 | FluidInference 同模型不同 encoder 精度 | 各自参考与相互消融；文本能力、固定 35 s 成本 |
| C-N-FV-Q8 | FluidVoice 完整 bundle | 同模型官方参考；本身是量化+导出 bundle，不称单纯换 runtime |
| C-N-FV-T0/T80/T10 | 同一个已验证 FV bundle，分别不算头/CTC/CTC+boundary | 时间头成本与归属；不能换精度或顺手换 pad |
| C-ALIGN-REF / NEMO / SELF | 人工文本 / NeMo 文本 / Cohere 文本的强制对齐 | 同文本/音频的边界与失败；不是不同识别器 CER 竞赛 |
| C-PAD / C-WINDOW / C-OWN / C-STYLE | pad / 窗口 / ownership / clean | 每次仅改一维，回到已验证同模型基线 |
| C-REVIEW-OFF / SHADOW / ADOPT | 不复核 / 只占资源不采用 / 合法选择性采用 | 完整真实主链；净质量、非干扰与交付 |

该表是允许的实验谱系，不是首轮全跑清单。先 Nano 与 2B 小样本；只让一个有本地质量收益的端侧候选进入 Core ML 与线上阶段。支持 T80 的具体 runtime 入口也须真实实现；仅有 `word_timestamps=True` 同时算双头的 API 不能冒充独立 T80。

### 25.10 把新模型成本与系统成本一起报告

每种后端至少区分 model load、frontend、encoder、decoder prompt/prefill、decode steps、timing heads、CPU alignment、copy/sync、queue、重试和真实完成 wall。按输入秒数、有效/bucket 帧、输出 token 数和自然/非自然终止分组，按模型能力提供一致成本口径。

同模型转换比较应固定 prompt、token budget、语言、风格、输入和 alignment；跨模型交付比较固定真实 PCM、目标和 eligibility，允许模型自己正确的 tokenizer/frontend，但所有差异可追溯。任何外部 GPU throughput、单 encoder 毫秒数或制品文件大小，不能与本项目整条 ASR、DOM 或系统内存直接作优劣比较。

资源报告同时记录进程 RSS/footprint、可取得的 MLX allocator / Core ML 相关成本、系统 memory pressure 与 swap。共享/映射内存不能简单相加；作者报告的几十 MB footprint 不可当成几百 MB 模型权重从系统消失。

---

## 26. 验收、晋级与停止条件

### 26.1 先分清评估范围

使用项目现有四态 `PASS / FAIL / BLOCKED / INCONCLUSIVE`，新增的是 **scope**，不是第五种状态。例如 `status=PASS, scope=native_equivalence` 只说明局部等价验证通过，不能自动写为发布通过。

新 `decision.json` 使用独立 schema，例如 `asr-experiment-decision-v2`，由新增 validator 严格校验 scope、status、reason_codes 和证据。当前 `stage8-gate-decision-v1` 的 `gate_scope` 只允许 G0—G5 且禁止额外属性；不能把本文 scope 直接塞入旧 schema 或冒用其版本。[P30]

| 范围 | 必需证据 | 可以得出的结论 |
| --- | --- | --- |
| `native_equivalence` | 固定 replay/回归集 tokens/frames、状态和数值差异分析 | 该集合内实现等价 |
| `native_performance` | 同输入配对、有效配置、真实调用、包含额外成本 | 该硬件/负载下局部净收益 |
| `model_runtime_parity` | 同一 Cohere 模型的权重/前端/encoder/decoder/heads/终止分层证据 | 该实现与该参考的已验证一致范围 |
| `asr_quality_screen` | 固定 PCM/target、完整状态、CER、关键事实、正确对照与错误转移 | 本地数据上的模型筛选结果，不能自动发布 |
| `alignment_quality` | 固定给定文本、人标边界、真实 origin、unaligned/failure、成本 | 特定用途的边界能力，不证明文本正确 |
| `shadow_noninterference` | shadow-off/on 真链路、GPU owner、队列/deadline、DOM 与资源 | 指定复核策略在测量范围内的资源影响 |
| `runtime_integration` | 真 pipeline、回退、取消、旧代、合法空、协议回归 | 与现有链路集成可用 |
| `equivalent_performance_release` | 完整身份、覆盖、DOM、质量非劣、资源/长跑、回滚证据 | 明确范围的性能维护版本可晋级 |
| 现有准确性或实时性升级 | 完整实现并满足原门禁 | 才能宣称对应产品指标升级 |

上述新增 scope 均需独立 schema/validator 明确定义；发布相关项还需正式 evaluator 支持。不能靠换一个 scope 字符串绕过现有门禁，Cohere 的模型升级和 reviewer 也不能套纯等价性能通道。

### 26.2 现有门禁实现中的适配缺口

当前 `evaluate_gates()` 的 G4 对任何 promotion_tier 都评估关键错误下降；该 tier 没有字段时默认要求 25% 相对下降。模板虽然有 `default_latency` 的 first useful P50/P95 下降 20%，当前函数也未完整执行这一路径。[P08] [P10]

纯等价的 gate cache/arena 不应声称带来 25% 质量提升。正确处理方式是：

- 局部阶段仅给指定 scope 的结果。
- 如要晋级计算优化版本，增加明确且有测试的 `equivalent_performance_release` evaluator：复用身份、协议、覆盖、时延非劣和资源要求，质量采用事前冻结的等价/非劣规则，完整保存所有证据。
- 保留原质量升级逻辑，不偷偷降低它的门槛；若要宣称 first useful 至少提升 20%，则先补全该实际计算并满足它。
- E05 或其他发生输出变化的候选不能走“完全等价”捷径；必须完整审查其质量变化。
- Cohere 模型替换、clean、ownership 改变和 reviewer 的选择策略属于质量/交付变化。首筛 PASS 不替代现有质量升级 gate，阈值不得按新模型结果临时降低。

### 26.3 本支线的分层验收

**T0：身份与执行真实性。** 按实际后端核对运行时/patch、PCM/模型/配置/观测器，以及适用的 dylib/各桶工件 hash；纯 MLX 无 dylib、text-only 无 heads 等记录 N/A。requested 与 effective 匹配，实际调用数符合定义，所有固定 unit 有状态。缺少本 scope 必需证据时阻止对应结论；不以缺少可选能力阻断无关的离线文本首筛。

**T1：计算/输出正确性。** 等价臂在冻结数据保持 tokens/frames/selected text、合法空、取消和 hybrid 行为一致；同模型数值变化臂有逐层分析及质量评估；跨模型/策略臂按固定 PCM/target、CER、关键事实和真实交付比较，不强求 token ID/frame 相同。协议和坐标规则对所有臂均不可破坏。

**T2：与候选类型一致的收益。** E 系列性能臂使用同输入配对与置信区间，报告缓存/packing/初始化/内存完整成本，执行事前锁定的 native 入口与同例 P95 目标。Cohere 模型、ownership、style 或 reviewer 臂则证明预注册的质量/边界/交付收益，并满足端到端时延与资源约束；不强求它们的 native 成本下降 15%。同模型 runtime 转换臂按事前声明的目标判断，例如质量非劣下资源/成本改善，不能自动继承模型升级结论。若只有 CPU 时间或有实测依据的能耗收益，按维护目标报告；只有离线 ASR 改善则按质量首筛 scope 报告，不称首字幕升级。

**T3：生产集成。** 真 callback/WS/DOM 状态机、暂停/跳转/重连、ASR/MT 中途取消、候选可达路径上的强制回退、全旧 token 空输出均通过；不适用路径明确 N/A，不将未经验证的 CPU 执行当作安全 ANE 回退。对当前 Batch 4A 修复做回归，不重新引入取消令牌复用或伪 EOS。

**T4：最终系统证据。** 对唯一冻结候选完成对应 holdout、保护集、soak/交互、资源、字幕关闭对照和回滚；证据不足时保持实验选项默认关闭。

T0—T4 是本文工作包检查编号，不复用现有代码 G0—G4 的含义。

### 26.4 引用既有阈值，保留“提议”身份

下表来自仓库现有 proposed 模板和机器合同。执行前冻结实际采用值和 hash；这些不是本轮已经跑出的事实，也不是可以凭文档默认判通过的数字。[P08] [P15] [P28]

| 类别 | 既有提议/合同 | 本支线用法 |
| --- | --- | --- |
| native 投入 | 关键路径占比 ≥20%，或可归因 P95 ≥50 ms | 用于 E 系列等局部性能投入；不作为新模型质量筛选门槛 |
| native 目标 | 同例 P95 改善目标 15% | 对适用 E 性能臂执行；不等于 E2E 目标，不强加给 C 质量臂 |
| final_visible | ≥98%，较部署基线降幅 ≤0.5 个百分点 | 对固定 unit 分母；缺输出保留 |
| first useful | coverage ≥95% | 错误字幕出现不算 useful |
| 句末 2 s 内 final | ≥95% | 使用人工 unit 末尾，不拿切片 end 替换 |
| 默认 final DOM P95 | ≤1200 ms，退化 ≤min(100 ms,10%) | 对适用的发布 scope 执行，特殊非有限值按合同处理 |
| 默认实时性升级 | first useful P50/P95 均改善 ≥20%，质量不退化 | 只有完整实现并达成才使用该名称 |
| 保护集 | 新 E4=0、关键事实新退化=0 | 所有候选都必须保护 |
| 资源停止 | swap 增长 256 MiB，或黄/红压力持续 10 s | 保留异常与外部负载归因 |
| 掉帧 | 相对同负载字幕关闭对照增加 ≤1.0 个百分点 | 不用历史无字幕数字替代本轮对照 |
| 持续增长 | 不允许候选导致持续 swap/队列增长 | 按 60 s 桶和既有趋势定义核对 |

这些产品门槛若基线自身未达，也不能为了晋级微优化删掉。可以交付局部 PASS 与发布 BLOCKED/INCONCLUSIVE；若需要另设维护版本准则，先明确范围与规则再运行，不能看完结果后改目标。

### 26.5 立即停止对应候选的情况

- tokens/frames 差异无法解释，却仍试图称纯实现优化。
- 新增关键否定/数量/主体受体错误，或原本正确台词退化。
- 旧 session/代际内容迟到上屏、重复 cue、静默丢弃、非法 EOS、过滤后空被整段恢复。
- 需要删失败/空/超时样本、换分母或混用不同版本计分器才能看到收益。
- pipeline 开始持续积压，Chrome 掉帧或内存压力越过已冻结规则。
- 加速路径未启用、实际回退，却把运行结果归为候选成功。
- 优势低于噪声、初始化/常驻内存代价不合算，且没有预注册的资源收益目标。

没有收益时退回已证实基线，同时保留 parity/profiling 工具和负结果。停止某条技术支线不影响现有 Batch 4B 的准确性工作继续推进。

---

### 26.6 Cohere 专项阻断与降级

| 情况 | 正确处理 |
| --- | --- |
| 没有自然 EOS / token limit 区分 | 离线可保存 raw 诊断；完整生成/线上晋级 BLOCKED，先补状态 |
| 对齐失败、部分 pieces 缺失或退回均匀分配 | 保留原文与失败；timed ownership 不通过，不能假装 aligned |
| 配置 `ja` 实际仍是 auto，beam/cancel 参数未消费 | 本 arm 未按定义执行，BLOCKED/FAIL；不能合并到候选成绩 |
| 35 s / 5 s 桶导致短片净成本过高 | 转去下一种已有 bundle 或停止实时路线，不偷改窗口掩盖 |
| CPU/ANE 回退未经该量化制品验证 | 明确错误并使用已验证整套基线；不静默降级设备 |
| 原本正确的否定、数量、授受等出现新关键错误 | 保护集 FAIL；不能靠总体 CER 更低覆盖 |
| 固定 ja 的弱语音漏句升高 | 同非语音改善一起判定；不只报告 hallucination 下降 |
| reviewer 及时成功率不足或拖慢 MT/DOM | R1/R2 停止，保留 R0 离线用途 |
| candidate 文本污染生产历史、late 结果改写 final | 生命周期 FAIL，先修复再重测 |
| 有 ASR 改善却无中文语义/覆盖收益 | 只报告 ASR scope；继续 MT 分层归因，不宣称翻译升级 |

停止的是对应路线与候选，不删除有价值的基准资产。返回整套已验证 bundle，并在 decision 记录失败配置、重现样本与待解决问题。

---

## 27. 文件级改动与回归矩阵

### 27.1 修改位置清单

| 文件/位置 | 已有能力 | 建议改动 | 需要配套的证据 |
| --- | --- | --- | --- |
| `engine/native/nemo_ane.mm` 的 ABI 区 | 原 C 入口、timings | 版本/尺寸可校验的新 diagnostics/options，调试 replay 入口 | 新旧 ctypes 组合，尺寸错误，缺能力报错 |
| 同文件 `RnntDecoder::pred_step` | 两层 input/recurrent SGEMV | E01 首层 gate cache；其他层保持 | 强制轨迹、cache miss/hit/满容量 |
| 同文件 `joint_logits/decode_beam` | 每 active 行 SGEMV | E02 收集→GEMM→原序搜索 | row mapping、top-k、score、token/frame |
| 同文件 `decode_greedy` | 逐帧最多 10 token | E03 状态机和 batch 作废 | 第 10 token、尾帧、blank run、取消 |
| 同文件 scratch/hyp | 部分复用 | E04 独占 workspace、greedy 双缓冲 | alias/lifetime、异常回收、并发拒绝或隔离 |
| 同文件 output joint | F32 已加载权重 | E05 q8 打包与合法 backend dispatch | scalar 参考、尾行、scale、全成本与质量 |
| 同文件 `Frontend::compute` | vDSP、double raw/CMVN | E06-A 拆分；后续受限 cache | 全段 T、边界、hop phase、epoch 失效 |
| `engine/src/subtitle_service/local_pipeline.py` | bridge、取消/去重/调度 | 新 ABI 绑定、effective config、请求诊断；cache 阶段才传新身份 | 主路径/回退均遵守既有协议 |
| `engine/src/subtitle_service/config.py` | strict 配置 | 新实验 submodel/default off/未知键拒绝 | round-trip、能力不支持、非法组合 |
| `engine/config/profiles.example.toml` | 当前档位 | 仅在字段实现后添加注释化实验示例 | 不改变默认模型与分段 |
| `p0/stage8_eval/model_adapters.py` | native 测量 adapter | options 真实透传、raw 与 selected 分离、预热可控 | direct C 路径和生产 bridge 行为一致 |
| 拟新增 `run_tstt_native.py` | 无 | 真执行、只读校验输入、新目录、完整落盘 | 零调用、未生效、覆盖旧目录均拒绝 |
| 拟新增 `tstt_native_eval.py` | 无 | replay/parity/配对/范围化门禁 | 缺值、全失败、错误 scope 的反例 |
| `contracts.py` 与现有 schema | hash 与 `arm.parameters` 扩展点 | 优先复用 parameters；新 options 独立校验 | 选项改动必改候选身份，未知键不被忽略 |
| `aggregate.py/score.py/acceptance.py` | 基础聚合与四态 | 仅晋级阶段补 units→DOM 与性能 scope evaluator | 缺证据不放行，原质量门禁不变 |
| `run_chrome.mjs` | 真实浏览器观测 | 复用真实参数；补确实缺失的 lifecycle/resource/DOM 关联 | 实际 Chrome、真实回调和时钟证据 |
| `p0/perf_probe/verify_stage5a_ane.py` | 导出器/常量融合 | 首批不改，E07 证据触发后才改 | 同 mel→enc_proj、各桶 hash/图对齐 |
| `scripts/setup_nemo_ane.sh` | 写默认缓存路径的构建脚本 | 首轮用隔离产物命令；需要时再加显式 out 参数 | 不覆盖正在部署的 dylib |

本表是 E 支线预计改动面，不要求一次修改全部文件。第一批以共同结果合同、E00/C00/C01 为主；E01/E02 按热点触发。E06、完整 DOM 晋级器和图重导出均按阶段进入。

### 27.2 Cohere 文件级接入位置

| 文件/位置 | 现状 | 拟议改动与边界 |
| --- | --- | --- |
| `quality_types.py` | 无完整 ASR completion，TokenSpan 枚举有限 | 版本化 execution result / provenance，保留现有合法枚举兼容 |
| `audio_span_contract.py` | 已有 causal span/start ownership | 对齐端点验证与明确 policy；不同 policy 另臂，不暗改默认 |
| `p0/stage8_eval/model_registry.json` | 无 Cohere | 注册固定 revision、许可证与真实工件 hash；保留安全加载策略 |
| `p0/stage8_eval/model_adapters.py` | 有统一 transcribe 接口 | 增加官方/MLX/Core ML 离线 adapter，严格 options/capabilities |
| `p0/stage8_eval/bench_asr.py` | flags 判断有限，缺 total_ms 会取 0 | 接结构化 status，缺测 None，完整 rows 与固定分母；不只加新模型名 |
| 拟新增 `run_cohere_screen.py` / `cohere_eval.py` | 无 | 真执行、同模型 parity、错误转移、alignment 诊断和 scope |
| 拟新增 `subtitle_service/asr_cohere/` | 无 | 必要的共用类型/运行适配，生产可用代码不依赖 p0 |
| 拟新增 Core ML bridge / Swift worker | 无 | 成套制品加载、shape 校验、有限 cache、真实 EOS/取消、head provenance |
| `local_pipeline.py` | GPU owner、队列/回退已有合同 | 仅到生产阶段才接 factory、generation、source revision、GPU/ANE 调度 |
| `config.py` / profiles | strict enum 无 Cohere | 实现后加受校验 backend 与默认关闭实验选项 |
| 模型/实验测试 | 既有 NeMo/MT 保护 | EOS/limit、头缺失、不同 ABI、语言未生效、旧代、对齐失败不造假 |

目录名是建议，具体拆分按项目风格。首筛无需修改生产调度、引入 reviewer 或重写 NeMo 前端；复用已有抽象，做到每项新增依赖都有明确用途。[P05] [P11] [P17] [P18] [P31] [P32] [P33]

### 27.3 最小回归用例

| 用例组 | 构造与关注点 | 必须保持 |
| --- | --- | --- |
| 首层 cache | blank、重复 label、全 miss、first-N 满、不同 h/c 同 token | 只有 input gate 可复用，recurrent 状态独立 |
| beam batch | active=1/2/3/4、更大合法 beam 分块、近似相等 logits | hypothesis 顺序、tail rows、score/finished/merge 规则 |
| greedy batch | 长 blank、同帧多 token、10 token 上限、尾 batch | frame 推进、predictor 更新与作废规则 |
| workspace | cur/next 别名、分配失败、取消、反复大小输入 | 旧状态不泄漏、容量有限、失败不伪成功 |
| quant | 零 activation/weight、饱和、V=3001 尾行、ISA 不支持 | 参考数值、合法回退标记、错误不提交 |
| frontend cache | 边界新增 PCM、pad 变化、起点偏 1 sample、epoch 改变 | 原 CMVN T、grid、输入身份、迟到发布禁止 |
| 时间戳 | overlap 全旧/部分新、不同 speaker 的短重复应答 | 保持合法空与真实新台词，不按字符串错误去重 |
| 取消与队列 | draft 中途取消后新 draft/final、快速 seek、晚返回 | generation 核对、无旧结果复活、终态完整 |
| 回退 | ANE 不可用/超时、native 优化不可用、GPU fallback | 原超时/取消/去重/GPU 竞争合同 |
| 字幕协议 | delta 后 length_limit、repair 无真实 EOS、WS 背压 | discard、seq 推进、真实 EOS、真实错误原因 |
| 生成终止 | 自然 EOS、最后合法 cache slot、max_tokens、空 EOS、运行异常 | 不伪装成功、不混 MT EOS、raw 结果保留 |
| Cohere 制品 | FI/FV shape、mel layout、mask、tokenizer、cache 上限、头是否存在 | 不混 ABI；有效配置可回读，不支持路径拒绝 |
| 对齐 | 人工文本、错文本、末尾超出音频、部分未对齐、头失败 | 不均匀摊时冒充 aligned，不裁剪越界掩盖问题 |
| reviewer | final 到来、launch 前过期、计算中超时、旧 epoch、未采用候选 | 有界队列、资源真实完成、历史隔离、late 不上屏 |
| 评测反例 | 零调用、空结果、缺 DOM、缺 manifest、重复 role、未生效配置 | 明确 FAIL/BLOCKED/INCONCLUSIVE，不能默认 PASS |

已有 `test_gateway.py`、`test_m1_pro_hq.py`、`test_audio_span_contract.py` 和 stage8_eval 测试提供部分回归基础；存在测试不表示本次已执行通过。新增 native/replay 测试必须调用实际算子与接口，而非只断言返回字典长得正确。[P23] [P24] [P25]

### 27.4 合入与回滚

每个工作包独立提交，实验默认关闭。保留一键回到 baseline 的配置和兼容库；不能在一项提交里同时更换权重、搜索、分段、MT prompt 和评分器。

回滚顺序：停止接收新实验请求，失效旧代，等待仍在运行的 native/Core ML 工作到安全结束，再关闭实验 state，恢复已冻结的 engine/native/extension/profile/model bundle，最后跑短回归。不能只换 dylib 而遗留不兼容 ctypes 或配置；Cohere 还要同时回滚 runtime、tokenizer、头/词表、Swift worker 协议、cache 与 source-selection 状态。

对正在使用的模型和库不做原位覆盖；新旧产物放不同目录，基线与候选分进程启动。文件名相同不构成版本身份，hash 和实际加载路径必须进入报告。

---

## 28. 执行次序与命令说明

### 28.1 推荐分批交付

| 批次 | 内容 | 交付 / 决策 | 粗略工程估计 |
| --- | --- | --- | --- |
| S0 | 现场部署/OS/制品/数据确认，建立隔离路径 | 真实 B-deployed 与可用条件 | 0.5—1 天 |
| S1 | E00 + C00：请求状态、计时、能力、30 条参考资产 | 共同结果合同，native 热点和 ASR 真执行证据 | 1—3 天；参考缺失另计 |
| S2-E | 按热点做 E01 / E02 独立原型 | 首层 gate / beam joint parity 与成本 | 各约 0.5—2 天 |
| S2-C | C01 质量首筛 + C02 最小 MLX parity/终止补齐 | Nano/2B 错误转移、正确对照、短片成本 | 1—3 天；模型/依赖准备另计 |
| S3 | 依据 S2 结果选择 C03/C04/C05 或 E 后续项 | 只做有证据的对齐/非语音/Core ML 制品适配 | 单项估算；两种 bundle 不必都深做 |
| S4 | 唯一候选的 runtime 集成；若复核，先通过 C07-R0 再做 R1 shadow | 真取消、资源与 MT 共存、120 s 诊断 | 1—3 天；缺失工具与 bridge 另计 |
| S5 | 条件性 C06、C07-R2 选择性采用或 E03—E08 | 局部成本 / 复核净收益；必要时停止 | 不预先承诺全部实施 |
| S6 | 冻结最终组合，补 units→DOM，holdout/soak/回滚 | 对应发布 scope 的完整证据 | 播放、人审和补链按实际估算 |
| S7 | 决策与维护收敛 | 采用一种路线或保留离线用途，归档负结果 | 依证据，不为完成清单扩展投入 |

上述是熟悉项目、已有模型与音频时的粗估，不是总工期承诺。S2-E 与 S2-C 可在工程实现上并行，目标 Mac 上正式测量必须按冻结顺序串行，不能互相争资源。若 S2-C 没有本地质量优势，跳过在线模型迁移；若 E00 热点不足，跳过重型 native 优化。

```mermaid
flowchart TD
    A[S0 冻结实际部署与数据] --> B[E00 与 C00 共同合同]
    B --> C[现有 NeMo 热点与 parity]
    B --> D[Cohere 日语质量与实现首筛]
    C --> E{可省成本成立}
    E -->|是| F[E01 与 E02 单项]
    D --> G{质量收益成立}
    G -->|是| H[时间戳或 Core ML 候选验证]
    E -->|否| I[保留基线与负结果]
    G -->|否| I
    F --> J[选择唯一组合与集成路径]
    H --> J
    J --> K[真实 DOM 与资源及回滚验收]
    K --> L{完整门禁通过}
    L -->|是| M[按明确 scope 晋级]
    L -->|否| I
```

### 28.2 命令的前提

下面命令用于将来在**已有依赖和模型的目标 Mac、隔离 checkout**执行。本次仅核对代码入口，没有在 M1 Pro 上执行。所有 `TSTT_*` 路径变量须先设置为现场确认的真实路径；不要直接复制占位值，也不要改写正在使用的工作区。

先确认 checkout 与工作区：

```bash
set -euo pipefail
: "${TSTT_REPO_ROOT:?set the isolated repository path}"
: "${TSTT_PYTHON_BIN:?set the existing project Python path}"
cd "$TSTT_REPO_ROOT"
git status --short
git rev-parse HEAD
git diff -- engine/native/nemo_ane.mm engine/src/subtitle_service/local_pipeline.py
```

如有未提交修改，记录并隔离，不 `reset --hard`、不覆盖。对照源码基线是本文 SHA，但实际部署身份仍要另采集。

### 28.3 已存在的测试与 preflight

在依赖准备好后，先运行与本支线相关的既有回归：

```bash
PYTHONPATH=.:engine/src "$TSTT_PYTHON_BIN" -m pytest \
  engine/tests/test_audio_span_contract.py \
  engine/tests/test_gateway.py \
  engine/tests/test_m1_pro_hq.py \
  p0/stage8_eval/tests -q
```

该命令不替代新增 native parity 和真实模型验证。只有对应改动涉及更多模块或出现具体风险时才扩大测试集合，不为每个微优化反复跑完整长测。

对已填真实身份的 manifest：

```bash
: "${TSTT_RUN_MANIFEST:?set the manifest path}"
PYTHONPATH=.:engine/src "$TSTT_PYTHON_BIN" -m \
  p0.stage8_eval.preflight --manifest "$TSTT_RUN_MANIFEST"
```

preflight 生成器不是制品真实性的替代。尤其应确认它记录的是实际 dylib、实际各桶编译制品和 profile，而不是源文件 hash、历史目录或 SRT 被误当语义 units。[P19]

### 28.4 隔离编译候选 native 库

现有 `setup_nemo_ane.sh` 会写 checkout 的默认 `.model-cache/nemo-ane`。本轮可使用它的已核实编译选项，但输出到一个新的候选目录：[P26]

```bash
: "${TSTT_MODEL_CACHE_ROOT:?set the isolated candidate cache root}"
TSTT_NATIVE_LIB="${TSTT_MODEL_CACHE_ROOT}/nemo-ane/libnemo_ane.dylib"
test ! -e "$TSTT_NATIVE_LIB"
mkdir -p "$(dirname "$TSTT_NATIVE_LIB")"
clang++ -O3 -std=c++20 -fobjc-arc -shared -DACCELERATE_NEW_LAPACK \
  -framework Foundation -framework CoreML -framework Accelerate \
  "$TSTT_REPO_ROOT/engine/native/nemo_ane.mm" \
  -o "$TSTT_NATIVE_LIB"
shasum -a 256 "$TSTT_NATIVE_LIB"
```

这是普通编译，不会自动启用尚未实现的优化。E00 的调试 replay 构建还需新增并记录相应编译开关；正式速度构建关闭 dump。

文件名必须为 `libnemo_ane.dylib`，因为当前 bridge 按此名称加载；候选 cache 根须事先确认与部署缓存的真实路径不同，不能仅凭不同的符号链接名字判断隔离。

评测 adapter 的 `ane_dir` 必须指向包含候选 `libnemo_ane.dylib` 和同一组 S256/M560/L1024 模型的隔离目录。生产路径从 `cache_root/speech-cpp/libspeech.dylib` 的相邻结构推导 `cache_root/nemo-ane`；因此 Chrome 候选应有独立 cache 根/目录布局，复用经过 hash 验证的只读模型资产，不能把新库原位覆盖到部署缓存。[P05] [P18]

### 28.5 待实现 runner 的 CLI 合同

**以下是开发目标，当前仓库没有这个 CLI；完成第 24 节工具与能力握手后才可执行。**

```bash
# PROPOSED: implement and validate this module before use
PYTHONPATH=.:engine/src "$TSTT_PYTHON_BIN" -m \
  p0.stage8_eval.run_tstt_native \
  --manifest "$TSTT_RUN_MANIFEST" \
  --mode decoder_replay \
  --out "$TSTT_RUN_DIR"
```

`mode/out` 必须与 manifest 中的已登记条件一致，不能用 CLI 临时覆盖。未知模块、未知选项、缺 replay 符号或未生效优化均应失败；不要退而运行当前只校验参数的 `bench_asr` CLI 后提交性能报告。

现有 schema 的 `execution.mode` 只有 `offline/ws_replay/chrome/native_probe`，因此细模式这样接入：[P30]

| runner 细模式 | 现有粗模式 | 额外身份 |
| --- | --- | --- |
| `decoder_replay` | `execution.mode=native_probe` | `arm.parameters.native_eval_mode=decoder_replay` |
| `asr_replay` | `execution.mode=offline` | `arm.parameters.native_eval_mode=asr_replay` |
| `chrome_finalize` | 独立后处理任务 | 引用原 chrome run 的 manifest/hash，不改写其采集身份 |

runner 同时核对粗模式与细模式。后处理输出放新目录并记录输入 run、units、judgments、thresholds 和分析器 hash，不能覆盖原始 run。

### 28.6 现有 Chrome 短测入口

下列是现有入口，仍需要真实媒体、模型、扩展依赖和 manifest。先拒绝已有输出目录；真实目录隔离和模型路径应已在 S0 完成。

当前 runner 的健康检查和 profile 请求固定到 `127.0.0.1:18765`。checkout/cache 隔离不等于端口隔离：先只读确认该端口无人监听。若被占用则停止本次启动并标明依赖，或另行把 runner、服务与扩展统一参数化到实验端口；不要误接正在运行的服务，也不要自动终止监听进程。[P20]

```bash
: "${TSTT_RUN_DIR:?set a new run output directory}"
: "${TSTT_MODEL_CACHE_ROOT:?set the isolated candidate cache root}"
command -v lsof >/dev/null
if lsof -nP -iTCP:18765 -sTCP:LISTEN; then
  printf '%s\n' 'Port 18765 is in use; do not start this experiment.'
  exit 2
fi
test ! -e "$TSTT_RUN_DIR"
PYTHON_BIN="$TSTT_PYTHON_BIN" \
MODEL_CACHE_ROOT="$TSTT_MODEL_CACHE_ROOT" \
ENGINE_ROOT="$TSTT_REPO_ROOT" \
TEST_PROFILE=m1-pro-nemo \
node p0/stage8_eval/run_chrome.mjs \
  --manifest "$TSTT_RUN_MANIFEST" \
  --out "$TSTT_RUN_DIR" \
  --duration-s 120
```

120 必须与该 manifest 的 duration 一致。显式环境覆盖避免脚本遗留的作者本机路径。已有 runner 会写输出目录中的 manifest/profile，因此不能复用旧结果目录；完整晋级前仍需补第 25.8 节观测，命令退出成功不是发布证据。[P20]

### 28.7 聚合函数的真实调用关系

下面是当前存在的函数签名，示意新 wrapper 如何调用；先有真实运行目录和已完成的单位对齐，再谈验收：

```python
report = aggregate_runs(
    run_dirs=[deployed_dir, candidate_dir, subtitles_off_dir],
    units_path=units_path,
    judgments_path=judgments_path,
    thresholds_path=thresholds_path,
)
decision = evaluate_gates(
    report, thresholds, promotion_tier="default_quality"
)
```

这里没有给当前不存在的 `aggregate --runs` 或 `acceptance --aggregate` 命令。该原始 evaluator 仍是质量升级路径；对等价性能候选，应调用已新增并验证的对应 scope evaluator，或只返回局部结论。ABBA 不把重复角色一次塞进 `run_dirs`。

---

### 28.8 Cohere 首筛的待实现 CLI 合同

**下面仅描述需要开发的入口；当前仓库尚无该模块，本次没有执行。** 不需要为文档先下载数 GB 权重或安装浮动依赖。

```bash
# PROPOSED: only after runner, registry and capabilities are implemented
: "${ASR_EVAL_PYTHON_BIN:?set the isolated evaluation Python path}"
: "${ASR_EVAL_MANIFEST:?set a validated manifest with actual artifact hashes}"
: "${ASR_EVAL_RUN_DIR:?set a new output directory}"
test ! -e "$ASR_EVAL_RUN_DIR"
PYTHONPATH=.:engine/src "$ASR_EVAL_PYTHON_BIN" -m   p0.stage8_eval.run_cohere_screen   --manifest "$ASR_EVAL_MANIFEST"   --out "$ASR_EVAL_RUN_DIR"
```

模型 arm、runtime、精度、language、mode、heads 和 ownership 从 manifest 中读取，CLI 不额外悄悄覆盖。preflight 核对真实本地 snapshot、实际代码 patch、OS/依赖和完整 capability。每次运行先创建新目录并记录输入，完成后校验调用数；已有旧结果目录、hash 不符、unsupported 参数或零执行一律拒绝。

Core ML 运行时先在离线隔离 worker 中验证，再接真实服务。现有 Chrome runner 的固定端口问题同样适用；不能把一个新 worker 接到未确认的生产服务后当实验。任何模型下载/系统依赖变更属于未来实施准备，在当时按具体环境完成。

---

## 29. 给实施者的交接与决策模板

### 29.1 第一轮明确交付

第一轮交付：真实基线身份；E00/C00 的共同状态、能力和成本账本；30 条调试集与既有 60/168 开发集的分层计划；C01 Nano/2B 的质量首筛及 C02 最小同模型参考；有热点时再交 E01/E02 独立原型。所有结果标明实际完成范围、默认关闭选项、必要回归、负结果和下一步决策。首轮不要求完成 E03—E09 或 C03—C08，也不预设必须造双模型线上系统。

开始写优化前，实施者应能回答：

1. 本次对照是哪个实际 bundle？是否与用户正在运行的版本不同？
2. 需要优化的阶段在同一真实请求关键路径中有多大？
3. baseline decoder 的 tokens/frames 和当前参考是否已对齐？
4. 候选参数在哪里被消费、如何证明已经生效？
5. 失败、取消和无输出如何进入结果分母？
6. 新库如何独立加载，如何完整回滚？
7. 新 ASR 是否真实消费语言/风格/时间戳/预算参数，EOS 与截断如何区分？
8. Cohere 的好例是否同时增加原本正确台词的关键错误，是否改善最终中文？
9. 新时间戳来自真实头还是降级生成，坐标和归属规则是什么？
10. 在线复核如何让出资源、避免污染 MT 历史，迟到计算何时真正结束？

### 29.2 每个工作包的决策记录

```markdown
# Experiment decision

## Identity
- Work package / arm:
- Baseline bundle and hashes:
- Candidate code, dylib, options and effective backend:
- Dataset split / units / PCM hash:
- Observer / scorer / thresholds hash:
- Warmup and run order:
- Runtime/model/quantization/frontend and capability identity:
- Language/style/token budget/stop semantics:
- Timestamp origin/alignment source/ownership policy:
- GPU owner/deadline/retry policy:

## Hypothesis
- Which measured cost is reduced:
- Why the dependency/shape permits the change:
- What remains frozen:

## Evidence
- Actual requests and decoder invocations:
- Parity scope and first divergence, if any:
- Paired latency/CPU/memory results and uncertainty:
- Cancellation, fallback, legal-empty and lifecycle results:
- Fixed-denominator delivered coverage and latency, if measured:
- Error transitions, protected facts and oracle-ASR/live-ASR MT tracks:
- Alignment quality, unaligned/failed pieces and real head cost:
- Shadow admitted/timely/adopted/helpful/harmful denominators, if applicable:
- Missing evidence and limitations:

## Decision
- scope:
- status: PASS | FAIL | BLOCKED | INCONCLUSIVE
- reason_codes:
- Keep / stop / next experiment:
- Rollback artifact and validation:
```

“未测”保持未测，不把模板空格填为 0/通过。若仅 native 成本有改善，报告标题就写 native；不能写“首字幕延迟已降低”。

### 29.3 代码借鉴与维护边界

如果直接复制或修改 TSTT 代码，保留其 MIT 版权与许可文本，并记录引入文件、固定 commit 和本地修改；如果只按数学方法在当前 Accelerate 路径重写，也记录技术来源，便于后续维护。模型文件的授权与源码许可分开，本轮 E01/E02 不需要下载或分发 TSTT 的英语模型。[T08] [T02]

性能专用 SIMD 代码应有小而稳定的接口、scalar/原始路径参考、维度/尾部检查和合法回退。不要把 TSTT 整个 runtime 作为只为一个 GEMM 的新依赖，也不要在没有热点证据时维护两套完整 encoder。

Cohere 官方模型与这里核对的两个衍生模型卡标为 Apache 2.0；FluidAudio 源码是 Apache 2.0，MLX Audio 与 Pipit 源码为 MIT。模型许可、运行时代码和应用本体分别审查；保留适用 LICENSE、NOTICE、版权、制品来源和本地改动记录。不能因某个外层应用的许可不同，就把它误套给独立模型权重，反之也一样。[C01] [C02] [F01] [F04] [F13] [F14] [F15] [F16]

优先复用小模块/固定 bundle，记录引入范围和后续上游同步方式。只修改必要适配点，不把多个完整第三方应用长期作为隐式依赖。实际发布前仍需按选中的具体文件与版本核对其授权，不以本节概括替代工件清单。

### 29.4 独立审阅清单

实现和汇报前，独立只读审阅者至少检查：

- 模型形状、前端、帧数、pad、量化误差与原搜索语义是否如声明。
- 第一层缓存是否误用到第二层，blank 是否被错误视为零。
- beam batching 是否丢行、提前剪枝、改变 tie-break；greedy 是否误借用 TDT duration。
- 新 C ABI 是否会写越界，状态是否跨 session，取消任务是否迟到填回缓存。
- 是否用 `threads=6`、ANE/AMX 注释或英语基准替代真实硬件证据。
- options 是否生效，实际 native 是否运行，是否有 silent fallback。
- 阈值是否事前冻结，输出目录是否覆盖，缺值是否变成假绿。
- 是否混合不同 cohort、热/冷状态、分母、observer/scorer 或代码版本。
- token/frame 差异是否隐藏在“CER 相同”，局部提速是否被夸大成中文质量提升。
- 有无新 EOS、discard、合法空、背压、旧代迟到或回滚问题。
- Cohere 是否混用不同 Core ML ABI、语言 auto/ja、head 能力、cache 容量或前端帧数。
- 是否把时间网格、原模型一致性或强制对齐成功当成人工真值准确率。
- 是否用未消费 kwargs、均匀时间降级或缺 stop reason 掩盖实现缺口。
- reviewer 是否进入唯一 GPU owner，是否区分逻辑超时与 compute_done，是否污染 MT 历史。
- 同模型 parity 与跨模型质量是否分开，是否用公开基准替代本地结果。

本方案已按上述方向做过独立静态审阅；这不能替代未来实现后的代码审阅与目标机器验证。

---

## 附录 A：适用性证据与当前未决事项

### A.1 已确认的可应用基础

| 事项 | 当前证据 | 结论边界 |
| --- | --- | --- |
| 首层 gate 可按 token 分解 | 当前 `pred_step` 权重和依赖关系 | 可实现；真实命中和收益待测 |
| beam frontier 可构成小 GEMM | active/at/prefix cache 在同一轮已确定 | 可实现；浮点和搜索结果需验证 |
| greedy blank batch 可改造 | 当前 RNNT 的 blank/nonblank 状态机明确 | 可实现；有推测浪费和更多边界 |
| 剩余分配可复用 | 当前 vectors/hyp 生命周期可定位 | 可实现；不等于分配是主要成本 |
| joint W8A8 可隔离试验 | 当前 output matrix 和 activation 维度明确 | 数值变化；目标硬件净收益未证实 |
| raw log-mel 可受限复用 | 样本依赖区间可定义，CMVN 可分层 | 需要内部新身份接口，且重复次数可能不足 |
| 项目能承接实验 | 已有 adapter、hash、score、Chrome harness | 要补真 runner、参数生效与发布观测缺口 |
| Cohere 可做日语候选 | 官方模型、固定配置与日语公开结果 | 本地短对白和中文净收益未测 |
| MLX 2.0/Nano 支持已存在 | 固定实现含双时间戳头 | stop reason、取消和独立 alignment API 需适配 |
| Core ML 文本路线已存在 | FluidInference 制品 + FluidAudio | 固定 35 s、无双头、短片成本与本地 parity 待测 |
| Core ML 短桶/双头路线已存在 | FluidVoice 元数据 + Pipit 参考实现 | ABI 不同，语言/取消/假时间降级须修正 |
| 强制对齐可用于诊断 | 官方 encoder/heads/aligner | 不是独立 ASR，也不证明转录正确 |
| 选择性复核可研究 | 现有状态机和 GPU owner 可定位 | 错误互补、可观测触发、deadline 与非干扰尚未证明 |

### A.2 执行前仍须现场取得

- 正在运行的部署 bundle、实际 profile 与每个制品 hash。
- 目标 Mac 的实际依赖/编译版本、当前系统负载、可用模型和媒体。
- 参考后端和同权重前端/encoder/decoder 对齐结果。
- 当前请求的详细成本、hybrid 触发率、blank run/active rows、token 重复率。
- 实际 draft 次数与可重用特征比例。
- 完整的 units→DOM、时钟映射、人工语义判断与资源长跑证据。
- Cohere 官方/MLX/Core ML 的真实本地制品、系统兼容性、同模型 parity 和短片全成本。
- 固定 ja 的非语音/弱语音双向结果、真实日语边界标注、错误转移与中文语义收益。
- 若要 reviewer：可观测触发、冻结预算、实际不可抢占区间、shadow-off/on 干扰和历史隔离证据。

这些缺项影响实验与晋级，不推翻 E01/E02 已由代码依赖支持的可实现性。没有目标机器实测之前，本文不填写任何预测提速倍数或宣称已经改善用户字幕体验。

---

## 附录 B：源码与证据索引

所有项目链接固定到 `bc6fbe7ef5b6e85c5d37671a525917add994dc6b`，所有 TSTT 链接固定到 `db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c`。历史报告是该提交中保存的历史内容，不能因链接固定到新提交就当作修复后重新测得的数据。

### 项目来源

- [P01] 项目当前基线提交，Batch 4A 修复范围。
- [P02] `AGENTS.md`：生命周期、取消隔离、零假绿和独立审阅规则。
- [P03] `engine/native/nemo_ane.mm`：前端、权重加载、RNN-T、Core ML、ABI 与计时。
- [P04] `engine/config/profiles.example.toml`：仓库档位参数。
- [P05] `engine/src/subtitle_service/local_pipeline.py`：bridge、draft、去重、调度、回退。
- [P06] Batch 4 post-audit 计划：参考 parity、merge-first、N-best 及发布补链；文内基线早于当前代码。
- [P07] Stage 8 软件与低层范围：热点门槛、既有优化与资源边界。
- [P08] `thresholds.proposed.json`：拟议阈值及其未锁定状态。
- [P09] `aggregate.py`：当前聚合、角色去重、单位对齐缺口。
- [P10] `acceptance.py`：当前四态、覆盖/质量 gate 的实际逻辑。
- [P11] `config.py`：严格配置与线程字段。
- [P12] `verify_stage5a_ane.py`：生产导出、位置预投影、joint.enc 融合。
- [P13] Stage 8 实验报告：历史 Chrome/ASR/MT 数据。
- [P14] Stage 5 异构验证报告：历史 encoder/greedy/beam 探测。
- [P15] Stage 8 机器合同：身份、固定分母、时钟、调度、holdout 与长跑。
- [P16] Stage 8 测量合同：数据分组、语义质量、延迟与配对。
- [P17] `bench_asr.py`：真实函数与只校验的 CLI。
- [P18] `model_adapters.py`：NeMo native 适配器、默认预热和 options 范围。
- [P19] `preflight.py`：环境/manifest 检查与生成器。
- [P20] `run_chrome.mjs`：真实浏览器入口、环境覆盖和输出行为。
- [P21] `contracts.py`：输入验证与 experiment_key。
- [P22] `score.py`：CER/翻译分数与 canonical 事件汇总。
- [P23] `test_gateway.py`：真实 WS/中间回调与生命周期回归。
- [P24] `test_m1_pro_hq.py`：draft/MT/回退相关保护测试。
- [P25] `test_audio_span_contract.py`：样本归属、未来音频和时间戳合同。
- [P26] `setup_nemo_ane.sh`：当前原生编译命令与桶名称。
- [P27] `engine/pyproject.toml`：项目依赖与测试配置参考。
- [P28] Stage 8 验收和回滚计划：产品目标与发布边界。
- [P29] `protocol/v1.schema.json`：现有 caption/delta/discard 字段，不含 epoch。
- [P30] `schemas/contracts.schema.json`：manifest 与 `arm.parameters` 现有扩展点。

### TSTT 来源

- [T01] TSTT v0.2.0 对应基线提交。
- [T02] `docs/MODELS.md`：英语模型、转换假设、文件/运行格式与模型许可说明。
- [T03] `docs/BENCHMARKS.md`：公开基准口径、硬件、时段及限制。
- [T04] `tools/convert.py`：首层 gate 折叠、结构断言、融合与量化。
- [T05] `src/tstt.h`：state、chunked、arena、fast LSTM 等公开接口。
- [T06] `src/model.c`：TDT joint batching、state/arena、离线 chunking。
- [T07] `src/frontend.c`：TSTT 的 STFT、raw mel 与 normalize 实现。
- [T08] `LICENSE`：TSTT 源码 MIT 许可。

### Cohere 与端侧运行时来源

- [C01] 官方 2.0 模型卡；[C02] Nano 模型卡：语言、模式、时间戳、限制和公开测试。
- [C03] 官方技术报告固定提交：架构、CTC 对齐训练、FLEURS 与 HushBench 配置、时间戳评估范围。
- [C04] Nano config；[C08] 2B config；[C07] Transformers 模型实现：结构、中间层索引与对齐接口。
- [C05] MLX 2.0 README；[C06] 实现；[C09] alignment 模块：支持能力、生成循环与异常。
- [C10] 用户提供的 Cohere Transcribe 2.0 collection；集合会更新，实验必须固定具体条目 revision。
- [F01] FluidInference Nano 卡；[F02] 2B 卡：制品接口、大小、作者 parity 和性能条件。
- [F03] FluidAudio Pipeline；[F08] Config；[F17] 合入 PR：模型选择、compute units、尚未导出的时间头。
- [F04] FluidVoice Nano 卡；[F05] `cohere_v2.json`：桶、词表、量化、能力与限制。
- [F07] TimingHeads 元数据；[F09] Encoder2；[F10] Encoder4；[F11] DecoderStep；[F12] CrossKV：实际制品接口。
- [F06] Pipit Engine；[F18] Contract：现成参考实现和需要适配的行为。
- [F13] FluidAudio LICENSE；[F14] MLX LICENSE；[F15] Pipit LICENSE；[F16] FluidVoice NOTICE。
- [P31] 项目共享 ASR 类型；[P32] 音频区间和 ownership；[P33] 当前 model registry。

这些来源的源码/配置已用于静态核查；制品描述和作者 benchmark 不代表本次下载权重、复现导出或完成 M1 Pro 测量。所有 runtime patch 都需另记本地 hash。链接所指版本之后若有修复，应先审查差异再更新方案，不静默升级。

---

## 附录 C：相对 v1.0 的完整修订说明

| 变化 | 本版处理 | 原因 |
| --- | --- | --- |
| TSTT 原生实现深度 | 保留 E00—E09、LSTM/beam/greedy/量化/CMVN/ABI 全部关键细节 | 这些已经对应项目代码，不能被泛化模型介绍取代 |
| 实施顺序 | E00/C00 共同基础，热点与质量两条筛选并行 | 不等所有微优化结束才判断新模型，也不盲目重构 |
| Cohere 技术方案 | 新增 C00—C08，覆盖完整实验到系统决策 | 形成工程主干，不只附录罗列特点 |
| MLX 能力判断 | 明确已有 2.0/Nano 与双头；补 stop/cancel/API 缺口 | “能运行”与“满足生产合同”分开 |
| Core ML 能力判断 | 分别审查 FI/FluidAudio 与 FV/Pipit | 已有现成制品，且两家 ABI 与时间头能力不同 |
| CTC-only 路线 | 不作为默认 ASR 方案 | 官方时间头按对齐训练，不能继承完整识别器质量 |
| 时间戳 | 10/80 ms 为网格；真实误差、原模型一致性和算力成本分开 | 避免假精度、错误归属及隐藏延迟 |
| 语言与非语音基准 | 短句固定 ja；HushBench 保留 Auto/Given English 条件 | 固定 ja 不能照搬 Auto 的公开结果 |
| 跨模型公平性 | 同 PCM/target，不强行同 mel、token、frame；政策变化另臂 | 模型定义不同，不制造虚假 parity 或因果结论 |
| 结果与评测 | 结构化终止、空、对齐失败、缺测，统一固定分母与四态 | 修复新模型最容易引入的假绿 |
| reviewer | R0→R1→R2，有界任务、真实 deadline、历史隔离 | 低优先级不等于 GPU 可抢占，迟到不等于零成本 |
| 目标与发布 | 撤下无依据的 CER/毫秒/ANE 覆盖承诺，沿用明确 scope | 数据、硬件与最终 DOM 必须支持结论 |

### 最小交接清单

实施者先确认 S0 环境与资产，再完成 E00/C00 的共同合同；用已有数据得到 NeMo 热点和 Cohere 错误转移两张表。只有这两张表支持投入，才实现对应下一工作包。每个工作包均以“保留、停止或需要哪一项证据”结束；完整方案可分批执行，不能把所有候选都变成默认待办。

[P01]: https://github.com/lkyprogramer/live-video-tanslate/commit/bc6fbe7ef5b6e85c5d37671a525917add994dc6b
[P02]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/AGENTS.md
[P03]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/native/nemo_ane.mm
[P04]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/config/profiles.example.toml
[P05]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/src/subtitle_service/local_pipeline.py
[P06]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/stage8-batch4-post-audit-optimization-plan-2026-11-27.md
[P07]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/06_runtime_and_low_level.md
[P08]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json
[P09]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/aggregate.py
[P10]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/acceptance.py
[P11]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/src/subtitle_service/config.py
[P12]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/perf_probe/verify_stage5a_ane.py
[P13]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/experiments/stage8-2026-11-27/README.md
[P14]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/stage5-ane-heterogeneous-verification-2026-11-24.md
[P15]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/11_machine_contracts.md
[P16]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/03_measurement_contract.md
[P17]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/bench_asr.py
[P18]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/model_adapters.py
[P19]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/preflight.py
[P20]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/run_chrome.mjs
[P21]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/contracts.py
[P22]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/score.py
[P23]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/tests/test_gateway.py
[P24]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/tests/test_m1_pro_hq.py
[P25]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/tests/test_audio_span_contract.py
[P26]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/scripts/setup_nemo_ane.sh
[P27]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/pyproject.toml
[P28]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/08_acceptance_and_rollback.md
[P29]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/protocol/v1.schema.json
[P30]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/docs/live_video_translate_stage8_plan_20261126/schemas/contracts.schema.json
[T01]: https://github.com/spelabs-ai/tstt/commit/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c
[T02]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/docs/MODELS.md
[T03]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/docs/BENCHMARKS.md
[T04]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/tools/convert.py
[T05]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/src/tstt.h
[T06]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/src/model.c
[T07]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/src/frontend.c
[T08]: https://github.com/spelabs-ai/tstt/blob/db11cbe26a9dab8fa2aa15af8bd40fcccc312a0c/LICENSE


[P31]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/src/subtitle_service/quality_types.py
[P32]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/engine/src/subtitle_service/audio_span_contract.py
[P33]: https://github.com/lkyprogramer/live-video-tanslate/blob/bc6fbe7ef5b6e85c5d37671a525917add994dc6b/p0/stage8_eval/model_registry.json
[C01]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/48365bd792a8542f8a833ee468c261106a9dc80d/README.md
[C02]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/README.md
[C03]: https://github.com/Cohere-Labs/cohere-transcribe-2.0-tech-report/blob/d01b47c68b70f90ba7725f67b82da52a177034a6/cohere_transcribe_2_0_report.pdf
[C04]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/config.json
[C05]: https://github.com/Neywa-Labs/mlx-audio/blob/602f00a469c025b8f48d6d95565f593aa49e12b6/mlx_audio/stt/models/cohere_asr_v2/README.md
[C06]: https://github.com/Neywa-Labs/mlx-audio/blob/602f00a469c025b8f48d6d95565f593aa49e12b6/mlx_audio/stt/models/cohere_asr_v2/cohere_asr_v2.py
[C07]: https://github.com/huggingface/transformers/blob/581cb5576f975c0d36a1d05a23ea41d0b5b7cc16/src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py
[C08]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/48365bd792a8542f8a833ee468c261106a9dc80d/config.json
[C09]: https://github.com/Neywa-Labs/mlx-audio/blob/602f00a469c025b8f48d6d95565f593aa49e12b6/mlx_audio/stt/models/cohere_asr_v2/alignment.py
[C10]: https://huggingface.co/collections/CohereLabs/cohere-transcribe-20
[F01]: https://huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml/blob/e662d2c9cf781c4a6303f023d99999e8acfcbe87/README.md
[F02]: https://huggingface.co/FluidInference/cohere-transcribe-2.0-coreml/blob/3e9a4f2e3a86282173b26554533434beae79d29e/README.md
[F03]: https://github.com/FluidInference/FluidAudio/blob/5ce731476a5e815c42635ea79e58bf37642fcb5c/Sources/FluidAudio/ASR/Cohere/CoherePipeline.swift
[F04]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/README.md
[F05]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/cohere_v2.json
[F06]: https://github.com/Neeeser/Pipit/blob/c61e9dab15aa70345101a4ca034d1cc6a62b0d0f/Sources/PipitLocalAI/CohereTranscribe2/CohereTranscribe2Engine.swift
[F07]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/CohereTimingHeads.mlmodelc/metadata.json
[F08]: https://github.com/FluidInference/FluidAudio/blob/5ce731476a5e815c42635ea79e58bf37642fcb5c/Sources/FluidAudio/ASR/Cohere/CohereAsrConfig.swift
[F09]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/CohereEncoder2.mlmodelc/metadata.json
[F10]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/CohereEncoder4.mlmodelc/metadata.json
[F11]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/CohereDecoderStep.mlmodelc/metadata.json
[F12]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/CohereCrossKV.mlmodelc/metadata.json
[F13]: https://github.com/FluidInference/FluidAudio/blob/5ce731476a5e815c42635ea79e58bf37642fcb5c/LICENSE
[F14]: https://github.com/Neywa-Labs/mlx-audio/blob/602f00a469c025b8f48d6d95565f593aa49e12b6/LICENSE
[F15]: https://github.com/Neeeser/Pipit/blob/c61e9dab15aa70345101a4ca034d1cc6a62b0d0f/LICENSE
[F16]: https://huggingface.co/FluidVoice-Labs/cohere-transcribe-2.0-nano-coreml-8bit/blob/50e66994fb31ee6d32d3945ccde0690ecbdcb14f/NOTICE
[F17]: https://github.com/FluidInference/FluidAudio/pull/1234
[F18]: https://github.com/Neeeser/Pipit/blob/c61e9dab15aa70345101a4ca034d1cc6a62b0d0f/Sources/PipitLocalAI/CohereTranscribe2/CohereTranscribe2Contract.swift
