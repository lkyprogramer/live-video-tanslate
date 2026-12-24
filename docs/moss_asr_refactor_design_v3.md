# `live-video-tanslate` 后续改造与多方向优化可执行开发文档（v3.0）

- **文档状态**：源码与本机实证审计后重编（替代 `docs/moss_asr_refactor_design_v2.md`，保留 v2 原件备查）
- **编制日期**：2026-12-24
- **实测宿主基线**：
  - **硬件**：Apple M1 Pro（10 核 CPU = 8P+2E，`FEAT_BF16=0`、`FEAT_DotProd=1`；16 核 Metal GPU；16 核 ANE；32 GiB 统一内存，200 GB/s 带宽；可用磁盘 `104 GiB`）
  - **系统与工具链**：`macOS 26.7.2 (Build 25G332)` · `Xcode 27.2 (Build 27B52)`（含 `xcrun coremlcompiler` 与 `MacOSX27.2.sdk`，**但宿主 `/System/Library/Frameworks/` 尚无 `CoreAI.framework`**）
  - **代码基线**：`main @ 4a5a2eb` + 2026-12-19 工作树已验证改动（备用 `speech_cpp_gpu` 按需懒加载、WebSocket `cancel → caption_discard → finished` 终态闭环、`nemo_ane.mm` 空历史初态缓存与 Accelerate vForce 归一化、`asset_receipt.py` 资产指纹回执）
- **本次本地克隆审计的外部真源仓库**：
  1. [`OpenMOSS/MOSS-Transcribe-Diarize`](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)（上游 0.9B 架构、`chat_template`、`transcript_parser.py`、`examples/prompts.md`）
  2. [`luoji12103/MOSS-Transcribe-Diarize-MLX-4bit`](https://huggingface.co/luoji12103/MOSS-Transcribe-Diarize-MLX-4bit)（`moss_runtime.py`、`moss_stream.py`、`moss_mlx/*`、`coreml/whisper-800.mlpackage`）
  3. [`luokelabs/moss-transcribe-diarize-ane`](https://github.com/luokelabs/moss-transcribe-diarize-ane) 及 [`luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE`](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE)（`Moss.swift`、`MossAne.swift`、`Voice.swift`、`CoreAIRun.swift`、`moss_ane.py`、`train/distill_enc.py`、`export/*`、`ane/cai_i8_shared/build.json`）

---

## 1. 对 `moss_asr_refactor_design_v2.md` 的深度核实与纠偏报告

对三方外部仓库全部源码、本机环境以及本仓库 2026-12-19 四份最新实测报告交叉核对后，**`v2` 文档不能直接按原样排期施工**。下表按严重度列出 12 项已核实的事实偏差与架构冲突，作为 v3 重新设计的工程依据：

| 级别 | 编号与问题域 | `v2` 原文断言 | 源码 / 本机核实真源 | 直接后果与 v3 修正动作 |
| :--- | :--- | :--- | :--- | :--- |
| **Critical** | **F1 · 热词位置与 `_template_kv` 缓存机制失真** | 第 6.2/6.4 节声称把 `热词提示：...` 拼入 `<\|audio_pad\|>` **之前**并缓存在 `_template_kv`，每 tick 增量耗时 `0 ms`。 | 核查 `luoji12103/moss_mlx/model.py:390-416`、`moss_runtime.py:210-225`、`luokelabs/moss_common.py:38-42` 与 `OpenMOSS/examples/prompts.md`：`<\|audio_pad\|>` 之前仅有固定 15 个系统与 `<\|audio_start\|>` token；**整条转写指令与热词均位于 `<\|audio_end\|>` 之后的 `_prompt_suffix`**。因果解码器中 suffix KV 依赖每 tick 动态变化的音频嵌入，**绝不可能跨 tick 静态缓存**；强挪到音频前会破坏官方训练分布。 | 热词必须保留在 `<\|audio_end\|>` 之后，严格限长（`≤ 20` 词 / `≤ 64` token，M1 Pro FP16 每 tick 仅增 `< 4 ms`），删除“清空 `_template_kv` 零开销热词缓存”的错误设计。 |
| **Critical** | **F2 · `whisper-800` 短窗截断失真被漏判** | 第 1.2 节对比表称方案 A（`luoji12103`）“原版多语权重无损失”，仅方案 B 有短窗蒸馏问题。 | MOSS 音频塔为无因果掩码、无 padding mask 的 24 层双向全注意力 Whisper-Medium（训练固定零填充至 30s / 3000 帧）。`luokelabs/docs/engineering_notes.md` 实测原版直接截断至 8s（800 帧）相对 30s 编码器存在 **24% 特征误差**。`luoji12103` 的 `whisper-800.mlpackage` 正是未蒸馏的 800 帧直接截断导出（其 `cosine 0.99584` 仅对比同为 800 帧的 MLX BF16），且从未测过日语或带 BGM 影视。 | 在写生产引擎代码前，**必须先设离线验真门禁 `G-MOSS-0`**：在 EP01 + Dev60 重叠对白上同台对比 `30s 原版 enc`、`未蒸馏 whisper-800` 与 `中英蒸馏 enc_win`。同时核实 `train/distill_enc.py` 仅依赖 PyTorch MPS + `ct.target.macOS15`，无需等 macOS 27 即可在需要时补蒸日语短窗。 |
| **Critical** | **F3 · 跨线程共享 MLX 张量引发 Metal 崩溃** | 第 6.2/6.3 节设计 `asr_pool` 跑 `BlockWindowEncoder` + CoreML，`mt_pool` 跑 `vq_adaptor` + Qwen3。 | 核查 `luoji12103/moss_mlx/window_blocks.py:16-19,115-128`：`BlockWindowEncoder` 内部直接调用 MLX `vq_adaptor`、持有 `mx.array` 并执行 `mx.concatenate` + `mx.eval()`。本仓 `local_pipeline.py:2165` 严禁跨 `asr_pool` 与 `mt_pool` 并发触发 Metal command buffer（会导致 Metal encoder 断言崩溃）。 | **物理隔离边界**：`asr_pool` 只允许运行纯 NumPy `WindowedMel` + 原生 CoreML C-ABI 桥，只返回 `np.ndarray (float16)`；所有 `mx.array`、`time_merge`、`vq_adaptor`、KV Cache 与 Qwen3 解码必须 100% 留在 `mt_pool` 单线程串行调度。 |
| **Critical** | **F4 · 重叠说话人时间戳触发网关 `adapter_unaligned` 丢字幕 & `seq` 契约缺失** | 第 6.2 节仅写“单调递增的样本水位计数器（满足 `app.py:176,220`）”。 | `app.py:237` 强制校验 `0 <= start < end <= accepted and end >= self.last_end`。MOSS 输出多人叠声（如 `[2.10-5.40][S01]` 后跟 `[3.00-4.60][S02]`）时第 2 段 `end < last_end`，或模型生成末尾秒数略超 `accepted`，会被网关直接判为 `adapter_unaligned` 并丢弃字幕！且多段滚动 `draft` 若直接发 `CaptionDelta`，段数分裂/合并会违反 `AGENTS.md` 单 `seq` 唯一终态红线。 | 利用 `docs/subtitle-backend-contract.md:57`（允许非递减近似跨度且多条字幕可共享相同末点），设计**单调钳位器**（`emit_end = max(last_committed_end, min(accepted_samples, raw_end))`）及重叠短句双行合并策略；限制同一时刻最多 1 条活跃 `preview` `seq`。 |
| **High** | **F5 · 本机 OS 与 Python `.venv` 依赖判断失实** | 第 1.2/6.2 节称方案 A “`coremltools` 即刻可用”，方案 B 可封装 `moss_ane.py` 或 `MossKit`。 | 1. 本机实测 `engine/.venv` **未安装 `coremltools`**（`engine/pyproject.toml` 锁死 `numpy==2.5.4`，强装 `coremltools==9.0` + `torch>=2.7` 会破坏现役依赖，故 `nemo_ane.mm` 采用原生 ObjC++ `CoreML.framework`）；<br>2. 本机为 `macOS 26.7.2`，系统目录无 `CoreAI.framework`；且 `moss_ane.py` 依赖未开源内置的 `anemll-forge` 桥与 `embed.f16`，而 HF `luokelabs/.../ane/` 发布的是 `embed.i8`（仅 Swift `MossKit` 可读）。 | 1. 生产运行期**零 `coremltools` 依赖**：用本机 `xcrun coremlcompiler compile` 离线编译 `.mlmodelc`，运行期走原生 ObjC++ `CoreML.framework` 动态库（类似 `libnemo_ane.dylib`）；<br>2. **遵循零未来式抽象原则**：在升级 macOS 27 前，不在 `engine/src/` 预埋无法运行的 `moss_coreai_ane` 空壳代码。 |
| **High** | **F6 · 项目基线停留在 12-14，漏掉 12-19 四份关键实证** | 第 1.1 节仍以 RSS `3,162.7 MiB`、30–45m 掉帧 `+1.050 pp`（FAIL）及旧延迟归因为基线。 | 2026-12-19 已完成：（1）`speech_cpp_gpu` 懒加载使 45m 压测峰值 RSS 降至 **`2,445 MiB`**，30–45m 掉帧降至 **`+0.086 pp`（PASS）**；（2）`cancel` 协议已将 10m 交互 4 条缺终态清零（`160/160` 唯一终态）；（3）跨作品实测最慢终稿中 **等待分段放行占 `67.4%–68.4%`、ASR 仅占 `7.2%`（P95 `83.7 ms`）**，且 64 ms 强切前瞻 `72/72` 命中、160 ms 右音频复核已跑通原型。 | 重新校准优先级：**绝对不能用每 500 ms 抢占一次 Metal GPU 的 MOSS 直接替换低延迟默认档 `m1-pro-nemo-hymt3`**（否则反而会破坏 `+0.086 pp` 掉帧成果与 `1.2 s` 终稿延迟门限）；MOSS 应定位为 **`opt_in_quality` 多人复杂声场质量档**，同时把 `WeSpeaker` 声纹与前瞻切分优先反哺默认主栈。 |
| **High** | **F7 · 防罗马音与 `WeSpeaker` 源码逻辑转述失真** | 第 5.1/5.3 节称防罗马音为“拉丁占比 >40% 丢弃回滚旧草稿”；`speaker.mlmodelc` 在 CPU/ANE 跑。 | 1. `Moss.swift:145-169` 真实机制是 `readsOdd()` 检出非英/法/德/西/意/葡的纯拉丁转写段后，切出 `[from-0.1s, to+0.1s]` 原始音频清空上下文**单独重听（`hearAlone`）**，而非简单丢弃（新句首现罗马音时旧草稿无此句，丢弃会直接吞字）；<br>2. `Voice.swift:13-56` 与 `spk_coreml.py:86` 强制 `.cpuOnly` + 动态 `RangeDim(25,3000)` + **Kaldi Fbank（`×32768`、去均值、`0.97` 预加重、Hamming 窗、帧均值归一化 CMN）** + `apart=2.2s` 防跳座，绝不能喂 Whisper log-mel。 | 忠实移植 Kaldi Fbank + CMN + `.cpuOnly` + `apart=2.2s` + 时间重叠互斥集；MOSS 罗马音恢复采用“80-call 锁定 6s 前旧行 + 疑似罗马音单段隔离重解码”双层机制。 |
| **High** | **F8 · 严重低估 `moss_stream` 确认延迟对 Stage 8 门禁的冲击** | 第 7 节设 `ane_mlx` 端到端首字 P50 `≤ 1.3 s`，未算句末至终稿延迟。 | `moss_stream.py:440-455` 提交 `stable` 需同时满足 `commit_quiet_ms=480` + 连续 2 个 `500 ms` tick `same_turn` + `holdback 250 ms`。仅句末至 ASR 确认理论下界即达 `480 + 500 + ~280 = 1,260 ms`，加 MT `220 ms` 后 **`unit_end_to_final_dom` P50 约 `1.5–1.8 s`、P95 `> 2.5 s`**，无法通过 `acceptance.py:149` 默认档 `1,200 ms` 甚至可选质量档 `1,500 ms` 门限！ | 废除单一“固定 500 ms 轮询 + 死等 2 tick 确认”机制，改为 **Silero VAD 停顿即时确认（短句零额外 tick 等待）+ 长连续叠声段滑动窗口（`750–1000 ms` tick + `LocalAgreement-2`）** 混合状态机。 |
| **Medium** | **F9 · M1 Pro BF16→FP16 实测幅度与冗余权重未剥离** | 第 4.1 节称 BF16 触发 `40–70%` 减速，转换脚本原样保留 916 MB `model.safetensors`。 | 本机 M1 Pro 实测 `mlx==0.32.4` 4-bit `QuantizedLinear(1024→3072)` `(1,200,1024)` prefill：`BF16 = 0.906 ms` vs `FP16 = 0.708 ms`（**实测加速 `21.9%` / `1.28×`**）。且 `model.safetensors` 中含 ~550 MB `model.whisper_encoder.*` BF16 权重，在 CoreML ANE 模式下完全不加载。 | 保留离线 BF16→FP16 转换，并增加 `--strip-whisper-encoder` 选项将 ANE 配套解码器包从 `916 MB` 瘦身至 **`~365 MB`**，加快冷启动与降低文件哈希体积。 |
| **Medium** | **F10 · MT 静态注入 `glossary` 已被证伪 & `[Sxx]` 流式清洗漏口** | 第 6.4 节把 `cfg.glossary` 全量拼入 `SYSTEM_PROMPT`，并在 `validate_zh_caption()` 前剥离 `[Sxx]`。 | 1. 12-18 实验已证伪全量静态术语表（困难例 chrF2 `12.35 → 11.44`，且引发「遥→麻美」张冠李戴）；而动态改 `SYSTEM_PROMPT` 会击穿 `_prefix_ids` Rolling KV；<br>2. 若仅在 `validate_zh_caption()` 前清洗，`on_delta` 流式输出可能先吐出 `[S` 片段或触发长度跳变，干扰前端 `preview_guard.ts`。 | 1. 仅将**当前源句实际子串命中的术语**（`≤ 3` 条）拼在当前轮 `user` 文本末尾附注，保持 `SYSTEM_PROMPT` 恒定；<br>2. 在 `Qwen3Translator._clean_output()` 统一剥离句首与换行处的 `[S\d+]`，覆盖 `on_delta`、`translate`、`repair` 与 `translate_draft` 全路径，并通过 `check_mt_cache.py` 审计。 |
| **Medium** | **F11 · 漏改 `asset_receipt.py` 导致正式 Chrome 评测直接 `BLOCKED`** | 全文未提及 `p0/stage8_eval/` 资产回执与评测门禁适配。 | `p0/stage8_eval/asset_receipt.py:85` 硬编码 `if profile.asr.type != "speech_cpp_nemo": raise ValueError(...)`；`run_chrome.mjs` 亦强校验 `asr_end` 的 `asr_backend` 回执。 | 任何新 ASR/声纹资产接入时，同步扩展 `asset_receipt.py` 的指纹清单与 `asr_key` 角色映射，严守 `AGENTS.md` 第 3 条零假绿原则。 |
| **Low** | **F12 · 代码行号偏移与 MOSS 解码循环缺异步取消点** | 引用的 `app.py` / `local_pipeline.py` 行号偏移 30–500 行；未设计 `cancel_event` 透传。 | `luoji12103` 的 `moss_runtime.py` 与 `draft_verify.py` 无任何 `cancel_event` 检查，拖动/切源时无法中止 80-call 解码，会拖慢旧会话释放并引发新连接 `busy`。 | 校正所有锚点至当前工作树精确函数/行号；在 MOSS prefill 分块与每步 draft verify 循环内强制检查 `cancel_event.is_set()`。 |

---

## 2. 总体优化架构与五大探索方向优先级矩阵

基于本仓库 **12-19 最新实测结论**（`NeMo-v2 ANE` 计算仅占慢句总耗时 `7.2%`，分段等待占 `67.4%`，45m 掉帧已达 `+0.086 pp`，核心短板在**多人叠声/强 BGM 漏字、无说话人线索导致省略主语错译、同音专名错词、以及强切等待尾延迟**），后续演进不应搞“一刀切替换”，而应构建 **“高速低延迟默认档（`m1-pro-nemo-hymt3` 持续增强） + 多人复杂声场高精档（`m1-pro-moss-hymt3` 门禁准入）”** 双轨架构，并把可复用的声纹、极速预览与评测基建下沉为公共层。

### 2.1 五大方向优先级排序总表

| 优先级 | 方向代号与名称 | 解决的核心痛点 | 硬件分工（M1 Pro） | 前置依赖 / 阻塞项 | 预期核心收益与止损门限 | 建议工期 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0（已完成 `a9deb78`）** | **主栈收口、64ms 强切前瞻预计算与 320ms 上限右上下文去重闭环** | 慢句 67.4% 分段等待尾延迟；强切边界吞字/错词（`冷凍庫→劣等感`）及跨句首字重复；评测门禁缺口 | `NeMo ANE` + `AMX CPU` ‖ `Hy-MT3 Metal`（零新增内存） | **已落地并实机验证** | EP01 `opening120` `15/15` 预计算命中（`release_to_asr_ms` 中位 `9.4 ms`）；120s Chrome `15/15` 命中（`0.11 ms`），`31/31` 唯一终态，`unit_end→final_dom` P50/P95 `682.2/1807.1 ms`；seg 24 恢复 `劣等感`、seg 25 去重首字 `感`。 | **已完成** |
| **P1（已合入 `858140b` / `a9deb78` / `1c8e653`）** | **13 MB `WeSpeaker` CPU 声纹解耦接入 + 说话人/动态术语感知 `Hy-MT3`** | 日语省略主语与多人对话换人导致翻译主客颠倒；静态术语表污染上下文 | `WeSpeaker` 走 **CPU CoreML**（实测中位 `7.32 ms`/句，零 GPU）‖ `Hy-MT3 Metal` | **代码与门禁已闭环；默认 `pass_speaker=false`** | `check_mt_cache.py` 默认 `18/18`、`--pass-speaker` `23/23` 全 `PASS` 且零泄漏；待真实 VAD 切段多人盲评净胜后再灰度。 | **代码完成 / 待盲评** |
| **P2** | **Apple 原生 `TranslationSession` 极速预览 + `SpeechTranscriber (ja_JP)` 流式对标** | 说话期间 `draft` 预览抢占 Metal GPU 且首有效中文出现偏慢；缺系统级日语流式 ASR 对照 | Apple 系统服务（ANE/系统池，实测 P95 `65–75 ms`，**零 MLX Metal 争用**） | `macOS 26.7.2` 已验证 `ja_JP` 与 `ja→zh-Hans` 已安装（**现即可做**） | 预览 MT 延迟从 `~190 ms` 压至 `~55 ms`，说话期 Metal GPU 占空比降 `30%–40%`；1 天摸清 Apple 原生流式日语 ASR 真实底牌。 | **1.5–2 天** |
| **P3** | **`MOSS-Transcribe-Diarize 0.9B`（ANE 编码 + MLX 4-bit FP16 解码）可选质量档** | 动漫/综艺/多人叠声/强 BGM 场景高漏字（EP01 2,117 漏字、卡拉 OK 36.6% CER）及句内多说话人分离与热词 | Whisper 走 **CoreML ANE**（`asr_pool` 纯 NumPy），Qwen3-0.6B + Hy-MT3 走 **单线程 `mt_pool` Metal 串行** | **须先过 `G-MOSS-0` 离线三方编码器日语 CER 门禁**（`macOS 26.7.2` 现即可做） | 作为 `opt_in_quality` 档上线：目标多人叠声/EP01 漏字减半（CER `< 18%`），`unit_end→final_dom` P95 `≤ 1,500 ms`，45m 掉帧增量 `≤ 1.000 pp`。 | **门禁 1 天 + 落地 3–4 天** |
| **P4** | **macOS 27 全 ANE `CoreAI` 解码 + 日语短窗编码器蒸馏（及同传前沿跟踪）** | 彻底消除 P3 中 Qwen3-0.6B 对 Metal GPU 的占用，根除长时高负载热降频与掉帧风险 | Whisper (CoreML) + Qwen3-0.6B (CoreAI INT8) **100% 走 ANE**，`Hy-MT3` 100% 独占 Metal | **硬阻塞于宿主升级 `macOS 27`**（日语短窗蒸馏可在 P3 按需提前执行） | ASR+Diarization 彻底零 Metal GPU，服务端总 RSS 稳态 `~3.5 GiB`。条件未就绪前不在 `engine/src/` 写入死代码。 | **升级 OS 后 4–5 天** |

```mermaid
flowchart TD
  P0["P0 · 主栈收口与边界止血 (1.5~2d)<br/>1. 冻结 12-19 懒加载/cancel终态/vForce解码器<br/>2. 评测门禁补洞 (30s空块分母 + 分档首有效)<br/>3. 64ms强切空闲预计算 + 160ms右音频复核防重字"] --> P1

  P1["P1 · 声纹解耦与说话人感知 MT (2~3d)<br/>1. 原生 CoreML(.cpuOnly) + Kaldi Fbank 接入 13MB WeSpeaker<br/>2. NeMo 主栈即刻获得跨窗稳定 [S01]/[S02]<br/>3. Hy-MT3 [Sxx]前缀 + user尾动态命中术语 + _clean_output全剥离"] --> P2
  P1 --> G0

  P2["P2 · Apple 原生极速预览与流式对标 (1.5~2d)<br/>1. Swift XPC/常驻子进程封装 TranslationSession (P95 65ms)<br/>2. Apple 跑 preview + Hy-MT3 跑 final AB盲评<br/>3. SpeechTranscriber (ja_JP) 64ms 1x 回放横评"]

  G0{"G-MOSS-0 离线日语验真门禁 (1d)<br/>EP01 + Dev60叠声 + 外片<br/>对比: 30s原版enc vs 未蒸馏whisper-800 vs 中英蒸馏enc_win"}
  G0 -- "whisper-800 或 30s enc 达标<br/>(CER较NeMo降>=5pp 且无严重罗马音)" --> P3
  G0 -- "短窗失真大但 30s enc 显著胜出" --> DISTILL["用 train/distill_enc.py (MPS + macOS15)<br/>混入 ReazonSpeech/CV-ja 蒸馏 enc_win_ja"] --> P3
  G0 -- "30s 原版在日语叠声亦无优势" --> STOP_MOSS["止损归档 MOSS 路线<br/>集中资源深挖主栈 + P2"]

  P3["P3 · MOSS ane_mlx 独立质量档落地 (3~4d)<br/>1. BF16->FP16 + 剥离550MB冗余Whisper权重<br/>2. 原生 libmoss_coreml.dylib 加载 .mlmodelc (零coremltools入侵.venv)<br/>3. VAD停顿快提 + 长句滑动窗 + AlignedDraft/80-call/hearAlone/stuck<br/>4. 网关非递减 end_sample 钳位 + asset_receipt.py 适配"] --> P4

  P4["P4 · macOS 27 全 ANE CoreAI 演进 (条件触发)<br/>升级 macOS 27 后经 Swift MossKit C-ABI 接入 cai_i8_shared + embed.i8<br/>实现 ASR 100% 零 Metal GPU"]
```

---

## 3. 各优先级方向详细可执行开发方案

---

### 3.1 【P0】现有主栈收口、64ms 强切前瞻预计算与 160ms 右上下文去重闭环

#### 3.1.1 改造目标与既有证据
1. **评测门禁先行止漏（对齐 `AGENTS.md` 第 3 条）**：
   - 修复 `p0/stage8_eval/bench_mt.py:182` 中 30s 块聚合跳过空 ASR 块的问题：按金标有声参考块预先冻结分母（EP01 为 89 块），整块漏识别保留在 `delivered` 分母中计零分。
   - 修复 `p0/stage8_eval/acceptance.py:102-160` 中 `_eval_g2_latency_and_availability` 对 `default_latency`（首有效 P50/P95 均须快 `≥ 20%`）与 `default_quality` / `opt_in_quality` 首有效退化上限的精确分支核验，并用「首有效缺测」「整块漏译」「更快且关键错误持平」三组单测锁定。
2. **64ms 强切前瞻空闲预计算（Speculative Valley Pre-ASR）**：
   - `p0/perf_probe/probe_valley_lookahead.py` 已在 7 部作品 198 个正式分段中验证：在固定 64 ms 包下，当 `_SmartSegmenter` 距 `max_segment_samples (2.8s)` 仅差 1 个包时，提前预测的 `energy_valley` 切点与下一包正式放行的 `72/72` 份 PCM SHA-256 及 `dedup_before_sample` **100% 一致**；仅在流提前终止时失配。
   - **安全落地机制（不改变任何外部切点与终态语义）**：
     - 在 `_SmartSegmenter`（`local_pipeline.py:322`）新增只读方法 `peek_prospective_valley_cut() -> _EmittedChunk | None`（仅读取已到达缓冲，不推进 `_burst_cut_sample` 与 `_last_emitted_end`）。
     - 在 `LocalSession._run_ane_asr()` 空闲（`not self._asr_queue`）且存在 prospective chunk 时，用独立 `draft_cancel` 事件预先跑完 ANE 编码+解码并缓存 `(pcm_sha256_or_span, prev_watermark, result_text, decode_meta)`。
     - 下一包 `accept_pcm` 正式触发 `vad_released` 时，若 `(start_sample, end_sample, dedup_before_sample)` 与缓存严格一致且会话未取消，**直接复用缓存结果并立即送入 `_mt_queue`**（把强切段在放行时刻的 ASR 耗时从 `~50–85 ms` 压至 **`0 ms`**）；若流恰在此包结束导致走 `vad_natural` 失配，直接丢弃预计算缓存，零副作用。
3. **160ms 已到达右侧音频边界复核 + 跨句首字防重**：
   - 12-19 实测（`docs/live_video_translate_reset_right_context_2026-12-19.md`）已证明：对 `energy_valley` 强切段取已到达缓冲中的 `160 ms`（2 帧）右侧音频复核（仅当两读均非空、共享原生 token 前缀、发生真实替换且分歧点距句末 `≥ 2` 帧时采用右读，输出 token 仍严格截断在 `end_before_sample = item.end_sample`），可将「このままだと冷凍庫」精准救回「このままだと劣等感」（等待新音频 `0 ms`，额外 ANE 耗时 `46 ms`），同时拒绝「うん行くよ私運」的越界污染。
   - **补齐唯一遗留缺陷**：右读救回「劣等感」后，下一句重叠窗口在原水位下仍以「感で…」开头。在 `_commit_asr_watermark()` 中，当采用右读替换了句末词时，记录该替换词的末字符与 `item.end_sample` 锚点；下一紧邻重叠段（`dedup_before_sample == prev_item.end_sample`）若首 token 发射帧落在 `[dedup_before_sample - 1280, dedup_before_sample + 1280]`（`±80 ms` 跨界区）且首字符与上一句右读新增末字符相同，精确剥离该跨界单字（同时保留相隔 `772 ms` 独立发声「ん」的反例测试不误删）。

#### 3.1.2 P0 验收判据
- `PYTHONPATH=.:engine/src engine/.venv/bin/python -m pytest -q engine/tests p0/stage8_eval/tests p0/p2/tests p0/local_streaming` 全绿；
- `npm --prefix extension test && npm --prefix extension run typecheck` 全绿；
- `probe_valley_lookahead.py` 7 片 72 次强切命中与 2 个停播反例单测全过；
- EP01 保护集中「劣等感（无冰柜且下句不重出『感』）」「行くよ私も + 運転」「772 ms 双『ん』」「6500/6825 日元」「27.5s 纯配乐零幻觉」全部同时通过。

---

### 3.2 【P1】13 MB `WeSpeaker` CPU 声纹解耦接入 + 说话人/动态术语感知 `Hy-MT3`

> **核心架构洞察**：`luokelabs` 最具普适工程价值的产出并非受限于 macOS 27 的 CoreAI 解码器，而是验证了 **13 MB `WeSpeaker ResNet34-LM`（CoreML `.cpuOnly`）+ 跨窗声纹规则** 能在数毫秒 CPU 时间内稳定区分最多 8 名说话人。将它做成 `subtitle_service` 的**独立公共声纹组件（`SpeakerIdentityTracker`）**，`m1-pro-nemo-hymt3` 无需更换 ASR 即可立刻获得 `[S01]/[S02]` 说话人标签，后续 P3 的 MOSS 也能直接复用同一套二级声纹合并器！

#### 3.2.1 原生 CoreML 声纹桥与 Kaldi Fbank 前端（零 `coremltools` 依赖）
1. **模型资产与许可证**：
   - 从 `luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE` 获取 `ane/speaker.mlmodelc`（约 `13 MB`，WeSpeaker ResNet34-LM，CC BY 4.0，置于 `.model-cache/wespeaker/speaker.mlmodelc` 并在 `asset_receipt.py` 登记目录哈希）。
2. **原生调用路径（扩展 `engine/native/nemo_ane.mm` 或独立 `engine/native/speaker_coreml.mm` → `.model-cache/wespeaker/libspeaker_coreml.dylib`）**：
   - 编译命令与 `scripts/setup_nemo_ane.sh` 完全一致：
     ```bash
     clang++ -O3 -std=c++20 -fobjc-arc -shared \
       -framework Foundation -framework CoreML -framework Accelerate \
       engine/native/speaker_coreml.mm -o .model-cache/wespeaker/libspeaker_coreml.dylib
     ```
   - **严格对齐 `Voice.swift:12-56` 的 Kaldi Fbank + CMN 特征计算**（可在 C++/Accelerate vDSP 或 NumPy 中实现，单句 2s 音频耗时 `< 0.4 ms`）：
     - 输入：16 kHz 单声道 `float32` 语音 `x`（去除了左右重叠区与静音两端，长度至少满足 `T = 1 + (N - 400) // 160 >= 25` 帧，即 `≥ 425 ms`）；
     - 幅度缩放：`s = x * 32768.0`；
     - 逐帧（窗长 `400` 样本 = 25 ms，帧移 `160` 样本 = 10 ms）：**先减本帧直流均值**，再做 `0.97` 预加重（`f[i] -= 0.97 * f[i-1]`，`f[0] *= 0.03`），乘周期/对称对齐的 Hamming 窗（`0.54 - 0.46 * cos(2πn / 399)`），零填充至 `nfft = 512`；
     - 功率谱投影至 `80` 维 `[20 Hz, 8000 Hz]` Kaldi Mel 三角滤波器组，取自然对数 `ln(max(e, 1.1920929e-7))`，并**沿时间维 `T` 减去每个频带的均值（CMN）**，输出形状 `[1, T, 80]` (`float32`)；
     - CoreML 配置强制 `config.computeUnits = MLComputeUnitsCPUOnly`（完全不触碰 Metal GPU 与 ANE 编译锁），读取输出 `embs` (`[1, 256]`) 并做 L2 单位化（校验 `std::isfinite`）。

#### 3.2.2 说话人追踪状态机（`engine/src/subtitle_service/speaker_tracker.py`）
移植并适配 `Voice.swift:70-168` 经真实多人语音验证的判别参数：
- **容量与阈值**：最多 `max_speakers = 8`；归并余弦阈值 `join_cos = 0.60`，抢占边际 `margin = 0.15`，分裂上界 `split_cos = 0.50`，孤立短句兜底 `loose_cos = 0.30`；
- **防短促应答分裂铁律**：
  - 有效纯净语音累计 `< 1.5 s`（`sure_s = 1.5`）的片段（如「うん」「はい」「えっ」）**严禁创立新说话人槽位**；若已有声纹池，按最高余弦相似度（`>= 0.30`）暂归已知人或沿用上句无停顿同人，若低于 `0.30` 则暂不打标（`speaker = None`），绝不强行编造错误标签误导 MT；
  - 仅当某槽位累计纯净语音 `>= 1.5 s` 且当前句连续无重叠语音 `>= 2.2 s`（`apart_s = 2.2`）且余弦 `< 0.50` 时，才允许判定换人；
  - 声纹质心更新权重 `w = min(clean_duration_s, 10.0)`；会话超过 `60 s` 无语音或 `new_session()` 时重置会话声纹池。

#### 3.2.3 说话人标签与动态命中术语向 `HyMt3Translator` 的零缓存污染注入
1. **`RecognizedSegment` 扩展（`local_pipeline.py:198`）**：
   ```python
   @dataclass(frozen=True)
   class RecognizedSegment:
       segment_id: int
       start_sample: int
       end_sample: int
       text_ja: str
       speaker: str | None = None
   ```
2. **输入格式化与 Rolling KV 100% 兼容**：
   - 在 `MtConfig`（`config.py:51`）新增可选配置：
     ```python
     pass_speaker: bool = False
     glossary: dict[str, str] = Field(default_factory=dict)  # 源日文词 -> 目标中文译名
     ```
   - 构造送入 `translator.translate()` / `translate_draft()` 的 `effective_text_ja`：
     - 若 `pass_speaker and segment.speaker`：前置 `f"[{segment.speaker}] "`；
     - 若 `glossary` 非空：**仅筛选 `src_term in segment.text_ja` 精确命中的词条**（最多取按长度降序前 3 条，避免子串冗余），以 `f"\n（术语：{src}={dst}）"` 拼在当前句 `effective_text_ja` 末尾！
   - **为什么这样设计最优？**
     - `SYSTEM_PROMPT` 保持静态不变，`_prefix_ids` 永不失效；
     - `effective_text_ja` 原样存入 `session.history` 的 `prev_ja`，`mt_cache_contract.py` 的 `canonical_messages()` 与 `reconcile_cache_ledger()` **一行不改即可保持 100% token 级账本等价**；
     - 未命中术语的普通句子零额外 token、零张冠李戴幻觉（彻底规避 12-18 全量静态术语表把「遥」译成「麻美」的缺陷）！
3. **`SYSTEM_PROMPT` 规则与全出口防御剥离**：
   - 当 `pass_speaker=True` 时，`HyMt3Translator` 使用带说话人规则的静态系统提示词（初始化时固定）：
     > 规则 4：输入中的 `[S01]`、`[S02]` 等标签仅代表不同说话人，用于结合前文推断省略主语与对话关系；只输出纯中文台词，严禁在译文中保留 `[S01]` 等标签或“（术语：…）”附注。
   - 在 `Qwen3Translator._clean_output(raw: str)`（`local_pipeline.py:1600`）统一增加标签剥离：
     ```python
     raw = re.sub(r"(?:^|(?<=\n))\s*(?:\[S\d+\]\s*)+", "", raw)
     raw = re.sub(r"（术语：[^）]*）", "", raw).strip()
     ```
     由于 `on_delta`、`translate`、`repair` 与 `translate_draft` 全部经过 `_clean_output()`，可确保流式 delta 与终稿均无 `[S01]` 泄漏，且不触发 `preview_guard.ts` 长度回缩闪烁。
   - **强制门禁**：上线前必须运行 `p0/stage8_eval/check_mt_cache.py` 验证新 `SYSTEM_PROMPT` + `[S01]` 历史滚动下 `18+` 用例 cached vs fresh 等价，并在 66 句开发集 + 18 难例 + 8 保护例上盲评不回退。

---

### 3.3 【P2】Apple 原生 `TranslationSession` 极速预览 + `SpeechTranscriber (ja_JP)` 流式对标

#### 3.3.1 混合双 MT 预览架构（Apple `TranslationSession` 预览 + `Hy-MT3` 定稿）
- **实测依据**：本仓库 12-19 在本机 M1 Pro 上实测 `p0/apple-translation.swift`（80/80 通过 `validate_zh_caption()`），完整句子翻译延迟 **P50 `47.3–49.9 ms`、P95 `64.7–75.3 ms`**（比 `Hy-MT3` 快 `3.5–4×`，且完全不占用本进程的 `mt_pool` Metal GPU 队列！）。其唯一弱点是单句无上下文时施受关系不如 `Hy-MT3`（干净轨关键错误 `10/40 vs 7/40`）。
- **扬长避短的组合设计**：
  - 将 `p0/apple-translation.swift` 改造为长驻 stdin/stdout JSONL 守护子进程（`engine/native/apple_mt_helper.swift`，启动时预热一次 `TranslationSession`，单次 IPC + 推理 `< 60 ms`）；
  - 在 `MtConfig` 增加实验开关 `preview_provider: Literal["same", "apple_system", "off"] = "same"`；
  - 当 `preview_provider == "apple_system"` 时：
    - `_DraftSnapshot` 产出的 `draft_ja` **不再进入 `mt_pool` 抢占 Metal GPU，也不再对 `HyMt3Translator._prompt_cache` 做 sync + trim**，而是直接交由 `vad_pool` / 异步管道调用 `apple_mt_helper` 生成 `CaptionDelta(kind="preview")`；
    - 句末 `RecognizedSegment` 定稿时，由 `mt_pool` 独占运行带 4 轮上下文与 `[S01]` 标签的 `Hy-MT3-1.8B` 产出高质量 `Caption` 终稿！
  - **停止条件**：在 EP01 120s 与 AXIES 上对比 `preview_provider="same"` vs `"apple_system"`：要求 `utterance_first_useful_dom` P50/P95 改善 `≥ 120 ms`，且预览→终稿的关键事实翻转率不高于现行基线，否则保持 `"same"`。

#### 3.3.2 Apple `SpeechTranscriber (ja_JP)` 64ms 1× 流式对标探针
- 编写独立只读探针 `p0/perf_probe/probe_apple_speech_ja.swift`（不侵入 `engine/`），读取与 12-19 完全相同的 EP01 120s、书店（含「本を注文」「6,500/6,825円」）、长崎（含「葉」「熱線」）、AXIES 的 64 ms PCM 流，记录：
  - 暂态首字时刻、定稿时刻、整机 CPU/RSS；
  - 同音词与重叠对白 `diagnostic_raw / valid_only / delivered` CER。
- **决策分流**：若 `SpeechTranscriber (ja_JP)` 在常规对话同音字上显著优于 NeMo-v2 且定稿延迟 `< 600 ms`，可纳入低延迟档候选 ASR；若在叠声/动漫 BGM 下同样漏字严重，则确认复杂声场唯一主攻路线为 P3 的 `MOSS-Transcribe-Diarize`。

---

### 3.4 【P3】`MOSS-Transcribe-Diarize 0.9B`（ANE 编码 + MLX 4-bit FP16 解码）可选质量档

> **定位声明**：`MOSS-Transcribe-Diarize` 采用 24 层 Whisper-Medium + 28 层 Qwen3-0.6B 自回归生成 `[start][Sxx]text[end]`，其单次解码计算量天然是 `NeMo-v2`（45 ms）的 `4–7×`。因此它**绝不强行覆盖 `m1-pro-nemo-hymt3` 默认实时档**，而是作为 **`opt_in_quality` 档（`m1-pro-moss-hymt3`，适用多人日剧、综艺、访谈、高叠声动漫）** 严格按门禁准入。

#### 3.4.1 阶段 P3-A：零侵入离线验真门禁 `G-MOSS-0`（必做前置，1 天）
在向 `engine/` 写任何业务代码前，在隔离虚拟环境 `.model-cache/moss-probe-venv`（安装 `coremltools==9.0`、`mlx==0.32.4`、`mlx-lm==0.31.3`，不触碰生产 `engine/.venv`）执行 `p0/perf_probe/probe_moss_ja_gate.py`：

1. **离线权重预处理（`scripts/setup_moss_mlx_fp16.py`）**：
   - 将 `luoji12103/MOSS-Transcribe-Diarize-MLX-4bit` 中残留的 BF16 张量（`vq_adaptor`、`embed_tokens`、LayerNorm 及 4-bit `scales/biases`）一次性转为 `float16`（本机 M1 Pro 实测 prefill 提速 `21.9%`），校验零 BF16 残留；
   - 生成两份包：完整包（供 30s MLX 编码对照）与 `--strip-whisper-encoder` 精简包（剥离 ~550 MB `model.whisper_encoder.*`，仅 `~365 MB`，供 ANE 驱动使用）；
   - 用本机 `xcrun coremlcompiler compile` 将 `whisper-800.mlpackage` 与 `luokelabs` 的 `enc.mlmodelc`（30s 原版）准备好。
2. **三方编码器日语声学对照实验（回答 F2 的核心疑问）**：
   在 **Dev60（含多人卡拉 OK 叠声组）+ EP01 前 300s（83 单元）+ 书店/长崎/AXIES + EP01 27.5s 纯配乐** 上同台测量：
   - **Arm 1（声学上限）**：30s 原版编码器（零截断失真）+ MLX 4-bit FP16 Qwen3-0.6B；
   - **Arm 2（`luoji12103` 短块）**：`whisper-800.mlmodelc`（`4800 ms` 主块 + `1600 ms` 左上下文 + `320 ms` 右上下文）；
   - **Arm 3（`luokelabs` 中英蒸馏短窗）**：`enc_win.mlmodelc`（`w8` / `w20` INT8）。
3. **`G-MOSS-0` 准入与分流判据**：
   - **通过条件**：至少一个 ANE 编码器臂在 Dev60 叠声组与 EP01 300s 上的 `CER` 较现役 `NeMo-v2`（`33.41%` / `21.37%`）**下降 `≥ 5.0 pp`（或漏字减少 `≥ 35%`）**，纯配乐幻觉上屏为 `0`，且 M1 Pro 单次流式 tick 计算耗时 P95 `≤ 450 ms`。
   - **若 Arm 1 达标但 Arm 2 & Arm 3 因 8s 截断/中英偏置退化 `> 3 pp`**：要么直接采用 `enc.mlmodelc`（30s 编码器在 M1 Pro ANE 上单次约 `200–260 ms`，配合 15s 滑窗完全可跑 `750–1000 ms` tick），要么调用 `luokelabs/train/distill_enc.py`（PyTorch MPS + `ct.target.macOS15`）加入 3 小时 ReazonSpeech / Common Voice `ja` 语料蒸馏 `enc_win_ja.mlmodelc`（约半天训练），再进入阶段 P3-B。
   - **若连 Arm 1（30s 原版上限）在日语影视上都不优于 `NeMo-v2`**：**立即止损终止 P3/P4 MOSS 接入**，不向 `engine/` 引入任何冗余代码！

#### 3.4.2 阶段 P3-B：生产级原生 CoreML 桥与严格线程隔离架构（`G-MOSS-0` 通过后执行）
1. **原生 C-ABI CoreML 编码桥（`engine/native/moss_coreml.mm` → `.model-cache/moss/libmoss_coreml.dylib`）**：
   - 复用 `nemo_ane.mm` 的成熟模式：启动时以 `MLComputeUnitsCPUAndNeuralEngine` 加载预编译的 `.mlmodelc`（若多窗口 `enc_win_ja.mlmodelc` 则按 `[8, 20, 30]` 全分桶空跑一次预热，防止中途编译卡顿 10s+），严格校验输出 `MLMultiArray` 的 rank、shape、dtype（`Float16`/`Float32`）、strides 与 `std::isfinite`；
   - **优势**：`engine/pyproject.toml` **无需引入 `coremltools` 或 `torch`**，彻底杜绝与 `numpy==2.5.4` 的依赖冲突。
2. **三线程池严格无锁/单 Metal 线程分工**：
   - `vad_pool`：运行 `SileroSpeechGate`（逐 64 ms 帧更新语音概率与连续静音时长，彻底淘汰 `moss_stream.py` 脆弱的 `-45 dBFS` 固定能量门限）并维护环形 PCM 缓冲；
   - `asr_pool`：**仅运行纯 NumPy `WindowedMel`（复用未变帧 STFT）+ `libmoss_coreml.dylib` ANE 推理 + P1 的 `WeSpeaker` CPU 声纹提取**，产出纯 `np.ndarray (float16)` 编码块特征放入无锁投递槽（最新窗口覆盖未消费旧 tick，天然防积压）；**`moss_asr.py` 在 `asr_pool` 路径中严禁调用任何 `mlx.core` API**；
   - `mt_pool`（全局唯一 Metal GPU 线程）：按严格优先级串行调度：
     1. **最高优先级**：已确认句段的 `HyMt3Translator.translate()`（带 `on_delta` 流式中文）；
     2. **次优先级**：MOSS `vq_adaptor` + `AudioPrefixKV` + Qwen3-0.6B 4-bit FP16 窗口解码（含 `cancel_event` 每步中断检查；窗口剪枝后执行 `mx.set_cache_limit(512 * 1024 * 1024)`）；
     3. **最低优先级**：当且仅当上述队列全空且 `preview_provider != "apple_system"` 时，执行单条活跃草稿的预览翻译。

#### 3.4.3 面向 Stage 8 延迟门禁与日语防崩坏的流式状态机（`engine/src/subtitle_service/moss_asr.py`）
融合 `luoji12103` 与 `luokelabs` 精华并修正 F1/F4/F7/F8 四大缺陷：
1. **VAD 停顿快提 + 长句滑动窗双模触发（攻克 `1,500 ms` 终稿门限）**：
   - **静音门控跳过**：`SileroSpeechGate` 未检出语音期间完全跳过 tick 解码（`0%` ANE/GPU 空转）；
   - **短句停顿快提（Fast-Endpoint Commit）**：当活跃语音段结束后 `SileroSpeechGate` 连续非语音达 `280 ms`（约 4–5 个 64 ms 帧），立即触发一次窗口终态解码，将该静音点之前的完整句段**直接确认为 `final` 提交给 `Hy-MT3`**（无需再多等下一个 `500–750 ms` tick 的 `LocalAgreement-2`！可将常规短句 `unit_end → final_dom` P50 从 `~1.6 s` 压缩至 **`~0.75–0.95 s`**）；
   - **长连续对白 / 多人叠声滑窗（Sliding Agreement Commit）**：连续说话超 `2.5 s` 无停顿时，按 `moss_step_ms = 750`（可调 `500–1000 ms`）解码；对窗口末端 `> 1.0 s` 之前且连续 2 次 tick 满足 `same_turn` 的句段，或距窗口末端 `> 6.0 s` 的已稳定旧行直接冻结提交并前移窗口起点（保留 `240 ms` 前导语音与 `carried` 跨窗声纹锚点）。
2. **四大日语流式护栏（忠实还原并增强 `luokelabs` `Moss.swift`）**：
   - **`AlignedDraft` Token-ID 缓存与时间戳微抖动容忍**：草稿全程以 `list[int]` 缓存（绝不重 tokenize 文本以免在 `][S` 边界断裂）；验证时若预测数字 token 与草稿在同一时间戳末位差 `0.01 s` 或十分位差 `1`（`Mark.close`），直接采纳草稿数字免去重算分叉；失配后先按最近非数字 token 锚点跳转，再退回 24-token 局部编辑距离重对齐；
   - **80-call 改写熔断**：单次非终态 tick 解码步数达 `max_decode_calls = 80` 且尚未追平旧草稿时，立即锁定 `window_secs - 6.0s` 之前的旧行 token（`kept`），仅从该位置往后解码最新词，杜绝全窗改写卡死 5–9 秒；
   - **`stuck` 周期复读检测**：未闭合尾行超 `200` token、尾部 `>= 40` token 出现周期 `1..24` 的 8 次重复、或连续 `>= 3` 行相同无意义符号 / `>= 8` 行相同词组时立即截断，回退至失控点前的上次有效片段；
   - **日语罗马音异常隔离重听（`fix_romaji_script`）**：当已闭合句段无任何假名/汉字、含 `>= 10` 个拉丁字母且非合法常见英文短语（如出现 `"Konnichiwa"`、`"Arigatou"` 等元音高占比罗马音特征）时，切出该句 `[start - 0.1s, end + 0.1s]` 原始 PCM 清空前文上下文单独调用一次无草稿解码，若重听结果恢复假名/汉字则替换，否则被后续 `Silero` / `_has_meaningful_ja` 安全过滤；纯声学事件标记（如 `[音楽]`、`[笑声]`、`[拍手]`）剥离后无有效日文语义字符则直接丢弃不送 MT。
3. **热词规范拼接（修正 F1）**：
   - Prompt 模板固定为：
     `prompt = DEFAULT_PROMPT if not hotwords else f"{DEFAULT_PROMPT}热词提示：{', '.join(hotwords[:20])}"`
   - 位于 `<|audio_end|>\n` 之后，配置校验限制 `len(hotwords) <= 20` 且总字符 `<= 200`。
4. **网关水位对齐与单活跃 `seq` 生命周期适配（修正 F4，严守 `AGENTS.md` 第 1 条）**：
   - 维护会话级 `_gateway_committed_end_sample: int = 0`；
   - 当同一批次确认两个高度重叠的不同说话人短句（重叠率 `> 0.4` 且合并后日文 `<= 36` 字）时，合并为单条双行对话 `"[S01] ...\n[S02] ..."` 一次送译，既让 `Hy-MT3` 看清两人交锋语境，又省去一次 MT 调用；
   - 对逐条提交的句段，将其样本区间映射为：
     ```python
     emit_end = max(self._gateway_committed_end_sample, min(accepted_samples, raw_end_sample))
     emit_start = min(max(0, raw_start_sample), max(0, emit_end - 1))
     ```
     当 `accepted_samples == 0` 或 `emit_end <= emit_start` 时推迟至下一帧或丢弃；提交成功后更新 `_gateway_committed_end_sample = emit_end`，**100% 消除 `app.py:237` 的 `adapter_unaligned` 误杀**；
   - 流式预览每次最多绑定 **当前最早未确认的 1 个句段** 发出 `CaptionDelta(kind="preview")`，若下一 tick 该段在静音/护栏过滤后变为空且无后续待提文本，显式发出 `CaptionDiscard(reason="asr_empty")` 终结该 `seq`。

#### 3.4.4 精确模块改动清单（仅在 `G-MOSS-0` 通过后落入 `engine/` 与 `p0/`）
1. `scripts/setup_moss_mlx_fp16.py` + `scripts/setup_moss_coreml.sh`：离线 BF16→FP16 转换、剥离冗余 Whisper 权重、`xcrun coremlcompiler` 编译 `.mlmodelc` 与编译 `libmoss_coreml.dylib`。
2. `engine/native/moss_coreml.mm`：轻量 CoreML `.mlmodelc` C-ABI 推理桥（含 rank/shape/dtype/stride/`isfinite` 检查）。
3. `engine/src/subtitle_service/config.py`（`AsrConfig`，当前 L25-48）：
   - `type` 仅新增 `"moss_ane_mlx"`（**不预埋 `"moss_coreai_ane"`**）；
   - 新增 `model_dir`、`coreml_encoder_dir`、`wespeaker_model_dir`、`moss_step_ms`（默认 `750`）、`moss_window_ms`（默认 `15000`）、`moss_max_decode_calls`（默认 `80`）、`hotwords`（`max_length=20`）；`check_source` 校验安全相对目录名（禁止 `/`、`\`、`..`）。
4. `engine/src/subtitle_service/moss_asr.py`：`MossCoreMlBridge`、`AlignedDraft`、`MossStreamSession`（无跨线程 MLX 调用）。
5. `engine/src/subtitle_service/local_pipeline.py`：`LocalBackend`（L2131+）资产校验、15 GiB 磁盘余量告警与 `warmup()` 全分桶预热；`LocalSession`（L2248+）接入 `_run_moss_ane_frontend` (`asr_pool`) + `_run_moss_mlx_pipeline` (`mt_pool`) 及 `finish()` / `aclose()` 干净排空。
6. `p0/stage8_eval/asset_receipt.py`（L85+）：新增 `profile.asr.type == "moss_ane_mlx"` 的模型目录、`libmoss_coreml.dylib`、`.mlmodelc` 与 `speaker.mlmodelc` SHA-256 清单核验，映射 `asr_key = "moss-ane-mlx"`。
7. `engine/config/profiles.example.toml`：新增默认 `enabled = false` 的 `[profiles.m1-pro-moss-hymt3]` 示例配置。

---

### 3.5 【P4】macOS 27 全 ANE `CoreAI` 解码演进与前沿跟踪（严格条件触发）

- **触发门槛（三项同时满足才启动）**：
  1. 开发/目标运行机器已从 `macOS 26.7.2` 升级至 **`macOS 27+`**（实测 `/System/Library/Frameworks/CoreAI.framework` 可由 dyld 正常加载）；
  2. P3 已证明 MOSS 在日语多人复杂声场上的质量收益显著，值得长期维护；
  3. P3 在 45 分钟 Chrome 1080p/4K 压测中因 Qwen3-0.6B 与 `Hy-MT3` 共享 `mt_pool` Metal GPU 导致掉帧增量逼近或超过 `1.000 pp`。
- **正确技术路径（修正 `v2` 的 `moss_ane.py` 选型错误）**：
  - **直接复用 `luokelabs/swift/Sources/MossKit`（`CoreAIRun.swift` + `MossAne.swift`）编译为 macOS 原生动态库或常驻 helper**，直接加载 HuggingFace 已发布的 `cai_i8_shared/*.aimodel`（6 入口 `v1/v8/p64 × c1024/c2048` 共享 INT8 权重，`DS=128.0` 防 FP16 溢出）与 `embed.i8`（mmap 156 MB 行级 INT8 词表），并在加载前强制 `setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)`；**不走依赖外部 `anemll-forge` 与 311 MB `embed.f16` 的 `moss_ane.py`**；
  - 编码器侧必须使用 P3-A 蒸馏验证过的 **日语增强版 `enc_win_ja.mlmodelc`**（SmoothQuant `alpha=0.5` W8A8 或 W8A16，`x * sigmoid(1.5957691 * (x + 0.044715 * x^3))` 精确 GELU），补齐 `luokelabs` 原厂 `enc_win.mlmodelc` 仅有中英蒸馏语料的短板；
  - 在 `LocalSession` 中直接接入纯 `asr_pool` 异步并行调度（与现役 `_run_ane_asr` ‖ `_run_ane_mt_scheduler` 拓扑完全同构），使 `Hy-MT3-1.8B` 再次 100% 独占 Metal GPU。
- **同步技术雷达跟踪（只读评估，不提前写生产适配器）**：
  - `FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML`（核查日语支持度与长流标点稀疏问题）；
  - `Tencent/LIVoice-Simul-4B`（待社区或自研跑通 Apple Silicon 4-bit MLX 且总驻留内存压入 `< 4.0 GiB`、首字延迟 `< 1.8 s` 后再做离线探针）。

---

## 4. 统一验证门禁、零假绿红线与分阶段验收标准

所有方向的开发与晋级严格执行仓库 `AGENTS.md` 四条工程红线与 `p0/stage8_eval` 门禁：

| 门禁维度 | `default_quality` / `default_latency`（P0 / P1 / P2 主栈演进） | `opt_in_quality`（P3 / P4 MOSS 多人复杂声场档） | 验证工具与真源命令 |
| :--- | :--- | :--- | :--- |
| **G0 · 资产与环境回执** | 100% 匹配冻结 manifest、源码 SHA-256、模型/动态库 SHA-256；0 视频帧或缺 manifest 一律 `BLOCKED` | 同左（由扩展后的 `asset_receipt.py` 校验 `libmoss_coreml.dylib` 与 `.mlmodelc`） | `p0/stage8_eval/asset_receipt.py` · `run_chrome.mjs` |
| **G1 · Cue 终态与取消隔离** | 每个可见 `(session_id, epoch, seq)` 恰有一次合法终态（真实 EOS `caption` 或显式 `caption_discard`）；10m 20 次交互缺失/重复/旧会话重显全为 `0` | 同左（特别核查多说话人重叠钳位 `adapter_unaligned == 0`、拖动 `cancel` 在 `≤ 150 ms` 内中止 MOSS 解码） | `engine/tests/test_gateway_reset.py` · `p0/stage8_eval/aggregate.py` |
| **G2 · 端到端延迟与覆盖率** | 有效终稿覆盖 `≥ 98%`、2s 内终稿 `≥ 95%`；**`unit_end_to_final_dom` P95 `≤ 1,200 ms`**（实时档另要求首有效 P50/P95 快 `≥ 20%`） | 有效终稿覆盖 `≥ 98%`；**`unit_end_to_final_dom` P95 `≤ 1,500 ms`**，相对增幅 `≤ 300 ms` | `p0/stage8_eval/chrome_alignment.py` · `acceptance.py` |
| **G3 · 质量与幻觉（三层口径）** | 同报 `diagnostic_raw / valid_only / delivered`（固定分母，空单元计入分母）；保护集新增 E4/关键事实回退为 `0`；17 段 `213.68s` 纯 BGM 零非空 ASR | Dev60 叠声与 EP01 `delivered` CER 较 NeMo 降 `≥ 5 pp`（EP01 目标 `< 18%`），罗马音崩坏 `0` 例，纯 BGM 零非空上屏；说话人切换主语指代盲评净胜 | `p0/stage8_eval/score.py` · `bench_mt.py` · `check_mt_cache.py` |
| **G4 · 45 分钟 Chrome 长播资源** | 服务端峰值 RSS `≤ 3.0 GiB`、`swap_growth_mib == 0`、`max_memory_pressure == 1`；全段及 **30–45m 掉帧增量 `≤ +1.000 pp`** | 服务端峰值 RSS `≤ 4.3 GiB`、`swap_growth_mib == 0`、`max_memory_pressure == 1`；**30–45m 掉帧增量 `≤ +1.000 pp`**（不达标则调 `moss_step_ms=1000` 或结合 P2 Apple 预览卸载 GPU） | `p0/stage8_eval/analyze_soak.py` |
| **G5 · 测试真实性与对抗评审** | 零瘦 mock（打通真实 `on_delta`、真实 WS 与扩展 `preview_guard.ts`）、零本机绝对路径硬编码；提交前经独立只读对抗评审 | 同左 | `pytest` (250+ 用例) · `npm --prefix extension test` · `rg` 路径/密钥扫描 |

---

## 5. 推荐立即执行的近期排期（Actionable Next Steps）

1. **第 1 步（P0，1.5–2 天）**：补齐 `bench_mt.py` 30s 空块固定分母与 `acceptance.py` 分档首有效门禁单测；在 `local_pipeline.py` 落地 64 ms 强切空闲预计算（命中复用、失配无损丢弃）与 160 ms 右音频边界复核跨句去重，跑通全量 250+ Python 与 8 项扩展回归。
2. **第 2 步（P1，2–3 天）**：编译原生 `libspeaker_coreml.dylib`（`.cpuOnly` + Kaldi Fbank CMN）加载 13 MB `speaker.mlmodelc`，在 `m1-pro-nemo-hymt3` 主栈打通 `SpeakerIdentityTracker` → `[S01]` 前缀 + 源句命中动态术语附注 → `HyMt3Translator`（`_clean_output` 全出口剥离），通过 `check_mt_cache.py` 等价审计与多说话人盲评。
3. **第 3 步（P2 & P3-A 并行探针，1.5–2 天）**：
   - 在 `p0/` 运行 Apple `TranslationSession` 预览 + `Hy-MT3` 定稿双轨实验及 `SpeechTranscriber (ja_JP)` 64 ms 回放横评；
   - 在隔离 `.model-cache/moss-probe-venv` 运行 **`G-MOSS-0` 三方编码器（`30s enc` vs `whisper-800` vs `enc_win`）日语影视离线验真**，用真实 CER、漏字数和 M1 Pro tick 耗时决定是否推进 P3-B 生产集成及是否需要 MPS 蒸馏 `enc_win_ja.mlmodelc`。
4. **第 4 步（P3-B，条件准入后 3–4 天）**：仅在 `G-MOSS-0` 达标后落地 `libmoss_coreml.dylib` + `moss_asr.py`（严格 `asr_pool` ‖ `mt_pool` Metal 隔离、VAD 停顿快提 + 滑窗融合状态机、网关单调水位钳位与 `asset_receipt.py` 回执），完成 45 分钟 Chrome 四臂压测与未见剧集（Holdout）终审。

---

## 6. 2026-12-24 进度回填、外部项目核实（`cohere-asr-mlx` / `tiny-phone-vad`）与 `C01` 实测修订

### 6.1 当前主干基线（`main @ 4628d1e` + 本次 `mx.set_cache_limit`）

- **P0 已完成并实机验证**（`a9deb78`）：推测能量谷 ASR（`_spec_gen` + 独立取消事件，仅 `_run_ane_asr`）、`right_context.py`（上限 `5,120` 样本 = `320 ms`，EP01 seg 24 实测用 `250 ms` 恢复 `冷凍庫→劣等感`、seg 25 去重 `感`）；120s Chrome `26/26` 可见、`31/31` 唯一终态、`15/15` 推测命中（`0.11 ms`）、`swap_growth_mib=0.0`、`pressure=1`。
- **P1 代码与门禁已闭环**（`858140b` / `a9deb78` / `1c8e653`）：CPU-only `WeSpeaker` CoreML 桥（`speaker_coreml.mm`，`hamming + per-bin CMN` 与 Python 参考最大误差 `0.000224`）、`SpeakerIdentityTracker`（`threading.Lock` 保护 + 质心防污染）、`MtConfig` 校验与 `Hy-MT3` 独立 `SPEAKER_PROMPT_RULE` / `GLOSSARY_PROMPT_RULE`、全出口 `_clean_output(..., streaming=bool)` 及 `asset_receipt.py` 双向 dylib+模型哈希强校验。**实测限制**：`tufs-bookstore` 固定标注框（含数秒底噪停顿且 `0.00s` 无缝衔接）下 `speaker_count=3`，默认保持 `pass_speaker = false`，待真实 VAD 切段盲评确认净收益再灰度。
- **P1.5（已完成）MLX Metal Cache 上限治理**：核查发现此前仅未启用的 `Qwen3AsrRecognizer` 设置了 `1 GiB` 缓存上限，现役 `HyMt3Translator`（继承 `Qwen3Translator`）未显式限制。现已在 `Qwen3Translator.__init__` 显式调用 `mx.set_cache_limit(512 * 1024 * 1024)`；验证 `test_speaker_tracker.py` + `test_mt_cache_contract.py` `26 passed in 1.26s`，`check_mt_cache.py --translator hy_mt3` `18/18 PASS`（`all_ids_exact=true`，`cache_bytes_after=2.66 MiB`，`peak_bytes=2.45 GiB`）。

### 6.2 `cohere-asr-mlx` 与 `tiny-phone-vad` 源码核实与 5 项纠偏

已将 [`ninehills/cohere-asr-mlx`](https://github.com/ninehills/cohere-asr-mlx)（`0fabd5f`）与 [`Luhsnaa/tiny-phone-vad`](https://huggingface.co/Luhsnaa/tiny-phone-vad)（`6e3d18c`）克隆至临时目录逐文件审计：

- **核实一致**：
  - `cohere-asr-mlx` 为 **MIT**（Cohere 官方权重 Apache 2.0），运行依赖仅 `mlx>=0.30.0` + `numpy>=1.26.0`；原仓基准仅覆盖 Google FLEURS `en_us` / `cmn_hans_cn`（无日语实测）；`aux_ctc`（13.45M）为 forced-alignment 头已排除；因全 Metal GPU 且无流式/词级时间戳，**不适合直接替换现役 `NeMo ANE` 主 ASR**。
  - `tiny-phone-vad` 为 `479 KB` / 20 ms 因果帧、强依赖 `torch`、**`CC BY-NC 4.0`**，EN/HI 漏检率约为 Silero v6.3 的 **2.16×/2.19×**（`0.41 vs 0.19`、`0.35 vs 0.16`），且 `Silero v6.3 tuned` 在 EN 上 F1 反超（`.9582 vs .9558`）；**明确放弃接入**。
- **5 项关键事实纠偏**：
  1. **67.4%–68.4% 慢句等待不在 Silero 句末静音**：12-19 报告中最慢 5/5 条全部走 `energy_valley` 强切（等待连续说话满 `2.8s` 后回看 `650 ms` 找谷，释放水位超切点 `426–506 ms`），缩短 `vad_pause_ms` 只影响 `vad_natural` 的 P50，打不到这 `67.4%` 尾延迟。
  2. **现役 Silero 配置与版本限制**：本机 `.model-cache/reazonspeech-assets/silero_vad.onnx` 为 `643 KB` **Silero v4**（输入 `(x, h, c)`），非 `2.2 MB` v6.3；且 `sherpa_onnx.SileroVadModelConfig` 仅暴露单阈值 `threshold`，无双阈值迟滞参数。`tiny-phone-vad` 评测对比时 Silero 也用了 `100 ms` 静默挂断，`+60 ms` 差异源于模型衰减与 `20 ms` 帧长。
  3. **`cohere-asr-mlx` 原生不支持 FP16 开关**：`engine.py` 的 `dtype` 参数未下传，`mx.bfloat16` 硬编码在 `features.py`、`metal_kernels.py` 与 `mlx_model.py`；本次 `C01` 在临时副本中参数化 `compute_dtype`（含 `_fp16` 独立量化缓存后缀）完成了真机对照。
  4. **`segmenter.py` 核心抗噪机制并非 `depth_db` 权重**：`depth_db` 权重最高仅 `0.35`（远小于时长分 `1.5` 与档位罚分 `0/1.5/6/15`），真正抗 `-40 dB` 底噪的是全片 `p10/p85` 自适应阈值；迁移至流式分段器必须改为**因果滑动窗口底噪估计**。
  5. **数据分层与右上下文上限**：`C01` 首筛严格只在已看过的 3 个开发源（`tufs-bookstore` / `nagasaki` / `ep01`）执行，不动 `AXIES` / `tokyo-noise` 及已冻结留出片（`PLAN 75` / `石がある`）；`right_context.py` 上限实际为 `320 ms`（`5,120` 样本）。

### 6.3 `C01` Cohere 日语开发集首筛与 M1 Pro BF16/FP16 实测

固定权重版本：`CohereLabs/cohere-transcribe-2.0-nano@d99838e`、`CohereLabs/cohere-transcribe-2.0@e7a14c4`；复用 `screen.jsonl` 冻结的 81 个开发窗（`bookstore` 19、`nagasaki` 29、`ep01` 33，总参考 `737` 字）+ 完整参考句（`bookstore` 16 句、`nagasaki` 4 段）+ `ep01` 晚段 `seg24/25` 与 `27.53s` 纯 BGM（`p0/evidence/stage8-c01-20261224/c01_results.json`）。

| 方案（81 个剥离左重叠的 `owned` 短窗） | `bookstore` (`/143`) | `nagasaki` (`/243`) | `ep01` (`/351`) | 合计 (`/737`) | 完整句 `ref:bs` / `ref:ng` | 延迟 P50 / P95 | RTFx | Metal Peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NeMo-v2 hybrid（现役基线）** | `12 (8.39%)` | **`34 (13.99%)`** | **`89 (25.36%)`** | **`135 (18.32%)`** | — | `35–44 / 54–88 ms` | — | ANE+CPU |
| `nano` BF16 `verbatim` | `7 (4.90%)` | `45 (18.52%)` | `117 (33.33%)` | `169 (22.93%)` | `0 (0.00%)` / `13 (5.35%)` | `46.7 / 59.0 ms` | `38.6×` | `1,286 MiB` |
| `nano` FP16 `verbatim` | `7 (4.90%)` | `45 (18.52%)` | `120 (34.19%)` | `172 (23.34%)` | — | `42.3 / 55.7 ms` | `42.9×` | `912 MiB` |
| `2.0 q8-q6` BF16 `verbatim` | `2 (1.40%)` | `44 (18.11%)` | `117 (33.33%)` | `163 (22.12%)` | **`0 (0.00%)` / `8 (3.29%)`** | `126.3 / 209.5 ms` | `14.0×` | `2,631 MiB` |
| `2.0 q8-q6` BF16 `clean` | `2 (1.40%)` | `44 (18.11%)` | `117 (33.33%)` | `163 (22.12%)` | `0 (0.00%)` / `8 (3.29%)` | `128.8 / 206.1 ms` | `13.7×` | `2,581 MiB` |
| **`2.0 q8-q6` FP16 `verbatim`** | **`2 (1.40%)`** | `44 (18.11%)` | `115 (32.76%)` | `161 (21.85%)` | — | **`92.7 / 145.3 ms`** | **`18.4×`** | `2,631 MiB` |
| `2.0-q4` BF16 `verbatim` | `2 (1.40%)` | `46 (18.93%)` | `111 (31.62%)` | `159 (21.57%)` | `0 (0.00%)` / `10 (4.12%)` | `116.5 / 204.8 ms` | `14.7×` | **`1,676 MiB`** |

**关键事实与 Go / No-Go 结论**：
- **核心发现 1（短窗 vs 整句分化极大）**：直接喂剥离左重叠的 `owned` 短窗时，`2.0` 会在切口插入 `うん。`/`はい。` 并丢失上下文，总 CER（`21.6%–22.1%`）劣于 NeMo（`18.32%`）；**但一旦给完整语义句（5–25s）**，`2.0 q8-q6` 在 `tufs-bookstore` 拿到 **`0/143 (0.00%)`**（修正全部 `ほぼ注文→本を注文`、`日本群島地点→日本文法辞典`、`日本文房辞典→日本文法辞典`），在 `nagasaki` 拿到 **`8/243 (3.29%)`**（修正 `見霊→御霊`、`歯→葉`、`伺って→伺っています`，仅仍误听 `熱線→熱戦`），`ep01` 晚段 `seg24_25_full` 精确输出 `このままだと劣等感で押しつぶされそうだから、駄目な人の話聞いて元気。`，`27.53s` 纯 BGM **0 幻觉**。
- **核心发现 2（M1 Pro 上 FP16 显著胜出 BF16）**：在 `FEAT_BF16=0` 的 M1 Pro 上，FP16 **零 NaN/溢出**，`2.0 q8-q6` 中位耗时从 **`126.3 ms → 92.7 ms`（-26.6%）**、P95 从 **`209.5 → 145.3 ms`（-30.6%）**、`RTFx` 提升 **`1.32×`（13.95× → 18.40×）**，`nano` 峰值显存再降 `29.1%`。
- **核心发现 3（`verbatim` vs `clean` 无差异）**：在本开发集日语上两者 `163/737`、`ref:bs 0/143`、`ref:ng 8/243` 完全相同。
- **C01 决策（有条件 GO，限定定位）**：**严禁用 Cohere 替代现役 `NeMo ANE` 实时主 ASR 或喂 `owned` 短窗**；但 `2.0-q4` / `2.0 q8-q6 (FP16)` 值得作为 **“整句/长上下文（5–25s）异步二段纠错或离线/可选高质量档”** 进入下一步 **跨作品长窗对比验证**（须先在 `AXIES` / `tokyo-noise` 同口径测试整句窗口与 `mt_pool` 空闲槽位调度开销，再决定是否进生产引擎）。

### 6.4 分段放行延迟双轨离线消融实测（`p0/evidence/stage8-seg-ablation-20261224/seg_ablation_results.json`）

在 3 个开发源（`bookstore` `/143`、`nagasaki` `/243`、`ep01` `/351`，合计 `737` 字 + `ep01` 纯 BGM `55.055–82.583s`）上，使用真实 `sherpa_onnx` Silero VAD + `NeMoAneBridge`（`hybrid`）+ `SileroSpeechGate` 跑 8 臂对比（同口径相对 `B0` 比较）：

| 实验臂 | 参数 | `total` (`/737`) | `bs` / `ng` / `ep` | 总段数 | `ep01` 放行滞后 P50 / P95 | `ev95` / `nat50` | P0 推测命中 | BGM 非空 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_baseline` | `pause=180, post=100` | `157 (21.30%)` | `12 / 57 / 88` | `81` | `80.0 / 550.0 ms` | `570.0 / 80.0 ms` | `30/32` | `0` |
| **`B1_pause150`** | `pause=150, post=100` | **`156 (21.17%)`** | `11 / 57 / 88` | `83` | **`50.0 / 550.0 ms`** | `570.0 / 50.0 ms` | **`30/32`** | **`0`** |
| **`B2_pause130`** | `pause=130, post=100` | **`155 (21.03%)`** | `14 / 57 / 84` | `83` | **`30.0 / 550.0 ms`** | `570.0 / 30.0 ms` | **`30/32`** | **`0`** |
| `B3_pause150_post60` | `pause=150, post=60` | `153 (20.76%)` | `9 / 57 / 87` | `83` | `90.0 / 550.0 ms` | `570.0 / 90.0 ms` | `30/32` | `0` |
| `A1_early2.0_d100_db10` | 滑动底噪 `>=2.0s, 100ms, 10dB` | `168 (22.80%)` | `15 / 70 / 83` | `94` | `80.0 / 550.0 ms` | `570.0 / 80.0 ms` | `0/0` | `0` |
| `A2_early1.8_d80_db10` | 滑动底噪 `>=1.8s, 80ms, 10dB` | `183 (24.83%)` | `21 / 72 / 90` | `99` | `60.0 / 570.0 ms` | `570.0 / 80.0 ms` | `0/0` | `0` |
| `A3_early1.8_d100_db12` | 滑动底噪 `>=1.8s, 100ms, 12dB` | `167 (22.66%)` | `15 / 68 / 84` | `94` | `80.0 / 550.0 ms` | `570.0 / 80.0 ms` | `0/0` | `0` |
| `AB_early2.0_p150` | `A1 + pause=150` | `166 (22.52%)` | `13 / 70 / 83` | `94` | `50.0 / 550.0 ms` | `570.0 / 50.0 ms` | `0/0` | `0` |

> 注：`B0` 中 `nagasaki` 为 `57/243`（与历史 `screen.jsonl` 的 `34/243` 差异源于本脚本直接调 `NeMoAneBridge.transcribe` 而未复用 `run_b4b_asr_diag` 逐窗 `end_before` / 标点口径，但 `B0..B3` 放行切点与 `81` 段完全对齐，同口径消融结论有效）。

**消融结论**：
- **Track A（因果滑动底噪 `early_valley` 提前强切）：NO-GO，全部拒绝**。4 组阈值均把总段数切碎至 `94–99` 段、编辑错误暴增 `+9..+26`（`nagasaki` `57→68–72`）、破坏 P0 `peek_prospective_valley_cut`，且 `ep01` P95 仍卡在 `550–570 ms`（连续快语速段仍触发 `2.8s` 强切）。
- **Track B（`vad_pause_ms` 适度下调）：GO（候选灰度）**。`180 → 150 ms`（`B1`）直接削减 `vad_natural` 放行中位延迟 **`30 ms`**，`130 ms`（`B2`）削减 **`50 ms`**（仅 `bookstore` 多 2 错，`ep01` 少 4 错），两者均保持 P0 推测 `30/32` 命中、BGM 零幻觉且 `total` 微优（`157→156/155`）。建议下一步在 `profiles.toml` 以 `vad_pause_ms = 150`（或 `130`）做跨作品（`AXIES`/`tokyo-noise`）与 120s Chrome 验证；`vad_postroll_ms` 维持 `100 ms`（缩到 `60 ms` 仅前移 `end_sample` 而未缩短真实等待时间）。

### 6.5 `C02` Cohere 2.0 FP16 跨作品整句/长窗验证实测（`p0/evidence/stage8-c02-20261224/c02_results.json`）

严格隔离**跨作品集**（`axies-story15` 477 字、`tips-souon` 91 字，合计 `568` 字）与**开发集**（`tufs-04` 187 字、`tufs-38` 124 字、`ep01 opening120` 351 字，合计 `662` 字）；**未触碰冻结留出片** `PLAN 75` / `石がある`。对比 `2.0-q4 (FP16)` 与 `2.0 q8-q6 (FP16)`（`verbatim`）在**参考整句 (`ref_units`)** 与 **无参考 14–20s 因果长窗 (`long_chunks`)** 下相对现役 `NeMo-v2 hybrid` 的表现：

| 集合 / 作品 | 参考字数 | `NeMo-v2 hybrid` | `2.0-q4 (FP16)` `ref_u` / `long` | `2.0 q8-q6 (FP16)` `ref_u` / `long` | `long` 分段 P50 / P95 (`q4` / `q8-q6`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`axies-story15`（跨作品）** | `477` | `114 (23.90%)` | `61 (12.79%)` / **`59 (12.37%)`** | `62 (13.00%)` / `61 (12.79%)` | `307.5/409.5` / `336.0/431.3 ms` |
| **`tips-souon`（跨作品）** | `91` | `11 (12.09%)` | `4 (4.40%)` / **`4 (4.40%)`** | `4 (4.40%)` / **`4 (4.40%)`** | `435.2/435.2` / `486.2/486.2 ms` |
| **跨作品合计** | **`568`** | **`125 (22.01%)`** | `65 (11.44%)` / **`63 (11.09%)`** | `66 (11.62%)` / `65 (11.44%)` | **`-10.92 pp`（错字减半）** |
| `tufs-04`（开发） | `187` | `22 (11.76%)` | `14 (7.49%)` / `13 (6.95%)` | `14 (7.49%)` / **`12 (6.42%)`** | `301.5/315.6` / `296.0/312.9 ms` |
| `tufs-38`（开发） | `124` | `11 (8.87%)` | `5 (4.03%)` / **`4 (3.23%)`** | `6 (4.84%)` / `6 (4.84%)` | `260.1/303.3` / `289.1/332.7 ms` |
| `ep01 opening120`（开发） | `351` | `89 (25.36%)` | `91 (25.93%)` / `74 (21.08%)` | `90 (25.64%)` / **`64 (18.23%)`** | `278.5/408.3` / `279.3/459.5 ms` |
| **开发集合计** | **`662`** | **`122 (18.43%)`** | `110 (16.62%)` / `91 (13.75%)` | `110 (16.62%)` / **`82 (12.39%)`** | **`-6.04 pp`** |

- **专名与 BGM 核查**：`axies-story15` 两模型均准确识别 `葵`、`挿絵屋さん`（原字幕为假名 `さしえやさん`）、`利用規約`、`軽音部`、`クリエイティブ・コモンズ`（`香澄` 记为平假名 `かすみ`）；`ep01` 纯 BGM 长窗（`58.54–73.76s`，`15.22s`）两模型输出均为空字符串 **`""`（0 幻觉）**。
- **M1 Pro 资源与吞吐**：
  - `2.0-q4 (FP16)`：`long_chunk_rtfx = 41.39×`，`metal_active = 1,224 MiB`，**`metal_peak = 1,643 MiB`**，进程峰值 RSS `3,710 MiB`（与两模型顺序同进程累加有关）；
  - `2.0 q8-q6 (FP16)`：`long_chunk_rtfx = 39.08×`，`metal_active = 2,129 MiB`，`metal_peak = 2,548 MiB`。
- **`C02` 明确决策（强 GO：异步长窗二段精校 / 可选高质量档）**：
  - 在完全未见跨作品集（`568` 字）上，**无参考 14–20s 长窗 `2.0-q4 (FP16)` 将 CER 从 `22.01%` 砍半至 `11.09%`（`125→63`，`-10.92 pp`）**，甚至小幅优于 `q8-q6`（`11.44%`）且峰值显存少 `905 MiB`；在强 BGM 日剧 `EP01` 上，`2.0 q8-q6 (FP16)` 进一步降至 **`18.23%`**（逼近此前 P3 MOSS 设定的 `< 18%` 目标）。
  - 结合 `M1 Pro` 硬件约束，**最佳双层架构**为：**`NeMo-v2 ANE` 实时低延迟首稿（`83.7 ms`，保住 `+0.086 pp` 掉帧）+ 可选 `Cohere 2.0-q4 (FP16)` 8–16s 因果长窗异步精校（走 `mt_pool` 空闲槽位，单次 `~280–410 ms`，仅针对高错误/长句窗口回写或独立质量档，绝不塞进热路径抢占每句实时译文）**。

### 6.6 修订后的近期行动优先级

1. **【立即可做，0.5 天】`vad_pause_ms = 150` 跨作品与 120s Chrome 验证**：基于 Track B 结论（放弃 Track A `early_valley`），在 `AXIES`、`tokyo-noise` 及 EP01 120s Chrome 上对照 `180 vs 150 vs 130 ms`，确认无切碎退化后调整默认配置。
2. **【最高质量 ROI，1–2 天】`Cohere 2.0-q4 (FP16)` 异步长窗精校原型（`C03`）**：
   - 将 `cohere-asr-mlx` 的 `compute_dtype=mx.float16` 支持（仅 `mlx+numpy`，零 PyTorch）与 `asset_receipt.py` 资产校验收编至 `engine/` 或独立可选插件；
   - **严格遵守 `AGENTS.md` 红线 1/2**：`Cohere` 解码仅在 `mt_pool` 空闲槽位串行运行（绝不与 `Hy-MT3` 并发触发 Metal），并在 `cancel_event` / 拖动时立即中止；若仅做**句级回写或高质量离线字幕档**，须先在 `PLAN 75` / `石がある` 前做 `EP01 + AXIES` 的 45m Chrome 掉帧与 RSS 实测（预计总驻留 `~2.45 + 1.64 ≈ 4.1 GiB`，紧贴 `4.3 GiB` 门限，故须开启 `mx.set_cache_limit(512 MiB)` 并严控并发）。
3. **【按需推进】P1 `pass_speaker` 真实 VAD 切段盲评** → 达标后再灰度；**P2 Apple 原生 `TranslationSession` 极速预览探针**；**P3 `MOSS`（`G-MOSS-0`）** 仅在强多人叠声分离成为硬需求时启动（因非叠声日剧质量已被 `Cohere 2.0 FP16` 大幅覆盖）；**明确放弃 `tiny-phone-vad` 与 `early_valley` 提前强切**。

### 6.7 `vad_pause_ms = 150` 跨作品扫描与 EP01 120s Chrome 配对实播（2026-12-24）

- **跨作品离线扫描**（[cross_work_vad_sweep.json](file:///Users/luo/Documents/github/jp-live-video-tanslate/p0/evidence/stage8-vad150-20261224/cross_work_vad_sweep.json)，使用仓内 `axies-story15` 与 `tips-souon` 及开发集 `tufs-04`、`tufs-38`，固定 `max_segment_s=2.8`、`overlap_ms=450`、`vad_preroll_ms=200`、`vad_postroll_ms=100`、`pad_ms=500`；仓内无独立 `tokyo-noise` 文件）：
  - `180 ms`：跨作品 `155/568 (27.29%)`、`cuts=55`、`vad_natural P50=80.0 ms`、`spec=28/28`；开发集 `51/311 (16.40%)`、`cuts=43`。
  - **`150 ms`**：跨作品 **`156/568 (27.46%)`（`+1` 字）**、`cuts=55`（零额外切碎）、`vad_natural P50=50.0 ms`（`-30 ms`）、`spec=28/28`；开发集 `50/311 (16.08%)`、`cuts=44`。
  - `130 ms`：跨作品 `155/568 (27.29%)`、`cuts=55`、`vad_natural P50=30.0 ms`（`-50 ms`）、`spec=28/28`；开发集 `44/311 (14.15%)`、`cuts=44`。
- **EP01 120s 配对真实 Chrome 实播**（[pair_compare.json](file:///Users/luo/Documents/github/jp-live-video-tanslate/p0/evidence/stage8-vad150-20261224/chrome/pair_compare.json)，均 `model_asset_receipt_status=VERIFIED`、`max_memory_pressure=1`、`swap_growth_mib=0`、零协议/终态/BGM 幻觉、`pcm_max_residual_ms < 1e-13`）：

| 臂 | `vad_pause_ms` | `visible/26` | 固定分母 `end→DOM` P50 / P95 | `success_only` P95 | `ws / dom` | 掉帧 | `srv_peak_rss` | ANE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vad180_120s` | `180` | `24/26` | `737.8 / None ms` | `1,875.5 ms` | `31 / 31` | `227/3,599 (6.307%)` | `968 MiB` | `36/36` |
| **`vad150_120s`** | **`150`** | **`25/26`** | **`594.3 / 1,763.9 ms`** | **`1,750.8 ms`** | `30 / 30` | **`201/3,599 (5.585%)`** | `1,669.6 MiB` | `34/34` |

- **结论**：通过准入门禁（跨作品编辑距 `<= +1`、零切碎、Chrome `VERIFIED` 且延迟与覆盖均不退化），已将 `engine/config/profiles.toml` 与 `engine/config/profiles.example.toml` 中的 `m1-pro-nemo` / `m1-pro-nemo-hymt3` 默认 `vad_pause_ms` 切换为 **`150`**（`vad_postroll_ms` 维持 `100`）。说明：单轮 120s 采集存在轻微自然波动，且 `vad150_120s` 瞬时驻留 RSS 高于 `vad180_120s`（仍远低于 45m 稳态基线 `2,445 MiB`），建议后续在 45m 长跑中复核。

### 6.8 `C03` `Cohere 2.0-q4 (FP16)` 异步长窗精校原型与三模型共存 smoke（2026-12-24）

- **资产与模块（默认关闭 `refiner = None`）**：
  - [setup_cohere_asr.sh](file:///Users/luo/Documents/github/jp-live-video-tanslate/scripts/setup_cohere_asr.sh)：将固定 revision `e7a14c47621a0b2f905fe22e42f601ac0e218201` 4 文件及预量化 `q4_fp16_v1.safetensors` 以 APFS clone/原子写入至 `.model-cache/cohere-asr/`。
  - `engine/src/subtitle_service/cohere_asr/`：基于 MIT 许可 `ninehills/cohere-asr-mlx@0fabd5f` 裁剪收编，仅依赖 `mlx + numpy`；移除隐式 `Path.home()` 缓存路径，改为显式 `quant_cache_dir`；强制 `cache_limit_mb <= 512`；`greedy_decode` 新增逐 token `cancel_event`（取消返回 `None`，严格区分于空 EOS）；零网络调用。
  - [config.py](file:///Users/luo/Documents/github/jp-live-video-tanslate/engine/src/subtitle_service/config.py) / [local_pipeline.py](file:///Users/luo/Documents/github/jp-live-video-tanslate/engine/src/subtitle_service/local_pipeline.py)：新增 `RefinerConfig`（默认 `enabled=false`）；`LocalBackend` 将精校器严格绑定到 `mt_pool` 单线程初始化与释放；`LocalSession` 按 `Final MT > Draft MT > Idle Refiner` 严格抢占调度，每次任务持有独立 `threading.Event` 与单调递增 `_refiner_gen`，在 `accept_pcm()`（ANE 并行与单 GPU 串行模式均生效）收到新 ASR 段或草稿时即刻抢占，未捕获异常隔离记录为 `refiner_end(status="error")` 不影响主 MT 调度器，结果仅写入 `refiner_start`/`refiner_end`/`refiner_cancelled` trace，**不改动现有 WS `seq`/终态不变量及 `Hy-MT3` KV cache**。
  - [asset_receipt.py](file:///Users/luo/Documents/github/jp-live-video-tanslate/p0/stage8_eval/asset_receipt.py)：镜像 `roles.speaker` 实现 `roles.asr_refiner` 双向一致性校验（要求 `quant_mode`/`compute_dtype` 合法无孤儿字段，且磁盘量化缓存存在时须与 manifest `quant_sha256` 双向一致；模型权重/分词器/量化缓存篡改均 `BLOCKED`）。
- **M1 Pro 三模型同进程共存 smoke**（[smoke_summary.json](file:///Users/luo/Documents/github/jp-live-video-tanslate/p0/evidence/stage8-c03-20261224/smoke_summary.json)，`NeMo-v2 ANE` + `Hy-MT3-1.8B` + `Cohere 2.0-q4 FP16`，流式 `axies-story15` + `ep01` 纯 BGM `55.055–82.583s`，4× 节奏模拟空闲与抢占）：
  - **`warmup_s`**：`7.041 s`（复用预量化缓存）；
  - **协议与幻觉**：`asr_count=43`、`ws_finals=41`、`ws_discards=0`、`duplicate_terminals=0`、`bgm_asr_nonempty=0`、`bgm_refiner_nonempty=0`；
  - **抢占与精校**：`refiner_cancelled_count=6`、`refiner_end_count=1`（`win#10`，`8.96 s`，`279.69 ms`；`nemo`: `…え?えそうなっちゃうの?…` → `cohere`: `…え、そうなっちゃうの?…`）；
  - **内存水位**：`metal_active=1,831.25 MiB`、`metal_cache=0.0 MiB`（`close()` 后）、`metal_peak=3,368.48 MiB`、**`process_max_rss=2,187.92 MiB`**（远低于 `4.3 GiB` 门限）。
- **当前限制（未验证项）**：尚未在 `refiner.enabled=true` 下执行完整 45 分钟 Chrome 长跑压测；尚未引入 WS 二次修订字幕协议或基于精校结果的 `Hy-MT3` 重译回写（本阶段仅打通安全共存、抢占与观测闭环）；`pass_speaker` 盲评与 `MOSS`（`G-MOSS-0`）仍按原优先级后置。
