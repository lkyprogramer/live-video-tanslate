# `live-video-tanslate` 接入 `MOSS-Transcribe-Diarize`（混合 ANE+MLX 与全 ANE Core AI）改造方案开发文档 v2

- **目标仓库**：[`lkyprogramer/live-video-tanslate`](https://github.com/lkyprogramer/live-video-tanslate)
- **核心参考方案**：
  - 上游模型：[`OpenMOSS/MOSS-Transcribe-Diarize`](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)（0.9B，`arXiv:2601.01554`）
  - 方案 A（混合 ANE + MLX 4-bit）：[`luoji12103/MOSS-Transcribe-Diarize-MLX-4bit`](https://huggingface.co/luoji12103/MOSS-Transcribe-Diarize-MLX-4bit)
  - 方案 B（全 ANE Core AI / Core ML）：[`luokelabs/moss-transcribe-diarize-ane`](https://github.com/luokelabs/moss-transcribe-diarize-ane) 与 [`luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE`](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE)
- **目标硬件**：MacBook Pro（Apple M1 Pro，32 GB 统一内存，200 GB/s 带宽，macOS arm64）
- **文档日期**：2026-12-24（基于 v1 改造文档，整合 `luokelabs` 全 ANE 方案深度调研后全面升级）

---

## 1. 背景上下文与四方技术方案全景对比

### 1.1 现有系统基线与核心痛点

`live-video-tanslate` 当前的推荐配置 `m1-pro-nemo-hymt3`（v4.0，2026-12-14）采用 **Chrome MV3 扩展采集 + 本地 FastAPI/WebSocket 服务**，通过 **ANE ‖ Metal GPU 物理并行** 已将纯计算延迟压缩至极低水平：

- **前端 ASR**：`ReazonSpeech NeMo-v2`（619M GGUF / CoreML ANE W8A16 分桶 `fc_S256/M560/L1024` + Accelerate/AMX CPU RNNT），45 分钟压测 `asr_total` P50 **44.4–46.0 ms**、P95 **94.0–102.8 ms**。
- **后端 MT**：`Xylolabs/Hy-MT3-1.8B-MLX-8bit` 运行在 Metal GPU（`mt_pool`），`mt` P50 **188.7–204.2 ms**、P95 **289.3–300.2 ms**。
- **资源与延迟**：服务峰值 RSS **3,162.7 MiB**，Chrome **1,522.5 MiB**，`swap_growth_mib = 0`；Stage 5 `first_delta` P50 **0.440 s**、`final_e2e` P50 **0.491 s**；Stage 8 120s Chrome `final_dom_ms` P95 **1.79 s**（尾延迟 86% 来自 `_SmartSegmenter` 等待 `2.8 s` 能量谷切分）。

**待解决的三大痛点**：
1. **复杂声场严重漏字**：Stage 8 EP01 整集（2,690 s，82 场景，`N=9,874`）实测 `delivered_asr` CER 达 **32.21%**，漏字（Deletion）高达 **2,117 次**（`S/D/I = 844 / 2,117 / 219`）。
2. **缺少热词纠偏与多人说话人线索**：日语口语高频省略主语，无说话人切换信息导致 1.8B 翻译器主语指代错乱；专有名词无法通过热词注入。
3. **30–45 分钟视频掉帧门控紧绷**：v4.0 压测唯一未通过项为 30–45m 掉帧增量 `+1.050 pp`（门限 `≤ 1.000 pp`），新方案必须严格控制 Metal GPU 占空比。

### 1.2 四套候选方案深度对比

| 评估维度 | 现有栈（NeMo-v2 ANE + Hy-MT3） | 方案 A：`luoji12103` 混合（ANE 编码 + MLX4 解码 + Hy-MT3） | 方案 B：`luokelabs` 全 ANE（CoreML+CoreAI 全 ANE + Hy-MT3） | 方案 C：`LIVoice-Simul-4B`（端到端同传 S2ST） |
| :--- | :--- | :--- | :--- | :--- |
| **硬件分工** | ASR 走 ANE+CPU，MT 走 Metal | Whisper 走 ANE，Qwen3-0.6B + Hy-MT3 串行走 Metal | **Whisper + Qwen3-0.6B 全走 ANE（零 Metal）**，Hy-MT3 独占 Metal | 全占 Metal GPU（Voxtral + Qwen3.5-4B） |
| **系统与环境依赖** | macOS arm64 + Python 3.12 + MLX | macOS arm64 + Python 3.12 + MLX + coremltools（**即刻可用**） | **强依赖 macOS 27 / Xcode 27（Core AI）**；Swift `MossKit` 或 `moss_ane.py` | 官方仅 CUDA 12.8；需从零自研 MLX 移植 |
| **模型精度与体积** | NeMo 619M + Hy-MT3 1.8B（总 RSS 3.16 GB） | 4-bit 权重 + FP16 缩放/ANE（约 1.5 GB，加 MT 总 RSS **~3.6–4.3 GB**） | 全 8-bit（`ane/` 1.40 GB，iPhone 峰值 1.6 GB；加 MT 总 RSS **~3.8–4.5 GB**） | 6.32B（纯字幕 MLX4 权重 3.62 GB，全栈 6.33 GB） |
| **实时更新延迟** | 首字 P50 0.44 s，DOM P95 1.79 s | 500 ms tick 约 0.2–0.4 s，加 MT 整体约 **0.9–1.5 s** | 1 s 更新 P50 **0.85–1.05 s**（iPhone 实测），10 分钟无热降频 | 纯字幕估算 2.0–3.5 s；全栈首音中位 4.81 s |
| **日语/影视可靠性** | EP01 CER 32.21% | 保留完整 30s/分块上下文，原版多语权重无损失 | `enc_win.mlmodelc` 短窗仅用中英数据蒸馏，**日语短窗未专门蒸馏**；且多语全 8-bit WER 略高于 GPU | FLEURS `ja→zh` 27.07 BLEU，缺 BGM 评测 |
| **说话人追踪** | 无 | `SpeakerTracker`（文本 + 重叠时间投票） | **13 MB `WeSpeaker ResNet34-LM` 声纹 + 跨窗接力**（8 人叠声 DER 8.9%） | 无说话人标签 |

---

## 2. `luokelabs` 全 ANE 方案深度拆解：新思路与 M1 Pro 硬边界

对 [`luokelabs/moss-transcribe-diarize-ane`](https://github.com/luokelabs/moss-transcribe-diarize-ane) 的 `docs/engineering_notes.md`、`docs/results.md` 与 `Swift/Python` 源码审计后，我们得到**五个极具价值的工程新思路**，以及**四个必须清醒评估的硬约束**。

### 2.1 值得全面吸收的五大工程新思路

1. **零 GPU 占用的终极并行形态（Core ML 编码器 + Core AI 解码器全上 ANE）**
   - `luokelabs` 证明了 Qwen3-0.6B（28 层，拆为 4 个 7 层 chunk，每个 chunk ≤ 7 个入口函数以防静默掉出 ANE，宿主持有 KV 缓存，词表行级 INT8 压缩至 156 MB）完全可以整颗跑在 ANE 上。
   - 在 iPhone 17 Pro Max 10 分钟连续实测中，GPU 方案因发热降频导致单次更新耗时从 `1.0 s` 恶化至 `2.45 s`，而全 ANE 方案全程稳定在 `1.0 → 1.05 s` 且峰值内存仅 `1.65 GB`。映射到你的 `live-video-tanslate`，这意味着 **ASR + Diarization 彻底退出 Metal GPU，把 100% GPU 算力留给 `Hy-MT3-1.8B` 与 Chrome 视频合成**，是彻底根治 30–45 分钟掉帧门控的最优架构方向。

2. **`AlignedDraft`：Token-ID 级草稿对齐 + 时间戳微抖动容忍**
   - `luokelabs` 踩出了 `MOSS` 流式推理中三个极隐蔽的坑：（a）草稿必须以 **token ID** 缓存，重新 tokenize 文本会在 `][S` 边界第 5 个 token 处直接失配；（b）相邻 tick 的时间戳常抖动 `±0.01 s`–`0.1 s`，严格比对会导致整段草稿作废重算；（c）标点与 `[` 粘连成单 token（`.[`、`?[`）。
   - `AlignedDraft` 先按编辑距离锚定末尾文本，并把末位 `0.01 s` 或十分位差 1 的时间戳视为命中，实测将单次重写调用从 **82 次骤降至 34 次**。

3. **直击日语场景的三大防卡死守卫（极其关键！）**
   - `luokelabs` 在实测中明确记录了 **MOSS 在日语/多语流式中的三类真实故障**：
     - **日语突然改写成罗马音**：MOSS 有时会一次性推翻前文多行，把日语改写成拉丁字母（触发 267 次解码调用、卡死 9 秒且质量崩坏）；
     - **跨窗语言漂移**：窗口滚动后缺少前文语境时，MOSS 会把韩语写成日语或把德/英/西语翻译成法语；
     - **死循环复读**：模型卡在同一短语上反复输出直至撑爆 KV。
   - **解法**：（a）单次更新设置 **总解码调用上限（60–80 calls 熔断）**，超时未写完旧行则直接保留旧行、只写最新词；（b）引入 `stuck` 重复检测器，命中即沿用上一次有效输出；（c）跨窗切分时保留已稳定旧行（距窗口末端 > 6 s 的行直接透传不重写），防止失忆引发语言漂移。

4. **外挂 13 MB `WeSpeaker ResNet34-LM` 声纹 + 跨窗接力规则**
   - `luokelabs` 实证了仅靠 MOSS 自身的 `[S01]/[S02]` 在窗口切换后极易乱号（同一人换号或两人并号）。
   - 接入仅 **13 MB** 的 `speaker.mlmodelc`（WeSpeaker ResNet34-LM，CPU/ANE 轻量运行），并加上两条规则：**（a）切窗时用双窗重叠句段交接声纹归属；（b）无重叠独白不足 `1.5 s` 的片段不做声纹分裂判决**——在 8 人互相插话的综艺（Game Show）测试中，首轮认对人从 **4/8 跃升至 7/8**，DER 从 **15.7% 骤降至 8.9%**。

5. **ANE 算子数值修复与运维铁律**
   - **ANE GELU 误差**：ANE 原生 `erf/tanh` GELU 每算子偏差约 4%，需替换为 `x * sigmoid(1.5957691 * (x + 0.044715 * x^3))`；
   - **Qwen3 巨幅激活防溢出**：INT8 解码器中 `down_proj` 输入须缩放 `1/128` 避免 FP16 溢出；
   - **启动预编译全部分桶**：未预加载短/长窗会在会议中途卡死 `10.6–14.7 s`，启动时全量预编译后最慢更新压至 `3.8 s`；
   - **磁盘空间红线**：macOS 可用空间低于 **15 GB** 时会静默驱逐已编译的 Core AI / Core ML 程序，引发 `nilError` 或运行中崩溃（需在启动前检查磁盘余量并设置 `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`）。

### 2.2 不可忽视的四大硬约束（为什么不能直接“一把梭”全 ANE）

1. **OS 版本门槛极高**：`luokelabs` 的 `ane/` 权重依赖 Apple **Core AI** 框架，**强制要求 macOS 27 与 Xcode 27**。如果当前 M1 Pro 尚未升级至 macOS 27，方案 B 的全 ANE 解码器根本无法加载。
2. **M1 Pro ANE 代际未经验证**：`luokelabs` 明确声明未在 Mac 上用该目录的 ANE 文件做长时验证，其开发机为 iPhone 17 Pro Max、M6 Mac mini 和 M3 Pro。M1 Pro 属于较早代 ANE（缺乏后期芯片对 INT8 权重的硬件友好度），在 M1 Pro 上跑 `cai_i8_shared` 的实际吞吐与编译耗时需要实测摸底（首次编译可能耗时 1–2 分钟）。
3. **短窗蒸馏缺少日语数据**：`luokelabs` 发现原版 30 s 编码器直接切 8 s / 20 s 会有 **24% / 8.7%** 特征偏移，于是用 `train/distill_enc.py` 蒸馏了短窗版 `enc_win.mlmodelc`——**但训练集仅用了 Common Voice zh-CN 与 ASCEND（中英）**，完全没有日语语料！在日语动漫/直播上直接使用该预编译短窗权重存在准确率退化风险。
4. **全 8-bit 精度略逊于 GPU 4-bit/8-bit**：即使在 iPhone 17 Pro Max 实测中，全 ANE 8-bit 的多语种 WER（5.2% / 4.2% / 8.8%）也略逊于 MLX GPU（3.9% / 1.6% / 7.8%），且官方标注“多语言场景下 ANE 错词率更高”。

---

## 3. 升级后的双驱动统一架构设计

结合方案 A（立即可在 M1 Pro 落地、保留原版日语编码精度）与方案 B（macOS 27 零 GPU 全 ANE、防掉帧与声纹/防卡死机制），**最佳架构设计不是二选一，而是“双引擎驱动 + 统一流式状态机”**：

- **主路径（Phase 1 立即落地）：`driver = "ane_mlx"`（基于 `luoji12103` + `luokelabs` 护栏升级）**
  - Whisper 编码器走 CoreML ANE（`whisper-800.mlpackage` FP16，在 `asr_pool` 执行）；
  - Qwen3-0.6B（MLX 4-bit FP16）与 `Hy-MT3-1.8B` 在 `mt_pool` 串行共享 Metal GPU；
  - **直接移植 `luokelabs` 的 `AlignedDraft`、80-call 熔断/防日语转罗马音/防复读 `stuck` 守卫、以及 13 MB `WeSpeaker` 声纹器**。
- **演进路径（Phase 3，macOS 27 就绪后无缝切换）：`driver = "coreai_ane"`（基于 `luokelabs` 全 ANE）**
  - Whisper + Qwen3-0.6B 全部跑在 `asr_pool`（纯 ANE，零 Metal GPU）；
  - `Hy-MT3-1.8B` 独占 `mt_pool`（100% 物理并行，直接复用 `LocalSession._use_ane_parallel`）；
  - 复用 `train/distill_enc.py` 加入日语语料（如 ReazonSpeech / Common Voice ja，约 3 小时）重蒸日语友好的短窗编码器 `enc_win_ja.mlmodelc`。

```mermaid
flowchart LR
  A["Chrome 扩展<br/>(16kHz s16le 64ms帧)"] --> B["FastAPI WS<br/>(/v1/captions)"]
  B --> C["vad_pool<br/>(SileroSpeechGate BGM门控)"]
  C --> D["MossStreamState<br/>(12s/75s 滑动窗 + 500~1000ms tick)"]

  subgraph DRV_A["主路径 driver=ane_mlx (立即可用)"]
    D1["asr_pool · CoreML ANE<br/>(whisper-800.mlpackage FP16)"] --> D2["mt_pool · MLX Metal 串行<br/>(Qwen3-0.6B 4-bit FP16)"]
  end

  subgraph DRV_B["演进路径 driver=coreai_ane (macOS 27 零GPU)"]
    E1["asr_pool · 全 ANE<br/>(enc/enc_win + CoreAI cai_i8_shared)"]
  end

  D --> D1
  D --> E1

  D2 --> G["统一后处理护栏<br/>(AlignedDraft + 80-call熔断/防罗马音<br/>+ 13MB WeSpeaker声纹跨窗接力)"]
  E1 --> G

  G --> H["mt_pool · MLX Metal<br/>(Hy-MT3-1.8B 8-bit<br/>Rolling KV + [Sxx]前缀 + 术语表)"]
  H --> I["Gateway 校验<br/>(剥离[Sxx] + validate_zh_caption)"]
  I --> J["Shadow DOM<br/>(preview_guard 防闪烁叠加)"]
```

### M1 Pro 32GB 内存与算力预算对比

| 组件 / 层级 | 主路径（`ane_mlx`） | 演进路径（`coreai_ane`） | 备注 |
| :--- | :--- | :--- | :--- |
| Whisper 音频编码 | ANE · ~0.60 GB（FP16） | ANE · ~0.30–0.60 GB（INT8） | 均不占 Metal GPU |
| Qwen3-0.6B 解码器 | **Metal GPU** · ~0.45–0.65 GB（4-bit FP16） | **ANE (Core AI)** · ~0.80–1.00 GB（INT8） | `coreai_ane` 彻底释放 Metal |
| `WeSpeaker ResNet34-LM` | CPU/ANE · ~0.05 GB（权重 13 MB） | CPU/ANE · ~0.05 GB（权重 13 MB） | 仅对 ≥1.5 s 独白片段提取声纹 |
| `Hy-MT3-1.8B-MLX-8bit` | Metal GPU · ~2.10 GB（含 Rolling KV） | Metal GPU · ~2.10 GB（独占 Metal） | 现有实测 P50 ~195 ms |
| `SileroSpeechGate` + Python | CPU · ~0.40 GB | CPU · ~0.40 GB | 替代固定 `-45 dBFS` 抗 BGM |
| **服务端峰值 RSS 估算** | **~3.6–4.3 GB** | **~3.7–4.2 GB** | 远低于 21.3 GB 默认 GPU 上限 |

---

## 4. M1 Pro 32GB 专属前置改造与运维防坑

### 4.1 主路径必做：离线消除 `model.safetensors` 残留 BF16

M1 Pro 无论 CPU（`FEAT_BF16=0`）还是 GPU 均无原生硬件 BF16 ALU。`luoji12103` 包中 `whisper-800.mlpackage` 已是 FP16，但 `model.safetensors` 的 `vq_adaptor`、`embed_tokens`、`lm_head`、LayerNorm 及 4-bit `scales/biases` 仍为 BF16，会触发 40–70% Prefill 减速。

新增 `scripts/setup_moss_mlx_fp16.py`（下载并一次性转换，保持 `uint32` 量化权重不动）：

```python
#!/usr/bin/env python3
"""Convert residual BF16 tensors in luoji12103/MOSS-Transcribe-Diarize-MLX-4bit to FP16 for M1 Pro."""

from pathlib import Path
import shutil
import mlx.core as mx


def convert_bf16_to_fp16(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name == "model.safetensors":
            continue
        target = dst_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    weights = mx.load(str(src_dir / "model.safetensors"))
    casted = {}
    bf16_count = 0
    for k, v in weights.items():
        if v.dtype == mx.bfloat16:
            casted[k] = v.astype(mx.float16)
            bf16_count += 1
        else:
            casted[k] = v

    mx.save_safetensors(str(dst_dir / "model.safetensors"), casted)
    # 校验零残留 BF16
    reloaded = mx.load(str(dst_dir / "model.safetensors"))
    leftover = [k for k, v in reloaded.items() if v.dtype == mx.bfloat16]
    assert not leftover, f"Residual BF16 tensors found: {leftover[:5]}"
    print(f"OK: converted {bf16_count}/{len(weights)} tensors BF16 -> FP16 at {dst_dir}")
```

并在封装 `_encode_mel_chunk()`（对应 `moss_runtime.py:106`）时强制返回 FP16：`mx.array(hidden[:, :required], dtype=mx.float16)`。

### 4.2 预编译预热、环境变量与磁盘守卫（吸收自 `luokelabs`）

1. **绕过 `app.py:460` 的 18 秒 `open()` 超时**：
   - `whisper-800.mlpackage` 在 M1 Pro 上冷加载约需 11–14 s；`coreai_ane` 首次编译更可能长达 1–2 分钟。
   - **强制在 `LocalBackend.warmup()` 中完成所有 CoreML/CoreAI 窗口分桶的加载与空推理预热**；WebSocket `open()` 仅重置轻量会话状态（`< 50 ms`）。
2. **启动环境变量**：若启用 `coreai_ane` 驱动，在加载解码器前设置 `os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")`。
3. **15 GB 磁盘余量检查**：在 `LocalBackend.warmup()` 入口用 `shutil.disk_usage(cache)` 校验可用空间；低于 `15 GiB` 时打印 `WARNING`（防止 macOS 静默驱逐已编译的 Core ML / Core AI 缓存导致 `nilError`）。
4. **MLX 缓冲池上限**：在 `ane_mlx` 路径的每次窗口剪枝后执行 `mx.set_cache_limit(1024 * 1024 * 1024)` + 周期性 `mx.clear_cache()`，防止 45 分钟直播出现内存慢泄漏。

---

## 5. 核心流式算法融合升级（吸收 `luokelabs` 五大实战经验）

在新建的 `engine/src/subtitle_service/moss_asr.py` 中，不要照搬原始 Demo 脚本，而应把两家方案最强的算法模块融合为一个面向日语视频的流式状态机：

### 5.1 `AlignedDraft` 与防日语失控护栏

- **Token-ID 级草稿验证**：直接缓存上一次输出的 `list[int]` token ID，绝不对文本重新 tokenize（避免 `][S` 边界失配）。
- **时间戳微抖动容忍**：在草稿验证循环中，若新预测的时间戳数字与草稿仅相差 `0.01 s`（末位数字）或十分位差 `1`，判定为一致并沿用草稿 token，避免整段作废重算。
- **三大熔断守卫**：
  1. **单次更新调用上限（`max_decode_calls = 80`）**：防止 MOSS 突然推翻多行旧文本（如把日语整段改成罗马音）导致字幕界面卡死 5–9 秒。超过上限仍未追平旧行时，保留旧行不变，仅提交窗口末端新词。
  2. **日语罗马音异常回滚检测**：当目标语言为日语时，若新输出相对于上一次草稿出现大量拉丁字母替代原有假名/汉字（例如拉丁字符占比突增 > 40%），判定为 MOSS 异常改写，直接丢弃本次改写并保持旧草稿。
  3. **复读死循环检测（`stuck` guard）**：检测连续重复 n-gram（同一短句重复 ≥ 3 次或逼近 `max_tokens`），立即中止解码并沿用上次有效分段。

### 5.2 混合静音门控：用 `SileroSpeechGate` 替代固定 `-45 dBFS`

`luoji12103` 的 `moss_stream.py` 使用固定 `-45 dBFS` 能量阈值判定停顿，在带响亮 BGM 的日剧/动漫/直播中极易失效。改造后直接复用 `local_pipeline.py:46` 的 `SileroSpeechGate`（ONNX CPU）：
- 连续静音/纯 BGM 超过 `commit_quiet_ms`（如 `480 ms`）时触发停顿确认与 `_ConfirmedPruner` 剪枝；
- 纯声学事件输出（如 `[音乐]`、`[笑声]`，剥离标记后无有效日文字符）直接丢弃，不送入 `mt_pool`。

### 5.3 跨窗说话人一致性：`SpeakerTracker` + 13 MB `WeSpeaker` 声纹器

针对长视频（45 分钟整集或长直播）中滑动窗滚动导致 MOSS 重置 `[S01]` 的问题，采用**两级说话人追踪**：
1. **一级（窗口内 + 短邻窗）**：复用 `moss_stream.py:65-112` 的 `SpeakerTracker.map()`，按重叠时长与文本相似度进行低开销投票。
2. **二级（切窗交接 + 长期人物复用）**：引入 `luokelabs` 同款 13 MB `WeSpeaker ResNet34-LM`（`speaker.mlmodelc`，CoreML CPU/ANE 推理仅数毫秒）：
   - **交接规则**：切窗时优先用双窗共同听到的重叠句段交接人物 ID，避免多人叠声污染声纹；
   - **最小有效时长规则**：仅对**无重叠独白 ≥ 1.5 s** 的句段提取并更新声纹质心；短于 `1.5 s` 的短促应答（如「うん」「はい」）绝不触发新说话人分裂。

---

## 6. 模块级详细代码改造方案

### 6.1 `engine/src/subtitle_service/config.py`

在 `AsrConfig`（L23-47）新增 `moss_ane_mlx` 与 `moss_coreai_ane` 配置及严格校验：

```python
class AsrConfig(StrictModel):
    type: Literal[
        "reazon_sherpa",
        "qwen3_asr_mlx",
        "speech_cpp_nemo",
        "moss_ane_mlx",
        "moss_coreai_ane",
    ]
    model_revision: Revision | None = None
    model_file: str | None = None
    # --- MOSS 统一流式与双驱动配置 ---
    model_dir: str | None = None                    # cache_root 下的相对目录名
    coreml_encoder_file: str | None = None          # ane_mlx: "coreml/whisper-800.mlpackage"
    wespeaker_model_file: str | None = None         # 可选: "speaker.mlmodelc" (13MB 声纹器)
    moss_step_ms: int = Field(default=500, ge=250, le=1500)
    moss_window_ms: int = Field(default=12000, ge=4800, le=75000)
    moss_block_ms: int = Field(default=4800, ge=1600, le=8000)
    moss_left_context_ms: int = Field(default=1600, ge=0, le=4800)
    moss_right_context_ms: int = Field(default=320, ge=0, le=1600)
    moss_agreement: int = Field(default=2, ge=1, le=3)
    moss_max_decode_calls: int = Field(default=80, ge=20, le=200)
    hotwords: list[str] = Field(default_factory=list, max_length=64)
    glossary: dict[str, str] = Field(default_factory=dict)
    pass_speaker_to_mt: bool = True
    # --- 保留原有字段 ---
    threads: int = Field(default=2, ge=1, le=10)
    vad_pause_ms: int = Field(default=600, ge=100, le=1500)
    max_segment_s: float = Field(default=0.0, ge=0.0, le=30.0)
    overlap_ms: int = Field(default=350, ge=0, le=1000)
    vad_preroll_ms: int = Field(default=200, ge=0, le=500)
    vad_postroll_ms: int = Field(default=100, ge=0, le=500)
    pad_ms: int = Field(default=350, ge=0, le=1000)
    decoding: Literal["beam", "greedy", "hybrid"] = "beam"
    device: Literal["cpu", "gpu", "ane"] = "cpu"
    draft_interval_s: float = Field(default=0.0, ge=0.0, le=5.0)

    @model_validator(mode="after")
    def check_source(self):
        if self.type == "speech_cpp_nemo":
            if not self.model_file or "/" in self.model_file or "\\" in self.model_file or ".." in self.model_file:
                raise ValueError("speech_cpp_nemo requires a safe model_file basename")
        elif self.type in ("moss_ane_mlx", "moss_coreai_ane"):
            if not self.model_dir or "/" in self.model_dir or "\\" in self.model_dir or ".." in self.model_dir:
                raise ValueError(f"{self.type} requires a safe model_dir basename under cache_root")
            if self.type == "moss_ane_mlx":
                if self.moss_block_ms % 80 or self.moss_left_context_ms % 80 or self.moss_right_context_ms % 80:
                    raise ValueError("MOSS block/context durations must be multiples of 80 ms")
        elif self.model_revision is None:
            raise ValueError(f"{self.type} requires model_revision")
        return self
```

### 6.2 新增 `engine/src/subtitle_service/moss_asr.py`（双驱动统一抽象）

核心接口抽象如下：

```python
class MossBackendDriver(Protocol):
    """屏蔽 ane_mlx 与 coreai_ane 差异的底层驱动协议。"""
    uses_metal_for_decode: bool

    def warmup(self) -> None: ...
    def encode_window_ane(self, audio_win: np.ndarray, start_sample: int) -> Any: ...
    def decode_window(
        self,
        encoded: Any,
        *,
        draft_token_ids: list[int],
        max_calls: int,
        hotwords: tuple[str, ...],
    ) -> tuple[str, list[int]]: ...
```

- **`AneMlxDriver`**（`uses_metal_for_decode = True`）：
  - `encode_window_ane()` 在 `asr_pool` 执行 `BlockWindowEncoder` + `whisper-800.mlpackage`（FP16）；
  - `decode_window()` 在 `mt_pool` 执行 `vq_adaptor` + `Qwen3-0.6B`（MLX 4-bit FP16），利用 `moss_runtime.py:211-220` 的 `_template_kv` 缓存热词前缀，并启用 `AlignedDraft` 容忍时间戳抖动与 80-call 熔断。
- **`CoreAiAneDriver`**（`uses_metal_for_decode = False`，Phase 3 启用）：
  - 封装 `luokelabs` 的 `moss_ane.py` 或 `MossKit`（通过轻量 Swift CLI/FFI 桥接），编码与解码全部在 `asr_pool` 的 ANE 上完成，**完全不碰 `mt_pool` 与 Metal GPU**。
- **`MossStreamState`**：统一持有环形音频缓冲、`SileroSpeechGate`、`SpeakerTracker`、可选 `WeSpeakerVoiceMatcher`（13 MB）、`AlignedDraft` token ID 缓存、日语罗马音/复读守卫，以及单调递增的样本水位计数器（满足 `app.py:176,220`）。

### 6.3 `engine/src/subtitle_service/local_pipeline.py` 最小侵入改造点

1. **扩展 `RecognizedSegment`（L194-199）**：向后兼容增加 `speaker: str | None = None` 与 `acoustic_events: tuple[str, ...] = ()`。
2. **`LocalBackend.__init__`（L2093-2145）**：
   - 增加 `self.uses_moss_ane_mlx = profile.asr.type == "moss_ane_mlx"` 与 `self.uses_moss_coreai_ane = profile.asr.type == "moss_coreai_ane"`；
   - 校验模型目录资产与可用磁盘空间（`< 15 GiB` 告警）；
   - 在 `warmup()` 中实例化对应驱动并完成全分桶预编译。
3. **`LocalSession.__init__`（L2209-2275）**：
   - 当 `moss_ane_mlx` 时：启动 `_run_moss_ane_encoder()`（`asr_pool`）+ `_run_moss_mlx_pipeline()`（`mt_pool` 单线程串行执行 MOSS 解码 + `HyMt3Translator` 翻译）；
   - 当 `moss_coreai_ane` 时：启动 `_run_moss_full_ane_asr()`（`asr_pool` 全 ANE 完成编码+解码）+ 复用现有 `_run_ane_mt_scheduler()`（`mt_pool` 独占 Metal GPU 执行翻译），实现 100% ANE ‖ GPU 并行。

### 6.4 热词与说话人透传（与 `mt_cache_contract.py` 100% 无损兼容）

1. **热词零开销缓存（ASR）+ 术语表对齐（MT）**：
   - ASR 侧将 `热词提示：词1, 词2, ...` 拼入 `<|audio_pad|>` 之前的默认 Prompt，由 `moss_runtime.py` 一次性预填充进 `_template_kv`，后续每个 500 ms tick **增量耗时为 0 ms**。提供 `update_hotwords()` 仅清空 `_template_kv` 即可热更新。
   - MT 侧将 `cfg.glossary` 追加到 `HyMt3Translator.SYSTEM_PROMPT`，保证专有名词译名一致。
2. **说话人透传不破坏 Rolling KV Cache**：
   - 送入 `HyMt3Translator.translate()` 与写入 `history: list[tuple[str, str]]` 的日语文本统一格式化为：
     ```python
     mt_input_ja = f"[{segment.speaker}] {segment.text_ja}" if (pass_speaker and segment.speaker) else segment.text_ja
     ```
   - 由于 `history` 与实际提示词完全一致，`mt_cache_contract.py` 的 `canonical_messages()`、`common_prefix_len()` 与 `reconcile_cache_ledger()` **零修改即可保持 100% KV 命中率**。
   - 在 `HyMt3Translator.SYSTEM_PROMPT`（`local_pipeline.py:2069`）追加规则 4：*“输入开头的 `[S01]`/`[S02]` 等标签仅表示说话人切换，用于判断主语与敬语关系，严禁在中文译文中输出该标签。”*
   - 在 `validate_zh_caption()` 前加一行防御清洗：`out = re.sub(r"^(?:\[S\d+\]\s*)+", "", out).strip()`。

### 6.5 配置模板（`engine/config/profiles.example.toml`）

```toml
# 方案 A（推荐首期）：M1 Pro 现即可运行，ANE 编码 ‖ MLX 4-bit FP16 解码
[profiles.m1-pro-moss-hymt3]
type = "local_pipeline"
label = "M1 Pro · MOSS 0.9B (ANE+MLX4) + Hy-MT3"
enabled = false

[profiles.m1-pro-moss-hymt3.asr]
type = "moss_ane_mlx"
device = "ane"
model_dir = "moss-transcribe-diarize-mlx-4bit-fp16"
coreml_encoder_file = "coreml/whisper-800.mlpackage"
wespeaker_model_file = "speaker.mlmodelc"
moss_step_ms = 500          # 若 30-45m 掉帧偏紧，放宽至 750 或 1000
moss_window_ms = 12000
moss_block_ms = 4800
moss_left_context_ms = 1600
moss_right_context_ms = 320
moss_agreement = 2
moss_max_decode_calls = 80
hotwords = []
pass_speaker_to_mt = true

[profiles.m1-pro-moss-hymt3.mt]
type = "hy_mt3_mlx"
model_revision = "9ea87838..."   # 替换为本地 profiles.toml 的完整 40 位 SHA
context_turns = 4

# 方案 B（演进配置）：需 macOS 27 (Core AI)，零 Metal GPU 全 ANE ASR
[profiles.m1-pro-moss-full-ane]
type = "local_pipeline"
label = "M1 Pro · MOSS 0.9B (Full ANE CoreAI) + Hy-MT3"
enabled = false

[profiles.m1-pro-moss-full-ane.asr]
type = "moss_coreai_ane"
device = "ane"
model_dir = "moss-transcribe-diarize-coreai-ane"
wespeaker_model_file = "speaker.mlmodelc"
moss_step_ms = 1000
moss_window_ms = 75000
moss_max_decode_calls = 80
hotwords = []
pass_speaker_to_mt = true

[profiles.m1-pro-moss-full-ane.mt]
type = "hy_mt3_mlx"
model_revision = "9ea87838..."
context_turns = 4
```

---

## 7. 分阶段开发计划与验收门控

### Phase 0：BF16→FP16 转换与 EP01 离线验真（1–2 天）
- 执行 `scripts/setup_moss_mlx_fp16.py`，确认 `model.safetensors` 零 BF16 残留。
- 用 `p0/` 的 EP01 整集音频跑流式离线回放，对比 `m1-pro-nemo-hymt3` 的 `32.21% CER`（2,117 次漏字）。
- **门控**：EP01 漏字次数至少减半（总 CER `< 18%`），无明显 BGM 幻觉或日语转罗马音崩坏。

### Phase 1：主路径 `moss_ane_mlx` 代码落地与单测（3–4 天）
- 落地 `config.py`、`moss_asr.py`（`AneMlxDriver` + `AlignedDraft` + 80-call 熔断/防罗马音/防复读守卫）、`local_pipeline.py` 与 `profiles.example.toml`。
- 补充 `engine/tests/` 单元测试：配置合法性校验、带 `[S01]` 前缀的 `mt_cache_contract` 账本一致性、标签剥离清洗、单调样本水位校验。

### Phase 2：`WeSpeaker` 13 MB 声纹接入与 M1 Pro 45 分钟压测（2–3 天）
- 接入 `speaker.mlmodelc` 跨窗声纹交接与 `≥ 1.5 s` 独白规则。
- 在 Chrome 播放 1080p（H.264/VP9 硬件解码）下跑 45 分钟 soak test，验收指标如下：

| 验收指标 | v4.0 现有基线 | Phase 2 验收目标 | 不达标时的调优 / 回退策略 |
| :--- | :--- | :--- | :--- |
| EP01 `delivered_asr` CER | 32.21%（2,117 漏字） | **< 18%**（漏字砍半以上） | 调整 `moss_agreement=1` 或增大 `moss_window_ms=16000` |
| 端到端首字延迟（P50 / P95） | 0.44 s / 0.81 s | **≤ 1.3 s / ≤ 2.2 s** | 保持 `moss_step_ms=500` 与 `AlignedDraft` 时间戳容忍 |
| 服务峰值 RSS / Swap | 3.16 GB / 0 MiB | **≤ 4.5 GB / 0 MiB** | 剪枝时强制 `mx.set_cache_limit(1 GiB)` + `mx.clear_cache()` |
| 30–45m 视频掉帧增量 | +1.050 pp（略超 1.000） | **≤ 1.000 pp** | 将 `moss_step_ms` 放宽至 `750–1000 ms`，或推进 Phase 3 全 ANE |

### Phase 3（条件触发）：macOS 27 全 ANE `CoreAiAneDriver` 与日语短窗蒸馏
- **触发条件**：M1 Pro 升级至 macOS 27，且 Phase 2 中 `ane_mlx` 仍导致 Chrome 30–45m 掉帧难以压至 `≤ 1.000 pp`。
- **关键动作**：
  1. 在 M1 Pro 上实测 `luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE` 的编译耗时与单步吞吐；
  2. 参考 `luokelabs/train/distill_enc.py` 加入日语语音（ReazonSpeech / Common Voice ja）重新蒸馏短窗编码器，补齐中英蒸馏缺少日语的短板；
  3. 启用 `CoreAiAneDriver`，切换至 100% ANE ‖ Metal GPU 物理并行。

---

## 8. 参考资料与源码索引

1. [lkyprogramer/live-video-tanslate](https://github.com/lkyprogramer/live-video-tanslate) — 目标项目主仓库（`config.py`、`local_pipeline.py`、`mt_cache_contract.py`、`app.py`、Stage 8 与 v4.0 评测报告）
2. [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) — 上游 0.9B 长音频转写与说话人分离模型（`arXiv:2601.01554`）
3. [luoji12103/MOSS-Transcribe-Diarize-MLX-4bit](https://huggingface.co/luoji12103/MOSS-Transcribe-Diarize-MLX-4bit) — 方案 A：800-Frame CoreML ANE 编码 + MLX 4-bit 解码流式实现
4. [luokelabs/moss-transcribe-diarize-ane](https://github.com/luokelabs/moss-transcribe-diarize-ane) — 方案 B：Core ML + Core AI 全 ANE 源码、`docs/engineering_notes.md` 与 `docs/results.md`
5. [luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE) — 方案 B 全 8-bit ANE / GPU 模型权重与 `speaker.mlmodelc`
6. [Tencent/LIVoice-Simul](https://github.com/Tencent/LIVoice-Simul) / [arXiv:2612.26159v1](https://arxiv.org/html/2612.26159v1) — 端到端同声翻译对比基线
7. [MLX vs GGUF Part 2: Isolating Variables](https://famstack.dev/guides/mlx-vs-gguf-part-2-isolating-variables/) — M1/M2 上 MLX BF16→FP16 转换性能实测依据
