# 实时日中字幕翻译：Stage 8 后续精简可执行优化方案（v3.2）

**编制日期：2026-12-08（2026-12-10 v3.1/v3.2，2026-12-14 补充纯 BGM 抑制收口）**  
**适用项目：`lkyprogramer/live-video-tanslate` · Apple M1 Pro（10 核 CPU / 16 核 GPU / 32 GiB 内存，macOS 26.7.2）**  
**定位**：作为日常执行的精简主方案，替代 [v2.0 联合方案](live_video_translate_tstt_cohere_integrated_plan_v2_2026-12-08.md)（v2 保留为 Cohere Core ML ABI 与 TSTT 算子数学参考手册）；v3.1 补充纳入 OpenAI Realtime API 实测及三项外部原生推理项目（`antirez/cohere-asr.c`、`justrach/nanoattention`、`rjwittams/earshot`）的源码级评估与融合结论。

---

## 1. 相对 GPT v2.0 的核心调整

v2.0 在 `AGENTS.md` 零假绿约束、Cohere Core ML 两套契约（FluidInference vs FluidVoice/Pipit）和对齐头边界上的技术判断扎实，但仅以 GitHub `bc6fbe7` 为基线，未纳入本机工作区进展、MT 主导瓶颈、已有流式 ASR 对照及后续原生推理底座实测。v3.0/v3.1 做以下核心纠偏与补充：

| 维度 | v2.0 原方案 | v3.1 调整后方案 | 调整依据 |
| :--- | :--- | :--- | :--- |
| **源码基线** | 假设停留于 `bc6fbe7`，将 Batch 4B、units→DOM 与 `aggregate` CLI 延后到 E00/S6 | **以当前本机工作区为基线**：Batch 4B 诊断、units→DOM 对齐、`aggregate` CLI 及 Stage 8 Round 1 脚手架/权重已全部就位 | 避免重复造轮子，先收口已有成果再增量推进 |
| **首轮对象** | E00（NeMo）与 C00+C01（Cohere）并列起跑，遗漏 MT 与 DeNA | **先执行已就绪的 Round 1（120s Chrome + DeNA Nemotron 3.5 + Hy-MT3-1.8B），再做 Cohere 2.0 极简首筛** | MT 占端到端延迟约 50%；DeNA 因果流式模型已在盘上，零等待即可与 NeMo/Cohere 同台比较 |
| **E / C 支线顺序** | E 与 C 平行推进 | **ASR 与 MT 选型先行（Phase 0+1）→ 仅当 NeMo 留用时启动 E 支线（Phase 2）** | 若 DeNA 或 Cohere 替换 NeMo-v2，投入在 `nemo_ane.mm` 的 E00–E08 优化将 100% 报废 |
| **E 支线内部排序** | E01（首层 gate 缓存）优先于 E02（beam joint GEMM） | **E02 先于 E01；E03–E09 全部移入条件附录池** | `decode_beam_ex` 仅在 miss 时调约 15–40 次 `pred_step`，但每轮 active frontier 调 ~200–350 次 `joint_logits` + `logsoftmax` + `partial_sort(3000)` |
| **Cohere 首筛形态** | 先建 C00/C02/C04 完整框架（4 个新 runner/eval + 14 类产物 + 5 层 parity + C07 双模型） | **优先用 `cohere-asr.c` (`make metal`) 做 0-venv 极简首筛**；隔离 `.venv-cohere` 退为可选交叉校验；移除 C07 出近期路线图 | 本机已具备 `Apple clang` + Metal SDK，可直接用原始 BF16 权重测同一 Dev60 + 22 事实 + 60–70s 音乐，一天出结论且不建新 venv、不装 Zig |
| **Cohere 生产备选（v3.1 新增）** | 仅考虑 MLX 全量或 FluidVoice 5s Core ML | **若 Phase 1 胜出，Phase 2 分支 A2 增加 `nanoattention/src/cohere`（Zig + Metal 3 Q8/Q5）与 FluidVoice Core ML（ANE）双路对比** | `nanoattention` 源码可控、Q8+Q5 仅 ~526 MB、支持 GPU FFT 与 batch-8 解码及不毁全文的 10ms 对齐；需实测其 Metal GPU 与 MLX MT 的双开争用对比 FluidVoice ANE 隔离 |

---

## 2. 冻结现状与已验证事实

- **设备与工具链**：Apple M1 Pro（32 GiB）、`macOS 26.7.2`、`Swift 6.4.2`、`Python 3.12.12`。
- **现役生产基线**：`ReazonSpeech NeMo-v2 619M` ANE `hybrid`（`max_segment_s=2.8`, `vad_pause_ms=180`, `overlap_ms=350`, `pad_ms=500`） + MLX `Qwen3-4B-Instruct-2507-4bit`（`context_turns=4`）。
- **Batch 4B 已确认事实**（[b4b_asr_diag_summary.json](../p0/evidence/stage8-batch4b-20261127/b4b_asr_diag_summary.json)）：
  - **CPU vs ANE parity（Dev60, N=850）**：CPU beam 与 ANE beam 均是 `284/850` 编辑（`cer_delta=0.0`，`56/60` 文本完全一致）→ **Core ML 转换不是识别率瓶颈**。
  - **Merge-first beam**：Dev60 变差 `+11` 编辑，`168 cues` 仅 `-5` 编辑 → **继续保持现役 hybrid**。
  - **Top-4 oracle N-best（20 条难例）**：仅 `6` 条部分改善、`0` 条完全恢复 → **NeMo 619M 声学上限已确认**。
  - **`hybrid` 解码耗时分布（`window_0_600s_168cues`）**：全量 `decode P50/P95 = 22.68 / 203.63 ms`，`total P50/P95 = 47.76 / 228.05 ms`；在触发 beam 的 **`47/168`（28.0%）** 子集上，`decode P50/P95 = 154.67 / 262.31 ms`（`total P50/P95 = 178.07 / 294.08 ms`，占 ASR 总耗时 **87%–89%**）。
- **端到端主要瓶颈（Stage 7 / Stage 8 120s 数据）**：
  - **ASR 质量**：EP01 全集 CER `37.02%`，Dev60 `33.65%`（per-unit）/ `30.82%`（concat）。
  - **MT 延迟与语义上限**：120s Chrome 中 `Qwen3-4B-4bit` `mt_p50/p95 = 297.78 / 554.96 ms`，占 `seg_end→ws`（`646.63 / 987.52 ms`）约 **50%**；且 18 条难例中有 11 条触及小模型上限（`ポケベル`、`シャーペン`、`30分の1`、`湯飲み`、`運んでもらえて`）。
- **本机环境约束（实测）**：
  - `engine/.venv` 已安装 `mlx==0.32.4`、`mlx-lm==0.31.3`、`mlx-audio==0.6.7`（仅含 v1 `cohere_asr`，**无 `cohere_asr_v2`**）、`transformers==5.22.1`（`CohereAsrConfig` 仍为 v1：`max_position_embeddings=1024`, `hidden_act='relu'`, `num_key_value_heads=None`）、`sherpa-onnx==2.0.1`，**未安装 `coremltools`**。
  - 因此 **Cohere 2.0 必须使用独立隔离 venv**，严禁就地升级 `engine/.venv` 破坏已冻结的 `Qwen3 / Hy-MT3` 运行环境。
- **本机已有补链与 Round 1 就绪产物**：
  - 本地已有 [chrome_alignment.py](../p0/stage8_eval/chrome_alignment.py)、[aggregate.py](../p0/stage8_eval/aggregate.py)（含 `structural_dom` 与 CLI `main()`）、[acceptance.py](../p0/stage8_eval/acceptance.py)（含 `_eval_short_playback()`，含全 3 臂 `resource_abort` / `swap_growth_mib` 门禁）、[run_chrome.mjs](../p0/stage8_eval/run_chrome.mjs) 改动，以及 Round 1 全套脚本与权重缓存（[stage8-2026-12-01 README](experiments/stage8-2026-12-01/README.md)），并已收口同步至 `main`（`60b7301`）。
- **OpenAI Realtime API 实测基线（2026-12-09 隔离沙盒脚本验证）**：
  - **方案 B（`gpt-live-transcribe`，`$0.017/min`）**：GA 接口不支持 `server_vad`；Dev60 `per_unit CER 36.59% / concat 32.12%`（`dist=311`），劣于本地 `NeMo-v2 ANE hybrid`（`33.65% / 30.82%`, `dist=286`；paired `16/18/26`）且出现跨语种污染、剧名/数字错听、短句漏字与严重幻觉 → **明确淘汰**。
  - **方案 A（`gpt-realtime-translate`，`$0.034/min`）**：`60–70s` 纯 BGM `0` 幻觉、`0` 假名/繁体泄漏，~`200 ms` 平滑流式译文，在寒暄短句、`30分の1`、`運んでもらえて`、`シャーペン` 上优于本地 `Qwen3-4B`；但数字（`52分`）、专名、术语词表不可控，无句末/turn-end 事件且强制下行 ~`375 kbps` 音频 → **仅保留为可选云端 Profile 备忘，不替代本地主线**。

### 2.1 三项外部原生推理项目源码级评估结论（2026-12-10 补充）

| 项目（已审阅提交） | 硬件与精度 | 与本项目融合定位 | 已证实优势 | 关键硬伤 / 阻塞项 |
| :--- | :--- | :--- | :--- | :--- |
| **`antirez/cohere-asr.c`** (`eb75eec`) | Metal GPU / OpenBLAS；BF16 磁盘 → Metal FP16 (`Nano ~1.05 GiB` / `2B ~4.25 GiB`) | **Phase 1 零 venv 离线首筛引擎**（**不上生产**） | 本机 `clang` + Metal SDK `make metal` 开箱可编，零 Python/Zig 依赖；原始精度直接对标 Cohere 2.0 Nano/2B | `decode()` 每 token 同步 `waitUntilCompleted`；仅静态 `.a`；无取消/无 `stop_reason`（触及 `512` 上限会在触发 `emit()` 后返回 `NULL`）；`s->failed` 不可恢复；`timing.c` 对齐失败直接抹除全文 |
| **`justrach/nanoattention`** (`9bf0e83`) | Apple7 安全 Metal 3；MT 仅支持 `lfm2/3`, `qwen3_5`, `qwen4_moe`；ASR `src/cohere/` 为 Q8（Nano dec 重包 `Q5-g32`，`~526 MB` / 2B `~2.40 GB`） | **MT：仅作参考（不兼容）**<br>**ASR：Phase 2 分支 A2 有力竞争底座** | `src/cohere/` 支持 GPU log-mel FFT、batch-8 间接 GPU 解码、Accelerate 并行 10ms `ja` 对齐（未对齐不毁全文） | **MT 侧**不支持 `qwen3`（`Qwen3-4B`）与 `hunyuan_v1_dense` + 8-bit（`Hy-MT3`），且 `kv_cartridge` 不解决 `context_turns=4` 滑窗左淘汰；**ASR 侧**本机缺 Zig `0.17.0+`、仅 `.a`、无 `stop_reason`/取消、需实测与 MLX MT 的 GPU 争用 |
| **`rjwittams/earshot`** (`1fae563`) | 浏览器 WebGPU/WASM；Cohere 2.0 Q4 asym (`~286 MB` / `1.27 GB`) + Bergamot `intgemm8` WASM MT | **仅作未来“纯浏览器零后端降级模式”参考** | 自研 7 核 WGSL 批解码（`18ms → 1.5ms/tok`）、外部权重绕过 WASM heap、`align.ts` 完整无空格 `ja` BPE 对齐 | MV3 CSP 阻塞（CDN/`new Function`/Blob）；`live.ts` 纯能量 VAD 在日剧 BGM 下易粘连；缺 `ja` Q4 精度评测；Bergamot `ja→en→zh` 两跳质量远逊本地 MT；无 `stop_reason`/取消；WebGPU 同样争抢 GPU |

---

## 3. 必须守住的红线（对齐 `AGENTS.md`）

1. **字幕生命周期与终态不变量**：每个对外可见 cue 绑定唯一递增 `seq` 与 `session_id`/epoch，终态只能是合法 EOS `caption` 或显式 `caption_discard`；禁止静默丢弃、跨句复用 `seq` 或假造 `eos`。
2. **异步取消与降级契约**：每次 draft 使用独立不可复用的 `threading.Event` 与单调 `draft_gen`；严格区分“时间戳过滤后合法为空”与“无可用时间戳”。
3. **零假绿评测与系统资源守卫**：缺测字段、零帧、缺 manifest 一律保留 `None` / `BLOCKED` / `FAIL`；统一输出 `diagnostic_raw`、`valid_only` 与固定分母 `delivered`；macOS 启动前须满足 `kern.memorystatus_vm_pressure_level == 1`（normal），运行中 `swap_growth > 256 MiB` 或持续黄/红压力 `>= 10s` 立即中止（`run_round1_guard.py` / `run_chrome.mjs` 原生强制）。
4. **测试真实性与只读对抗评审**：新源码与测试禁止硬编码本机绝对路径；非 trivial 改动汇报前须经独立只读 subagent 对抗评审。

---

## 4. 三阶段可执行路线图

```mermaid
flowchart TD
    P0["Phase 0: 执行已就绪 Stage 8 Round 1<br/>(120s Chrome 三臂 / DeNA Nemotron 3.5 / Hy-MT3-1.8B)"]
    P1["Phase 1: cohere-asr.c Metal 极简首筛 Cohere 2.0 Nano & 2B<br/>(同 Dev60 PCM + 22 冻结事实 + 60-70s 音乐, 0 新 venv)"]
    G{"横向决策闸门<br/>ASR 四方同表 + MT 两方同表"}
    BA1["Branch A1: DeNA Nemotron 3.5 胜出<br/>停止 Cohere 与 E 支线，接入 sherpa 因果流式 ASR"]
    BA2["Branch A2: Cohere 2.0 Nano 明显胜出<br/>停止 E 支线；同场对比 FluidVoice 5s ANE 与 nanoattention Metal 3"]
    BB["Branch B: 新 ASR 均未过门槛，保留 NeMo-v2<br/>仅做精简 E 支线: 先做 E02 joint SGEMM，视结果决定是否补 E01"]
    BM["MT 线并行决策<br/>Hy-MT3-1.8B 若过门禁，单独推进接入与真 Chrome 长跑验收"]

    P0 --> P1 --> G
    G -->|DeNA 胜出| BA1
    G -->|Cohere Nano 胜出| BA2
    G -->|新 ASR 均未达标| BB
    P0 --> BM
```

### Phase 0：执行已就绪的 Stage 8 Round 1（0 新开发，最高优先级）

1. **前置核查**：确认端口 `18765` 空闲、输出目录未残留半成品、macOS 内存压力为 `level == 1`（normal）：
   ```bash
   /usr/sbin/sysctl vm.swapusage kern.memorystatus_vm_pressure_level
   lsof -nP -iTCP:18765 -sTCP:LISTEN || echo "PORT_18765_FREE"
   ```
2. **0A — 120s 真实 Chrome 三臂配对验收 & 单位聚合**：
   ```bash
   engine/.venv/bin/python -B p0/evidence/stage8-round1-20261201/chrome/run_arms.py candidate subtitles_off deployed
   PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.aggregate \
     --thresholds docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json \
     --units p0/evidence/stage8-round1-20261201/alignment/units_120s.jsonl \
     --expected-eligible-units 26 \
     --output p0/evidence/stage8-round1-20261201/chrome/aggregate_report.json \
     p0/evidence/stage8-round1-20261201/chrome/candidate \
     p0/evidence/stage8-round1-20261201/chrome/subtitles_off \
     p0/evidence/stage8-round1-20261201/chrome/deployed
   ```
3. **0B — ASR 对照（现役 NeMo ANE vs DeNA Nemotron 3.5 560ms INT8 vs NVIDIA Nemotron 3.5）**：
   ```bash
   PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.run_round1_guard \
     --log p0/evidence/stage8-round1-20261201/asr/guard_asr.jsonl \
     asr -- \
     --pcm .model-cache/stage8-round1/asr/ep01_dev60.pcm \
     --media "$EP01_MKV" \
     --units p0/evidence/stage8-batch2-20261126/ep01_dev60_units.jsonl \
     --ane-dir .model-cache/nemo-ane \
     --reazon-gguf .model-cache/speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf \
     --dena .model-cache/stage8-round1/asr/dena \
     --nvidia .model-cache/stage8-round1/asr/nvidia \
     --out p0/evidence/stage8-round1-20261201/asr \
     --replay 13 35.94 \
     --annotated-music 60 70
   ```
4. **0C — MT 对照（Qwen3-4B-4bit vs Hy-MT3-1.8B MLX 8-bit）**：
   ```bash
   PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.run_round1_guard \
     --log p0/evidence/stage8-round1-20261201/mt/guard_qwen3.jsonl \
     mt -- qwen3 --out p0/evidence/stage8-round1-20261201/mt \
     --snapshot .model-cache/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
   PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.run_round1_guard \
     --log p0/evidence/stage8-round1-20261201/mt/guard_hy_mt3.jsonl \
     mt -- hy_mt3 --out p0/evidence/stage8-round1-20261201/mt \
     --snapshot .model-cache/stage8-round1/Hy-MT3-1.8B-MLX-8bit
   PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.run_round1_mt \
     summarize --out p0/evidence/stage8-round1-20261201/mt
   ```

---

### Phase 1：Cohere Transcribe 2.0 Nano / 2B 极简首筛（优先 `cohere-asr.c` 零 venv 验证，约 0.5 天）

**目标**：用最小成本回答唯一问题——Cohere 2.0 Nano（450M）/ 2B 在同一日剧 Dev60 上是否显著强于 NeMo-v2 和 DeNA Nemotron 3.5，且不破坏弱语音与 BGM 鲁棒性？

1. **优先零污染执行路径（不改 `engine/.venv`、不急装 Zig）**：
   - 在外部克隆目录 `$COHERE_ASR_C_DIR` 直接执行 `make metal` 编译原生 CLI（本机 `Apple clang` + Metal SDK 已验证兼容）。
   - 锁定官方 BF16 revision 与 `trust_remote_code=False`（Nano `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`、2B `48365bd792a8542f8a833ee468c261106a9dc80d`）下载至独立缓存并记录 SHA-256。
   - 若后续需与 PyTorch/MLX 做官方同模型 5 样本交叉比对，再按需单建独立 `.venv-cohere`（严禁就地修改 `engine/.venv`）。
2. **复用同一输入与零假绿合同（不建重型平台）**：
   - 编写单个轻量评测包装脚本（不修改 `cohere-asr.c` 主逻辑，仅做单元切分与结构化收集），直接复用 `ep01_dev60.pcm`、`ep01_dev60_units.jsonl`（N=850）、`asr_facts_frozen.json`（22 条关键事实）、`60–70s` 纯音乐探针及 [score.py](../p0/stage8_eval/score.py) 的 `score_asr` / `normalize_ja_v2`。
   - 固定参数：显式传 `-l ja --verbatim`、不启用 `--timestamps`（规避 `timing.c` 对齐失败时整句返回 `NULL` 掩盖纯转写上限）、单窗输入（`segment_sec=35` 避免 `quiet_cut` 误切）。
   - 每条记录必须捕获完整结构化状态：`status`（`success` / `legal_empty` / `length_limit` / `error`）、`stop_reason`、`compute_ms`（缺测填 `None`，禁止填 `0`）；**若 stderr 出现 `512-token limit` 或进程返回非零，强制记为 `length_limit` / `error`，严禁按非空输出或静默为空放行**。
3. **同表对比与首筛晋级门禁**：
   - 输出 `NeMo-v2 vs DeNA Nemotron 3.5 vs Cohere-Nano vs Cohere-2B` 四方汇总表 + 逐句错误转移矩阵（S/D/I 拆分，重点关注**弱语音/短应答删除 `D` 是否激增**与**60–70s 音乐误报**）。
   - **Pass 门槛（任一成立且无否决项）**：
     - 相比 NeMo-v2：Dev60 CER 降低 **≥ 2.0 个百分点**，或 22 条冻结事实错误相对降低 **≥ 20%**；
     - 正确对照样本零新增关键否定/数字/授受退化，音乐区间无明显幻觉暴增；
     - 若 Nano 达标，直接把 Nano 输出送入 Round 1 胜出 MT（`Qwen3-4B` 或 `Hy-MT3-1.8B`），确认**下游中文译文同步改善**。

---

### Phase 2：按证据单向分叉（不做两头押注）

- **分支 A1（DeNA Nemotron 3.5 胜出）**：
  - 优先推进 `sherpa-onnx` 因果流式 ASR 集成（开发量最小、天然契合实时 64ms 推流、零 GPU 争用），**终止 Cohere 在线迁移与 E 支线**。
- **分支 A2（Cohere 2.0 Nano 明显胜出，显著优于 NeMo 与 DeNA）**：
  - **停止 E 支线**，并**跳过不适合生产的 `cohere-asr.c`（每 token 同步阻塞 + 1.05 GiB FP16）与纯全量 MLX 长期方案**，对以下两条生产运行时做受控最小双开验证（以真实 `120s Chrome` + 胜出 MT 并行下的 `seg_end→ws` 与 `mt_p95` 裁决）：
    - **路线 A2-1（ANE 隔离优先）：FluidVoice-Labs 5s 短桶 Core ML bundle + 最小常驻 Swift worker**：保持 ANE 物理隔离，实施前按 [v2 第 20.4 节](live_video_translate_tstt_cohere_integrated_plan_v2_2026-12-08.md#L1150-L1161) 必改 4 点：固定 `ja`、真实区分 EOS 与 budget、删除 `evenlySpaced` 假时间戳降级、禁止静默 `.cpuOnly` 回退。
    - **路线 A2-2（全自控 Metal 3 + 10ms 对齐）：`$NANOATTENTION_DIR/src/cohere/`（Zig `0.17.0+`）**：利用 Q8+Q5（~526 MB）、GPU FFT、batch-8 间接解码与 Accelerate 并行 10ms `ja` 对齐；前置必改 4 点：为 `build.zig` 增加 `.dylib` 动态库导出（不依赖 Lean proofs）、在 `c_api.zig` 暴露真实 `eos_seen`/`stop_reason`、新增运行中原子取消检查点、并通过 120s 双开压测证明与 MLX MT 共享 Metal GPU 不拉爆 `mt_p95`。
  - 仅在跨切片去重确实成为问题时，按 v2 第 18 节（C03）启用 CTC+boundary 时间戳诊断。
- **分支 B（新 ASR 均未过质量门槛，NeMo-v2 继续服役）**：
  - 仅启动精简版 E 支线：在 [nemo_ane.mm](../engine/native/nemo_ane.mm) 的 `decode_beam_ex` 实现 **E02（同轮 active frontier `joint` SGEMM，约 100 行 C++）**，先比 `B=1` 与实际 active 行批处理的 token/frame 100% parity 及 hybrid-triggered P50/P95（目标压低 `154.67 / 262.31 ms` 尾部）。
  - 若 E02 之后 `pred_step` 占比仍高，再补 **E01（首层 gate 缓存，先试 64/256 行）**。
- **MT 线（独立并行）**：
  - 若 Round 1 中 `Hy-MT3-1.8B` 质量不劣于（或优于）`Qwen3-4B`、无假名泄漏/保护组反转且延迟显著逼近或低于 600ms P95 参考，立即单独推进 MT 替换并走 120s Chrome 配对验收 + 未见剧集 holdout / 45m+10m soak 终审。

---

## 5. 明确延后 / 移出主路线的项目

以下内容在无明确新证据前**不立项、不编码**：
- **C07（双 ASR 选择性复核 R0/R1/R2）**：32 GiB M1 Pro 下双 ASR + MT + Chrome 内存与调度复杂度过高，按 `T6` 先例跳过。
- **E03 / E05 / E06 / E07 / E08 / E09**：greedy 仅 `22.7 ms` P50；W8A8 引入二次量化误差；`2.8s` 短切片 raw-mel 缓存复用率低；Core ML 图已预融合；自建线程池/WASM 收益不匹配。
- **`nanoattention/src/mega/` 移植作 MT 引擎**：不支持 `Qwen3` dense 与 `Hy-MT3`（`hunyuan_v1_dense` + 8-bit 加速 + tokenizer 不兼容），且 `kv_cartridge` 不支持 `context_turns=4` 滑窗左淘汰；仅借鉴其 Apple7 Metal 调优经验。
- **`cohere-asr.c` 生产化改造与 `earshot` MV3 浏览器内推理 / Bergamot MT**：`cohere-asr.c` 仅服务 Phase 1 离线首筛；`earshot` 受限于 MV3 CSP、纯能量 VAD 抗 BGM 风险及 Bergamot `ja→en→zh` 翻译差距，暂不接入当前主线 Chrome 扩展，仅作未来零后端轻量降级模式的架构参考。
- **OpenAI 方案 B（`gpt-live-transcribe`）**：Dev60 实测劣于本地 NeMo 且不可配 VAD，已淘汰。
- **重型新评测框架**：不新建 `run_tstt_native.py`、`tstt_native_eval.py`、`run_cohere_screen.py`、`cohere_eval.py` 及 `asr-experiment-decision-v2` 14 文件平台；沿用现有 `p0/stage8_eval/` 模块做最小增量扩展。

---

## 6. v3.2 执行收口与分叉裁决（2026-12-10）

以下结论均在 `kern.memorystatus_vm_pressure_level == 1`、`swap_growth_mib == 0.0`、`resource_abort == false` 条件下串行实测得到：

### 6.1 Phase 0：Stage 8 Round 1 实测结果
- **0A（120s 真实 Chrome 三臂配对，`candidate = m1-pro-nemo` + `Qwen3-4B`）**：
  - `ws_finals == dom_finals = 32/32`，`silent_final_drops = 0`，`shrink_flickers = 0`，`structural_dom = 26/26 (100%)`，`<= 2000ms` 达成率 `88.46%`（`23/26`），`unit_end→final_dom P50/P95 = 836.13 / 2097.38 ms`，`seg_end→ws P50/P95 = 653.42 / 976.37 ms`，`mt P50/P95 = 355.80 / 539.54 ms`，`srv_peak_rss = 2482.9 MiB`。
  - `stability_verdict = PASS`（`G0/G1/G3 PASS`）；整体验收因 `HOLDOUT_MISSING`（及 `deployed` 历史 Stage 7 缺失对照）呈 `verdict = BLOCKED`。
- **0B（Dev60 ASR 三方同台，`N=850`）**：
  - `ReazonSpeech NeMo-v2 ANE hybrid`：`per_unit CER 33.65% / concat 30.82%`（`dist = 262`），`0/60` 空输出，`P50/P95 = 49.76 / 255.93 ms`（`60–70s` 纯音乐 `4/4` 有幻觉）。
  - `DeNA Nemotron 3.5`：`per_unit CER 44.47% / concat 40.82%`（`+10.82 pp`，`7/60` 空输出，`P50/P95 = 403.27 / 686.27 ms`）；`NVIDIA Nemotron 3.5`：`per_unit CER 55.29% / concat 52.94%`（`+21.65 pp`，`17/60` 空输出，`P50/P95 = 307.12 / 512.76 ms`）→ **分支 A1（Nemotron 3.5 替代 NeMo-v2）终止**。
- **0C（MT 双方对比，`N=26`）与受控消融**：
  - `clean_jp`：`Hy-MT3-1.8B-MLX-8bit`（基线 `25/26 valid`，`1` 例 `cue 89` 假名泄漏，`P50/P95 = 354.00 / 472.15 ms`，峰值内存 `2201.78 MiB`，`chrF2 case_mean/concat = 12.48 / 13.10`）在质量、延迟与内存上全面优于 `Qwen3-4B`（`26/26 valid`，`785.05 / 958.83 ms`，`2736.92 MiB`，`chrF2 = 9.01 / 11.49`）。
  - `live_asr_ja`：`Hy-MT3` `26/26 valid`，`kana = 0`，`P50/P95 = 366.90 / 566.99 ms`，`chrF2 = 14.54 / 17.47`（`Qwen3-4B` 为 `708.35 / 1197.87 ms`，`chrF2 = 12.48 / 15.53`）。
  - 后续受控消融选定 **`H2_multiturn_kv`**（原生 `chat_template.jinja` + `-1e9` 假名 logit mask + 滚动 `mt_cache_contract` KV cache）：`clean_jp` 与 `live_asr_ja` 均 `26/26 valid`、`0` 假名泄漏（修复 `cue 89`）。

### 6.2 Phase 1：`cohere-asr.c` Metal 零 venv 首筛裁决
- **Dev60（`N=850`）+ 22 条冻结事实 + `60–70s` 纯音乐探针**：
  - **`Cohere 2.0 Nano`**：`60/60 success`，`per_unit CER 36.35% / concat 36.00%`（较 NeMo-v2 `+2.71 pp` / `+23` 编辑），`P50/P95 = 51.82 / 80.92 ms`，`60–70s` 音乐 `0/4` 幻觉。
  - **`Cohere 2.0 2B`**：`59 success / 1 legal_empty`（`ep01-c0038`），`per_unit CER 34.71% / concat 33.29%`（较 NeMo-v2 `+1.06 pp` / `+9` 编辑），`P50/P95 = 169.60 / 255.89 ms`，`60–70s` 音乐 `0/4` 幻觉，且在冻结事实 `ep01-c0003/0004/0010/0038` 退化。
- **裁决**：Nano 与 2B 均未达到相对 NeMo-v2 降低 `>= 2.0 pp` 的晋级门槛 → **分支 A2（Cohere 在线迁移，含 FluidVoice ANE 与 `nanoattention/src/cohere`）终止；ASR 确定锁定为分支 B（`NeMo-v2 ANE`）**。

### 6.3 MT 主线生产接入、真实 120s Chrome 配对验收与默认档切换
- **工程接入（`hy_mt3_mlx` / `m1-pro-nemo-hymt3`）**：[config.py](../engine/src/subtitle_service/config.py)、[local_pipeline.py](../engine/src/subtitle_service/local_pipeline.py) 新增 `HyMt3Translator`（`-1e9` 全词表假名遮罩、`EXPECTED_EOS_IDS={120020}`、`repetition_penalty=1.05`、滚动 KV cache）与 [profiles.example.toml](../engine/config/profiles.example.toml) 模板，并通过独立只读对抗评审与全套 `121 passed` pytest 验证。
- **120s 真实 Chrome 验收（`candidate_hymt3` vs `0A candidate`）**：
  - `mt P50/P95`：`355.80 / 539.54 ms` → **`192.78 / 273.39 ms`**（`-45.8% / -49.3%`）
  - `seg_end→ws P50/P95`：`653.42 / 976.37 ms` → **`439.86 / 766.92 ms`**（`-32.7% / -21.5%`）
  - `structural_final_by_2000ms_rate`：`88.46% (23/26)` → **`100.0% (26/26)`**
  - `unit_end→final_dom P50/P95`：`836.13 / 2097.38 ms` → **`631.26 / 1814.83 ms`**
  - `srv_peak_rss`：`2482.9 MiB` → **`1370.0 MiB`**（`-1.11 GiB`）
  - `ws_finals == dom_finals = 33/33`，`silent_final_drops = 0`，`shrink_flickers = 0`，`repairs = 0`，`kana_leaks = 0`。
- **默认配置与后续主线**：本机运行配置 `engine/config/profiles.toml`（gitignored）已切换为默认 `m1-pro-nemo-hymt3`（仍需补齐未见剧集 holdout 与长跑 soak 以关闭 `G2/G4`）。当前主线工程转向分支 B：**E02**（[nemo_ane.mm](../engine/native/nemo_ane.mm) `decode_beam_ex` active-frontier 批量 `joint` SGEMM）→ 按内部阶段拆解实测决定是否继续 **E01** / `logsoftmax` → 未见剧集 holdout + 长跑 soak 终审。

### 6.4 分支 B：精确 W8A32 NEON + 融合 LSTM + 分块批量 Joint 实测收口
- **负结果排障与根因定位**：
  - 初版 FP32 `cblas_sgemm` E02 虽达到 100% parity，但在 `47/168` hybrid 触发子集无明显增益（`decode_ms P95 223.42 → 224.52 ms`），且 `mode=1`（全量 168 cues）退化 `+4.3% ~ +11.0%`（`VECLIB_MAXIMUM_THREADS=1/2/4` 排查确认非线程池干扰）。
  - `decode_beam_ex` 内部分段拆解（`47/168` 触发子集，`4496` 轮 / `13387` active 行）：`pred_step` 占 **65.5%**（`4425.91 ms` / `5255` cache misses），`joint` 占 **30.8%**（`2080.92 ms`），`logsoftmax + topk + sort/merge` 合计仅 **3.7%**。原因在于 GGUF 解码矩阵原为 `Q8_0`（`~9.44 MB`），启动时解压成 `35.5 MB` FP32 后超出 M1 Pro 12 MiB L2 Cache。
- **最终优化方案（[nemo_ane.mm](../engine/native/nemo_ane.mm)）**：
  - 保留 `Q8_0` 解码矩阵为 L2 驻留 `int8 + float scale`（约 `10 MB`，零二次权重量化、激活维持 FP32 零激活量化，并保留非 Q8/非 32 对齐张量的 `load_f32` + `cblas_sgemv` 回退路径），实现 `dot32_w8a32`、单遍融合两矩阵 `matvec_q8_fused2_range`、`M >= 512` 4 线程 `dispatch_apply` 及支持任意 `B >= 1` 的 4-row 分块 `matmul_q8_batch_range`。
- **Parity 与延迟实测（`baseline` vs 最终 `w8a32`，Dev60 + `window_0_600s_168cues` 双轮）**：
  - **100% Exact Parity**：Dev60（`60/60`, modes `0/1/2/3`）与 `window168`（`168/168`, modes `0/2/1` × 双轮）`text`、`[(token_id, frame)]`、`beam_triggered`、`nbest` 结构完全一致（`max_raw_score_diff <= 1.3e-5`）。
  - **`mode=2`（hybrid）`47/168` 触发子集 `decode_ms`**：Mean `131.63–138.83 → 55.48–56.49 ms`（`-57.9% ~ -59.3%`），P50 `126.31–133.58 → 53.43–55.92 ms`，P95 `197.35–221.61 → 83.37–91.08 ms`；全量 168 cues `total_ms`（含 ANE）P95 `186.64–198.75 → 93.90–95.19 ms`（`< 100 ms`）。
  - **`mode=0`（greedy）全量 168 cues `decode_ms`**：Mean `14.06–14.72 → 8.64–10.08 ms`（`-28% ~ -41%`）。
  - 已通过全套 `122 passed` pytest（新增 [test_m1_pro_hq.py](../engine/tests/test_m1_pro_hq.py) 真机多模式与中途取消测试）及独立只读对抗评审（0 Critical / 0 High，3 Medium 已修复并复验）。鉴于 ASR hybrid P95 已压至 `< 100 ms`，暂不推进微收益的 E01/`logsoftmax` 调优，下一步优先转向联合栈 120s Chrome 验证及 soak / holdout 验收。

### 6.5 合并栈 120s 真机 Chrome 配对验收（`W8A32 NeMo-v2 ANE + Hy-MT3`）
- **运行身份与资源守卫**：代码基线 `HEAD = edec0c3`，`libnemo_ane.dylib` SHA-256 = `a9fc9a80b6ecd9edee19628e2e13015d93e601f4b31c178f3235d8f502cfdea3`；全程 `memory_pressure == 1`、`swap_growth_mib = 0.0`、`resource_abort = false`。
- **三代 120s 真机 Chrome 横向对比**（对齐门限：`expected_eligible_units = 26`，无字幕对照 `subtitles_off` 掉帧率 `7.363%`）：

| 指标 | 第 1 代 (`0A candidate`: FP32 NeMo + Qwen3-4B) | 第 2 代 (`candidate_hymt3`: FP32 NeMo + Hy-MT3) | 第 3 代合并栈 (`candidate_w8a32_hymt3`: W8A32 NeMo + Hy-MT3) |
| :--- | ---: | ---: | ---: |
| **ASR `asr_end total_ms` (P50 / P95 / Max)** | `52.10 / 175.72 / 235.80 ms` | `52.55 / 184.85 / 198.23 ms` | **`46.10 / 102.92 / 108.15 ms`** |
| **ASR `asr_end decode_ms` (Mean / P95)** | `33.86 / 140.56 ms` | `32.22 / 140.92 ms` | **`18.43 / 68.26 ms`** |
| **MT `mt_p50 / mt_p95`** | `355.80 / 539.54 ms` | `192.78 / 273.39 ms` | **`182.47 / 271.83 ms`** |
| **端到端 `seg_end→ws` (P50 / P95)** | `653.42 / 976.37 ms` | `439.86 / 766.92 ms` | **`371.11 / 764.28 ms`** |
| **DOM `unit_end→final_dom` (P50 / P95)** | `836.13 / 2097.38 ms` | `631.26 / 1814.83 ms` | `693.86` / **`1789.87 ms`** |
| **`<= 2000ms` 单元上屏率** | `88.46% (23/26)` | `100.0% (26/26)` | **`100.0% (26/26)`** |
| **生命周期（`ws==dom`, drops / flickers）** | `32/32`, `0 / 0` | `33/33`, `0 / 0` | **`32/32`, `0 / 0`**（`repairs=0, kana=0`） |
| **视频掉帧率 / 服务峰值 CPU** | `4.418%` / `57.1%` | `5.613%` / `69.0%` | **`6.863%`** / **`68.6%`** |
| **服务峰值 RSS** | `2482.9 MiB` | `1370.0 MiB` | `3035.5 MiB`（全程平稳 `3013.3→3035.5 MiB`，`+22.2 MiB`） |

- **门禁与工程结论**：
  - W8A32 4 线程 NEON 解码与 Metal GPU `Hy-MT3` 并行零争用、零掉帧回归，实播 `asr_end` P95 下降 `44.3%`（`184.85 → 102.92 ms`），端到端 `seg_end→ws` P50 压缩至 `371.11 ms`（相对第 1 代累计 `-43.2%`）。
  - 本轮 `stability_verdict = PASS`（`G0/G1/G3 PASS`）；整体验收呈 `BLOCKED` 仅因缺少独立未见剧集（`G4: HOLDOUT_MISSING`）以及 Stage 7 `deployed` 臂缺少单元级 DOM 历史对照。
  - **收口评估**：剩余端到端等待主要来自前端 VAD / 切分窗（而非仅占 `46ms + 182ms` 的推理计算），继续做算子微调（E01 / `logsoftmax`）边际收益极低；后续聚焦 **纯 BGM 幻觉抑制**、**EP01 `45m+10m` soak** 与 **未见剧集 holdout 闭环**，或直接日常使用。

### 6.6 纯 BGM 音乐幻觉双层抑制与零退化收口（2026-12-14）

- **背景与实测分布**：
  - 全集 EP01（`2690s`，`947` 个流式 VAD 分片，`17` 段纯 `'♪～'` 约 `200s`）中，前端流式 Silero VAD（`threshold=0.5, min_speech_duration=0.15s`）已拦截 `16/17` 段纯 BGM；离线探针 `60–70s` 的 `4/4` 幻觉源自无前端 VAD 直调 `NeMo-v2 ANE` 时的两类根因：`hybrid` 模式无置信下限覆盖 `greedy`，以及 `greedy` 在纯音乐上偶发高分短叹词。
- **两层最小充分改动**：
  1. **C++ `hybrid` 低置信 beam 门限**（[nemo_ane.mm](../engine/native/nemo_ane.mm)）：在 `nemo_ane_transcribe_diag` 与 `nemo_ane_transcribe` 中统一引入 `kHybridBeamMinNormScore = -0.75`，仅当 `count_speech_codepoints(txt_b) > g_chars && best_norm >= -0.75` 时允许 `beam` 替换 `greedy`。重编 `.model-cache/nemo-ane/libnemo_ane.dylib`（SHA-256：`449ec2be980bec3b6bb774dae06b56c366c2b4252414ab118d4b810614872bec`）。
  2. **稀疏长窗条件 Silero 复核与草稿终态守卫**（[local_pipeline.py](../engine/src/subtitle_service/local_pipeline.py)、[model_adapters.py](../p0/stage8_eval/model_adapters.py)、[run_round1_nemotron.py](../p0/stage8_eval/run_round1_nemotron.py)）：新增单线程 CPU `SileroSpeechGate`（复用 `silero_vad.onnx` v4 `{"x","h","c"}`，严格不加 zero-padding `pad0`、每次调用独立零状态），在 `filter_bgm_hallucination` 中仅对 `dur_s >= 1.5s` 且 `cps < 4.5` 的稀疏输出触发复核（要求 `max_prob >= 0.45` 且 `frames(prob >= 0.50) >= 2`，否则拦截记 `bgm_low_speech_prob`），密集正常对话与 `< 1.5s` 短语音零开销、零误杀；`LocalSession._finalize_asr_result` 在 `bgm_filtered` 或 `retry_beam` 拦截路径阻止 `_guard_final_against_draft` 复活幻觉草稿，走既有 `CaptionDiscard(..., "asr_empty", ...)` 终态契约；`NeMoAneASRAdapter` 与 `run_round1_nemotron.py` 在缺失 `silero_vad.onnx` 时硬 `BLOCKED` 报错。
- **验证与评审结果**：
  - **最终代码全量单测**：`PYTHONPATH=.:engine/src engine/.venv/bin/pytest engine/tests p0/stage8_eval/tests -rs -q` → **`127 passed`**（含 [test_m1_pro_hq.py](../engine/tests/test_m1_pro_hq.py) 真机多模式 parity / 真实 `LocalSession` 生命周期双调度器测试与 [test_asr_runner.py](../p0/stage8_eval/tests/test_asr_runner.py) 固定分母 / 缺 VAD 阻断测试）。
  - **最终代码 `0B`（`Dev60` + `60–70s` 纯音乐探针）**：
    - `60–70s` 纯音乐探针：`4/4 → 0/4`（`annotated_music_only_slices_with_text = 0`；前 2 片由 C++ `hybrid` floor 清零，后 2 片由 `SileroSpeechGate` 拦截）。
    - `Dev60`（`N=850`）：`per_unit CER = 33.65%`（`S=78, D=193, I=15, dist=286`）、`concat CER = 30.82%`（`S=66, D=187, I=9, dist=262`）、`empty_unit_count = 0`、`failed_unit_count = 0`（精确 `0.00 pp` 零退化），`latency P50/P95 = 35.13 / 105.50 ms`，`peak RSS = 527.53 MiB`。
  - **EP01 45m `65` 个纯 `'♪～'` 切片 + `0–600s` 流式对照**（注：运行于最终对抗评审小修之前，核心滤波阈值与算子未再变动，评审小修涉及的 `retry_beam` 草稿复活防护已由上述 `pytest` 覆盖）：
    - `65` 个纯 `'♪～'` 切片：`24/65 → 3/65`（剩余 `[1538.77..1541.27]` `'あっ。'`、`[2142.04..2144.54]` `'うん。'`、`[2654.08..2656.58]` `'においが街を'` 片尾演唱人声）。
    - `0–600s` 流式 `_SmartSegmenter`（`237` chunks）：`w600_scene_cer_per_scene = 0.324657`（`S=269, D=607, I=47, N=2843, dist=923`，精确 `0.00 pp` 不变），`P50/P95 = 34.41 / 85.84 ms`（对照组 `33.28 / 82.17 ms`）。
  - **独立只读对抗评审**：由独立只读 subagent 完成，检出 1 High（草稿复活边界）+ 4 Medium（懒加载锁、`_run_cpp_asr`/`speech.cpp` untimed 切片对齐、`run_round1_nemotron.py` pre-manifest VAD 与 `--replay` 校验、测试覆盖），已全部修复并通过最终 `127 passed` 与 `0B` 复验。
- **剩余收口项**：后续仅剩 **EP01 `45m+10m` 长跑 soak（`D-soak`）** 与 **未见剧集 `D-holdout`**（关闭 `G4: HOLDOUT_MISSING`）。
