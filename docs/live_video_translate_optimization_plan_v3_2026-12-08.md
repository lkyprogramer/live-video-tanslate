# 实时日中字幕翻译：Stage 8 后续精简可执行优化方案（v3.0）

**编制日期：2026-12-08**  
**适用项目：`lkyprogramer/live-video-tanslate` · Apple M1 Pro（10 核 CPU / 16 核 GPU / 32 GiB 内存，macOS 26.7.2）**  
**定位**：作为日常执行的精简主方案，替代 [v2.0 联合方案](live_video_translate_tstt_cohere_integrated_plan_v2_2026-12-08.md)（v2 保留为 Cohere Core ML ABI 与 TSTT 算子数学参考手册）。

---

## 1. 相对 GPT v2.0 的核心调整

v2.0 在 `AGENTS.md` 零假绿约束、Cohere Core ML 两套契约（FluidInference vs FluidVoice/Pipit）和对齐头边界上的技术判断扎实，但仅以 GitHub `bc6fbe7` 为基线，未纳入本机工作区进展、MT 主导瓶颈与已有流式 ASR 对照。v3.0 做以下 5 项纠偏：

| 维度 | v2.0 原方案 | v3.0 调整后方案 | 调整依据 |
| :--- | :--- | :--- | :--- |
| **源码基线** | 假设停留于 `bc6fbe7`，将 Batch 4B、units→DOM 与 `aggregate` CLI 延后到 E00/S6 | **以当前本机工作区为基线**：Batch 4B 诊断、units→DOM 对齐、`aggregate` CLI 及 Stage 8 Round 1 脚手架/权重已全部就位 | 避免重复造轮子，先收口已有成果再增量推进 |
| **首轮对象** | E00（NeMo）与 C00+C01（Cohere）并列起跑，遗漏 MT 与 DeNA | **先执行已就绪的 Round 1（120s Chrome + DeNA Nemotron 3.5 + Hy-MT3-1.8B），再做 Cohere 2.0 极简首筛** | MT 占端到端延迟约 50%；DeNA 因果流式模型已在盘上，零等待即可与 NeMo/Cohere 同台比较 |
| **E / C 支线顺序** | E 与 C 平行推进 | **ASR 与 MT 选型先行（Phase 0+1）→ 仅当 NeMo 留用时启动 E 支线（Phase 2）** | 若 DeNA 或 Cohere 替换 NeMo-v2，投入在 `nemo_ane.mm` 的 E00–E08 优化将 100% 报废 |
| **E 支线内部排序** | E01（首层 gate 缓存）优先于 E02（beam joint GEMM） | **E02 先于 E01；E03–E09 全部移入条件附录池** | `decode_beam_ex` 仅在 miss 时调约 15–40 次 `pred_step`，但每轮 active frontier 调 ~200–350 次 `joint_logits` + `logsoftmax` + `partial_sort(3000)` |
| **Cohere 首筛形态** | 先建 C00/C02/C04 完整框架（4 个新 runner/eval + 14 类产物 + 5 层 parity + C07 双模型） | **合并 C00/C01/C04 为单脚本轻量首筛（独立 venv）；移除 C07 出近期路线图** | 用同一 Dev60 + 22 条冻结事实 + 60–70s 音乐一天出结论；32 GiB 下双 ASR + MT + Chrome 共存复杂度和内存风险过高 |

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
  - 本地已有 [chrome_alignment.py](../p0/stage8_eval/chrome_alignment.py)、[aggregate.py](../p0/stage8_eval/aggregate.py)（含 `structural_dom` 与 CLI `main()`）、[acceptance.py](../p0/stage8_eval/acceptance.py)（含 `_eval_short_playback()`）、[run_chrome.mjs](../p0/stage8_eval/run_chrome.mjs) 改动，以及 Round 1 全套脚本与权重缓存（[stage8-2026-12-01 README](experiments/stage8-2026-12-01/README.md)）。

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
    P0["Phase 0: 收口工作区 + 执行已就绪 Stage 8 Round 1<br/>(120s Chrome 三臂 / DeNA Nemotron 3.5 / Hy-MT3-1.8B)"]
    P1["Phase 1: 独立 venv 极简首筛 Cohere 2.0 Nano & 2B<br/>(同 Dev60 PCM + 22 冻结事实 + 60-70s 音乐, 1 个轻量脚本)"]
    G{"横向决策闸门<br/>ASR 四方同表 + MT 两方同表"}
    BA1["Branch A1: DeNA Nemotron 3.5 胜出<br/>停止 Cohere 与 E 支线，接入 sherpa 因果流式 ASR"]
    BA2["Branch A2: Cohere 2.0 Nano 明显胜出<br/>停止 E 支线；评估 FluidVoice 5s Core ML + 最小 Swift worker"]
    BB["Branch B: 新 ASR 均未过门槛，保留 NeMo-v2<br/>仅做精简 E 支线: 先做 E02 joint SGEMM，视结果决定是否补 E01"]
    BM["MT 线并行决策<br/>Hy-MT3-1.8B 若过门禁，单独推进接入与真 Chrome 长跑验收"]

    P0 --> P1 --> G
    G -->|DeNA 胜出| BA1
    G -->|Cohere Nano 胜出| BA2
    G -->|新 ASR 均未达标| BB
    P0 --> BM
```

### Phase 0：收口工作区 + 执行已就绪的 Stage 8 Round 1（0 新开发，约 0.5 天）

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
5. **收口**：将本机 Batch 4B + Round 1 改动在用户确认后收口为清晰基线，避免工作区长期保持大面积 dirty 状态。

---

### Phase 1：Cohere Transcribe 2.0 Nano / 2B 极简隔离首筛（合并原 C00/C01/C04，约 0.5–1 天）

**目标**：用最小成本回答唯一问题——Cohere 2.0 Nano（450M）/ 2B 在同一日剧 Dev60 上是否显著强于 NeMo-v2 和 DeNA Nemotron 3.5，且不破坏弱语音与 BGM 鲁棒性？

1. **隔离环境与锁定资产**：
   - 新建独立 venv（如 `.venv-cohere`），安装支持 `cohere_asr_v2` 的新版 `mlx-audio` 与官方 `transformers`，**不改动 `engine/.venv`**。
   - 锁定官方 revision 与 `trust_remote_code=False`（参考 v2 第 15.2 节：Nano `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`、2B `48365bd792a8542f8a833ee468c261106a9dc80d`），记录本地文件 SHA-256。
2. **复用同一输入与零假绿合同（不建重型平台）**：
   - 编写单个轻量脚本（~150 行），直接复用 `ep01_dev60.pcm`、`ep01_dev60_units.jsonl`（N=850）、`asr_facts_frozen.json`（22 条关键事实）、`60–70s` 纯音乐探针及 [score.py](../p0/stage8_eval/score.py) 的 `score_asr` / `normalize_ja_v2`。
   - 固定参数：`language="ja"`、`verbatim`、greedy 解码（核实参数实际被消费，不静默回退 `auto`）。
   - 每条记录必须输出结构化字段：`status`（`success` / `legal_empty` / `length_limit` / `error`）、`stop_reason`、`eos_seen`、`gen_tokens`、`token_budget`、`compute_ms`（缺测填 `None`，禁止填 `0`）。
   - 对 5 条典型样本抽检官方 `transformers` 与 MLX 输出文本一致性。
3. **同表对比与首筛晋级门禁**：
   - 输出 `NeMo-v2 vs DeNA Nemotron 3.5 vs Cohere-Nano vs Cohere-2B` 四方汇总表 + 逐句错误转移矩阵（S/D/I 拆分，重点关注**弱语音/短应答删除 `D` 是否激增**与**60–70s 音乐误报**）。
   - **Pass 门槛（任一成立且无否决项）**：
     - 相比 NeMo-v2：Dev60 CER 降低 **≥ 2.0 个百分点**，或 22 条冻结事实错误相对降低 **≥ 20%**；
     - 正确对照样本零新增关键否定/数字/授受退化，音乐区间无明显幻觉暴增；
     - 若 Nano 达标，直接把 Nano 输出送入 Round 1 胜出 MT（`Qwen3-4B` 或 `Hy-MT3-1.8B`），确认**下游中文译文同步改善**。

---

### Phase 2：按证据单向分叉（不做两头押注）

- **分支 A1（DeNA Nemotron 3.5 胜出）**：
  - 优先推进 `sherpa-onnx` 因果流式 ASR 集成（开发量最小、天然契合实时 64ms 推流），**终止 Cohere 在线迁移与 E 支线**。
- **分支 A2（Cohere 2.0 Nano 明显胜出，显著优于 NeMo 与 DeNA）**：
  - **停止 E 支线**。
  - **跳过与 MT 抢 Metal GPU 的全量 MLX 长期方案**，直接评估 **FluidVoice-Labs 5s 短桶 Core ML bundle** + 最小常驻 Swift worker（利用本机已有的 `Swift 6.4.2` / `macOS 26.7.2`），实施前按 [v2 第 20.4 节](live_video_translate_tstt_cohere_integrated_plan_v2_2026-12-08.md#L1150-L1161) 必改 4 点：固定 `ja`、真实区分 EOS 与 budget、删除 `evenlySpaced` 假时间戳降级、禁止静默 `.cpuOnly` 回退。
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
- **E03（greedy blank run 批处理）**：greedy 仅 `22.7 ms` P50 且存在推测作废。
- **E05（joint W8A8）**：引入额外二次量化误差且需重做全质量回归。
- **E06（CMVN 前 raw-mel 缓存）**：`2.8s` 短切片下 draft 复用率低，收益不足以覆盖 session/epoch 状态复杂度。
- **E07 / E08 / E09**：Core ML 图已预融合投影与位置常量；自建线程池/WASM 后端收益不匹配。
- **重型新评测框架**：不新建 `run_tstt_native.py`、`tstt_native_eval.py`、`run_cohere_screen.py`、`cohere_eval.py` 及 `asr-experiment-decision-v2` 14 文件平台；沿用现有 `p0/stage8_eval/` 模块做最小增量扩展。
