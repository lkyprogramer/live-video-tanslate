# 实时日中字幕翻译：Stage 8 后续优化与验收执行方案（v4.0）

**编制日期：2026-12-14**  
**代码基线：`HEAD = bf8dcef6cd93cf05ba188c3318e75e44f158e3ff`（含 `fa657d1` 纯 BGM 双层抑制）**  
**适用硬件与现役栈**：Apple M1 Pro（10C CPU / 16C GPU / 32 GiB RAM，macOS 26.7.2） · `ReazonSpeech NeMo-v2 619M` ANE W8A16 + CPU W8A32 RNN-T `hybrid` + `Hy-MT3-1.8B-MLX-8bit`（`context_turns=4`）  
**定位**：结合本机真实资产与运行日志，对 [Whisper Notes 技术借鉴方案](Live_Translate_WhisperNotes_Technical_Optimization_Plan_20261214.md) 进行本地证据审计与大幅收敛，替代 [v3.2](live_video_translate_optimization_plan_v3_2026-12-08.md) 剩余排期并作为当前唯一执行台账。

---

## 1. 审计总览：哪些直接采纳，哪些已被本机证据关闭

GPT 的方法论（“按依赖复用计算、按真实输入选形状、控制数值误差、验证后提交状态、用完整实验判收益”）完全正确；但受限于只能静态阅读 GitHub 源码，未见到本机 GGUF、已部署 `.mlmodelc`、Stage 5A / Batch 4B 实测及 2026-12-14 实机 soak 日志。经本机逐项核验，收敛如下：

| 工作包 | 裁决 | 核心依据（已观察事实 / 推断） |
| :--- | :--- | :--- |
| **W0（精简）**：评测止假绿与 Native 张量契约 | **采纳（Stage 1）** | 1. [check_mt_cache.py](../../p0/stage8_eval/check_mt_cache.py) 硬编码 `Qwen3Translator`，无法测现役 `HyMt3Translator`（EOS `120020`、`repetition_penalty=1.05`、chat template 均不同）。<br>2. [bench_asr.py](../../p0/stage8_eval/bench_asr.py) `main()` 为纯校验空壳并直接 `return 0`；`run_asr_units()` 对缺失 `total_ms` 填 `0.0` 且仅把 `ane_error_*` / `error` 计为失败。<br>3. [nemo_ane.mm](../../engine/native/nemo_ane.mm) `eval_bucket` 未校验输出 rank/shape/dtype/stride 与有限值。**跳过** `nemo-export-receipt-v1`（本轮不重导 Core ML）。 |
| **W1**：状态统一、校验后提交与异常终态闭环 | **全力采纳（Stage 1，最高优先级）** | 1. **已命中真机反例**：`candidate_45m` `seg 58`（`ジュアル`→`"Juar"`）与 `candidate_interactive_10m` `seg 7`（`オーケー!`→`"OK！"`）在 `local_pipeline.py` 写入 `session.history`/KV 后才被 `app.py:chinese()` 拦截（`gateway_filtered: translation_invalid`）。<br>2. `translate_draft()` 缺少 `start_sample`（`>12s` 隔断）、`4->2` 滚动和 token 预算；`translate()` 基于可变 `_prompt_cache[0].offset - _prefix_len > 420` 触发滚动。<br>3. `app.py` 通用后台异常链在 `delta_active=True` 时直接发 `error` + `close`，缺少 `caption_discard`（断连缺 `terminal_unreachable`）。<br>4. `HyMt3Translator.SYSTEM_PROMPT` 将分数规则写反为 `「X分のY」译为「Y分之X」`。 |
| **W2**：因果端点提前放行 | **采纳（Stage 3，D-soak 之后）** | 历史 120s 反事实表明，推理耗时归零仅回收 ~`244 ms`，主要尾延迟（`unit_end→final_dom P95 ≈ 1790 ms`）来自 `_SmartSegmenter` `2.8s` 切分等待。当前 `NeMoAneBridge` 内部丢弃 `_NemoAneToken`、尚未向 `local_pipeline.py` 透出 `TokenSpan(emission_approx)`，需先补透传再跑只读影子探针。 |
| **W3**：NeMo LN `eps_eff=0.00256` 与 Encoder 二次量化 | **直接关闭（天花板已封顶）** | 本机 GGUF 元数据确为 `norm_eps=1e-5`、部署 `fc_S256_w8a16.mlmodelc/model.mil` 确含 `120` 处 `rsqrt`（`fp16(0x1.5p-17)` ⇒ `eps_eff≈0.00256`）与 `319` 处 `int8`。**但** [b4b_asr_diag_summary.json](../../p0/evidence/stage8-batch4b-20261127/b4b_asr_diag_summary.json) 已将 `speech.cpp` CPU（精确 LN + 无 Core ML 二次量化）与当前 ANE W8A16 在 Dev60（`N=850`）同台对比：**Beam `284 vs 284`（`0.00 pp`, `56/60` 一致）**、**Greedy `302 vs 306`（`+0.47 pp`）**；[stage5a_ane_probe.json](../experiments/stage5a-2026-11-24/stage5a_ane_probe.json) 亦显示 ANE FP16 仅差 `0.38 pp`（D1 反输 1 编辑）却慢 `+26%`。总上界 `0.0–0.47 pp` 远低于 `2.0 pp` 晋级线。 |
| **W4**：同次 Hybrid greedy→beam Predictor 状态复用 | **直接关闭（数学上界不足）** | Hybrid 仅在 `audio_sec >= 1.5 && g_chars < 3.0 * audio_sec` 触发；2026-12-14 实播 `candidate_45m`（`n=269`）中 `decode_ms >= 30 ms`（疑似触发 beam）占 `57/269`（`21.2%`），最终 beam 输出平均 `7.3` 字（P50 `7`），触发前 greedy 前缀仅 `~4–6` token。按 W8A32 `pred_step ~0.32 ms/step` 估算，100% 命中可回收上界仅 `1.6–2.2 ms`（触发子集 `< 4%`，全量 `~0.4 ms`），低于 `>= 5 ms` & `>= 10%` 准入门槛。 |
| **W5**：真实桶分布 / 新增中间桶 | **关闭中间桶；折入 `M560` 启动预热** | 21 分钟实播日志（`n=439`）测得：`S256` `18.2%–30.0%`（`predict_ms` P50 `28.17 ms`）、`M560` `70.0%–81.8%`（P50 `32.80 ms`，`mel_frames` max=`404`）、`L1024` `0%`。`S256→M560` 容量翻倍但耗时仅差 `4.63 ms`（受权重带宽限制），新增 `M416` 最多省 `~2.5 ms`（`< 8%`，不达 `>= 15%` & `>= 5 ms` 门槛）却增加 `+588 MB` 磁盘与 `~230 MB` wired 内存。仅在 `nemo_ane_create` 启动时顺带预热 `M560`，消除进程内首调 `75.5–76.0 ms`（`+43 ms`）冷启动尖峰。 |
| **W6**：草稿输入 KV / 共享权重 / 前端池 | **保持关闭** | 实播 MT `reused_tokens` P50 `116–129`、`fed_tokens` `22–32`；`frontend_ms` P50 `0.66–1.22 ms`、`output_copy_ms` `0.03–0.05 ms`。 |

---

## 2. 四阶段执行路线图

### 阶段 1：精简 W0 + W1 落地、真实 Hy-MT3 缓存审计与独立对抗评审
1. **精简 W0**：
   - 在 [backend.py](../../engine/src/subtitle_service/backend.py) 抽取公共中文字幕规则 `validate_zh_caption()`，并由 [app.py](../../engine/src/subtitle_service/app.py) 的 `chinese()` 与 [local_pipeline.py](../../engine/src/subtitle_service/local_pipeline.py) 共用。
   - 在 [nemo_ane.mm](../../engine/native/nemo_ane.mm) `eval_bucket()` 增加输出 rank/shape/dtype（仅允许 `Float16`/`Float32`）/stride 越界及 `std::isfinite` 检查，在 `nemo_ane_create()` 预热 `S256` 与 `M560` 后重编 `libnemo_ane.dylib`。
   - 在 [bench_asr.py](../../p0/stage8_eval/bench_asr.py) 中禁绝缺失/非法 `total_ms` 默认填 `0.0`，扩展失败标志位，并要求显式 `--validate-only` 才做纯校验退出 0。
2. **完整 W1**：
   - 提取纯函数 `select_effective_history()`，基于不可被草稿裁剪影响的规范历史 token 数判定 `>12s` 重置、`4->2` 滚动与 `>420` token 预算；为 `translate_draft()` 传入 `start_sample` 并复用同一函数。
   - 建立 `auto_commit=False` + `commit_pending()` / `rollback_pending()` 接受边界：所有内容校验、跨度校验、假名 repair 在写入 `session.history`/`last_end_sample` 之前完成；网关拒绝（`translation_invalid`/`adapter_unaligned`）或取消时回滚 KV 且不污染历史。
   - 修复 [app.py](../../engine/src/subtitle_service/app.py) 通用异常链与 `WebSocketDisconnect`：后台异常在 `delta_active=True` 且连接可写时先发 `caption_discard` 再发 `error`/`close`，传输不可写时记录 `terminal_unreachable`。
   - 修正 `HyMt3Translator.SYSTEM_PROMPT`：`「X分のY」译为「X分之Y」`。
3. **审计与验证门禁**：
   - 升级 [check_mt_cache.py](../../p0/stage8_eval/check_mt_cache.py) 支持 `HyMt3Translator` 及 W1 反例（`>12s` 草稿/终稿一致、`4->2` 滚动一致、预同步不破坏 token 预算），在本机真实 `Hy-MT3-1.8B-MLX-8bit` 上跑通并达到 `overall_status == "PASS"`、`all_ids_exact == True`。
   - 补齐 `test_gateway.py`（真实 WebSocket + `LocalSession` 拒绝回滚与异常 `caption_discard`）、`test_mt_cache_contract.py`、`test_asr_runner.py` 回归测试，运行全套 `pytest`、`extension` 单测、密钥/硬编码路径扫描与独立只读对抗评审。

### 阶段 2：EP01 `45m+10m` D-soak 终审（基于 W1 后代码，避免重复 92 分钟长跑）
1. **前置核查与归档**：确认 macOS `kern.memorystatus_vm_pressure_level == 1`、端口 `18765` 空闲、无高负载后台索引/编译进程；归档 pre-W1 runs（`candidate_45m_aborted_r1`、`candidate_interactive_10m_pre_w1`、`forced_ane_fallback_60s_pre_w1`），刷新 4 份 manifest 哈希并通过 `validate_manifest(..., require_local_assets=True)`。
2. **串行四臂压测**：`forced_ane_fallback_60s` → `candidate_interactive_10m` → `candidate_45m` → `subtitles_off_45m`（配对紧接）。
3. **聚合与终审**：运行 [analyze_soak.py](../../p0/stage8_eval/analyze_soak.py) 生成 `soak_report.json`，并经独立只读对抗评审确认无假绿、无生命周期/掉帧/趋势违例后汇总报告；**未获明确授权前不执行 `git commit` / `git push`**。

### 阶段 3：W2 因果提前放行（D-soak 之后启动）
- 在 `NeMoAneBridge` 与 `local_pipeline.py` 透出 `TokenSpan(time_kind="emission_approx")`，并在 `_SmartSegmenter` 上线只读影子探针（`>= 2.0s` 候选、`2.8s` 兜底，仅用决策时刻因果可见特征）。
- 若离线固定分母放行 P95 改善 `>= 300 ms` 且无数字/否定/专名拆坏，再推进三臂对照与真实 Chrome 验证；否则记录负结果收口。

### 阶段 4：未见剧集泛化验收（D-holdout）
- 待提供未见日剧样本后执行 D-holdout 终审，关闭最后一个 `HOLDOUT_MISSING` 门禁。

---

## 3. 阶段 1 & 阶段 2 实测结果记录

### 3.1 阶段 1（精简 W0 + W1）已验证结果
- **改动文件**：[backend.py](../../engine/src/subtitle_service/backend.py)、[app.py](../../engine/src/subtitle_service/app.py)、[local_pipeline.py](../../engine/src/subtitle_service/local_pipeline.py)、[nemo_ane.mm](../../engine/native/nemo_ane.mm)、[bench_asr.py](../../p0/stage8_eval/bench_asr.py)、[check_mt_cache.py](../../p0/stage8_eval/check_mt_cache.py)，以及配套测试 [test_gateway.py](../../engine/tests/test_gateway.py)、[test_mt_cache_contract.py](../../engine/tests/test_mt_cache_contract.py)、[test_asr_runner.py](../../p0/stage8_eval/tests/test_asr_runner.py)。
- **原生产物身份**：重编 `.model-cache/nemo-ane/libnemo_ane.dylib`，SHA-256 = `794ceaddd47251fa90ae3294b3ae16139281095865396f94f8c3bb79abf71baf`（新增 `eval_bucket` 秩/shape/dtype/stride/`std::isfinite` 契约与 `S256`+`M560` 启动预热）。
- **真实 `Hy-MT3-1.8B-MLX-8bit` 缓存等价审计**（[cache_audit.json](../../p0/evidence/stage8-w1-20261214/mt_cache_hymt3/cache_audit.json)）：`HyMt3Translator`、`eos_ids=[120020]`、`repetition_penalty=1.05`，**`18/18 PASS`**、`all_ids_exact=true`、`turn5_regression_check` 通过（`“对来接我的父母说“欢迎回来”。”`），新增 `16_gap_12s_draft_matches_final`、`17_rolling_4to2_draft_matches_final`、`18_token_budget_draft_no_corrupt` 全部精确通过。
- **全套回归测试**（终版编辑与评审修复后复跑）：
  - `PYTHONPATH=.:engine/src engine/.venv/bin/pytest engine/tests p0/stage8_eval/tests -rs -q` → **`142 passed in 13.92s`**（`0` failed, `0` skipped）。
  - `npm --prefix extension test` → **`7/7 passed`**。
  - 硬编码路径与密钥扫描（`rg -n "/Users/luo|sk-proj-|ghp_"` 覆盖 `engine/`、核心评估脚本及 `p0/stage8_eval/tests/`）：`0` 命中。
- **独立只读对抗评审**：发现 `0 Critical / 0 High / 3 Medium / 3 Low`（含 `Connection.emit` 终端发送异常缺 `terminal_unreachable`、`eval_bucket` 步长 `__uint128_t` 与行填充校验、`check_mt_cache.py` 严格 `top1` 与台账校验等），已全部修复并完成上述重编与全量复跑。

### 3.2 阶段 2（EP01 D-soak 终审）已验证结果：`FAIL`（仅 `30-45m` 分段掉帧增幅 `+1.050 pp > 1.000 pp` 上限；全量生命周期/内存/交互/降级门禁零故障）
- **归档与复跑说明**：pre-W1 及受阻/错误环境尝试产物均已保留归档（`forced_ane_fallback_60s_aborted_r1`、`forced_ane_fallback_60s_wrong_env_r1`、`candidate_interactive_10m_pre_w1`、`forced_ane_fallback_60s_pre_w1`、`candidate_45m_aborted_r1`）；正式四臂均在 `memory_pressure=1`、`swap_used_mib=0` 下基于 W1 后代码及刷新后的 4 份 manifest 串行完成。
- **聚合结论**（[soak_report.json](../../p0/evidence/stage8-soak-20261214/soak_report.json)）：
  - **`soak_verdict = FAIL`**，唯一未通过原因：`['SEGMENT_30-45m_DROP_RATE_DELTA_EXCEEDS_LIMIT']`（门限 `1.0 pp` 未放宽）。
  - **45m 视频掉帧对比**：
    - `candidate_45m`：总帧 `81578`、掉帧 `4674`、总掉帧率 **`5.729%`**；分段 **`0-15m 5.306%`** (`1430/26949`) → **`15-30m 5.642%`** (`1523/26996`) → **`30-45m 6.228%`** (`1721/27633`)，斜率 `+0.0273 pp/min`。
    - `subtitles_off_45m`：总帧 `81578`、掉帧 `4508`、总掉帧率 **`5.526%`**；分段 **`0-15m 5.967%`** (`1609/26966`) → **`15-30m 5.442%`** (`1468/26976`) → **`30-45m 5.178%`** (`1431/27636`)，斜率 `-0.0253 pp/min`。（注：该臂结束清理 scratch 时因 Chrome 子目录 `ENOTEMPTY` 竞态导致进程退出码 `1`，汇总文件已完整写盘；[run_chrome.mjs](../../p0/stage8_eval/run_chrome.mjs) 已补强退出前临时目录清理重试并保持 `node --check` 通过。）
    - **差值（Candidate - Subtitles-off）**：全程 **`+0.203 pp`**（通过），`0-15m` **`-0.661 pp`**（通过），`15-30m` **`+0.200 pp`**（通过），**`30-45m` `+1.050 pp`**（超 `1.000 pp` 上限 `+0.050 pp`，FAIL）。
  - **45m 生命周期 / 资源 / 延迟 / 实播 BGM（`candidate_45m`）**：
    - `ws_finals = dom_finals = 880`、`drain_finished = true`；8 项异常生命周期计数（`new_disconnects` / `new_overloads` / `old_epoch_commits` / `silent_final_drops` / `out_of_order_final_accepts` / `duplicate_cue_terminals` / `protocol_decode_errors` / `backend_errors`）全为 `0`。
    - `swap_growth_mib = 0`、`max_memory_pressure = 1`（`sustained_memory_pressure = false`, `sustained_swap_growth = false`, `sustained_queue_growth = false`）；`srv_peak_rss_mib = 3162.7`、`chrome_peak_rss_mib = 1522.5`、`srv_peak_cpu_pct = 78.4%`；`asr_backends = {'ane': 960}`、`kv_trim_count = 418`、`max_reused_tokens = 217`、`max_consecutive_mt_turns = 881`。
    - 分段模型延迟无老化趋势：`asr_total P50/P95` 为 `45.51/102.77 → 45.99/101.21 → 44.39/94.01 ms`；`mt P50/P95` 为 `204.24/298.04 → 200.66/300.17 → 188.70/289.33 ms`；`queue_wait P50/P95` 为 `0.26/0.40 → 0.26/0.39 → 0.26/0.39 ms`。
    - 17 段实播纯 BGM 区间（`213.68s`）：`asr_nonempty_in_bgm = []`（0 幻觉），`bgm_filtered_total = 3`，1 条落入区间的 DOM 终稿（`2450.72s “嗯。”`）对应区间前真实语音 `"い。"` 延迟入 DOM。
  - **10m 交互压测（`candidate_interactive_10m`）**：`wall_seconds = 605.1`、`total_sessions = 33`、20 次主动交互动作（`pause/resume/seek/burst_seek/src_switch` 各 4 次）；`ws_finals = dom_finals = 165`、`old_epoch_commits = hidden_finals = silent_final_drops = out_of_order_final_accepts = duplicate_cue_terminals = protocol_decode_errors = non_busy_backend_errors = frame_errors = new_overloads = 0`、`extension_stopped_with_error = false`、`swap_growth_mib = 0`、`max_memory_pressure = 1`、`srv_peak_rss_mib = 2185.0`、`chrome_peak_rss_mib = 1327.9`。
  - **60s 强制降级（`forced_ane_fallback_60s`）**：`wall_seconds = 62.7`、`ws_finals = dom_finals = 18`、`drain_finished = true`、零生命周期错误；`22/22` 段落严格回退至 `('speech_cpp_gpu', 'ane_assets_missing')`，`ane = 0`。
- **阶段 2 对抗评审与收口验证**：
  - 独立只读对抗评审（[transcript.jsonl](conversation://306e2f96-77ae-4f70-92e2-85123a68ed3a)）给出 `0 Critical / 2 High / 3 Medium / 1 Low`；已在 [analyze_soak.py](../../p0/stage8_eval/analyze_soak.py)、[run_chrome.mjs](../../p0/stage8_eval/run_chrome.mjs)、[test_soak_analysis.py](../../p0/stage8_eval/tests/test_soak_analysis.py) 全部修复（严格 `baseline_role` 与防同角色自比、`template_only is False`、8 项零错误与 `drain_finished` 校验统一复用、`t_ms` 真实压力耗时与连续 `bucket_idx` 趋势校验、`LIVE_BGM_ASR_HALLUCINATION` 与 `--forced-fallback-60s` 必填门禁、缺失字段 `BLOCKED` / 显式违例 `FAIL` 单测与零硬编码扫描）。
  - 修复后复验：`node --check p0/stage8_eval/run_chrome.mjs` 通过，`PYTHONPATH=.:engine/src engine/.venv/bin/pytest engine/tests p0/stage8_eval/tests -rs -q` → **`143 passed in 10.45s`**（0 failed, 0 skipped），并重跑 `analyze_soak.py` 刷新 `soak_report.json` 确认 `soak_verdict=FAIL reasons=['SEGMENT_30-45m_DROP_RATE_DELTA_EXCEEDS_LIMIT']`（退出码 `2`）。
