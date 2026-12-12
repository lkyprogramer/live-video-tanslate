# 2026-12-12 本机审阅证据与复核方法

[返回审阅主文档](../../live_video_translate_review_2026-12-12.md) · [外部 ASR 选型](../../live_video_translate_asr_sources_2026-12-12.md) · [诊断脚本和命令原文](probes.md)

**适用范围**　当前 `98faf2c` 上重新聚合既有 Chrome 材料，做故障注入、ASR 回放和 MT 诊断。未重跑真实 Chrome、人工盲评、未见剧集和 45+10 分钟长播。历史短测录制于 `edec0c3` 对应的组合。没有据本次模型文件摘要倒填旧清单，未下载新模型或改动产品代码及配置。

## 证据索引

| 产物 | 内容 |
| --- | --- |
| [summary.json](summary.json) | 依赖文件和模型 SHA-256、原样保留的历史门禁、独立清单校验、六组 120 s ASR、两组全片、MT 完成情况、守卫结果。目录采用 [sha256_dir_manifest](../../../p0/stage8_eval/contracts.py#L64) 计算 |
| [chrome-segments.csv](chrome-segments.csv) | 最新历史候选有终稿的 32 段。按 seq 列出发布原因、段起止、各阶段毫秒数、预览、最长公共前缀、token 数 |
| [chrome-units.csv](chrome-units.csv) | 26 条参考和所有重叠终稿 seq，结构对齐、时间拆分、反事实。列 `matches` 用竖线列出全部 seq |
| [ep01-scenes.csv](ep01-scenes.csv) | 两臂各 82 个固定场景，含空场景，逐场景替换 S、删除 D、插入 I、参考字数 N |
| [ep01-release.csv](ep01-release.csv) | 两臂各 654 条参考的放行延迟。空单元格是无匹配，原始值保留缺失，不作为零毫秒 |
| [mt-cases.csv](mt-cases.csv) | 13 对日文输入、模型原始返回值、真实停止、有效性、模拟交付文本和实际回调次数。换行写成 `\n`。未走 Chrome |
| [guard-events.jsonl](guard-events.jsonl) | 8 次守卫的完整采样，新增 probe 字段，每次按独立起始 swap 算增量。时间戳为 UTC。`exit`、`blocked`、`resource_abort` 分开保留 |
| [probes.md](probes.md) | 包含已中止项在内的临时探针，按原文归档。提取只写新临时目录，不改项目。脚本不属于正式评测入口 |

`p0/evidence`、`.model-cache`、`engine/config/profiles.toml` 是本机材料，受 Git 忽略。干净检出可以用下节代码复算本目录数字。重新生成全部原始结果还依赖同一版模型、媒体、历史 Chrome 日志和参考。此处不复制音视频、整集对白、权重或本机鉴权配置。

## 无需模型即可复算的部分

从仓库根目录运行。脚本核对唯一分母、慢句、场景计数、95% 区间和单句结果。近秩取 `ceil(p×N)` 对应的第几个值。数组中的空值在统计中排最后，如落在目标秩上应返回缺失。

```sh
python3 - <<'PY'
from pathlib import Path
import csv, json, math, random
p = Path("docs/experiments/stage8-review-2026-12-12")
summary = json.loads((p / "summary.json").read_text())
def rows(name):
    with (p / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))
def rank(xs, frac):
    return sorted(xs)[math.ceil(frac * len(xs)) - 1]
units, segments = rows("chrome-units"), rows("chrome-segments")
assert len(units) == len({r["unit_id"] for r in units}) == 26
assert len(segments) == len({r["seq"] for r in segments}) == 32
assert len([r for r in units if float(r["final_dom_ms"]) > 1200]) == 7
assert {r["cut"] for r in units if float(r["final_dom_ms"]) > 1200} == {"energy_valley"}
for key in ("final_dom_ms", "both_x2_ms", "zero_compute_ms"):
    print(key, rank([float(r[key]) for r in units], .95))
scene, release = rows("ep01-scenes"), rows("ep01-release")
assert len(scene) == 164 and len(release) == 1308
matrix = []
for arm in summary["asr_episode"]:
    x = str(arm["max_segment_s"])
    a = [r for r in scene if r["max_segment_s"] == x]
    b = [r for r in release if r["max_segment_s"] == x]
    assert len(a) == len({r["scene"] for r in a}) == 82
    assert len(b) == len({r["cue_idx"] for r in b}) == 654
    totals = {k: sum(int(r[k]) for r in a) for k in "SDIN"}
    official = arm["delivered_asr"]
    assert all(totals[k] == official["score"][k] for k in totals)
    dt = [float(r["release_ms"]) if r["release_ms"] else math.inf for r in b]
    assert sum(math.isfinite(v) for v in dt) == official["matched_n"]
    assert rank(dt, .95) == official["release_p95_ms"]
    print(x, totals, rank(dt, .5), rank(dt, .95))
    matrix.append(a)
base, short = matrix
assert [(r["scene"], r["N"]) for r in base] == [(r["scene"], r["N"]) for r in short]
def edits(row):
    return sum(int(row[k]) for k in "SDI")
d = [edits(y) - edits(x) for x, y in zip(base, short)]
rng, changes = random.Random(20261126), []
for _ in range(2000):
    indices = rng.choices(range(82), k=82)
    changes.append(100 * sum(d[i] for i in indices) / sum(int(base[i]["N"]) for i in indices))
print("scene delta pp", rank(changes, .025), rank(changes, .975))
m = rows("mt-cases")
assert len(m) == len({(r["case"], r["arm"]) for r in m}) == 26
assert all(r["stop_reason"] == "eos" and r["valid"] == "True" and r["delivered"] for r in m)
print("isolated MT", len(m), sum(int(r["delta_count"]) for r in m))
PY
```

本机运行得到 DOM P95 1,789.866 ms、双倍计算速度 1,660.813 ms、计算归零 1,546.228 ms。全片放行 215/2,104 和 218/1,448 ms。配对场景差值 95% 区间 −2.2727 至 +1.5778 个百分点。单句共 26 个真实 EOS，55 次回调。

## 历史 Chrome，重算与证据强度

```sh
R=p0/evidence/stage8-round1-20261201
T=$(mktemp -d)
PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m p0.stage8_eval.aggregate \
  --thresholds docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json \
  --units "$R/alignment/units_120s.jsonl" --expected-eligible-units 26 \
  --output "$T/aggregate.json" "$R"/chrome/{candidate_w8a32_hymt3,subtitles_off,deployed}
cmp "$T/aggregate.json" "$R/chrome/aggregate_report_w8a32_hymt3.json"
```

在 zsh 中 `cmp` 成功，SHA-256 为 `3383f936e2f00f9931c445853cda1a961fac76fb4403056fdf4eaf7c463c5db8`。原算法返回稳定性 PASS、短测 FAIL、总验收 BLOCKED。短测原因为 `LIFECYCLE_SILENT_FINAL_DROPS_DEPLOYED` 与 `UNIT_ALIGNED_DOM_UNVERIFIED_DEPLOYED`。正式 G2 缺有语义保证的可用性和延迟，G4 缺 holdout。

独立运行仓库的清单校验器，仅校验结构和角色引用。两臂 `candidate_hymt3`、`candidate_w8a32_hymt3` 各有一个角色错误。其余三臂该检查返回空错误列表。`require_local_assets=False` 没有验证历史文件现在是否存在或相符。

```sh
PYTHONPATH=.:engine/src engine/.venv/bin/python -B - <<'PY'
from pathlib import Path
from p0.stage8_eval.contracts import load_manifest, validate_manifest
for path in sorted(Path('p0/evidence/stage8-round1-20261201/chrome').glob('*/manifest.json')):
    errors = validate_manifest(load_manifest(path), require_local_assets=False)
    print(path.parent.name, len(errors), [e for e in errors if e.startswith("roles.")])
PY
```

对每一臂要求一个 ready、同一 session 和 epoch。关联 model.jsonl 中同 segment 的事件、WS seq 与 CDP 同 seq 的定稿，检查中译和结束采样位置。此处的单会话前提只适用于该份录音。定义如下。

- `wait` 为第一个覆盖段末采样的 PCM 被服务接收到 VAD 发布的时间。`asrQ / asr / mtQ / mt / emit` 按相邻 trace 的墙钟差单独计算。相加等于 `ws`。原生表的 `ane_timings.total_ms` 另取全部 ASR 片段，和这张表的 wall time 有细小区别。
- `gap_ms` 为映射到原媒体的片段末减参考末。`residual_ms = final_dom_ms − gap_ms − seg_to_ws_ms`，包含装包、时钟、进程间传输与显示等，无法单凭残差归因。`render` 与 `receipt_to_dom_ms` 已在残差中，不重复相加。
- `firstLead` 是第一次可见事件领先最终 DOM 的时间，可能是预览、翻译增量或终稿本身。`prefixLead` 和 `fixed_prefix_ms` 通过终稿前两个字回看此后不再丢失该前缀的最早时刻，只能事后计算。首两个字可能无独立含义。所有人工首有效字段保持缺测。
- 反事实对单元内每一条配对终稿分别减去该次 ASR 或 MT 的 `wall_ms × (1−1/k)`，再取改后最晚事件。固定匹配，不独立相减各阶段 P95。放行上限假设扣除 `max(wait−200, 0)`，没有模拟因果可行性。CSV 时间保留三位小数。

## 新增 ASR 和翻译诊断

**120 秒捕获样本**　`captured_pcm.jsonl` 共 1,877 帧，单声道 16 kHz，有符号 16 位小端。映射为 `source_sample = capture_sample − 529`。真实 Silero、`_SmartSegmenter`、`NeMoAneBridge.transcribe`，按顺序喂入含末帧和 flush。保留绝对起点与去重水位，`use_beam=2`、`pad_samples=8000`、`overlap_ms=350`。完全相同的 PCM、起止和去重水位复用原生文字，故不用于测速。2.8/180 基线比对原 trace，33 条范围及原文均相符。

短片 CER 按映射后片段中点 <115 s 计分，排除末尾被截断的参考 #28。纳入 26 条含 #16 的 eligible 参考。`diagnostic_raw` 保留全部输出，`valid_only` 只保留有意义的片段，`delivered_asr` 将无意义片段替换为空，三者都对同一串接参考。后两种在这个串接口径上可能相同。连贯翻译诊断则按整份捕获的所有有文本段喂入，所以 32/40 对应评分窗内的 31/39。

**全集样本**　`.model-cache/stage8-round1/asr/ep01_dev60.pcm` 虽然名字含 dev60，实际有 2,690.0005 s。参考来自 `p0/evidence/stage8-batch2-20261126/t3_mt/b_corrected_654.json` 的 `rows[].jp`，不含 #16，与短片参考不完全相同。原音频按 2,048 字节送入，末尾 flush。按[既有分场方法](../../../p0/stage8_eval/run_p1b_vad_2x2.py#L29)相邻参考间隔 ≥2 s 起新场，每段以中点和 0.5 s 余量唯一归场。按 [cer_v2](../../../p0/stage8_eval/score.py#L113) 统计。

| 层次 | 2.8 s | 2.0 s |
| --- | ---: | ---: |
| 场景 diagnostic_raw，S/D/I，N=9,874 | 844 / 2,117 / 219 | 1,072 / 1,790 / 284 |
| 场景 valid_only，79/82 个非空场景，N=9,867 | 32.16% | 31.80% |
| 场景 delivered_asr，82/82，N=9,874 | 32.21% | 31.85% |
| 场景外片段数 / 归一化字符 | 77 / 541 | 97 / 518 |
| 含场景外，原始全串编辑数 | 3,602 | 3,570 |
| 含场景外，有意义输出全串编辑数 | 3,602 | 3,569 |

全串重新对齐，场景内只允许在场景内对齐。`cer_charging_orphans` 是把场景外字符全额算插入的敏感性检查。三种口径不可直接混用。配对区间只针对 82 个场景的固定分母，场景重采样 2,000 次，按每次样本总参考字数加权，未用作新剧集显著性证明。

**放行**　对每条参考，取有文本片段中点落入其半开区间或重合 ≥max(100 ms, 参考时长×45%) 的所有候选。以最后一个候选在 `push` 返回时的累计已收采样数减参考末，换算毫秒。未匹配记 null。没有计入设备执行时间，未经过草稿修复、网关和 DOM，不能用来给整链判 PASS。

**MT**　`HyMt3Translator` 使用现有 8bit MLX、本机缓存、4 轮历史配置。单句每次新会话。`current` 与 `input_variant` 使用相同系统提示，分数替换的是输入表面，术语组前置人工译词。形式有效条件为真实 `eos`、模型 valid、网关中文判定通过。`delivered` 在这里模拟文本门卫，不承诺到达前端。多次加载的提示消融及两轮连续实验中止。`mt_runs` 的 missing 保留未尝试项，`session_completed` 按整次进程标记，禁止用已完成的子集推断完整效果。内存压力是系统级观察，不分摊给单一进程。

## 终态和门禁反例

[故障探针](probes.md#faultpy) 通过 Uvicorn 本地回环、真实 WS、真实 Silero、LocalSession 与工作线程送入 269 帧。首段 ASR 按样本范围重放原文字，MT 注入增量后等待客户端确认才抛错。观察 `ready → caption_delta(seq=1) → error(backend_error) → close 1011`，无 discard。只证实服务仍可发错误时漏终态，未覆盖已断网或浏览器清理。

下列内存内样例沿用真实裁决函数，复用正式和短测的测试输入形状，每次仅改变相关字段。短测输入完整的对照为 PASS/PASS。`duplicate` 为 PASS/FAIL，`faster_equal_quality` 为 INCONCLUSIVE/PASS，其余反例均为 PASS/PASS，前者是主裁决。结果描述当前缺陷，不能当作候选通过。

```sh
PYTHONPATH=.:engine/src engine/.venv/bin/python -B - <<'PY'
from p0.stage8_eval.tests.test_acceptance import THRESHOLDS, _passing_report, evaluate_gates
for scenario in ("control", "one_scene", "duplicate", "slow_first", "missing_first",
                 "missing_dep", "nonfinite", "unknown_tier", "faster_equal_quality"):
    r = _passing_report()
    r["expected_eligible_units"] = 26
    c = r["roles"]["candidate"]
    for role, run in r["roles"].items():
        run.update(playback_media_sha256="same-remux", media_start_s=0, duration_actual_s=120.02,
                   ended=True, page_visible=True, drain_outcome="socket_closed",
                   swap_growth_mib=0.0, resource_abort=False)
        if role == "subtitles_off":
            continue
        run["structural_dom"] = dict(status="MEASURED", structural_visible_n=26, eligible_n=26,
                                     all_unit_audio_spans_captured=True)
        run["lifecycle"] = {**c["lifecycle"], "drain_finished": True, "duplicate_cue_terminals": 0,
                            "protocol_decode_errors": 0, "backend_errors": 0}
        if scenario != "missing_first":
            run["dom_latency"].update(utterance_first_useful_dom_p50_ms=420,
                                      utterance_first_useful_dom_p95_ms=800)
    tier = "default_quality"
    if scenario == "one_scene":
        r["holdout"].update(scenes=1, minutes=0.2)
        r["holdout"]["paired_bootstrap"]["n"] = 1
    elif scenario == "duplicate":
        c["lifecycle"]["duplicate_cue_terminals"] = 1
    elif scenario == "slow_first":
        c["dom_latency"]["utterance_first_useful_dom_p95_ms"] = 9500
    elif scenario == "missing_first":
        tier = "default_latency"
    elif scenario == "missing_dep":
        del r["roles"]["deployed"]["availability"]
    elif scenario == "nonfinite":
        c["dom_latency"]["unit_end_to_final_dom_p95_ms"] = float("nan")
    elif scenario == "unknown_tier":
        tier = "not_a_tier"
    elif scenario == "faster_equal_quality":
        tier = "default_latency"
        c["dom_latency"].update(utterance_first_useful_dom_p50_ms=310,
                                utterance_first_useful_dom_p95_ms=500)
        r["holdout"].update(critical_error_relative_reduction=0,
                            paired_bootstrap=dict(n=12, mean=0, ci95_low=0, ci95_high=0))
    result = evaluate_gates(r, THRESHOLDS, promotion_tier=tier)
    print(scenario, result["verdict"], result["short_playback_acceptance"]["status"])
PY
```

## 实际验证

在项目根目录运行。默认沙箱初始化 MLX 失败，涉及 Metal 的测试改用本机权限完成。没有跳过测试或放宽资源阈值。

```sh
sysctl -n machdep.cpu.brand_string hw.memsize hw.physicalcpu hw.logicalcpu
system_profiler SPDisplaysDataType
sw_vers
shasum -a 256 .model-cache/nemo-ane/libnemo_ane.dylib
git diff --stat edec0c3 HEAD
PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m pytest -q -p no:cacheprovider engine/tests/test_mt_cache_contract.py engine/tests/test_gateway.py engine/tests/test_m1_pro_hq.py
PYTHONPATH=.:engine/src engine/.venv/bin/python -B -m pytest -q -p no:cacheprovider p0/stage8_eval/tests engine/tests/test_audio_span_contract.py
npm --prefix extension run typecheck && npm --prefix extension test
```

上述两组 pytest 分别 61、59 项通过。扩展类型检查通过，测试 7 项通过。此次没有跑全库套件。测试通过也不覆盖上面的故障和门禁反例。独立只读评审复算了慢句、反事实、场景区间与固定分母，并复核了模型清单、降级、历史提交和帧协议边界。
