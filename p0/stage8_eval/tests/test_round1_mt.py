import json

from p0.stage8_eval import run_round1_mt as runner


def test_frozen_histories_exclude_overlap_and_captions_visible_after_request(tmp_path, monkeypatch):
    p2_rows = [
        {"cue_idx": idx, "clean_jp": "対象", "live_asr_ja": "対象", "category": "dialogue",
         "primary_tag": "OK" if idx <= 8 else "E3", "note": "", "gold_zh": "目标",
         "start_s": 12.0, "end_s": 14.0}
        for idx in range(1, 27)
    ]
    clean_prior = [
        {"cue_idx": idx, "end_s": end, "jp": phrase, "oracle_zh": zh, "valid": True, "stop_reason": "eos"}
        for idx, end, phrase, zh in ((90, 8.0, "前です", "之前"), (91, 13.0, "重なる", "重叠"))
    ]
    live_prior = [
        {"seq": seq, "seg_end_s": end, "final_vis_media_s": visible, "text_ja": phrase, "text_zh": zh,
         "matched_cue_ids": matches}
        for seq, end, visible, phrase, zh, matches in (
            (1, 8.0, 8.8, "前です", "之前", []), (2, 9.0, 11.4, "遅い", "显示太晚", []),
            (3, 9.5, 10.0, "対象", "碰到目标", [1]),
        )
    ]
    files = {
        "P2": {"clean_jp_rows": p2_rows, "live_asr_rows": p2_rows},
        "LIVE_SPANS": [{"cue_idx": r["cue_idx"], "arm_a_items": [{"asr_ja": "対象", "seg_start_s": 11.0}]} for r in p2_rows],
        "CLEAN_HISTORY": {"rows": clean_prior},
        "LIVE_HISTORY": {"captions": live_prior},
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for name, value in files.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        monkeypatch.setattr(runner, name, path)

    result = runner.build_inputs()["units"][0]
    assert result["history"] == {track: [["前です", "之前"]] for track in runner.TRACKS}
    assert result["history_provenance"]["live_asr_ja"] == {
        "target_start_s": 11.0, "entries": [{"seq": 1, "source_end_s": 8.0, "final_visible_s": 8.8}],
    }


def test_hy_prompt_has_only_past_background_and_current_request():
    messages = runner.hy_mt3_request("今は行かない。", [["明日？", "明天？"]])
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert messages[0]["content"].startswith("【背景信息】\n日文：明日？\n中文：明天？")
    assert messages[0]["content"].endswith("\n\n今は行かない。")
    assert "【背景信息】" not in runner.hy_mt3_request("今日は無理。", [])[0]["content"]


def test_non_eos_kana_and_empty_never_deliver():
    assert runner.hy_mt3_output("我今天不去。", "我今天不去。", "eos")["valid"]
    assert not runner.hy_mt3_output("我今天不去。", "我今天不去。", "length_limit")["valid"]
    assert not runner.hy_mt3_output("我不去カラオケ。", "我不去カラオケ。", "eos")["valid"]
    assert not runner.hy_mt3_output("", "", "eos")["valid"]


def test_compare_preserves_empty_input_in_delivered_denominator():
    inputs = {"units": [
        {"cue_idx": 1, "gold_zh": "今天不去。", "primary_tag": "OK"},
        {"cue_idx": 2, "gold_zh": "昨天已经去了。", "primary_tag": "E4"},
    ]}
    runs = {
        arm: {"arm": arm, "inputs_sha256": runner.canonical_json_sha256(inputs), "runtime": {"device": "gpu"}, "rows": {
            track: [
                {"cue_idx": 1, "text_zh": "今天不去。", "valid": True, "latency_ms": 20.0, "stop_reason": "eos"},
                {"cue_idx": 2, "text_zh": "", "valid": False, "latency_ms": None, "stop_reason": "empty_input"},
            ] for track in runner.TRACKS
        }} for arm in runner.ARMS
    }
    metrics = runner.summarize(inputs, runs)["tracks"]["live_asr_ja"]["metrics"]["all26"]["hy_mt3"]
    assert metrics["diagnostic_raw"]["attempt_p50_ms"] == 20.0
    assert metrics["valid_only"]["count"] == 1
    assert metrics["delivered"]["denominator"] == 2
    assert metrics["delivered"]["availability_rate"] == 0.5
    assert metrics["delivered"]["completion_p95_ms"] is None
