from p0.stage8_eval.run_round1_nemotron import _summarize_layers


def test_failed_and_empty_rows_keep_the_delivered_denominator():
    rows = [
        {"reference_ja": "はい", "hyp_ja": "はい", "flags": ["ane_error_1"], "timing": {"total_ms": 1}},
        {"reference_ja": "はい", "hyp_ja": "。", "flags": [], "timing": {"total_ms": 2}},
        {"reference_ja": "いいえ", "hyp_ja": "いいえ", "flags": [], "timing": {"total_ms": 30}},
    ]

    layers = _summarize_layers(rows)

    assert layers["diagnostic_raw"]["p50_ms"] == 2
    assert layers["valid_only"]["n"] == 1
    assert layers["valid_only"]["p95_ms"] == 30
    assert layers["delivered"]["n"] == 3
    assert layers["delivered"]["cer_v2_counts"] == {"S": 0, "D": 4, "I": 0, "N": 7}
    assert layers["delivered"]["p50_ms"] is None
    assert layers["delivered"]["p95_ms"] is None
