import hashlib
import json
from types import SimpleNamespace

import pytest

from p0.perf_probe import compare_ane_decode as comparison


def test_comparison_binds_session_audio_and_distinct_libraries(tmp_path):
    pcm = bytes(range(64))
    (tmp_path / "audio.s16le").write_bytes(pcm)
    selected = dict(stage="vad_released", session_id="selected", segment_id=1,
                    start_sample=3, end_sample=17)
    other = dict(selected, session_id="before-seek", start_sample=1)
    (tmp_path / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in (other, selected)))
    source = dict(id="work", media="audio.s16le", format="s16le", trace="trace.jsonl",
                  session_id="selected", expected_windows=1, pad_samples=0,
                  pcm_sha256=hashlib.sha256(pcm).hexdigest())
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"sources": [source]}))
    windows = tmp_path / "windows"
    comparison.prepare(SimpleNamespace(spec=spec, output=windows))
    (row, waveform), = comparison.load_windows(windows)
    assert len(waveform) == 14
    assert row["window_sha256"] == hashlib.sha256(pcm[6:34]).hexdigest()

    with pytest.raises(ValueError, match="different dylib binaries"):
        comparison.run(SimpleNamespace(windows=windows, repeats=2, a=spec, b=spec))
    (windows / row["pcm_path"]).write_bytes(bytes(len(pcm)))
    with pytest.raises(ValueError, match="PCM receipt mismatch"):
        list(comparison.load_windows(windows))


def test_missing_native_observation_cannot_produce_a_latency_percentile():
    assert comparison.quantiles([8.0, 12.0], expected=3) == {
        "n": 2, "expected": 3, "p50": None, "p95": None,
    }
