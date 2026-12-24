"""Exercise actual recognizer initialization and decoding with stub native ABIs."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from subtitle_service import local_pipeline as lp


@pytest.fixture
def native(monkeypatch, tmp_path):
    events = []
    settings = SimpleNamespace(device="ane", decoding="greedy", threads=2, vad_pause_ms=600)
    state = SimpleNamespace(ready=True, fallback=None, lock=None, cancel=None)

    class Ane:
        retired = False
        last_token_end_sample = 1280

        @staticmethod
        def is_ready(_path):
            return state.ready

        def __init__(self, *_args):
            events.append("ane_open")

        def transcribe(self, *_args, **_kwargs):
            events.append("ane_decode")
            if state.fallback is not None:
                raise lp._AneFallback(state.fallback)
            return "テスト"

        def close(self):
            events.append("ane_close")

    class Lib:
        def __getattr__(self, name):
            def fn(*args):
                events.append(name)
                if name == "speech_model_load":
                    if state.lock is not None:
                        assert state.lock.locked()
                    if state.cancel is not None:
                        state.cancel.set()
                    args[2]._obj.value = 42
                if name == "speech_request_new":
                    assert args[0].value == 42
                    args[1]._obj.value = 43
                if name == "speech_request_result":
                    return 44
                if name in ("speech_result_text",):
                    return "テスト".encode()
                return 0

            setattr(self, name, fn)
            return fn

    monkeypatch.setattr(lp, "NeMoAneBridge", Ane)
    monkeypatch.setattr(lp.ctypes, "CDLL", lambda _path: Lib())
    monkeypatch.setattr(lp, "silero_config", lambda *_args: object())

    def construct():
        return lp.SpeechCppNeMoRecognizer(
            tmp_path / "speech-cpp" / "libspeech.dylib",
            tmp_path / "speech-cpp" / "model.gguf",
            tmp_path / "vad.onnx",
            settings,
        )

    return construct, events, settings, state


@pytest.mark.parametrize("reason,code", [("ane_too_long", 2), ("ane_retired", -2), ("ane_error_8", 8)])
def test_healthy_ane_defers_model_until_fallback(native, reason, code):
    construct, events, _, state = native
    rec = construct()
    pcm = np.zeros(1600, dtype=np.float32)
    assert rec.last_decode_meta["backend"] == "ane"
    assert rec.decode(pcm) == "テスト"
    assert "speech_model_load" not in events

    state.fallback = code
    state.lock = threading.Lock()
    assert rec.decode(pcm, gpu_lock=state.lock) == "テスト"
    assert rec.last_decode_meta["fallback_reason"] == reason
    assert rec.last_decode_meta["backend"] == "speech_cpp_gpu"
    assert rec.decode(pcm, gpu_lock=state.lock) == "テスト"
    assert events.count("speech_model_load") == 1
    assert events.count("speech_request_free") == 2
    rec.close()
    rec.close()
    assert events.count("speech_model_free") == 1
    assert rec.decode(pcm) == ""


@pytest.mark.parametrize("device,ready", [("cpu", True), ("gpu", True), ("ane", False)])
def test_unavailable_ane_and_cpp_primary_load_eagerly(native, device, ready):
    construct, events, settings, state = native
    settings.device = device
    state.ready = ready
    rec = construct()
    assert events.count("speech_model_load") == 1
    assert events.count("speech_transcribe") == 1
    if device == "ane":
        assert rec.last_decode_meta["fallback_reason"] == "ane_assets_missing"
    rec.close()


def test_cancelled_fallback_never_starts_request(native):
    construct, events, _, state = native
    rec = construct()
    state.fallback = 2
    pcm = np.zeros(1600, dtype=np.float32)
    cancel = threading.Event()
    cancel.set()
    assert rec.decode(pcm, cancel_event=cancel) == ""
    assert "speech_model_load" not in events

    cancel = threading.Event()
    state.cancel = cancel
    assert rec.decode(pcm, cancel_event=cancel) == ""
    assert events.count("speech_model_load") == 1
    assert "speech_request_new" not in events
    assert rec.last_decode_meta["last_token_end_sample"] == 0

    state.cancel = None
    assert rec.decode(pcm, cancel_event=threading.Event()) == "テスト"
    assert events.count("speech_model_load") == 1
    rec.close()


def test_close_before_first_fallback_does_not_load_model(native):
    construct, events, _, _ = native
    rec = construct()
    rec.close()
    assert rec.decode(np.zeros(1600, dtype=np.float32)) == ""
    assert events.count("ane_close") == 1
    assert "speech_model_load" not in events
    assert "speech_model_free" not in events
