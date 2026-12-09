import json
import signal
from unittest.mock import Mock

import pytest

from p0.stage8_eval import run_round1_guard as guard


def test_macos_pressure_and_swap_units(monkeypatch):
    output = "vm.swapusage: total = 4.00G used = 1.50G free = 2.50G (encrypted)\n"
    read = Mock(return_value=output + "kern.memorystatus_vm_pressure_level: 2\n")
    monkeypatch.setattr(guard.subprocess, "check_output", read)
    assert guard.sample_memory() == (2, 1536)
    read.return_value = output
    with pytest.raises(ValueError):
        guard.sample_memory()


@pytest.mark.parametrize(("samples", "seconds", "expected", "reason"), [
    ([(2, 100)], [0], 75, "initial_memory_pressure"),
    ([(1, 100), (2, 101), (4, 101)], [0, 10], 76, "sustained_memory_pressure"),
    ([(1, 100), (1, 357)], [0], 76, "swap_growth"),
    ([(1, 100), (2, 101), (1, 102), (2, 103)], [0, 8, 12], 0, None),
    ([(1, 100), OSError("sysctl unavailable")], [0], 75, "sysctl unavailable"),
])
def test_guard_stops_only_its_owned_arm(tmp_path, monkeypatch, samples, seconds, expected, reason):
    path = tmp_path / "samples.jsonl"
    monkeypatch.setattr(guard.sys, "argv", ["guard", "--log", str(path), "asr"])
    reads = Mock(side_effect=samples)
    monkeypatch.setattr(guard, "sample_memory", reads)
    child = Mock(pid=12345)
    child.poll.side_effect = lambda: 0 if reason is None and reads.call_count == len(samples) else None
    launch = Mock(return_value=child)
    kill = Mock()
    monkeypatch.setattr(guard.subprocess, "Popen", launch)
    monkeypatch.setattr(guard.os, "killpg", kill)
    now = [0]
    ticks = iter(seconds[1:])
    monkeypatch.setattr(guard.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(guard.time, "sleep", lambda _: now.__setitem__(0, next(ticks)))
    assert guard.main() == expected
    events = [json.loads(row) for row in path.read_text().splitlines()]
    if reason:
        assert events[-1]["reason"] == reason
    else:
        assert events[-1]["returncode"] == 0
    if reason == "initial_memory_pressure":
        launch.assert_not_called()
        kill.assert_not_called()
    elif reason:
        kill.assert_called_once_with(child.pid, signal.SIGTERM)
    else:
        kill.assert_not_called()
