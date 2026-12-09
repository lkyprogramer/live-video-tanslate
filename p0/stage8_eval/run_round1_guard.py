"""Run one Stage 8 model experiment while enforcing the frozen macOS memory limits."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = ROOT / "docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json"
MODULES = {"asr": "p0.stage8_eval.run_round1_nemotron", "mt": "p0.stage8_eval.run_round1_mt"}


def sample_memory():
    report = subprocess.check_output(
        ["/usr/sbin/sysctl", "vm.swapusage", "kern.memorystatus_vm_pressure_level"],
        text=True, timeout=5,
    )
    swap = re.search(r"\bused\s*=\s*([\d.]+)([KMGT])\b", report)
    pressure = re.search(r"^kern\.memorystatus_vm_pressure_level:\s*([124])\s*$", report, re.M)
    if not pressure or not swap:
        raise ValueError("Incomplete macOS memory-pressure or swap reading")
    multiplier = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2}[swap[2]]
    return int(pressure[1]), float(swap[1]) * multiplier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("experiment", choices=MODULES)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    limits = json.loads(THRESHOLDS.read_text())["resources"]
    model_args = args.args[1:] if args.args[:1] == ["--"] else args.args
    command = [sys.executable, "-B", "-m", MODULES[args.experiment], *model_args]
    started = time.monotonic()
    child = None
    with args.log.open("x", encoding="utf-8", buffering=1) as log:
        def record(event, **fields):
            log.write(json.dumps(dict(event=event, utc=datetime.now(timezone.utc).isoformat(),
                                      elapsed_s=round(time.monotonic() - started, 3), **fields)) + "\n")

        def interrupt(signum, _frame):
            raise KeyboardInterrupt(signal.Signals(signum).name)

        previous_handler = signal.signal(signal.SIGTERM, interrupt)
        try:
            level, initial_swap = sample_memory()
            record("preflight", memory_pressure=level, swap_used_mib=initial_swap)
            if level != 1:
                record("blocked", reason="initial_memory_pressure")
                return 75
            child = subprocess.Popen(command, start_new_session=True)
            warning_since = None
            while True:
                level, swap = sample_memory()
                now = time.monotonic()
                if level == 1:
                    warning_since = None
                elif warning_since is None:
                    warning_since = now
                growth = swap - initial_swap
                record("sample", memory_pressure=level, swap_used_mib=swap, swap_growth_mib=growth)
                if growth > limits["swap_growth_stop_mib"]:
                    record("resource_abort", reason="swap_growth")
                    return 76
                if warning_since is not None and now - warning_since >= limits["yellow_or_red_pressure_stop_s"]:
                    record("resource_abort", reason="sustained_memory_pressure")
                    return 76
                status = child.poll()
                if status is not None:
                    record("exit", returncode=status)
                    return status
                time.sleep(1)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            record("blocked", reason=str(error))
            return 75
        except KeyboardInterrupt as error:
            record("interrupted", reason=str(error) or "SIGINT")
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                except ProcessLookupError:
                    child.wait()


if __name__ == "__main__":
    sys.exit(main())
