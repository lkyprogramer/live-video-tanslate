import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="The native decoder uses Apple Accelerate")
def test_native_beam_normalization_and_winning_score(tmp_path):
    source = Path(__file__).resolve().parent / "native" / "rnnt_scores.mm"
    binary = tmp_path / "rnnt_scores"
    subprocess.run(
        ["clang++", "-O3", "-std=c++20", "-fobjc-arc", "-DACCELERATE_NEW_LAPACK",
         str(source), "-framework", "Foundation", "-framework", "CoreML",
         "-framework", "Accelerate", "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
