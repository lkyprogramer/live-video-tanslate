"""Minimal vendored Cohere Transcribe 2.0 MLX runtime for async long-window refinement.

Adapted from MIT-licensed ninehills/cohere-asr-mlx@0fabd5f.
"""

from .refiner import (
    CohereLongWindowRefiner,
    RefinerResult,
    RefinerWindow,
    RefinerWindowAccumulator,
)

__all__ = [
    "CohereLongWindowRefiner",
    "RefinerResult",
    "RefinerWindow",
    "RefinerWindowAccumulator",
]
