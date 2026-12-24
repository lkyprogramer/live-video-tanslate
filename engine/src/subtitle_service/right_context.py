"""Conservative right-context selection and cross-boundary duplicate-char guard."""

from __future__ import annotations

import unicodedata

FRAME_SAMPLES = 1280
MAX_RIGHT_SAMPLES = 4 * FRAME_SAMPLES
CROSS_BOUNDARY_DUP_WINDOW_SAMPLES = FRAME_SAMPLES


def normalized(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def last_alnum_char(text: str) -> str:
    norm = normalized(text)
    return norm[-1] if norm else ""


def choose_right(
    base_text: str,
    right_text: str,
    base_tokens,
    right_tokens,
    start_sample: int,
    end_sample: int,
) -> bool:
    """Accept an interior substitution with two-frame edge clearance.

    Timed tuples are (native token ID, absolute emission sample). Require
    a shared acoustic token prefix, retain the original in the case of
    nonempty-to-empty collapse or a pure prefix extension/deletion.
    """
    base_norm = normalized(base_text)
    right_norm = normalized(right_text)
    if (
        not base_norm
        or not right_norm
        or base_norm.startswith(right_norm)
        or right_norm.startswith(base_norm)
    ):
        return False
    base = [(token, sample) for token, sample in base_tokens if start_sample <= sample < end_sample]
    right = [(token, sample) for token, sample in right_tokens if start_sample <= sample < end_sample]
    common = 0
    while common < min(len(base), len(right)) and base[common][0] == right[common][0]:
        common += 1
    return (
        1 <= common < min(len(base), len(right))
        and max(base[common][1], right[common][1]) <= end_sample - 2 * FRAME_SAMPLES
    )


def strip_cross_boundary_dup_char(
    text: str,
    *,
    dup_char: str,
    first_token_sample: int,
    boundary_sample: int,
    prev_token_sample: int = 0,
    window_samples: int = CROSS_BOUNDARY_DUP_WINDOW_SAMPLES,
) -> tuple[str, bool]:
    """Strip a single leading duplicate char emitted right at a right-context cut.

    Requires timing proximity to either the ownership boundary or the prior
    replaced token anchor so separately spoken repeats (e.g. 772ms double-n)
    are preserved.
    """
    if not text or not dup_char or first_token_sample <= 0:
        return text, False
    near_boundary = abs(first_token_sample - boundary_sample) <= window_samples
    near_prev = prev_token_sample > 0 and abs(first_token_sample - prev_token_sample) <= window_samples
    if not (near_boundary or near_prev):
        return text, False
    for idx, ch in enumerate(text):
        norm_ch = unicodedata.normalize("NFKC", ch)
        if any(c.isalnum() for c in norm_ch):
            if norm_ch != dup_char:
                return text, False
            stripped = text[idx + 1 :].lstrip("、。．，？！?! \u3000")
            if normalized(stripped):
                return stripped, True
            return text, False
    return text, False
