"""In-memory NumPy audio stitching and equal-power crossfading."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def match_length(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad with zeros or truncate `audio` along axis 0 to match `target_samples`."""
    current = audio.shape[0]
    if current == target_samples:
        return audio
    if current > target_samples:
        return audio[:target_samples]
    pad_len = target_samples - current
    if audio.ndim == 1:
        return np.pad(audio, (0, pad_len), mode="constant")
    return np.pad(audio, ((0, pad_len), (0, 0)), mode="constant")


def crossfade_arrays(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    """Apply an equal-power cosine-squared crossfade into the start of `chunk2`.

    Returns a new array matching `chunk2` with its leading `overlap` samples blended
    with the trailing `overlap` samples of `chunk1`.
    """
    out = np.array(chunk2, dtype=np.float32, copy=True)
    if overlap <= 0 or chunk1.shape[0] == 0 or chunk2.shape[0] == 0:
        return out

    actual = min(overlap, chunk1.shape[0], chunk2.shape[0])
    t = np.linspace(0.0, np.pi / 2.0, actual, dtype=np.float32)
    fade_out = np.cos(t) ** 2
    fade_in = np.sin(t) ** 2

    if out.ndim == 2:
        fade_out = fade_out[:, np.newaxis]
        fade_in = fade_in[:, np.newaxis]

    out[:actual] = out[:actual] * fade_in + chunk1[-actual:] * fade_out
    return out


def stitch_segments_into_base(
    base_audio: np.ndarray,
    sr: int,
    replacements: Sequence[tuple[float, float, np.ndarray]],
    crossfade_ms: float = 20.0,
) -> np.ndarray:
    """Replace time ranges in `base_audio` with processed segments using smooth crossfades.

    Parameters
    ----------
    base_audio:
        Original full-length mono float32 audio array.
    sr:
        Sample rate of both `base_audio` and all replacement segments.
    replacements:
        Sequence of `(start_s, end_s, processed_segment)` sorted by `start_s`.
    crossfade_ms:
        Boundary crossfade length in milliseconds to eliminate clicks/pops.
    """
    result = np.array(base_audio, dtype=np.float32, copy=True)
    total_samples = result.shape[0]
    fade_samples = max(0, int(round((crossfade_ms / 1000.0) * sr)))

    for start_s, end_s, seg in sorted(replacements, key=lambda x: x[0]):
        start_idx = max(0, min(total_samples, int(round(start_s * sr))))
        end_idx = max(start_idx, min(total_samples, int(round(end_s * sr))))
        seg_len = end_idx - start_idx
        if seg_len <= 0 or seg.size == 0:
            continue

        seg_arr = match_length(np.asarray(seg, dtype=np.float32), seg_len)
        actual_fade = min(fade_samples, seg_len // 2)

        if actual_fade > 0:
            t = np.linspace(0.0, np.pi / 2.0, actual_fade, dtype=np.float32)
            fade_in = np.sin(t) ** 2
            fade_out = np.cos(t) ** 2

            # Smooth entry boundary
            if start_idx > 0:
                seg_arr[:actual_fade] = (
                    result[start_idx : start_idx + actual_fade] * fade_out
                    + seg_arr[:actual_fade] * fade_in
                )
            # Smooth exit boundary
            if end_idx < total_samples:
                seg_arr[-actual_fade:] = (
                    seg_arr[-actual_fade:] * fade_out
                    + result[end_idx - actual_fade : end_idx] * fade_in
                )

        result[start_idx:end_idx] = seg_arr

    return result


def merge_time_ranges(
    ranges: Sequence[tuple[float, float]],
    *,
    tolerance_s: float = 0.02,
) -> list[tuple[float, float]]:
    """Sort and coalesce overlapping or nearly-adjacent ``(start_s, end_s)`` intervals."""
    cleaned = sorted((float(s), float(e)) for s, e in ranges if float(e) > float(s) + 1e-4)
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + tolerance_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def is_partial_coverage(
    ranges: Sequence[tuple[float, float]],
    duration_s: float,
    *,
    full_tolerance_s: float = 0.5,
) -> bool:
    """Return True when ``ranges`` covers a strict subset of ``[0, duration_s]``."""
    if duration_s <= 0.0:
        return False
    merged = merge_time_ranges(ranges)
    if not merged:
        return False
    covered = sum(
        max(0.0, min(duration_s, e) - max(0.0, min(duration_s, s))) for s, e in merged
    )
    return covered < max(0.0, duration_s - full_tolerance_s)


def mask_audio_to_ranges(
    processed: np.ndarray,
    original: np.ndarray,
    sr: int,
    ranges: Sequence[tuple[float, float]],
    *,
    crossfade_ms: float = 25.0,
) -> np.ndarray:
    """Apply ``processed`` strictly inside ``ranges`` while keeping ``original`` untouched outside.

    Uses smooth cosine-squared crossfades at interval boundaries so unswapped speakers keep
    bit-for-bit pristine original room acoustics and background audio without clicks or double-FX.
    """
    proc = np.asarray(processed, dtype=np.float32)
    orig = np.asarray(original, dtype=np.float32)
    if proc.size == 0 or orig.size == 0 or sr <= 0:
        return proc

    if proc.ndim == 2 and orig.ndim == 1:
        orig = np.repeat(orig[:, np.newaxis], proc.shape[1], axis=1)
    elif orig.ndim == 2 and proc.ndim == 1:
        proc = np.repeat(proc[:, np.newaxis], orig.shape[1], axis=1)
    elif proc.ndim == 2 and orig.ndim == 2 and proc.shape[1] != orig.shape[1]:
        if orig.shape[1] == 1:
            orig = np.repeat(orig, proc.shape[1], axis=1)
        elif proc.shape[1] == 1:
            proc = np.repeat(proc, orig.shape[1], axis=1)

    total_samples = min(proc.shape[0], orig.shape[0])
    merged = merge_time_ranges(ranges, tolerance_s=max(0.02, crossfade_ms / 1000.0))
    if not merged:
        return orig[:total_samples].copy()

    fade_samples = max(0, int(round((crossfade_ms / 1000.0) * sr)))
    alpha = np.zeros(total_samples, dtype=np.float32)
    for start_s, end_s in merged:
        s_idx = max(0, min(total_samples, int(round(start_s * sr))))
        e_idx = max(s_idx, min(total_samples, int(round(end_s * sr))))
        seg_len = e_idx - s_idx
        if seg_len <= 0:
            continue
        seg_w = np.ones(seg_len, dtype=np.float32)
        actual_fade = min(fade_samples, seg_len // 2)
        if actual_fade > 0:
            t = np.linspace(0.0, np.pi / 2.0, actual_fade, dtype=np.float32)
            if s_idx > 0:
                seg_w[:actual_fade] = np.sin(t) ** 2
            if e_idx < total_samples:
                seg_w[-actual_fade:] = np.cos(t) ** 2
        alpha[s_idx:e_idx] = np.maximum(alpha[s_idx:e_idx], seg_w)

    if proc.ndim == 2:
        a = alpha[:, np.newaxis]
        out = orig[:total_samples] * (1.0 - a) + proc[:total_samples] * a
    else:
        out = orig[:total_samples] * (1.0 - alpha) + proc[:total_samples] * alpha
    return out.astype(np.float32, copy=False)
