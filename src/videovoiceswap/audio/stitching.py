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
