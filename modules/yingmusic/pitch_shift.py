"""Adaptive octave-safe pitch shifting helper for YingMusic-SVC."""

from __future__ import annotations

import numpy as np
import torch


def calculate_semitone_shift(source_f0: torch.Tensor, reference_f0: torch.Tensor) -> float:
    src = source_f0.detach().cpu().numpy()
    ref = reference_f0.detach().cpu().numpy()
    src_valid = src[src > 1.0]
    ref_valid = ref[ref > 1.0]
    if src_valid.size == 0 or ref_valid.size == 0:
        return 0.0
    mean_log_diff = float(np.mean(np.log(ref_valid)) - np.mean(np.log(src_valid)))
    return float(12.0 * mean_log_diff / np.log(2.0))


def adaptive_pitch_shift_factor(
    voiced_f0_ori: torch.Tensor,
    low_threshold: float = 120.0,
    high_threshold: float = 205.0,
    min_factor: float = 0.3,
    max_factor: float = 1.0,
) -> float:
    arr = voiced_f0_ori.detach().cpu().numpy()
    valid = arr[arr > 1.0]
    if valid.size == 0:
        return max_factor
    mean_f0 = float(np.mean(valid))
    if mean_f0 > high_threshold:
        return max(min_factor, max_factor - (mean_f0 - high_threshold) / (560.0 - high_threshold))
    if mean_f0 < low_threshold:
        return max_factor - (low_threshold - mean_f0) / low_threshold * 1.2
    return max_factor


def adjust_f0_semitones(f0_sequence: torch.Tensor, n_semitones: float) -> torch.Tensor:
    if abs(n_semitones) < 0.1:
        return f0_sequence.clone()
    adjusted = f0_sequence.clone()
    factor = 2.0 ** (n_semitones / 12.0)
    valid_mask = adjusted > 1.0
    adjusted[valid_mask] = adjusted[valid_mask] * factor
    return adjusted


def preprocess_yingmusic_f0(
    voiced_f0_ori: torch.Tensor,
    voiced_f0_alt: torch.Tensor,
    f0_alt: torch.Tensor,
    *,
    auto_adjust: bool = True,
    manual_semitones: int = 0,
) -> tuple[torch.Tensor, float]:
    """Compute octave-safe or manual pitch shift for singing conversion."""
    if manual_semitones != 0:
        return adjust_f0_semitones(f0_alt, float(manual_semitones)), float(manual_semitones)
    if not auto_adjust:
        return f0_alt.clone(), 0.0

    base_shift = calculate_semitone_shift(voiced_f0_alt, voiced_f0_ori)
    factor = adaptive_pitch_shift_factor(voiced_f0_ori)
    predicted = float(np.clip(base_shift * factor + 3.5, -24.0, 24.0))
    # Quantize large cross-gender vocal jumps to clean musical octaves (±12 st) to stay in key!
    if predicted >= 7.0:
        snapped = 12.0
    elif predicted <= -7.0:
        snapped = -12.0
    else:
        snapped = 0.0
    return adjust_f0_semitones(f0_alt, snapped), snapped
