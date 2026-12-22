"""Fast hybrid acoustic trajectory analysis (GPU MLE RT60 + DRR + calibrated Speech2RIR)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from videovoiceswap.audio.io import resample_audio
from videovoiceswap.domain.params import AcousticTrackingParams
from videovoiceswap.models.manager import ProgressCallback
from videovoiceswap.models.rt60 import (
    _histogram_mode_estimate,
    drr_to_wet_mix,
    estimate_speech_drr_proxy,
    estimate_stereo_cdr_and_spatial,
    fast_blind_rt60_subband_frames,
    fuse_drr_and_stereo_cdr,
    is_dry_room,
)
from videovoiceswap.models.speech2rir import (
    EstimatedRirResult,
    Speech2RIRRunner,
    calibrate_rir_to_target_rt60,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AcousticProfile:
    """Time-varying room acoustics trajectory measured from source audio."""

    times_s: np.ndarray  # (W,) window center timestamps in seconds
    rt60_s: np.ndarray  # (W,) smoothed RT60 (seconds), NaN if unavailable
    drr_db: np.ndarray  # (W,) smoothed DRR (dB), NaN if unavailable
    wet_mix: np.ndarray  # (W,) recommended wet mix [0.12..0.80]
    active_mask: np.ndarray  # (W,) bool mask of speech-active windows
    change_points_s: list[float]  # detected acoustic/scene shift timestamps (seconds)
    duration_s: float = 0.0

    def sample_at(self, time_s: float) -> tuple[float | None, float | None]:
        """Return interpolated ``(rt60_s, drr_db)`` at ``time_s`` for interactive UI readouts."""
        if self.times_s.size == 0:
            return None, None

        t_clamped = float(np.clip(time_s, float(self.times_s[0]), float(self.times_s[-1])))

        rt60_val: float | None = None
        valid_r = np.isfinite(self.rt60_s)
        if np.any(valid_r):
            rt60_val = float(np.interp(t_clamped, self.times_s[valid_r], self.rt60_s[valid_r]))

        drr_val: float | None = None
        valid_d = np.isfinite(self.drr_db)
        if np.any(valid_d):
            drr_val = float(np.interp(t_clamped, self.times_s[valid_d], self.drr_db[valid_d]))

        return rt60_val, drr_val

    def summary_ranges(
        self,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Return ``(min_rt60, max_rt60, min_drr, max_drr)`` over finite active points."""
        mask_r = self.active_mask & np.isfinite(self.rt60_s)
        if not np.any(mask_r):
            mask_r = np.isfinite(self.rt60_s)
        mask_d = self.active_mask & np.isfinite(self.drr_db)
        if not np.any(mask_d):
            mask_d = np.isfinite(self.drr_db)

        min_r = float(np.min(self.rt60_s[mask_r])) if np.any(mask_r) else None
        max_r = float(np.max(self.rt60_s[mask_r])) if np.any(mask_r) else None
        min_d = float(np.min(self.drr_db[mask_d])) if np.any(mask_d) else None
        max_d = float(np.max(self.drr_db[mask_d])) if np.any(mask_d) else None
        return min_r, max_r, min_d, max_d


@dataclass(slots=True)
class AcousticSegmentPlan:
    """Planned acoustically homogeneous segment with calibrated RIR and adaptive wet mix."""

    start_s: float
    end_s: float
    rir_waveform: np.ndarray
    sample_rate: int
    median_rt60: float | None
    median_drr_db: float | None
    recommended_wet_mix: float
    subband_rt60: tuple[float | None, float | None, float | None] = (None, None, None)
    stereo_width: float = 0.70
    stereo_pan: float = 0.0


def median_smooth_curve(
    values: np.ndarray,
    active_mask: np.ndarray,
    *,
    kernel: int = 3,
) -> np.ndarray:
    """Median-filter finite active samples and linearly interpolate across silent gaps."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.array([], dtype=np.float32)

    valid_idx = np.flatnonzero(np.asarray(active_mask, dtype=bool) & np.isfinite(arr))
    if valid_idx.size == 0:
        valid_idx = np.flatnonzero(np.isfinite(arr))
    if valid_idx.size == 0:
        return np.full(n, np.nan, dtype=np.float32)

    valid_vals = arr[valid_idx]
    k = max(1, int(kernel))
    if k % 2 == 0:
        k += 1
    half = k // 2

    if valid_vals.size >= 3 and half > 0:
        smoothed_valid = np.empty_like(valid_vals)
        for i in range(valid_vals.size):
            lo = max(0, i - half)
            hi = min(valid_vals.size, i + half + 1)
            smoothed_valid[i] = float(np.median(valid_vals[lo:hi]))
    else:
        smoothed_valid = valid_vals.copy()

    # Interpolate across inactive gaps so visual curves and hover readouts stay continuous
    all_positions = np.arange(n, dtype=np.float64)
    interp_vals = np.interp(all_positions, valid_idx.astype(np.float64), smoothed_valid)
    return interp_vals.astype(np.float32)


def detect_acoustic_change_points(
    times_s: np.ndarray,
    rt60_smooth: np.ndarray,
    drr_smooth: np.ndarray,
    active_mask: np.ndarray,
    duration_s: float,
    *,
    rt60_threshold_s: float = 0.16,
    drr_threshold_db: float = 2.4,
    min_segment_s: float = 3.0,
    hard_cuts_s: Sequence[float] | None = None,
) -> list[float]:
    """Detect sustained RT60 and/or DRR shifts, merging optional visual scene cuts.

    Requires 2 consecutive active windows to exceed either the RT60 threshold
    (absolute + 22% relative delta) or the DRR distance threshold so isolated noisy
    consonants or transients do not cause false splits.
    """
    if duration_s <= 0.0:
        return []

    hard_cuts = sorted(
        {round(float(t), 3) for t in (hard_cuts_s or []) if 0.5 < float(t) < duration_s - 0.5}
    )
    if times_s.size < 3:
        return hard_cuts

    macro_bounds = [0.0, *hard_cuts, float(duration_s)]
    detected_cuts: list[float] = list(hard_cuts)

    active = np.asarray(active_mask, dtype=bool)
    rt60_arr = np.asarray(rt60_smooth, dtype=np.float64)
    drr_arr = np.asarray(drr_smooth, dtype=np.float64)
    t_arr = np.asarray(times_s, dtype=np.float64)

    for reg_start, reg_end in zip(macro_bounds[:-1], macro_bounds[1:], strict=True):
        if (reg_end - reg_start) < 2.0 * min_segment_s:
            continue

        reg_indices = [
            int(i)
            for i in range(t_arr.size)
            if active[i]
            and reg_start <= t_arr[i] < reg_end
            and (np.isfinite(rt60_arr[i]) or np.isfinite(drr_arr[i]))
        ]
        if len(reg_indices) < 4:
            continue

        seg_start_s = reg_start
        seg_rt60s: list[float] = []
        seg_drrs: list[float] = []
        pending_pos: int | None = None
        pending_count = 0

        for pos, idx in enumerate(reg_indices):
            r = float(rt60_arr[idx]) if np.isfinite(rt60_arr[idx]) else None
            d = float(drr_arr[idx]) if np.isfinite(drr_arr[idx]) else None

            # Establish a stable baseline from the first 2 active windows of the segment
            if len(seg_rt60s) < 2 and len(seg_drrs) < 2:
                if r is not None:
                    seg_rt60s.append(r)
                if d is not None:
                    seg_drrs.append(d)
                continue

            base_r = float(np.median(seg_rt60s)) if seg_rt60s else None
            base_d = float(np.median(seg_drrs)) if seg_drrs else None

            both_dry = is_dry_room(base_d, base_r) and is_dry_room(d, r)
            rt60_shifted = (
                not both_dry
                and r is not None
                and base_r is not None
                and abs(r - base_r) >= rt60_threshold_s
                and abs(r - base_r) >= 0.22 * max(base_r, 0.15)
            )
            drr_shifted = (
                not both_dry
                and d is not None
                and base_d is not None
                and abs(d - base_d) >= drr_threshold_db
            )

            if rt60_shifted or drr_shifted:
                if pending_pos is None:
                    pending_pos = pos
                    pending_count = 1
                else:
                    pending_count += 1

                if pending_count >= 2:
                    p_idx = reg_indices[pending_pos]
                    prev_idx = reg_indices[max(0, pending_pos - 1)]
                    cut_t = 0.5 * (float(t_arr[prev_idx]) + float(t_arr[p_idx]))
                    if (cut_t - seg_start_s) >= min_segment_s and (
                        reg_end - cut_t
                    ) >= min_segment_s:
                        detected_cuts.append(round(cut_t, 3))
                        seg_start_s = cut_t
                        # Seed new segment with ONLY the post-transition window `idx`
                        # (skipping the boundary-straddling `pending_pos`) so the baseline
                        # settles cleanly on the new room/position without double-splitting.
                        seg_rt60s = [r] if r is not None else []
                        seg_drrs = [d] if d is not None else []
                        pending_pos = None
                        pending_count = 0
            else:
                pending_pos = None
                pending_count = 0
                if r is not None:
                    seg_rt60s.append(r)
                if d is not None:
                    seg_drrs.append(d)

    # Sort and deduplicate cuts that land within 0.5s of each other
    merged: list[float] = []
    for t in sorted(detected_cuts):
        if t <= 0.5 or t >= duration_s - 0.5:
            continue
        if not merged or (t - merged[-1]) >= 0.5:
            merged.append(t)
    return merged


def select_medoid_rir(
    window_indices: Sequence[int],
    win_results: dict[int, EstimatedRirResult],
) -> tuple[EstimatedRirResult, float | None, float | None]:
    """Select the representative RIR closest to the median (RT60, DRR) of ``window_indices``."""
    candidates = [win_results[i] for i in window_indices if i in win_results]
    if not candidates:
        raise ValueError("Cannot select medoid RIR from empty candidate list.")

    rt60s = [c.estimated_rt60 for c in candidates if c.estimated_rt60 is not None]
    drrs = [c.estimated_drr_db for c in candidates if c.estimated_drr_db is not None]
    med_rt60 = float(np.median(rt60s)) if rt60s else None
    med_drr = float(np.median(drrs)) if drrs else None

    if len(candidates) == 1:
        return candidates[0], med_rt60, med_drr

    best = candidates[0]
    best_dist = float("inf")
    for c in candidates:
        dist = 0.0
        if med_rt60 is not None and c.estimated_rt60 is not None:
            dist += abs(c.estimated_rt60 - med_rt60) / max(med_rt60, 0.2)
        elif med_rt60 is not None:
            dist += 1.0
        if med_drr is not None and c.estimated_drr_db is not None:
            dist += abs(c.estimated_drr_db - med_drr) / 4.0
        elif med_drr is not None:
            dist += 1.0
        if dist < best_dist:
            best_dist = dist
            best = c

    return best, med_rt60, med_drr


def _select_active_stereo_slice(
    stereo_seg: np.ndarray, sr: int, max_duration_s: float = 20.0
) -> np.ndarray:
    """Return the highest-energy contiguous stereo slice up to ``max_duration_s``."""
    target_samples = int(round(max_duration_s * sr))
    n = stereo_seg.shape[0]
    if n <= target_samples or target_samples <= 0 or sr <= 0:
        return stereo_seg
    step = max(1, sr // 4)
    win_steps = max(1, target_samples // step)
    num_blocks = n // step
    if num_blocks <= win_steps:
        return stereo_seg[:target_samples]
    mono = np.mean(stereo_seg[: num_blocks * step], axis=1, dtype=np.float32)
    block_e = np.mean(mono.reshape(num_blocks, step) ** 2, axis=1)
    cs = np.concatenate(([0.0], np.cumsum(block_e)))
    best = int(np.argmax(cs[win_steps:] - cs[:-win_steps]))
    start = best * step
    end = min(n, start + target_samples)
    return stereo_seg[start:end]


def _build_window_starts(duration_s: float, win_s: float, hop_s: float, max_w: int) -> np.ndarray:
    max_start_s = max(0.0, duration_s - win_s)
    eff_hop = max(0.5, hop_s)
    est_windows = int(max_start_s / eff_hop) + 1
    if est_windows > max_w:
        eff_hop = max_start_s / float(max(1, max_w - 1))
    starts_s = np.arange(0.0, max_start_s + 1e-6, eff_hop, dtype=np.float64)
    if starts_s.size == 0 or (max_start_s - starts_s[-1]) > 0.35 * eff_hop:
        starts_s = np.append(starts_s, max_start_s)
    return starts_s


def analyze_acoustic_trajectory(
    audio: np.ndarray,
    sr: int,
    s2r_runner: Speech2RIRRunner,
    params: AcousticTrackingParams,
    *,
    hard_cuts_s: Sequence[float] | None = None,
    base_wet_mix: float = 0.22,
    swapped_baseline_rt60: float | None = None,
    swapped_baseline_drr_db: float | None = None,
    max_windows: int = 480,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[AcousticProfile, list[AcousticSegmentPlan]]:
    """Run fast hybrid acoustic trajectory tracking (GPU MLE RT60 + DRR + calibrated Speech2RIR).

    Primary path (real speech/dialogue/vocals):
      1. Vectorized PyTorch GPU Löllmann MLE blind RT60 + pause-invariant 40 ms offset-drop DRR
         across overlapping windows (~7 ms for 30s, ~80 ms for a 10-minute video!).
      2. Median smoothing & sustained shift detection (merged with optional visual scene cuts).
      3. Single batched GPU Speech2RIR call over ONLY the detected segments, then tail-calibrated
         to each segment's true physical RT60 (eliminating Speech2RIR's flat neural noise floor
         while preserving authentic early-reflection room coloration).

    Fallback path (continuous non-syllabic tones / synthetic mocks with < 2 decay windows):
      Scans active windows directly with batched GPU Speech2RIR + medoid RIR selection.
    """
    raw_arr = np.asarray(audio, dtype=np.float32)
    stereo_raw = raw_arr if raw_arr.ndim == 2 and raw_arr.shape[1] >= 2 else None
    mono = np.mean(raw_arr, axis=1, dtype=np.float32) if raw_arr.ndim > 1 else raw_arr

    total_samples = mono.shape[0]
    duration_s = total_samples / float(sr) if sr > 0 else 0.0
    if total_samples == 0 or sr <= 0:
        empty_profile = AcousticProfile(
            times_s=np.array([], dtype=np.float32),
            rt60_s=np.array([], dtype=np.float32),
            drr_db=np.array([], dtype=np.float32),
            wet_mix=np.array([], dtype=np.float32),
            active_mask=np.array([], dtype=bool),
            change_points_s=[],
            duration_s=0.0,
        )
        return empty_profile, []

    s2r_win_s = max(1.0, float(getattr(s2r_runner, "window_s", 2.0)))

    # Very short audio: estimate a single RIR covering the whole clip
    if duration_s <= max(s2r_win_s * 1.15, 2.6):
        if progress_callback:
            progress_callback(10, "Acoustic scan: estimating single-window RIR...")
        res = s2r_runner.estimate_rir_batch(
            [mono],
            sr,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            use_active_window=False,
        )[0]
        wet = (
            drr_to_wet_mix(res.estimated_drr_db, res.estimated_rt60, base_wet=base_wet_mix)
            if params.auto_adapt_wet_mix
            else base_wet_mix
        )
        profile = AcousticProfile(
            times_s=np.array([duration_s * 0.5], dtype=np.float32),
            rt60_s=np.array(
                [res.estimated_rt60 if res.estimated_rt60 is not None else np.nan],
                dtype=np.float32,
            ),
            drr_db=np.array(
                [res.estimated_drr_db if res.estimated_drr_db is not None else np.nan],
                dtype=np.float32,
            ),
            wet_mix=np.array([wet], dtype=np.float32),
            active_mask=np.array([True], dtype=bool),
            change_points_s=[],
            duration_s=duration_s,
        )
        plan = AcousticSegmentPlan(
            start_s=0.0,
            end_s=duration_s,
            rir_waveform=res.rir_waveform,
            sample_rate=res.sample_rate,
            median_rt60=res.estimated_rt60,
            median_drr_db=res.estimated_drr_db,
            recommended_wet_mix=wet,
        )
        return profile, [plan]

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Acoustic tracking cancelled by user.")

    # --- Stage 1: Vectorized EUSIPCO 2018 Subband MVU RT60(t) + Subband DRR(t) + Stereo CDR ---
    if progress_callback:
        progress_callback(8, "Scanning subband RT60(t), DRR & stereo acoustics...")

    fs_mle = 16000
    audio_16k = resample_audio(mono, sr, fs_mle) if sr != fs_mle else mono
    tf, rtf, rmsf, sb_centers, sb_rt60, _sb_energy = fast_blind_rt60_subband_frames(
        audio_16k,
        fs=fs_mle,
        hop_s=0.05,
        denoise=True,
        progress_callback=(
            (lambda pct, msg: progress_callback(8 + int(pct * 0.25), msg))
            if progress_callback
            else None
        ),
        cancel_event=cancel_event,
    )

    mle_win_s = 2.5
    starts_s = _build_window_starts(duration_s, mle_win_s, params.window_hop_s, max_windows)
    times_s = (starts_s + 0.5 * mle_win_s).astype(np.float32)

    peak_rms = float(np.max(rmsf)) if rmsf.size else 0.0
    floor = max(1e-4, peak_rms * float(10.0 ** (-35.0 / 20.0)))

    raw_rt60 = np.full(starts_s.size, np.nan, dtype=np.float32)
    raw_drr = np.full(starts_s.size, np.nan, dtype=np.float32)
    active_mask = np.zeros(starts_s.size, dtype=bool)

    for i, s_sec in enumerate(starts_s):
        mask = (tf >= s_sec) & (tf <= s_sec + mle_win_s)
        if not np.any(mask):
            continue
        r_sl = rmsf[mask]
        if float(np.percentile(r_sl, 80)) < floor:
            continue
        active_mask[i] = True
        rt_sl = rtf[mask]
        rt_valid = rt_sl[np.isfinite(rt_sl) & (r_sl >= floor * 0.5)]
        if rt_valid.size >= 3:
            est_r = _histogram_mode_estimate(rt_valid)
            if est_r is not None:
                raw_rt60[i] = est_r

        s_idx16 = max(0, int(round(s_sec * fs_mle)))
        e_idx16 = min(audio_16k.size, int(round((s_sec + mle_win_s) * fs_mle)))
        sub_drr = estimate_speech_drr_proxy(audio_16k[s_idx16:e_idx16], fs=fs_mle)
        st_cue = None
        if stereo_raw is not None:
            s_st = max(0, int(round(s_sec * sr)))
            e_st = min(stereo_raw.shape[0], int(round((s_sec + mle_win_s) * sr)))
            if e_st > s_st + 512:
                st_cue = estimate_stereo_cdr_and_spatial(stereo_raw[s_st:e_st], sr)
        drr_val = fuse_drr_and_stereo_cdr(sub_drr, st_cue)
        if drr_val is not None:
            raw_drr[i] = drr_val

    valid_mle_count = int(np.sum(active_mask & np.isfinite(raw_rt60)))

    # If speech-decay estimation succeeded across >= 2 active windows, use the ultra-fast
    # hybrid path (calibrated Speech2RIR run ONCE per detected segment!).
    if valid_mle_count >= 2:
        rt60_smooth = median_smooth_curve(raw_rt60, active_mask, kernel=3)
        drr_smooth = median_smooth_curve(raw_drr, active_mask, kernel=3)

        wet_curve = np.empty(starts_s.size, dtype=np.float32)
        for i in range(starts_s.size):
            if params.auto_adapt_wet_mix:
                r_v = float(rt60_smooth[i]) if np.isfinite(rt60_smooth[i]) else None
                d_v = float(drr_smooth[i]) if np.isfinite(drr_smooth[i]) else None
                wet_curve[i] = drr_to_wet_mix(d_v, r_v, base_wet=base_wet_mix)
            else:
                wet_curve[i] = float(base_wet_mix)

        if progress_callback:
            progress_callback(35, "Detecting room & speaker-distance shifts...")

        change_points = detect_acoustic_change_points(
            times_s,
            rt60_smooth,
            drr_smooth,
            active_mask,
            duration_s,
            rt60_threshold_s=params.rt60_change_threshold_s,
            drr_threshold_db=params.drr_change_threshold_db,
            min_segment_s=params.min_segment_s,
            hard_cuts_s=hard_cuts_s,
        )

        bounds = [
            (float(b0), float(b1))
            for b0, b1 in zip([0.0, *change_points], [*change_points, duration_s], strict=True)
            if (b1 - b0) >= 0.05
        ]
        seg_slices = [
            mono[max(0, int(round(b0 * sr))) : min(total_samples, int(round(b1 * sr)))]
            for b0, b1 in bounds
        ]

        if progress_callback:
            progress_callback(
                45,
                f"Estimating calibrated Speech2RIR for {len(seg_slices)} detected segment(s)...",
            )

        s2r_results = s2r_runner.estimate_rir_batch(
            seg_slices,
            sr,
            progress_callback=lambda pct, msg: (
                progress_callback(45 + int(pct * 0.48), msg) if progress_callback else None
            ),
            cancel_event=cancel_event,
            use_active_window=True,
        )

        plans: list[AcousticSegmentPlan] = []
        for (seg_start, seg_end), s2r_res in zip(bounds, s2r_results, strict=True):
            seg_mask = (times_s >= seg_start) & (times_s <= seg_end) & active_mask
            if not np.any(seg_mask):
                seg_mask = (times_s >= seg_start) & (times_s <= seg_end)

            r_vals = rt60_smooth[seg_mask & np.isfinite(rt60_smooth)]
            d_vals = drr_smooth[seg_mask & np.isfinite(drr_smooth)]
            med_rt60 = (
                float(np.median(r_vals)) if r_vals.size > 0 else s2r_res.estimated_rt60
            )
            med_drr = (
                float(np.median(d_vals)) if d_vals.size > 0 else s2r_res.estimated_drr_db
            )

            # Residual-reverb compensation: avoid stacking a second full reverb when the
            # swapped voice already carries genuine room ambience (confirmed by low DRR < +8 dB
            # OR high RT60 > 0.40s — preventing dry fast continuous speech from false-triggering).
            effective_rt60 = med_rt60
            wet_comp_factor = 1.0
            swp_is_reverberant = (
                swapped_baseline_rt60 is not None
                and np.isfinite(swapped_baseline_rt60)
                and (
                    (
                        swapped_baseline_drr_db is not None
                        and np.isfinite(swapped_baseline_drr_db)
                        and swapped_baseline_drr_db < 8.0
                        and swapped_baseline_rt60 > 0.20
                    )
                    or (swapped_baseline_drr_db is None and swapped_baseline_rt60 > 0.35)
                    or swapped_baseline_rt60 > 0.45
                )
            )
            if med_rt60 is not None and swp_is_reverberant:
                assert swapped_baseline_rt60 is not None
                if med_rt60 <= swapped_baseline_rt60 + 0.06:
                    effective_rt60 = max(0.12, med_rt60 * 0.60)
                    wet_comp_factor = 0.30
                else:
                    swp_excess = max(0.0, swapped_baseline_rt60 - 0.18)
                    effective_rt60 = float(
                        np.sqrt(max(0.01, med_rt60 * med_rt60 - swp_excess * swp_excess))
                    )
                    wet_comp_factor = float(
                        np.clip(effective_rt60 / max(med_rt60, 0.15), 0.35, 1.0)
                    )

            # Measure segment-level 3-band (Low / Mid / High) RT60 from EUSIPCO 2018 subbands
            seg_frame_mask = (tf >= seg_start) & (tf <= seg_end) & (rmsf >= floor * 0.5)
            seg_band_ests: dict[float, float] = {}
            if np.any(seg_frame_mask) and sb_centers:
                for b_idx, fc in enumerate(sb_centers):
                    b_vals = sb_rt60[b_idx, seg_frame_mask]
                    b_valid = b_vals[np.isfinite(b_vals)]
                    if b_valid.size >= 3:
                        est_b = _histogram_mode_estimate(b_valid)
                        if est_b is not None:
                            seg_band_ests[fc] = est_b

            def _grp(lo_hz: float, hi_hz: float) -> float | None:
                vals = [v for fc, v in seg_band_ests.items() if lo_hz <= fc <= hi_hz]
                return float(np.median(vals)) if vals else None

            raw_subband_triplet = (
                _grp(350.0, 850.0),
                _grp(950.0, 2100.0),
                _grp(2400.0, 4200.0),
            )

            # Scale subband RT60s proportionally if residual-reverb compensation reduced target RT60
            sb_scale = (
                float(effective_rt60 / max(med_rt60, 0.05))
                if (effective_rt60 is not None and med_rt60 is not None and med_rt60 > 0.05)
                else 1.0
            )
            eff_subband_triplet = (
                raw_subband_triplet[0] * sb_scale if raw_subband_triplet[0] is not None else None,
                raw_subband_triplet[1] * sb_scale if raw_subband_triplet[1] is not None else None,
                raw_subband_triplet[2] * sb_scale if raw_subband_triplet[2] is not None else None,
            )

            # Measure stereo spatial width & speaker pan balance for this segment
            # (capped to the most active 20s slice so multi-hour segments stay fast & low-RAM)
            seg_stereo_width = 0.70
            seg_stereo_pan = 0.0
            if stereo_raw is not None:
                st_s = max(0, int(round(seg_start * sr)))
                st_e = min(stereo_raw.shape[0], int(round(seg_end * sr)))
                if st_e > st_s + 512:
                    st_slice = _select_active_stereo_slice(
                        stereo_raw[st_s:st_e], sr, max_duration_s=20.0
                    )
                    seg_st = estimate_stereo_cdr_and_spatial(st_slice, sr)
                    if seg_st.is_true_stereo:
                        seg_stereo_width = seg_st.stereo_width
                        seg_stereo_pan = seg_st.pan_balance

            rir_wf = (
                calibrate_rir_to_target_rt60(
                    s2r_res.rir_waveform,
                    s2r_res.sample_rate,
                    effective_rt60,
                    target_drr_db=med_drr,
                    subband_rt60=eff_subband_triplet,
                )
                if effective_rt60 is not None
                else s2r_res.rir_waveform
            )
            raw_wet = (
                drr_to_wet_mix(med_drr, med_rt60, base_wet=base_wet_mix)
                if params.auto_adapt_wet_mix
                else float(base_wet_mix)
            )
            if params.auto_adapt_wet_mix:
                wet = 0.0 if raw_wet <= 0.0 else round(max(0.04, raw_wet * wet_comp_factor), 3)
            else:
                wet = raw_wet
            plans.append(
                AcousticSegmentPlan(
                    start_s=seg_start,
                    end_s=seg_end,
                    rir_waveform=rir_wf,
                    sample_rate=s2r_res.sample_rate,
                    median_rt60=med_rt60,
                    median_drr_db=med_drr,
                    recommended_wet_mix=wet,
                    subband_rt60=eff_subband_triplet,
                    stereo_width=seg_stereo_width,
                    stereo_pan=seg_stereo_pan,
                )
            )

        profile = AcousticProfile(
            times_s=times_s,
            rt60_s=rt60_smooth,
            drr_db=drr_smooth,
            wet_mix=wet_curve,
            active_mask=active_mask,
            change_points_s=change_points,
            duration_s=duration_s,
        )
        if progress_callback:
            progress_callback(
                100,
                f"Acoustic tracking complete: {len(plans)} segment(s) "
                f"({len(change_points)} shift(s)).",
            )
        return profile, plans

    # --- Fallback Path: Continuous tonal/synthetic audio -> batched Speech2RIR window scan ---
    win_samples = max(1, int(round(s2r_win_s * sr)))
    fb_starts = _build_window_starts(duration_s, s2r_win_s, params.window_hop_s, max_windows)
    fb_times = (fb_starts + 0.5 * s2r_win_s).astype(np.float32)

    window_slices: list[np.ndarray] = []
    window_rms = np.empty(fb_starts.size, dtype=np.float32)
    for idx, s_sec in enumerate(fb_starts):
        s_idx = max(0, min(total_samples - 1, int(round(s_sec * sr))))
        e_idx = min(total_samples, s_idx + win_samples)
        sl = mono[s_idx:e_idx]
        window_slices.append(sl)
        window_rms[idx] = float(np.sqrt(np.mean(sl**2))) if sl.size > 0 else 0.0

    fb_peak = float(np.max(window_rms)) if window_rms.size > 0 else 0.0
    fb_floor = max(1e-4, fb_peak * float(10.0 ** (-38.0 / 20.0)))
    fb_active = window_rms >= fb_floor
    if not np.any(fb_active):
        fb_active[int(np.argmax(window_rms))] = True

    active_indices = np.flatnonzero(fb_active)
    active_slices = [window_slices[int(i)] for i in active_indices]

    if progress_callback:
        progress_callback(
            12,
            f"Acoustic scan (Speech2RIR fallback): {len(active_slices)} active windows...",
        )

    batch_results = s2r_runner.estimate_rir_batch(
        active_slices,
        sr,
        progress_callback=lambda pct, msg: (
            progress_callback(15 + int(pct * 0.72), msg) if progress_callback else None
        ),
        cancel_event=cancel_event,
        use_active_window=False,
    )

    fb_raw_rt60 = np.full(fb_starts.size, np.nan, dtype=np.float32)
    fb_raw_drr = np.full(fb_starts.size, np.nan, dtype=np.float32)
    win_results: dict[int, EstimatedRirResult] = {}

    for win_idx, res in zip(active_indices, batch_results, strict=True):
        wi = int(win_idx)
        win_results[wi] = res
        if res.estimated_rt60 is not None:
            fb_raw_rt60[wi] = float(res.estimated_rt60)
        if res.estimated_drr_db is not None:
            fb_raw_drr[wi] = float(res.estimated_drr_db)

    fb_rt60_smooth = median_smooth_curve(fb_raw_rt60, fb_active, kernel=3)
    fb_drr_smooth = median_smooth_curve(fb_raw_drr, fb_active, kernel=3)

    fb_wet = np.empty(fb_starts.size, dtype=np.float32)
    for i in range(fb_starts.size):
        if params.auto_adapt_wet_mix:
            r_v = float(fb_rt60_smooth[i]) if np.isfinite(fb_rt60_smooth[i]) else None
            d_v = float(fb_drr_smooth[i]) if np.isfinite(fb_drr_smooth[i]) else None
            fb_wet[i] = drr_to_wet_mix(d_v, r_v, base_wet=base_wet_mix)
        else:
            fb_wet[i] = float(base_wet_mix)

    fb_cuts = detect_acoustic_change_points(
        fb_times,
        fb_rt60_smooth,
        fb_drr_smooth,
        fb_active,
        duration_s,
        rt60_threshold_s=params.rt60_change_threshold_s,
        drr_threshold_db=params.drr_change_threshold_db,
        min_segment_s=params.min_segment_s,
        hard_cuts_s=hard_cuts_s,
    )

    fb_bounds = [0.0, *fb_cuts, duration_s]
    fb_plans: list[AcousticSegmentPlan] = []
    all_active_list = [int(i) for i in active_indices]

    for seg_start, seg_end in zip(fb_bounds[:-1], fb_bounds[1:], strict=True):
        if seg_end - seg_start < 0.05:
            continue
        seg_win_indices = [
            i for i in all_active_list if seg_start <= float(fb_times[i]) <= seg_end
        ]
        if not seg_win_indices:
            mid_t = 0.5 * (seg_start + seg_end)
            nearest = min(all_active_list, key=lambda idx: abs(float(fb_times[idx]) - mid_t))
            seg_win_indices = [nearest]

        medoid_res, med_rt60, med_drr = select_medoid_rir(seg_win_indices, win_results)
        wet = (
            drr_to_wet_mix(med_drr, med_rt60, base_wet=base_wet_mix)
            if params.auto_adapt_wet_mix
            else float(base_wet_mix)
        )
        fb_plans.append(
            AcousticSegmentPlan(
                start_s=float(seg_start),
                end_s=float(seg_end),
                rir_waveform=medoid_res.rir_waveform,
                sample_rate=medoid_res.sample_rate,
                median_rt60=med_rt60,
                median_drr_db=med_drr,
                recommended_wet_mix=wet,
            )
        )

    fb_profile = AcousticProfile(
        times_s=fb_times,
        rt60_s=fb_rt60_smooth,
        drr_db=fb_drr_smooth,
        wet_mix=fb_wet,
        active_mask=fb_active,
        change_points_s=fb_cuts,
        duration_s=duration_s,
    )
    if progress_callback:
        progress_callback(
            100,
            f"Acoustic tracking complete: {len(fb_plans)} segment(s) ({len(fb_cuts)} shift(s)).",
        )
    return fb_profile, fb_plans
