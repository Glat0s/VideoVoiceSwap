"""Room impulse response simulation, convolution, and Pedalboard effects chain."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import scipy.signal as scipy_signal
from pedalboard import (
    Compressor,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    Pedalboard,
    Plugin,
)
from scipy.ndimage import maximum_filter1d

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.audio.stitching import match_length, stitch_segments_into_base
from videovoiceswap.domain.markers import RirMarker, RirMode

logger = logging.getLogger(__name__)


def simulate_shoebox_rir(
    room_dim: list[float],
    rt60_target: float,
    sr: int,
    max_order: int = 12,
) -> np.ndarray:
    """Compute a simulated mono RIR via pyroomacoustics ShoeBox using Sabine's formula."""
    if len(room_dim) != 3 or not all(d > 0 for d in room_dim):
        raise ValueError(f"Invalid room dimensions: {room_dim}")

    rt60 = max(0.01, float(rt60_target))
    sx, sy, sz = (float(room_dim[0]), float(room_dim[1]), float(room_dim[2]))
    volume = sx * sy * sz
    surface_area = 2.0 * (sx * sy + sx * sz + sy * sz)
    alpha = float(np.clip(0.161 * volume / (rt60 * surface_area), 0.01, 0.99))

    room = pra.ShoeBox([sx, sy, sz], fs=sr, materials=pra.Material(alpha), max_order=max_order)
    source_pos = [sx / 2.0, sy / 2.0, sz / 2.0]
    mic_pos = [
        min(max(source_pos[0] + 1.0, 0.1), sx - 0.1),
        min(max(source_pos[1], 0.1), sy - 0.1),
        min(max(source_pos[2], 0.1), sz - 0.1),
    ]
    room.add_source(source_pos)
    room.add_microphone_array(pra.MicrophoneArray(np.array([mic_pos]).T, fs=sr))
    room.compute_rir()

    if not room.rir or not room.rir[0] or room.rir[0][0] is None or len(room.rir[0][0]) == 0:
        raise ValueError("pyroomacoustics produced an empty RIR.")

    rir = np.asarray(room.rir[0][0], dtype=np.float32)
    peak = float(np.max(np.abs(rir)))
    if peak > 1e-7:
        rir = rir / peak
    return rir


def _to_pedalboard_layout(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert `(samples,)` or `(samples, channels)` to Pedalboard's `(channels, samples)`."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr, False
    return np.ascontiguousarray(arr.T), True


def _from_pedalboard_layout(audio: np.ndarray, was_2d: bool) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if was_2d and arr.ndim == 2:
        return np.ascontiguousarray(arr.T)
    return arr


def _decorrelate_stereo_ir(
    reverb_ir: np.ndarray,
    sr: int,
    stereo_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a spectrally identical, decorrelated stereo L/R pair for late diffuse reverb.

    Early reflections (<= 25 ms) remain coherent across L and R so stereo voice localization
    stays focused; the late diffuse tail (> 25 ms) is orthogonalized via deterministic FFT
    random-phase rotation (preserving exact power spectrum & Schroeder RT60) and blended with
    inter-channel correlation ``rho = (1 - w^2) / (1 + w^2)``.
    """
    w = float(np.clip(stereo_width, 0.0, 1.0))
    if w <= 0.01 or reverb_ir.size < max(64, int(round(0.04 * sr))):
        return reverb_ir, reverb_ir

    early_end = min(reverb_ir.size - 16, max(16, int(round(0.025 * sr))))
    late = reverb_ir[early_end:].astype(np.float64)
    if late.size < 32:
        return reverb_ir, reverb_ir

    # Measure smooth local RMS envelope of late tail so phase-rotated side tail keeps identical decay
    env_win = max(16, int(round(0.020 * sr)))
    kern = np.ones(env_win, dtype=np.float64) / float(env_win)
    late_env = np.sqrt(np.maximum(np.convolve(late * late, kern, mode="same"), 1e-12))

    # Deterministic all-pass phase-rotated side tail with identical magnitude spectrum & decay envelope
    rng = np.random.default_rng(202509)
    n_fft = 1 << int(np.ceil(np.log2(late.size)))
    spec = np.fft.rfft(late, n=n_fft)
    # Randomize phase smoothly above 250 Hz while keeping DC/Nyquist real
    phases = rng.uniform(-np.pi, np.pi, size=spec.size)
    phases[0] = 0.0
    phases[-1] = 0.0
    low_bins = max(1, int(round(250.0 * n_fft / max(1, sr))))
    phases[:low_bins] *= np.linspace(0.0, 1.0, low_bins)
    side_raw = np.fft.irfft(np.abs(spec) * np.exp(1j * phases), n=n_fft)[: late.size]

    # Match temporal decay envelope of side_raw to late_env
    side_env = np.sqrt(np.maximum(np.convolve(side_raw * side_raw, kern, mode="same"), 1e-12))
    side_late = side_raw * (late_env / np.maximum(side_env, 1e-9))

    # Smooth 8 ms transition at early/late boundary so stereo bloom opens seamlessly
    xf = min(late.size, max(8, int(round(0.008 * sr))))
    side_late[:xf] *= np.sin(np.linspace(0.0, np.pi / 2.0, xf)) ** 2

    # Mid-Side stereo matrix: exact power preservation & controlled coherence rho = (1-w^2)/(1+w^2)
    norm = float(1.0 / np.sqrt(1.0 + w * w))
    ir_l = reverb_ir.astype(np.float64, copy=True)
    ir_r = reverb_ir.astype(np.float64, copy=True)
    ir_l[early_end:] = (late + w * side_late) * norm
    ir_r[early_end:] = (late - w * side_late) * norm

    # Re-normalize each channel to unit L2 norm
    nl = float(np.linalg.norm(ir_l))
    nr = float(np.linalg.norm(ir_r))
    if nl > 1e-7:
        ir_l /= nl
    if nr > 1e-7:
        ir_r /= nr
    return ir_l.astype(np.float32, copy=False), ir_r.astype(np.float32, copy=False)


def promote_mono_to_stereo(audio: np.ndarray, *, pan_balance: float = 0.0) -> np.ndarray:
    """Promote 1D mono vocals to 2-channel stereo using a constant-power pan law."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr
    mono = arr.squeeze()
    p = float(np.clip(pan_balance, -0.85, 0.85))
    theta = 0.25 * np.pi * (1.0 + p)
    # Scale by sqrt(2) so center pan (p=0) produces unity [1.0, 1.0] per channel
    g_l = float(np.sqrt(2.0) * np.cos(theta))
    g_r = float(np.sqrt(2.0) * np.sin(theta))
    return np.stack([mono * g_l, mono * g_r], axis=1).astype(np.float32, copy=False)


def convolve_with_rir(
    audio: np.ndarray,
    sr: int,
    rir_waveform: np.ndarray,
    rir_sr: int,
    wet_mix: float = 0.25,
    *,
    stereo_width: float = 0.70,
    stereo_pan: float = 0.0,
    force_stereo: bool = False,
) -> np.ndarray:
    """Apply natural unity-loudness parallel aux-send RIR convolution in memory.

    Separates the early reflections + diffuse tail (>2.5 ms) from the direct spike,
    L2-normalizes the reverberant IR so loudness is invariant to sample rate and IR length,
    convolves via fast overlap-add FFT (``scipy.signal.oaconvolve``), applies decorrelated
    stereo late tails (>25 ms) for stereo tracks, and blends in constant-energy parallel
    aux-send mode ``(dry + wet * reverb) / sqrt(1 + wet^2)``.
    """
    dry = np.asarray(audio, dtype=np.float32)
    if dry.size == 0:
        return dry

    if force_stereo and dry.ndim == 1:
        dry = promote_mono_to_stereo(dry, pan_balance=stereo_pan)

    wet = float(np.clip(wet_mix, 0.0, 1.0))
    if wet <= 0.0 or sr <= 0:
        return dry.copy()

    rir = np.asarray(rir_waveform, dtype=np.float32).squeeze()
    if rir.ndim > 1:
        rir = np.mean(rir, axis=1, dtype=np.float32)
    if rir.size == 0 or not np.all(np.isfinite(rir)):
        return dry.copy()
    if rir_sr != sr and rir_sr > 0:
        rir = resample_audio(rir, rir_sr, sr)

    # Align direct-sound peak to sample 0
    peak_idx = int(np.argmax(np.abs(rir)))
    if peak_idx > 0:
        rir = rir[peak_idx:]

    # Strip the direct spike (0..2.5 ms) so the parallel aux send carries ONLY room
    # reflections + tail (zero comb-filtering or phase cancellation with dry voice).
    dir_samples = min(rir.size, max(1, int(round(0.0025 * sr))))
    if rir.size <= dir_samples + 4:
        return dry.copy()

    reverb_ir = rir.astype(np.float32, copy=True)
    reverb_ir[:dir_samples] = 0.0
    ramp_len = min(reverb_ir.size - dir_samples, max(4, int(round(0.0015 * sr))))
    if ramp_len > 0:
        reverb_ir[dir_samples : dir_samples + ramp_len] *= (
            np.sin(np.linspace(0.0, np.pi / 2.0, ramp_len, dtype=np.float32)) ** 2
        )

    rev_norm = float(np.linalg.norm(reverb_ir))
    if rev_norm <= 1e-7:
        return dry.copy()
    reverb_ir /= rev_norm

    n_samples = dry.shape[0]
    if dry.ndim == 1:
        wet_tail = scipy_signal.oaconvolve(dry, reverb_ir, mode="full")[:n_samples].astype(
            np.float32, copy=False
        )
    elif dry.shape[1] == 2 and stereo_width > 0.01:
        # True decorrelated stereo diffuse room reverb (Schwarz/Kellermann width preservation)
        ir_l, ir_r = _decorrelate_stereo_ir(reverb_ir, sr, stereo_width)
        wet_tail = np.empty_like(dry, dtype=np.float32)
        wet_tail[:, 0] = scipy_signal.oaconvolve(dry[:, 0], ir_l, mode="full")[:n_samples].astype(
            np.float32, copy=False
        )
        wet_tail[:, 1] = scipy_signal.oaconvolve(dry[:, 1], ir_r, mode="full")[:n_samples].astype(
            np.float32, copy=False
        )
    else:
        wet_tail = np.empty_like(dry, dtype=np.float32)
        for ch in range(dry.shape[1]):
            wet_tail[:, ch] = scipy_signal.oaconvolve(dry[:, ch], reverb_ir, mode="full")[
                :n_samples
            ].astype(np.float32, copy=False)

    # Gently align wet tail RMS to dry RMS so tonal RIR resonances stay predictable
    dry_rms = float(np.sqrt(np.mean(dry * dry)))
    wet_rms = float(np.sqrt(np.mean(wet_tail * wet_tail)))
    if dry_rms > 1e-5 and wet_rms > 1e-5:
        wet_tail = wet_tail * float(np.clip(dry_rms / wet_rms, 0.4, 2.0))

    # Constant-energy parallel aux-send mix preserves unity vocal loudness (0 dB shift)
    norm_factor = float(1.0 / np.sqrt(1.0 + wet * wet))
    mixed = (dry + wet * wet_tail) * norm_factor
    return mixed.astype(np.float32, copy=False)


def match_rms_loudness(
    processed: np.ndarray,
    reference: np.ndarray,
    *,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Match RMS loudness of `processed` to `reference` for seamless dialogue transitions."""
    proc = np.asarray(processed, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if proc.size == 0 or ref.size == 0:
        return proc

    # Measure active RMS (ignore pure silence frames below -50 dBFS)
    ref_active = ref[np.abs(ref) > 3e-3]
    proc_active = proc[np.abs(proc) > 3e-3]
    if ref_active.size < 64 or proc_active.size < 64:
        return proc

    ref_rms = float(np.sqrt(np.mean(ref_active**2)))
    proc_rms = float(np.sqrt(np.mean(proc_active**2)))
    if proc_rms < 1e-6 or ref_rms < 1e-6:
        return proc

    max_ratio = float(10.0 ** (max_gain_db / 20.0))
    ratio = float(np.clip(ref_rms / proc_rms, 1.0 / max_ratio, max_ratio))
    scaled = proc * ratio
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = scaled * (0.98 / peak)
    return scaled.astype(np.float32, copy=False)


def apply_master_limiter(
    audio: np.ndarray,
    sr: int,
    *,
    ceiling_db: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 60.0,
) -> np.ndarray:
    """Apply a transparent, linked-stereo lookahead peak limiter with zero makeup gain.

    Unlike JUCE/Pedalboard's ``Limiter`` (which applies automatic non-linear gain boost and
    independent L/R scaling even on quiet audio below threshold), this limiter is bit-exact
    transparent whenever the signal stays below ``ceiling_db`` and smoothly attenuates only
    overshoots with linked L/R gain reduction so stereo imaging and loudness stay untouched.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or sr <= 0:
        return arr.astype(np.float32, copy=False)

    ceiling = float(10.0 ** (float(ceiling_db) / 20.0))
    peak = float(np.max(np.abs(arr)))
    if peak <= ceiling or not np.isfinite(peak):
        return arr.copy()

    # Linked stereo peak envelope so L and R receive identical gain reduction
    abs_env = np.max(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)

    # Hold peak across lookahead window so gain reaches target smoothly before the transient
    la_samples = max(1, int(round((lookahead_ms / 1000.0) * sr)))
    held_env = maximum_filter1d(abs_env, size=la_samples, mode="nearest")
    raw_gain = np.minimum(1.0, ceiling / np.maximum(held_env, 1e-9)).astype(np.float32)

    # Smooth release + fast attack via short triangular/Hann lookahead FIR smoothing
    # followed by exact ceiling clamp so peaks never exceed ceiling_db.
    rel_samples = max(la_samples, int(round((release_ms / 1000.0) * sr)))
    # Release smoothing: min-filter over lookahead then smooth release via 1-pole IIR on gain
    # Compute smooth release envelope in chunks using vectorized maximum_filter1d + moving average
    smooth_win = max(3, min(la_samples, arr.shape[0]))
    if smooth_win % 2 == 0:
        smooth_win += 1
    # Ensure gain dips cleanly for the entire transient (minimum over lookahead)
    gain_dip = -maximum_filter1d(-raw_gain, size=smooth_win, mode="nearest")
    # Exponential release recovery (smoothly returns toward 1.0 over release_ms without pumping)
    alpha_rel = float(np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr)))
    if rel_samples > smooth_win and np.any(gain_dip < 0.9999):
        # Fast causal 1-pole release envelope on (1 - gain_dip) using scipy.signal.lfilter
        att = (1.0 - gain_dip).astype(np.float64)
        # Apply causal exponential decay floor via lfilter + take elementwise max with raw att
        # Peak-hold decay: scale lfilter impulse peak (1 - alpha_rel) so unity impulse decays from 1
        rel_env = scipy_signal.lfilter([1.0 - alpha_rel], [1.0, -alpha_rel], att)
        # Scale by short boost factor capped cleanly to preserve attenuation depth across release
        smooth_att = np.maximum(att, np.minimum(1.0, rel_env * 2.0))
        gain = np.clip(1.0 - smooth_att, 0.0, 1.0).astype(np.float32)
    else:
        gain = gain_dip.astype(np.float32)

    # Smooth tiny attack steps across lookahead window, then guarantee hard ceiling safety
    kern = np.hanning(smooth_win + 2)[1:-1].astype(np.float32)
    kern /= float(np.sum(kern))
    gain = scipy_signal.oaconvolve(gain, kern, mode="same").astype(np.float32)
    gain = np.minimum(gain, raw_gain)

    limited = arr * gain[:, np.newaxis] if arr.ndim == 2 else arr * gain
    return limited.astype(np.float32, copy=False)


def apply_segment_effects(
    audio: np.ndarray,
    sr: int,
    marker: RirMarker,
    *,
    sim_max_order: int = 8,
) -> np.ndarray:
    """Apply all configured effects (pre-EQ/comp, RIR per explicit mode, volume/gain)."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    fx = marker.effects
    processed = np.asarray(audio, dtype=np.float32)

    # 1. Pre-RIR tone & dynamics chain
    pre_chain: list[Plugin] = []
    if fx.highpass_enabled and fx.highpass_hz > 0:
        pre_chain.append(HighpassFilter(cutoff_frequency_hz=float(fx.highpass_hz)))
    if abs(fx.low_shelf_db) > 1e-3:
        pre_chain.append(LowShelfFilter(cutoff_frequency_hz=200.0, gain_db=float(fx.low_shelf_db)))
    if abs(fx.high_shelf_db) > 1e-3:
        pre_chain.append(
            HighShelfFilter(cutoff_frequency_hz=4000.0, gain_db=float(fx.high_shelf_db))
        )
    if fx.compressor_enabled:
        pre_chain.append(
            Compressor(
                threshold_db=float(fx.compressor_threshold_db),
                ratio=max(1.0, float(fx.compressor_ratio)),
            )
        )

    if pre_chain:
        pb_in, was_2d = _to_pedalboard_layout(processed)
        processed = _from_pedalboard_layout(Pedalboard(pre_chain)(pb_in, sample_rate=sr), was_2d)

    # 2. Acoustic RIR strictly following explicit marker.mode
    if processed.ndim == 2 and processed.shape[1] == 2 and abs(fx.stereo_pan) > 0.02:
        p = float(np.clip(fx.stereo_pan, -0.65, 0.65))
        theta = 0.25 * np.pi * (1.0 + p)
        processed = np.stack(
            [
                processed[:, 0] * float(np.sqrt(2.0) * np.cos(theta)),
                processed[:, 1] * float(np.sqrt(2.0) * np.sin(theta)),
            ],
            axis=1,
        ).astype(np.float32, copy=False)

    if marker.mode == RirMode.SPEECH2RIR and marker.s2r_rir_path:
        rir_path = Path(marker.s2r_rir_path)
        if rir_path.exists():
            try:
                rir_wf, rir_sr = load_audio(rir_path, mono=True)
                processed = convolve_with_rir(
                    processed,
                    sr,
                    rir_wf,
                    rir_sr,
                    wet_mix=fx.rir_wet_mix,
                    stereo_width=fx.stereo_width,
                )
            except Exception as exc:
                logger.warning("Failed to apply Speech2RIR %s: %s", rir_path, exc)
        else:
            logger.warning("Speech2RIR file not found: %s", rir_path)
    elif marker.mode == RirMode.SIMULATED:
        try:
            rir_wf = simulate_shoebox_rir(
                marker.simulated_rir.room_dim,
                marker.simulated_rir.rt60,
                sr,
                max_order=sim_max_order,
            )
            processed = convolve_with_rir(
                processed,
                sr,
                rir_wf,
                sr,
                wet_mix=fx.rir_wet_mix,
                stereo_width=fx.stereo_width,
            )
        except Exception as exc:
            logger.warning("Simulated RIR generation failed: %s", exc)
    # RirMode.DRY applies no convolution

    # 3. Post-RIR Volume & Gain stage
    total_gain_db = float(fx.volume_db) + (float(fx.gain_db) if fx.gain_enabled else 0.0)
    if abs(total_gain_db) > 1e-3:
        pb_in, was_2d = _to_pedalboard_layout(processed)
        processed = _from_pedalboard_layout(
            Pedalboard([Gain(gain_db=total_gain_db)])(pb_in, sample_rate=sr),
            was_2d,
        )

    return processed.astype(np.float32, copy=False)


def render_adaptive_rir_track(
    base_audio: np.ndarray,
    sr: int,
    markers: Sequence[RirMarker],
    *,
    smooth_morphing: bool = True,
    morph_crossfade_ms: float = 400.0,
    sim_max_order: int = 12,
    max_workers: int = 4,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Render all RIR/effect markers onto ``base_audio`` with optional smooth reverb morphing.

    When ``smooth_morphing=True``, each segment is convolved with up to 1.5s of preceding
    audio context so the reverb tail and dynamics are fully warmed up at the entry boundary,
    extended across half the morph crossfade window at both edges, and blended via equal-sum
    cosine-squared overlap-add so speakers walking between acoustic positions transition
    seamlessly without clicks or abrupt reverb tail cuts.
    """
    base = np.asarray(base_audio, dtype=np.float32)
    total_samples = base.shape[0]
    if total_samples == 0 or not markers or sr <= 0:
        return base.copy()

    sorted_markers = sorted(markers, key=lambda m: (m.start_s, m.end_s))
    valid_specs: list[tuple[RirMarker, int, int]] = []
    for m in sorted_markers:
        s_idx = max(0, min(total_samples, int(round(m.start_s * sr))))
        e_idx = max(s_idx, min(total_samples, int(round(m.end_s * sr))))
        if e_idx > s_idx:
            valid_specs.append((m, s_idx, e_idx))

    if not valid_specs:
        return base.copy()

    workers = max(1, min(max_workers, len(valid_specs)))

    if not smooth_morphing:

        def _proc_plain(spec: tuple[RirMarker, int, int]) -> tuple[float, float, np.ndarray]:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("RIR rendering cancelled by user.")
            m, s_idx, e_idx = spec
            out = apply_segment_effects(base[s_idx:e_idx], sr, m, sim_max_order=sim_max_order)
            return (s_idx / float(sr), e_idx / float(sr), out)

        replacements: list[tuple[float, float, np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, res in enumerate(pool.map(_proc_plain, valid_specs), start=1):
                replacements.append(res)
                if progress_callback:
                    progress_callback(
                        int(100 * idx / len(valid_specs)),
                        f"Rendered segment {idx}/{len(valid_specs)}...",
                    )
        return stitch_segments_into_base(base, sr, replacements, crossfade_ms=15.0)

    # Smooth continuous reverb morphing with causal pre-context + cosine-squared overlap-add
    fade_samples = max(2, int(round((max(20.0, morph_crossfade_ms) / 1000.0) * sr)))
    half_fade = fade_samples // 2
    context_samples = max(int(round(1.5 * sr)), fade_samples * 2)

    def _proc_morphed(
        spec: tuple[RirMarker, int, int],
    ) -> tuple[int, int, int, int, np.ndarray]:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("RIR rendering cancelled by user.")
        m, s_idx, e_idx = spec
        seg_len = e_idx - s_idx
        in_half = 0 if s_idx == 0 else min(half_fade, seg_len // 2, s_idx)
        out_half = (
            0 if e_idx == total_samples else min(half_fade, seg_len // 2, total_samples - e_idx)
        )
        ext_start = s_idx - in_half
        ext_end = e_idx + out_half
        ctx_start = max(0, ext_start - context_samples)

        ctx_out = apply_segment_effects(
            base[ctx_start:ext_end],
            sr,
            m,
            sim_max_order=sim_max_order,
        )
        offset = ext_start - ctx_start
        seg_out = match_length(ctx_out[offset:], ext_end - ext_start)
        return ext_start, ext_end, in_half, out_half, seg_out

    accum = np.zeros_like(base, dtype=np.float32)
    weight = np.zeros(total_samples, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (ext_start, ext_end, in_half, out_half, seg_out) in enumerate(
            pool.map(_proc_morphed, valid_specs), start=1
        ):
            win_len = ext_end - ext_start
            w = np.ones(win_len, dtype=np.float32)
            if in_half > 0:
                n_in = 2 * in_half
                t_in = np.linspace(0.0, np.pi / 2.0, n_in, dtype=np.float32)
                w[:n_in] = np.sin(t_in) ** 2
            if out_half > 0:
                n_out = 2 * out_half
                t_out = np.linspace(0.0, np.pi / 2.0, n_out, dtype=np.float32)
                w[win_len - n_out :] = np.cos(t_out) ** 2

            if accum.ndim == 2:
                accum[ext_start:ext_end] += seg_out * w[:, np.newaxis]
            else:
                accum[ext_start:ext_end] += seg_out * w
            weight[ext_start:ext_end] += w

            if progress_callback:
                progress_callback(
                    int(100 * idx / len(valid_specs)),
                    f"Morphed segment {idx}/{len(valid_specs)}...",
                )

    # Combine accumulated morphed audio with dry base audio where weight < 1,
    # and unity-normalize any overlapping user-edited marker regions where weight > 1.
    out = np.empty_like(base, dtype=np.float32)
    over_mask = weight > 1.0
    under_mask = ~over_mask

    if accum.ndim == 2:
        if np.any(under_mask):
            w_u = (1.0 - weight[under_mask])[:, np.newaxis]
            out[under_mask] = accum[under_mask] + base[under_mask] * w_u
        if np.any(over_mask):
            out[over_mask] = accum[over_mask] / weight[over_mask, np.newaxis]
    else:
        if np.any(under_mask):
            out[under_mask] = accum[under_mask] + base[under_mask] * (1.0 - weight[under_mask])
        if np.any(over_mask):
            out[over_mask] = accum[over_mask] / weight[over_mask]

    return out
