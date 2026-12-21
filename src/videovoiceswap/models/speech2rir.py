"""Optimized Speech2RIR inference: stripped architecture, 2s windowing, batched BF16/FP16."""

from __future__ import annotations

import contextlib
import inspect
import logging
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as scipy_signal
import torch
import torch.nn as nn
import torchaudio
import yaml

from videovoiceswap.config import AppConfig
from videovoiceswap.models.acceleration import (
    InferenceBackend,
    OnnxSessionWrapper,
    configure_torch_acceleration,
    get_autocast_dtype,
    maybe_compile_module,
)
from videovoiceswap.models.manager import LogCallback, ProgressCallback, get_best_device
from videovoiceswap.models.rt60 import (
    measure_drr_db_from_rir,
    measure_rt60_from_rir,
    select_active_speech_window,
)

logger = logging.getLogger(__name__)

try:
    import gdown as _gdown

    gdown: Any = _gdown
    GDOWN_AVAILABLE = True
except ImportError:
    gdown = None
    GDOWN_AVAILABLE = False


def _ensure_repo_on_sys_path(app_root: Path) -> None:
    root_str = str(app_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


class Speech2RIRInference(nn.Module):
    """Stripped inference-only Speech2RIR model.

    Original `models.autoencoder.AudioDec.Generator` instantiated an unused pretrained
    `torchvision.models.resnet18(pretrained=True)`, `projector_rir`, `quantizer_rir`
    (64x8192 codebook), and unused encoder blocks. This module keeps strictly the two
    blocks actually invoked during `forward()`: `encode_RIR` and `decoder_rir`.
    """

    def __init__(self, generator_params: dict[str, Any], app_root: Path) -> None:
        super().__init__()
        _ensure_repo_on_sys_path(app_root)
        from models.autoencoder.modules.decoder_rir import Decoder_RIR

        input_channels = int(generator_params.get("input_channels", 1))
        encode_channels = int(generator_params.get("encode_channels", 16))
        decode_channels = int(generator_params.get("decode_channels", 16))
        output_channels_rir = int(generator_params.get("output_channels_rir", 1))
        rir_dec_ratios = tuple(generator_params.get("rir_dec_ratios", (128, 64, 32, 16, 8, 4)))
        rir_dec_strides = tuple(generator_params.get("rir_dec_strides", (5, 5, 5, 3, 2, 2)))
        bias = bool(generator_params.get("bias", True))
        mode = str(generator_params.get("mode", "causal"))

        # Exact match to models/autoencoder/modules/encoder.py::Encoder.encode_RIR
        self.encode_RIR = nn.Sequential(
            nn.Conv1d(input_channels, 24 * encode_channels, 20001, 500, 10000, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(24 * encode_channels, 32 * encode_channels, 41, 2, 20, bias=False),
            nn.BatchNorm1d(32 * encode_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder_rir = Decoder_RIR(
            code_dim=32 * encode_channels,
            output_channels=output_channels_rir,
            decode_channels=decode_channels,
            channel_ratios=rir_dec_ratios,
            strides=rir_dec_strides,
            kernel_size=7,
            bias=bias,
            mode=mode,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x_rir = self.encode_RIR(x)
        return self.decoder_rir(x_rir)

    def load_from_full_checkpoint(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load matching `encoder.encode_RIR.*` and `decoder_rir.*` keys from a full checkpoint."""
        mapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("encoder.encode_RIR."):
                mapped[k.removeprefix("encoder.")] = v
            elif k.startswith("decoder_rir."):
                mapped[k] = v

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        if missing:
            raise RuntimeError(f"Speech2RIR checkpoint missing required inference keys: {missing}")
        if unexpected:
            logger.debug("Ignored %d unused keys from Speech2RIR checkpoint.", len(unexpected))


def postprocess_rir(
    raw_rir: np.ndarray,
    sr: int,
    *,
    max_rir_len_s: float = 2.0,
    tail_atten_start_s: float = 0.08,
    tail_decay_rate: float = 15.0,
    adaptive_tail: bool = True,
) -> np.ndarray:
    """Validate, peak-align, trim, adaptively gate tail noise, and peak-normalize an RIR.

    When `adaptive_tail=True` (default), measures the raw Schroeder RT60 after aligning
    the direct peak and only attenuates the neural noise floor past `0.9 * RT60`
    (clamped to `[0.12s, 0.75 * max_rir_len_s]`), preserving true room tails and DRR.
    """
    arr = np.asarray(raw_rir, dtype=np.float32).squeeze()
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.array([1.0], dtype=np.float32)

    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-7:
        return np.array([1.0], dtype=np.float32)

    # Align direct-sound peak to sample 0 first so pre-delay does not distort tail gating
    peak_idx = int(np.argmax(np.abs(arr)))
    arr = arr[peak_idx:].copy() if peak_idx > 0 else arr.copy()
    arr /= peak

    max_samples = max(1, int(max_rir_len_s * sr))
    if arr.size > max_samples:
        arr = arr[:max_samples]

    if adaptive_tail:
        raw_rt60 = measure_rt60_from_rir(arr, sr)
        if raw_rt60 is not None:
            gate_start_s = float(np.clip(raw_rt60 * 0.9, 0.12, max_rir_len_s * 0.75))
        else:
            gate_start_s = max(0.12, min(tail_atten_start_s, max_rir_len_s * 0.75))
        meaningful_samples = int(round(gate_start_s * sr))
        decay_rate = 6.0
    else:
        meaningful_samples = int(round(tail_atten_start_s * sr))
        decay_rate = tail_decay_rate

    if arr.size > meaningful_samples:
        decay = np.exp(
            -np.linspace(0.0, decay_rate, arr.size - meaningful_samples, dtype=np.float32)
        )
        arr[meaningful_samples:] *= decay

    final_peak = float(np.max(np.abs(arr)))
    if arr.size == 0 or final_peak <= 1e-7:
        return np.array([1.0], dtype=np.float32)
    return (arr / final_peak).astype(np.float32, copy=False)


def calibrate_rir_to_target_rt60(
    rir: np.ndarray,
    sr: int,
    target_rt60: float,
    *,
    target_drr_db: float | None = None,
    subband_rt60: tuple[float | None, float | None, float | None] | None = None,
    max_rir_len_s: float = 2.0,
) -> np.ndarray:
    """Shape a predicted Speech2RIR tail to match measured physical RT60 (and optional 3-band T60(f)).

    Improvements over naive neural RIR playback:
    1. Keeps the direct impulse sharp (0..2.5 ms) and tames noisy neural early reflections
       (2.5..25 ms) so the room never sounds hollow or comb-filtered.
    2. Extends short neural RIRs via decorrelated, spectrally-matched diffuse noise
       instead of repeating tail slices (eliminating periodic slapback/flutter echo).
    3. Applies exact Sabine exponential decay matching ``target_rt60`` — using measured
       3-band (Low / Mid / High) decay times from EUSIPCO 2018 subband analysis when
       available, or progressive high-frequency air/wall damping as fallback.
    """
    arr = np.asarray(rir, dtype=np.float32).squeeze()
    if arr.ndim != 1 or arr.size < max(16, int(0.02 * sr)) or not np.all(np.isfinite(arr)):
        return np.array([1.0], dtype=np.float32)

    rt60 = float(np.clip(target_rt60, 0.08, 2.5))
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-7:
        return np.array([1.0], dtype=np.float32)

    # Align direct peak at sample 0
    peak_idx = int(np.argmax(np.abs(arr)))
    arr = (arr[peak_idx:] / peak).astype(np.float32, copy=True)

    direct_end = min(arr.size - 1, max(4, int(round(0.0025 * sr))))
    early_end = min(arr.size - 1, max(direct_end + 8, int(round(0.025 * sr))))

    # Target RIR duration (~1.35 * RT60 captures > -80 dB decay cleanly)
    target_len = max(
        int(0.25 * sr),
        min(int(max_rir_len_s * sr), int(round(rt60 * 1.35 * sr))),
    )
    if arr.size < target_len:
        # Synthesize a decorrelated, spectrally-matched diffuse late tail (zero slapback!)
        rng = np.random.default_rng(1337)
        src_tail = arr[early_end:].astype(np.float64)
        ext_len = target_len - arr.size
        xfade = min(arr.size - early_end, max(16, int(round(0.015 * sr))))
        synth_len = ext_len + xfade
        white = rng.standard_normal(synth_len)

        if src_tail.size >= 64:
            # Match smoothed magnitude spectrum of Speech2RIR's natural room tail
            n_fft = 256
            hop = 128
            n_frames = max(1, (src_tail.size - n_fft) // hop + 1)
            win_h = np.hanning(n_fft)
            mag_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
            for f_i in range(n_frames):
                seg = src_tail[f_i * hop : f_i * hop + n_fft]
                if seg.size < n_fft:
                    seg = np.pad(seg, (0, n_fft - seg.size))
                mag_acc += np.abs(np.fft.rfft(seg * win_h))
            mag_env = mag_acc / float(n_frames)
            mag_env /= max(1e-9, float(np.sqrt(np.mean(mag_env * mag_env))))

            # Apply spectral envelope to decorrelated white noise in frequency domain
            w_spec = np.fft.rfft(white)
            freqs_src = np.linspace(0.0, 1.0, mag_env.size)
            freqs_dst = np.linspace(0.0, 1.0, w_spec.size)
            shaped_env = np.interp(freqs_dst, freqs_src, mag_env)
            diffuse = np.fft.irfft(w_spec * shaped_env, n=synth_len)
            tail_rms = float(np.sqrt(np.mean(src_tail[-min(src_tail.size, 512) :] ** 2)))
            diff_rms = float(np.sqrt(np.mean(diffuse * diffuse)))
            if diff_rms > 1e-9 and tail_rms > 1e-9:
                diffuse *= tail_rms / diff_rms
        else:
            diffuse = white * 0.03

        out_buf = np.empty(target_len, dtype=np.float32)
        out_buf[: arr.size] = arr
        if xfade > 0:
            t_xf = np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float64)
            out_buf[arr.size - xfade : arr.size] = (
                arr[-xfade:].astype(np.float64) * (np.cos(t_xf) ** 2)
                + diffuse[:xfade] * (np.sin(t_xf) ** 2)
            ).astype(np.float32)
            out_buf[arr.size :] = diffuse[xfade:].astype(np.float32)
        else:
            out_buf[arr.size :] = diffuse[:ext_len].astype(np.float32)
        arr = out_buf
    else:
        arr = arr[:target_len].copy()

    if arr.size <= early_end + 16:
        return arr

    # 1. Tame overly dense neural early reflections (2.5..25 ms) so dry voice stays crisp
    early_slice = arr[direct_end:early_end].astype(np.float64)
    early_rms = float(np.sqrt(np.mean(early_slice * early_slice))) if early_slice.size else 0.0
    max_early_rms = 0.055 if rt60 <= 0.65 else 0.075
    if early_rms > max_early_rms:
        early_slice *= max_early_rms / early_rms
        arr[direct_end:early_end] = early_slice.astype(np.float32)
        early_rms = max_early_rms

    # 2. Compute smoothed local RMS envelope of the late tail (20 ms moving window)
    win = max(16, int(round(0.020 * sr)))
    tail = arr[early_end:].astype(np.float64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    cur_env = np.sqrt(np.maximum(np.convolve(tail * tail, kernel, mode="same"), 1e-12))

    # Anchor diffuse tail smoothly to realistic indoor levels (prevents bloated neural noise)
    raw_anchor = min(float(cur_env[0]), early_rms if early_rms > 1e-5 else float(cur_env[0]))
    anchor = float(np.clip(raw_anchor, 0.015, 0.060))
    t_tail = np.arange(tail.size, dtype=np.float64) / float(sr)
    ramp = min(tail.size, max(8, int(round(0.005 * sr))))
    alpha = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))

    # 3. Shape diffuse tail decay: measured 3-band T60(f) when available, else single-band + HF damping
    valid_sb_count = (
        sum(1 for v in subband_rt60 if v is not None and np.isfinite(v) and v > 0.02)
        if subband_rt60 is not None
        else 0
    )
    if valid_sb_count >= 2 and tail.size >= 64 and sr >= 8000:
        assert subband_rt60 is not None
        lo_raw, mid_raw, hi_raw = subband_rt60
        rt_mid = (
            float(np.clip(mid_raw, max(0.06, 0.50 * rt60), min(2.5, 1.35 * rt60)))
            if mid_raw is not None and np.isfinite(mid_raw)
            else rt60
        )
        rt_lo = (
            float(np.clip(lo_raw, max(0.06, 0.45 * rt_mid), min(2.5, 1.45 * rt_mid)))
            if lo_raw is not None and np.isfinite(lo_raw)
            else rt_mid
        )
        rt_hi = (
            float(np.clip(hi_raw, max(0.05, 0.35 * rt_mid), min(2.5, 1.25 * rt_mid)))
            if hi_raw is not None and np.isfinite(hi_raw)
            else min(rt_mid, max(0.08, 0.72 * rt_mid))
        )

        # Normalize raw tail envelope to flat unit RMS first, then apply 3-band Sabine decays
        flat_gain = np.clip(anchor / np.maximum(cur_env, 1e-6), 0.0, 2.0)
        flat_gain[:ramp] = (1.0 - alpha) + alpha * flat_gain[:ramp]
        flat_tail = tail * flat_gain

        nyq = 0.5 * float(sr)
        f1 = min(800.0, 0.22 * float(sr)) / nyq
        f2 = min(2200.0, 0.42 * float(sr)) / nyq
        sos_lo = scipy_signal.butter(3, f1, btype="lowpass", output="sos")
        sos_mi = scipy_signal.butter(3, [f1, f2], btype="bandpass", output="sos")
        sos_hi = scipy_signal.butter(3, f2, btype="highpass", output="sos")

        b_lo = scipy_signal.sosfiltfilt(sos_lo, flat_tail) * np.exp(
            -6.907755278982137 * t_tail / rt_lo
        )
        b_mi = scipy_signal.sosfiltfilt(sos_mi, flat_tail) * np.exp(
            -6.907755278982137 * t_tail / rt_mid
        )
        b_hi = scipy_signal.sosfiltfilt(sos_hi, flat_tail) * np.exp(
            -6.907755278982137 * t_tail / rt_hi
        )
        shaped_tail = b_lo + b_mi + b_hi
    else:
        # Exact Sabine/Schroeder amplitude decay: -60 dB at t = rt60 -> exp(-6.907755 * t / rt60)
        target_env = anchor * np.exp(-6.907755278982137 * t_tail / rt60)
        gain = np.clip(target_env / np.maximum(cur_env, 1e-6), 0.0, 2.0)
        gain[:ramp] = (1.0 - alpha) + alpha * gain[:ramp]
        shaped_tail = tail * gain

        # Fallback progressive high-frequency air/wall absorption damping on late tail
        if shaped_tail.size >= 48 and sr >= 4000:
            fc_hz = min(2800.0, 0.35 * float(sr))
            sos_lp = scipy_signal.butter(
                2, fc_hz / (0.5 * float(sr)), btype="lowpass", output="sos"
            )
            warm_tail = scipy_signal.sosfiltfilt(sos_lp, shaped_tail)
            t_damp = max(0.12, 0.55 * rt60)
            damp_mix = 0.85 * (1.0 - np.exp(-t_tail / t_damp))
            shaped_tail = (1.0 - damp_mix) * shaped_tail + damp_mix * warm_tail

    # Smooth 20 ms cosine fade-out at the very end to guarantee zero end-of-buffer click
    fade = min(shaped_tail.size, max(16, int(round(0.020 * sr))))
    shaped_tail[-fade:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade)) ** 2
    arr[early_end:] = shaped_tail.astype(np.float32)

    # 4. Enforce clean direct-to-reverb balance inside the RIR without altering tail RT60 slope
    e_dir = float(np.sum(arr[:direct_end].astype(np.float64) ** 2))
    e_rev = float(np.sum(arr[direct_end:].astype(np.float64) ** 2))
    if e_dir > 1e-12 and e_rev > 1e-12:
        desired_drr = (
            float(np.clip(target_drr_db, 1.0, 10.0))
            if target_drr_db is not None and np.isfinite(target_drr_db)
            else float(np.clip(7.5 - 5.0 * rt60, 1.5, 9.5))
        )
        desired_ratio = 10.0 ** (desired_drr / 10.0)
        scale_rev = float(np.clip(np.sqrt(e_dir / (e_rev * desired_ratio)), 0.25, 1.5))
        arr[direct_end:] = (arr[direct_end:].astype(np.float64) * scale_rev).astype(np.float32)

    final_peak = float(np.max(np.abs(arr)))
    return (arr / max(final_peak, 1e-7)).astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class EstimatedRirResult:
    """Estimated RIR waveform plus instant Schroeder RT60 and DRR (dB)."""

    rir_waveform: np.ndarray
    sample_rate: int
    estimated_rt60: float | None
    estimated_drr_db: float | None = None


class Speech2RIRRunner:
    """High-throughput batched Speech2RIR estimator."""

    def __init__(
        self,
        config: AppConfig,
        *,
        device: torch.device | None = None,
        window_s: float = 2.0,
        batch_size: int = 16,
    ) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.window_s = window_s
        self.batch_size = max(1, batch_size)
        self.model: nn.Module | None = None
        self._onnx: OnnxSessionWrapper | None = None
        self.target_sr: int = 16000
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

    @classmethod
    def is_available(cls, config: AppConfig) -> bool:
        try:
            _ensure_repo_on_sys_path(config.app_root)
            from models.autoencoder.modules.decoder_rir import Decoder_RIR  # noqa: F401

            return config.s2r_config_path.exists()
        except Exception:
            return False

    def load(
        self,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if self.model is not None:
            if progress_callback:
                progress_callback(100, "Speech2RIR model already loaded.")
            return

        ckpt_path = self.config.s2r_checkpoint_path
        stripped_path = ckpt_path.with_name("speech2rir_inference_v1.pt")

        if not stripped_path.exists() and not ckpt_path.exists():
            if not GDOWN_AVAILABLE or gdown is None:
                raise RuntimeError(
                    f"Speech2RIR checkpoint missing at {ckpt_path} and 'gdown' is not installed."
                )
            if log_callback:
                log_callback(f"Downloading Speech2RIR checkpoint to {ckpt_path}...", False)
            if progress_callback:
                progress_callback(5, "Downloading Speech2RIR checkpoint...")
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)

            dl_kwargs: dict[str, Any] = {
                "id": self.config.s2r_gdrive_id,
                "output": str(ckpt_path),
                "quiet": True,
                "resume": True,
            }
            dl_sig = inspect.signature(gdown.download).parameters
            if "cancel" in dl_sig and cancel_event is not None:
                dl_kwargs["cancel"] = cancel_event
            if "progress" in dl_sig and progress_callback is not None:
                last_pct = [-1]

                def _dl_prog(downloaded: int, total: int | None) -> None:
                    if total and total > 0:
                        pct = int(5 + 45 * min(1.0, downloaded / float(total)))
                        if pct != last_pct[0]:
                            last_pct[0] = pct
                            mb = downloaded / (1024.0 * 1024.0)
                            tot_mb = total / (1024.0 * 1024.0)
                            progress_callback(
                                pct, f"Downloading Speech2RIR ({mb:.0f}/{tot_mb:.0f} MB)..."
                            )

                dl_kwargs["progress"] = _dl_prog

            gdown.download(**dl_kwargs)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Speech2RIR download cancelled by user.")
            if not ckpt_path.exists():
                raise RuntimeError("Speech2RIR checkpoint download failed.")

        if progress_callback:
            progress_callback(55, "Loading Speech2RIR model weights...")

        perf = self.config.performance
        configure_torch_acceleration(perf)

        with self.config.s2r_config_path.open("r", encoding="utf-8") as fh:
            exp_cfg = yaml.safe_load(fh)

        self.target_sr = int(exp_cfg.get("sampling_rate", 16000))
        model = Speech2RIRInference(exp_cfg["generator_params"], app_root=self.config.app_root)

        if stripped_path.exists():
            try:
                stripped_state = torch.load(stripped_path, map_location="cpu", weights_only=True)
                model.load_state_dict(stripped_state, strict=True)
            except Exception as exc:
                logger.warning("Stripped Speech2RIR cache invalid (%s); reloading full ckpt.", exc)
                stripped_path.unlink(missing_ok=True)
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                gen_state = ckpt["model"]["generator"] if "model" in ckpt else ckpt
                model.load_from_full_checkpoint(gen_state)
                del ckpt, gen_state
                with contextlib.suppress(OSError):
                    torch.save(model.state_dict(), stripped_path)
        else:
            # Trusted legacy checkpoint dict containing nested state dicts (~3.4 GB);
            # extract and cache the compact ~60 MB inference-only weights for instant future loads.
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            gen_state = ckpt["model"]["generator"] if "model" in ckpt else ckpt
            model.load_from_full_checkpoint(gen_state)
            del ckpt, gen_state
            with contextlib.suppress(OSError):
                torch.save(model.state_dict(), stripped_path)
                logger.info("Cached stripped Speech2RIR inference weights at %s.", stripped_path)

        model.eval().to(self.device)

        self._onnx = None
        if perf.backend in (InferenceBackend.ONNX_CUDA, InferenceBackend.ONNX_TENSORRT):
            win_samples = int(round(self.window_s * self.target_sr))
            self._onnx = OnnxSessionWrapper.from_torch_model(
                model,
                torch.randn(1, 1, win_samples),
                self.config.onnx_cache_dir / f"speech2rir_{win_samples}.onnx",
                use_tensorrt=perf.backend == InferenceBackend.ONNX_TENSORRT,
                trt_cache_dir=self.config.tensorrt_cache_dir,
                trt_profile_shapes=(
                    f"input:1x1x{win_samples}",
                    f"input:{self.batch_size}x1x{win_samples}",
                    f"input:{max(16, self.batch_size)}x1x{win_samples}",
                ),
            )

        self.model = maybe_compile_module(model, perf, name="Speech2RIR")

        if progress_callback:
            progress_callback(100, "Speech2RIR model loaded.")
        if log_callback:
            log_callback(f"Speech2RIR inference model loaded on {self.device}.", False)

    def unload(self) -> None:
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
            self.model = None
        self._onnx = None
        self._resamplers.clear()

    def _get_resampler(self, orig_sr: int) -> torchaudio.transforms.Resample:
        if orig_sr not in self._resamplers:
            self._resamplers[orig_sr] = torchaudio.transforms.Resample(
                orig_freq=orig_sr, new_freq=self.target_sr
            ).to(self.device)
        return self._resamplers[orig_sr]

    @torch.inference_mode()
    def estimate_rir_batch(
        self,
        segments: Sequence[np.ndarray],
        input_sr: int,
        *,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        use_active_window: bool = True,
    ) -> list[EstimatedRirResult]:
        """Estimate RIRs for a batch of mono audio arrays using GPU batching + autocast."""
        if self.model is None:
            self.load()
        assert self.model is not None

        if not segments:
            return []

        target_samples = int(round(self.window_s * self.target_sr))
        resampler = self._get_resampler(input_sr) if input_sr != self.target_sr else None
        prepared: list[torch.Tensor] = []

        for seg in segments:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Speech2RIR cancelled by user.")
            if use_active_window:
                win = select_active_speech_window(seg, input_sr, target_duration_s=self.window_s)
            else:
                arr = np.asarray(seg, dtype=np.float32)
                win = np.mean(arr, axis=1, dtype=np.float32) if arr.ndim > 1 else arr
            t = torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32)).to(self.device)
            if resampler is not None and t.numel() > 0:
                t = resampler(t)
            # Pad or trim to fixed `target_samples` so segments batch cleanly
            if t.numel() < target_samples:
                t = torch.nn.functional.pad(t, (0, target_samples - t.numel()))
            else:
                t = t[:target_samples]
            prepared.append(t)

        results: list[EstimatedRirResult] = []
        perf = self.config.performance
        use_amp = self.device.type == "cuda"
        amp_dtype = get_autocast_dtype(self.device, perf)

        total = len(prepared)
        for start_idx in range(0, total, self.batch_size):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Speech2RIR cancelled by user.")
            batch_tensors = prepared[start_idx : start_idx + self.batch_size]
            batch = torch.stack(batch_tensors, dim=0).unsqueeze(1)  # (B, 1, T)

            if self._onnx is not None:
                pred_np = self._onnx.run_torch(batch)
            else:
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = self.model(batch)
                pred_np = pred.float().cpu().numpy()
            for item in pred_np:
                rir = postprocess_rir(item, self.target_sr)
                rt60 = measure_rt60_from_rir(rir, self.target_sr)
                drr_db = measure_drr_db_from_rir(rir, self.target_sr)
                results.append(
                    EstimatedRirResult(
                        rir_waveform=rir,
                        sample_rate=self.target_sr,
                        estimated_rt60=rt60,
                        estimated_drr_db=drr_db,
                    )
                )

            if progress_callback:
                done = min(total, start_idx + len(batch_tensors))
                progress_callback(int(100 * done / total), f"Speech2RIR: {done}/{total} windows")

        return results
