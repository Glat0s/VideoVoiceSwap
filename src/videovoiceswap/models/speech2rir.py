"""Optimized Speech2RIR inference: stripped architecture, 2s windowing, batched BF16/FP16."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
from videovoiceswap.models.rt60 import measure_rt60_from_rir, select_active_speech_window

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
    max_rir_len_s: float = 1.5,
    tail_atten_start_s: float = 0.08,
    tail_decay_rate: float = 15.0,
) -> np.ndarray:
    """Validate, attenuate tail noise, align direct-sound peak, trim, and peak-normalize RIR."""
    arr = np.asarray(raw_rir, dtype=np.float32).squeeze()
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.array([1.0], dtype=np.float32)

    meaningful_samples = int(tail_atten_start_s * sr)
    if arr.size > meaningful_samples:
        decay = np.exp(
            -np.linspace(0.0, tail_decay_rate, arr.size - meaningful_samples, dtype=np.float32)
        )
        arr = arr.copy()
        arr[meaningful_samples:] *= decay

    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-7:
        return np.array([1.0], dtype=np.float32)
    arr = arr / peak

    # Align direct-sound peak to sample 0
    peak_idx = int(np.argmax(np.abs(arr)))
    if peak_idx > 0:
        arr = arr[peak_idx:]

    max_samples = int(max_rir_len_s * sr)
    if arr.size > max_samples:
        arr = arr[:max_samples]

    final_peak = float(np.max(np.abs(arr)))
    if arr.size == 0 or final_peak <= 1e-7:
        return np.array([1.0], dtype=np.float32)
    return (arr / final_peak).astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class EstimatedRirResult:
    """Estimated RIR waveform plus instant Schroeder RT60."""

    rir_waveform: np.ndarray
    sample_rate: int
    estimated_rt60: float | None


class Speech2RIRRunner:
    """High-throughput batched Speech2RIR estimator."""

    def __init__(
        self,
        config: AppConfig,
        *,
        device: torch.device | None = None,
        window_s: float = 2.0,
        batch_size: int = 8,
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
    ) -> None:
        if self.model is not None:
            if progress_callback:
                progress_callback(100, "Speech2RIR model already loaded.")
            return

        ckpt_path = self.config.s2r_checkpoint_path
        if not ckpt_path.exists():
            if not GDOWN_AVAILABLE or gdown is None:
                raise RuntimeError(
                    f"Speech2RIR checkpoint missing at {ckpt_path} and 'gdown' is not installed."
                )
            if log_callback:
                log_callback(f"Downloading Speech2RIR checkpoint to {ckpt_path}...", False)
            if progress_callback:
                progress_callback(15, "Downloading Speech2RIR checkpoint...")
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(id=self.config.s2r_gdrive_id, output=str(ckpt_path), quiet=True)
            if not ckpt_path.exists():
                raise RuntimeError("Speech2RIR checkpoint download failed.")

        if progress_callback:
            progress_callback(50, "Loading Speech2RIR model weights...")

        perf = self.config.performance
        configure_torch_acceleration(perf)

        with self.config.s2r_config_path.open("r", encoding="utf-8") as fh:
            exp_cfg = yaml.safe_load(fh)

        self.target_sr = int(exp_cfg.get("sampling_rate", 16000))
        model = Speech2RIRInference(exp_cfg["generator_params"], app_root=self.config.app_root)
        # Trusted legacy checkpoint dict containing nested state dicts
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        gen_state = ckpt["model"]["generator"] if "model" in ckpt else ckpt
        model.load_from_full_checkpoint(gen_state)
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
    ) -> list[EstimatedRirResult]:
        """Estimate RIRs for a batch of mono audio arrays using GPU batching + autocast."""
        if self.model is None:
            self.load()
        assert self.model is not None

        if not segments:
            return []

        target_samples = int(round(self.window_s * self.target_sr))
        prepared: list[torch.Tensor] = []

        for seg in segments:
            win = select_active_speech_window(seg, input_sr, target_duration_s=self.window_s)
            t = torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32)).to(self.device)
            if input_sr != self.target_sr and t.numel() > 0:
                t = self._get_resampler(input_sr)(t)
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
            batch_tensors = prepared[start_idx : start_idx + self.batch_size]
            batch = torch.stack(batch_tensors, dim=0).unsqueeze(1)  # (B, 1, T)

            if self._onnx is not None:
                pred_np = self._onnx.run(batch.float().cpu().numpy())
            else:
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = self.model(batch)
                pred_np = pred.float().cpu().numpy()
            for item in pred_np:
                rir = postprocess_rir(item, self.target_sr)
                rt60 = measure_rt60_from_rir(rir, self.target_sr)
                results.append(
                    EstimatedRirResult(
                        rir_waveform=rir,
                        sample_rate=self.target_sr,
                        estimated_rt60=rt60,
                    )
                )

            if progress_callback:
                done = min(total, start_idx + len(batch_tensors))
                progress_callback(int(100 * done / total), f"Speech2RIR: {done}/{total} segments")

        return results
