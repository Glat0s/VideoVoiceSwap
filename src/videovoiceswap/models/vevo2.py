"""Vevo2 Flow-Matching (Amphion) runner for unified zero-shot speech & singing voice conversion."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.audio.stitching import crossfade_arrays
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.params import VCParams
from videovoiceswap.models.acceleration import (
    configure_torch_acceleration,
    get_autocast_dtype,
    maybe_compile_module,
)
from videovoiceswap.models.manager import ProgressCallback, get_best_device
from videovoiceswap.models.rt60 import select_active_speech_window
from videovoiceswap.models.seed_vc import select_vc_reference_prompt

logger = logging.getLogger(__name__)

_VEVO2_REPO = "RMSnow/Vevo2"
_WHISPER_REPO = "openai/whisper-medium"
_SAMPLE_RATE = 24000
_WHISPER_SR = 16000
_MAX_PROMPT_SECONDS = 15.0
_MAX_CHUNK_SECONDS = 25.0
_OVERLAP_SECONDS = 0.8


def _to_munch(obj: Any) -> Any:
    from munch import Munch

    if isinstance(obj, dict):
        return Munch({k: _to_munch(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_munch(v) for v in obj]
    return obj


def _load_json_with_comments(path: str | Path) -> Any:
    """Parse Amphion JSON5-style config files containing `//` comments and trailing commas."""
    raw = Path(path).read_text(encoding="utf-8")
    # Strip line comments outside double-quoted strings
    no_comments = re.sub(
        r'"(?:\\.|[^"\\])*"|//[^\n]*',
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        raw,
    )
    # Remove trailing commas before closing braces/brackets
    cleaned = re.sub(r",(\s*[}\]])", r"\1", no_comments)
    return _to_munch(json.loads(cleaned))


@dataclass
class _Vevo2TargetCache:
    target_key: tuple[str, int, int]
    timbre_ref_codecs: torch.Tensor
    timbre_ref_mels: torch.Tensor
    ref_f0_median: float | None


class Vevo2FMRunner:
    """Amphion Vevo2 Flow-Matching unified Speech + Singing VC runner (24 kHz, Vocos)."""

    def __init__(self, config: AppConfig, device: torch.device | None = None) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.bundle: dict[str, Any] | None = None
        self._target_cache: _Vevo2TargetCache | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def sample_rate(self) -> int:
        return _SAMPLE_RATE

    def _resample_gpu(self, tensor: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
        if orig_sr == new_sr:
            return tensor
        key = (orig_sr, new_sr)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(
                orig_freq=orig_sr, new_freq=new_sr, lowpass_filter_width=16
            ).to(self.device)
            self._resamplers[key] = resampler
        return resampler(tensor)

    def load(
        self,
        f0_condition: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        del f0_condition
        perf = self.config.performance
        if (
            self.bundle is not None
            and self.bundle.get("backend_state") == perf.backend
            and self.bundle.get("bf16_state") == perf.enable_bf16
        ):
            if progress_callback:
                progress_callback(100, "Vevo2 FM already loaded.")
            return

        if self.bundle is not None:
            self.unload()

        configure_torch_acceleration(perf)

        root_str = str(self.config.app_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from safetensors.torch import load_file as safetensors_load_file
        from transformers import AutoFeatureExtractor, WhisperModel

        from modules.rmvpe import RMVPE
        from modules.vevo2.fmt_model import FlowMatchingTransformer
        from modules.vevo2.melspec import MelSpectrogram
        from modules.vevo2.rep_coco_model import CocoContentStyle
        from modules.vevo2.vocos import Vocos

        autocast_dtype = get_autocast_dtype(self.device, perf)

        if progress_callback:
            progress_callback(8, "Downloading Vevo2 Flow-Matching & Vocos checkpoints...")

        fmt_cfg_path = hf_hub_download(
            _VEVO2_REPO, "acoustic_modeling/fm_emilia101k_singnet7k_repa/config.json"
        )
        fmt_ckpt_path = hf_hub_download(
            _VEVO2_REPO, "acoustic_modeling/fm_emilia101k_singnet7k_repa/model.safetensors"
        )
        whisper_stats_path = hf_hub_download(
            _VEVO2_REPO, "acoustic_modeling/fm_emilia101k_singnet7k_repa/whisper_stats.pt"
        )
        coco_ckpt_path = hf_hub_download(
            _VEVO2_REPO, "tokenizer/contentstyle_fvq16384_12.5hz/model.safetensors"
        )
        vocoder_cfg_path = hf_hub_download(_VEVO2_REPO, "vocoder/config.json")
        vocoder_ckpt_path = hf_hub_download(_VEVO2_REPO, "vocoder/model.safetensors")

        fmt_cfg = _load_json_with_comments(fmt_cfg_path)
        vocoder_cfg = _load_json_with_comments(vocoder_cfg_path)

        if progress_callback:
            progress_callback(28, "Loading Vevo2 CoCo Content-Style tokenizer...")

        coco_model = CocoContentStyle(
            cfg=fmt_cfg.model.coco,
            construct_only_for_quantizer=True,
        )
        coco_state = safetensors_load_file(coco_ckpt_path, device="cpu")
        missing_c, unexpected_c = coco_model.load_state_dict(coco_state, strict=False)
        if missing_c:
            logger.debug("Vevo2 CoCo missing keys: %s", missing_c[:5])
        if unexpected_c:
            logger.debug(
                "Vevo2 CoCo skipped %d training-only decoder keys.", len(unexpected_c)
            )
        coco_model.eval().to(self.device)

        if progress_callback:
            progress_callback(46, "Loading Vevo2 Flow-Matching Transformer...")

        fmt_model = FlowMatchingTransformer(cfg=fmt_cfg.model.flow_matching_transformer)
        fmt_state = safetensors_load_file(fmt_ckpt_path, device="cpu")
        missing_f, unexpected_f = fmt_model.load_state_dict(fmt_state, strict=False)
        if missing_f or unexpected_f:
            logger.debug(
                "Vevo2 FMT load_state_dict: missing=%d unexpected=%d",
                len(missing_f),
                len(unexpected_f),
            )
        fmt_model.eval().to(self.device)
        if self.device.type == "cuda":
            fmt_model.diff_estimator = maybe_compile_module(
                fmt_model.diff_estimator,
                perf,
                name="Vevo2 DiffLlama",
            )

        if progress_callback:
            progress_callback(64, "Loading Vevo2 24kHz Vocos vocoder...")

        mel_model = MelSpectrogram(
            sampling_rate=vocoder_cfg.preprocess.sample_rate,
            n_fft=vocoder_cfg.preprocess.n_fft,
            num_mels=vocoder_cfg.preprocess.num_mels,
            hop_size=vocoder_cfg.preprocess.hop_size,
            win_size=vocoder_cfg.preprocess.win_size,
            fmin=vocoder_cfg.preprocess.fmin,
            fmax=vocoder_cfg.preprocess.fmax,
        )
        mel_model.eval().to(self.device)

        vocoder_model = Vocos(cfg=vocoder_cfg.model.vocos)
        vocoder_state = safetensors_load_file(vocoder_ckpt_path, device="cpu")
        vocoder_model.load_state_dict(vocoder_state, strict=True)
        vocoder_model.eval().to(self.device)

        if progress_callback:
            progress_callback(80, "Loading Whisper-Medium encoder & RMVPE pitch tracker...")

        whisper_full = WhisperModel.from_pretrained(_WHISPER_REPO)
        whisper_encoder = whisper_full.encoder
        del whisper_full
        whisper_dtype = autocast_dtype if self.device.type == "cuda" else torch.float32
        whisper_encoder = whisper_encoder.eval().to(device=self.device, dtype=whisper_dtype)
        whisper_extractor = AutoFeatureExtractor.from_pretrained(_WHISPER_REPO)

        whisper_stats = torch.load(whisper_stats_path, map_location=self.device, weights_only=False)
        whisper_mean = whisper_stats["mean"].float().to(self.device)
        whisper_std = whisper_stats["std"].float().to(self.device)

        rmvpe_path = hf_hub_download("lj1995/VoiceConversionWebUI", "rmvpe.pt")
        rmvpe = RMVPE(rmvpe_path, is_half=False, device=self.device)

        self.bundle = {
            "fmt_cfg": fmt_cfg,
            "vocoder_cfg": vocoder_cfg,
            "coco_model": coco_model,
            "fmt_model": fmt_model,
            "mel_model": mel_model,
            "vocoder_model": vocoder_model,
            "whisper_encoder": whisper_encoder,
            "whisper_extractor": whisper_extractor,
            "whisper_dtype": whisper_dtype,
            "whisper_mean": whisper_mean,
            "whisper_std": whisper_std,
            "rmvpe": rmvpe,
            "autocast_dtype": autocast_dtype,
            "backend_state": perf.backend,
            "bf16_state": perf.enable_bf16,
        }
        self._target_cache = None

        if progress_callback:
            progress_callback(100, "Vevo2 FM 24kHz unified VC/SVC ready.")
        logger.info("Loaded Vevo2 FM 24kHz unified VC/SVC engine on %s.", self.device)

    def unload(self) -> None:
        self._target_cache = None
        self._resamplers.clear()
        if self.bundle is not None:
            for key in (
                "coco_model",
                "fmt_model",
                "mel_model",
                "vocoder_model",
                "whisper_encoder",
                "rmvpe",
            ):
                mod = self.bundle.get(key)
                if mod is not None and hasattr(mod, "to"):
                    try:
                        mod.to("cpu")
                    except Exception:
                        pass
            self.bundle.clear()
        self.bundle = None

    def _extract_mel_feature(self, wav24k: torch.Tensor) -> torch.Tensor:
        assert self.bundle is not None
        voc_cfg = self.bundle["vocoder_cfg"]
        mel = self.bundle["mel_model"](wav24k.float()).transpose(1, 2)
        mel = (mel - voc_cfg.preprocess.mel_mean) / math.sqrt(voc_cfg.preprocess.mel_var)
        return mel

    def _extract_whisper_features(
        self, wav16k_np: np.ndarray, frame_len: int
    ) -> torch.Tensor:
        assert self.bundle is not None
        extractor = self.bundle["whisper_extractor"]
        encoder = self.bundle["whisper_encoder"]
        encoder_dtype = self.bundle["whisper_dtype"]

        inputs = extractor(
            wav16k_np,
            sampling_rate=_WHISPER_SR,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        )
        input_features = inputs.input_features.to(device=self.device, dtype=encoder_dtype)
        features = encoder(input_features).last_hidden_state.float()  # (1, 1500, 1024)

        if features.shape[1] >= frame_len:
            features = features[:, :frame_len, :]
        else:
            pad_n = frame_len - features.shape[1]
            features = torch.cat([features, features[:, -1:, :].repeat(1, pad_n, 1)], dim=1)

        if getattr(self.bundle["fmt_cfg"].model.coco, "use_normed_whisper", True):
            features = (features - self.bundle["whisper_mean"]) / self.bundle["whisper_std"]
        return features

    def _extract_chromagram(self, wav24k_np: np.ndarray, frame_len: int) -> torch.Tensor:
        from librosa.feature import chroma_stft

        assert self.bundle is not None
        pp = self.bundle["fmt_cfg"].preprocess
        chroma = chroma_stft(
            y=wav24k_np,
            sr=pp.sample_rate,
            n_fft=pp.n_fft,
            hop_length=pp.hop_size,
            win_length=pp.win_size,
            n_chroma=24,
        ).T
        if chroma.shape[0] < frame_len:
            chroma = np.pad(chroma, ((0, frame_len - chroma.shape[0]), (0, 0)), mode="edge")
        else:
            chroma = chroma[:frame_len]
        return torch.from_numpy(chroma).float().unsqueeze(0).to(self.device)

    def _extract_coco_codec(
        self,
        wav24k_np: np.ndarray,
        wav16k_np: np.ndarray,
        *,
        pitch_shift_steps: float = 0.0,
    ) -> torch.Tensor:
        assert self.bundle is not None
        hop_size = int(self.bundle["fmt_cfg"].preprocess.hop_size)
        frame_len = max(4, len(wav24k_np) // hop_size)

        if abs(pitch_shift_steps) > 1e-3:
            from librosa.effects import pitch_shift as librosa_pitch_shift

            chroma_wav = librosa_pitch_shift(
                wav24k_np.astype(np.float32),
                sr=_SAMPLE_RATE,
                n_steps=float(pitch_shift_steps),
            )
        else:
            chroma_wav = wav24k_np

        chroma_feats = self._extract_chromagram(chroma_wav, frame_len)
        whisper_feats = self._extract_whisper_features(wav16k_np, frame_len)
        codecs, _ = self.bundle["coco_model"].quantize(whisper_feats, chroma_feats)
        return codecs

    def _compute_median_f0(self, wav16k_np: np.ndarray) -> float | None:
        assert self.bundle is not None
        f0 = self.bundle["rmvpe"].infer_from_audio(wav16k_np, thred=0.03)
        voiced = f0[f0 > 10.0]
        if voiced.size == 0:
            return None
        return float(np.median(voiced))

    def _prepare_target(self, target_audio_path: str) -> _Vevo2TargetCache:
        stat = os.stat(target_audio_path)
        key = (os.path.abspath(target_audio_path), int(stat.st_mtime_ns), int(stat.st_size))
        if self._target_cache is not None and self._target_cache.target_key == key:
            return self._target_cache

        ref_wav, _ = load_audio(target_audio_path, target_sr=_SAMPLE_RATE, mono=True)
        ref_wav = select_vc_reference_prompt(
            ref_wav, _SAMPLE_RATE, target_duration_s=_MAX_PROMPT_SECONDS
        )

        ref_tensor_24k = torch.from_numpy(ref_wav).float().unsqueeze(0).to(self.device)
        ref_tensor_16k = self._resample_gpu(ref_tensor_24k, _SAMPLE_RATE, _WHISPER_SR)
        ref_16k_np = ref_tensor_16k.squeeze(0).cpu().numpy()

        timbre_ref_codecs = self._extract_coco_codec(ref_wav, ref_16k_np, pitch_shift_steps=0.0)
        timbre_ref_mels = self._extract_mel_feature(ref_tensor_24k)
        ref_f0_median = self._compute_median_f0(ref_16k_np)

        self._target_cache = _Vevo2TargetCache(
            target_key=key,
            timbre_ref_codecs=timbre_ref_codecs,
            timbre_ref_mels=timbre_ref_mels,
            ref_f0_median=ref_f0_median,
        )
        return self._target_cache

    @torch.inference_mode()
    def estimate_source_f0_median(self, audio_np: np.ndarray, source_sr: int) -> float | None:
        """Estimate a single global median voiced F0 (Hz) across multiple markers."""
        if self.bundle is None or self.bundle.get("rmvpe") is None or audio_np.size == 0:
            return None
        src_t = (
            torch.from_numpy(np.ascontiguousarray(audio_np, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        src_16k_np = self._resample_gpu(src_t, source_sr, _WHISPER_SR).squeeze(0).cpu().numpy()
        return self._compute_median_f0(src_16k_np)

    @torch.inference_mode()
    def convert_segment(
        self,
        source_wav: np.ndarray,
        source_sr: int,
        target_audio_path: str,
        params: VCParams,
        *,
        source_f0_median_override: float | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, np.ndarray]:
        if not self.is_loaded:
            self.load()
        assert self.bundle is not None

        if source_sr != _SAMPLE_RATE:
            src_24k = resample_audio(source_wav.astype(np.float32), source_sr, _SAMPLE_RATE)
        else:
            src_24k = source_wav.astype(np.float32, copy=False)

        if len(src_24k) < int(0.1 * _SAMPLE_RATE):
            return _SAMPLE_RATE, np.zeros_like(src_24k, dtype=np.float32)

        if progress_callback:
            progress_callback(1, "Vevo2 FM: Analyzing target voice & pitch...")
        target = self._prepare_target(target_audio_path)

        # Compute automatic pitch-shift steps + user semitone shift (using global median when provided)
        total_shift_steps = float(params.pitch_shift)
        if params.auto_f0_adjust and target.ref_f0_median is not None:
            if source_f0_median_override is not None and source_f0_median_override > 10.0:
                src_f0_median: float | None = float(source_f0_median_override)
            else:
                f0_window = select_active_speech_window(
                    src_24k, _SAMPLE_RATE, target_duration_s=30.0
                )
                src_t = (
                    torch.from_numpy(np.ascontiguousarray(f0_window, dtype=np.float32))
                    .unsqueeze(0)
                    .to(self.device)
                )
                src_16k_win = (
                    self._resample_gpu(src_t, _SAMPLE_RATE, _WHISPER_SR).squeeze(0).cpu().numpy()
                )
                src_f0_median = self._compute_median_f0(src_16k_win)
            if src_f0_median is not None and src_f0_median > 10.0:
                auto_steps = round(12.0 * math.log2(target.ref_f0_median / src_f0_median))
                if auto_steps > 12:
                    auto_steps = auto_steps % 12
                elif auto_steps < -12:
                    auto_steps = auto_steps % -12
                total_shift_steps += float(auto_steps)

        fmt_model = self.bundle["fmt_model"]
        vocoder_model = self.bundle["vocoder_model"]
        autocast_dtype = self.bundle["autocast_dtype"]
        use_cuda_amp = self.device.type == "cuda"

        # Vevo2 FM works best with cfg in [0.5, 1.5]; map our UI inference_cfg_rate cleanly.
        cfg_val = max(0.0, float(params.inference_cfg_rate))
        steps = max(4, int(params.diffusion_steps))

        chunk_samples = int(_MAX_CHUNK_SECONDS * _SAMPLE_RATE)
        overlap_samples = int(_OVERLAP_SECONDS * _SAMPLE_RATE)
        stride_samples = chunk_samples - overlap_samples

        # Build chunk ranges
        chunk_slices: list[tuple[int, int]] = []
        pos = 0
        total_len = len(src_24k)
        while pos < total_len:
            end = min(pos + chunk_samples, total_len)
            chunk_slices.append((pos, end))
            if end >= total_len:
                break
            pos += stride_samples

        out_chunks: list[np.ndarray] = []
        n_chunks = len(chunk_slices)
        for idx, (start, end) in enumerate(chunk_slices):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Vevo2 conversion cancelled.")

            if progress_callback:
                pct_enc = int((idx / n_chunks) * 100)
                progress_callback(pct_enc, f"Vevo2 FM: Encoding chunk {idx + 1}/{n_chunks}...")

            chunk_24k = src_24k[start:end]
            chunk_t = torch.from_numpy(chunk_24k).float().unsqueeze(0).to(self.device)
            chunk_16k_np = (
                self._resample_gpu(chunk_t, _SAMPLE_RATE, _WHISPER_SR).squeeze(0).cpu().numpy()
            )

            src_codecs = self._extract_coco_codec(
                chunk_24k, chunk_16k_np, pitch_shift_steps=total_shift_steps
            )
            diffusion_input_codecs = torch.cat([target.timbre_ref_codecs, src_codecs], dim=1)

            def _step_cb(step_i: int, total_s: int, c_idx: int = idx) -> None:
                if progress_callback:
                    pct = int(((c_idx + step_i / max(total_s, 1)) / n_chunks) * 100)
                    progress_callback(
                        pct, f"Vevo2 FM chunk {c_idx + 1}/{n_chunks} (step {step_i}/{total_s})"
                    )

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=autocast_dtype,
                enabled=use_cuda_amp,
            ):
                diffusion_cond = fmt_model.cond_emb(diffusion_input_codecs)
                if fmt_model.do_resampling:
                    diffusion_cond = fmt_model.resampling_layers(
                        diffusion_cond.transpose(1, 2)
                    ).transpose(1, 2)

                # Ensure cond length strictly exceeds prompt length
                prompt_len = target.timbre_ref_mels.shape[1]
                if diffusion_cond.shape[1] <= prompt_len:
                    pad_n = prompt_len + 4 - diffusion_cond.shape[1]
                    diffusion_cond = torch.cat(
                        [diffusion_cond, diffusion_cond[:, -1:, :].repeat(1, pad_n, 1)], dim=1
                    )

                predict_mel = fmt_model.reverse_diffusion(
                    cond=diffusion_cond,
                    prompt=target.timbre_ref_mels,
                    n_timesteps=steps,
                    cfg=cfg_val,
                    rescale_cfg=0.75,
                    step_callback=_step_cb,
                    cancel_event=cancel_event,
                )

            # Vocos ISTFT runs in FP32 for complex-FFT precision
            synth = vocoder_model(predict_mel.float().transpose(1, 2))[0, 0].float().cpu().numpy()
            # Match exact source chunk length (trim/pad by <=1 hop frame)
            if len(synth) > len(chunk_24k):
                synth = synth[: len(chunk_24k)]
            elif len(synth) < len(chunk_24k):
                synth = np.pad(synth, (0, len(chunk_24k) - len(synth)))
            out_chunks.append(synth.astype(np.float32, copy=False))

        if len(out_chunks) == 1:
            result = out_chunks[0]
        else:
            pieces: list[np.ndarray] = []
            prev_tail: np.ndarray | None = None
            for c_i, chunk in enumerate(out_chunks):
                is_last = c_i == len(out_chunks) - 1
                if prev_tail is None:
                    if is_last or overlap_samples <= 0 or len(chunk) <= overlap_samples:
                        pieces.append(chunk)
                    else:
                        pieces.append(chunk[:-overlap_samples])
                        prev_tail = chunk[-overlap_samples:]
                else:
                    fade = min(len(prev_tail), len(chunk))
                    blended = crossfade_arrays(prev_tail, chunk, fade)
                    if is_last or overlap_samples <= 0 or len(blended) <= overlap_samples:
                        pieces.append(blended)
                    else:
                        pieces.append(blended[:-overlap_samples])
                        prev_tail = blended[-overlap_samples:]
            result = np.concatenate(pieces)

        # Ensure exact original sample count
        if len(result) > total_len:
            result = result[:total_len]
        elif len(result) < total_len:
            result = np.pad(result, (0, total_len - len(result)))

        return _SAMPLE_RATE, result.astype(np.float32, copy=False)
