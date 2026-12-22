"""Seed-VC zero-shot voice conversion runner with target-speaker feature caching."""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, WhisperModel

from videovoiceswap.audio.io import load_audio
from videovoiceswap.audio.stitching import crossfade_arrays
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.params import VCParams
from videovoiceswap.models.acceleration import (
    InferenceBackend,
    configure_torch_acceleration,
    get_autocast_dtype,
    maybe_compile_module,
)
from videovoiceswap.models.manager import ProgressCallback, get_best_device

logger = logging.getLogger(__name__)


def _trim_silence(
    audio: np.ndarray,
    sr: int,
    *,
    top_db: float = 38.0,
    pad_s: float = 0.08,
) -> np.ndarray:
    """Trim leading and trailing silence below `-top_db` relative to peak amplitude."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio
    thresh = peak * (10.0 ** (-top_db / 20.0))
    frame = max(1, int(0.02 * sr))
    n_frames = audio.size // frame
    if n_frames <= 1:
        return audio
    rms = np.sqrt(np.mean(audio[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return audio
    pad = int(round(pad_s * sr))
    start = max(0, int(active[0]) * frame - pad)
    end = min(audio.size, int(active[-1] + 1) * frame + pad)
    return audio[start:end]


def select_vc_reference_prompt(
    audio: np.ndarray,
    sr: int,
    *,
    target_duration_s: float = 18.0,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Prepare a clean, pause-aligned target voice prompt without mid-word boundary cuts.

    Unlike BlindRT60's loudest-RMS window selector (which favors shouts/mic pops and hard-cuts
    mid-phoneme), this trims leading/trailing dead air, keeps up to ``target_duration_s`` from the
    natural start of the clip, snaps the cutoff to the quietest 30 ms inter-word valley within
    ``±1.5 s`` of the target duration, and applies a gentle raised-cosine edge fade.
    """
    trimmed = _trim_silence(np.asarray(audio, dtype=np.float32), sr)
    if trimmed.size == 0 or sr <= 0:
        return trimmed

    target_samples = int(round(target_duration_s * sr))
    if trimmed.size <= target_samples or target_samples <= 0:
        out = trimmed.copy()
    else:
        # Search ±1.5s around target_samples for the quietest 30 ms pause valley
        win = max(1, int(round(0.030 * sr)))
        search_lo = max(int(round(0.5 * target_samples)), target_samples - int(round(1.5 * sr)))
        search_hi = min(trimmed.size, target_samples + int(round(1.5 * sr)))
        cut = target_samples
        if search_hi - search_lo > win * 2:
            region = trimmed[search_lo:search_hi].astype(np.float64)
            cs = np.concatenate(([0.0], np.cumsum(region * region)))
            win_e = cs[win:] - cs[:-win]
            best_rel = int(np.argmin(win_e))
            cut = search_lo + best_rel + win // 2
        out = trimmed[:cut].copy()

    fade_samples = min(int(round((fade_ms / 1000.0) * sr)), out.size // 4)
    if fade_samples > 1:
        t = np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32)
        out[:fade_samples] *= np.sin(t) ** 2
        out[-fade_samples:] *= np.cos(t) ** 2
    return np.ascontiguousarray(out, dtype=np.float32)


def _download_hf(
    repo_id: str,
    model_filename: str,
    cache_dir: Path,
    config_filename: str | None = None,
) -> tuple[str, str | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir=str(cache_dir))
    if config_filename is None:
        return model_path, None
    config_path = hf_hub_download(
        repo_id=repo_id, filename=config_filename, cache_dir=str(cache_dir)
    )
    return model_path, config_path


@dataclass
class TargetSpeakerCache:
    """Precomputed target/reference speaker features reused across all segments."""

    target_path: str
    f0_condition: bool
    mel2: torch.Tensor
    style2: torch.Tensor
    prompt_condition: torch.Tensor
    f0_ori: torch.Tensor | None


def adjust_f0_semitones(f0_sequence: torch.Tensor, n_semitones: float) -> torch.Tensor:
    return f0_sequence * (2.0 ** (n_semitones / 12.0))


@torch.inference_mode()
def extract_whisper_features(
    audio_16k: torch.Tensor,
    whisper_model: WhisperModel,
    feature_extractor: Any,
    device: torch.device,
) -> torch.Tensor:
    """Extract Whisper encoder hidden states with 30s chunking and 5s overlap."""
    d_model = (
        whisper_model.config.d_model
        if hasattr(whisper_model, "config")
        else whisper_model.encoder.conv1.out_channels
    )
    audio_16k = audio_16k.to(device)
    total_samples = audio_16k.size(-1)

    if total_samples <= 16000 * 30:
        inputs = feature_extractor(
            [audio_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
            sampling_rate=16000,
        )
        masked = whisper_model._mask_input_features(
            inputs.input_features, attention_mask=inputs.attention_mask
        ).to(device=device, dtype=whisper_model.encoder.dtype)
        out = whisper_model.encoder(
            masked,
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        return out.last_hidden_state.to(torch.float32)[:, : total_samples // 320 + 1]

    chunk_samples = 16000 * 30
    overlap_samples = 16000 * 5
    overlap_frames = overlap_samples // 320
    wav_np = audio_16k.squeeze(0).cpu().numpy()

    # Slice into strictly <=30s overlapping windows so Whisper never truncates audio
    chunk_specs: list[tuple[np.ndarray, int, bool]] = []
    cursor = 0
    while cursor < total_samples:
        has_overlap = cursor > 0
        feed_start = max(0, cursor - (overlap_samples if has_overlap else 0))
        end = min(feed_start + chunk_samples, total_samples)
        chunk_np = wav_np[feed_start:end]
        if chunk_np.shape[0] >= 1600:
            chunk_specs.append((chunk_np, chunk_np.shape[0], has_overlap))
        if end >= total_samples:
            break
        cursor = end

    if not chunk_specs:
        return torch.empty((1, 0, d_model), device=device, dtype=torch.float32)

    # Batch up to 8 x 30s Whisper windows in a single GPU forward pass
    batch_size = 8
    features_list: list[torch.Tensor] = []
    for b_start in range(0, len(chunk_specs), batch_size):
        batch = chunk_specs[b_start : b_start + batch_size]
        inputs = feature_extractor(
            [c[0] for c in batch],
            return_tensors="pt",
            return_attention_mask=True,
            sampling_rate=16000,
        )
        masked = whisper_model._mask_input_features(
            inputs.input_features, attention_mask=inputs.attention_mask
        ).to(device=device, dtype=whisper_model.encoder.dtype)
        out = whisper_model.encoder(
            masked,
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state.to(torch.float32)
        for i, (_, n_samples, has_overlap) in enumerate(batch):
            valid_frames = min(hidden.size(1), n_samples // 320 + 1)
            feats = hidden[i : i + 1, :valid_frames, :]
            if has_overlap:
                feats = (
                    feats[:, overlap_frames:, :]
                    if feats.size(1) > overlap_frames
                    else torch.empty((1, 0, d_model), device=device, dtype=torch.float32)
                )
            if feats.size(1) > 0:
                features_list.append(feats)

    if not features_list:
        return torch.empty((1, 0, d_model), device=device, dtype=torch.float32)
    return torch.cat(features_list, dim=1)


class SeedVCRunner:
    """Manages Seed-VC DiT + Whisper + CAMPPlus + BigVGAN + optional RMVPE."""

    def __init__(self, config: AppConfig, device: torch.device | None = None) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.bundle: dict[str, Any] | None = None
        self._target_cache: TargetSpeakerCache | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

    def _resample_gpu(self, tensor: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
        if orig_sr == new_sr:
            return tensor
        key = (orig_sr, new_sr)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(
                orig_freq=orig_sr,
                new_freq=new_sr,
                lowpass_filter_width=16,
            ).to(self.device)
            self._resamplers[key] = resampler
        return resampler(tensor)

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def sample_rate(self) -> int:
        if self.bundle is None:
            return 22050
        return int(self.bundle["sr"])

    def load(
        self,
        f0_condition: bool,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        perf = self.config.performance
        if (
            self.bundle is not None
            and self.bundle.get("f0_condition_state") == f0_condition
            and self.bundle.get("backend_state") == perf.backend
            and self.bundle.get("bf16_state") == perf.enable_bf16
        ):
            if progress_callback:
                progress_callback(100, "Seed-VC models already loaded.")
            return

        if self.bundle is not None:
            self.unload()

        configure_torch_acceleration(perf)

        root_str = str(self.config.app_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE

        cache_dir = self.config.checkpoints_dir

        model = None
        model_f0 = None
        rmvpe = None
        to_mel = None
        to_mel_f0 = None
        bigvgan_22k = None
        bigvgan_44k = None
        sr = 22050
        hop_length = 256
        sr_f0 = 44100
        hop_f0 = 512
        whisper_name = "openai/whisper-small"

        if not f0_condition:
            if progress_callback:
                progress_callback(10, "Loading Seed-VC 22 kHz DiT model...")
            dit_ckpt, dit_cfg_path = _download_hf(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                cache_dir,
                "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
            )
            assert dit_cfg_path is not None
            with open(dit_cfg_path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            model_params = recursive_munch(cfg["model_params"])
            model = build_model(model_params, stage="DiT")
            hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])
            sr = int(cfg["preprocess_params"]["sr"])
            model, _, _, _ = load_checkpoint(
                model,
                None,
                dit_ckpt,
                load_only_params=True,
                ignore_modules=[],
                is_distributed=False,
            )
            for key in model:
                model[key].eval().to(self.device)
            if hasattr(model.cfm.estimator, "strip_weight_norm"):
                model.cfm.estimator.strip_weight_norm()
            # Allocate caches for batch_size=2 to support batched CFG in a single GPU pass
            model.cfm.estimator.setup_caches(max_batch_size=2, max_seq_length=8192)
            model.cfm.estimator = maybe_compile_module(model.cfm.estimator, perf, name="SeedVC-DiT")

            if hasattr(model_params, "speech_tokenizer"):
                st_cfg = model_params.speech_tokenizer
                whisper_name = str(
                    getattr(st_cfg, "whisper_name", None)
                    or getattr(st_cfg, "name", None)
                    or "openai/whisper-small"
                )

            if progress_callback:
                progress_callback(45, "Loading BigVGAN 22 kHz vocoder...")
            bigvgan_22k = self._load_bigvgan(
                bigvgan, "nvidia/bigvgan_v2_22khz_80band_256x", perf.enable_bigvgan_cuda_kernel
            )
            bigvgan_22k = maybe_compile_module(bigvgan_22k, perf, name="BigVGAN-22k")
            if perf.backend in (InferenceBackend.ONNX_CUDA, InferenceBackend.ONNX_TENSORRT):
                # BigVGAN v2 SnakeBeta activations suffer severe wideband distortion in FP16 TRT
                # (13-17 dB SNR) and PyTorch FP32 (+TF32) already outperforms ORT CUDA EP.
                logger.info(
                    "Keeping BigVGAN-22k vocoder in PyTorch FP32 for studio audio fidelity "
                    "(avoids TensorRT FP16 SnakeBeta distortion)."
                )

            mel_args = {
                "n_fft": cfg["preprocess_params"]["spect_params"]["n_fft"],
                "win_size": cfg["preprocess_params"]["spect_params"]["win_length"],
                "hop_size": hop_length,
                "num_mels": cfg["preprocess_params"]["spect_params"]["n_mels"],
                "sampling_rate": sr,
                "fmin": 0,
                "fmax": None,
                "center": False,
            }

            def to_mel(x: torch.Tensor) -> torch.Tensor:
                return mel_spectrogram(x, **mel_args)
        else:
            if progress_callback:
                progress_callback(10, "Loading Seed-VC 44.1 kHz F0 DiT model...")
            dit_f0_ckpt, dit_f0_cfg_path = _download_hf(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                cache_dir,
                "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
            )
            assert dit_f0_cfg_path is not None
            with open(dit_f0_cfg_path, encoding="utf-8") as fh:
                cfg_f0 = yaml.safe_load(fh)
            params_f0 = recursive_munch(cfg_f0["model_params"])
            model_f0 = build_model(params_f0, stage="DiT")
            hop_f0 = int(cfg_f0["preprocess_params"]["spect_params"]["hop_length"])
            sr_f0 = int(cfg_f0["preprocess_params"]["sr"])
            model_f0, _, _, _ = load_checkpoint(
                model_f0,
                None,
                dit_f0_ckpt,
                load_only_params=True,
                ignore_modules=[],
                is_distributed=False,
            )
            for key in model_f0:
                model_f0[key].eval().to(self.device)
            if hasattr(model_f0.cfm.estimator, "strip_weight_norm"):
                model_f0.cfm.estimator.strip_weight_norm()
            model_f0.cfm.estimator.setup_caches(max_batch_size=2, max_seq_length=8192)
            model_f0.cfm.estimator = maybe_compile_module(
                model_f0.cfm.estimator, perf, name="SeedVC-DiT-F0"
            )

            if hasattr(params_f0, "speech_tokenizer"):
                st_cfg = params_f0.speech_tokenizer
                whisper_name = str(
                    getattr(st_cfg, "whisper_name", None)
                    or getattr(st_cfg, "name", None)
                    or "openai/whisper-small"
                )

            if progress_callback:
                progress_callback(35, "Loading RMVPE pitch tracker & 44.1 kHz BigVGAN...")
            rmvpe_ckpt, _ = _download_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", cache_dir)
            rmvpe = RMVPE(rmvpe_ckpt, is_half=(self.device.type == "cuda"), device=self.device)

            mel_args_f0 = {
                "n_fft": cfg_f0["preprocess_params"]["spect_params"]["n_fft"],
                "win_size": cfg_f0["preprocess_params"]["spect_params"]["win_length"],
                "hop_size": hop_f0,
                "num_mels": cfg_f0["preprocess_params"]["spect_params"]["n_mels"],
                "sampling_rate": sr_f0,
                "fmin": 0,
                "fmax": None,
                "center": False,
            }

            def to_mel_f0(x: torch.Tensor) -> torch.Tensor:
                return mel_spectrogram(x, **mel_args_f0)

            bigvgan_44k = self._load_bigvgan(
                bigvgan, "nvidia/bigvgan_v2_44khz_128band_512x", perf.enable_bigvgan_cuda_kernel
            )
            bigvgan_44k = maybe_compile_module(bigvgan_44k, perf, name="BigVGAN-44k")
            if perf.backend in (InferenceBackend.ONNX_CUDA, InferenceBackend.ONNX_TENSORRT):
                logger.info(
                    "Keeping BigVGAN-44k vocoder in PyTorch FP32 for studio audio fidelity "
                    "(avoids TensorRT FP16 SnakeBeta distortion)."
                )

        if progress_callback:
            progress_callback(68, "Loading CAMPPlus speaker encoder...")
        camp_ckpt, _ = _download_hf("funasr/campplus", "campplus_cn_common.bin", cache_dir)
        campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus.load_state_dict(torch.load(camp_ckpt, map_location="cpu", weights_only=True))
        campplus.eval().to(self.device)

        if progress_callback:
            progress_callback(82, "Loading Whisper speech tokenizer...")
        whisper_dtype = get_autocast_dtype(self.device, perf)
        try:
            whisper_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=whisper_dtype, attn_implementation="sdpa"
            )
        except Exception:
            whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=whisper_dtype)
        if hasattr(whisper_model, "decoder"):
            del whisper_model.decoder
        whisper_model = whisper_model.eval().to(self.device)
        whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_name)

        self.bundle = {
            "device": self.device,
            "model": model,
            "model_f0": model_f0,
            "campplus_model": campplus,
            "bigvgan_model": bigvgan_22k,
            "bigvgan_44k_model": bigvgan_44k,
            "whisper_model": whisper_model,
            "whisper_feature_extractor": whisper_fe,
            "rmvpe": rmvpe,
            "to_mel": to_mel,
            "to_mel_f0": to_mel_f0,
            "sr": sr_f0 if f0_condition else sr,
            "hop_length": hop_f0 if f0_condition else hop_length,
            "f0_condition_state": f0_condition,
            "backend_state": perf.backend,
            "bf16_state": perf.enable_bf16,
        }
        self._target_cache = None
        if progress_callback:
            progress_callback(100, "Seed-VC models ready.")

    def _load_bigvgan(self, bigvgan_mod: Any, repo_id: str, try_cuda_kernel: bool) -> Any:
        use_kernel = try_cuda_kernel and self.device.type == "cuda"
        if use_kernel:
            try:
                m = bigvgan_mod.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=True)
                m.remove_weight_norm()
                logger.info("Loaded %s with fused CUDA kernel.", repo_id)
                return m.eval().to(self.device)
            except Exception as exc:
                logger.warning(
                    "BigVGAN fused CUDA kernel build failed (%s); falling back to PyTorch.", exc
                )
        m = bigvgan_mod.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=False)
        m.remove_weight_norm()
        return m.eval().to(self.device)

    def unload(self) -> None:
        self._target_cache = None
        if self.bundle is None:
            return
        for key in ("model", "model_f0"):
            mdict = self.bundle.get(key)
            if isinstance(mdict, dict):
                for sub in mdict.values():
                    if hasattr(sub, "to"):
                        try:
                            sub.to("cpu")
                        except Exception:
                            pass
                mdict.clear()
        for key in (
            "campplus_model",
            "bigvgan_model",
            "bigvgan_44k_model",
            "whisper_model",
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
        self._resamplers.clear()

    @torch.inference_mode()
    def prepare_target_speaker(self, target_path: str, f0_condition: bool) -> TargetSpeakerCache:
        """Compute and cache Whisper/Mel/CAMPPlus/RMVPE features for the target voice once."""
        if (
            self._target_cache is not None
            and self._target_cache.target_path == target_path
            and self._target_cache.f0_condition == f0_condition
        ):
            return self._target_cache

        assert self.bundle is not None
        sr_vc = int(self.bundle["sr"])
        inference_module = self.bundle["model_f0"] if f0_condition else self.bundle["model"]
        mel_fn = self.bundle["to_mel_f0"] if f0_condition else self.bundle["to_mel"]

        ref_np, _ = load_audio(target_path, target_sr=sr_vc, mono=True)
        ref_trimmed = _trim_silence(ref_np, sr_vc)
        # Use up to 25s of trimmed clean speech for rich CAMPPlus speaker timbre embedding
        ref_style_np = ref_trimmed[: sr_vc * 25] if ref_trimmed.shape[0] > sr_vc * 25 else ref_trimmed
        # Keep up to 18s of pause-aligned natural speech for the DiT acoustic prompt (restores
        # full target timbre coverage with zero mid-word cuts while leaving 12s source context).
        ref_prompt_np = select_vc_reference_prompt(ref_style_np, sr_vc, target_duration_s=18.0)

        ref_style_tensor = torch.from_numpy(
            np.ascontiguousarray(ref_style_np, dtype=np.float32)
        ).unsqueeze(0).to(self.device)
        style_16k = self._resample_gpu(ref_style_tensor, sr_vc, 16000)

        ref_audio = torch.from_numpy(
            np.ascontiguousarray(ref_prompt_np, dtype=np.float32)
        ).unsqueeze(0).to(self.device)
        ori_16k = self._resample_gpu(ref_audio, sr_vc, 16000)

        s_ori = extract_whisper_features(
            ori_16k,
            self.bundle["whisper_model"],
            self.bundle["whisper_feature_extractor"],
            self.device,
        )
        mel2 = mel_fn(ref_audio.float())
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

        feat2 = torchaudio.compliance.kaldi.fbank(
            style_16k, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.bundle["campplus_model"](feat2.unsqueeze(0))

        f0_ori: torch.Tensor | None = None
        if f0_condition and self.bundle["rmvpe"] is not None:
            f0_ori_np = self.bundle["rmvpe"].infer_from_audio(ori_16k[0].cpu().numpy(), thred=0.03)
            f0_ori = torch.from_numpy(f0_ori_np).to(self.device)[None]

        prompt_condition, _, _, _, _ = inference_module.length_regulator(
            s_ori, ylens=target2_lengths, n_quantizers=3, f0=f0_ori
        )

        self._target_cache = TargetSpeakerCache(
            target_path=target_path,
            f0_condition=f0_condition,
            mel2=mel2,
            style2=style2,
            prompt_condition=prompt_condition,
            f0_ori=f0_ori,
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
        src_16k = self._resample_gpu(src_t, source_sr, 16000)
        f0_np = self.bundle["rmvpe"].infer_from_audio(src_16k[0].cpu().numpy(), thred=0.03)
        voiced = f0_np[f0_np > 1.0]
        if voiced.size < 15:
            return None
        return float(np.median(voiced))

    @torch.inference_mode()
    def convert_segment(
        self,
        source_audio_np: np.ndarray,
        source_sr: int,
        target_path: str,
        params: VCParams,
        *,
        source_f0_median_override: float | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, np.ndarray]:
        """Convert a mono float32 source segment using cached target speaker features."""
        self.load(params.f0_condition)
        assert self.bundle is not None

        sr_vc = int(self.bundle["sr"])
        hop_length = int(self.bundle["hop_length"])
        inference_module = self.bundle["model_f0"] if params.f0_condition else self.bundle["model"]
        mel_fn = self.bundle["to_mel_f0"] if params.f0_condition else self.bundle["to_mel"]
        bigvgan_fn = (
            self.bundle["bigvgan_44k_model"]
            if params.f0_condition
            else self.bundle["bigvgan_model"]
        )

        if progress_callback:
            progress_callback(2, "Seed-VC: Extracting target & Whisper features...")
        target_cache = self.prepare_target_speaker(target_path, params.f0_condition)

        source_tensor = (
            torch.from_numpy(np.ascontiguousarray(source_audio_np, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        if source_sr != sr_vc:
            source_tensor = self._resample_gpu(source_tensor, source_sr, sr_vc)

        src_16k = self._resample_gpu(source_tensor, sr_vc, 16000)
        s_alt = extract_whisper_features(
            src_16k,
            self.bundle["whisper_model"],
            self.bundle["whisper_feature_extractor"],
            self.device,
        )

        mel = mel_fn(source_tensor.float())
        target_lengths = torch.LongTensor([int(mel.size(2) * params.length_adjust)]).to(mel.device)

        shifted_f0_alt: torch.Tensor | None = None
        if params.f0_condition and self.bundle["rmvpe"] is not None:
            f0_alt_np = self.bundle["rmvpe"].infer_from_audio(src_16k[0].cpu().numpy(), thred=0.03)
            f0_alt = torch.from_numpy(f0_alt_np).to(self.device)[None]
            log_f0_alt = torch.log(f0_alt + 1e-5)
            if params.auto_f0_adjust and target_cache.f0_ori is not None:
                voiced_ori = target_cache.f0_ori[target_cache.f0_ori > 1]
                voiced_alt = f0_alt[f0_alt > 1]
                if voiced_ori.numel() > 0:
                    med_ori = torch.median(torch.log(voiced_ori + 1e-5))
                    med_alt: torch.Tensor | None = None
                    if (
                        source_f0_median_override is not None
                        and source_f0_median_override > 1.0
                    ):
                        med_alt = torch.log(
                            torch.tensor(
                                float(source_f0_median_override),
                                device=self.device,
                                dtype=torch.float32,
                            )
                            + 1e-5
                        )
                    elif voiced_alt.numel() >= 15:
                        med_alt = torch.median(torch.log(voiced_alt + 1e-5))
                    if med_alt is not None and voiced_alt.numel() > 0:
                        # Clamp automatic shift to +-12 semitones to prevent octave outlier distortion
                        delta_log = torch.clamp(med_ori - med_alt, -0.6931472, 0.6931472)
                        log_f0_alt[f0_alt > 1] = log_f0_alt[f0_alt > 1] + delta_log
            shifted_f0_alt = torch.exp(log_f0_alt)
            if params.pitch_shift != 0:
                shifted_f0_alt[f0_alt > 1] = adjust_f0_semitones(
                    shifted_f0_alt[f0_alt > 1], params.pitch_shift
                )

        cond, _, _, _, _ = inference_module.length_regulator(
            s_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt
        )

        max_context = (sr_vc // hop_length) * 30
        overlap_frames = 32
        overlap_wave = overlap_frames * hop_length
        max_source_window = max_context - target_cache.mel2.size(2)
        if max_source_window <= overlap_frames:
            max_source_window = cond.size(1)

        total_frames = cond.size(1)
        step_frames = max(1, max_source_window - (overlap_frames if overlap_wave > 0 else 0))
        num_chunks = (
            1
            if total_frames <= max_source_window
            else 1 + (total_frames - max_source_window + step_frames - 1) // step_frames
        )
        processed_frames = 0
        chunks_out: list[np.ndarray] = []
        prev_overlap: np.ndarray | None = None
        perf = self.config.performance
        amp_dtype = get_autocast_dtype(self.device, perf)
        use_amp = self.device.type == "cuda"

        chunk_idx = 0
        while processed_frames < total_frames:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Voice conversion cancelled by user.")

            chunk_idx += 1
            chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
            is_last = (processed_frames + max_source_window) >= total_frames
            cat_cond = torch.cat([target_cache.prompt_condition, chunk_cond], dim=1)

            def _on_step(
                step: int,
                total_steps: int,
                *,
                _c: int = chunk_idx,
                _nc: int = num_chunks,
            ) -> None:
                if progress_callback:
                    chunk_frac = ((_c - 1) + (step / max(1, total_steps))) / _nc
                    progress_callback(
                        int(chunk_frac * 95),
                        f"DiT chunk {_c}/{_nc} · step {step}/{total_steps}",
                    )

            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                vc_mel = inference_module.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(target_cache.mel2.device),
                    target_cache.mel2,
                    target_cache.style2,
                    None,
                    params.diffusion_steps,
                    inference_cfg_rate=params.inference_cfg_rate,
                    batched_cfg=perf.enable_batched_cfg,
                    step_callback=_on_step,
                    cancel_event=cancel_event,
                )
                vc_mel = vc_mel[:, :, target_cache.mel2.size(-1) :]

            # Run BigVGAN vocoder strictly in PyTorch FP32 (+TF32) for studio fidelity and
            # compatibility with both PyTorch Conv1d and fused anti-aliased CUDA kernels.
            vc_wave = bigvgan_fn(vc_mel.float())[0][0].float().cpu().numpy()

            if progress_callback:
                pct = int((chunk_idx / num_chunks) * 100)
                progress_callback(pct, f"VC chunk {chunk_idx}/{num_chunks} complete")

            if not chunks_out:
                if is_last or overlap_wave == 0:
                    chunks_out.append(vc_wave)
                else:
                    chunks_out.append(vc_wave[:-overlap_wave])
                    prev_overlap = vc_wave[-overlap_wave:]
            elif is_last or overlap_wave == 0:
                if prev_overlap is not None and overlap_wave > 0:
                    chunks_out.append(crossfade_arrays(prev_overlap, vc_wave, overlap_wave))
                else:
                    chunks_out.append(vc_wave)
            else:
                assert prev_overlap is not None
                chunks_out.append(
                    crossfade_arrays(prev_overlap, vc_wave[:-overlap_wave], overlap_wave)
                )
                prev_overlap = vc_wave[-overlap_wave:]

            if is_last:
                break
            processed_frames += vc_mel.size(2) - (overlap_frames if overlap_wave > 0 else 0)

        out_audio = np.concatenate(chunks_out) if chunks_out else np.zeros(0, dtype=np.float32)
        return sr_vc, out_audio.astype(np.float32, copy=False)
