"""YingMusic-SVC 44.1 kHz zero-shot singing & expressive voice conversion runner."""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass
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
from videovoiceswap.domain.params import InferenceBackend, VCParams
from videovoiceswap.models.acceleration import (
    configure_torch_acceleration,
    get_autocast_dtype,
    maybe_compile_module,
)
from videovoiceswap.models.manager import ProgressCallback, get_best_device
from videovoiceswap.models.seed_vc import (
    _trim_silence,
    extract_whisper_features,
    select_vc_reference_prompt,
)

logger = logging.getLogger(__name__)


@dataclass
class _YingMusicTargetCache:
    target_key: tuple[str, int, int]
    mel2: torch.Tensor
    style2: torch.Tensor
    prompt_condition: torch.Tensor
    style_prompt: torch.Tensor | None
    f0_ori: torch.Tensor


class YingMusicSVCRunner:
    """Zero-shot 44.1 kHz Singing Voice Conversion (GiantAILab/YingMusic-SVC) with CUDA Graph + TRT."""

    def __init__(self, config: AppConfig, device: torch.device | None = None) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.bundle: dict[str, Any] | None = None
        self._target_cache: _YingMusicTargetCache | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def sample_rate(self) -> int:
        return 44100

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
        f0_condition: bool = True,  # kept for uniform VC runner interface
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
                progress_callback(100, "YingMusic-SVC already loaded.")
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
        from modules.commons import load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE
        from modules.yingmusic.flow_matching import YingMusicCFM
        from modules.yingmusic.length_regulator import InterpolateRegulator

        cache_dir = self.config.checkpoints_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

        if progress_callback:
            progress_callback(10, "Loading YingMusic-SVC 44.1 kHz DiT checkpoint...")

        with self.config.yingmusic_config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        model_params = recursive_munch(cfg["model_params"])
        sr = int(cfg["preprocess_params"]["sr"])
        hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])
        use_style_residual = bool(
            cfg["model_params"]["length_regulator"].get("use_style_residual", True)
        )

        lr_params = model_params.length_regulator
        length_regulator = InterpolateRegulator(
            channels=int(lr_params.channels),
            sampling_ratios=list(lr_params.sampling_ratios),
            is_discrete=bool(lr_params.is_discrete),
            in_channels=int(lr_params.in_channels),
            vector_quantize=bool(lr_params.vector_quantize),
            codebook_size=int(lr_params.content_codebook_size),
            n_codebooks=int(lr_params.n_codebooks),
            quantizer_dropout=float(lr_params.quantizer_dropout),
            f0_condition=bool(lr_params.f0_condition),
            n_f0_bins=int(lr_params.n_f0_bins),
            use_style_residual=use_style_residual,
            style_dim=int(model_params.style_encoder.dim),
            residual_alpha=float(getattr(lr_params, "residual_alpha", 0.5)),
        )
        cfm = YingMusicCFM(model_params)
        nets = recursive_munch({"cfm": cfm, "length_regulator": length_regulator})

        ckpt_path = hf_hub_download(
            repo_id="GiantAILab/YingMusic-SVC",
            filename="YingMusic-SVC-full.pt",
            cache_dir=str(cache_dir),
        )
        nets, _, _, _ = load_checkpoint(
            nets, None, ckpt_path, load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in nets:
            nets[key].eval().to(self.device)
        nets.cfm.estimator.strip_weight_norm()
        nets.cfm.estimator.setup_caches(max_batch_size=2, max_seq_length=8192)
        nets.cfm.estimator = maybe_compile_module(nets.cfm.estimator, perf, name="YingMusic-DiT")

        if progress_callback:
            progress_callback(35, "Loading CAMPPlus & RMVPE pitch extractor...")
        camp_ckpt = hf_hub_download(
            repo_id="funasr/campplus", filename="campplus_cn_common.bin", cache_dir=str(cache_dir)
        )
        campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus.load_state_dict(torch.load(camp_ckpt, map_location="cpu", weights_only=True))
        campplus.eval().to(self.device)

        rmvpe_ckpt = hf_hub_download(
            repo_id="lj1995/VoiceConversionWebUI", filename="rmvpe.pt", cache_dir=str(cache_dir)
        )
        rmvpe = RMVPE(rmvpe_ckpt, is_half=(self.device.type == "cuda"), device=self.device)

        if progress_callback:
            progress_callback(55, "Loading BigVGAN 44.1 kHz vocoder...")
        bigvgan_44k = self._load_bigvgan(
            bigvgan, "nvidia/bigvgan_v2_44khz_128band_512x", perf.enable_bigvgan_cuda_kernel
        )
        bigvgan_44k = maybe_compile_module(bigvgan_44k, perf, name="BigVGAN-44k")
        if perf.backend in (InferenceBackend.ONNX_CUDA, InferenceBackend.ONNX_TENSORRT):
            logger.info(
                "Keeping YingMusic BigVGAN-44k vocoder in PyTorch FP32 for studio audio fidelity."
            )

        if progress_callback:
            progress_callback(80, "Loading Whisper-small content encoder...")
        whisper_name = str(cfg["model_params"]["speech_tokenizer"]["name"])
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

        mel_args = {
            "n_fft": int(cfg["preprocess_params"]["spect_params"]["n_fft"]),
            "win_size": int(cfg["preprocess_params"]["spect_params"]["win_length"]),
            "hop_size": hop_length,
            "num_mels": int(cfg["preprocess_params"]["spect_params"]["n_mels"]),
            "sampling_rate": sr,
            "fmin": int(cfg["preprocess_params"]["spect_params"].get("fmin", 0)),
            "fmax": None,
            "center": False,
        }

        def to_mel(x: torch.Tensor) -> torch.Tensor:
            return mel_spectrogram(x, **mel_args)

        self.bundle = {
            "nets": nets,
            "campplus": campplus,
            "rmvpe": rmvpe,
            "bigvgan_44k": bigvgan_44k,
            "whisper_model": whisper_model,
            "whisper_fe": whisper_fe,
            "to_mel": to_mel,
            "sr": sr,
            "hop_length": hop_length,
            "use_style_residual": use_style_residual,
            "backend_state": perf.backend,
            "bf16_state": perf.enable_bf16,
        }
        self._target_cache = None
        if progress_callback:
            progress_callback(100, "YingMusic-SVC 44.1 kHz ready.")

    def _load_bigvgan(self, bigvgan_mod: Any, repo_id: str, try_cuda_kernel: bool) -> Any:
        use_kernel = try_cuda_kernel and self.device.type == "cuda"
        if use_kernel:
            try:
                m = bigvgan_mod.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=True)
                m.remove_weight_norm()
                return m.eval().to(self.device)
            except Exception as exc:
                logger.warning("BigVGAN CUDA kernel fallback (%s)", exc)
        m = bigvgan_mod.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=False)
        m.remove_weight_norm()
        return m.eval().to(self.device)

    def unload(self) -> None:
        self._target_cache = None
        self._resamplers.clear()
        if self.bundle is None:
            return
        nets = self.bundle.get("nets")
        if isinstance(nets, dict):
            for sub in nets.values():
                if hasattr(sub, "to"):
                    try:
                        sub.to("cpu")
                    except Exception:
                        pass
        for key in ("campplus", "bigvgan_44k", "whisper_model", "rmvpe"):
            mod = self.bundle.get(key)
            if mod is not None and hasattr(mod, "to"):
                try:
                    mod.to("cpu")
                except Exception:
                    pass
        self.bundle.clear()
        self.bundle = None

    @torch.inference_mode()
    def _prepare_target(self, target_path: str) -> _YingMusicTargetCache:
        stat = os.stat(target_path)
        key = (os.path.abspath(target_path), int(stat.st_mtime_ns), int(stat.st_size))
        if self._target_cache is not None and self._target_cache.target_key == key:
            return self._target_cache
        assert self.bundle is not None
        sr = int(self.bundle["sr"])
        nets = self.bundle["nets"]

        ref_np, _ = load_audio(target_path, target_sr=sr, mono=True)
        ref_trimmed = _trim_silence(ref_np, sr)
        ref_style_np = ref_trimmed[: sr * 25] if ref_trimmed.shape[0] > sr * 25 else ref_trimmed
        ref_prompt_np = select_vc_reference_prompt(ref_style_np, sr, target_duration_s=18.0)

        style_t = torch.from_numpy(np.ascontiguousarray(ref_style_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        style_16k = self._resample_gpu(style_t, sr, 16000)

        ref_t = torch.from_numpy(np.ascontiguousarray(ref_prompt_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        ori_16k = self._resample_gpu(ref_t, sr, 16000)

        s_ori = extract_whisper_features(
            ori_16k, self.bundle["whisper_model"], self.bundle["whisper_fe"], self.device
        )
        mel2 = self.bundle["to_mel"](ref_t.float())
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(self.device)

        feat2 = torchaudio.compliance.kaldi.fbank(
            style_16k, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.bundle["campplus"](feat2.unsqueeze(0))

        f0_ori_np = self.bundle["rmvpe"].infer_from_audio(ori_16k[0].cpu().numpy(), thred=0.03)
        f0_ori = torch.from_numpy(f0_ori_np).to(self.device)[None]

        prompt_cond, _, _, _, _, style_prompt = nets.length_regulator(
            s_ori,
            ylens=target2_lengths,
            n_quantizers=3,
            f0=f0_ori,
            style=style2,
            return_style_residual=True,
        )
        self._target_cache = _YingMusicTargetCache(
            target_key=key,
            mel2=mel2,
            style2=style2,
            prompt_condition=prompt_cond,
            style_prompt=style_prompt,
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
        """Convert singing or expressive speech at 44.1 kHz using YingMusic-SVC."""
        self.load()
        assert self.bundle is not None
        from modules.yingmusic.pitch_shift import preprocess_yingmusic_f0

        sr = int(self.bundle["sr"])
        hop_length = int(self.bundle["hop_length"])
        nets = self.bundle["nets"]
        use_style_res = bool(self.bundle["use_style_residual"])
        if progress_callback:
            progress_callback(2, "YingMusic-SVC: Preparing target & Whisper/RMVPE features...")
        target_cache = self._prepare_target(target_path)

        src_t = (
            torch.from_numpy(np.ascontiguousarray(source_audio_np, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        if source_sr != sr:
            src_t = self._resample_gpu(src_t, source_sr, sr)
        src_16k = self._resample_gpu(src_t, sr, 16000)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("YingMusic-SVC conversion cancelled by user.")
        s_alt = extract_whisper_features(
            src_16k, self.bundle["whisper_model"], self.bundle["whisper_fe"], self.device
        )
        mel = self.bundle["to_mel"](src_t.float())
        target_lengths = torch.LongTensor([int(mel.size(2) * params.length_adjust)]).to(self.device)

        if progress_callback:
            progress_callback(8, "YingMusic-SVC: Extracting pitch contour (RMVPE)...")
        f0_alt_np = self.bundle["rmvpe"].infer_from_audio(src_16k[0].cpu().numpy(), thred=0.03)
        f0_alt = torch.from_numpy(f0_alt_np).to(self.device)[None]
        voiced_src_ref = (
            torch.tensor([float(source_f0_median_override)], device=self.device, dtype=torch.float32)
            if source_f0_median_override is not None and source_f0_median_override > 1.0
            else f0_alt[f0_alt > 1]
        )
        shifted_f0, _shift = preprocess_yingmusic_f0(
            target_cache.f0_ori[target_cache.f0_ori > 1],
            voiced_src_ref,
            f0_alt,
            auto_adjust=params.auto_f0_adjust,
            manual_semitones=params.pitch_shift,
        )

        cond, _, _, _, _, style_cond = nets.length_regulator(
            s_alt,
            ylens=target_lengths,
            n_quantizers=3,
            f0=shifted_f0,
            style=target_cache.style2,
            return_style_residual=True,
        )

        max_context = (sr // hop_length) * 30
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
        bigvgan_fn = self.bundle["bigvgan_44k"]

        chunk_idx = 0
        while processed_frames < total_frames:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("YingMusic-SVC conversion cancelled by user.")

            chunk_idx += 1
            chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
            is_last = (processed_frames + max_source_window) >= total_frames
            cat_cond = torch.cat([target_cache.prompt_condition, chunk_cond], dim=1)

            cat_style_r = None
            if use_style_res and target_cache.style_prompt is not None and style_cond is not None:
                chunk_sr = style_cond[:, processed_frames : processed_frames + max_source_window]
                cat_style_r = torch.cat([target_cache.style_prompt, chunk_sr], dim=1)

            def _on_step(
                step: int,
                total_steps: int,
                *,
                _c: int = chunk_idx,
                _nc: int = num_chunks,
            ) -> None:
                if progress_callback:
                    frac = ((_c - 1) + (step / max(1, total_steps))) / _nc
                    progress_callback(
                        int(frac * 95),
                        f"YingMusic DiT chunk {_c}/{_nc} · step {step}/{total_steps}",
                    )

            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                vc_mel = nets.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(self.device),
                    target_cache.mel2,
                    target_cache.style2,
                    params.diffusion_steps,
                    inference_cfg_rate=params.inference_cfg_rate,
                    style_r=cat_style_r,
                    batched_cfg=perf.enable_batched_cfg,
                    step_callback=_on_step,
                    cancel_event=cancel_event,
                )
                vc_mel = vc_mel[:, :, target_cache.mel2.size(-1) :]

            vc_wave = bigvgan_fn(vc_mel.float())[0][0].float().cpu().numpy()

            if progress_callback:
                progress_callback(
                    int((chunk_idx / num_chunks) * 100),
                    f"YingMusic chunk {chunk_idx}/{num_chunks} complete",
                )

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
        return sr, out_audio.astype(np.float32, copy=False)
