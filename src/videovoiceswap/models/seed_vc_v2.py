"""Seed-VC v2.0 runner (ASTRAL-quantization + Sway-CFM + optional AR style/accent conversion)."""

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
from huggingface_hub import hf_hub_download

from videovoiceswap.audio.io import load_audio
from videovoiceswap.audio.stitching import crossfade_arrays
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.params import InferenceBackend, VCParams
from videovoiceswap.models.acceleration import (
    OnnxSessionWrapper,
    configure_torch_acceleration,
    get_autocast_dtype,
    maybe_compile_module,
)
from videovoiceswap.models.manager import ProgressCallback, get_best_device
from videovoiceswap.models.rt60 import select_active_speech_window
from videovoiceswap.models.seed_vc import _trim_silence

logger = logging.getLogger(__name__)


def _strip_prefix(state_dict: dict[str, Any], prefix: str = "module.") -> dict[str, Any]:
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state_dict.items()
    }


def _duration_reduction(token_seq: torch.Tensor) -> torch.Tensor:
    if token_seq.numel() <= 1:
        return token_seq
    mask = token_seq[1:] != token_seq[:-1]
    return torch.cat([token_seq[:1], token_seq[1:][mask]])


@dataclass
class _SeedVCV2TargetCache:
    target_key: tuple[str, int, int]
    target_mel: torch.Tensor
    target_style: torch.Tensor
    prompt_condition: torch.Tensor
    target_wide_indices: torch.Tensor
    target_narrow_reduced: torch.Tensor | None


class SeedVCV2Runner:
    """Seed-VC v2.0 zero-shot speech & style conversion with ASTRAL quantization and BigVGAN 22k."""

    def __init__(self, config: AppConfig, device: torch.device | None = None) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.bundle: dict[str, Any] | None = None
        self._target_cache: _SeedVCV2TargetCache | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def sample_rate(self) -> int:
        return 22050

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
        *,
        load_ar: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        del f0_condition
        perf = self.config.performance
        if (
            self.bundle is not None
            and self.bundle.get("backend_state") == perf.backend
            and (not load_ar or self.bundle.get("ar") is not None)
        ):
            if progress_callback:
                progress_callback(100, "Seed-VC v2.0 already loaded.")
            return

        if self.bundle is not None and self.bundle.get("backend_state") != perf.backend:
            self.unload()

        configure_torch_acceleration(perf)

        root_str = str(self.config.app_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from modules.astral_quantization.bsq import BinarySphericalQuantize
        from modules.astral_quantization.convnext import ConvNeXtV2Stage
        from modules.astral_quantization.default_model import AstralQuantizer
        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.v2.ar import NaiveModelArgs, NaiveTransformer, NaiveWrapper
        from modules.v2.cfm import CFM
        from modules.v2.dit_wrapper import DiT as DiTV2
        from modules.v2.length_regulator import InterpolateRegulator as InterpolateRegulatorV2

        cache_dir = self.config.checkpoints_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

        if self.bundle is None:
            if progress_callback:
                progress_callback(10, "Loading Seed-VC v2.0 CFM DiT...")

            dit = DiTV2(
                time_as_token=True,
                style_as_token=True,
                uvit_skip_connection=False,
                block_size=8192,
                depth=13,
                num_heads=8,
                hidden_dim=512,
                in_channels=80,
                content_dim=512,
                style_encoder_dim=192,
                class_dropout_prob=0.1,
                dropout_rate=0.0,
                attn_dropout_rate=0.0,
            )
            cfm = CFM(estimator=dit)
            cfm_lr = InterpolateRegulatorV2(
                channels=512,
                is_discrete=True,
                codebook_size=2048,
                sampling_ratios=[1, 1, 1, 1],
                f0_condition=False,
            )
            cfm_ckpt_path = hf_hub_download(
                repo_id="Plachta/Seed-VC", filename="v2/cfm_small.pth", cache_dir=str(cache_dir)
            )
            cfm_ckpt = torch.load(cfm_ckpt_path, map_location="cpu", weights_only=False)
            cfm.load_state_dict(_strip_prefix(cfm_ckpt["net"]["cfm"]), strict=False)
            cfm_lr.load_state_dict(_strip_prefix(cfm_ckpt["net"]["length_regulator"]), strict=False)
            cfm.estimator.strip_weight_norm()
            cfm.eval().to(self.device)
            cfm_lr.eval().to(self.device)
            cfm.estimator = maybe_compile_module(cfm.estimator, perf, name="SeedVC-v2-DiT")

            if progress_callback:
                progress_callback(35, "Loading ASTRAL-quantization HuBERT-Large...")

            wide_enc = ConvNeXtV2Stage(
                dim=512, num_blocks=12, intermediate_dim=1536, dilation=1, input_dim=1024
            )
            wide_vq = BinarySphericalQuantize(
                codebook_size=2048,
                dim=512,
                entropy_loss_weight=0.1,
                diversity_gamma=1.0,
                spherical=True,
                enable_entropy_loss=True,
                soft_entropy_loss=True,
            )
            ce_wide = AstralQuantizer(
                tokenizer_name="openai/whisper-small",
                ssl_model_name="facebook/hubert-large-ll60k",
                ssl_output_layer=18,
                encoder=wide_enc,
                quantizer=wide_vq,
                skip_ssl=False,
            )
            ce_wide_path = hf_hub_download(
                repo_id="Plachta/ASTRAL-quantization",
                filename="bsq2048/bsq2048_light.pth",
                cache_dir=str(cache_dir),
            )
            ce_wide.load_state_dict(
                torch.load(ce_wide_path, map_location="cpu", weights_only=False), strict=False
            )
            ce_wide.eval().to(self.device)

            if progress_callback:
                progress_callback(60, "Loading CAMPPlus & BigVGAN 22k...")
            camp_ckpt = hf_hub_download(
                repo_id="funasr/campplus",
                filename="campplus_cn_common.bin",
                cache_dir=str(cache_dir),
            )
            campplus = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus.load_state_dict(torch.load(camp_ckpt, map_location="cpu", weights_only=True))
            campplus.eval().to(self.device)

            bigvgan_22k = self._load_bigvgan(
                bigvgan, "nvidia/bigvgan_v2_22khz_80band_256x", perf.enable_bigvgan_cuda_kernel
            )
            bigvgan_22k = maybe_compile_module(bigvgan_22k, perf, name="BigVGAN-22k")

            bigvgan_22k_onnx: OnnxSessionWrapper | None = None
            if perf.backend in (InferenceBackend.ONNX_CUDA, InferenceBackend.ONNX_TENSORRT):
                bigvgan_22k_onnx = OnnxSessionWrapper.from_torch_model(
                    bigvgan_22k,
                    torch.randn(1, 80, 64),
                    self.config.onnx_cache_dir / "bigvgan_22k.onnx",
                    use_tensorrt=perf.backend == InferenceBackend.ONNX_TENSORRT,
                    trt_cache_dir=self.config.tensorrt_cache_dir,
                    trt_profile_shapes=("input:1x80x16", "input:1x80x1024", "input:1x80x3072"),
                    dynamic_axes={
                        "input": {0: "batch", 2: "frames"},
                        "output": {0: "batch", 2: "samples"},
                    },
                )

            sr = 22050
            hop_size = 256
            mel_args = {
                "n_fft": 1024,
                "win_size": 1024,
                "hop_size": hop_size,
                "num_mels": 80,
                "sampling_rate": sr,
                "fmin": 0,
                "fmax": None,
                "center": False,
            }

            def to_mel(x: torch.Tensor) -> torch.Tensor:
                return mel_spectrogram(x, **mel_args)

            self.bundle = {
                "cfm": cfm,
                "cfm_lr": cfm_lr,
                "ce_wide": ce_wide,
                "ce_narrow": None,
                "ar": None,
                "ar_lr": None,
                "campplus": campplus,
                "bigvgan_22k": bigvgan_22k,
                "bigvgan_22k_onnx": bigvgan_22k_onnx,
                "to_mel": to_mel,
                "sr": sr,
                "hop_length": hop_size,
                "backend_state": perf.backend,
            }
            self._target_cache = None

        # Lazily load AR style/accent converter only when convert_style=True
        if load_ar and self.bundle["ar"] is None:
            if progress_callback:
                progress_callback(82, "Loading Seed-VC v2.0 AR Style/Accent model...")
            narrow_enc = ConvNeXtV2Stage(
                dim=512, num_blocks=12, intermediate_dim=1536, dilation=1, input_dim=1024
            )
            narrow_vq = BinarySphericalQuantize(
                codebook_size=32,
                dim=512,
                entropy_loss_weight=0.1,
                diversity_gamma=1.0,
                spherical=True,
                enable_entropy_loss=True,
                soft_entropy_loss=True,
            )
            ce_narrow = AstralQuantizer(
                tokenizer_name="openai/whisper-small",
                ssl_model_name="facebook/hubert-large-ll60k",
                ssl_output_layer=18,
                encoder=narrow_enc,
                quantizer=narrow_vq,
                skip_ssl=True,
            )
            ce_narrow_path = hf_hub_download(
                repo_id="Plachta/ASTRAL-quantization",
                filename="bsq32/bsq32_light.pth",
                cache_dir=str(cache_dir),
            )
            ce_narrow.load_state_dict(
                torch.load(ce_narrow_path, map_location="cpu", weights_only=False), strict=False
            )
            ce_narrow.eval().to(self.device)

            ar_cfg = NaiveModelArgs(
                dropout=0.0,
                rope_base=10000.0,
                dim=768,
                head_dim=64,
                n_local_heads=2,
                intermediate_size=2304,
                n_head=12,
                n_layer=12,
                vocab_size=2049,
            )
            ar_model = NaiveWrapper(NaiveTransformer(ar_cfg))
            ar_lr = InterpolateRegulatorV2(
                channels=768,
                is_discrete=True,
                codebook_size=32,
                sampling_ratios=[],
                f0_condition=False,
            )
            ar_ckpt_path = hf_hub_download(
                repo_id="Plachta/Seed-VC", filename="v2/ar_base.pth", cache_dir=str(cache_dir)
            )
            ar_ckpt = torch.load(ar_ckpt_path, map_location="cpu", weights_only=False)
            ar_model.load_state_dict(_strip_prefix(ar_ckpt["net"]["ar"]), strict=False)
            ar_lr.load_state_dict(_strip_prefix(ar_ckpt["net"]["length_regulator"]), strict=False)
            ar_dtype = get_autocast_dtype(self.device, perf)
            ar_model.eval().to(self.device)
            ar_model.setup_caches(
                max_batch_size=1, max_seq_len=4096, dtype=ar_dtype, device=self.device
            )
            ar_lr.eval().to(self.device)

            self.bundle["ce_narrow"] = ce_narrow
            self.bundle["ar"] = ar_model
            self.bundle["ar_lr"] = ar_lr
            self._target_cache = None

        if progress_callback:
            progress_callback(100, "Seed-VC v2.0 ready.")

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
        self.bundle["bigvgan_22k_onnx"] = None
        for key in ("cfm", "cfm_lr", "ce_wide", "ce_narrow", "ar", "ar_lr", "campplus", "bigvgan_22k"):
            mod = self.bundle.get(key)
            if mod is not None and hasattr(mod, "to"):
                try:
                    mod.to("cpu")
                except Exception:
                    pass
        self.bundle.clear()
        self.bundle = None

    @torch.inference_mode()
    def _extract_astral_indices(
        self,
        audio_16k: torch.Tensor,
        *,
        narrow: bool = False,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> torch.Tensor:
        """Extract 50 Hz ASTRAL-quantized content indices with strictly <=30s overlapping windows."""
        assert self.bundle is not None
        ce = self.bundle["ce_narrow"] if narrow else self.bundle["ce_wide"]
        ssl_model = self.bundle["ce_wide"].ssl_model
        total = audio_16k.size(-1)
        chunk_samples = 16000 * 30
        if total <= chunk_samples:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Seed-VC v2 feature extraction cancelled.")
            _, indices, _ = ce(audio_16k, [total], ssl_model=ssl_model)
            return indices

        overlap_samples = 16000 * 5
        overlap_frames = overlap_samples // 320
        step_samples = chunk_samples - overlap_samples
        est_chunks = 1 + max(0, (total - chunk_samples + step_samples - 1) // step_samples)
        parts: list[torch.Tensor] = []
        cursor = 0
        c_idx = 0
        while cursor < total:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Seed-VC v2 feature extraction cancelled.")
            c_idx += 1
            if progress_callback:
                pct = int(((c_idx - 1) / max(1, est_chunks)) * 100)
                progress_callback(pct, f"Extracting speech features ({c_idx}/{est_chunks})...")
            has_overlap = cursor > 0
            feed_start = max(0, cursor - (overlap_samples if has_overlap else 0))
            end = min(feed_start + chunk_samples, total)
            chunk = audio_16k[:, feed_start:end]
            if chunk.size(-1) >= 1600:
                _, idx, _ = ce(chunk, [chunk.size(-1)], ssl_model=ssl_model)
                if has_overlap and idx.size(1) > overlap_frames:
                    idx = idx[:, overlap_frames:]
                parts.append(idx)
            if end >= total:
                break
            cursor = end
        return torch.cat(parts, dim=1) if parts else torch.zeros((1, 0), dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def _prepare_target(self, target_path: str, *, need_narrow: bool) -> _SeedVCV2TargetCache:
        stat = os.stat(target_path)
        key = (os.path.abspath(target_path), int(stat.st_mtime_ns), int(stat.st_size))
        if (
            self._target_cache is not None
            and self._target_cache.target_key == key
            and (not need_narrow or self._target_cache.target_narrow_reduced is not None)
        ):
            return self._target_cache
        assert self.bundle is not None
        sr = int(self.bundle["sr"])
        perf = self.config.performance
        amp_dtype = get_autocast_dtype(self.device, perf)
        use_amp = self.device.type == "cuda"

        ref_np, _ = load_audio(target_path, target_sr=sr, mono=True)
        ref_trimmed = _trim_silence(ref_np, sr)
        ref_style_np = ref_trimmed[: sr * 25] if ref_trimmed.shape[0] > sr * 25 else ref_trimmed
        ref_prompt_np = select_active_speech_window(ref_style_np, sr, target_duration_s=12.0)

        style_t = torch.from_numpy(np.ascontiguousarray(ref_style_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        style_16k = self._resample_gpu(style_t, sr, 16000)

        ref_t = torch.from_numpy(np.ascontiguousarray(ref_prompt_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        ori_16k = self._resample_gpu(ref_t, sr, 16000)

        target_mel = self.bundle["to_mel"](ref_t.float())
        target_mel_len = target_mel.size(2)

        feat2 = torchaudio.compliance.kaldi.fbank(
            style_16k, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        target_style = self.bundle["campplus"](feat2.unsqueeze(0))

        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            tgt_wide = self._extract_astral_indices(ori_16k, narrow=False)
            prompt_cond, _ = self.bundle["cfm_lr"](
                tgt_wide, ylens=torch.LongTensor([target_mel_len]).to(self.device)
            )
            tgt_narrow_red: torch.Tensor | None = None
            if need_narrow:
                tgt_narrow = self._extract_astral_indices(ori_16k, narrow=True)
                tgt_narrow_red = _duration_reduction(tgt_narrow[0])

        self._target_cache = _SeedVCV2TargetCache(
            target_key=key,
            target_mel=target_mel,
            target_style=target_style,
            prompt_condition=prompt_cond,
            target_wide_indices=tgt_wide,
            target_narrow_reduced=tgt_narrow_red,
        )
        return self._target_cache

    @torch.inference_mode()
    def convert_segment(
        self,
        source_audio_np: np.ndarray,
        source_sr: int,
        target_path: str,
        params: VCParams,
        *,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, np.ndarray]:
        """Convert mono float32 speech via Seed-VC v2.0 (lip-sync CFM or AR+CFM style mode)."""
        self.load(load_ar=params.convert_style)
        assert self.bundle is not None

        sr = int(self.bundle["sr"])
        hop_length = int(self.bundle["hop_length"])
        perf = self.config.performance
        amp_dtype = get_autocast_dtype(self.device, perf)
        use_amp = self.device.type == "cuda"

        if progress_callback:
            progress_callback(1, "Seed-VC v2: Preparing target reference...")
        target_cache = self._prepare_target(target_path, need_narrow=params.convert_style)

        src_t = (
            torch.from_numpy(np.ascontiguousarray(source_audio_np, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        if source_sr != sr:
            src_t = self._resample_gpu(src_t, source_sr, sr)
        src_16k = self._resample_gpu(src_t, sr, 16000)

        source_mel = self.bundle["to_mel"](src_t.float())
        source_mel_len = max(1, int(source_mel.size(2) * params.length_adjust))

        feat_base = 2.0
        feat_span = 12.0
        ar_span = 18.0 if (params.convert_style and self.bundle["ar"] is not None) else 0.0
        cfm_base = feat_base + feat_span + ar_span
        cfm_span = 100.0 - cfm_base

        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            src_wide = self._extract_astral_indices(
                src_16k,
                narrow=False,
                progress_callback=(
                    (lambda p, m: progress_callback(int(feat_base + (p / 100.0) * feat_span), f"Seed-VC v2: {m}"))
                    if progress_callback
                    else None
                ),
                cancel_event=cancel_event,
            )
            if params.convert_style and self.bundle["ar"] is not None:
                src_narrow = self._extract_astral_indices(
                    src_16k, narrow=True, cancel_event=cancel_event
                )
                src_narrow_red = _duration_reduction(src_narrow[0])
                assert target_cache.target_narrow_reduced is not None
                tgt_narrow_red = target_cache.target_narrow_reduced
                # Keep each AR chunk comfortably within 4096 KV-cache budget
                max_tok = 250
                total_narrow = int(src_narrow_red.size(0))
                n_ar_chunks = max(1, (total_narrow + max_tok - 1) // max_tok)
                ar_outs: list[torch.Tensor] = []
                for ar_i, start in enumerate(range(0, total_narrow, max_tok)):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Seed-VC v2 AR style conversion cancelled.")
                    chunk_tok = src_narrow_red[start : start + max_tok]
                    ar_cond = self.bundle["ar_lr"](
                        torch.cat([tgt_narrow_red, chunk_tok], dim=0)[None]
                    )[0]
                    # Cap generated tokens proportionally to chunk length to prevent runaway loops
                    max_gen = min(1500, max(64, int(chunk_tok.size(0) * 6)))

                    def _on_ar_step(
                        step_i: int,
                        max_s: int,
                        *,
                        _ai: int = ar_i,
                        _na: int = n_ar_chunks,
                    ) -> None:
                        if progress_callback:
                            frac = (_ai + min(1.0, step_i / max(1, max_s))) / _na
                            progress_callback(
                                int(feat_base + feat_span + frac * ar_span),
                                f"Seed-VC v2 AR style chunk {_ai + 1}/{_na} ({step_i} tok)...",
                            )

                    ar_out = self.bundle["ar"].generate(
                        ar_cond,
                        target_cache.target_wide_indices,
                        max_new_tokens=max_gen,
                        step_callback=_on_ar_step,
                        cancel_event=cancel_event,
                        top_p=0.7,
                        temperature=0.7,
                        repetition_penalty=1.5,
                    )
                    ar_outs.append(ar_out)
                wide_for_cfm = torch.cat(ar_outs, dim=1) if ar_outs else src_wide
            else:
                wide_for_cfm = src_wide

            cond, _ = self.bundle["cfm_lr"](
                wide_for_cfm, ylens=torch.LongTensor([source_mel_len]).to(self.device)
            )

        max_context = (sr // hop_length) * 30
        overlap_frames = 32
        overlap_wave = overlap_frames * hop_length
        max_source_window = max_context - target_cache.target_mel.size(2)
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
        bigvgan_onnx: OnnxSessionWrapper | None = self.bundle.get("bigvgan_22k_onnx")
        bigvgan_fn = self.bundle["bigvgan_22k"]
        cfg_rates = [params.intelligibility_cfg_rate, params.inference_cfg_rate]

        chunk_idx = 0
        while processed_frames < total_frames:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Seed-VC v2 conversion cancelled by user.")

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
                    frac = ((_c - 1) + (step / max(1, total_steps))) / max(1, _nc)
                    progress_callback(
                        min(99, int(cfm_base + frac * cfm_span)),
                        f"Seed-VC v2 chunk {_c}/{_nc} · step {step}/{total_steps}",
                    )

            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                vc_mel = self.bundle["cfm"].inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(self.device),
                    target_cache.target_mel,
                    target_cache.target_style,
                    n_timesteps=params.diffusion_steps,
                    inference_cfg_rate=cfg_rates,
                    step_callback=_on_step,
                    cancel_event=cancel_event,
                )
                vc_mel = vc_mel[:, :, target_cache.target_mel.size(-1) :]

            if bigvgan_onnx is not None:
                vc_wave = bigvgan_onnx.run_torch(vc_mel.float())[0, 0]
            else:
                vc_wave = bigvgan_fn(vc_mel.float())[0][0].float().cpu().numpy()

            if progress_callback:
                pct_done = min(100, int(cfm_base + (chunk_idx / max(1, num_chunks)) * cfm_span))
                progress_callback(
                    pct_done,
                    f"Seed-VC v2 chunk {chunk_idx}/{num_chunks} complete",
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
