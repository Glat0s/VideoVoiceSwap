"""Studio-grade vocal & background separation (BS-RoFormer 3-stem + Demucs)."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.params import SeparatorEngine
from videovoiceswap.models.acceleration import configure_torch_acceleration, get_autocast_dtype
from videovoiceswap.models.manager import ProgressCallback, clear_vram, get_best_device

logger = logging.getLogger(__name__)

_BS_ROFORMER_REPO = "GiantAILab/YingMusic-SVC"
_BS_ROFORMER_CKPT = "bs_roformer.ckpt"


def _make_window(chunk_size: int, fade_size: int) -> torch.Tensor:
    window = torch.ones(chunk_size, dtype=torch.float32)
    if fade_size > 0:
        window[:fade_size] = torch.linspace(0.0, 1.0, fade_size)
        window[-fade_size:] = torch.linspace(1.0, 0.0, fade_size)
    return window


def _extract_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }


class BSRoformerSeparator:
    """3-stem Band-Split RoFormer separator (`[vocals, backing_vocal, instrumental]` @ 44.1 kHz)."""

    def __init__(self, config: AppConfig, device: torch.device | None = None) -> None:
        self.config = config
        self.device = device or get_best_device()
        self.model: torch.nn.Module | None = None
        self.cfg: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self, progress_callback: ProgressCallback | None = None) -> None:
        if self.model is not None:
            if progress_callback:
                progress_callback(100, "BS-RoFormer already loaded.")
            return

        configure_torch_acceleration(self.config.performance)

        root_str = str(self.config.app_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from modules.bs_roformer import BSRoformer

        cfg_path = self.config.bs_roformer_config_path
        with cfg_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        if progress_callback:
            progress_callback(15, "BS-RoFormer: Downloading 3-stem vocal separator...")
        ckpt_path = hf_hub_download(_BS_ROFORMER_REPO, _BS_ROFORMER_CKPT)

        if progress_callback:
            progress_callback(55, "BS-RoFormer: Loading model weights...")
        model_cfg = dict(cfg["model"])
        model_cfg["freqs_per_bands"] = tuple(model_cfg["freqs_per_bands"])
        model = BSRoformer(**model_cfg)

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = _extract_state_dict(raw)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.debug("BS-RoFormer missing keys (%d): %s", len(missing), missing[:5])
        if unexpected:
            logger.debug("BS-RoFormer unexpected keys (%d): %s", len(unexpected), unexpected[:5])

        model.eval().to(self.device)
        self.model = model
        self.cfg = cfg

        if progress_callback:
            progress_callback(100, "BS-RoFormer 3-stem separator ready.")
        logger.info("Loaded BS-RoFormer 3-stem separator on %s.", self.device)

    def unload(self) -> None:
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
        self.model = None
        self.cfg = None

    @torch.inference_mode()
    def separate_array(
        self,
        mix_stereo: np.ndarray,
        *,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, np.ndarray]:
        """Separate a `(2, T)` float32 44.1 kHz stereo array into named stems."""
        if not self.is_loaded:
            self.load()
        assert self.model is not None and self.cfg is not None

        chunk_size = int(self.cfg["audio"]["chunk_size"])
        num_overlap = int(self.cfg["inference"].get("num_overlap", 2))
        batch_size = int(self.cfg["inference"].get("batch_size", 4))
        if self.device.type != "cuda":
            batch_size = 1
        else:
            try:
                free_gb = torch.cuda.mem_get_info(0)[0] / (1024**3)
                if free_gb < 5.0:
                    batch_size = 1
                elif free_gb < 9.0:
                    batch_size = min(batch_size, 2)
            except Exception:
                pass
        instruments: list[str] = list(
            self.cfg["training"].get("instruments", ["vocals", "backing_vocal", "instrumental"])
        )
        num_stems = len(instruments)

        mix = torch.from_numpy(np.ascontiguousarray(mix_stereo, dtype=np.float32))
        length_init = mix.shape[-1]

        fade_size = chunk_size // 10
        step = max(1, chunk_size // max(1, num_overlap))
        border = chunk_size - step
        windowing = _make_window(chunk_size, fade_size)

        padded = False
        if length_init > 2 * border and border > 0:
            mix = F.pad(mix, (border, border), mode="reflect")
            padded = True

        total_samples = mix.shape[-1]
        # 1D overlap counter + in-place division slashes CPU RAM >3x on multi-hour tracks
        result = torch.zeros((num_stems, mix.shape[0], total_samples), dtype=torch.float32)
        counter = torch.zeros(total_samples, dtype=torch.float32)

        use_amp = self.device.type == "cuda"
        amp_dtype = get_autocast_dtype(self.device, self.config.performance)

        def _run_batch_oom_safe(chunks: list[torch.Tensor]) -> torch.Tensor:
            nonlocal batch_size
            cur_bs = max(1, min(batch_size, len(chunks)))
            outs: list[torch.Tensor] = []
            offset = 0
            while offset < len(chunks):
                sub = chunks[offset : offset + cur_bs]
                arr = torch.stack(sub, dim=0).to(self.device, non_blocking=True)
                try:
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        out_sub = self.model(arr).float().cpu()  # type: ignore[misc]
                    outs.append(out_sub)
                    offset += len(sub)
                except torch.cuda.OutOfMemoryError:
                    del arr
                    clear_vram()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    batch_size = cur_bs
                    logger.warning(
                        "BS-RoFormer CUDA OOM; reducing batch_size to %d and retrying.", cur_bs
                    )
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

        starts = list(range(0, total_samples, step))
        total_chunks = max(len(starts), 1)
        batch_data: list[torch.Tensor] = []
        batch_meta: list[tuple[int, int, bool, bool]] = []

        for idx, pos in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("BS-RoFormer separation cancelled.")

            part = mix[:, pos : pos + chunk_size]
            chunk_len = part.shape[-1]
            if chunk_len < chunk_size:
                pad_mode = "reflect" if chunk_len > chunk_size // 2 else "constant"
                part = F.pad(part, (0, chunk_size - chunk_len), mode=pad_mode)

            is_first = pos == 0
            is_last = idx == len(starts) - 1
            batch_data.append(part)
            batch_meta.append((pos, chunk_len, is_first, is_last))

            if len(batch_data) >= batch_size or is_last:
                out = _run_batch_oom_safe(batch_data)

                for b_idx, (start, seg_len, first_flag, last_flag) in enumerate(batch_meta):
                    w = windowing.clone()
                    if first_flag:
                        w[:fade_size] = 1.0
                    if last_flag:
                        w[-fade_size:] = 1.0
                    w_seg = w[:seg_len]
                    result[..., start : start + seg_len] += out[b_idx, ..., :seg_len] * w_seg
                    counter[start : start + seg_len] += w_seg

                batch_data.clear()
                batch_meta.clear()

                if progress_callback:
                    pct = 15 + int(((idx + 1) / total_chunks) * 80)
                    progress_callback(
                        min(pct, 95),
                        f"BS-RoFormer: Separating chunk {idx + 1}/{total_chunks}...",
                    )

        counter.clamp_min_(1e-8)
        result.div_(counter)
        del counter
        estimated = result.numpy()
        np.nan_to_num(estimated, copy=False, nan=0.0)
        if padded:
            estimated = estimated[..., border:-border]
        estimated = estimated[..., :length_init]

        return {name: estimated[i] for i, name in enumerate(instruments)}

    def separate_file(
        self,
        source_audio_path: Path | str,
        *,
        output_vocals_path: Path | str | None = None,
        output_background_path: Path | str | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Separate `source_audio_path` into lead vocals and full background (harmonies + music)."""
        if not self.is_loaded:
            self.load(
                progress_callback=(
                    (lambda p, m: progress_callback(int(p * 0.15), m))
                    if progress_callback
                    else None
                )
            )
        assert self.cfg is not None

        sample_rate = int(self.cfg["audio"].get("sample_rate", 44100))
        audio_np, _ = load_audio(source_audio_path, target_sr=sample_rate, mono=False)
        if audio_np.ndim == 1:
            mix_stereo = np.stack([audio_np, audio_np], axis=0)
        else:
            mix_stereo = audio_np.T
            if mix_stereo.shape[0] == 1:
                mix_stereo = np.repeat(mix_stereo, 2, axis=0)
            elif mix_stereo.shape[0] > 2:
                mix_stereo = mix_stereo[:2]

        stems = self.separate_array(
            mix_stereo,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

        vocals = stems["vocals"]
        # Exact residual preserves backing vocals + harmonies + instrumental without spectral holes
        background = mix_stereo - vocals

        vocals_out: Path | None = None
        bg_out: Path | None = None
        if output_vocals_path is not None:
            vocals_out = save_audio(output_vocals_path, vocals, sample_rate)
        if output_background_path is not None:
            bg_out = save_audio(output_background_path, background, sample_rate)

        if progress_callback:
            progress_callback(100, "BS-RoFormer: Lead vocal & background separation complete.")
        return vocals_out, bg_out


def separate_vocals_and_background(
    source_audio_path: Path | str,
    *,
    output_vocals_path: Path | str | None = None,
    output_background_path: Path | str | None = None,
    separator: SeparatorEngine = SeparatorEngine.BS_ROFORMER,
    demucs_model: str = "htdemucs",
    config: AppConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path | None, Path | None]:
    """Unified studio separator supporting BS-RoFormer (3-stem) and Demucs (`htdemucs`)."""
    if separator == SeparatorEngine.BS_ROFORMER:
        cfg = config or AppConfig()
        runner = BSRoformerSeparator(cfg)
        try:
            return runner.separate_file(
                source_audio_path,
                output_vocals_path=output_vocals_path,
                output_background_path=output_background_path,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        finally:
            runner.unload()
            clear_vram()

    # Demucs fallback / user-selected Demucs engine
    if output_vocals_path is None and output_background_path is not None:
        from videovoiceswap.models.demucs import separate_background_track

        bg_path = separate_background_track(
            source_audio_path,
            output_background_path,
            model_name=demucs_model,
            progress_callback=progress_callback,
        )
        return None, bg_path

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = get_best_device()
    if progress_callback:
        progress_callback(10, f"Demucs: Loading {demucs_model} on {device}...")

    model = get_model(demucs_model)
    model.to(device)
    model.eval()
    target_sr = int(model.samplerate)
    try:
        audio_np, _ = load_audio(source_audio_path, target_sr=target_sr, mono=False)
        if audio_np.ndim == 1:
            audio_ch = np.stack([audio_np, audio_np], axis=0)
        else:
            audio_ch = audio_np.T
            if audio_ch.shape[0] == 1:
                audio_ch = np.repeat(audio_ch, 2, axis=0)
            elif audio_ch.shape[0] > 2:
                audio_ch = audio_ch[:2]

        wav = torch.from_numpy(np.ascontiguousarray(audio_ch, dtype=np.float32))
        ref = wav.mean(0)
        mean = ref.mean()
        std = ref.std().clamp_min(1e-8)
        wav_norm = ((wav - mean) / std).unsqueeze(0).to(device)

        if progress_callback:
            progress_callback(45, "Demucs: Separating vocals & background...")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            sources = apply_model(model, wav_norm, split=True, progress=False)[0].float()

        vocals_tensor = torch.zeros_like(sources[0])
        bg_tensor = torch.zeros_like(sources[0])
        for idx, name in enumerate(model.sources):
            if name == "vocals":
                vocals_tensor = sources[idx]
            else:
                bg_tensor += sources[idx]

        voc_out: Path | None = None
        bg_out: Path | None = None
        if output_vocals_path is not None:
            voc_out = save_audio(output_vocals_path, (vocals_tensor * std + mean).cpu().numpy(), target_sr)
        if output_background_path is not None:
            bg_out = save_audio(output_background_path, (bg_tensor * std + mean).cpu().numpy(), target_sr)

        if progress_callback:
            progress_callback(100, "Demucs: Vocal & background separation complete.")
        return voc_out, bg_out
    finally:
        del model
        clear_vram()
