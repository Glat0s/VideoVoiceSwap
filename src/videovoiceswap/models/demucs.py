"""Demucs background separation wrapper (reuses extracted audio, no MoviePy)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.models.manager import ProgressCallback, clear_vram, get_best_device

logger = logging.getLogger(__name__)


def separate_background_track(
    source_audio_path: Path | str,
    output_background_path: Path | str,
    *,
    model_name: str = "htdemucs",
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Separate non-vocal background stems from `source_audio_path` using Demucs."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = get_best_device()
    if progress_callback:
        progress_callback(10, f"Demucs: Loading {model_name} on {device}...")

    model = get_model(model_name)
    model.to(device)
    model.eval()
    target_sr = int(model.samplerate)

    try:
        if progress_callback:
            progress_callback(25, "Demucs: Loading source audio...")
        audio_np, _ = load_audio(source_audio_path, target_sr=target_sr, mono=False)
        if audio_np.ndim == 1:
            # Duplicate mono to stereo as expected by htdemucs
            audio_ch = np.stack([audio_np, audio_np], axis=0)
        else:
            audio_ch = audio_np.T  # (channels, samples)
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
            progress_callback(45, "Demucs: Separating background stems...")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            sources = apply_model(model, wav_norm, split=True, progress=False)[0].float()  # (num_sources, C, T)

        bg = torch.zeros_like(sources[0])
        for idx, name in enumerate(model.sources):
            if name != "vocals":
                bg += sources[idx]

        bg_np = (bg * std + mean).cpu().numpy()  # (C, T)
        out = save_audio(output_background_path, bg_np, target_sr)
        if progress_callback:
            progress_callback(100, "Demucs: Background separation complete.")
        return out
    finally:
        del model
        clear_vram()
