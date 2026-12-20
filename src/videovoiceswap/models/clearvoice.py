"""ClearVoice speech enhancement wrapper (MossFormer2_SE_48K)."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.models.manager import ProgressCallback

logger = logging.getLogger(__name__)


class ClearVoiceRunner:
    """Wrapper around vendored ClearVoice speech enhancement (`MossFormer2_SE_48K`)."""

    def __init__(self, config: AppConfig, model_name: str | None = None) -> None:
        self.config = config
        self.model_name = model_name or config.clearvoice_se_model_name
        self.sample_rate = 48000 if "48K" in self.model_name.upper() else 16000
        self._instance: Any | None = None

    @classmethod
    def is_available(cls, config: AppConfig) -> bool:
        try:
            root_str = str(config.app_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            from modules.clearvoice.clearvoice import ClearVoice  # noqa: F401

            return True
        except Exception:
            return False

    def load(self, progress_callback: ProgressCallback | None = None) -> None:
        if self._instance is not None:
            if progress_callback:
                progress_callback(100, "ClearVoice model already loaded.")
            return
        root_str = str(self.config.app_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from modules.clearvoice.clearvoice import ClearVoice

        if progress_callback:
            progress_callback(20, f"Loading ClearVoice ({self.model_name})...")
        self._instance = ClearVoice(task="speech_enhancement", model_names=[self.model_name])
        if progress_callback:
            progress_callback(100, "ClearVoice model loaded.")

    def unload(self) -> None:
        if self._instance is not None:
            for m in getattr(self._instance, "models", []):
                mod = getattr(m, "model", None)
                if mod is not None and hasattr(mod, "to"):
                    try:
                        mod.to("cpu")
                    except Exception:
                        pass
        self._instance = None

    def enhance_array(
        self,
        audio: np.ndarray,
        sr: int,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, int]:
        """Enhance an in-memory mono float32 array directly on GPU without temp WAV disk I/O."""
        self.load()
        assert self._instance is not None
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("ClearVoice speech enhancement cancelled by user.")
        if progress_callback:
            progress_callback(5, "ClearVoice SE: Preparing audio...")

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if arr.size == 0:
            return arr, self.sample_rate

        models = getattr(self._instance, "models", None)
        if models:
            from modules.clearvoice.utils.decode import decode_one_audio

            speech_model = models[0]
            target_sr = int(getattr(speech_model.args, "sampling_rate", self.sample_rate))
            dev = getattr(speech_model, "device", torch.device("cpu"))
            if sr != target_sr:
                with torch.inference_mode():
                    t_wav = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(dev)
                    arr = (
                        torchaudio.functional.resample(t_wav, sr, target_sr)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                    )
                    del t_wav
            orig_len = arr.shape[0]
            out = decode_one_audio(
                speech_model.model,
                dev,
                np.ascontiguousarray(arr[np.newaxis, :], dtype=np.float32),
                speech_model.args,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            arr_out = np.asarray(out, dtype=np.float32).reshape(-1)[:orig_len]
            if progress_callback:
                progress_callback(100, "ClearVoice SE complete.")
            return np.ascontiguousarray(arr_out, dtype=np.float32), target_sr

        # Fallback via file if custom/mocked ClearVoice instance has no `.models`
        tmp_in = self.config.tmp_dir / "_cv_in.wav"
        tmp_out = self.config.tmp_dir / "_cv_out.wav"
        try:
            save_audio(tmp_in, arr, sr)
            self.enhance_file(tmp_in, tmp_out, progress_callback=progress_callback)
            return load_audio(tmp_out, mono=True)
        finally:
            tmp_in.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

    def enhance_file(
        self,
        input_path: Path | str,
        output_path: Path | str,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        wav, sr = load_audio(input_path, mono=True)
        enhanced, out_sr = self.enhance_array(wav, sr, progress_callback=progress_callback)
        return save_audio(output_path, enhanced, out_sr)
