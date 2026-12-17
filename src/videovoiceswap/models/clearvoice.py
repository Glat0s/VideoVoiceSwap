"""ClearVoice speech enhancement wrapper (MossFormer2_SE_48K)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from videovoiceswap.audio.io import save_audio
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
        self._instance = None

    def enhance_file(
        self,
        input_path: Path | str,
        output_path: Path | str,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        self.load()
        assert self._instance is not None
        if progress_callback:
            progress_callback(30, "Running ClearVoice speech enhancement...")
        raw = self._instance(input_path=str(input_path), online_write=False)
        if isinstance(raw, dict):
            data = raw[next(iter(raw))]
        else:
            data = raw
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr[0, :]
        out = save_audio(output_path, arr, self.sample_rate)
        if progress_callback:
            progress_callback(100, "Speech enhancement complete.")
        return out
