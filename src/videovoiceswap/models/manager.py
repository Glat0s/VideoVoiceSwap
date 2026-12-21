"""Thread-safe ML model lifecycle and GPU VRAM management."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable, Collection
from typing import Any

import torch

from videovoiceswap.config import AppConfig

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]
LogCallback = Callable[[str, bool], None]


def get_best_device() -> torch.device:
    """Return CUDA device if available, Apple Silicon MPS on macOS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clear_vram() -> None:
    """Release cached GPU memory (CUDA/MPS) and run Python garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    else:
        mps_mod = getattr(torch, "mps", None)
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_mod is not None and mps_backend is not None and mps_backend.is_available():
            if hasattr(mps_mod, "synchronize"):
                mps_mod.synchronize()
            if hasattr(mps_mod, "empty_cache"):
                mps_mod.empty_cache()


class ModelManager:
    """Thread-safe registry managing loaded ML models and GPU memory budget.

    Replaces module-level globals (`VOICE_MODELS_CACHE`, `S2R_MODEL_CACHE`,
    `CLEARVOICE_MODEL_CACHE`) and eliminates async Qt-thread unload race conditions.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._models: dict[str, Any] = {}

    def get(self, key: str) -> Any | None:
        with self._lock:
            return self._models.get(key)

    def set(self, key: str, model: Any) -> None:
        with self._lock:
            self._models[key] = model

    def unload(self, key: str) -> None:
        """Unload a specific model key and reclaim GPU VRAM."""
        with self._lock:
            obj = self._models.pop(key, None)
            if obj is None:
                return
            self._release_object(obj)
            clear_vram()
            logger.info("Unloaded model '%s' and cleared VRAM.", key)

    def unload_all(self) -> None:
        """Unload all cached models and reclaim GPU VRAM."""
        with self._lock:
            keys = list(self._models.keys())
            for key in keys:
                obj = self._models.pop(key, None)
                if obj is not None:
                    self._release_object(obj)
            clear_vram()
            if keys:
                logger.info("Unloaded all models (%s) and cleared VRAM.", ", ".join(keys))

    def ensure_vram_headroom(
        self,
        min_free_gb: float = 6.0,
        *,
        keep_keys: Collection[str] | None = None,
    ) -> list[str]:
        """Unload idle cached GPU models when available VRAM falls below ``min_free_gb``."""
        if not torch.cuda.is_available():
            return []
        keep: frozenset[str] = frozenset(keep_keys) if keep_keys is not None else frozenset()
        with self._lock:
            candidates = [k for k in self._models if k not in keep]
            if not candidates:
                return []
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                free_gb = free_b / (1024**3)
            except Exception:
                return []
            if free_gb >= min_free_gb:
                return []
            unloaded: list[str] = []
            for key in candidates:
                obj = self._models.pop(key, None)
                if obj is not None:
                    self._release_object(obj)
                    unloaded.append(key)
            clear_vram()
            if unloaded:
                logger.info(
                    "Freed idle GPU model(s) (%s) for VRAM headroom (had %.1f GiB free < %.1f GiB).",
                    ", ".join(unloaded),
                    free_gb,
                    min_free_gb,
                )
            return unloaded

    @staticmethod
    def _release_object(obj: Any) -> None:
        """Best-effort move PyTorch modules to CPU before dropping references."""
        if hasattr(obj, "unload") and callable(obj.unload):
            try:
                obj.unload()
                return
            except Exception as exc:
                logger.debug("Custom unload() raised: %s", exc)
        if isinstance(obj, torch.nn.Module):
            try:
                obj.to("cpu")
            except Exception:
                pass
        elif isinstance(obj, dict):
            for val in list(obj.values()):
                ModelManager._release_object(val)
            obj.clear()
