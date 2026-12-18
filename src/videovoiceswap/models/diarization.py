"""Speaker diarization wrapper powered by pyannote.audio."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio

from videovoiceswap.audio.io import load_audio
from videovoiceswap.models.manager import ProgressCallback, clear_vram, get_best_device

logger = logging.getLogger(__name__)


@dataclass
class _AudioMetaDataShim:
    """Compatibility shim for `torchaudio.AudioMetaData` removed in torchaudio >= 2.9."""

    sample_rate: int
    num_frames: int
    num_channels: int
    bits_per_sample: int = 16
    encoding: str = "PCM_S"


def _ensure_torchaudio_compat() -> None:
    """Patch removed torchaudio >= 2.9 symbols needed by pyannote.audio 3.x."""
    if not hasattr(torchaudio, "AudioMetaData"):
        torchaudio.AudioMetaData = _AudioMetaDataShim  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "info"):

        def _sf_info(uri: Any, backend: str | None = None) -> _AudioMetaDataShim:
            info = sf.info(str(uri))
            return _AudioMetaDataShim(
                sample_rate=int(info.samplerate),
                num_frames=int(info.frames),
                num_channels=int(info.channels),
            )

        torchaudio.info = _sf_info  # type: ignore[attr-defined]


_ensure_torchaudio_compat()

try:
    from pyannote.audio import Pipeline as PyannotePipeline

    PYANNOTE_AVAILABLE = True
except Exception as exc:
    logger.warning("pyannote.audio unavailable: %s", exc)
    PyannotePipeline = None
    PYANNOTE_AVAILABLE = False


def run_speaker_diarization(
    audio_path: Path | str,
    hf_token: str,
    *,
    model_id: str = "pyannote/speaker-diarization-3.1",
    rttm_output_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Identify speakers and return `{speaker_id: [(start_s, end_s), ...]}`."""
    if not PYANNOTE_AVAILABLE or PyannotePipeline is None:
        raise RuntimeError("pyannote.audio is not installed or failed to import.")
    if not hf_token.strip():
        raise ValueError("A valid Hugging Face token is required for pyannote speaker diarization.")

    if progress_callback:
        progress_callback(10, "Loading pyannote speaker diarization pipeline...")

    # Support both modern pyannote (`token=`) and legacy 3.x (`use_auth_token=`)
    sig = inspect.signature(PyannotePipeline.from_pretrained)
    auth_kw = "token" if "token" in sig.parameters else "use_auth_token"
    pipeline = PyannotePipeline.from_pretrained(model_id, **{auth_kw: hf_token.strip()})

    device = get_best_device()
    pipeline.to(device)
    try:
        if progress_callback:
            progress_callback(35, "Analyzing speakers in audio...")
        # Load via soundfile and pass in-memory tensor to avoid torchaudio.load backend issues
        audio_np, sr = load_audio(audio_path, mono=True)
        waveform = torch.from_numpy(audio_np).unsqueeze(0)
        diarization = pipeline({"waveform": waveform, "sample_rate": sr})
        # pyannote 4.x may return a DiarizeOutput object wrapping `.speaker_diarization`
        annotation = getattr(diarization, "speaker_diarization", diarization)

        if rttm_output_path is not None:
            rttm_output_path.parent.mkdir(parents=True, exist_ok=True)
            with rttm_output_path.open("w", encoding="utf-8") as fh:
                annotation.write_rttm(fh)

        if progress_callback:
            progress_callback(85, "Collecting speaker segments...")

        segments: dict[str, list[tuple[float, float]]] = {}
        for turn, _, speaker_id in annotation.itertracks(yield_label=True):
            segments.setdefault(str(speaker_id), []).append((float(turn.start), float(turn.end)))

        if progress_callback:
            progress_callback(100, f"Detected {len(segments)} speaker(s).")
        return segments
    finally:
        del pipeline
        clear_vram()
