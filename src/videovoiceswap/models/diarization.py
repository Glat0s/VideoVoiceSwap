"""Speaker diarization wrapper powered by pyannote.audio."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

from videovoiceswap.models.manager import ProgressCallback, clear_vram, get_best_device

logger = logging.getLogger(__name__)

try:
    from pyannote.audio import Pipeline as PyannotePipeline

    PYANNOTE_AVAILABLE = True
except ImportError:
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
        raise RuntimeError("pyannote.audio is not installed.")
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
        diarization = pipeline(str(audio_path))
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
