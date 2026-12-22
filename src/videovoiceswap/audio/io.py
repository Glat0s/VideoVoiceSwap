"""Audio and video I/O helpers powered by soundfile and FFmpeg (no moviepy/pydub)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """Basic metadata extracted via ffprobe."""

    duration_s: float
    fps: float | None
    has_audio: bool


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den > 0 else None
    val = float(rate_str)
    return val if val > 0 else None


def probe_video_info(video_path: Path | str) -> VideoInfo:
    """Inspect a video file using ffprobe to retrieve duration, FPS, and audio presence."""
    probe = ffmpeg.probe(str(video_path))
    duration_s = float(probe.get("format", {}).get("duration", 0.0))
    fps: float | None = None
    has_audio = False

    for stream in probe.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and fps is None:
            fps = _parse_fps(stream.get("avg_frame_rate")) or _parse_fps(stream.get("r_frame_rate"))
        elif codec_type == "audio":
            has_audio = True

    return VideoInfo(duration_s=duration_s, fps=fps, has_audio=has_audio)


def extract_audio_from_video(video_path: Path | str, output_wav_path: Path | str) -> Path:
    """Extract the audio track from a video file directly to PCM WAV via FFmpeg."""
    out = Path(output_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        (
            ffmpeg.input(str(video_path))
            .output(str(out), vn=None, acodec="pcm_s16le")
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise RuntimeError(f"FFmpeg audio extraction failed: {stderr}") from exc
    return out


def convert_audio_to_wav(input_path: Path | str, output_wav_path: Path | str) -> Path:
    """Convert any FFmpeg-supported audio file (e.g. MP3, M4A, FLAC) to WAV."""
    out = Path(output_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        (
            ffmpeg.input(str(input_path))
            .output(str(out), acodec="pcm_s16le")
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise RuntimeError(f"FFmpeg audio conversion failed: {stderr}") from exc
    return out


def mux_audio_into_video(
    video_path: Path | str,
    audio_path: Path | str,
    output_video_path: Path | str,
    audio_bitrate: str = "256k",
) -> Path:
    """Mux a processed audio track back into the original video stream without re-encoding video."""
    out = Path(output_video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video_info(video_path)

    video_stream = ffmpeg.input(str(video_path))
    audio_stream = ffmpeg.input(str(audio_path))
    kwargs: dict[str, object] = {
        "vcodec": "copy",
        "acodec": "aac",
        "audio_bitrate": audio_bitrate,
        "movflags": "+faststart",
    }
    if info.duration_s > 0:
        kwargs["t"] = info.duration_s

    try:
        (
            ffmpeg.output(video_stream["v:0"], audio_stream["a:0"], str(out), **kwargs)
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise RuntimeError(f"FFmpeg video muxing failed: {stderr}") from exc
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg produced an empty or missing output video at {out}.")
    return out


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D or 2D (samples, channels) float32 audio using polyphase filtering."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down, axis=0).astype(np.float32)


def load_audio(
    path: Path | str,
    *,
    target_sr: int | None = None,
    mono: bool = True,
    offset_s: float = 0.0,
    duration_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load audio via soundfile with optional slicing, mono downmix, and resampling.

    Returns `(audio, sr)` where `audio` is float32 with shape `(samples,)` if mono
    or `(samples, channels)` if multi-channel.
    """
    info = sf.info(str(path))
    sr = int(info.samplerate)
    start_frame = max(0, int(round(offset_s * sr)))
    frames = -1 if duration_s is None else max(0, int(round(duration_s * sr)))

    if frames == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, target_sr or sr

    data, sr = sf.read(
        str(path), start=start_frame, frames=frames, dtype="float32", always_2d=False
    )
    if mono and data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)

    if target_sr is not None and sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr

    return np.ascontiguousarray(data, dtype=np.float32), sr


def save_audio(path: Path | str, data: np.ndarray, sr: int) -> Path:
    """Save float32 audio array to disk via soundfile (auto-RF64 for >3.5 GB multi-hour WAVs)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    # Normalize orientation: if (channels, samples) with channels <= 8 and samples > channels, transpose
    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    # Classic RIFF WAV headers cap at 4 GiB; switch to RF64 cleanly if PCM_16 payload nears limit
    est_bytes = arr.size * 2
    if out.suffix.lower() == ".wav" and est_bytes >= 3_500_000_000:
        sf.write(str(out), arr, sr, format="RF64", subtype="PCM_16")
    else:
        sf.write(str(out), arr, sr)
    return out


def mix_audio_arrays(
    audio1: np.ndarray,
    audio2: np.ndarray,
    ratio1: float,
) -> np.ndarray:
    """Mix two audio arrays with weights `ratio1` and `(1 - ratio1)` and peak protection."""
    a1 = np.asarray(audio1, dtype=np.float32)
    a2 = np.asarray(audio2, dtype=np.float32)

    # Align channel counts (samples,) vs (samples, channels)
    if a1.ndim == 1 and a2.ndim == 2:
        a1 = np.repeat(a1[:, np.newaxis], a2.shape[1], axis=1)
    elif a2.ndim == 1 and a1.ndim == 2:
        a2 = np.repeat(a2[:, np.newaxis], a1.shape[1], axis=1)
    elif a1.ndim == 2 and a2.ndim == 2 and a1.shape[1] != a2.shape[1]:
        if a1.shape[1] == 1:
            a1 = np.repeat(a1, a2.shape[1], axis=1)
        elif a2.shape[1] == 1:
            a2 = np.repeat(a2, a1.shape[1], axis=1)
        else:
            a1 = np.mean(a1, axis=1)
            a2 = np.mean(a2, axis=1)

    min_len = min(a1.shape[0], a2.shape[0])
    mixed = a1[:min_len] * float(ratio1) + a2[:min_len] * (1.0 - float(ratio1))
    peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32, copy=False)


def mix_audio_files(
    audio1_path: Path | str,
    audio2_path: Path | str,
    output_path: Path | str,
    volume_ratio_audio1: float,
) -> Path:
    """Load, align sample rates/channels, mix, and save two audio files without torchaudio."""
    a1, sr1 = load_audio(audio1_path, mono=False)
    a2, sr2 = load_audio(audio2_path, mono=False)
    if sr1 != sr2:
        a2 = resample_audio(a2, sr2, sr1)
    mixed = mix_audio_arrays(a1, a2, volume_ratio_audio1)
    return save_audio(output_path, mixed, sr1)


def _align_stem_channels(
    a1: np.ndarray,
    a2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Broadcast mono/stereo shapes so two audio arrays share channel layout."""
    if a1.ndim == 1 and a2.ndim == 2:
        a1 = np.repeat(a1[:, np.newaxis], a2.shape[1], axis=1)
    elif a2.ndim == 1 and a1.ndim == 2:
        a2 = np.repeat(a2[:, np.newaxis], a1.shape[1], axis=1)
    elif a1.ndim == 2 and a2.ndim == 2 and a1.shape[1] != a2.shape[1]:
        if a1.shape[1] == 1:
            a1 = np.repeat(a1, a2.shape[1], axis=1)
        elif a2.shape[1] == 1:
            a2 = np.repeat(a2, a1.shape[1], axis=1)
        else:
            a1 = np.mean(a1, axis=1)
            a2 = np.mean(a2, axis=1)
    return a1, a2


def mix_stems_additive(
    vocals: np.ndarray,
    background: np.ndarray,
    background_gain: float = 1.0,
    *,
    skip_if_bg_below_db: float | None = -30.0,
) -> tuple[np.ndarray, bool]:
    """Recombine converted vocals with separated background at unity vocal loudness.

    Because BS-RoFormer/Demucs decompose ``original = vocals + background``, true unity-loudness
    recombination is additive (``vocals + background_gain * background``) rather than weighted
    crossfading (which attenuates clean vocals by -5 dB).

    When ``skip_if_bg_below_db`` is set and background energy is negligible relative to vocals
    (e.g., clean speech/podcast with no music or ambience), skips adding separator residual noise
    and returns ``(vocals_aligned, False)``.
    """
    voc = np.asarray(vocals, dtype=np.float32)
    bg = np.asarray(background, dtype=np.float32)
    voc, bg = _align_stem_channels(voc, bg)

    min_len = min(voc.shape[0], bg.shape[0])
    if min_len == 0:
        return voc[:min_len].astype(np.float32, copy=False), False

    voc_sl = voc[:min_len]
    bg_sl = bg[:min_len]
    gain = max(0.0, float(background_gain))
    if gain <= 1e-4:
        return voc_sl.astype(np.float32, copy=False), False

    if skip_if_bg_below_db is not None:
        voc_rms = float(np.sqrt(np.mean(voc_sl * voc_sl)))
        bg_rms = float(np.sqrt(np.mean(bg_sl * bg_sl)))
        if voc_rms > 1e-5:
            rel_db = 20.0 * math.log10(max(bg_rms, 1e-12) / voc_rms)
            if rel_db < float(skip_if_bg_below_db):
                return voc_sl.astype(np.float32, copy=False), False

    mixed = voc_sl + bg_sl * gain
    peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32, copy=False), True


def mix_stem_files_additive(
    vocals_path: Path | str,
    background_path: Path | str,
    output_path: Path | str,
    background_gain: float = 1.0,
    *,
    skip_if_bg_below_db: float | None = -30.0,
) -> tuple[Path, bool]:
    """Load, align sample rates/channels, additively blend stems at unity vocal loudness, and save."""
    voc, sr_v = load_audio(vocals_path, mono=False)
    bg, sr_b = load_audio(background_path, mono=False)
    if sr_b != sr_v:
        bg = resample_audio(bg, sr_b, sr_v)
    mixed, applied = mix_stems_additive(
        voc,
        bg,
        background_gain=background_gain,
        skip_if_bg_below_db=skip_if_bg_below_db,
    )
    return save_audio(output_path, mixed, sr_v), applied
