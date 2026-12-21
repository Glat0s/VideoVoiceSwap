"""Speaker diarization wrapper powered by pyannote.audio with vocal conditioning & consolidation.

Addresses common real-world video diarization failure modes:
- Over-clustering caused by background music, SFX, and reverberation distorting WeSpeaker
  ResNet34-LM embeddings (mitigated via optional BS-RoFormer vocal isolation + WPE dereverb).
- Unconstrained clustering spawning phantom micro-speakers (mitigated via user speaker bounds,
  tunable clustering threshold, and post-clustering ResNet34-LM centroid absorption).
- Choppy sub-second speech slivers crashing downstream STFT/mel models (mitigated via brief-gap
  turn merging and minimum turn duration filtering).
"""

from __future__ import annotations

import inspect
import logging
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.params import SeparatorEngine
from videovoiceswap.models.manager import (
    LogCallback,
    ModelManager,
    ProgressCallback,
    clear_vram,
    get_best_device,
)
from videovoiceswap.models.rt60 import estimate_rt60_blind_array
from videovoiceswap.models.separator import separate_vocals_and_background
from videovoiceswap.models.wpe import wpe_dereverberate

logger = logging.getLogger(__name__)

# Required gated Hugging Face repositories per pyannote diarization pipeline
PYANNOTE_GATED_MODELS: dict[str, tuple[tuple[str, str], ...]] = {
    "pyannote/speaker-diarization-3.1": (
        ("pyannote/speaker-diarization-3.1", "https://huggingface.co/pyannote/speaker-diarization-3.1"),
        ("pyannote/segmentation-3.0", "https://huggingface.co/pyannote/segmentation-3.0"),
        (
            "pyannote/wespeaker-voxceleb-resnet34-LM",
            "https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM",
        ),
    ),
    "pyannote/speaker-diarization-community-1": (
        (
            "pyannote/speaker-diarization-community-1",
            "https://huggingface.co/pyannote/speaker-diarization-community-1",
        ),
    ),
}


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


@dataclass(frozen=True, slots=True)
class DiarizationResult:
    """Structured result from enhanced speaker diarization."""

    segments: dict[str, list[tuple[float, float]]]
    raw_speaker_count: int
    merged_speaker_count: int
    separated_vocals_path: Path | None = None
    separated_background_path: Path | None = None


def format_gated_access_error(model_id: str, detail: str = "") -> str:
    """Build a clear actionable message listing every required gated Hugging Face repository."""
    repos = PYANNOTE_GATED_MODELS.get(
        model_id,
        ((model_id, f"https://huggingface.co/{model_id}"),),
    )
    repo_lines = "\n".join(f"  • {name}: {url}" for name, url in repos)
    extra = f"\n\nDetails: {detail}" if detail else ""
    return (
        f"Hugging Face access denied when loading '{model_id}'.\n\n"
        "Please make sure you are logged into Hugging Face and have clicked 'Agree and access' "
        "on ALL required model repositories:\n"
        f"{repo_lines}\n\n"
        "Then create or paste a valid Read token from https://huggingface.co/settings/tokens."
        f"{extra}"
    )


def merge_speaker_turns(
    turns: Sequence[tuple[float, float]],
    *,
    max_gap_s: float = 0.50,
    min_turn_duration_s: float = 0.30,
) -> list[tuple[float, float]]:
    """Merge consecutive turns separated by brief pauses and discard tiny micro-blips."""
    cleaned = sorted(
        (float(s), float(e)) for s, e in turns if float(e) > float(s) + 1e-4
    )
    if not cleaned:
        return []

    merged: list[tuple[float, float]] = [cleaned[0]]
    for start_s, end_s in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start_s <= prev_e + max_gap_s:
            merged[-1] = (prev_s, max(prev_e, end_s))
        else:
            merged.append((start_s, end_s))

    return [(s, e) for s, e in merged if (e - s) >= min_turn_duration_s]


def merge_multiple_speaker_turns(
    turn_lists: Sequence[Sequence[tuple[float, float]]],
    *,
    max_gap_s: float = 0.50,
    min_turn_duration_s: float = 0.30,
) -> list[tuple[float, float]]:
    """Combine turns from multiple selected speaker IDs into clean non-overlapping ranges."""
    all_turns: list[tuple[float, float]] = []
    for turns in turn_lists:
        all_turns.extend((float(s), float(e)) for s, e in turns)
    return merge_speaker_turns(
        all_turns, max_gap_s=max_gap_s, min_turn_duration_s=min_turn_duration_s
    )


def select_best_speaker_preview_turn(
    turns: Sequence[tuple[float, float]],
    *,
    target_duration_s: float = 4.5,
) -> tuple[float, float] | None:
    """Choose the clearest representative turn (up to ``target_duration_s``) to audition a speaker."""
    valid = [(float(s), float(e)) for s, e in turns if float(e) > float(s) + 0.15]
    if not valid:
        return None
    # Prefer the longest turn (most likely clean uninterrupted speech), capped to target_duration_s
    best_s, best_e = max(valid, key=lambda t: t[1] - t[0])
    dur = best_e - best_s
    if dur <= target_duration_s:
        return (best_s, best_e)
    # Trim slightly into the middle of very long turns to skip leading breath/silence
    offset = min(0.4, (dur - target_duration_s) * 0.25)
    return (best_s + offset, best_s + offset + target_duration_s)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return -1.0
    return float(np.dot(a, b) / (na * nb))


def consolidate_speaker_clusters(
    raw_segments: Mapping[str, Sequence[tuple[float, float]]],
    embeddings: Mapping[str, np.ndarray] | None = None,
    *,
    min_speaker_duration_s: float = 1.5,
    min_speaker_share: float = 0.02,
    merge_cosine_threshold: float = 0.62,
    absorb_cosine_floor: float = 0.32,
    max_gap_s: float = 0.50,
    min_turn_duration_s: float = 0.30,
    max_speakers: int | None = None,
    exact_speakers: int | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Consolidate over-split pyannote clusters using ResNet34-LM centroids and turn cleanup.

    1. Merges brief same-speaker gaps (``<= max_gap_s``) and drops sub-``min_turn_duration_s`` blips.
    2. Absorbs tiny phantom clusters (< ``min_speaker_duration_s`` or < ``min_speaker_share`` of
       total speech) into their closest major speaker by cosine similarity, or drops pure noise.
    3. Merges duplicate clusters whose ResNet34-LM centroid similarity exceeds
       ``merge_cosine_threshold`` (unless pinned by ``exact_speakers``).
    4. Enforces optional ``max_speakers`` cap and re-labels speakers ``SPEAKER_00..`` sorted by
       descending total speaking time.
    """
    clusters: dict[str, list[tuple[float, float]]] = {}
    embs: dict[str, np.ndarray] = {}

    for spk_id, turns in raw_segments.items():
        cleaned = merge_speaker_turns(
            turns, max_gap_s=max_gap_s, min_turn_duration_s=min_turn_duration_s
        )
        if not cleaned:
            continue
        clusters[str(spk_id)] = cleaned
        if embeddings is not None and spk_id in embeddings:
            vec = np.asarray(embeddings[spk_id], dtype=np.float64).reshape(-1)
            if vec.size > 0 and np.all(np.isfinite(vec)) and float(np.linalg.norm(vec)) > 1e-8:
                embs[str(spk_id)] = vec / float(np.linalg.norm(vec))

    if not clusters:
        return {}

    def _dur(spk: str) -> float:
        return sum(e - s for s, e in clusters[spk])

    def _merge_into(src: str, dst: str) -> None:
        w_src = max(_dur(src), 1e-3)
        w_dst = max(_dur(dst), 1e-3)
        clusters[dst] = merge_speaker_turns(
            clusters[dst] + clusters[src],
            max_gap_s=max_gap_s,
            min_turn_duration_s=min_turn_duration_s,
        )
        if src in embs and dst in embs:
            blended = w_dst * embs[dst] + w_src * embs[src]
            nrm = float(np.linalg.norm(blended))
            if nrm > 1e-8:
                embs[dst] = blended / nrm
        clusters.pop(src, None)
        embs.pop(src, None)

    # 1. Absorb or prune phantom micro-clusters when major speakers exist.
    # Cap the relative share threshold at 6.0s so real supporting speakers on long (60-120 min)
    # videos with 10-60s of dialogue are never mistakenly treated as phantom noise blips.
    total_speech = sum(_dur(s) for s in clusters)
    min_eff_dur = min(min_speaker_duration_s, max(0.35, total_speech * 0.15))
    min_share_dur = min(6.0, total_speech * min_speaker_share)
    eff_major_floor = max(min_eff_dur, min_share_dur)
    major = [s for s in clusters if _dur(s) >= eff_major_floor]
    if major and len(major) < len(clusters):
        minors = [s for s in list(clusters.keys()) if s not in major]
        # Respect exact_speakers floor so we don't drop below an explicitly requested count
        min_keep = exact_speakers if exact_speakers is not None else 1
        for minor in sorted(minors, key=_dur):
            if len(clusters) <= min_keep:
                break
            if minor in embs:
                candidates = [m for m in major if m in embs and m in clusters]
                if candidates:
                    best_dst = max(candidates, key=lambda m: _cosine_sim(embs[minor], embs[m]))
                    best_sim = _cosine_sim(embs[minor], embs[best_dst])
                    if best_sim >= absorb_cosine_floor:
                        _merge_into(minor, best_dst)
                        continue
            # Pure isolated noise/SFX blip without a matching speaker voice -> drop
            clusters.pop(minor, None)
            embs.pop(minor, None)

    # 2. Consolidate over-split clusters with high ResNet34-LM centroid similarity
    target_floor = exact_speakers if exact_speakers is not None else 1
    while len(clusters) > target_floor and len(embs) >= 2:
        keys = [k for k in clusters if k in embs]
        if len(keys) < 2:
            break
        best_pair: tuple[str, str] | None = None
        best_sim = -1.0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                sim = _cosine_sim(embs[keys[i]], embs[keys[j]])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (keys[i], keys[j])
        if best_pair is None or best_sim < merge_cosine_threshold:
            break
        a, b = best_pair
        # Keep the speaker with more total speaking time as destination
        if _dur(a) >= _dur(b):
            _merge_into(b, a)
        else:
            _merge_into(a, b)

    # 3. Enforce hard upper cap (`max_speakers` or `exact_speakers`) if still exceeded
    cap = exact_speakers if exact_speakers is not None else max_speakers
    if cap is not None and cap >= 1:
        while len(clusters) > cap:
            smallest = min(clusters.keys(), key=_dur)
            others = [k for k in clusters if k != smallest]
            if not others:
                break
            if smallest in embs:
                emb_others = [k for k in others if k in embs]
                if emb_others:
                    dst = max(emb_others, key=lambda k: _cosine_sim(embs[smallest], embs[k]))
                    _merge_into(smallest, dst)
                    continue
            dst = max(others, key=_dur)
            _merge_into(smallest, dst)

    # 4. Sort descending by speaking duration and assign clean sequential IDs
    ordered = sorted(clusters.keys(), key=_dur, reverse=True)
    return {f"SPEAKER_{idx:02d}": clusters[spk] for idx, spk in enumerate(ordered)}


def _extract_embeddings_map(
    annotation: Any,
    raw_embeddings: Any,
) -> dict[str, np.ndarray]:
    """Map pyannote `(labels, embeddings_matrix)` to `{speaker_id: centroid_vector}`."""
    if raw_embeddings is None:
        return {}
    emb_arr = np.asarray(raw_embeddings, dtype=np.float64)
    labels = list(annotation.labels())
    if emb_arr.ndim != 2 or emb_arr.shape[0] != len(labels):
        return {}
    return {str(lbl): emb_arr[idx] for idx, lbl in enumerate(labels)}


def _apply_clustering_threshold(pipeline: Any, threshold: float | None) -> None:
    """Safely adjust pyannote agglomerative clustering threshold when supported."""
    if threshold is None:
        return
    clamped = float(np.clip(threshold, 0.45, 0.95))
    try:
        params = pipeline.parameters(instantiated=True)
        if isinstance(params, dict) and isinstance(params.get("clustering"), dict):
            if "threshold" in params["clustering"]:
                params["clustering"]["threshold"] = clamped
                pipeline.instantiate(params)
                logger.info("Configured pyannote clustering threshold=%.3f", clamped)
    except Exception as exc:
        logger.debug("Could not override pyannote clustering threshold: %s", exc)


def run_enhanced_speaker_diarization(
    *,
    config: AppConfig,
    audio_path: Path | str,
    hf_token: str,
    model_id: str = "pyannote/speaker-diarization-3.1",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    clustering_threshold: float | None = 0.78,
    isolate_vocals: bool = True,
    dereverb_if_echoey: bool = True,
    preseparated_vocals_path: Path | None = None,
    preseparated_background_path: Path | None = None,
    max_gap_s: float = 0.50,
    min_turn_duration_s: float = 0.30,
    rttm_output_path: Path | None = None,
    model_manager: ModelManager | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> DiarizationResult:
    """Run vocal-conditioned pyannote diarization with ResNet34-LM cluster consolidation."""
    if not PYANNOTE_AVAILABLE or PyannotePipeline is None:
        raise RuntimeError("pyannote.audio is not installed or failed to import.")
    if not hf_token.strip():
        raise ValueError("A valid Hugging Face token is required for pyannote speaker diarization.")

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)
        elif is_error:
            logger.error(msg)
        else:
            logger.info(msg)

    src_path = Path(audio_path)
    effective_path = src_path
    sep_voc_path = preseparated_vocals_path
    sep_bg_path = preseparated_background_path

    # Ensure enough GPU VRAM before launching BS-RoFormer / pyannote when VC models are cached
    if model_manager is not None:
        model_manager.ensure_vram_headroom(min_free_gb=6.0)

    # 1. Optional BS-RoFormer vocal isolation removes music & SFX that corrupt speaker embeddings
    if isolate_vocals:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Speaker detection cancelled by user.")
        if sep_voc_path is not None and sep_voc_path.exists():
            effective_path = sep_voc_path
            _log("Reusing cached BS-RoFormer vocals for clean speaker detection.")
        else:
            _progress(4, "Isolating clean vocals before speaker detection (BS-RoFormer)...")
            _log("Isolating vocals with BS-RoFormer so music/SFX don't split speakers...")
            run_tag = uuid.uuid4().hex[:8]
            voc_out = config.tmp_dir / f"{src_path.stem}_diar_vocals_{run_tag}.wav"
            bg_out = config.tmp_dir / f"{src_path.stem}_diar_bg_{run_tag}.wav"
            try:
                v_path, b_path = separate_vocals_and_background(
                    src_path,
                    output_vocals_path=voc_out,
                    output_background_path=bg_out,
                    separator=SeparatorEngine.BS_ROFORMER,
                    config=config,
                    progress_callback=lambda v, d: _progress(4 + int(v * 0.28), d),
                    cancel_event=cancel_event,
                )
                if v_path is not None and v_path.exists():
                    effective_path = v_path
                    sep_voc_path = v_path
                    sep_bg_path = b_path
                    _log("Vocal isolation complete (background cached for Step 3 export).")
            except InterruptedError:
                raise
            except Exception as exc:
                _log(f"Vocal isolation skipped ({exc}); analyzing original audio.", False)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Speaker detection cancelled by user.")

    # 2. Load 16 kHz mono audio and optionally apply lightweight WPE dereverb if room is echoey
    _progress(35, "Preparing 16 kHz audio for pyannote...")
    audio_np, sr = load_audio(effective_path, mono=True)
    if sr != 16000:
        audio_np = resample_audio(audio_np, sr, 16000)
        sr = 16000

    if dereverb_if_echoey and audio_np.size >= sr * 2:
        est_rt60 = estimate_rt60_blind_array(audio_np, sr)
        if est_rt60 is not None and 0.65 < est_rt60 <= 3.5:
            _progress(40, f"Reducing room echo (RT60={est_rt60:.2f}s) with WPE before diarization...")
            _log(f"Echoey room detected (RT60={est_rt60:.2f}s) -> applying fast WPE before diarization.")
            try:
                audio_np = wpe_dereverberate(audio_np, sr, cancel_event=cancel_event)
            except InterruptedError:
                raise
            except Exception as exc:
                logger.debug("Pre-diarization WPE skipped: %s", exc)
            finally:
                clear_vram()

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Speaker detection cancelled by user.")

    # 3. Load pyannote pipeline with clear gated-model access diagnostics
    _progress(45, f"Loading {model_id}...")
    sig = inspect.signature(PyannotePipeline.from_pretrained)
    auth_kw = "token" if "token" in sig.parameters else "use_auth_token"
    try:
        pipeline = PyannotePipeline.from_pretrained(model_id, **{auth_kw: hf_token.strip()})
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if any(tok in low for tok in ("401", "403", "gated", "unauthorized", "private", "accept")):
            raise RuntimeError(format_gated_access_error(model_id, msg)) from exc
        raise

    if pipeline is None:
        raise RuntimeError(format_gated_access_error(model_id))

    _apply_clustering_threshold(pipeline, clustering_threshold)

    device = get_best_device()
    pipeline.to(device)
    try:
        _progress(55, "Detecting and clustering speakers on GPU...")
        waveform = torch.from_numpy(np.ascontiguousarray(audio_np, dtype=np.float32)).unsqueeze(0)
        apply_sig = inspect.signature(pipeline.apply)
        call_kwargs: dict[str, Any] = {}
        if num_speakers is not None and num_speakers >= 1:
            call_kwargs["num_speakers"] = int(num_speakers)
        else:
            if min_speakers is not None and min_speakers >= 1:
                call_kwargs["min_speakers"] = int(min_speakers)
            if max_speakers is not None and max_speakers >= 1:
                call_kwargs["max_speakers"] = int(max_speakers)
        want_embeddings = "return_embeddings" in apply_sig.parameters and num_speakers != 1
        if want_embeddings:
            call_kwargs["return_embeddings"] = True

        if "hook" in apply_sig.parameters:
            last_pct = [55]

            def _diar_hook(
                step_name: str,
                step_artefact: Any = None,
                file: Any = None,
                total: int | None = None,
                completed: int | None = None,
            ) -> None:
                del step_artefact, file
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Speaker detection cancelled by user.")
                if total and total > 0 and completed is not None:
                    frac = min(1.0, max(0.0, float(completed) / float(total)))
                    if step_name == "segmentation":
                        pct = 55 + int(frac * 15)
                        desc = f"Pyannote segmentation ({completed}/{total})..."
                    elif step_name == "embeddings":
                        pct = 70 + int(frac * 16)
                        desc = f"Extracting ResNet34-LM voiceprints ({completed}/{total})..."
                    else:
                        pct = max(last_pct[0], 86)
                        desc = f"Clustering speakers ({step_name})..."
                    if pct != last_pct[0] or completed == total:
                        last_pct[0] = pct
                        _progress(pct, desc)
                elif step_name == "discrete_diarization":
                    last_pct[0] = 87
                    _progress(87, "Clustering speaker voiceprints...")

            call_kwargs["hook"] = _diar_hook

        diar_out = pipeline({"waveform": waveform, "sample_rate": sr}, **call_kwargs)

        raw_embeddings: Any = None
        if isinstance(diar_out, tuple) and len(diar_out) >= 2:
            diarization, raw_embeddings = diar_out[0], diar_out[1]
        else:
            diarization = diar_out
            raw_embeddings = getattr(diarization, "speaker_embeddings", None)

        # pyannote 4.x may return a DiarizeOutput object wrapping `.speaker_diarization`
        annotation: Any = getattr(diarization, "speaker_diarization", diarization)
        if annotation is None:
            raise RuntimeError("pyannote pipeline returned an empty diarization result.")

        if rttm_output_path is not None:
            rttm_output_path.parent.mkdir(parents=True, exist_ok=True)
            with rttm_output_path.open("w", encoding="utf-8") as fh:
                annotation.write_rttm(fh)

        _progress(88, "Consolidating speaker embeddings and merging brief pauses...")
        raw_segments: dict[str, list[tuple[float, float]]] = {}
        for turn, _, speaker_id in annotation.itertracks(yield_label=True):
            raw_segments.setdefault(str(speaker_id), []).append(
                (float(turn.start), float(turn.end))
            )

        emb_map = _extract_embeddings_map(annotation, raw_embeddings)
        # Convert clustering distance threshold into a matching cosine merge threshold:
        # pyannote cosine distance d = 1 - cos_sim (range 0..2), so higher merge sensitivity
        # lowers the required cosine similarity for absorbing duplicate clusters.
        eff_cos_thr = (
            float(np.clip(1.0 - (clustering_threshold * 0.48), 0.52, 0.78))
            if clustering_threshold is not None
            else 0.62
        )
        consolidated = consolidate_speaker_clusters(
            raw_segments,
            emb_map or None,
            merge_cosine_threshold=eff_cos_thr,
            max_gap_s=max_gap_s,
            min_turn_duration_s=min_turn_duration_s,
            max_speakers=max_speakers,
            exact_speakers=num_speakers,
        )

        raw_n = len(raw_segments)
        merged_n = len(consolidated)
        if raw_n != merged_n:
            _log(
                f"Consolidated {raw_n} raw cluster(s) -> {merged_n} clean speaker(s) "
                "(ResNet34-LM centroid matching + pause smoothing)."
            )
        _progress(100, f"Detected {merged_n} speaker(s).")
        return DiarizationResult(
            segments=consolidated,
            raw_speaker_count=raw_n,
            merged_speaker_count=merged_n,
            separated_vocals_path=sep_voc_path,
            separated_background_path=sep_bg_path,
        )
    finally:
        del pipeline
        clear_vram()


def run_speaker_diarization(
    audio_path: Path | str,
    hf_token: str,
    *,
    model_id: str = "pyannote/speaker-diarization-3.1",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    clustering_threshold: float | None = 0.78,
    rttm_output_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Identify speakers and return `{speaker_id: [(start_s, end_s), ...]}`."""
    res = run_enhanced_speaker_diarization(
        config=AppConfig(),
        audio_path=audio_path,
        hf_token=hf_token,
        model_id=model_id,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        clustering_threshold=clustering_threshold,
        isolate_vocals=False,
        dereverb_if_echoey=False,
        rttm_output_path=rttm_output_path,
        progress_callback=progress_callback,
    )
    return res.segments
