"""PySceneDetect wrapper for video scene cut detection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from videovoiceswap.domain.params import SceneDetectParams
from videovoiceswap.models.manager import ProgressCallback

logger = logging.getLogger(__name__)

try:
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import (
        AdaptiveDetector,
        ContentDetector,
        HashDetector,
        HistogramDetector,
    )

    SCENEDETECT_AVAILABLE = True
except ImportError:
    SCENEDETECT_AVAILABLE = False


def detect_scene_cuts(
    video_path: Path | str,
    params: SceneDetectParams,
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[float]:
    """Return sorted scene cut timestamps in seconds."""
    if not SCENEDETECT_AVAILABLE:
        raise RuntimeError("PySceneDetect is not installed (`pip install scenedetect[opencv]`).")

    if progress_callback:
        progress_callback(5, "Initializing scene detector...")

    video = open_video(str(video_path))
    scene_manager = SceneManager()

    if params.use_auto_downscale:
        scene_manager.auto_downscale = True
    else:
        scene_manager.auto_downscale = False
        scene_manager.downscale = max(1, params.manual_downscale_factor)

    name = params.detector_name
    detector: Any
    if name == "HashDetector":
        detector = HashDetector(threshold=0.25)
    elif name == "AdaptiveDetector":
        detector = AdaptiveDetector()
    elif name == "HistogramDetector":
        detector = HistogramDetector()
    else:
        detector = ContentDetector(threshold=params.content_threshold)

    scene_manager.add_detector(detector)
    if progress_callback:
        progress_callback(25, f"Detecting scenes ({name})...")

    scene_manager.detect_scenes(video=video, show_progress=False, frame_skip=params.frame_skip)
    scene_list = scene_manager.get_scene_list()

    cuts = sorted({float(pair[0].get_seconds()) for idx, pair in enumerate(scene_list) if idx > 0})
    if progress_callback:
        progress_callback(100, f"Detected {len(cuts)} scene cut(s).")
    return cuts
