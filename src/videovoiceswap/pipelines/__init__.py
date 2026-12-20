"""End-to-end processing pipelines (framework-independent and cancellable)."""

from videovoiceswap.pipelines.auto_pipeline import (
    AutoPipelineResult,
    run_one_click_auto_pipeline,
)
from videovoiceswap.pipelines.auto_rir import (
    AutoRirResult,
    build_segment_bounds,
    run_adaptive_auto_rir_pipeline,
    run_auto_rir_pipeline,
    run_global_s2r_pipeline,
)
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import (
    PreviewResult,
    Step2PreviewBundle,
    render_segment_preview,
    run_acoustics_and_preview_pipeline,
    run_full_preview_pipeline,
)
from videovoiceswap.pipelines.voice_swap import VoiceSwapResult, run_voice_swap_pipeline

__all__ = [
    "AutoPipelineResult",
    "AutoRirResult",
    "PreviewResult",
    "Step2PreviewBundle",
    "VoiceSwapResult",
    "build_segment_bounds",
    "render_segment_preview",
    "run_acoustics_and_preview_pipeline",
    "run_adaptive_auto_rir_pipeline",
    "run_auto_rir_pipeline",
    "run_final_export_pipeline",
    "run_full_preview_pipeline",
    "run_global_s2r_pipeline",
    "run_one_click_auto_pipeline",
    "run_voice_swap_pipeline",
]
