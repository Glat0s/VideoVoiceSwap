"""Unit tests for domain dataclasses and .vvs.json project serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from videovoiceswap.domain import (
    AutomationConfig,
    DemucsParams,
    EnvironmentPreset,
    ProjectState,
    RirMarker,
    RirMode,
    SegmentEffects,
    SimulatedRirParams,
    VCParams,
    VoiceMarker,
)


def test_voice_marker_normalizes_reversed_bounds() -> None:
    m = VoiceMarker(start_s=5.0, end_s=2.0, label="Manual")
    assert m.start_s == 2.0
    assert m.end_s == 5.0
    assert m.duration_s == pytest.approx(3.0)


def test_simulated_rir_validation() -> None:
    SimulatedRirParams(rt60=0.4, room_dim=[5.0, 4.0, 3.0]).validate()
    with pytest.raises(ValueError):
        SimulatedRirParams(rt60=0.0, room_dim=[5.0, 4.0, 3.0]).validate()
    with pytest.raises(ValueError):
        SimulatedRirParams(rt60=0.5, room_dim=[5.0, -1.0, 3.0]).validate()


def test_project_state_roundtrip_json(tmp_path: Path) -> None:
    state = ProjectState(
        input_video_path="clip.mp4",
        target_voice_path="target.wav",
        output_dir_path="out",
        environment=EnvironmentPreset.STUDIO,
        default_room_dim=[4.0, 3.5, 2.6],
        estimated_source_rt60=0.42,
        use_global_speech2rir=False,
        scene_cuts_s=[3.5, 10.2],
        vc_params=VCParams(diffusion_steps=35, f0_condition=True, pitch_shift=-2),
        demucs_params=DemucsParams(enabled=True, background_volume_ratio=0.45),
        voice_markers=[VoiceMarker(1.0, 4.5, "Speaker: SPEAKER_00")],
        rir_markers=[
            RirMarker(
                start_s=0.0,
                end_s=5.0,
                mode=RirMode.SIMULATED,
                simulated_rir=SimulatedRirParams(rt60=0.6, room_dim=[6.0, 4.0, 2.8]),
                effects=SegmentEffects(volume_db=1.5, highpass_enabled=True, highpass_hz=90.0),
            )
        ],
    )
    proj_file = tmp_path / "session.vvs.json"
    state.save(proj_file)
    loaded = ProjectState.load(proj_file)

    assert loaded.environment == EnvironmentPreset.STUDIO
    assert loaded.vc_params.diffusion_steps == 35
    assert loaded.vc_params.f0_condition is True
    assert loaded.demucs_params.enabled is True
    assert len(loaded.voice_markers) == 1
    assert loaded.rir_markers[0].mode == RirMode.SIMULATED
    assert loaded.rir_markers[0].effects.highpass_enabled is True


def test_automation_config_roundtrip() -> None:
    cfg = AutomationConfig(
        auto_estimate_rt60_on_load=False,
        auto_mark_full_audio_on_load=False,
        auto_unload_models=True,
    )
    restored = AutomationConfig.from_dict(cfg.to_dict())
    assert restored == cfg
