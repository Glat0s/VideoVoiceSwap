"""Unit tests for hidden persistent HF token, last-session restore, and Privacy Mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from videovoiceswap.audio.io import save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.ui.main_window import MainWindow


def _isolated_settings(tmp_path: Path, name: str = "prefs.ini") -> QSettings:
    return QSettings(str(tmp_path / name), QSettings.Format.IniFormat)


def test_hf_token_persists_across_restarts_while_staying_completely_hidden(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ini_path = tmp_path / "hf_prefs.ini"
    secret = "hf_super_secret_token_987654321"

    cfg1 = AppConfig()
    cfg1.hf_token = ""
    s1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    win1 = MainWindow(config=cfg1, settings=s1)
    qtbot.addWidget(win1)

    # User pastes token and commits it (via Save / Enter / Detect Speakers)
    win1.swap_tab.hf_token_edit.setText(secret)
    committed = win1.swap_tab.commit_typed_hf_token()
    assert committed == secret

    # Input field must immediately clear itself so nothing (not even dots) is shown on screen
    assert win1.swap_tab.hf_token_edit.text() == ""
    assert "hidden" in win1.swap_tab.hf_token_edit.placeholderText().lower()
    assert win1.swap_tab.get_hf_token() == secret
    assert secret not in win1.log_box.toPlainText()
    s1.sync()
    win1.close()

    # Stored file must not expose the literal raw token plaintext
    assert secret not in ini_path.read_text(encoding="utf-8", errors="ignore")

    # Simulate fresh app restart
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg2 = AppConfig()
    cfg2.hf_token = ""
    s2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    win2 = MainWindow(config=cfg2, settings=s2)
    qtbot.addWidget(win2)

    assert win2.swap_tab.hf_token_edit.text() == ""
    assert "hidden" in win2.swap_tab.hf_token_edit.placeholderText().lower()
    assert win2.swap_tab.get_hf_token() == secret

    # Clearing removes saved token permanently
    win2.swap_tab._on_clear_hf_token_clicked()
    assert win2.swap_tab.get_hf_token() == ""
    s2.sync()
    win2.close()

    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg3 = AppConfig()
    cfg3.hf_token = ""
    s3 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    win3 = MainWindow(config=cfg3, settings=s3)
    qtbot.addWidget(win3)
    assert win3.swap_tab.get_hf_token() == ""
    win3.close()


def test_last_files_persist_and_privacy_mode_hides_names_across_restarts(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    voice_path = save_audio(
        tmp_path / "private_target_voice_clip.wav",
        np.zeros(16000, dtype=np.float32),
        16000,
    )
    video_path = tmp_path / "private_source_video.mp4"
    video_path.write_bytes(b"dummy")
    out_dir = tmp_path / "private_output_folder"
    out_dir.mkdir()

    s1 = _isolated_settings(tmp_path, "session.ini")
    cfg1 = AppConfig()
    cfg1.hf_token = ""
    win1 = MainWindow(config=cfg1, settings=s1)
    qtbot.addWidget(win1)

    # Load target voice, set output dir, and record last video path
    assert win1._load_target_audio_path(voice_path, is_restore=False) is True
    win1.output_dir_path = out_dir
    win1.settings.setValue("output_dir", str(out_dir))
    win1.input_video_path = video_path
    win1.settings.setValue("last_video_path", str(video_path))
    win1._last_output_display_path = out_dir / "private_export.mp4"
    win1._refresh_file_display_labels()

    assert "private_target_voice_clip.wav" in win1.setup_panel.target_edit.text()
    assert "private_source_video.mp4" in win1.setup_panel.video_edit.text()

    # Toggle Privacy Mode ON -> all names, paths, and tooltips are masked immediately
    win1.setup_panel.privacy_btn.setChecked(True)
    assert "private_target_voice_clip" not in win1.setup_panel.target_edit.text()
    assert "private_target_voice_clip" not in win1.setup_panel.target_edit.toolTip()
    assert "private_source_video" not in win1.setup_panel.video_edit.text()
    assert "private_source_video" not in win1.setup_panel.video_edit.toolTip()
    assert "private_output_folder" not in win1.setup_panel.output_dir_edit.text()
    assert "private_export" not in win1.output_path_edit.text()
    assert "hidden" in win1.setup_panel.target_edit.text().lower()
    assert "hidden" in win1.setup_panel.video_edit.text().lower()

    # Toggle Privacy Mode OFF -> original names reappear cleanly
    win1.setup_panel.privacy_btn.setChecked(False)
    assert "private_target_voice_clip.wav" in win1.setup_panel.target_edit.text()

    # Re-enable Privacy Mode before closing so restart persistence is tested too
    win1.setup_panel.privacy_btn.setChecked(True)
    s1.sync()
    win1.close()

    # Fresh restart restores target voice, output folder, pending last video, and Privacy Mode
    s2 = _isolated_settings(tmp_path, "session.ini")
    cfg2 = AppConfig()
    cfg2.hf_token = ""
    win2 = MainWindow(config=cfg2, settings=s2)
    qtbot.addWidget(win2)

    assert win2.minimumSizeHint().height() <= 680
    assert win2.target_voice_path == voice_path
    assert win2.output_dir_path == out_dir
    assert win2.input_video_path == video_path
    assert win2._pending_restore_video_path == video_path
    assert win2.setup_panel.privacy_btn.isChecked() is True
    assert "private_target_voice_clip" not in win2.setup_panel.target_edit.text()
    assert "private_source_video" not in win2.setup_panel.video_edit.text()
    assert "private_output_folder" not in win2.setup_panel.output_dir_edit.text()
    assert "private_target_voice_clip" not in win2.log_box.toPlainText()

    # Clear remembered session wipes saved entries cleanly
    win2.clear_remembered_session()
    assert win2._pending_restore_video_path is None
    assert win2.settings.value("last_video_path", "") == ""
    assert win2.settings.value("last_target_voice_path", "") == ""
    assert win2.settings.value("output_dir", "") == ""
    win2.close()
