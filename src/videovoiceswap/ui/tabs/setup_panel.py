"""Top setup & configuration panel (files, global config, VC params, scene detection)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.params import EnvironmentPreset, SceneDetectParams, VCParams


class SetupPanel(QWidget):
    """Top row containing Input Files on the left and tabbed configuration on the right."""

    selectVideoRequested = Signal()
    selectTargetAudioRequested = Signal()
    cleanTargetAudioRequested = Signal()
    selectOutputDirRequested = Signal()
    calculateRt60Requested = Signal()
    environmentChanged = Signal(EnvironmentPreset)

    def __init__(self, initial_hf_token: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(215)
        self._video_fps: float | None = None
        self._build_ui(initial_hf_token)
        self._connect_signals()

    def _build_ui(self, initial_hf_token: str) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # --- Left: Input Files ---
        files_group = QGroupBox("Project Files")
        files_layout = QVBoxLayout(files_group)

        vid_row = QHBoxLayout()
        self.video_edit = QLineEdit()
        self.video_edit.setReadOnly(True)
        self.video_edit.setPlaceholderText("No input video selected")
        self.video_btn = QPushButton("Select Video")
        vid_row.addWidget(self.video_edit, 1)
        vid_row.addWidget(self.video_btn)
        files_layout.addLayout(vid_row)

        tgt_row = QHBoxLayout()
        self.target_edit = QLineEdit()
        self.target_edit.setReadOnly(True)
        self.target_edit.setPlaceholderText("No target voice audio selected")
        self.target_btn = QPushButton("Select Target Audio")
        self.clean_target_btn = QPushButton("Clean Target")
        self.clean_target_btn.setEnabled(False)
        self.clean_target_btn.setToolTip(
            "Apply ClearVoice speech enhancement (MossFormer2_SE_48K) to the target voice."
        )
        tgt_row.addWidget(self.target_edit, 1)
        tgt_row.addWidget(self.target_btn)
        tgt_row.addWidget(self.clean_target_btn)
        files_layout.addLayout(tgt_row)

        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setReadOnly(True)
        self.output_dir_edit.setPlaceholderText("No output directory selected")
        self.output_dir_btn = QPushButton("Select Output Dir")
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.output_dir_btn)
        files_layout.addLayout(out_row)

        root.addWidget(files_group, 1)

        # --- Right: Tabbed Settings ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)

        self.tabs = QTabWidget()

        # Tab 0: Global Config (no longer hidden inside a collapsed checkbox!)
        global_tab = QWidget()
        global_grid = QGridLayout(global_tab)

        global_grid.addWidget(QLabel("Environment Preset:"), 0, 0)
        self.environment_combo = QComboBox()
        for preset in EnvironmentPreset:
            self.environment_combo.addItem(preset.value, preset)
        global_grid.addWidget(self.environment_combo, 0, 1)

        global_grid.addWidget(QLabel("Room Dim (X,Y,Z m):"), 0, 2)
        self.room_dim_edit = QLineEdit("6.0,4.0,2.8")
        global_grid.addWidget(self.room_dim_edit, 0, 3)

        self.calc_rt60_btn = QPushButton("Estimate Source RT60 (Fast)")
        global_grid.addWidget(self.calc_rt60_btn, 1, 0, 1, 2)

        global_grid.addWidget(QLabel("Estimated RT60 (s):"), 1, 2)
        self.rt60_display_edit = QLineEdit()
        self.rt60_display_edit.setReadOnly(True)
        self.rt60_display_edit.setPlaceholderText("N/A")
        global_grid.addWidget(self.rt60_display_edit, 1, 3)

        global_grid.addWidget(QLabel("HF Token (Diarization):"), 2, 0)
        self.hf_token_edit = QLineEdit(initial_hf_token)
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token_edit.setPlaceholderText("Loaded from .env HF_TOKEN or paste token here")
        global_grid.addWidget(self.hf_token_edit, 2, 1, 1, 3)

        self.tabs.addTab(global_tab, "Global Config")

        # Tab 1: Voice Conversion Params
        vc_tab = QWidget()
        vc_layout = QVBoxLayout(vc_tab)
        vc_grid = QGridLayout()

        vc_grid.addWidget(QLabel("Diffusion Steps:"), 0, 0)
        self.diffusion_slider = QSlider(Qt.Orientation.Horizontal)
        self.diffusion_slider.setRange(10, 100)
        self.diffusion_slider.setValue(25)
        self.diffusion_label = QLabel("25")
        vc_grid.addWidget(self.diffusion_slider, 0, 1)
        vc_grid.addWidget(self.diffusion_label, 0, 2)

        vc_grid.addWidget(QLabel("Length Adjust:"), 1, 0)
        self.length_slider = QSlider(Qt.Orientation.Horizontal)
        self.length_slider.setRange(50, 150)
        self.length_slider.setValue(100)
        self.length_label = QLabel("1.00")
        vc_grid.addWidget(self.length_slider, 1, 1)
        vc_grid.addWidget(self.length_label, 1, 2)

        vc_grid.addWidget(QLabel("CFG Rate:"), 2, 0)
        self.cfg_slider = QSlider(Qt.Orientation.Horizontal)
        self.cfg_slider.setRange(10, 200)
        self.cfg_slider.setValue(70)
        self.cfg_label = QLabel("0.70")
        vc_grid.addWidget(self.cfg_slider, 2, 1)
        vc_grid.addWidget(self.cfg_label, 2, 2)

        vc_grid.addWidget(QLabel("Pitch Shift (st):"), 3, 0)
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal)
        self.pitch_slider.setRange(-12, 12)
        self.pitch_slider.setValue(0)
        self.pitch_label = QLabel("0")
        vc_grid.addWidget(self.pitch_slider, 3, 1)
        vc_grid.addWidget(self.pitch_label, 3, 2)

        vc_layout.addLayout(vc_grid)

        f0_row = QHBoxLayout()
        self.f0_checkbox = QCheckBox("F0 Conditioned (Singing / 44kHz)")
        self.auto_f0_checkbox = QCheckBox("Auto Adjust F0")
        self.auto_f0_checkbox.setChecked(True)
        f0_row.addWidget(self.f0_checkbox)
        f0_row.addWidget(self.auto_f0_checkbox)
        vc_layout.addLayout(f0_row)

        self.tabs.addTab(vc_tab, "Voice Conversion")

        # Tab 2: Source Pre-process
        pre_tab = QWidget()
        pre_layout = QVBoxLayout(pre_tab)
        self.reduce_echo_checkbox = QCheckBox(
            "Reduce Source Echo (ClearVoice SE before Voice Conversion)"
        )
        pre_layout.addWidget(self.reduce_echo_checkbox)
        thr_row = QHBoxLayout()
        thr_row.addWidget(QLabel("RT60 Threshold (s):"))
        self.echo_rt60_threshold_edit = QLineEdit("0.7")
        thr_row.addWidget(self.echo_rt60_threshold_edit)
        pre_layout.addLayout(thr_row)
        pre_layout.addStretch(1)
        self.tabs.addTab(pre_tab, "Source Pre-process")

        # Tab 3: Scene Detection
        sd_tab = QWidget()
        sd_grid = QGridLayout(sd_tab)
        sd_grid.addWidget(QLabel("Detector:"), 0, 0)
        self.sd_detector_combo = QComboBox()
        self.sd_detector_combo.addItems(
            [
                "ContentDetector (Default)",
                "HashDetector (Faster)",
                "AdaptiveDetector",
                "HistogramDetector (Faster)",
            ]
        )
        sd_grid.addWidget(self.sd_detector_combo, 0, 1, 1, 2)

        self.sd_auto_downscale_cb = QCheckBox("Auto Downscale (Recommended)")
        self.sd_auto_downscale_cb.setChecked(True)
        sd_grid.addWidget(self.sd_auto_downscale_cb, 1, 0, 1, 2)

        self.sd_manual_downscale_edit = QLineEdit("1")
        sd_grid.addWidget(self.sd_manual_downscale_edit, 1, 2)

        sd_grid.addWidget(QLabel("Check 1 frame / (s):"), 2, 0)
        self.sd_interval_edit = QLineEdit("0.5")
        val = QDoubleValidator(0.01, 3600.0, 2)
        val.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.sd_interval_edit.setValidator(val)
        sd_grid.addWidget(self.sd_interval_edit, 2, 1)
        self.sd_frame_skip_label = QLabel("Skip: 0 frames")
        sd_grid.addWidget(self.sd_frame_skip_label, 2, 2)

        sd_grid.addWidget(QLabel("Content Threshold:"), 3, 0)
        self.sd_threshold_edit = QLineEdit("27.0")
        sd_grid.addWidget(self.sd_threshold_edit, 3, 1, 1, 2)
        self.tabs.addTab(sd_tab, "Scene Detection")

        scroll.setWidget(self.tabs)
        root.addWidget(scroll, 2)

    def _connect_signals(self) -> None:
        self.video_btn.clicked.connect(self.selectVideoRequested)
        self.target_btn.clicked.connect(self.selectTargetAudioRequested)
        self.clean_target_btn.clicked.connect(self.cleanTargetAudioRequested)
        self.output_dir_btn.clicked.connect(self.selectOutputDirRequested)
        self.calc_rt60_btn.clicked.connect(self.calculateRt60Requested)

        self.diffusion_slider.valueChanged.connect(lambda v: self.diffusion_label.setText(str(v)))
        self.length_slider.valueChanged.connect(
            lambda v: self.length_label.setText(f"{v / 100.0:.2f}")
        )
        self.cfg_slider.valueChanged.connect(lambda v: self.cfg_label.setText(f"{v / 100.0:.2f}"))
        self.pitch_slider.valueChanged.connect(lambda v: self.pitch_label.setText(str(v)))
        self.sd_interval_edit.textChanged.connect(self._recalc_frame_skip)
        self.environment_combo.currentIndexChanged.connect(self._on_env_changed)

    def _on_env_changed(self) -> None:
        preset = self.current_environment()
        dims = preset.default_room_dim
        self.room_dim_edit.setText(",".join(f"{d:g}" for d in dims))
        self.environmentChanged.emit(preset)

    def set_video_fps(self, fps: float | None) -> None:
        self._video_fps = fps
        self._recalc_frame_skip()

    def _recalc_frame_skip(self) -> None:
        skip = self.calculated_frame_skip()
        if self._video_fps is None or self._video_fps <= 0:
            self.sd_frame_skip_label.setText("Skip: N/A (no FPS)")
        else:
            self.sd_frame_skip_label.setText(f"Skip: {skip} frames")

    def calculated_frame_skip(self) -> int:
        if self._video_fps is None or self._video_fps <= 0:
            return 0
        try:
            sec = float(self.sd_interval_edit.text().strip())
            if sec <= 0:
                return 0
            return max(0, round(self._video_fps * sec) - 1)
        except ValueError:
            return 0

    def current_environment(self) -> EnvironmentPreset:
        data = self.environment_combo.currentData()
        if data is None:
            return EnvironmentPreset.LIVING_ROOM
        try:
            return EnvironmentPreset(data)
        except ValueError:
            return EnvironmentPreset.LIVING_ROOM

    def parse_room_dim(self) -> list[float]:
        dims = [float(x.strip()) for x in self.room_dim_edit.text().split(",")]
        if len(dims) != 3 or not all(d > 0 for d in dims):
            raise ValueError("Room dimensions must be three positive comma-separated numbers.")
        return dims

    def get_vc_params(self) -> VCParams:
        try:
            thr = float(self.echo_rt60_threshold_edit.text())
        except ValueError:
            thr = 0.7
        return VCParams(
            diffusion_steps=self.diffusion_slider.value(),
            length_adjust=self.length_slider.value() / 100.0,
            inference_cfg_rate=self.cfg_slider.value() / 100.0,
            f0_condition=self.f0_checkbox.isChecked(),
            auto_f0_adjust=self.auto_f0_checkbox.isChecked(),
            pitch_shift=self.pitch_slider.value(),
            reduce_source_echo=self.reduce_echo_checkbox.isChecked(),
            source_echo_rt60_threshold=thr,
        )

    def set_vc_params(self, params: VCParams) -> None:
        self.diffusion_slider.setValue(params.diffusion_steps)
        self.length_slider.setValue(int(round(params.length_adjust * 100)))
        self.cfg_slider.setValue(int(round(params.inference_cfg_rate * 100)))
        self.pitch_slider.setValue(params.pitch_shift)
        self.f0_checkbox.setChecked(params.f0_condition)
        self.auto_f0_checkbox.setChecked(params.auto_f0_adjust)
        self.reduce_echo_checkbox.setChecked(params.reduce_source_echo)
        self.echo_rt60_threshold_edit.setText(str(params.source_echo_rt60_threshold))

    def get_scene_detect_params(self) -> SceneDetectParams:
        detector = self.sd_detector_combo.currentText().split(" ")[0]
        try:
            manual_ds = max(1, int(self.sd_manual_downscale_edit.text()))
        except ValueError:
            manual_ds = 1
        try:
            threshold = float(self.sd_threshold_edit.text())
        except ValueError:
            threshold = 27.0
        return SceneDetectParams(
            detector_name=detector,
            content_threshold=threshold,
            use_auto_downscale=self.sd_auto_downscale_cb.isChecked(),
            manual_downscale_factor=manual_ds,
            frame_skip=self.calculated_frame_skip(),
        )
