"""Settings dialog for Hardware Acceleration (GPU/ONNX/TensorRT) and Automation Preferences."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.params import AutomationConfig, InferenceBackend, PerformanceConfig
from videovoiceswap.models.acceleration import detect_hardware_capabilities


class PerformanceDialog(QDialog):
    """Unified studio preferences: Hardware/Engine acceleration + Automation & Workflow toggles."""

    clearVramRequested = Signal()

    def __init__(
        self,
        current: PerformanceConfig,
        automation: AutomationConfig | None = None,
        *,
        initial_tab: int = 0,
        trt_cache_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Studio Settings — Hardware & Automation")
        self.setMinimumWidth(560)
        self._caps = detect_hardware_capabilities()
        self._trt_cache_dir = trt_cache_dir
        self._build_ui(current, automation or AutomationConfig(), initial_tab=initial_tab)

    def _build_ui(
        self,
        cfg: PerformanceConfig,
        auto_cfg: AutomationConfig,
        *,
        initial_tab: int = 0,
    ) -> None:
        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_hardware_tab(cfg), "Hardware && Engine")
        self.tabs.addTab(self._build_automation_tab(auto_cfg), "Automation && Workflow")
        self.tabs.setCurrentIndex(1 if initial_tab == 1 else 0)
        layout.addWidget(self.tabs)

        # Bottom actions
        bottom_row = QHBoxLayout()
        self.clear_vram_btn = QPushButton("Free GPU VRAM Now")
        self.clear_vram_btn.setToolTip(
            "Unloads cached ML models and calls torch.cuda.empty_cache()."
        )
        self.clear_vram_btn.clicked.connect(self.clearVramRequested)
        bottom_row.addWidget(self.clear_vram_btn)
        bottom_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom_row.addWidget(buttons)
        layout.addLayout(bottom_row)

    def _build_hardware_tab(self, cfg: PerformanceConfig) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Detected Hardware Info
        hw_group = QGroupBox("Detected Hardware && Accelerators")
        hw_form = QFormLayout(hw_group)
        cc_str = (
            f"SM {self._caps.compute_capability[0]}.{self._caps.compute_capability[1]}"
            if self._caps.compute_capability
            else "N/A"
        )
        hw_form.addRow("GPU:", QLabel(f"{self._caps.gpu_name} ({cc_str})"))
        hw_form.addRow("CUDA Runtime:", QLabel(self._caps.cuda_version))
        hw_form.addRow(
            "GPU VRAM:",
            QLabel(
                f"{self._caps.vram_used_gb:.2f} GB / {self._caps.vram_total_gb:.2f} GB"
                if self._caps.cuda_available
                else "CPU Mode"
            ),
        )
        hw_form.addRow(
            "Tensor Cores:",
            QLabel(
                f"BF16: {'Yes' if self._caps.bf16_supported else 'No'}  ·  "
                f"FlashAttention-2 SDPA: {'Yes' if self._caps.flash_sdp_available else 'No'}"
            ),
        )
        trt_str = (
            f"TensorRT {self._caps.tensorrt_version} (Ready)"
            if self._caps.tensorrt_version
            else "Not installed (`uv sync` installs tensorrt-cu13)"
        )
        hw_form.addRow("TensorRT:", QLabel(trt_str))
        ort_str = (
            ", ".join(self._caps.ort_providers)
            if self._caps.ort_providers
            else "Not installed (`uv sync --extra accel`)"
        )
        hw_form.addRow("ONNX Runtime:", QLabel(ort_str))
        hw_form.addRow(
            "Compilers:",
            QLabel(
                f"Triton (torch.compile): {'Yes' if self._caps.triton_available else 'No'}  ·  "
                f"Ninja (BigVGAN CUDA): {'Yes' if self._caps.ninja_available else 'No'}"
            ),
        )
        if self._trt_cache_dir is not None:
            trt_row = QHBoxLayout()
            self.trt_cache_label = QLabel()
            self.trt_cache_label.setToolTip(
                f"Permanent TensorRT engine cache folder:\n{self._trt_cache_dir}\n"
                "Compiled engines are saved here once and reloaded rapidly on future runs."
            )
            self._refresh_trt_cache_label()
            open_trt_btn = QPushButton("Open")
            open_trt_btn.setToolTip("Open the permanent TensorRT engines folder in file explorer.")
            open_trt_btn.clicked.connect(self._open_trt_cache_dir)
            clear_trt_btn = QPushButton("Clear")
            clear_trt_btn.setToolTip(
                "Delete cached TensorRT engines (use after GPU or driver upgrades)."
            )
            clear_trt_btn.clicked.connect(self._clear_trt_cache_dir)
            trt_row.addWidget(self.trt_cache_label, 1)
            trt_row.addWidget(open_trt_btn)
            trt_row.addWidget(clear_trt_btn)
            hw_form.addRow("TRT Engine Cache:", trt_row)
        layout.addWidget(hw_group)

        # Acceleration Settings
        opt_group = QGroupBox("Inference Backend && Speed Options")
        opt_layout = QVBoxLayout(opt_group)

        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("Inference Backend:"))
        self.backend_combo = QComboBox()
        for backend in InferenceBackend:
            self.backend_combo.addItem(backend.display_name, backend.value)
        idx = self.backend_combo.findData(cfg.backend.value)
        if idx >= 0:
            self.backend_combo.setCurrentIndex(idx)
        self.backend_combo.setToolTip(
            "Choose how neural models execute on your GPU:\n"
            "• PyTorch Fast: Recommended default — uses FP16, TF32, FlashAttention-2, CUDA Graphs, and Batched CFG.\n"
            "• torch.compile: JIT-compiles graphs via Triton/Inductor (auto-falls back if Triton is absent).\n"
            "• ONNX Runtime (CUDA / TensorRT): Accelerates Speech2RIR via ONNX/TensorRT while keeping BigVGAN "
            "vocoders strictly in PyTorch FP32 for distortion-free studio audio fidelity."
        )
        backend_row.addWidget(self.backend_combo, 1)
        opt_layout.addLayout(backend_row)

        self.batched_cfg_cb = QCheckBox("Enable Batched CFG for Seed-VC (~4× faster diffusion)")
        self.batched_cfg_cb.setChecked(cfg.enable_batched_cfg)
        self.batched_cfg_cb.setToolTip(
            "Runs conditional and unconditional Classifier-Free Guidance passes together in one GPU batch.\n"
            "Significantly faster with identical audio quality (recommended: ON)."
        )
        opt_layout.addWidget(self.batched_cfg_cb)

        self.bf16_cb = QCheckBox("Use BF16 instead of FP16 Mixed Precision (opt-in)")
        self.bf16_cb.setChecked(cfg.enable_bf16)
        self.bf16_cb.setToolTip(
            "Leave unchecked (FP16 default) for 8× higher Whisper & Seed-VC DiT mantissa precision "
            "at the same RTX Tensor Core speed.\n"
            "Enable BF16 only if you encounter FP16 overflow on unusual inputs."
        )
        opt_layout.addWidget(self.bf16_cb)

        self.tf32_cb = QCheckBox("Enable TF32 Matrix Math && cuDNN Auto-Tuner")
        self.tf32_cb.setChecked(cfg.enable_tf32 and cfg.enable_cudnn_benchmark)
        self.tf32_cb.setToolTip(
            "Enables NVIDIA TensorFloat-32 precision and cuDNN convolution benchmarking for maximum throughput."
        )
        opt_layout.addWidget(self.tf32_cb)

        self.bigvgan_kernel_cb = QCheckBox(
            "Compile BigVGAN Fused CUDA Kernel (requires Ninja + C++ build tools)"
        )
        self.bigvgan_kernel_cb.setChecked(cfg.enable_bigvgan_cuda_kernel)
        self.bigvgan_kernel_cb.setToolTip(
            "Compiles NVIDIA's fused anti-aliased Snake CUDA kernel specifically for your GPU architecture.\n"
            "First run compiles once (~30s); automatically falls back to PyTorch if build tools are missing."
        )
        opt_layout.addWidget(self.bigvgan_kernel_cb)

        cpu_row = QHBoxLayout()
        cpu_row.addWidget(QLabel("Parallel CPU Threads (Pedalboard / RT60):"))
        self.cpu_threads_spin = QSpinBox()
        self.cpu_threads_spin.setRange(1, 32)
        self.cpu_threads_spin.setValue(cfg.cpu_threads)
        self.cpu_threads_spin.setToolTip(
            "Number of CPU threads used for parallel multi-segment Pedalboard RIR/FX rendering and BlindRT60."
        )
        cpu_row.addWidget(self.cpu_threads_spin)
        cpu_row.addStretch(1)
        opt_layout.addLayout(cpu_row)

        layout.addWidget(opt_group)
        layout.addStretch(1)
        return tab

    def _build_automation_tab(self, auto_cfg: AutomationConfig) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Group 1: On Video Load
        load_group = QGroupBox("When Loading a Source Video")
        load_layout = QVBoxLayout(load_group)

        self.auto_rt60_cb = QCheckBox("Auto-estimate source room RT60 on video load (Fast GPU MLE)")
        self.auto_rt60_cb.setChecked(auto_cfg.auto_estimate_rt60_on_load)
        self.auto_rt60_cb.setToolTip(
            "Runs fast vectorized GPU/CPU RT60 estimation (~5 ms) when opening a video so Step 2 "
            "immediately shows your room acoustic status.\n"
            "Disable if you prefer zero analysis on video load."
        )
        load_layout.addWidget(self.auto_rt60_cb)

        self.auto_mark_full_cb = QCheckBox("Auto-mark full video audio for voice swap on load")
        self.auto_mark_full_cb.setChecked(auto_cfg.auto_mark_full_audio_on_load)
        self.auto_mark_full_cb.setToolTip(
            "Automatically adds a 'Full Audio (Auto)' segment when a video is loaded so you can swap immediately.\n"
            "Disable if you prefer to draw manual markers or run Speaker Diarization from an empty list."
        )
        load_layout.addWidget(self.auto_mark_full_cb)

        self.remember_last_files_cb = QCheckBox(
            "Remember last source video, target voice, and output folder on startup"
        )
        self.remember_last_files_cb.setChecked(auto_cfg.remember_last_files)
        self.remember_last_files_cb.setToolTip(
            "Automatically restores your last Target Voice, Output Folder, and Source Video when reopening "
            "the app (as long as those files still exist on disk)."
        )
        load_layout.addWidget(self.remember_last_files_cb)

        self.privacy_mask_paths_cb = QCheckBox(
            "Privacy Mode: hide video, target voice, and folder names in the UI"
        )
        self.privacy_mask_paths_cb.setChecked(auto_cfg.privacy_mask_paths)
        self.privacy_mask_paths_cb.setToolTip(
            "Masks file names and paths in Project Files, the output bar, and status logs so you can "
            "keep your last video/voice loaded while sharing screenshots or recording your screen.\n"
            "(Saved Hugging Face tokens are always kept hidden automatically.)"
        )
        load_layout.addWidget(self.privacy_mask_paths_cb)
        layout.addWidget(load_group)

        # Group 2: Voice Conversion & Audio Cleanup Defaults
        vc_group = QGroupBox("Automatic Audio Quality Processing")
        vc_layout = QVBoxLayout(vc_group)

        self.auto_clean_target_cb = QCheckBox(
            "Auto-clean target reference voice noise (ClearVoice SE)"
        )
        self.auto_clean_target_cb.setChecked(auto_cfg.auto_clean_target_voice)
        self.auto_clean_target_cb.setToolTip(
            "Automatically enhances the target voice reference clip before swapping in One-Click Auto Pipeline."
        )
        vc_layout.addWidget(self.auto_clean_target_cb)

        self.auto_reduce_echo_cb = QCheckBox(
            "Auto-reduce heavy source echo before Seed-VC (ClearVoice SE)"
        )
        self.auto_reduce_echo_cb.setChecked(auto_cfg.auto_reduce_source_echo)
        self.auto_reduce_echo_cb.setToolTip(
            "Automatically dereverberates heavily echoing source segments (RT60 > threshold) before voice conversion."
        )
        vc_layout.addWidget(self.auto_reduce_echo_cb)

        self.auto_match_loudness_cb = QCheckBox("Auto-match original segment loudness (RMS)")
        self.auto_match_loudness_cb.setChecked(auto_cfg.auto_match_loudness)
        self.auto_match_loudness_cb.setToolTip(
            "Automatically matches swapped dialogue RMS loudness to the original video dialogue."
        )
        vc_layout.addWidget(self.auto_match_loudness_cb)
        layout.addWidget(vc_group)

        # Group 3: Pipeline & UI Workflow Automation
        wf_group = QGroupBox("One-Click Pipeline && UI Workflow")
        wf_layout = QVBoxLayout(wf_group)

        self.auto_scenes_cb = QCheckBox(
            "Auto-detect video scene cuts during One-Click Auto Pipeline"
        )
        self.auto_scenes_cb.setChecked(auto_cfg.auto_detect_scenes_in_auto_pipeline)
        self.auto_scenes_cb.setToolTip(
            "Runs PySceneDetect automatically in One-Click Auto Process to match acoustics per camera cut.\n"
            "Disable to skip scene scanning and use fixed 20s segments instead."
        )
        wf_layout.addWidget(self.auto_scenes_cb)

        self.auto_acoustics_cb = QCheckBox(
            "Auto-match room acoustics (Adaptive RT60 + Speech2RIR) in One-Click Auto Pipeline"
        )
        self.auto_acoustics_cb.setChecked(auto_cfg.auto_match_acoustics_in_auto_pipeline)
        self.auto_acoustics_cb.setToolTip(
            "Runs Adaptive Acoustic Shift Tracking + calibrated Speech2RIR automatically in One-Click "
            "Auto Process to blend converted vocals smoothly into the room.\n"
            "Disable to skip RIR estimation and export dry swapped vocals directly."
        )
        wf_layout.addWidget(self.auto_acoustics_cb)

        self.auto_acoustics_after_swap_cb = QCheckBox(
            "Auto-match room acoustics right after Step 1 Voice Swap finishes (Recommended)"
        )
        self.auto_acoustics_after_swap_cb.setChecked(auto_cfg.auto_match_acoustics_after_swap)
        self.auto_acoustics_after_swap_cb.setToolTip(
            "When you finish Step 1 (Swap Voice), automatically runs fast Adaptive Room Acoustics "
            "Tracking in Step 2 so the RT60(t) curve and matched acoustic zones are ready immediately."
        )
        wf_layout.addWidget(self.auto_acoustics_after_swap_cb)

        self.auto_advance_tabs_cb = QCheckBox(
            "Auto-switch to the next workflow tab when a step completes"
        )
        self.auto_advance_tabs_cb.setChecked(auto_cfg.auto_advance_tabs)
        self.auto_advance_tabs_cb.setToolTip(
            "Automatically advances from Step 1 → Step 2 → Step 3 as each stage finishes."
        )
        wf_layout.addWidget(self.auto_advance_tabs_cb)

        self.auto_unload_models_cb = QCheckBox(
            "Auto-unload GPU models after each task finishes (saves VRAM)"
        )
        self.auto_unload_models_cb.setChecked(auto_cfg.auto_unload_models)
        self.auto_unload_models_cb.setToolTip(
            "Frees GPU VRAM immediately after each step completes.\n"
            "Keep unchecked on high-VRAM GPUs (e.g. 24 GB RTX 4090) so models stay warm for fast re-runs."
        )
        wf_layout.addWidget(self.auto_unload_models_cb)
        layout.addWidget(wf_group)

        # Quick bulk preset buttons
        quick_row = QHBoxLayout()
        enable_all_btn = QPushButton("Enable Recommended Auto")
        enable_all_btn.setToolTip("Turn on all recommended automatic quality & workflow features.")
        enable_all_btn.clicked.connect(lambda: self._apply_auto_preset(True))

        disable_all_btn = QPushButton("Disable All Auto (Manual Mode)")
        disable_all_btn.setToolTip(
            "Turn off all automatic analysis, auto-marking, auto-cleanup, and auto tab switching."
        )
        disable_all_btn.clicked.connect(lambda: self._apply_auto_preset(False))

        quick_row.addWidget(enable_all_btn)
        quick_row.addWidget(disable_all_btn)
        quick_row.addStretch(1)
        layout.addLayout(quick_row)
        layout.addStretch(1)
        return tab

    def _refresh_trt_cache_label(self) -> None:
        if self._trt_cache_dir is None:
            return
        engines = (
            list(self._trt_cache_dir.rglob("*.engine")) if self._trt_cache_dir.exists() else []
        )
        total_mb = sum(f.stat().st_size for f in engines if f.is_file()) / (1024 * 1024)
        if engines:
            self.trt_cache_label.setText(
                f"{self._trt_cache_dir.name}/ ({len(engines)} engine(s), {total_mb:.0f} MB)"
            )
        else:
            self.trt_cache_label.setText(f"{self._trt_cache_dir.name}/ (Empty — cached on 1st run)")

    def _open_trt_cache_dir(self) -> None:
        if self._trt_cache_dir is not None:
            self._trt_cache_dir.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._trt_cache_dir)))

    def _clear_trt_cache_dir(self) -> None:
        if self._trt_cache_dir is None or not self._trt_cache_dir.exists():
            return
        reply = QMessageBox.question(
            self,
            "Clear TensorRT Engine Cache",
            f"Delete all cached TensorRT engines in:\n{self._trt_cache_dir}?\n\n"
            "They will be automatically rebuilt on the next TensorRT run.",
        )
        if reply == QMessageBox.StandardButton.Yes:
            shutil.rmtree(self._trt_cache_dir, ignore_errors=True)
            self._trt_cache_dir.mkdir(parents=True, exist_ok=True)
            self._refresh_trt_cache_label()

    def _apply_auto_preset(self, enabled: bool) -> None:
        for cb in (
            self.auto_rt60_cb,
            self.auto_mark_full_cb,
            self.auto_clean_target_cb,
            self.auto_reduce_echo_cb,
            self.auto_match_loudness_cb,
            self.auto_scenes_cb,
            self.auto_acoustics_cb,
            self.auto_acoustics_after_swap_cb,
            self.auto_advance_tabs_cb,
        ):
            cb.setChecked(enabled)

    def get_config(self) -> PerformanceConfig:
        raw = self.backend_combo.currentData()
        try:
            backend = InferenceBackend(raw)
        except ValueError:
            backend = InferenceBackend.PYTORCH_FAST
        return PerformanceConfig(
            backend=backend,
            enable_tf32=self.tf32_cb.isChecked(),
            enable_cudnn_benchmark=self.tf32_cb.isChecked(),
            enable_bf16=self.bf16_cb.isChecked(),
            enable_batched_cfg=self.batched_cfg_cb.isChecked(),
            enable_bigvgan_cuda_kernel=self.bigvgan_kernel_cb.isChecked(),
            cpu_threads=self.cpu_threads_spin.value(),
        )

    def get_automation_config(self) -> AutomationConfig:
        return AutomationConfig(
            auto_estimate_rt60_on_load=self.auto_rt60_cb.isChecked(),
            auto_mark_full_audio_on_load=self.auto_mark_full_cb.isChecked(),
            auto_clean_target_voice=self.auto_clean_target_cb.isChecked(),
            auto_detect_scenes_in_auto_pipeline=self.auto_scenes_cb.isChecked(),
            auto_match_acoustics_in_auto_pipeline=self.auto_acoustics_cb.isChecked(),
            auto_match_acoustics_after_swap=self.auto_acoustics_after_swap_cb.isChecked(),
            auto_reduce_source_echo=self.auto_reduce_echo_cb.isChecked(),
            auto_match_loudness=self.auto_match_loudness_cb.isChecked(),
            auto_advance_tabs=self.auto_advance_tabs_cb.isChecked(),
            auto_unload_models=self.auto_unload_models_cb.isChecked(),
            remember_last_files=self.remember_last_files_cb.isChecked(),
            privacy_mask_paths=self.privacy_mask_paths_cb.isChecked(),
        )
