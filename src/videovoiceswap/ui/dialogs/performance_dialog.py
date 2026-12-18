"""Performance & Hardware Acceleration settings dialog."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.params import InferenceBackend, PerformanceConfig
from videovoiceswap.models.acceleration import detect_hardware_capabilities


class PerformanceDialog(QDialog):
    """Lets users inspect GPU/accelerator capabilities and tune inference backends."""

    clearVramRequested = Signal()

    def __init__(self, current: PerformanceConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Performance & Hardware Acceleration")
        self.setMinimumWidth(520)
        self._caps = detect_hardware_capabilities()
        self._build_ui(current)

    def _build_ui(self, cfg: PerformanceConfig) -> None:
        layout = QVBoxLayout(self)

        # Detected Hardware Info
        hw_group = QGroupBox("Detected Hardware & Accelerators")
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
        layout.addWidget(hw_group)

        # Acceleration Settings
        opt_group = QGroupBox("Inference Backend & Speed Options")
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
            "• PyTorch Fast: Recommended default — uses BF16, TF32, FlashAttention-2, and Batched CFG.\n"
            "• torch.compile: JIT-compiles graphs via Triton/Inductor (auto-falls back if Triton is absent).\n"
            "• ONNX Runtime (CUDA / TensorRT): Auto-exports Speech2RIR & BigVGAN to ONNX and runs on GPU/TensorRT "
            "(install optional `accel` extra: `uv sync --extra accel`)."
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

        self.bf16_cb = QCheckBox("Enable BF16 Mixed Precision (RTX 30/40/50 series)")
        self.bf16_cb.setChecked(cfg.enable_bf16)
        self.bf16_cb.setToolTip(
            "Uses native BFloat16 Tensor Cores for Seed-VC, Whisper, Speech2RIR, and Demucs.\n"
            "Cuts VRAM usage and speeds up inference without FP16 overflow artifacts."
        )
        opt_layout.addWidget(self.bf16_cb)

        self.tf32_cb = QCheckBox("Enable TF32 Matrix Math & cuDNN Auto-Tuner")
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
