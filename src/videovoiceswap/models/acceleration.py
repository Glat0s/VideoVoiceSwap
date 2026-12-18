"""Hardware detection, CUDA/TF32 tuning, torch.compile, and ONNX Runtime / TensorRT helpers."""

from __future__ import annotations

import ctypes.util
import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from videovoiceswap.domain.params import InferenceBackend, PerformanceConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HardwareCapabilities:
    """Snapshot of detected GPU/CPU and optional accelerator libraries."""

    cuda_available: bool
    gpu_name: str
    cuda_version: str
    compute_capability: tuple[int, int] | None
    bf16_supported: bool
    flash_sdp_available: bool
    triton_available: bool
    ninja_available: bool
    onnx_available: bool
    ort_providers: tuple[str, ...]
    vram_total_gb: float
    vram_used_gb: float


def detect_hardware_capabilities() -> HardwareCapabilities:
    """Inspect active GPU, CUDA runtime, and optional accelerator packages."""
    cuda_ok = torch.cuda.is_available()
    gpu_name = "CPU Only"
    cuda_ver = "N/A"
    cc: tuple[int, int] | None = None
    bf16 = False
    flash_sdp = False
    vram_total = 0.0
    vram_used = 0.0

    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        cuda_ver = str(torch.version.cuda or "Unknown")
        cc = torch.cuda.get_device_capability(0)
        bf16 = bool(torch.cuda.is_bf16_supported())
        flash_sdp = bool(torch.backends.cuda.flash_sdp_enabled())
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total = total_b / (1024**3)
            vram_used = (total_b - free_b) / (1024**3)
        except Exception:
            pass

    triton_ok = importlib.util.find_spec("triton") is not None
    ninja_ok = importlib.util.find_spec("ninja") is not None
    onnx_ok = importlib.util.find_spec("onnx") is not None

    ort_providers: tuple[str, ...] = ()
    if importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            ort_providers = tuple(ort.get_available_providers())
        except Exception:
            ort_providers = ()

    return HardwareCapabilities(
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        cuda_version=cuda_ver,
        compute_capability=cc,
        bf16_supported=bf16,
        flash_sdp_available=flash_sdp,
        triton_available=triton_ok,
        ninja_available=ninja_ok,
        onnx_available=onnx_ok,
        ort_providers=ort_providers,
        vram_total_gb=vram_total,
        vram_used_gb=vram_used,
    )


def get_vram_usage_gb() -> tuple[float, float] | None:
    """Return `(used_gb, total_gb)` on GPU 0, or `None` on CPU."""
    if not torch.cuda.is_available():
        return None
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return (total_b - free_b) / (1024**3), total_b / (1024**3)
    except Exception:
        return None


def configure_torch_acceleration(perf: PerformanceConfig) -> None:
    """Apply TF32, cuDNN benchmark, and Flash/Mem-Efficient SDPA optimizations."""
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = perf.enable_tf32
        torch.backends.cudnn.allow_tf32 = perf.enable_tf32
        torch.set_float32_matmul_precision("high" if perf.enable_tf32 else "highest")
        torch.backends.cudnn.benchmark = perf.enable_cudnn_benchmark
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        logger.info(
            "CUDA acceleration configured (TF32=%s, cuDNN_benchmark=%s, BF16=%s, backend=%s)",
            perf.enable_tf32,
            perf.enable_cudnn_benchmark,
            perf.enable_bf16,
            perf.backend.value,
        )
    except Exception as exc:
        logger.warning("Could not apply all CUDA acceleration flags: %s", exc)


def get_autocast_dtype(device: torch.device, perf: PerformanceConfig) -> torch.dtype:
    """Return the optimal mixed-precision dtype for `device`."""
    if device.type != "cuda":
        return torch.float32
    if perf.enable_bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def maybe_compile_module(
    module: nn.Module,
    perf: PerformanceConfig,
    *,
    name: str = "model",
) -> nn.Module:
    """Compile a PyTorch module with `torch.compile` when selected and supported."""
    if perf.backend != InferenceBackend.TORCH_COMPILE:
        return module
    if not torch.cuda.is_available():
        return module
    if importlib.util.find_spec("triton") is None:
        logger.info(
            "Skipping torch.compile for %s: Triton is not installed; using PyTorch Fast eager.",
            name,
        )
        return module
    try:
        compiled = torch.compile(module, mode="reduce-overhead")
        logger.info("Compiled %s with torch.compile (reduce-overhead).", name)
        return compiled  # type: ignore[return-value]
    except Exception as exc:
        logger.warning("torch.compile failed for %s (%s); falling back to eager.", name, exc)
        return module


def _is_tensorrt_runtime_available() -> bool:
    """Return True if TensorRT native libraries (nvinfer) or Python packages are present."""
    if (
        importlib.util.find_spec("tensorrt") is not None
        or importlib.util.find_spec("tensorrt_libs") is not None
    ):
        return True
    return (
        ctypes.util.find_library("nvinfer_10") is not None
        or ctypes.util.find_library("nvinfer") is not None
    )


class OnnxSessionWrapper:
    """Optional ONNX Runtime (TensorRT / CUDA EP) inference wrapper with cached export."""

    def __init__(self, session: Any, input_name: str, output_name: str, provider: str) -> None:
        self._session = session
        self.input_name = input_name
        self.output_name = output_name
        self.active_provider = provider

    @classmethod
    def from_torch_model(
        cls,
        model: nn.Module,
        example_input: torch.Tensor,
        onnx_path: Path,
        *,
        use_tensorrt: bool = False,
        trt_cache_dir: Path | None = None,
        dynamic_axes: dict[str, dict[int, str]] | None = None,
    ) -> OnnxSessionWrapper | None:
        """Export `model` to `onnx_path` if needed and create an ORT GPU session."""
        if (
            importlib.util.find_spec("onnx") is None
            or importlib.util.find_spec("onnxruntime") is None
        ):
            logger.info("ONNX / onnxruntime not installed; skipping ONNX acceleration.")
            return None

        import onnxruntime as ort

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        if not onnx_path.exists():
            was_device = next(model.parameters()).device
            try:
                model_cpu = model.to("cpu").eval()
                with torch.inference_mode():
                    torch.onnx.export(
                        model_cpu,
                        (example_input.detach().cpu(),),
                        str(onnx_path),
                        input_names=["input"],
                        output_names=["output"],
                        dynamic_axes=dynamic_axes or {"input": {0: "batch"}, "output": {0: "batch"}},
                        opset_version=18,
                        verbose=False,
                    )
            except Exception as exc:
                logger.warning("ONNX export failed for %s: %s", onnx_path.name, exc)
                onnx_path.unlink(missing_ok=True)
                return None
            finally:
                model.to(was_device)

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        available = ort.get_available_providers()
        providers: list[Any] = []
        trt_ep = next((p for p in available if p.lower() == "tensorrtexecutionprovider"), None)
        if use_tensorrt and trt_ep is not None:
            if _is_tensorrt_runtime_available():
                trt_opts: dict[str, Any] = {"trt_fp16_enable": True}
                if trt_cache_dir is not None:
                    trt_cache_dir.mkdir(parents=True, exist_ok=True)
                    trt_opts["trt_engine_cache_enable"] = True
                    trt_opts["trt_engine_cache_path"] = str(trt_cache_dir)
                providers.append((trt_ep, trt_opts))
            else:
                logger.info(
                    "TensorRT runtime (nvinfer_10) not found; using ONNX CUDAExecutionProvider for %s.",
                    onnx_path.name,
                )
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        try:
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
            active = session.get_providers()[0]
            logger.info("Loaded ONNX Runtime session %s on %s.", onnx_path.name, active)
            return cls(
                session=session,
                input_name=session.get_inputs()[0].name,
                output_name=session.get_outputs()[0].name,
                provider=active,
            )
        except Exception as exc:
            logger.warning("Failed to initialize ONNX Runtime session %s: %s", onnx_path.name, exc)
            return None

    def run(self, x: np.ndarray) -> np.ndarray:
        out = self._session.run(
            [self.output_name],
            {self.input_name: np.ascontiguousarray(x, dtype=np.float32)},
        )[0]
        return np.asarray(out, dtype=np.float32)
