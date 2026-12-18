"""Centralized clean logging and third-party console noise suppression."""

from __future__ import annotations

import logging
import os
import warnings

_NOISY_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "urllib3",
    "filelock",
    "numba",
    "matplotlib",
    "PIL",
    "huggingface_hub",
    "transformers",
    "pyannote",
    "speechbrain",
    "pytorch_lightning",
    "lightning",
    "torch.utils.flop_counter",
    "onnxscript",
    "onnx_ir",
    "torch.onnx",
    "torch._dynamo",
    "torch.fx",
)


def configure_clean_logging(level: int = logging.INFO) -> None:
    """Configure concise application logs and quiet noisy third-party console spam."""
    # Quiet Qt FFmpeg banner and verbose HF/tqdm console spam before heavy imports
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.ffmpeg=false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Suppress harmless third-party deprecation/syntax warnings
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*weight_norm.*")
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"(pyannote|audiotools).*")
    warnings.filterwarnings(
        "ignore", category=UserWarning, module=r"(pyannote|torchaudio|librosa).*"
    )

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)

    # Silence transformers / huggingface_hub progress bars if already imported
    try:
        from transformers.utils import logging as hf_tf_logging

        hf_tf_logging.set_verbosity_error()
        hf_tf_logging.disable_progress_bar()
    except Exception:
        pass

    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
