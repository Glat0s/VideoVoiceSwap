"""Application configuration, path resolution, and environment setup."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from videovoiceswap.domain.params import AutomationConfig, PerformanceConfig

logger = logging.getLogger(__name__)


def _discover_repo_root() -> Path:
    """Resolve the repository/application root directory reliably regardless of CWD."""
    here = Path(__file__).resolve()
    # src/videovoiceswap/config.py -> repo root is 3 levels up
    for candidate in (here.parents[2], Path.cwd()):
        if (candidate / "configs").is_dir():
            return candidate
    return here.parents[2]


@dataclass
class AppConfig:
    """Centralized configuration for paths, caches, and environment variables."""

    app_root: Path = field(default_factory=_discover_repo_root)
    checkpoints_dir: Path = field(init=False)
    configs_dir: Path = field(init=False)
    s2r_dir: Path = field(init=False)
    tmp_dir: Path = field(init=False)
    hf_token: str = ""
    clearvoice_se_model_name: str = "MossFormer2_SE_48K"
    s2r_checkpoint_filename: str = "checkpoint-1040000steps.pkl"
    s2r_gdrive_id: str = "1CcF1c9i76-MVPJ-PGoBwvaVtOUBPD57y"
    s2r_config_filename: str = "config_speech2rir.yml"
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    automation: AutomationConfig = field(default_factory=AutomationConfig)

    def __post_init__(self) -> None:
        load_dotenv(self.app_root / ".env", override=False)
        self.checkpoints_dir = self.app_root / "checkpoints"
        self.configs_dir = self.app_root / "configs"
        self.s2r_dir = self.checkpoints_dir / "speech2rir"
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="videovoiceswap_"))
        self.hf_token = os.environ.get("HF_TOKEN", "").strip()

    def ensure_dirs(self) -> None:
        """Ensure checkpoint, ONNX/TensorRT engine cache, and temp directories exist."""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.s2r_dir.mkdir(parents=True, exist_ok=True)
        self.onnx_cache_dir.mkdir(parents=True, exist_ok=True)
        self.tensorrt_cache_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(self.checkpoints_dir)

    @property
    def s2r_config_path(self) -> Path:
        return self.configs_dir / self.s2r_config_filename

    @property
    def s2r_checkpoint_path(self) -> Path:
        return self.s2r_dir / self.s2r_checkpoint_filename

    @property
    def onnx_cache_dir(self) -> Path:
        return self.checkpoints_dir / "onnx"

    @property
    def tensorrt_cache_dir(self) -> Path:
        """Permanent folder storing compiled TensorRT engines & timing caches across runs."""
        return self.checkpoints_dir / "tensorrt_engines"

    @property
    def yingmusic_config_path(self) -> Path:
        return self.configs_dir / "YingMusic-SVC.yml"

    @property
    def bs_roformer_config_path(self) -> Path:
        return self.configs_dir / "config_bs_roformer.yaml"

    @property
    def vevo2_dir(self) -> Path:
        return self.checkpoints_dir / "vevo2"

    def cleanup_tmp(self) -> None:
        """Remove the session temporary directory safely."""
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            logger.info("Cleaned up temporary directory: %s", self.tmp_dir)
