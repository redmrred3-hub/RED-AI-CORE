"""Runtime configuration compatibility shim delegating to config.ConfigManager."""
from pathlib import Path
from typing import Dict

from config import ConfigManager

_cfg = ConfigManager()
_ds = _cfg.dataset_paths()

WORKSPACE = _cfg.path("workspace")
OUTPUT_DIR = _cfg.path("output_dir")
LOG_DIR = _cfg.path("logs_dir")
DEFAULT_DATASET_ROOT = Path("/kaggle/input/datasets/volo000/red-ai-hunyuan3d-2-1-models/Hunyuan3D-2.1")
DATASET_ROOT = _ds["dataset_root"]
DEFAULT_HUNYUAN_REPO = WORKSPACE / "third_party" / "Hunyuan3D-2.1"
HUNYUAN_REPO = _ds["hunyuan_repo"]
SHAPE_SUBFOLDER = str(_cfg.get("datasets.shape_subfolder", "hunyuan3d-dit-v2-1"))
SHAPE_CHECKPOINT = _ds["shape_checkpoint"]
SHAPE_CONFIG = _ds["shape_config"]


def ensure_runtime_dirs() -> Dict[str, str]:
    return _cfg.ensure_directories()


def dataset_status() -> dict:
    fresh = ConfigManager()
    ds = fresh.dataset_paths()
    return {
        "dataset_root_exists": ds["dataset_root"].is_dir(),
        "shape_checkpoint_exists": ds["shape_checkpoint"].is_file(),
        "shape_config_exists": ds["shape_config"].is_file(),
        "paint_dir_exists": ds["paint_dir"].is_dir(),
        "repo_exists": ds["hunyuan_repo"].is_dir(),
        "dataset_root": str(ds["dataset_root"]),
        "repo_path": str(ds["hunyuan_repo"]),
    }
