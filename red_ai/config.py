from pathlib import Path
import os

WORKSPACE = Path(os.environ.get("RED_AI_WORKSPACE", "/kaggle/working/RED_AI_CORE")).resolve()
OUTPUT_DIR = Path(os.environ.get("RED_AI_OUTPUT", str(WORKSPACE / "output"))).resolve()
LOG_DIR = Path(os.environ.get("RED_AI_LOGS", str(WORKSPACE / "logs"))).resolve()
DEFAULT_DATASET_ROOT = Path("/kaggle/input/datasets/volo000/red-ai-hunyuan3d-2-1-models/Hunyuan3D-2.1")
DATASET_ROOT = Path(os.environ.get("RED_AI_HUNYUAN_DATASET", str(DEFAULT_DATASET_ROOT))).resolve()
DEFAULT_HUNYUAN_REPO = WORKSPACE / "third_party" / "Hunyuan3D-2.1"
HUNYUAN_REPO = Path(os.environ.get("RED_AI_HUNYUAN_REPO", str(DEFAULT_HUNYUAN_REPO))).resolve()
SHAPE_SUBFOLDER = "hunyuan3d-dit-v2-1"
SHAPE_CHECKPOINT = DATASET_ROOT / SHAPE_SUBFOLDER / "model.fp16.ckpt"
SHAPE_CONFIG = DATASET_ROOT / SHAPE_SUBFOLDER / "config.yaml"

def ensure_runtime_dirs():
    for path in (WORKSPACE, OUTPUT_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)

def dataset_status():
    return {
        "dataset_root_exists": DATASET_ROOT.is_dir(),
        "shape_checkpoint_exists": SHAPE_CHECKPOINT.is_file(),
        "shape_config_exists": SHAPE_CONFIG.is_file(),
        "repo_exists": HUNYUAN_REPO.is_dir(),
        "dataset_root": str(DATASET_ROOT),
        "repo_path": str(HUNYUAN_REPO),
    }
