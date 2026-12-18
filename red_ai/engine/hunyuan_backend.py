"""Lazy Hunyuan3D-2.1 image-to-shape adapter. Weights load only on generation."""
from pathlib import Path
import sys
import threading
import logging
from PIL import Image
from red_ai.config import DATASET_ROOT, HUNYUAN_REPO, SHAPE_SUBFOLDER, SHAPE_CHECKPOINT, SHAPE_CONFIG, OUTPUT_DIR

log = logging.getLogger("red_ai.hunyuan")
_LOCK = threading.Lock()
_PIPELINE = None

class BackendError(RuntimeError):
    pass

def availability():
    return {
        "source_repo": HUNYUAN_REPO.is_dir(),
        "dataset": DATASET_ROOT.is_dir(),
        "shape_checkpoint": SHAPE_CHECKPOINT.is_file(),
        "shape_config": SHAPE_CONFIG.is_file(),
        "weights_loaded": _PIPELINE is not None,
        "mode": "image-to-3D shape (untextured)",
    }

def _import_pipeline():
    if not HUNYUAN_REPO.is_dir():
        raise BackendError(f"Hunyuan source code not found at {HUNYUAN_REPO}. Run the setup script first.")
    for candidate in (HUNYUAN_REPO, HUNYUAN_REPO / "hy3dshape"):
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    try:
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        return Hunyuan3DDiTFlowMatchingPipeline
    except Exception as first:
        try:
            from pipelines import Hunyuan3DDiTFlowMatchingPipeline
            return Hunyuan3DDiTFlowMatchingPipeline
        except Exception as second:
            raise BackendError(f"Hunyuan pipeline import failed: {first}; fallback: {second}") from second

def _load_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    with _LOCK:
        if _PIPELINE is not None:
            return _PIPELINE
        missing = [k for k, v in availability().items() if k in ("dataset", "shape_checkpoint", "shape_config") and not v]
        if missing:
            raise BackendError("Missing dataset component(s): " + ", ".join(missing) + f". Expected: {DATASET_ROOT}")
        try:
            import torch
            if not torch.cuda.is_available():
                raise BackendError("CUDA GPU is unavailable. Enable a GPU accelerator in Kaggle.")
            free_bytes, _ = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024 ** 3)
            if free_gb < 10:
                raise BackendError(f"Only {free_gb:.1f} GB GPU memory is free; at least 10 GB is required.")
        except ImportError as exc:
            raise BackendError("PyTorch is not installed in this Kaggle runtime.") from exc
        pipeline_class = _import_pipeline()
        try:
            _PIPELINE = pipeline_class.from_pretrained(str(DATASET_ROOT), subfolder=SHAPE_SUBFOLDER)
            if hasattr(_PIPELINE, "to"):
                _PIPELINE = _PIPELINE.to("cuda")
        except Exception as exc:
            _PIPELINE = None
            raise BackendError(f"Hunyuan model loading failed: {type(exc).__name__}: {exc}") from exc
    return _PIPELINE

def generate_from_image(image_path, steps=30, guidance=5.0, octree_resolution=256):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise BackendError(f"Input image does not exist: {image_path}")
    if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise BackendError("Upload a PNG, JPG, JPEG, or WEBP image.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = _load_pipeline()
    try:
        image = Image.open(image_path).convert("RGBA")
        result = pipeline(image=image, num_inference_steps=int(steps), guidance_scale=float(guidance),
                          octree_resolution=int(octree_resolution), output_type="trimesh")
        mesh = result[0]
        if isinstance(mesh, (list, tuple)):
            mesh = mesh[0]
        if not hasattr(mesh, "export"):
            raise BackendError(f"Unexpected mesh output type: {type(mesh).__name__}")
        out_path = OUTPUT_DIR / f"RED_AI_{image_path.stem}.glb"
        mesh.export(str(out_path))
        if not out_path.is_file() or out_path.stat().st_size < 1024:
            raise BackendError("GLB export did not produce a valid file.")
        return str(out_path), f"Saved {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.2f} MB). Shape-only; textures are not enabled."
    except BackendError:
        raise
    except Exception as exc:
        log.exception("Generation failed")
        raise BackendError(f"Generation failed: {type(exc).__name__}: {exc}") from exc
