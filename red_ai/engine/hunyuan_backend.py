"""Compatibility adapter delegating red_ai.engine.hunyuan_backend to Stage 4 HunyuanImageTo3DEngine."""
from core.core import get_core
from core.exceptions import RedAIError


class BackendError(RedAIError):
    pass


def availability():
    return get_core().image_to_3d.availability()


def generate_from_image(image_path, steps=30, guidance=5.0, octree_resolution=256):
    try:
        res = get_core().image_to_3d.generate(
            image_path=image_path,
            steps=steps,
            guidance=guidance,
            octree_resolution=octree_resolution,
        )
        return res["glb_path"], res["message"]
    except RedAIError as exc:
        raise BackendError(str(exc), code=exc.code, recoverable=exc.recoverable) from exc
