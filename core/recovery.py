"""Automatic recovery strategies for OOM, transient inference errors, and retries."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Tuple

from core.exceptions import GPUConstraintError

log = logging.getLogger("red_ai.recovery")


class RecoveryManager:
    """Applies safe parameter downscaling and memory cleanup on recoverable GPU/runtime failures."""

    def __init__(self, model_manager: Any):
        self.model_manager = model_manager

    @staticmethod
    def is_oom_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return (
            "out of memory" in msg
            or "cudaerrormemoryallocation" in msg
            or "cublas_status_alloc_failed" in msg
            or isinstance(exc, GPUConstraintError)
            and exc.code == "INSUFFICIENT_VRAM"
        )

    def run_with_gpu_recovery(
        self,
        fn: Callable[..., Any],
        kwargs: Dict[str, Any],
        fallback_octree_resolution: int = 192,
        fallback_num_chunks: int = 32000,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Execute a GPU callable, retrying once with conservative VRAM settings if OOM occurs."""
        recovery_meta: Dict[str, Any] = {"recovered": False, "attempts": 1, "notes": []}
        try:
            return fn(**kwargs), recovery_meta
        except Exception as exc:
            if not self.is_oom_error(exc):
                raise
            log.warning("GPU memory error encountered (%s); running cache cleanup and conservative retry.", exc)
            recovery_meta["notes"].append(f"Initial attempt hit memory constraint: {exc}")
            self.model_manager.clear_cuda_cache()

            retry_kwargs = dict(kwargs)
            if "octree_resolution" in retry_kwargs:
                retry_kwargs["octree_resolution"] = min(int(retry_kwargs["octree_resolution"]), fallback_octree_resolution)
            if "num_chunks" in retry_kwargs:
                retry_kwargs["num_chunks"] = min(int(retry_kwargs["num_chunks"]), fallback_num_chunks)
            if "steps" in retry_kwargs:
                retry_kwargs["steps"] = min(int(retry_kwargs["steps"]), 20)

            recovery_meta["attempts"] = 2
            recovery_meta["recovered"] = True
            recovery_meta["fallback_params"] = {
                k: retry_kwargs[k] for k in ("octree_resolution", "num_chunks", "steps") if k in retry_kwargs
            }
            return fn(**retry_kwargs), recovery_meta
