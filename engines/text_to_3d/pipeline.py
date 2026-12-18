"""Stage 3: Honest Text-to-3D Engine (Staged T2I -> Hunyuan3D-2.1 + Offline Parametric Fallback)."""
from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import trimesh

from core.exceptions import GenerationError, GPUConstraintError
from intelligence.extractor import extract_parameters

log = logging.getLogger("red_ai.text_to_3d")


def _make_box(extents: tuple[float, float, float], translate: tuple[float, float, float]) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(translate)
    return box


def _make_cylinder(radius: float, height: float, translate: tuple[float, float, float], rotate_x: float = 0.0, rotate_y: float = 0.0) -> trimesh.Trimesh:
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=24)
    if rotate_x:
        cyl.apply_transform(trimesh.transformations.rotation_matrix(rotate_x, [1, 0, 0]))
    if rotate_y:
        cyl.apply_transform(trimesh.transformations.rotation_matrix(rotate_y, [0, 1, 0]))
    cyl.apply_translation(translate)
    return cyl


def build_procedural_mesh(
    prompt: str,
    archetype: str,
    dimensions: Optional[Dict[str, float]] = None,
) -> trimesh.Trimesh:
    """Create a multi-part parametric fallback mesh on CPU when GPU/neural weights are unavailable."""
    lower = (prompt or "").lower()
    parts: List[trimesh.Trimesh] = []

    if archetype == "vehicle" or any(k in lower for k in ("vehicle", "tank", "rover", "apc", "car")):
        # Futuristic armored vehicle compound mesh (hull + sloped turret + barrel + 4 wheel pods)
        parts.append(_make_box((2.4, 4.2, 0.9), (0.0, 0.0, 0.75)))
        parts.append(_make_box((1.7, 2.2, 0.55), (0.0, 0.25, 1.45)))
        parts.append(_make_box((1.3, 1.4, 0.45), (0.0, -0.3, 1.75)))
        parts.append(_make_cylinder(0.11, 2.1, (0.0, 1.25, 1.75), rotate_x=np.pi / 2))
        for sx in (-1.25, 1.25):
            for sy in (-1.35, 0.0, 1.35):
                parts.append(_make_cylinder(0.42, 0.45, (sx, sy, 0.42), rotate_y=np.pi / 2))
    elif archetype == "building" or any(k in lower for k in ("building", "house", "bunker", "tower", "warehouse")):
        # Multi-story architectural blockout with plinth, recessed doorway frame, columns, and parapet roof
        parts.append(_make_box((6.4, 5.4, 0.35), (0.0, 0.0, 0.175)))
        parts.append(_make_box((5.8, 4.8, 4.2), (0.0, 0.0, 2.45)))
        parts.append(_make_box((6.1, 5.1, 0.4), (0.0, 0.0, 4.75)))
        parts.append(_make_box((1.8, 0.45, 2.5), (0.0, 2.5, 1.6)))
        for sx in (-2.4, 2.4):
            for sy in (-2.0, 2.0):
                parts.append(_make_box((0.45, 0.45, 4.4), (sx, sy, 2.55)))
    elif archetype == "furniture" or any(k in lower for k in ("table", "desk", "bench")):
        parts.append(_make_box((1.8, 0.95, 0.08), (0.0, 0.0, 0.76)))
        for sx in (-0.8, 0.8):
            for sy in (-0.38, 0.38):
                parts.append(_make_box((0.08, 0.08, 0.72), (sx, sy, 0.36)))
    elif "sphere" in lower:
        parts.append(trimesh.creation.icosphere(subdivisions=3, radius=0.8))
    elif "cylinder" in lower:
        parts.append(_make_cylinder(0.6, 1.6, (0.0, 0.0, 0.8)))
    else:
        # Detailed beveled tech crate / prop assembly
        parts.append(_make_box((1.4, 1.4, 1.1), (0.0, 0.0, 0.55)))
        parts.append(_make_box((1.5, 1.5, 0.15), (0.0, 0.0, 1.15)))
        parts.append(_make_box((1.5, 1.5, 0.15), (0.0, 0.0, 0.075)))

    combined = trimesh.util.concatenate(parts)

    if dimensions:
        ext = np.maximum(combined.extents, 1e-6)
        sx = float(dimensions.get("width_m", ext[0])) / ext[0]
        sy = float(dimensions.get("depth_m", ext[1])) / ext[1]
        sz = float(dimensions.get("height_m", ext[2])) / ext[2]
        combined.apply_scale([sx, sy, sz])

    return combined


class TextTo3DEngine:
    """Two-stage Text -> Image -> Hunyuan3D-2.1 pipeline with explicit CPU procedural fallback."""

    T2I_MODEL_NAME = "text_to_image"

    def __init__(self, core: Any):
        self.core = core
        self._t2i_is_turbo = True
        self._register_t2i()

    def _register_t2i(self) -> None:
        min_vram = float(self.core.config.get("gpu.min_t2i_vram_gb", 5.5))
        self.core.models.register(
            name=self.T2I_MODEL_NAME,
            stage="text_to_image",
            loader=self._load_t2i_pipeline,
            unloader=self._unload_t2i_pipeline,
            min_vram_gb=min_vram,
            metadata={"model_id": self.core.config.get("generation.text_to_image.model_id")},
        )

    def _load_t2i_pipeline(self):
        import torch
        from diffusers import AutoPipelineForText2Image

        model_id = str(self.core.config.get("generation.text_to_image.model_id", "stabilityai/sdxl-turbo"))
        fallback_id = str(
            self.core.config.get("generation.text_to_image.fallback_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5")
        )

        try:
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16, variant="fp16")
            self._t2i_is_turbo = "turbo" in model_id.lower()
        except Exception as exc:
            log.warning("Primary T2I '%s' unavailable (%s); trying fallback '%s'", model_id, exc, fallback_id)
            pipe = AutoPipelineForText2Image.from_pretrained(fallback_id, torch_dtype=torch.float16)
            self._t2i_is_turbo = "turbo" in fallback_id.lower()

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        return pipe

    @staticmethod
    def _unload_t2i_pipeline(pipe: Any) -> None:
        try:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass

    def _generate_reference_image(self, prompt: str, style: Optional[str], seed: int) -> Path:
        import torch

        pipe = self.core.models.acquire(self.T2I_MODEL_NAME, require_cuda=True)
        styled_prompt = (
            f"{prompt}, {style or 'realistic'}, single centered 3d asset, studio product lighting, "
            "isolated on plain solid white background, sharp silhouette, full object in frame"
        )
        if self._t2i_is_turbo:
            steps = int(self.core.config.get("generation.text_to_image.steps", 4))
            guidance = float(self.core.config.get("generation.text_to_image.guidance_scale", 0.0))
        else:
            steps = 20
            guidance = 7.0
        width = int(self.core.config.get("generation.text_to_image.width", 512))
        height = int(self.core.config.get("generation.text_to_image.height", 512))
        gen = torch.Generator(device="cpu").manual_seed(seed)

        try:
            image = pipe(
                prompt=styled_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=gen,
            ).images[0]
        finally:
            # Always free T2I VRAM immediately so Hunyuan3D-2.1 has full T4 memory!
            self.core.models.unload(self.T2I_MODEL_NAME)

        assets_dir = self.core.config.path("assets_dir")
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe = self.core.files.sanitize_filename(prompt[:40], fallback="t2i")
        img_path = assets_dir / f"t2i_{safe}_{seed}.png"
        image.save(str(img_path))
        return img_path

    def generate(
        self,
        prompt: str,
        style: Optional[str] = None,
        dimensions: Optional[Dict[str, float]] = None,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        octree_resolution: Optional[int] = None,
        seed: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
        allow_procedural_fallback: Optional[bool] = None,
        task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not prompt or not prompt.strip():
            raise GenerationError("Text prompt cannot be empty.", code="EMPTY_PROMPT")

        t0 = time.perf_counter()
        parsed = extract_parameters(prompt)
        seed_val = int(seed if seed is not None else self.core.config.get("generation.default_seed", 1234))
        allow_fallback = (
            bool(self.core.config.get("generation.text_to_image.allow_procedural_fallback", True))
            if allow_procedural_fallback is None
            else allow_procedural_fallback
        )
        formats = export_formats or list(self.core.config.get("geometry.default_export_formats", ["glb", "obj"]))

        i23d_avail = self.core.image_to_3d.availability()
        t2i_enabled = bool(self.core.config.get("generation.text_to_image.enabled", True))
        can_run_neural = (
            t2i_enabled
            and i23d_avail["cuda_available"]
            and i23d_avail["shape_checkpoint"]
            and i23d_avail["shape_config"]
            and i23d_avail["source_repo"]
        )

        neural_error = None
        if can_run_neural:
            try:
                if task_id:
                    self.core.tasks.update_progress(task_id, 20.0, "text_to_image_stage")
                ref_img = self._generate_reference_image(prompt=prompt, style=style or parsed["style"], seed=seed_val)
                if task_id:
                    self.core.tasks.update_progress(task_id, 55.0, "image_to_3d_stage")
                i23d_res = self.core.image_to_3d.generate(
                    image_path=ref_img,
                    steps=steps or parsed["steps"],
                    guidance=guidance,
                    octree_resolution=octree_resolution or parsed["octree_resolution"],
                    seed=seed_val,
                    export_formats=formats,
                )
                i23d_res["pipeline"] = "text_to_image_to_3d"
                i23d_res["reference_image"] = str(ref_img)
                i23d_res["neural_generation"] = True
                i23d_res["prompt"] = prompt
                return i23d_res
            except Exception as exc:
                neural_error = f"{type(exc).__name__}: {exc}"
                log.warning("Neural Text->Image->3D pipeline could not complete (%s).", neural_error)
                if not allow_fallback:
                    raise

        if not allow_fallback:
            raise GPUConstraintError(
                "Neural Text-to-Image-to-3D requires CUDA GPU, Diffusers T2I weights, and Hunyuan3D-2.1 dataset.",
                code="NEURAL_T23D_UNAVAILABLE",
            )

        # Honest CPU parametric fallback (explicitly labeled non-neural)
        if task_id:
            self.core.tasks.update_progress(task_id, 50.0, "procedural_mesh_fallback")

        dims = dimensions or parsed.get("dimensions")
        mesh = build_procedural_mesh(prompt=prompt, archetype=parsed["archetype"], dimensions=dims)

        out_dir = self.core.config.path("output_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self.core.files.sanitize_filename(parsed["asset_name"], fallback="prompt_mesh")
        raw_glb = out_dir / f"RED_AI_{safe_name}_{seed_val}.glb"
        mesh.export(str(raw_glb))

        geom_res = self.core.geometry.process(
            mesh_path=raw_glb,
            output_path=raw_glb,
            optimize=False,
            generate_uvs=True,
            export_formats=[f for f in formats if f.lower() in self.core.geometry.SUPPORTED_FORMATS],
        )
        final_path = Path(geom_res["mesh_path"])
        elapsed = round(time.perf_counter() - t0, 2)

        fbx_status = None
        if "fbx" in [f.lower() for f in formats]:
            fbx_status = "FBX export requested: delegate to Blender 5.1 controller or Unreal Exporter when Blender is connected."

        self.core.understanding.context.active_mesh_path = str(final_path)
        asset_record = self.core.library.register_asset(
            name=f"RED_AI_{safe_name}",
            source_type="text_to_3d_procedural_fallback",
            mesh_path=final_path,
            prompt=prompt,
            metadata={
                "engine": "procedural_offline_synthesizer",
                "neural_generation": False,
                "neural_unavailable_reason": neural_error or "CUDA GPU or Hunyuan3D dataset not present locally",
                "archetype": parsed["archetype"],
                "style": style or parsed["style"],
                "dimensions": dims,
                "geometry": geom_res["after_stats"],
                "exports": geom_res["exports"],
                "fbx_status": fbx_status,
                "duration_sec": elapsed,
            },
        )
        self.core.logs.record_event("text_to_3d", "generate_fallback", "ok", {"asset_id": asset_record["asset_id"]})

        return {
            "asset_id": asset_record["asset_id"],
            "pipeline": "procedural_offline_fallback",
            "engine": "procedural_offline_synthesizer",
            "neural_generation": False,
            "neural_unavailable_reason": neural_error or "CUDA GPU / Hunyuan3D dataset not available in current runtime",
            "prompt": prompt,
            "mesh_path": str(final_path),
            "glb_path": str(geom_res["exports"].get("glb", {}).get("path", final_path)),
            "exports": geom_res["exports"],
            "fbx_status": fbx_status,
            "geometry": geom_res["after_stats"],
            "duration_sec": elapsed,
            "message": (
                f"Generated parametric fallback blockout {final_path.name} ({geom_res['after_stats']['faces']} faces). "
                "Neural Text->Image->3D requires Kaggle CUDA GPU + Hunyuan3D-2.1 dataset."
            ),
        }
