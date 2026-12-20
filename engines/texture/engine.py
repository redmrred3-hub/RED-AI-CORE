"""Stage 6: Material & Texture Engine with staged Hunyuan3D-Paint + PBR fallback."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from engines.texture.pbr_generator import (
    MATERIAL_PRESETS,
    bake_mesh_uv_guides,
    generate_pbr_texture_maps,
    pack_pbr_glb,
    project_image_to_glb,
    resolve_preset_name,
)

log = logging.getLogger("red_ai.texture")


class MaterialTextureEngine:
    """Applies Hunyuan3D-Paint multiview PBR (when feasible) or UV-aware procedural PBR maps."""

    def __init__(self, core: Any):
        self.core = core

    def hunyuan_paint_status(self) -> Dict[str, Any]:
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_dir = repo / "hy3dpaint"
        custom_rasterizer = importlib.util.find_spec("custom_rasterizer") is not None
        mesh_inpaint = importlib.util.find_spec("mesh_inpaint_processor") is not None
        gpu = self.core.hardware.gpu_status()
        free_vram = float(gpu.get("free_vram_gb", 0.0))
        min_vram = float(self.core.config.get("gpu.min_paint_vram_gb", 15.5))

        reasons = []
        if not paint_dir.is_dir():
            reasons.append(f"Hunyuan3D-Paint source missing at {paint_dir}")
        if not ds["paint_dir"].is_dir():
            reasons.append(f"Paint weights directory missing in dataset ({ds['paint_dir']})")
        if not custom_rasterizer:
            reasons.append("Compiled CUDA extension 'custom_rasterizer' is not installed")
        if not mesh_inpaint:
            reasons.append("Compiled C++ extension 'mesh_inpaint_processor' is not installed")
        if not gpu.get("cuda_available"):
            reasons.append("CUDA GPU unavailable")
        elif free_vram < min_vram:
            reasons.append(f"Free VRAM ({free_vram:.2f} GB) below recommended {min_vram:.1f} GB for Hunyuan3D-Paint")

        return {
            "available": len(reasons) == 0,
            "paint_source_exists": paint_dir.is_dir(),
            "paint_weights_exists": ds["paint_dir"].is_dir(),
            "custom_rasterizer_installed": custom_rasterizer,
            "mesh_inpaint_processor_installed": mesh_inpaint,
            "free_vram_gb": free_vram,
            "min_vram_gb": min_vram,
            "blocking_reasons": reasons,
        }

    def _run_hunyuan_paint(self, mesh_path: Path, image_path: Path, output_glb: Path) -> Dict[str, Any]:
        # Unload all previously loaded GPU models (e.g. shape DiT) before loading Paint on limited VRAM
        self.core.models.unload_all()
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_root = repo / "hy3dpaint"
        for p in (repo, paint_root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        try:
            from torchvision_fix import apply_fix

            apply_fix()
        except Exception:
            pass

        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
        conf.multiview_pretrained_path = str(ds["dataset_root"])
        conf.multiview_cfg_path = str(paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = str(paint_root / "hunyuanpaintpbr")

        pipeline = Hunyuan3DPaintPipeline(conf)
        try:
            out_obj = output_glb.with_suffix(".obj")
            pipeline(mesh_path=str(mesh_path), image_path=str(image_path), output_mesh_path=str(out_obj), save_glb=True)
            final_glb = out_obj.with_suffix(".glb")
            if final_glb != output_glb and final_glb.is_file():
                final_glb.replace(output_glb)
        finally:
            del pipeline
            self.core.models.clear_cuda_cache()

        return {
            "engine": "Hunyuan3D-Paint",
            "mesh_path": str(output_glb),
            "paint_used": True,
        }

    def list_presets(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                "base_rgb": list(p.base_rgb),
                "roughness": p.roughness_base,
                "metallic": p.metallic_base,
                "pattern": p.pattern,
            }
            for name, p in MATERIAL_PRESETS.items()
        }

    def apply_material(
        self,
        mesh_path: Path | str,
        prompt: str = "",
        preset: Optional[str] = None,
        image_path: Optional[Path | str] = None,
        output_path: Optional[Path | str] = None,
        resolution: Optional[int] = None,
        prefer_hunyuan_paint: Optional[bool] = None,
        project_image_colors: bool = False,
        bake_mesh_maps: bool = True,
    ) -> Dict[str, Any]:
        src = Path(mesh_path)
        geom = self.core.geometry
        mesh = geom.load_mesh(src)

        use_paint = self.core.config.get("materials.prefer_hunyuan_paint", True) if prefer_hunyuan_paint is None else prefer_hunyuan_paint
        paint_status = self.hunyuan_paint_status()
        out_glb = Path(output_path) if output_path else (self.core.config.path("exports_dir") / f"{src.stem}_textured.glb")

        if use_paint and image_path and Path(image_path).is_file() and paint_status["available"]:
            try:
                res = self._run_hunyuan_paint(src, Path(image_path), out_glb)
                res["paint_status"] = paint_status
                self.core.understanding.context.active_mesh_path = str(out_glb)
                return res
            except Exception as exc:
                log.warning("Hunyuan3D-Paint failed (%s); falling back to UV-aware PBR maps.", exc)
                paint_status["runtime_error"] = f"{type(exc).__name__}: {exc}"

        if project_image_colors and image_path and Path(image_path).is_file():
            final_glb = project_image_to_glb(mesh=mesh, image_path=Path(image_path), output_glb=out_glb)
            self.core.understanding.context.active_mesh_path = str(final_glb)
            self.core.logs.record_event("texture", "project_image_colors", "ok", {"output": str(final_glb)})
            return {
                "engine": "RED_AI_Image_Projection_Preview",
                "paint_used": False,
                "projection_used": True,
                "paint_status": paint_status,
                "preset": "image_projection_preview",
                "texture_maps": {"albedo": str(final_glb.with_suffix(".projected_albedo.png"))},
                "mesh_path": str(final_glb),
                "glb_path": str(final_glb),
                "size_bytes": final_glb.stat().st_size,
            }

        # Ensure clean UV coordinates (always use fast seamless box projection on dense meshes or clean xatlas on <=35k)
        inspected = geom.inspect(mesh, fast=True)
        if not inspected["has_uvs"] or project_image_colors is False:
            # Regenerate crisp triplanar box UVs when switching from planar/raw mesh to a full 360 PBR material
            mesh = geom.generate_uvs(mesh, allow_xatlas=(len(mesh.faces) <= 35000))

        chosen_preset = resolve_preset_name(prompt=prompt, explicit_preset=preset)
        tex_res = int(resolution or self.core.config.get("materials.default_texture_resolution", 512))
        tex_dir = out_glb.parent / f"{out_glb.stem}_textures"
        baked_guides = None
        if bake_mesh_maps:
            try:
                baked = geom.bake_vertex_ao_and_curvature(mesh)
                baked_guides = bake_mesh_uv_guides(
                    mesh, baked["vertex_ao"], baked["vertex_curvature"], resolution=tex_res
                )
            except Exception as exc:
                log.debug("CPU mesh AO/curvature bake skipped: %s", exc)

        generated_maps = generate_pbr_texture_maps(
            chosen_preset,
            tex_dir,
            resolution=tex_res,
            prompt=prompt,
            baked_guides=baked_guides,
        )

        final_glb = pack_pbr_glb(
            mesh=mesh,
            maps=generated_maps["maps"],
            output_glb=out_glb,
            material_name=f"M_{chosen_preset}",
        )

        self.core.understanding.context.active_mesh_path = str(final_glb)
        self.core.logs.record_event("texture", "apply_material", "ok", {"preset": chosen_preset, "baked": baked_guides is not None, "output": str(final_glb)})

        return {
            "engine": "RED_AI_PBR_Engine",
            "paint_used": False,
            "baked_ao_curvature": baked_guides is not None,
            "paint_status": paint_status,
            "preset": chosen_preset,
            "texture_maps": generated_maps["maps"],
            "texture_resolution": tex_res,
            "mesh_path": str(final_glb),
            "glb_path": str(final_glb),
            "size_bytes": final_glb.stat().st_size,
        }

    def bake_maps(
        self,
        mesh_path: Path | str,
        resolution: int = 1024,
        preset: Optional[str] = None,
        prompt: str = "",
        use_blender_cycles: bool = False,
        bake_types: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        """Bake geometric AO, Curvature, Normal, and ORM maps on CPU or via live Blender Cycles."""
        src = Path(mesh_path)
        if use_blender_cycles and self.core.blender_controller.client.ping(connect_timeout=1.0) is not None:
            bake_dir = self.core.config.path("exports_dir") / "Baked" / src.stem
            bake_dir.mkdir(parents=True, exist_ok=True)
            ops = [
                {"action": "import_asset", "params": {"filepath": str(src)}},
                {"action": "unwrap_uvs", "params": {"mode": "smart_project"}},
                {
                    "action": "bake_textures",
                    "params": {
                        "output_dir": str(bake_dir),
                        "bake_types": bake_types or ["AO", "NORMAL", "ROUGHNESS", "COMBINED"],
                        "resolution": max(256, min(2048, int(resolution))),
                        "samples": 32,
                        "margin": 8,
                    },
                },
            ]
            exec_res = self.core.blender_controller.execute_batch(ops)
            return {
                "engine": "Blender_Cycles_Baker",
                "output_dir": str(bake_dir),
                "execution": exec_res,
            }

        res = self.apply_material(
            mesh_path=src,
            prompt=prompt,
            preset=preset,
            resolution=resolution,
            prefer_hunyuan_paint=False,
            bake_mesh_maps=True,
        )
        res["engine"] = "RED_AI_CPU_Geometry_Baker"
        return res
