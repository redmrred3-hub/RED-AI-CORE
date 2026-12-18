"""RED AI Understanding Engine: prompt interpretation, planning, model selection, and validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from intelligence.assistant import RedAIAssistant
from intelligence.classifier import classify_intent
from intelligence.context_manager import SessionContext
from intelligence.extractor import extract_parameters
from intelligence.prompt_enhancer import workflow_suggestions


class UnderstandingEngine:
    """Interprets multimodal prompts and compiles validated execution plans."""

    def __init__(self, core: Any):
        self.core = core
        self.context = SessionContext()
        self.assistant = RedAIAssistant(core)

    def select_model(self, task_type: str, gpu_status: Dict[str, Any]) -> Dict[str, Any]:
        cuda_ok = bool(gpu_status.get("cuda_available"))
        free_gb = float(gpu_status.get("free_vram_gb", 0.0))

        if task_type == "image_to_3d":
            return {
                "selected_model": "Hunyuan3D-2.1 (hunyuan3d-dit-v2-1)",
                "execution_mode": "gpu" if cuda_ok and free_gb >= 9.5 else "unavailable_or_cpu_blocked",
                "requires_gpu": True,
                "notes": "Image-conditioned DiT flow-matching shape model.",
            }
        if task_type == "text_to_3d":
            if cuda_ok and free_gb >= 9.5:
                return {
                    "selected_model": f"{self.core.config.get('generation.text_to_image.model_id')} -> Hunyuan3D-2.1",
                    "execution_mode": "staged_t2i_then_i23d",
                    "requires_gpu": True,
                    "notes": "Two-stage Text-to-Image followed by Image-to-3D (Hunyuan3D-2.1 is image-conditioned).",
                }
            return {
                "selected_model": "procedural_offline_synthesizer",
                "execution_mode": "cpu_fallback",
                "requires_gpu": False,
                "notes": "GPU/CUDA unavailable or below threshold; using parametric CPU mesh fallback when permitted.",
            }
        if task_type == "material_texture":
            if cuda_ok and free_gb >= 15.5:
                return {
                    "selected_model": "Hunyuan3D-Paint + PBR-Packer",
                    "execution_mode": "staged_paint",
                    "requires_gpu": True,
                    "notes": "Multiview PBR paint pipeline if weights and custom_rasterizer are present.",
                }
            return {
                "selected_model": "RED-AI-PBR-Procedural-Engine",
                "execution_mode": "cpu_pbr_maps",
                "requires_gpu": False,
                "notes": "T4 (<16 GB) or paint extension missing; generating UV-aware PBR maps without Hunyuan3D-Paint.",
            }
        if task_type == "geometry_process":
            return {
                "selected_model": "trimesh+scipy-geometry-engine",
                "execution_mode": "cpu",
                "requires_gpu": False,
                "notes": "Mesh validation, repair, normal recalculation, UV unwrap, and optimization.",
            }
        if task_type == "blender_operation":
            return {
                "selected_model": "RED-AI-Blender-5.1-Intelligence",
                "execution_mode": "local_bridge",
                "requires_gpu": False,
                "notes": "Allowlisted Blender 5.1 bpy action translator.",
            }
        if task_type == "unreal_export":
            return {
                "selected_model": "RED-AI-UE-5.8-Exporter",
                "execution_mode": "cpu",
                "requires_gpu": False,
                "notes": "Unreal Engine 5.8 FBX/GLB naming, scale, and mesh validator.",
            }
        return {
            "selected_model": "red_ai_core",
            "execution_mode": "cpu",
            "requires_gpu": False,
            "notes": "System diagnostics or informational request.",
        }

    def analyze(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        mesh_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        lower = (prompt or "").lower()
        resolved_image = image_path or (self.context.active_image_path if "image" in lower else None)
        explicit_ref = any(
            ref in lower
            for ref in ("this object", "this model", "this mesh", "this asset", "active mesh", "current mesh", "it")
        )
        # First pass intent with explicit or cached mesh signal
        resolved_mesh = mesh_path or (self.context.active_mesh_path if explicit_ref else None)
        intent = classify_intent(
            prompt=prompt,
            has_image=bool(resolved_image),
            has_mesh=bool(resolved_mesh or self.context.active_mesh_path),
        )
        if not resolved_mesh and intent.primary_task in {
            "geometry_process",
            "material_texture",
            "unreal_export",
            "inspect_asset",
            "assistant_advice",
        }:
            resolved_mesh = self.context.active_mesh_path

        params = extract_parameters(prompt)
        gpu_status = self.core.hardware.gpu_status()
        model_choice = self.select_model(intent.primary_task, gpu_status)

        steps: List[Dict[str, str]] = [{"stage": intent.primary_task, "status": "planned"}]
        for sec in intent.secondary_tasks:
            steps.append({"stage": sec, "status": "planned"})

        warnings: List[str] = []
        if intent.primary_task in {"geometry_process", "material_texture", "unreal_export", "inspect_asset"} and not resolved_mesh:
            warnings.append(
                f"Task '{intent.primary_task}' operates on an existing 3D mesh, but no active mesh path was provided or cached in session."
            )

        plan = {
            "prompt": prompt,
            "subject": params["subject"],
            "enhanced_prompt": params["enhanced_prompt"],
            "task_type": intent.primary_task,
            "confidence": intent.confidence,
            "secondary_tasks": intent.secondary_tasks,
            "reasons": intent.reasons,
            "parameters": params,
            "resolved_inputs": {
                "image_path": resolved_image,
                "mesh_path": resolved_mesh,
            },
            "selected_model": model_choice["selected_model"],
            "model_details": model_choice,
            "execution_plan": steps,
            "suggestions": workflow_suggestions(
                active_mesh_path=resolved_mesh,
                last_task_type=intent.primary_task,
                has_material=bool(self.context.active_preset),
            ),
            "warnings": warnings,
        }
        self.context.last_plan = plan
        self.context.record_turn(prompt=prompt, task_type=intent.primary_task)
        return plan

    @staticmethod
    def validate_output(stage: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Verify expected output fields and artifact existence after a stage completes."""
        issues: List[str] = []
        if not isinstance(result, dict):
            return {"valid": False, "issues": ["Result must be a dictionary"]}
        if stage in {"image_to_3d", "text_to_3d", "geometry_process", "material_texture"}:
            out_path = result.get("mesh_path") or result.get("glb_path") or result.get("output_path")
            if not out_path:
                issues.append("No output mesh path returned")
            elif not Path(out_path).is_file():
                issues.append(f"Reported output file does not exist: {out_path}")
        return {"valid": len(issues) == 0, "issues": issues}
