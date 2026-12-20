"""RED AI CORE — Central orchestrator coordinating all 12 RED AI stages."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

# Reduce CUDA allocator fragmentation on 14.5 GB T4 GPUs when PyTorch loads later
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from config import ConfigManager
from core.diagnostics import run_system_diagnostics
from core.file_manager import FileManager
from core.hardware import HardwareMonitor
from core.logging_manager import LogManager
from core.model_manager import ModelManager
from core.recovery import RecoveryManager
from core.task_manager import TaskManager


class RedAICore:
    """Central runtime backbone for RED AI."""

    def __init__(self, config_path: Optional[Path | str] = None, overrides: Optional[Dict[str, Any]] = None):
        self.config = ConfigManager(config_path=config_path, overrides=overrides)
        self.config.ensure_directories()

        self.logs = LogManager(
            log_dir=self.config.path("logs_dir"),
            level=str(self.config.get("app.log_level", "INFO")),
        )
        self.log = self.logs.get_logger("core")

        ds = self.config.dataset_paths()
        self.files = FileManager(
            workspace=self.config.path("workspace"),
            allowed_roots=[ds["dataset_root"], self.config.path("repo_root")],
        )
        self.hardware = HardwareMonitor(
            workspace=self.config.path("workspace"),
            kaggle_limit_gb=float(self.config.get("storage.kaggle_working_limit_gb", 20.0)),
        )
        self.models = ModelManager(
            hardware_monitor=self.hardware,
            staged_execution=bool(self.config.get("gpu.staged_execution", True)),
            clear_cache_between_stages=bool(self.config.get("gpu.clear_cache_between_stages", True)),
        )
        self.tasks = TaskManager()
        self.recovery = RecoveryManager(self.models)

        # Lazily constructed subsystem handles (initialized on first property access)
        self._understanding = None
        self._image_to_3d = None
        self._text_to_3d = None
        self._geometry = None
        self._texture = None
        self._blender_intelligence = None
        self._blender_controller = None
        self._unreal_exporter = None
        self._library = None
        self._storage = None

        self.log.info(
            "RED AI CORE v%s initialized (env=%s, workspace=%s)",
            self.config.get("app.version"),
            self.config.environment,
            self.config.path("workspace"),
        )
        self.logs.record_event("core", "init", "ok", {"environment": self.config.environment})

    @property
    def understanding(self):
        if self._understanding is None:
            from intelligence import UnderstandingEngine

            self._understanding = UnderstandingEngine(self)
        return self._understanding

    @property
    def image_to_3d(self):
        if self._image_to_3d is None:
            from engines.image_to_3d import HunyuanImageTo3DEngine

            self._image_to_3d = HunyuanImageTo3DEngine(self)
        return self._image_to_3d

    @property
    def text_to_3d(self):
        if self._text_to_3d is None:
            from engines.text_to_3d import TextTo3DEngine

            self._text_to_3d = TextTo3DEngine(self)
        return self._text_to_3d

    @property
    def geometry(self):
        if self._geometry is None:
            from engines.geometry import MeshProcessingEngine

            self._geometry = MeshProcessingEngine(self)
        return self._geometry

    @property
    def texture(self):
        if self._texture is None:
            from engines.texture import MaterialTextureEngine

            self._texture = MaterialTextureEngine(self)
        return self._texture

    @property
    def blender_intelligence(self):
        if self._blender_intelligence is None:
            from blender.operations.intelligence import BlenderIntelligence

            self._blender_intelligence = BlenderIntelligence(self)
        return self._blender_intelligence

    @property
    def blender_controller(self):
        if self._blender_controller is None:
            from blender.controller.manager import BlenderController

            self._blender_controller = BlenderController(self)
        return self._blender_controller

    @property
    def unreal_exporter(self):
        if self._unreal_exporter is None:
            from exports.unreal_exporter import UnrealExporter

            self._unreal_exporter = UnrealExporter(self)
        return self._unreal_exporter

    @property
    def library(self):
        if self._library is None:
            from model_library.library_manager import ModelLibraryManager

            self._library = ModelLibraryManager(self)
        return self._library

    @property
    def storage(self):
        if self._storage is None:
            from storage.recovery_manager import StorageAndRecoveryManager

            self._storage = StorageAndRecoveryManager(self)
        return self._storage

    def diagnostics(self) -> Dict[str, Any]:
        report = run_system_diagnostics(self.config, self.hardware, self.models)
        report["modules"] = {
            "understanding": self._understanding is not None,
            "image_to_3d": self._image_to_3d is not None,
            "text_to_3d": self._text_to_3d is not None,
            "geometry": self._geometry is not None,
            "texture": self._texture is not None,
            "blender_intelligence": self._blender_intelligence is not None,
            "blender_controller": self._blender_controller is not None,
            "unreal_exporter": self._unreal_exporter is not None,
            "library": self._library is not None,
            "storage": self._storage is not None,
        }
        return report

    def _inspect_mesh_bundle(self, mesh_path: Optional[str]) -> Dict[str, Any]:
        if not mesh_path or not Path(mesh_path).is_file():
            return {"mesh_path": mesh_path, "geometry": None, "ue_readiness": "No mesh loaded"}
        stats = self.geometry.inspect(mesh_path)
        extents = stats.get("extents_m") or [0.0, 0.0, 0.0]
        max_dim = max(extents) if extents else 0.0
        ue_notes = []
        if not stats.get("has_uvs"):
            ue_notes.append("Missing UVs (run Repair & Unwrap UVs)")
        if max_dim < 0.05:
            ue_notes.append("Small scale (<5cm) — enable 100x cm scaling for UE 5.8")
        if stats.get("triangles", 0) > int(self.config.get("unreal.max_recommended_triangles", 250000)):
            ue_notes.append("Exceeds 250k budget — enable Nanite or decimate")
        if not ue_notes:
            ue_notes.append("Ready for Blender 5.1 / Unreal Engine 5.8 export (100x scale recommended)")
        return {"mesh_path": str(mesh_path), "geometry": stats, "ue_readiness": "; ".join(ue_notes)}

    def execute_command(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        mesh_path: Optional[str] = None,
        allow_procedural_fallback: bool = True,
        execute_blender: bool = False,
        confirm_destructive: bool = False,
    ) -> Dict[str, Any]:
        """High-level co-pilot entry point routing requests and chaining multi-stage 3D workflows."""
        plan = self.understanding.analyze(prompt=prompt, image_path=image_path, mesh_path=mesh_path)
        self.logs.record_event("intelligence", "plan", "ok", {"task_type": plan["task_type"], "model": plan["selected_model"]})

        task_type = plan["task_type"]
        secondary = list(plan.get("secondary_tasks") or [])
        params = plan.get("parameters") or {}
        resolved_image = plan["resolved_inputs"].get("image_path")
        resolved_mesh = plan["resolved_inputs"].get("mesh_path")
        result: Dict[str, Any] = {"plan": plan}
        current_mesh = resolved_mesh

        if task_type == "image_to_3d" and resolved_image:
            gen = self.image_to_3d.generate(
                image_path=resolved_image,
                steps=params.get("steps", 25),
                guidance=params.get("guidance", 5.0),
                octree_resolution=params.get("octree_resolution", 256),
            )
            result["generation"] = gen
            current_mesh = gen.get("glb_path") or gen.get("mesh_path")
        elif task_type == "text_to_3d":
            gen = self.text_to_3d.generate(
                prompt=prompt,
                style=params.get("style"),
                dimensions=params.get("dimensions"),
                steps=params.get("steps"),
                octree_resolution=params.get("octree_resolution"),
                allow_procedural_fallback=allow_procedural_fallback,
            )
            result["generation"] = gen
            current_mesh = gen.get("glb_path") or gen.get("mesh_path")
        elif task_type == "geometry_process" and resolved_mesh:
            wants_opt = bool(params.get("wants_optimization") or params.get("target_faces"))
            proc = self.geometry.process(
                mesh_path=resolved_mesh,
                optimize=wants_opt if wants_opt else True,
                target_faces=params.get("target_faces"),
            )
            result["geometry"] = proc
            current_mesh = proc.get("mesh_path")
        elif task_type == "material_texture" and resolved_mesh:
            tex = self.texture.apply_material(
                mesh_path=resolved_mesh,
                prompt=prompt,
                preset=params.get("material_preset"),
                image_path=resolved_image,
                resolution=params.get("texture_resolution"),
                bake_mesh_maps=True,
            )
            result["texture"] = tex
            current_mesh = tex.get("glb_path") or tex.get("mesh_path")
        elif task_type == "blender_operation":
            task_plan = self.blender_intelligence.plan(
                prompt=prompt,
                asset_path=resolved_mesh,
                confirm_destructive=confirm_destructive,
            )
            ops = self.blender_intelligence._task_plan_to_response(prompt, task_plan)
            result["blender_plan"] = ops
            if task_plan.needs_clarification:
                result["clarification_required"] = True
                result["clarification_question"] = task_plan.clarification_question
            elif execute_blender:
                result["blender_execution"] = self.blender_controller.execute_plan(
                    task_plan,
                    context=self.blender_intelligence.context,
                    confirm_destructive=confirm_destructive,
                    local_mesh_path=resolved_mesh,
                )
        elif task_type == "unreal_export" and resolved_mesh:
            result["unreal_export"] = self.unreal_exporter.prepare_asset(
                mesh_path=resolved_mesh,
                asset_name=params.get("asset_name"),
            )
        elif task_type == "inspect_asset":
            result["inspection"] = self._inspect_mesh_bundle(resolved_mesh)
        elif task_type == "assistant_advice":
            result["advisory"] = True
        else:
            result["note"] = "Analyzed request; provide a prompt description, upload an image, or generate a base mesh first."

        # Chain secondary stages requested in compound instructions (e.g. create -> apply/bake material -> rig/animate -> export Unreal)
        for sec in secondary:
            if not current_mesh or not Path(str(current_mesh)).is_file():
                break
            if sec == "geometry_process" and "geometry" not in result:
                proc = self.geometry.process(
                    mesh_path=current_mesh,
                    optimize=bool(params.get("wants_optimization") or params.get("target_faces")),
                    target_faces=params.get("target_faces"),
                )
                result["geometry"] = proc
                current_mesh = proc.get("mesh_path")
            elif sec == "material_texture" and "texture" not in result:
                tex = self.texture.apply_material(
                    mesh_path=current_mesh,
                    prompt=prompt,
                    preset=params.get("material_preset"),
                    resolution=params.get("texture_resolution"),
                    bake_mesh_maps=True,
                )
                result["texture"] = tex
                current_mesh = tex.get("glb_path") or tex.get("mesh_path")
            elif sec == "blender_operation" and "blender_plan" not in result:
                bl_prompt = f"Open Blender and import this model, {prompt}"
                bl_plan_obj = self.blender_intelligence.plan(
                    prompt=bl_prompt,
                    asset_path=current_mesh,
                    confirm_destructive=confirm_destructive,
                )
                bl_ops = self.blender_intelligence._task_plan_to_response(bl_prompt, bl_plan_obj)
                result["blender_plan"] = bl_ops
                if execute_blender and not bl_plan_obj.needs_clarification:
                    result["blender_execution"] = self.blender_controller.execute_plan(
                        bl_plan_obj,
                        context=self.blender_intelligence.context,
                        confirm_destructive=confirm_destructive,
                        local_mesh_path=current_mesh,
                    )
            elif sec == "unreal_export" and "unreal_export" not in result:
                ue = self.unreal_exporter.prepare_asset(
                    mesh_path=current_mesh,
                    asset_name=params.get("asset_name"),
                )
                result["unreal_export"] = ue

        if current_mesh and Path(str(current_mesh)).is_file():
            self.understanding.context.active_mesh_path = str(current_mesh)

        assist = self.understanding.assistant.respond(prompt=prompt, plan=plan, result=result)
        result["assistant_reply"] = assist["reply"]
        result["suggestions"] = assist["suggestions"]
        if (prompt or "").strip():
            self.understanding.context.append_chat("user", prompt.strip(), {"task_type": task_type})
            self.understanding.context.append_chat("assistant", assist["reply"], {"mesh_path": current_mesh})

        self.storage.save_checkpoint("last_command", result)
        return result

    def shutdown(self) -> None:
        self.models.unload_all()
        self.tasks.shutdown()
        if self._blender_controller is not None:
            self._blender_controller.disconnect()
        self.logs.record_event("core", "shutdown", "ok")


_DEFAULT_CORE: Optional[RedAICore] = None


def get_core(config_path: Optional[Path | str] = None, reset: bool = False) -> RedAICore:
    global _DEFAULT_CORE
    if _DEFAULT_CORE is None or reset:
        _DEFAULT_CORE = RedAICore(config_path=config_path)
    return _DEFAULT_CORE
