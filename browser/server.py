"""Stage 7: FastAPI REST Backend and Dark Futuristic Web Studio for RED AI."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from core import RedAIError, get_core

STATIC_DIR = Path(__file__).resolve().parent / "static"


class UnderstandRequest(BaseModel):
    prompt: str = ""
    image_path: Optional[str] = None
    mesh_path: Optional[str] = None


class AssistantChatRequest(BaseModel):
    prompt: str = ""
    image_path: Optional[str] = None
    mesh_path: Optional[str] = None
    allow_procedural_fallback: bool = True
    execute_blender: bool = False
    confirm_destructive: bool = False


class TextTo3DRequest(BaseModel):
    prompt: str
    style: Optional[str] = None
    steps: Optional[int] = 25
    octree_resolution: Optional[int] = 256
    seed: Optional[int] = 1234
    allow_procedural_fallback: bool = True
    project_colors: bool = True
    enhance_prompt: bool = True
    export_formats: List[str] = Field(default_factory=lambda: ["glb", "obj"])
    async_mode: bool = False


class GeometryRequest(BaseModel):
    mesh_path: str
    optimize: bool = False
    target_faces: Optional[int] = None
    generate_uvs: bool = True


class MaterialRequest(BaseModel):
    mesh_path: str
    prompt: str = ""
    preset: Optional[str] = None
    image_path: Optional[str] = None
    resolution: int = 512
    prefer_hunyuan_paint: bool = False


class BlenderRequest(BaseModel):
    prompt: str = ""
    asset_path: Optional[str] = None
    execute: bool = False
    confirm_destructive: bool = False
    operations: Optional[List[Dict[str, Any]]] = None


class UnrealExportRequest(BaseModel):
    mesh_path: str
    asset_name: Optional[str] = None
    scale_to_centimeters: bool = False


class SettingsUpdateRequest(BaseModel):
    updates: Dict[str, Any]


def create_app(core_instance=None) -> FastAPI:
    core = core_instance or get_core()
    app = FastAPI(title="RED AI CORE Studio", version=str(core.config.get("app.version", "1.0.0")))

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index():
        index = STATIC_DIR / "index.html"
        if not index.is_file():
            return HTMLResponse("<h1>RED AI Studio UI missing</h1>", status_code=404)
        return HTMLResponse(index.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def api_health():
        return {
            "status": "ok",
            "app": core.config.get("app.name"),
            "version": core.config.get("app.version"),
            "environment": core.config.environment,
            "hardware": core.hardware.snapshot(),
            "models": core.models.status(),
            "blender": core.blender_controller.status(),
            "storage": core.storage.storage_health(),
        }

    @app.get("/api/diagnostics")
    def api_diagnostics():
        return core.diagnostics()

    @app.post("/api/understand")
    def api_understand(req: UnderstandRequest):
        return core.understanding.analyze(prompt=req.prompt, image_path=req.image_path, mesh_path=req.mesh_path)

    @app.post("/api/assistant/chat")
    def api_assistant_chat(req: AssistantChatRequest):
        try:
            res = core.execute_command(
                prompt=req.prompt,
                image_path=req.image_path,
                mesh_path=req.mesh_path,
                allow_procedural_fallback=req.allow_procedural_fallback,
                execute_blender=req.execute_blender,
                confirm_destructive=req.confirm_destructive,
            )
            res["chat_history"] = core.understanding.context.gradio_chat_messages()
            res["active_mesh_path"] = core.understanding.context.active_mesh_path
            return res
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.get("/api/assistant/history")
    def api_assistant_history():
        return {
            "messages": core.understanding.context.gradio_chat_messages(),
            "active_mesh_path": core.understanding.context.active_mesh_path,
        }

    @app.post("/api/assistant/clear")
    def api_assistant_clear():
        core.understanding.context.clear_chat()
        return {"cleared": True, "messages": []}

    @app.post("/api/assets/upload-image")
    async def api_upload_reference_image(file: UploadFile = File(...)):
        assets_dir = core.config.path("assets_dir") / "uploads"
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe_name = core.files.sanitize_filename(Path(file.filename or "upload.png").stem, fallback="upload")
        ext = Path(file.filename or "upload.png").suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(status_code=400, detail="Upload PNG, JPG, JPEG, or WEBP image.")
        dest = assets_dir / f"{safe_name}{ext}"
        dest.write_bytes(await file.read())
        core.understanding.context.active_image_path = str(dest)
        return {"image_path": str(dest), "filename": dest.name}

    @app.post("/api/generate/text")
    def api_generate_text(req: TextTo3DRequest):
        try:
            if req.async_mode:
                rec = core.tasks.submit(
                    "text_to_3d",
                    f"Text-to-3D: {req.prompt[:60]}",
                    core.text_to_3d.generate,
                    prompt=req.prompt,
                    style=req.style,
                    steps=req.steps,
                    octree_resolution=req.octree_resolution,
                    seed=req.seed,
                    export_formats=req.export_formats,
                    allow_procedural_fallback=req.allow_procedural_fallback,
                    project_colors=req.project_colors,
                    enhance_prompt=req.enhance_prompt,
                )
                return {"queued": True, "task": rec.to_dict()}
            return core.text_to_3d.generate(
                prompt=req.prompt,
                style=req.style,
                steps=req.steps,
                octree_resolution=req.octree_resolution,
                seed=req.seed,
                export_formats=req.export_formats,
                allow_procedural_fallback=req.allow_procedural_fallback,
                project_colors=req.project_colors,
                enhance_prompt=req.enhance_prompt,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/generate/image")
    async def api_generate_image(
        file: UploadFile = File(...),
        steps: int = Form(25),
        guidance: float = Form(5.0),
        octree_resolution: int = Form(256),
        seed: int = Form(1234),
        remove_background: bool = Form(True),
        project_colors: bool = Form(True),
    ):
        assets_dir = core.config.path("assets_dir") / "uploads"
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe_name = core.files.sanitize_filename(Path(file.filename or "upload.png").stem, fallback="upload")
        ext = Path(file.filename or "upload.png").suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(status_code=400, detail="Upload PNG, JPG, JPEG, or WEBP image.")
        dest = assets_dir / f"{safe_name}{ext}"
        dest.write_bytes(await file.read())
        try:
            return core.image_to_3d.generate(
                image_path=dest,
                steps=steps,
                guidance=guidance,
                octree_resolution=octree_resolution,
                seed=seed,
                remove_background=remove_background,
                project_colors=project_colors,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code, "uploaded_image": str(dest)})

    @app.post("/api/geometry/process")
    def api_geometry_process(req: GeometryRequest):
        try:
            return core.geometry.process(
                mesh_path=req.mesh_path,
                optimize=req.optimize,
                target_faces=req.target_faces,
                generate_uvs=req.generate_uvs,
            )
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/materials/presets")
    def api_material_presets():
        return {"presets": core.texture.list_presets(), "hunyuan_paint": core.texture.hunyuan_paint_status()}

    @app.post("/api/materials/apply")
    def api_materials_apply(req: MaterialRequest):
        try:
            return core.texture.apply_material(
                mesh_path=req.mesh_path,
                prompt=req.prompt,
                preset=req.preset,
                image_path=req.image_path,
                resolution=req.resolution,
                prefer_hunyuan_paint=req.prefer_hunyuan_paint,
            )
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/library")
    def api_library_list(q: str = "", source_type: Optional[str] = None, limit: int = 100):
        return {"assets": core.library.list_assets(query=q, source_type=source_type, limit=limit)}

    @app.get("/api/library/{asset_id}")
    def api_library_get(asset_id: str):
        item = core.library.get_asset(asset_id)
        if not item:
            raise HTTPException(status_code=404, detail="Asset not found")
        return item

    @app.delete("/api/library/{asset_id}")
    def api_library_delete(asset_id: str):
        if not core.library.delete_asset(asset_id):
            raise HTTPException(status_code=404, detail="Asset not found")
        return {"deleted": asset_id}

    @app.get("/api/blender/status")
    def api_blender_status():
        return core.blender_controller.status()

    @app.post("/api/blender/plan")
    def api_blender_plan(req: BlenderRequest):
        try:
            return core.blender_intelligence.translate(
                prompt=req.prompt,
                asset_path=req.asset_path,
                confirm_destructive=req.confirm_destructive,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/blender/execute")
    def api_blender_execute(req: BlenderRequest):
        try:
            if req.operations is not None:
                ops = req.operations
                plan = {"operations": ops}
            else:
                plan = core.blender_intelligence.translate(
                    prompt=req.prompt,
                    asset_path=req.asset_path,
                    confirm_destructive=req.confirm_destructive,
                )
                ops = plan["operations"]
            if not req.execute:
                bundle = core.blender_intelligence.save_instruction_bundle(plan)
                return {"plan": plan, "bundle_path": str(bundle), "executed_live": False}
            exec_res = core.blender_controller.execute_batch(ops, confirm_destructive=req.confirm_destructive)
            return {"plan": plan, "execution": exec_res}
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/unreal/export")
    def api_unreal_export(req: UnrealExportRequest):
        try:
            return core.unreal_exporter.prepare_asset(
                mesh_path=req.mesh_path,
                asset_name=req.asset_name,
                scale_to_centimeters=req.scale_to_centimeters,
            )
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/tasks")
    def api_tasks(limit: int = 50):
        return {"tasks": core.tasks.list_tasks(limit=limit)}

    @app.get("/api/tasks/{task_id}")
    def api_task_detail(task_id: str):
        rec = core.tasks.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Task not found")
        return rec.to_dict()

    @app.get("/api/settings")
    def api_settings_get():
        return core.config.to_dict()

    @app.post("/api/settings")
    def api_settings_update(req: SettingsUpdateRequest):
        for k, v in req.updates.items():
            core.config.set(k, v)
        saved = core.config.save_user_config()
        return {"saved_to": str(saved), "config": core.config.to_dict()}

    @app.post("/api/storage/backup")
    def api_storage_backup(include_outputs: bool = True):
        return core.storage.create_backup_archive(include_outputs=include_outputs)

    @app.get("/api/storage/recovery")
    def api_storage_recovery():
        return core.storage.latest_session_recovery()

    @app.get("/api/logs")
    def api_logs(limit: int = 150, level: Optional[str] = None):
        return {"logs": core.logs.recent_logs(limit=limit, level=level), "events": core.logs.recent_events(limit=50)}

    @app.get("/api/files/download")
    def api_file_download(path: str):
        download_roots = [
            core.config.path("output_dir"),
            core.config.path("exports_dir"),
            core.config.path("model_library_dir"),
            core.config.path("backups_dir"),
            core.config.path("assets_dir"),
        ]
        candidate = Path(path).resolve()
        if not any(_is_subpath(candidate, r) for r in download_roots):
            raise HTTPException(status_code=403, detail="Access outside downloadable artifact directories blocked.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path=str(candidate), filename=candidate.name)

    return app


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root.resolve())
        return True
    except ValueError:
        return False


app = create_app()


if __name__ == "__main__":
    cfg = get_core().config
    uvicorn.run(app, host=str(cfg.get("browser.host", "0.0.0.0")), port=int(cfg.get("browser.port", 7860)))
