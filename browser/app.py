"""Stage 7: RED AI Visual Browser Interface (Dark Futuristic HUD across all 10 tabs)."""
from __future__ import annotations

import argparse
import html
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from core import RedAIError, get_core
from engines.texture.pbr_generator import MATERIAL_PRESETS

RED_AI_CSS = """
:root {
    --red-neon: #ff1e42;
    --blue-neon: #00d2ff;
    --bg-deep: #05070e;
    --panel-bg: #0b1121;
    --border-c: #1c2847;
}
body, .gradio-container {
    background: radial-gradient(circle at 12% 8%, rgba(255,30,66,0.14), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(0,210,255,0.12), transparent 38%),
                #05070e !important;
    color: #e8eefc !important;
    font-family: "Segoe UI", Inter, system-ui, sans-serif !important;
}
.red-ai-hero {
    border: 1px solid rgba(255,30,66,0.48);
    border-radius: 14px;
    padding: 16px 20px;
    background: linear-gradient(100deg, rgba(255,30,66,0.18), rgba(11,17,33,0.94) 52%, rgba(0,210,255,0.14));
    box-shadow: 0 8px 32px rgba(0,0,0,0.45);
    margin-bottom: 10px;
}
.red-ai-hero-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
.red-ai-title { font-size: 1.45rem; font-weight: 800; letter-spacing: 0.06em; color: #fff; margin: 0; }
.red-ai-sub { color: #9db0d1; font-size: 0.85rem; margin-top: 4px; }
.red-ai-badges { display: flex; flex-wrap: wrap; gap: 8px; }
.hud-pill {
    padding: 5px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
    background: rgba(15,24,46,0.9); border: 1px solid #23335c; color: #cbd9f4;
}
.hud-pill.ok { border-color: rgba(0,210,255,0.6); color: #7ae9ff; }
.hud-pill.warn { border-color: rgba(255,30,66,0.65); color: #ff8fa3; }
.hud-card {
    background: rgba(11,17,33,0.92); border: 1px solid #1c2847; border-radius: 12px;
    padding: 14px 16px; margin-bottom: 10px;
}
.hud-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin: 8px 0; }
.hud-stat {
    background: #080d1b; border: 1px solid #1b2744; border-radius: 10px; padding: 10px 12px;
}
.hud-stat .k { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; color: #8497b8; }
.hud-stat .v { font-size: 1.02rem; font-weight: 700; color: #fff; margin-top: 3px; word-break: break-word; }
.hud-bar-wrap { background: #070b16; border: 1px solid #1b2744; border-radius: 999px; height: 10px; overflow: hidden; margin-top: 6px; }
.hud-bar-fill { height: 100%; background: linear-gradient(90deg, #ff1e42, #00d2ff); }
.hud-step-list { display: flex; flex-direction: column; gap: 8px; }
.hud-step {
    background: #080d1b; border-left: 3px solid #00d2ff; border-radius: 8px; padding: 9px 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 0.86rem;
}
.hud-log-box {
    max-height: 460px; overflow-y: auto; background: #060a14; border: 1px solid #1b2744;
    border-radius: 10px; padding: 10px; font-family: Consolas, monospace; font-size: 0.8rem;
}
.hud-log-row { padding: 4px 6px; border-bottom: 1px solid rgba(28,40,71,0.45); display: flex; gap: 10px; }
.lvl-INFO { color: #5ce1ff; font-weight: 700; }
.lvl-WARNING { color: #ffd166; font-weight: 700; }
.lvl-ERROR { color: #ff4d6d; font-weight: 700; }
button.primary {
    background: linear-gradient(135deg, #ff1e42, #b80024) !important;
    border: 1px solid #ff4d6d !important;
    box-shadow: 0 0 16px rgba(255,30,66,0.28) !important;
}
"""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _stat_tile(label: str, value: Any) -> str:
    return f"<div class='hud-stat'><div class='k'>{_esc(label)}</div><div class='v'>{_esc(value)}</div></div>"


def _render_hero_html(core) -> str:
    hw = core.hardware.snapshot()
    gpu = hw["gpu"]
    mem = hw["memory"]
    bl = core.blender_controller.status()
    ds = core.image_to_3d.availability()
    gpu_label = gpu.get("primary_gpu") or "CPU Mode"
    vram_label = f"{gpu.get('free_vram_gb', 0)}/{gpu.get('total_vram_gb', 0)} GB VRAM" if gpu.get("total_vram_gb") else "No GPU VRAM"
    ds_pill = "<span class='hud-pill ok'>Dataset Ready</span>" if ds["shape_checkpoint"] else "<span class='hud-pill warn'>Dataset Not Attached</span>"
    cuda_pill = "<span class='hud-pill ok'>CUDA Active</span>" if gpu.get("cuda_available") else "<span class='hud-pill warn'>CPU Only</span>"
    bl_pill = "<span class='hud-pill ok'>Blender 5.1 Live</span>" if bl["bridge_connected"] else "<span class='hud-pill'>Blender Offline</span>"
    return (
        "<div class='red-ai-hero'>"
        "<div class='red-ai-hero-top'>"
        "<div>"
        "<div class='red-ai-title'>🔴 RED AI CORE STUDIO</div>"
        "<div class='red-ai-sub'>Hunyuan3D-2.1 • Text-to-Image-to-3D • Geometry & PBR Materials • Blender 5.1 • Unreal Engine 5.8</div>"
        "</div>"
        "<div class='red-ai-badges'>"
        f"<span class='hud-pill ok'>Env: {_esc(core.config.environment.upper())}</span>"
        f"<span class='hud-pill'>{_esc(gpu_label)} ({_esc(vram_label)})</span>"
        f"<span class='hud-pill'>RAM Free: {_esc(mem['ram_available_gb'])}/{_esc(mem['ram_total_gb'])} GB</span>"
        f"{cuda_pill}{ds_pill}{bl_pill}"
        "</div></div></div>"
    )


def _render_result_card(title: str, tiles: List[tuple[str, Any]], note: str = "") -> str:
    grid = "".join(_stat_tile(k, v) for k, v in tiles)
    note_html = f"<p style='margin:8px 0 0;color:#9db0d1;font-size:0.86rem'>{_esc(note)}</p>" if note else ""
    return f"<div class='hud-card'><strong style='color:#fff;font-size:0.98rem'>{_esc(title)}</strong><div class='hud-grid'>{grid}</div>{note_html}</div>"


def _render_gpu_dashboard(core) -> str:
    diag = core.diagnostics()
    gpu = diag["gpu"]
    mem = diag["memory"]
    disk = diag["disk"]
    total_vram = float(gpu.get("total_vram_gb") or 0.0)
    free_vram = float(gpu.get("free_vram_gb") or 0.0)
    used_vram = max(0.0, total_vram - free_vram)
    vram_pct = round((used_vram / total_vram) * 100.0, 1) if total_vram > 0 else 0.0
    ram_pct = float(mem.get("ram_percent", 0.0))
    disk_pct = float(disk.get("kaggle_budget_used_pct", 0.0)) if core.config.environment == "kaggle" else float(disk.get("fs_used_pct", 0.0))

    bars = (
        f"<div class='hud-card'><strong>Live Hardware Telemetry</strong><div class='hud-grid'>"
        f"<div class='hud-stat'><div class='k'>GPU ({_esc(gpu.get('primary_gpu') or 'None')})</div>"
        f"<div class='v'>{used_vram:.2f} / {total_vram:.2f} GB Used</div>"
        f"<div class='hud-bar-wrap'><div class='hud-bar-fill' style='width:{vram_pct}%'></div></div></div>"
        f"<div class='hud-stat'><div class='k'>System RAM</div>"
        f"<div class='v'>{mem['ram_used_gb']} / {mem['ram_total_gb']} GB ({ram_pct}%)</div>"
        f"<div class='hud-bar-wrap'><div class='hud-bar-fill' style='width:{ram_pct}%'></div></div></div>"
        f"<div class='hud-stat'><div class='k'>Workspace Storage</div>"
        f"<div class='v'>{disk['workspace_used_gb']} GB ({disk_pct}%)</div>"
        f"<div class='hud-bar-wrap'><div class='hud-bar-fill' style='width:{min(100.0, disk_pct)}%'></div></div></div>"
        "</div></div>"
    )

    deps = diag["dependencies"]
    dep_badges = "".join(
        f"<span class='hud-pill {'ok' if info.get('installed') else 'warn'}'>{_esc(name)}: {_esc(info.get('version') or 'missing')}</span>"
        for name, info in deps.items()
    )
    loaded_models = diag.get("models") or {}
    model_tiles = "".join(
        _stat_tile(m_name, "LOADED IN VRAM" if m_info.get("loaded") else f"Lazy ({m_info.get('min_vram_gb', 0)} GB min)")
        for m_name, m_info in loaded_models.items()
    ) or _stat_tile("Models", "No models registered yet")

    return (
        bars
        + f"<div class='hud-card'><strong>Dataset & Model Slots</strong><div class='hud-grid'>"
        + _stat_tile("Checkpoint", "Found" if diag["shape_checkpoint_exists"] else "Missing")
        + _stat_tile("Config YAML", "Found" if diag["shape_config_exists"] else "Missing")
        + _stat_tile("Hunyuan Source", "Ready" if diag["repo_exists"] else "Missing")
        + model_tiles
        + f"</div></div><div class='hud-card'><strong>Runtime Packages</strong><div class='red-ai-badges' style='margin-top:8px'>{dep_badges}</div></div>"
    )


def _render_logs_html(core, level: str = "ALL") -> str:
    lvl = None if level == "ALL" else level
    entries = list(reversed(core.logs.recent_logs(limit=120, level=lvl)))
    if not entries:
        return "<div class='hud-log-box'><div class='hud-log-row'>No log entries recorded yet for this filter.</div></div>"
    rows = []
    for e in entries:
        lv = _esc(e.get("level", "INFO"))
        rows.append(
            f"<div class='hud-log-row'>"
            f"<span style='color:#6b7d9e;min-width:140px'>{_esc(e.get('timestamp', '')[:19].replace('T', ' '))}</span>"
            f"<span class='lvl-{lv}' style='min-width:65px'>{lv}</span>"
            f"<span style='color:#9db0d1;min-width:115px'>{_esc(e.get('logger', ''))}</span>"
            f"<span style='color:#e8eefc'>{_esc(e.get('message', ''))}</span>"
            f"</div>"
        )
    return f"<div class='hud-log-box'>{''.join(rows)}</div>"


def _library_table_and_choices(core, query: str = ""):
    assets = core.library.list_assets(query=query, limit=100)
    rows = []
    choices = []
    for a in assets:
        meta = a.get("metadata") or {}
        geo = meta.get("geometry") or {}
        size_kb = round(float(meta.get("size_bytes", 0)) / 1024.0, 1)
        rows.append([
            a["asset_id"],
            a["name"],
            a["source_type"],
            (a.get("prompt") or "")[:60],
            str(geo.get("faces", "-")),
            f"{size_kb} KB",
            a["created_at"][:19].replace("T", " "),
        ])
        choices.append((f"{a['name']} ({a['asset_id']})", a["asset_id"]))
    return rows, choices


def build_gradio_interface():
    core = get_core()

    def _file_box(label: str, height: Optional[int] = None, interactive: bool = True):
        kw: Dict[str, Any] = {"label": label, "interactive": interactive}
        if height is not None and "height" in inspect.signature(gr.File.__init__).parameters:
            kw["height"] = height
        return gr.File(**kw)
    def _resolve_file(file_obj):
        if isinstance(file_obj, (list, tuple)):
            file_obj = file_obj[0] if file_obj else None
        if file_obj is None:
            return None
        return getattr(file_obj, "name", file_obj)

    def _run_command(prompt: str):
        try:
            res = core.execute_command(prompt=prompt, allow_procedural_fallback=True)
            plan = res["plan"]
            gen = res.get("generation") or res.get("geometry") or res.get("texture") or {}
            mesh = gen.get("glb_path") or gen.get("mesh_path")
            card = _render_result_card(
                "Command Executed",
                [
                    ("Detected Task", plan["task_type"]),
                    ("Selected Model", plan["selected_model"]),
                    ("Confidence", f"{int(plan['confidence'] * 100)}%"),
                    ("Output File", Path(mesh).name if mesh else "No mesh output"),
                ],
                note=gen.get("message") or res.get("note") or "",
            )
            return mesh, mesh, card, json.dumps(res, indent=2), _render_hero_html(core)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_text3d(prompt: str, style: str, steps: int, octree: int, seed: int, allow_fallback: bool):
        try:
            res = core.text_to_3d.generate(
                prompt=prompt,
                style=style,
                steps=int(steps),
                octree_resolution=int(octree),
                seed=int(seed),
                allow_procedural_fallback=bool(allow_fallback),
            )
            geo = res.get("geometry") or {}
            card = _render_result_card(
                "Text-to-3D Result",
                [
                    ("Pipeline", res.get("pipeline", "text_to_3d")),
                    ("Neural Model", "Yes" if res.get("neural_generation") else "CPU Fallback"),
                    ("Vertices / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Duration", f"{res.get('duration_sec', '-')}s"),
                ],
                note=res.get("message", ""),
            )
            return res["glb_path"], res["glb_path"], card, json.dumps(res, indent=2), _render_hero_html(core)
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _run_image3d(image, steps: int, guidance: float, octree: int, seed: int, rembg: bool, project_colors: bool):
        if image is None:
            raise gr.Error("Upload an input image first.")
        try:
            res = core.image_to_3d.generate(
                image_path=image,
                steps=int(steps),
                guidance=float(guidance),
                octree_resolution=int(octree),
                seed=int(seed),
                remove_background=bool(rembg),
                project_colors=bool(project_colors),
                export_formats=["glb"],
            )
            geo = res.get("geometry") or {}
            card = _render_result_card(
                "Image-to-3D Complete",
                [
                    ("Engine", res.get("engine")),
                    ("Color Mode", res.get("color_mode")),
                    ("Vertices / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Duration", f"{res.get('duration_sec', '-')}s"),
                ],
                note=res.get("message", ""),
            )
            return res["glb_path"], res["glb_path"], card, json.dumps(res, indent=2), _render_hero_html(core)
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _process_mesh(mesh_file, optimize: bool, target_faces: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or upload a 3D model first.")
        try:
            res = core.geometry.process(mesh_path=target, optimize=bool(optimize), target_faces=int(target_faces), generate_uvs=True)
            a = res["after_stats"]
            b = res["before_stats"]
            card = _render_result_card(
                "Geometry Validated & Processed",
                [
                    ("Faces (Before → After)", f"{b['faces']} → {a['faces']}"),
                    ("UV Coordinates", "Present" if a["has_uvs"] else "Missing"),
                    ("Valid Geometry", "Yes" if a["valid_geometry"] else "Issues Found"),
                    ("Extents (m)", str(a["extents_m"])),
                ],
            )
            return res["mesh_path"], res["mesh_path"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _unreal_prep(mesh_file, name: str, cm_scale: bool):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or upload a 3D model first.")
        try:
            res = core.unreal_exporter.prepare_asset(mesh_path=target, asset_name=name or None, scale_to_centimeters=bool(cm_scale))
            card = _render_result_card(
                "Unreal Engine 5.8 Export Ready",
                [
                    ("Asset Name", res["asset_name"]),
                    ("UE Import Scale", f"{res['scale_recommendation']['ue_import_uniform_scale']}x"),
                    ("GLB Ready", Path(res["exports"]["glb"]).name),
                    ("FBX Status", "Exported" if res["exports"]["fbx"]["exported"] else "Use GLB or connect Blender"),
                ],
                note=f"Saved under {res['export_root']}",
            )
            return res["exports"]["glb"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _apply_material(mesh_file, preset: str, prompt: str, res_px: int, ref_image, project_img_colors: bool):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or upload a 3D model first.")
        img_target = _resolve_file(ref_image) or core.understanding.context.active_image_path
        try:
            res = core.texture.apply_material(
                mesh_path=target,
                preset=preset,
                prompt=prompt,
                image_path=img_target,
                resolution=int(res_px),
                project_image_colors=bool(project_img_colors),
            )
            card = _render_result_card(
                "Material Applied",
                [
                    ("Engine", res.get("engine")),
                    ("Preset / Mode", res.get("preset")),
                    ("Hunyuan3D-Paint", "Used" if res.get("paint_used") else "Unavailable on T4 shape dataset"),
                    ("GLB Size", f"{round(res.get('size_bytes', 0) / 1024.0, 1)} KB"),
                ],
            )
            return res["glb_path"], res["glb_path"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _refresh_library(query: str = ""):
        rows, choices = _library_table_and_choices(core, query)
        return rows, gr.update(choices=choices, value=choices[0][1] if choices else None)

    def _preview_library_asset(asset_id: Optional[str]):
        if not asset_id:
            raise gr.Error("Select an asset first.")
        item = core.library.get_asset(asset_id)
        if not item:
            raise gr.Error("Asset not found.")
        mesh = item["mesh_path"]
        core.understanding.context.active_mesh_path = mesh
        card = _render_result_card(
            item["name"],
            [
                ("Asset ID", item["asset_id"]),
                ("Source", item["source_type"]),
                ("Created", item["created_at"][:19].replace("T", " ")),
                ("Prompt", item.get("prompt") or "-"),
            ],
        )
        return mesh, mesh, card

    def _delete_library_asset(asset_id: Optional[str], query: str = ""):
        if asset_id:
            core.library.delete_asset(asset_id)
        return _refresh_library(query)

    def _blender_run(prompt: str, live_exec: bool, confirm_dest: bool):
        try:
            plan = core.blender_intelligence.translate(prompt=prompt, confirm_destructive=bool(confirm_dest))
            steps_html = "".join(
                f"<div class='hud-step'><span><strong>{_esc(op['action'])}</strong> — {_esc(op.get('params', {}))}</span>"
                f"<span class='hud-pill {'warn' if op.get('destructive') else 'ok'}'>{'DESTRUCTIVE' if op.get('destructive') else 'ALLOWLISTED'}</span></div>"
                for op in plan["operations"]
            )
            bundle_file = None
            if live_exec:
                exec_res = core.blender_controller.execute_batch(plan["operations"], confirm_destructive=bool(confirm_dest))
                summary = _render_result_card(
                    "Blender Execution",
                    [("Live Execution", str(exec_res.get("executed_live"))), ("Operations", exec_res.get("operation_count", 0))],
                    note=exec_res.get("reason", "Executed on live Blender 5.1 bridge."),
                )
                raw = json.dumps({"plan": plan, "execution": exec_res}, indent=2)
                if exec_res.get("bundle_path"):
                    bundle_file = exec_res["bundle_path"]
            else:
                bundle = core.blender_intelligence.save_instruction_bundle(plan)
                bundle_file = str(bundle)
                summary = _render_result_card(
                    "Blender Instruction Plan Ready",
                    [("Target Blender", plan["target_blender_version"]), ("Operations", len(plan["operations"])), ("Bundle", bundle.name)],
                    note="Download the instruction bundle or enable 'Execute on Live Blender 5.1 Bridge' on your Windows PC.",
                )
                raw = json.dumps({"plan": plan, "bundle_path": bundle_file}, indent=2)
            return summary + f"<div class='hud-step-list'>{steps_html}</div>", bundle_file, raw
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _save_settings(steps, guidance, octree, flashvdm, rembg, max_faces, pbr_res, ue_scale, blender_exe):
        core.config.set("generation.default_steps", int(steps))
        core.config.set("generation.default_guidance", float(guidance))
        core.config.set("generation.default_octree_resolution", int(octree))
        core.config.set("generation.enable_flashvdm", bool(flashvdm))
        core.config.set("generation.enable_background_removal", bool(rembg))
        core.config.set("geometry.target_max_faces", int(max_faces))
        core.config.set("materials.default_texture_resolution", int(pbr_res))
        core.config.set("unreal.unit_scale_cm", float(ue_scale))
        core.config.set("blender.executable_path", str(blender_exe or "").strip())
        saved_path = core.config.save_user_config()
        card = _render_result_card(
            "Settings Saved",
            [("Config File", saved_path.name), ("Default Steps", steps), ("Octree", octree), ("FlashVDM", "On" if flashvdm else "Off")],
            note=f"Saved to {saved_path}",
        )
        return card, json.dumps(core.config.to_dict(), indent=2), _render_hero_html(core)

    def _create_backup():
        res = core.storage.create_backup_archive(include_outputs=True)
        card = _render_result_card(
            "Verified Session Backup Created",
            [
                ("Archive", Path(res["backup_path"]).name),
                ("Files Included", res["file_count"]),
                ("Size", f"{round(res['size_bytes'] / (1024 * 1024), 2)} MB"),
                ("SHA256 Verified", "Yes" if res["verified"] else "No"),
            ],
            note="Download this backup ZIP before ending a temporary Kaggle session.",
        )
        return res["backup_path"], card

    def _unload_gpu_models():
        count = core.models.unload_all()
        core.models.clear_cuda_cache()
        return _render_gpu_dashboard(core), f"Unloaded {count} model(s) and cleared CUDA cache.", _render_hero_html(core)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "RED AI CORE Studio"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Base()
    if "css" in blocks_params:
        blocks_kwargs["css"] = RED_AI_CSS

    init_rows, init_choices = _library_table_and_choices(core)

    with gr.Blocks(**blocks_kwargs) as demo:
        hero_banner = gr.HTML(_render_hero_html(core))

        with gr.Tabs():
            with gr.Tab("1. Dashboard"):
                with gr.Row():
                    cmd_in = gr.Textbox(
                        label="Command Center",
                        placeholder="e.g. Create a futuristic military vehicle / Make this object more detailed / Make a realistic wooden table",
                        scale=4,
                    )
                    cmd_btn = gr.Button("Run Command", variant="primary", scale=1)
                with gr.Row():
                    with gr.Column(scale=2):
                        dash_3d = gr.Model3D(label="3D Viewport", height=460)
                    with gr.Column(scale=1):
                        dash_card = gr.HTML(_render_result_card("Ready", [("Status", "Waiting for command")], "Describe a 3D task or upload an image in Tab 3."))
                        dash_dl = _file_box("Download Output", interactive=False)
                        with gr.Accordion("Technical Details", open=False):
                            dash_out = gr.Code(label="Raw Response", language="json")
                cmd_btn.click(_run_command, inputs=[cmd_in], outputs=[dash_3d, dash_dl, dash_card, dash_out, hero_banner])

            with gr.Tab("2. Text-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t_prompt = gr.Textbox(label="Object Prompt", placeholder="Generate a realistic abandoned building")
                        t_style = gr.Textbox(label="Style", value="realistic")
                        t_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Steps")
                        t_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Octree Resolution")
                        t_seed = gr.Number(value=1234, label="Seed")
                        t_fallback = gr.Checkbox(value=True, label="Allow CPU parametric fallback when GPU/T2I unavailable")
                        t_btn = gr.Button("Generate 3D Model", variant="primary")
                        t_card = gr.HTML()
                        t_dl = _file_box("Download Model", interactive=False)
                    with gr.Column(scale=2):
                        t_model = gr.Model3D(label="3D Preview", height=520)
                with gr.Accordion("Generation Details", open=False):
                    t_status = gr.Code(label="Raw Result", language="json")
                t_btn.click(_run_text3d, [t_prompt, t_style, t_steps, t_octree, t_seed, t_fallback], [t_model, t_dl, t_card, t_status, hero_banner])

            with gr.Tab("3. Image-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i_img = gr.Image(label="Input Image", type="filepath", height=260)
                        with gr.Row():
                            i_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Steps")
                            i_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance")
                        i_oct = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Octree Resolution")
                        i_seed = gr.Number(value=1234, label="Seed")
                        i_rembg = gr.Checkbox(value=True, label="Remove Background (RGB)")
                        i_proj_color = gr.Checkbox(value=True, label="Project Input Image Colors (Fast Preview)")
                        i_btn = gr.Button("Generate 3D Model", variant="primary")
                        i_card = gr.HTML()
                        i_dl = _file_box("Download GLB", interactive=False)
                    with gr.Column(scale=2):
                        i_model = gr.Model3D(label="Generated 3D Model", height=540)
                with gr.Accordion("Generation Details", open=False):
                    i_status = gr.Code(label="Raw Result", language="json")
                i_btn.click(_run_image3d, [i_img, i_steps, i_cfg, i_oct, i_seed, i_rembg, i_proj_color], [i_model, i_dl, i_card, i_status, hero_banner])

            with gr.Tab("4. 3D Preview & UE 5.8 Export"):
                with gr.Row():
                    with gr.Column(scale=1):
                        p_file = _file_box("Mesh File (optional — uses active mesh if empty)", height=110)
                        p_opt = gr.Checkbox(value=False, label="Optimize / Decimate Mesh")
                        p_faces = gr.Number(value=25000, label="Target Max Faces")
                        p_btn = gr.Button("Repair Geometry & Unwrap UVs", variant="primary")
                        ue_name = gr.Textbox(label="UE 5.8 Static Mesh Name (optional)", placeholder="SM_Asset")
                        ue_cm = gr.Checkbox(value=False, label="Scale 100x to Centimeters")
                        ue_btn = gr.Button("Prepare Unreal Engine 5.8 Export")
                        p_card = gr.HTML()
                        p_dl = _file_box("Download Processed / UE Asset", interactive=False)
                    with gr.Column(scale=2):
                        p_model = gr.Model3D(label="Mesh Preview", height=520)
                with gr.Accordion("Geometry / Unreal Report Details", open=False):
                    p_report = gr.Code(label="Raw Report", language="json")
                p_btn.click(_process_mesh, [p_file, p_opt, p_faces], [p_model, p_dl, p_card, p_report])
                ue_btn.click(_unreal_prep, [p_file, ue_name, ue_cm], [p_dl, p_card, p_report])

            with gr.Tab("5. Materials"):
                with gr.Row():
                    with gr.Column(scale=1):
                        m_file = _file_box("Mesh File (optional — uses active mesh)", height=100)
                        m_img = gr.Image(label="Reference Image (optional)", type="filepath", height=160)
                        m_proj = gr.Checkbox(value=False, label="Project Reference Image Colors instead of PBR Preset")
                        m_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="brushed_steel", label="PBR Material Preset")
                        m_prompt = gr.Textbox(label="Material Description", placeholder="weathered olive military armor")
                        m_res = gr.Radio([512, 1024], value=512, label="Texture Resolution")
                        m_btn = gr.Button("Apply Material & Pack GLB", variant="primary")
                        m_card = gr.HTML()
                        m_dl = _file_box("Download Textured GLB", interactive=False)
                    with gr.Column(scale=2):
                        m_model = gr.Model3D(label="Textured Preview", height=520)
                with gr.Accordion("Material Technical Details", open=False):
                    m_out = gr.Code(label="Raw Material Report", language="json")
                m_btn.click(_apply_material, [m_file, m_preset, m_prompt, m_res, m_img, m_proj], [m_model, m_dl, m_card, m_out])

            with gr.Tab("6. Model Library"):
                with gr.Row():
                    lib_q = gr.Textbox(label="Search Library", placeholder="Search by name, prompt, or tag...", scale=3)
                    lib_btn = gr.Button("Refresh / Search", variant="primary", scale=1)
                lib_table = gr.Dataframe(
                    headers=["Asset ID", "Name", "Type", "Prompt", "Faces", "Size", "Created"],
                    value=init_rows,
                    interactive=False,
                    label="Saved Assets",
                )
                with gr.Row():
                    lib_pick = gr.Dropdown(choices=init_choices, value=init_choices[0][1] if init_choices else None, label="Select Asset", scale=3)
                    lib_load_btn = gr.Button("Preview Selected", variant="primary", scale=1)
                    lib_del_btn = gr.Button("Delete Selected", scale=1)
                with gr.Row():
                    lib_3d = gr.Model3D(label="Selected Model Preview", height=420)
                    with gr.Column():
                        lib_card = gr.HTML()
                        lib_dl = _file_box("Download Asset", interactive=False)
                lib_btn.click(_refresh_library, [lib_q], [lib_table, lib_pick])
                lib_load_btn.click(_preview_library_asset, [lib_pick], [lib_3d, lib_dl, lib_card])
                lib_del_btn.click(_delete_library_asset, [lib_pick, lib_q], [lib_table, lib_pick])

            with gr.Tab("7. Blender Control"):
                with gr.Row():
                    with gr.Column(scale=1):
                        b_prompt = gr.Textbox(label="Blender 5.1 Instruction", placeholder="Make a realistic wooden table / Add a camera / Unwrap the UVs")
                        with gr.Row():
                            b_q1 = gr.Button("Create Cube")
                            b_q2 = gr.Button("Wooden Table")
                            b_q3 = gr.Button("Studio Lighting")
                            b_q4 = gr.Button("Unreal FBX Prep")
                        b_live = gr.Checkbox(value=False, label="Execute on Live Blender 5.1 Bridge")
                        b_conf = gr.Checkbox(value=False, label="Confirm Destructive Operations")
                        b_btn = gr.Button("Plan / Execute Blender Action", variant="primary")
                        b_dl = _file_box("Download Blender Instruction Bundle", interactive=False)
                    with gr.Column(scale=1):
                        b_cards = gr.HTML(_render_result_card("Blender 5.1 Automation", [("Mode", "Allowlisted bpy Actions")], "Enter an instruction or use a quick preset."))
                with gr.Accordion("Raw Action Payload", open=False):
                    b_out = gr.Code(label="Raw JSON", language="json")
                b_q1.click(lambda: "Create a cube.", outputs=[b_prompt])
                b_q2.click(lambda: "Make a realistic wooden table.", outputs=[b_prompt])
                b_q3.click(lambda: "Add a camera and create studio lighting.", outputs=[b_prompt])
                b_q4.click(lambda: "Prepare this asset for Unreal Engine.", outputs=[b_prompt])
                b_btn.click(_blender_run, [b_prompt, b_live, b_conf], [b_cards, b_dl, b_out])

            with gr.Tab("8. Settings"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Default Diffusion Steps")
                        s_guidance = gr.Slider(1.0, 10.0, value=float(core.config.get("generation.default_guidance", 5.0)), step=0.5, label="Default Guidance Scale")
                        s_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Default Octree Resolution")
                        s_flash = gr.Checkbox(value=bool(core.config.get("generation.enable_flashvdm", True)), label="Enable FlashVDM Fast Decoding")
                        s_rembg = gr.Checkbox(value=bool(core.config.get("generation.enable_background_removal", True)), label="Enable Auto Background Removal")
                    with gr.Column(scale=1):
                        s_faces = gr.Number(value=int(core.config.get("geometry.target_max_faces", 100000)), label="Target Max Faces for Optimization")
                        s_pbr_res = gr.Radio([512, 1024, 2048], value=int(core.config.get("materials.default_texture_resolution", 1024)), label="Default PBR Texture Resolution")
                        s_ue_scale = gr.Number(value=float(core.config.get("unreal.unit_scale_cm", 100.0)), label="Unreal Engine Unit Scale (cm)")
                        s_blender_exe = gr.Textbox(value=str(core.config.get("blender.executable_path", "") or ""), label="Blender 5.1 Executable Path (local PC)")
                with gr.Row():
                    s_save_btn = gr.Button("Save Settings", variant="primary")
                    s_bkp_btn = gr.Button("Create Session Backup ZIP")
                s_card = gr.HTML()
                s_bkp_file = _file_box("Download Session Backup ZIP", interactive=False)
                with gr.Accordion("Advanced Raw Config", open=False):
                    s_out = gr.Code(label="Active Configuration", language="json", value=json.dumps(core.config.to_dict(), indent=2))
                s_save_btn.click(
                    _save_settings,
                    [s_steps, s_guidance, s_octree, s_flash, s_rembg, s_faces, s_pbr_res, s_ue_scale, s_blender_exe],
                    [s_card, s_out, hero_banner],
                )
                s_bkp_btn.click(_create_backup, outputs=[s_bkp_file, s_card])

            with gr.Tab("9. GPU Monitor"):
                with gr.Row():
                    g_btn = gr.Button("Refresh Telemetry", variant="primary")
                    g_unload_btn = gr.Button("Unload GPU Models & Free VRAM")
                g_status_msg = gr.Textbox(label="Memory Action Status", interactive=False)
                g_html = gr.HTML(_render_gpu_dashboard(core))
                with gr.Accordion("Raw Diagnostics JSON", open=False):
                    g_raw = gr.Code(label="Diagnostics", language="json", value=json.dumps(core.diagnostics(), indent=2))
                g_btn.click(
                    lambda: (_render_gpu_dashboard(core), json.dumps(core.diagnostics(), indent=2), _render_hero_html(core)),
                    outputs=[g_html, g_raw, hero_banner],
                )
                g_unload_btn.click(_unload_gpu_models, outputs=[g_html, g_status_msg, hero_banner])

            with gr.Tab("10. Logs"):
                with gr.Row():
                    l_lvl = gr.Radio(["ALL", "INFO", "WARNING", "ERROR"], value="ALL", label="Filter Level", scale=3)
                    l_btn = gr.Button("Refresh Logs", variant="primary", scale=1)
                l_html = gr.HTML(_render_logs_html(core, "ALL"))
                l_btn.click(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html])
                l_lvl.change(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch RED AI Gradio Interface")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Enable Gradio public share URL (recommended on Kaggle)")
    args = parser.parse_args()

    core = get_core()
    demo = build_gradio_interface()
    share = bool(args.share or core.config.environment == "kaggle")
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs = {
        "server_name": args.host,
        "server_port": args.port,
        "share": share,
        "show_error": True,
    }
    if "theme" not in inspect.signature(gr.Blocks.__init__).parameters and "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Base()
    if "css" not in inspect.signature(gr.Blocks.__init__).parameters and "css" in launch_params:
        launch_kwargs["css"] = RED_AI_CSS

    if hasattr(demo, "queue"):
        q_params = inspect.signature(demo.queue).parameters
        q_kwargs = {"max_size": 16}
        if "default_concurrency_limit" in q_params:
            q_kwargs["default_concurrency_limit"] = 1
        demo.queue(**q_kwargs)

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
