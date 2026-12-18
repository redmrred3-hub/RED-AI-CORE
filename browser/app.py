"""Stage 7: RED AI Minimal Pro Studio Interface (Gradio 5/6 + Live Telemetry)."""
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

RED_AI_SVG_MARK = """
<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M16 3L28 9.8V22.2L16 29L4 22.2V9.8L16 3Z" stroke="#e11d48" stroke-width="2" fill="rgba(225,29,72,0.12)"/>
  <path d="M16 3V16M16 16L28 9.8M16 16L4 9.8M16 16V29" stroke="#38bdf8" stroke-opacity="0.72" stroke-width="1.5"/>
  <circle cx="16" cy="16" r="2.6" fill="#ff2a55"/>
</svg>
"""

RED_AI_CSS = """
:root {
    --canvas: #07090f;
    --surface: #0d111c;
    --surface-2: #121827;
    --border-hair: rgba(255, 255, 255, 0.08);
    --border-focus: rgba(56, 189, 248, 0.55);
    --crimson: #e11d48;
    --crimson-hover: #f43f5e;
    --sky: #38bdf8;
    --txt: #eef2ff;
    --muted: #8b98b2;
}
body, .gradio-container {
    background: radial-gradient(900px circle at 15% -5%, rgba(225, 29, 72, 0.08), transparent 55%),
                radial-gradient(800px circle at 90% 0%, rgba(56, 189, 248, 0.07), transparent 50%),
                var(--canvas) !important;
    color: var(--txt) !important;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
footer { display: none !important; }
.gradio-container .contain { max-width: 1440px !important; }

/* Subtle refined panels & inputs (removing boxy default Gradio look) */
.block, .form, .panel, [data-testid="block"], .gr-box {
    background: rgba(13, 17, 28, 0.78) !important;
    border: 1px solid var(--border-hair) !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}
.form > .block { border: none !important; background: transparent !important; }
input, textarea, select, .wrap-inner, .secondary-wrap {
    background: var(--surface-2) !important;
    border: 1px solid var(--border-hair) !important;
    border-radius: 10px !important;
    color: var(--txt) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease !important;
}
input:focus, textarea:focus, select:focus {
    border-color: var(--border-focus) !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.14) !important;
    outline: none !important;
}
label span, .block > label {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
}

/* Dialogs & Accordions */
[role="dialog"], .modal-box, .accordion {
    background: #0b0f1a !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(14px) !important;
}

/* Minimal Navigation Tabs */
.tab-nav {
    border-bottom: 1px solid var(--border-hair) !important;
    gap: 4px !important;
    padding-bottom: 6px !important;
    margin-bottom: 12px !important;
}
.tab-nav button {
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 7px 12px !important;
    background: transparent !important;
    transition: color 0.18s ease, background-color 0.18s ease, border-color 0.18s ease !important;
}
.tab-nav button:hover {
    color: var(--txt) !important;
    background: rgba(255, 255, 255, 0.04) !important;
}
.tab-nav button.selected {
    color: #fff !important;
    background: rgba(225, 29, 72, 0.14) !important;
    border-color: rgba(225, 29, 72, 0.45) !important;
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, var(--crimson), #be123c) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    color: #fff !important;
    transition: transform 0.16s ease, box-shadow 0.2s ease, filter 0.18s ease !important;
}
button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(225, 29, 72, 0.32) !important;
    filter: brightness(1.06) !important;
}
button.secondary {
    background: var(--surface-2) !important;
    border: 1px solid var(--border-hair) !important;
    border-radius: 10px !important;
    color: var(--txt) !important;
    transition: border-color 0.18s ease, background-color 0.18s ease !important;
}
button.secondary:hover {
    border-color: rgba(56, 189, 248, 0.4) !important;
    background: rgba(56, 189, 248, 0.08) !important;
}

/* Animated Upload Dropzones */
@keyframes redaiFloat {
    0%, 100% { transform: translateY(0px); opacity: 0.78; }
    50% { transform: translateY(-4px); opacity: 1; }
}
@keyframes redaiPulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.82); }
}
[data-testid="image"] .upload-container,
[data-testid="file"] .upload-container,
.upload-button,
.file-preview-holder,
.image-container .svelte-1pijs61,
[data-testid="image"] > div > div > button,
[data-testid="file"] > div > button {
    border: 1.5px dashed rgba(148, 163, 184, 0.24) !important;
    border-radius: 12px !important;
    background: radial-gradient(circle at 50% 50%, rgba(56, 189, 248, 0.03), rgba(12, 16, 28, 0.85) 75%) !important;
    transition: border-color 0.25s cubic-bezier(0.16, 1, 0.3, 1),
                background 0.25s ease,
                transform 0.22s cubic-bezier(0.16, 1, 0.3, 1),
                box-shadow 0.25s ease !important;
}
[data-testid="image"]:hover .upload-container,
[data-testid="file"]:hover .upload-container,
[data-testid="image"] > div > div > button:hover,
[data-testid="file"] > div > button:hover {
    border-color: rgba(56, 189, 248, 0.58) !important;
    background: radial-gradient(circle at 50% 50%, rgba(56, 189, 248, 0.09), rgba(225, 29, 72, 0.04) 65%, rgba(12, 16, 28, 0.92)) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35), inset 0 0 24px rgba(56, 189, 248, 0.05) !important;
}
[data-testid="image"] svg.feather-upload,
[data-testid="file"] svg.feather-upload,
.upload-container svg {
    animation: redaiFloat 2.8s ease-in-out infinite !important;
    color: var(--sky) !important;
}

/* Header & HUD Cards */
.red-ai-header-bar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;
    padding: 13px 18px; border-radius: 14px;
    background: rgba(13, 17, 28, 0.88);
    border: 1px solid var(--border-hair);
    margin-bottom: 6px;
}
.red-ai-brand { display: flex; align-items: center; gap: 12px; }
.red-ai-wordmark { font-size: 1.05rem; font-weight: 700; letter-spacing: 0.08em; color: #fff; }
.red-ai-tag { font-size: 0.76rem; color: var(--muted); letter-spacing: 0.02em; }
.red-ai-badges { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.hud-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 0.74rem; font-weight: 500;
    background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border-hair); color: #cbd5e1;
}
.hud-pill.ok { border-color: rgba(56, 189, 248, 0.35); color: #bae6fd; background: rgba(56, 189, 248, 0.08); }
.hud-pill.warn { border-color: rgba(225, 29, 72, 0.4); color: #fecdd3; background: rgba(225, 29, 72, 0.1); }
.live-dot { width: 7px; height: 7px; border-radius: 50%; background: #38bdf8; display: inline-block; animation: redaiPulseDot 1.8s ease-in-out infinite; }
.hud-card {
    background: rgba(13, 17, 28, 0.72); border: 1px solid var(--border-hair); border-radius: 12px;
    padding: 14px 16px; margin-bottom: 10px;
}
.hud-card-title { font-size: 0.85rem; font-weight: 600; color: #fff; letter-spacing: 0.02em; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
.hud-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
.hud-stat {
    background: rgba(7, 9, 15, 0.65); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 10px; padding: 10px 12px;
}
.hud-stat .k { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.hud-stat .v { font-size: 0.98rem; font-weight: 600; color: #f8fafc; margin-top: 3px; word-break: break-word; }
.hud-bar-wrap { background: rgba(255,255,255,0.06); border-radius: 999px; height: 6px; overflow: hidden; margin-top: 8px; }
.hud-bar-fill { height: 100%; background: linear-gradient(90deg, var(--crimson), var(--sky)); transition: width 0.45s cubic-bezier(0.16, 1, 0.3, 1); }
.hud-step-list { display: flex; flex-direction: column; gap: 7px; }
.hud-step {
    background: rgba(7, 9, 15, 0.65); border-left: 2px solid var(--sky); border-radius: 8px; padding: 9px 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 0.84rem;
}
.hud-log-box {
    max-height: 460px; overflow-y: auto; background: #06080e; border: 1px solid var(--border-hair);
    border-radius: 10px; padding: 10px; font-family: "JetBrains Mono", Consolas, monospace; font-size: 0.78rem;
}
.hud-log-row { padding: 5px 6px; border-bottom: 1px solid rgba(255,255,255,0.04); display: flex; gap: 10px; }
.lvl-INFO { color: #38bdf8; font-weight: 600; }
.lvl-WARNING { color: #fbbf24; font-weight: 600; }
.lvl-ERROR { color: #fb7185; font-weight: 600; }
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
    vram_label = f"{gpu.get('free_vram_gb', 0)}/{gpu.get('total_vram_gb', 0)} GB" if gpu.get("total_vram_gb") else "CPU"
    ds_pill = "<span class='hud-pill ok'>Dataset Ready</span>" if ds["shape_checkpoint"] else "<span class='hud-pill warn'>Dataset Missing</span>"
    cuda_pill = "<span class='hud-pill ok'><span class='live-dot'></span>CUDA Active</span>" if gpu.get("cuda_available") else "<span class='hud-pill warn'>CPU Only</span>"
    bl_pill = "<span class='hud-pill ok'>Blender 5.1 Live</span>" if bl["bridge_connected"] else "<span class='hud-pill'>Blender Offline</span>"
    return (
        "<div class='red-ai-header-bar'>"
        "<div class='red-ai-brand'>"
        f"{RED_AI_SVG_MARK}"
        "<div>"
        "<div class='red-ai-wordmark'>RED AI <span style='color:#8b98b2;font-weight:500'>STUDIO</span></div>"
        "<div class='red-ai-tag'>Hunyuan3D-2.1 • Geometry &amp; PBR • Blender 5.1 • Unreal 5.8</div>"
        "</div>"
        "</div>"
        "<div class='red-ai-badges'>"
        f"<span class='hud-pill ok'>{_esc(core.config.environment.upper())}</span>"
        f"<span class='hud-pill'>{_esc(gpu_label)} ({_esc(vram_label)})</span>"
        f"<span class='hud-pill'>RAM {_esc(mem['ram_available_gb'])}/{_esc(mem['ram_total_gb'])} GB</span>"
        f"{cuda_pill}{ds_pill}{bl_pill}"
        "</div></div>"
    )


def _render_result_card(title: str, tiles: List[tuple[str, Any]], note: str = "") -> str:
    grid = "".join(_stat_tile(k, v) for k, v in tiles)
    note_html = f"<p style='margin:8px 0 0;color:#8b98b2;font-size:0.83rem'>{_esc(note)}</p>" if note else ""
    return f"<div class='hud-card'><div class='hud-card-title'><span>{_esc(title)}</span></div><div class='hud-grid'>{grid}</div>{note_html}</div>"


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

    smi = (gpu.get("nvidia_smi_devices") or [{}])[0]
    gpu_util = smi.get("utilization_pct")
    gpu_temp = smi.get("temperature_c")
    util_text = f"{gpu_util}%" if gpu_util is not None else ("Active" if gpu.get("cuda_available") else "Idle")
    temp_text = f"{gpu_temp}°C" if gpu_temp is not None else "--"

    bars = (
        "<div class='hud-card'>"
        "<div class='hud-card-title'><span>Live Hardware Telemetry</span>"
        "<span class='hud-pill ok'><span class='live-dot'></span>Auto-updating</span></div>"
        "<div class='hud-grid'>"
        f"<div class='hud-stat'><div class='k'>GPU VRAM ({_esc(gpu.get('primary_gpu') or 'None')})</div>"
        f"<div class='v'>{used_vram:.2f} / {total_vram:.2f} GB ({vram_pct}%)</div>"
        f"<div class='hud-bar-wrap'><div class='hud-bar-fill' style='width:{vram_pct}%'></div></div></div>"
        f"<div class='hud-stat'><div class='k'>GPU Load &amp; Temp</div>"
        f"<div class='v'>{_esc(util_text)} • {_esc(temp_text)}</div>"
        f"<div class='hud-bar-wrap'><div class='hud-bar-fill' style='width:{float(gpu_util or 0.0)}%'></div></div></div>"
        f"<div class='hud-stat'><div class='k'>System RAM (Process {mem['process_rss_mb']} MB)</div>"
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
    ) or _stat_tile("Models", "No models loaded yet")

    return (
        bars
        + "<div class='hud-card'><div class='hud-card-title'><span>Dataset &amp; Active Model Slots</span></div><div class='hud-grid'>"
        + _stat_tile("Checkpoint", "Ready" if diag["shape_checkpoint_exists"] else "Missing")
        + _stat_tile("Config YAML", "Ready" if diag["shape_config_exists"] else "Missing")
        + _stat_tile("Hunyuan Source", "Ready" if diag["repo_exists"] else "Missing")
        + model_tiles
        + "</div></div><div class='hud-card'><div class='hud-card-title'><span>Runtime Packages</span></div>"
        + f"<div class='red-ai-badges'>{dep_badges}</div></div>"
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
            f"<span style='color:#64748b;min-width:138px'>{_esc(e.get('timestamp', '')[:19].replace('T', ' '))}</span>"
            f"<span class='lvl-{lv}' style='min-width:62px'>{lv}</span>"
            f"<span style='color:#94a3b8;min-width:115px'>{_esc(e.get('logger', ''))}</span>"
            f"<span style='color:#e2e8f0'>{_esc(e.get('message', ''))}</span>"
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
                    ("Task", plan["task_type"]),
                    ("Model", plan["selected_model"]),
                    ("Confidence", f"{int(plan['confidence'] * 100)}%"),
                    ("Output", Path(mesh).name if mesh else "None"),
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
                "Text-to-3D Complete",
                [
                    ("Pipeline", res.get("pipeline", "text_to_3d")),
                    ("Mode", "Neural" if res.get("neural_generation") else "CPU Fallback"),
                    ("Verts / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Time", f"{res.get('duration_sec', '-')}s"),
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
                    ("Color", res.get("color_mode")),
                    ("Verts / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Time", f"{res.get('duration_sec', '-')}s"),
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
                "Geometry Processed",
                [
                    ("Faces", f"{b['faces']} -> {a['faces']}"),
                    ("UVMap", "Ready" if a["has_uvs"] else "Missing"),
                    ("Valid", "Yes" if a["valid_geometry"] else "Issues"),
                    ("Size (m)", str(a["extents_m"])),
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
                "Unreal Engine 5.8 Bundle Ready",
                [
                    ("Asset", res["asset_name"]),
                    ("UE Scale", f"{res['scale_recommendation']['ue_import_uniform_scale']}x"),
                    ("GLB", Path(res["exports"]["glb"]).name),
                    ("FBX", "Ready" if res["exports"]["fbx"]["exported"] else "Use GLB or Blender"),
                ],
                note=f"Saved in {res['export_root']}",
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
                    ("Preset", res.get("preset")),
                    ("Hunyuan-Paint", "Used" if res.get("paint_used") else "Unavailable on T4"),
                    ("Size", f"{round(res.get('size_bytes', 0) / 1024.0, 1)} KB"),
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
                ("ID", item["asset_id"]),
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
                f"<span class='hud-pill {'warn' if op.get('destructive') else 'ok'}'>{'DESTRUCTIVE' if op.get('destructive') else 'SAFE'}</span></div>"
                for op in plan["operations"]
            )
            bundle_file = None
            if live_exec:
                exec_res = core.blender_controller.execute_batch(plan["operations"], confirm_destructive=bool(confirm_dest))
                summary = _render_result_card(
                    "Blender Execution",
                    [("Live", str(exec_res.get("executed_live"))), ("Actions", exec_res.get("operation_count", 0))],
                    note=exec_res.get("reason", "Executed on live Blender 5.1 bridge."),
                )
                raw = json.dumps({"plan": plan, "execution": exec_res}, indent=2)
                if exec_res.get("bundle_path"):
                    bundle_file = exec_res["bundle_path"]
            else:
                bundle = core.blender_intelligence.save_instruction_bundle(plan)
                bundle_file = str(bundle)
                summary = _render_result_card(
                    "Blender Plan Ready",
                    [("Target", f"Blender {plan['target_blender_version']}"), ("Actions", len(plan["operations"])), ("Bundle", bundle.name)],
                    note="Download the instruction bundle or enable live bridge on your Windows PC.",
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
            [("File", saved_path.name), ("Steps", steps), ("Octree", octree), ("FlashVDM", "On" if flashvdm else "Off")],
            note=f"Saved to {saved_path}",
        )
        return card, json.dumps(core.config.to_dict(), indent=2), _render_hero_html(core)

    def _create_backup():
        res = core.storage.create_backup_archive(include_outputs=True)
        card = _render_result_card(
            "Session Backup Created",
            [
                ("Archive", Path(res["backup_path"]).name),
                ("Files", res["file_count"]),
                ("Size", f"{round(res['size_bytes'] / (1024 * 1024), 2)} MB"),
                ("Verified", "Yes" if res["verified"] else "No"),
            ],
            note="Download this backup ZIP before closing Kaggle.",
        )
        return res["backup_path"], card

    def _unload_gpu_models():
        count = core.models.unload_all()
        core.models.clear_cuda_cache()
        return _render_gpu_dashboard(core), f"Unloaded {count} model(s) and cleared CUDA cache.", _render_hero_html(core)

    def _live_tick():
        return _render_hero_html(core), _render_gpu_dashboard(core)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "RED AI Studio"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Base()
    if "css" in blocks_params:
        blocks_kwargs["css"] = RED_AI_CSS

    init_rows, init_choices = _library_table_and_choices(core)

    with gr.Blocks(**blocks_kwargs) as demo:
        hero_banner = gr.HTML(_render_hero_html(core))
        telemetry_timer = gr.Timer(value=4.0) if hasattr(gr, "Timer") else None

        with gr.Tabs():
            with gr.Tab("1. Dashboard"):
                with gr.Row():
                    cmd_in = gr.Textbox(
                        label="Command",
                        placeholder="Describe a 3D asset, refinement, material pass, or Blender action...",
                        scale=5,
                    )
                    cmd_btn = gr.Button("Run Command", variant="primary", scale=1)
                with gr.Row():
                    with gr.Column(scale=2):
                        dash_3d = gr.Model3D(label="3D Viewport", height=480)
                    with gr.Column(scale=1):
                        dash_card = gr.HTML(_render_result_card("Ready", [("Status", "Waiting")], "Enter a prompt above or start in Text-to-3D / Image-to-3D."))
                        dash_dl = _file_box("Download Output", height=95, interactive=False)
                        with gr.Accordion("Technical Details", open=False):
                            dash_out = gr.Code(label="Raw Response", language="json")
                cmd_btn.click(_run_command, inputs=[cmd_in], outputs=[dash_3d, dash_dl, dash_card, dash_out, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("2. Text-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t_prompt = gr.Textbox(label="Prompt", placeholder="Futuristic armored rover")
                        t_style = gr.Textbox(label="Style", value="realistic")
                        with gr.Row():
                            t_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Steps")
                            t_seed = gr.Number(value=1234, label="Seed")
                        t_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Resolution")
                        t_fallback = gr.Checkbox(value=True, label="Allow CPU parametric fallback if GPU unavailable")
                        t_btn = gr.Button("Generate 3D", variant="primary")
                        t_card = gr.HTML()
                        t_dl = _file_box("Download Model", height=95, interactive=False)
                    with gr.Column(scale=2):
                        t_model = gr.Model3D(label="3D Preview", height=540)
                with gr.Accordion("Generation Details", open=False):
                    t_status = gr.Code(label="Raw Result", language="json")
                t_btn.click(_run_text3d, [t_prompt, t_style, t_steps, t_octree, t_seed, t_fallback], [t_model, t_dl, t_card, t_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("3. Image-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i_img = gr.Image(label="Reference Image", type="filepath", height=240)
                        with gr.Row():
                            i_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Steps")
                            i_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance")
                        with gr.Row():
                            i_oct = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Resolution")
                            i_seed = gr.Number(value=1234, label="Seed")
                        i_rembg = gr.Checkbox(value=True, label="Remove Background (RGB)")
                        i_proj_color = gr.Checkbox(value=True, label="Project Image Colors (Preview)")
                        i_btn = gr.Button("Generate 3D", variant="primary")
                        i_card = gr.HTML()
                        i_dl = _file_box("Download GLB", height=95, interactive=False)
                    with gr.Column(scale=2):
                        i_model = gr.Model3D(label="Generated 3D Model", height=560)
                with gr.Accordion("Generation Details", open=False):
                    i_status = gr.Code(label="Raw Result", language="json")
                i_btn.click(_run_image3d, [i_img, i_steps, i_cfg, i_oct, i_seed, i_rembg, i_proj_color], [i_model, i_dl, i_card, i_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("4. Geometry & UE 5.8"):
                with gr.Row():
                    with gr.Column(scale=1):
                        p_file = _file_box("Mesh File (uses active mesh if empty)", height=120)
                        with gr.Row():
                            p_opt = gr.Checkbox(value=False, label="Decimate / Optimize")
                            p_faces = gr.Number(value=25000, label="Target Max Faces")
                        p_btn = gr.Button("Repair Geometry & Unwrap UVs", variant="primary")
                        with gr.Row():
                            ue_name = gr.Textbox(label="UE 5.8 Name (optional)", placeholder="SM_Asset")
                            ue_cm = gr.Checkbox(value=False, label="Scale 100x (cm)")
                        ue_btn = gr.Button("Export Unreal Engine 5.8 Bundle")
                        p_card = gr.HTML()
                        p_dl = _file_box("Download Asset", height=95, interactive=False)
                    with gr.Column(scale=2):
                        p_model = gr.Model3D(label="Mesh Preview", height=540)
                with gr.Accordion("Technical Report", open=False):
                    p_report = gr.Code(label="Raw Report", language="json")
                p_btn.click(_process_mesh, [p_file, p_opt, p_faces], [p_model, p_dl, p_card, p_report])
                ue_btn.click(_unreal_prep, [p_file, ue_name, ue_cm], [p_dl, p_card, p_report])

            with gr.Tab("5. Materials"):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            m_file = _file_box("Mesh (optional)", height=140)
                            m_img = gr.Image(label="Image (optional)", type="filepath", height=140)
                        m_proj = gr.Checkbox(value=False, label="Project Reference Image Colors instead of PBR Preset")
                        with gr.Row():
                            m_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="brushed_steel", label="PBR Preset")
                            m_res = gr.Radio([512, 1024], value=512, label="Resolution")
                        m_prompt = gr.Textbox(label="Material Description", placeholder="weathered olive military armor")
                        m_btn = gr.Button("Apply Material & Export GLB", variant="primary")
                        m_card = gr.HTML()
                        m_dl = _file_box("Download Textured GLB", height=95, interactive=False)
                    with gr.Column(scale=2):
                        m_model = gr.Model3D(label="Material Preview", height=540)
                with gr.Accordion("Material Technical Details", open=False):
                    m_out = gr.Code(label="Raw Material Report", language="json")
                m_btn.click(_apply_material, [m_file, m_preset, m_prompt, m_res, m_img, m_proj], [m_model, m_dl, m_card, m_out], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("6. Library"):
                with gr.Row():
                    lib_q = gr.Textbox(label="Search Assets", placeholder="Search by name, prompt, or tag...", scale=4)
                    lib_btn = gr.Button("Refresh", variant="primary", scale=1)
                lib_table = gr.Dataframe(
                    headers=["Asset ID", "Name", "Type", "Prompt", "Faces", "Size", "Created"],
                    value=init_rows,
                    interactive=False,
                    label="Asset Catalog",
                )
                with gr.Row():
                    lib_pick = gr.Dropdown(choices=init_choices, value=init_choices[0][1] if init_choices else None, label="Select Asset", scale=3)
                    lib_load_btn = gr.Button("Preview", variant="primary", scale=1)
                    lib_del_btn = gr.Button("Delete", scale=1)
                with gr.Row():
                    lib_3d = gr.Model3D(label="Preview", height=420)
                    with gr.Column():
                        lib_card = gr.HTML()
                        lib_dl = _file_box("Download Asset", height=95, interactive=False)
                lib_btn.click(_refresh_library, [lib_q], [lib_table, lib_pick])
                lib_load_btn.click(_preview_library_asset, [lib_pick], [lib_3d, lib_dl, lib_card])
                lib_del_btn.click(_delete_library_asset, [lib_pick, lib_q], [lib_table, lib_pick])

            with gr.Tab("7. Blender 5.1"):
                with gr.Row():
                    with gr.Column(scale=1):
                        b_prompt = gr.Textbox(label="Blender Instruction", placeholder="Make a realistic wooden table / Add a camera / Unwrap the UVs")
                        with gr.Row():
                            b_q1 = gr.Button("Cube")
                            b_q2 = gr.Button("Wooden Table")
                            b_q3 = gr.Button("Studio Lighting")
                            b_q4 = gr.Button("Unreal FBX")
                        b_live = gr.Checkbox(value=False, label="Execute on Live Blender 5.1 Bridge")
                        b_conf = gr.Checkbox(value=False, label="Confirm Destructive Operations")
                        b_btn = gr.Button("Plan / Execute Action", variant="primary")
                        b_dl = _file_box("Instruction Bundle", height=95, interactive=False)
                    with gr.Column(scale=1):
                        b_cards = gr.HTML(_render_result_card("Blender 5.1 Bridge", [("Mode", "Allowlisted bpy Actions")], "Enter an instruction or choose a preset."))
                with gr.Accordion("Action Payload", open=False):
                    b_out = gr.Code(label="Raw JSON", language="json")
                b_q1.click(lambda: "Create a cube.", outputs=[b_prompt])
                b_q2.click(lambda: "Make a realistic wooden table.", outputs=[b_prompt])
                b_q3.click(lambda: "Add a camera and create studio lighting.", outputs=[b_prompt])
                b_q4.click(lambda: "Prepare this asset for Unreal Engine.", outputs=[b_prompt])
                b_btn.click(_blender_run, [b_prompt, b_live, b_conf], [b_cards, b_dl, b_out])

            with gr.Tab("8. Settings"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 25)), step=5, label="Default Steps")
                        s_guidance = gr.Slider(1.0, 10.0, value=float(core.config.get("generation.default_guidance", 5.0)), step=0.5, label="Default Guidance")
                        s_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Default Octree Resolution")
                        s_flash = gr.Checkbox(value=bool(core.config.get("generation.enable_flashvdm", True)), label="Enable FlashVDM Fast Decoding")
                        s_rembg = gr.Checkbox(value=bool(core.config.get("generation.enable_background_removal", True)), label="Enable Auto Background Removal")
                    with gr.Column(scale=1):
                        s_faces = gr.Number(value=int(core.config.get("geometry.target_max_faces", 100000)), label="Target Max Faces")
                        s_pbr_res = gr.Radio([512, 1024, 2048], value=int(core.config.get("materials.default_texture_resolution", 1024)), label="Default PBR Texture Resolution")
                        s_ue_scale = gr.Number(value=float(core.config.get("unreal.unit_scale_cm", 100.0)), label="Unreal Engine Unit Scale (cm)")
                        s_blender_exe = gr.Textbox(value=str(core.config.get("blender.executable_path", "") or ""), label="Blender 5.1 Path (local PC)")
                with gr.Row():
                    s_save_btn = gr.Button("Save Settings", variant="primary")
                    s_bkp_btn = gr.Button("Create Session Backup ZIP")
                s_card = gr.HTML()
                s_bkp_file = _file_box("Download Backup ZIP", height=95, interactive=False)
                with gr.Accordion("Advanced Config JSON", open=False):
                    s_out = gr.Code(label="Active Config", language="json", value=json.dumps(core.config.to_dict(), indent=2))
                s_save_btn.click(
                    _save_settings,
                    [s_steps, s_guidance, s_octree, s_flash, s_rembg, s_faces, s_pbr_res, s_ue_scale, s_blender_exe],
                    [s_card, s_out, hero_banner],
                )
                s_bkp_btn.click(_create_backup, outputs=[s_bkp_file, s_card])

            with gr.Tab("9. GPU Monitor"):
                with gr.Row():
                    g_btn = gr.Button("Refresh Now", variant="primary")
                    g_unload_btn = gr.Button("Unload GPU Models & Free VRAM")
                g_status_msg = gr.Textbox(label="Memory Status", interactive=False)
                g_html = gr.HTML(_render_gpu_dashboard(core))
                with gr.Accordion("Raw Diagnostics", open=False):
                    g_raw = gr.Code(label="Diagnostics", language="json", value=json.dumps(core.diagnostics(), indent=2))
                g_btn.click(
                    lambda: (_render_gpu_dashboard(core), json.dumps(core.diagnostics(), indent=2), _render_hero_html(core)),
                    outputs=[g_html, g_raw, hero_banner],
                    queue=False,
                )
                g_unload_btn.click(_unload_gpu_models, outputs=[g_html, g_status_msg, hero_banner], queue=False)

            with gr.Tab("10. Logs"):
                with gr.Row():
                    l_lvl = gr.Radio(["ALL", "INFO", "WARNING", "ERROR"], value="ALL", label="Level", scale=4)
                    l_btn = gr.Button("Refresh", variant="primary", scale=1)
                l_html = gr.HTML(_render_logs_html(core, "ALL"))
                l_btn.click(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)
                l_lvl.change(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)

        if telemetry_timer is not None:
            telemetry_timer.tick(_live_tick, outputs=[hero_banner, g_html], queue=False, show_progress="hidden")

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
    launch_kwargs: Dict[str, Any] = {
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
        q_kwargs: Dict[str, Any] = {"max_size": 16}
        if "default_concurrency_limit" in q_params:
            q_kwargs["default_concurrency_limit"] = 4
        demo.queue(**q_kwargs)

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
