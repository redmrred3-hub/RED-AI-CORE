"""Stage 7: RED AI Gradio Browser Interface (Kaggle share link + complete 10-section Studio)."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from core import RedAIError, get_core
from engines.texture.pbr_generator import MATERIAL_PRESETS

RED_AI_CSS = """
body, .gradio-container {
    background: radial-gradient(circle at 12% 10%, rgba(255,30,66,0.14), transparent 38%),
                radial-gradient(circle at 88% 15%, rgba(0,210,255,0.12), transparent 40%),
                #05070e !important;
    color: #e8eefc !important;
}
.red-ai-header {
    border: 1px solid rgba(255,30,66,0.5);
    border-radius: 12px;
    padding: 14px 18px;
    background: linear-gradient(90deg, rgba(255,30,66,0.18), rgba(0,210,255,0.10));
    margin-bottom: 10px;
}
button.primary {
    background: linear-gradient(135deg, #ff1e42, #b80024) !important;
    border: 1px solid #ff4d6d !important;
}
"""


def build_gradio_interface():
    core = get_core()

    def _status_json():
        return json.dumps(core.diagnostics(), indent=2)

    def _gpu_json():
        return json.dumps({"hardware": core.hardware.snapshot(), "models": core.models.status()}, indent=2)

    def _logs_json():
        return json.dumps({"logs": core.logs.recent_logs(120), "events": core.logs.recent_events(40)}, indent=2)

    def _library_json(query: str = ""):
        return json.dumps(core.library.list_assets(query=query), indent=2)

    def _settings_json():
        return json.dumps(core.config.to_dict(), indent=2)

    def _run_command(prompt: str):
        try:
            res = core.execute_command(prompt=prompt, allow_procedural_fallback=True)
            mesh = (res.get("generation") or {}).get("glb_path") or (res.get("generation") or {}).get("mesh_path")
            return mesh, json.dumps(res, indent=2)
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
            return res["glb_path"], json.dumps(res, indent=2)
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
            return res["glb_path"], json.dumps(res, indent=2)
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _resolve_file(file_obj):
        if isinstance(file_obj, (list, tuple)):
            file_obj = file_obj[0] if file_obj else None
        if file_obj is None:
            return None
        return getattr(file_obj, "name", file_obj)

    def _process_mesh(mesh_file, optimize: bool, target_faces: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
        try:
            res = core.geometry.process(mesh_path=target, optimize=bool(optimize), target_faces=int(target_faces), generate_uvs=True)
            return res["mesh_path"], json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _apply_material(mesh_file, preset: str, prompt: str, res_px: int, ref_image, project_img_colors: bool):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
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
            return res["glb_path"], json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _blender_run(prompt: str, live_exec: bool, confirm_dest: bool):
        try:
            plan = core.blender_intelligence.translate(prompt=prompt, confirm_destructive=bool(confirm_dest))
            if live_exec:
                exec_res = core.blender_controller.execute_batch(plan["operations"], confirm_destructive=bool(confirm_dest))
                return json.dumps({"plan": plan, "execution": exec_res}, indent=2)
            bundle = core.blender_intelligence.save_instruction_bundle(plan)
            return json.dumps({"plan": plan, "bundle_path": str(bundle)}, indent=2)
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _unreal_prep(mesh_file, name: str, cm_scale: bool):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
        try:
            res = core.unreal_exporter.prepare_asset(mesh_path=target, asset_name=name or None, scale_to_centimeters=bool(cm_scale))
            return json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _create_backup():
        return json.dumps(core.storage.create_backup_archive(include_outputs=True), indent=2)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "RED AI CORE Studio"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Base()
    if "css" in blocks_params:
        blocks_kwargs["css"] = RED_AI_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            "<div class='red-ai-header'><h1>🔴 RED AI CORE — 3D Creation & Blender 5.1 Automation</h1>"
            "<p>Hunyuan3D-2.1 • Text-to-Image-to-3D • Geometry & PBR Materials • Blender 5.1 • Unreal Engine 5.8</p></div>"
        )
        shared_mesh = gr.State(None)

        with gr.Tabs():
            with gr.Tab("1. Dashboard"):
                cmd_in = gr.Textbox(label="RED AI Natural-Language Command", placeholder="Create a futuristic military vehicle")
                cmd_btn = gr.Button("Execute Command", variant="primary")
                with gr.Row():
                    dash_3d = gr.Model3D(label="3D Viewport", height=460)
                    dash_out = gr.Code(label="Execution Plan & Output", language="json")
                cmd_btn.click(_run_command, inputs=[cmd_in], outputs=[dash_3d, dash_out])

            with gr.Tab("2. Text-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t_prompt = gr.Textbox(label="Prompt", placeholder="Generate a realistic abandoned building")
                        t_style = gr.Textbox(label="Style", value="realistic")
                        t_steps = gr.Slider(10, 50, value=30, step=5, label="Steps")
                        t_octree = gr.Radio([192, 256, 320, 384], value=256, label="Octree Resolution")
                        t_seed = gr.Number(value=1234, label="Seed")
                        t_fallback = gr.Checkbox(value=True, label="Allow CPU parametric fallback when GPU/T2I unavailable")
                        t_btn = gr.Button("Generate Text-to-3D", variant="primary")
                        t_status = gr.Code(label="Result", language="json")
                    with gr.Column(scale=2):
                        t_model = gr.Model3D(label="3D Preview", height=500)
                t_btn.click(_run_text3d, [t_prompt, t_style, t_steps, t_octree, t_seed, t_fallback], [t_model, t_status])

            with gr.Tab("3. Image-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i_img = gr.Image(label="Input Image", type="filepath")
                        i_steps = gr.Slider(10, 50, value=25, step=5, label="Steps")
                        i_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance")
                        i_oct = gr.Radio([192, 256, 320, 384], value=256, label="Octree Resolution")
                        i_seed = gr.Number(value=1234, label="Seed")
                        i_rembg = gr.Checkbox(value=True, label="Remove Background (RGB)")
                        i_proj_color = gr.Checkbox(
                            value=True,
                            label="Project Input Image Colors (Fast Preview — Hunyuan3D-Paint weights not in shape dataset)",
                        )
                        i_btn = gr.Button("Generate Hunyuan3D-2.1 Shape", variant="primary")
                        i_status = gr.Code(label="Result", language="json")
                    with gr.Column(scale=2):
                        i_model = gr.Model3D(label="Generated 3D Shape", height=500)
                i_btn.click(_run_image3d, [i_img, i_steps, i_cfg, i_oct, i_seed, i_rembg, i_proj_color], [i_model, i_status])

            with gr.Tab("4. 3D Preview & UE 5.8 Export"):
                p_file = gr.File(label="Mesh File (optional — uses active mesh if blank)")
                with gr.Row():
                    p_opt = gr.Checkbox(value=False, label="Decimate / Optimize")
                    p_faces = gr.Number(value=25000, label="Target Max Faces")
                    p_btn = gr.Button("Validate, Repair & Unwrap UVs", variant="primary")
                with gr.Row():
                    ue_name = gr.Textbox(label="UE 5.8 Static Mesh Name (optional)")
                    ue_cm = gr.Checkbox(value=False, label="Scale 100x to Centimeters")
                    ue_btn = gr.Button("Prepare Unreal Engine 5.8 Bundle")
                with gr.Row():
                    p_model = gr.Model3D(label="Processed Mesh Preview", height=480)
                    p_report = gr.Code(label="Geometry / UE 5.8 Report", language="json")
                p_btn.click(_process_mesh, [p_file, p_opt, p_faces], [p_model, p_report])
                ue_btn.click(_unreal_prep, [p_file, ue_name, ue_cm], [p_report])

            with gr.Tab("5. Materials"):
                m_file = gr.File(label="Mesh File (optional — uses active mesh if blank)")
                m_img = gr.Image(label="Reference Image (optional — uses active image if blank)", type="filepath")
                m_proj = gr.Checkbox(value=False, label="Project Reference Image Colors instead of PBR Preset")
                m_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="brushed_steel", label="PBR Preset")
                m_prompt = gr.Textbox(label="Material Prompt", placeholder="weathered olive military armor")
                m_res = gr.Radio([512, 1024], value=512, label="Texture Map Resolution")
                m_btn = gr.Button("Generate & Pack PBR Material GLB", variant="primary")
                with gr.Row():
                    m_model = gr.Model3D(label="Textured PBR Preview", height=480)
                    m_out = gr.Code(label="Material Report", language="json")
                m_btn.click(_apply_material, [m_file, m_preset, m_prompt, m_res, m_img, m_proj], [m_model, m_out])

            with gr.Tab("6. Model Library"):
                lib_q = gr.Textbox(label="Search Library")
                lib_btn = gr.Button("Refresh Library")
                lib_out = gr.Code(label="Registered Assets", language="json", value=_library_json())
                lib_btn.click(_library_json, [lib_q], [lib_out])

            with gr.Tab("7. Blender Control"):
                b_prompt = gr.Textbox(label="Blender 5.1 Instruction", placeholder="Make a realistic wooden table")
                b_live = gr.Checkbox(value=False, label="Execute on Live Blender 5.1 Bridge")
                b_conf = gr.Checkbox(value=False, label="Confirm Destructive Operations")
                b_btn = gr.Button("Translate / Execute Blender Action", variant="primary")
                b_out = gr.Code(label="Blender Plan / Result", language="json")
                b_btn.click(_blender_run, [b_prompt, b_live, b_conf], [b_out])

            with gr.Tab("8. Settings"):
                s_btn = gr.Button("Reload Settings & Create Backup", variant="primary")
                s_out = gr.Code(label="Active Configuration", language="json", value=_settings_json())
                bkp_out = gr.Code(label="Backup Status", language="json")
                s_btn.click(_settings_json, outputs=[s_out]).then(_create_backup, outputs=[bkp_out])

            with gr.Tab("9. GPU Monitor"):
                g_btn = gr.Button("Refresh GPU / VRAM / Diagnostics")
                g_out = gr.Code(label="Hardware & Model Memory", language="json", value=_gpu_json())
                d_out = gr.Code(label="Full System Diagnostics", language="json", value=_status_json())
                g_btn.click(_gpu_json, outputs=[g_out]).then(_status_json, outputs=[d_out])

            with gr.Tab("10. Logs"):
                l_btn = gr.Button("Refresh Logs")
                l_out = gr.Code(label="Recent Logs & Events", language="json", value=_logs_json())
                l_btn.click(_logs_json, outputs=[l_out])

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
