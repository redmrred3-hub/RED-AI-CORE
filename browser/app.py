import json
import logging
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import gradio as gr
from red_ai.config import LOG_DIR, ensure_runtime_dirs
from red_ai.diagnostics import run_diagnostics
from red_ai.engine.hunyuan_backend import availability, generate_from_image, BackendError

ensure_runtime_dirs()
logging.basicConfig(filename=str(LOG_DIR / "red_ai.log"), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

def system_status():
    data = run_diagnostics()
    data["hunyuan_backend"] = availability()
    return json.dumps(data, indent=2)

def generate(image, steps, guidance, resolution):
    if image is None:
        raise gr.Error("Upload an image first.")
    try:
        return generate_from_image(image, int(steps), float(guidance), int(resolution))
    except BackendError as exc:
        logging.exception("Generation request failed")
        raise gr.Error(str(exc))
    except Exception as exc:
        logging.exception("Unexpected app error")
        raise gr.Error(f"{type(exc).__name__}: {exc}")

with gr.Blocks(title="RED AI — Stage 1", theme=gr.themes.Base()) as demo:
    gr.Markdown("# 🔴 RED AI — STAGE 1\nImage → 3D shape generation | Kaggle GPU")
    gr.Markdown("This stage uses Hunyuan3D-2.1 for image-to-shape. Text-to-3D and texture generation are not enabled yet.")
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Input image", type="filepath")
            steps = gr.Slider(20, 50, value=30, step=5, label="Generation steps")
            guidance = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance scale")
            resolution = gr.Radio([192, 256, 320, 384], value=256, label="Mesh resolution")
            run_button = gr.Button("Generate 3D model", variant="primary")
            status_text = gr.Textbox(label="Generation status", lines=3)
        with gr.Column(scale=2):
            output_model = gr.Model3D(label="3D model preview", height=520)
    run_button.click(generate, [input_image, steps, guidance, resolution], [output_model, status_text])
    with gr.Accordion("System diagnostics", open=False):
        refresh = gr.Button("Refresh system status")
        diagnostics = gr.Code(label="Runtime report", language="json", value=system_status())
        refresh.click(system_status, outputs=diagnostics)
    gr.Markdown("Outputs: /kaggle/working/RED_AI_CORE/output. The Hunyuan dataset in /kaggle/input is read-only.")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True, show_error=True)
