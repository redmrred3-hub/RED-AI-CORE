import platform
import sys
from red_ai.config import WORKSPACE, OUTPUT_DIR, LOG_DIR, dataset_status, ensure_runtime_dirs

def run_diagnostics():
    ensure_runtime_dirs()
    report = {"python": sys.version.split()[0], "platform": platform.platform(),
              "workspace": str(WORKSPACE), "output_dir": str(OUTPUT_DIR), "logs_dir": str(LOG_DIR)}
    report.update(dataset_status())
    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            report["gpu_free_gb"] = round(free_b / (1024 ** 3), 2)
            report["gpu_total_gb"] = round(total_b / (1024 ** 3), 2)
    except Exception as exc:
        report["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import gradio
        report["gradio"] = gradio.__version__
    except Exception as exc:
        report["gradio_error"] = f"{type(exc).__name__}: {exc}"
    return report

if __name__ == "__main__":
    for key, value in run_diagnostics().items():
        print(f"{key}: {value}")
