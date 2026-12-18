"""GPU detection, system RAM monitoring, and disk usage tracking."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional

import psutil


def _probe_nvidia_smi() -> List[Dict[str, Any]]:
    """Query nvidia-smi without importing PyTorch so hardware is visible even on CPU-only Python."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        output = subprocess.check_output(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return []

    gpus: List[Dict[str, Any]] = []
    for raw_line in output.strip().splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 5:
            continue
        try:
            total_mb = float(parts[2])
            free_mb = float(parts[3])
            used_mb = float(parts[4])
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "total_gb": round(total_mb / 1024.0, 2),
                    "free_gb": round(free_mb / 1024.0, 2),
                    "used_gb": round(used_mb / 1024.0, 2),
                    "utilization_pct": float(parts[5]) if len(parts) > 5 and parts[5].replace(".", "", 1).isdigit() else None,
                    "temperature_c": float(parts[6]) if len(parts) > 6 and parts[6].replace(".", "", 1).isdigit() else None,
                    "source": "nvidia-smi",
                }
            )
        except ValueError:
            continue
    return gpus


class HardwareMonitor:
    """Monitors GPU VRAM, system RAM, CPU, and Kaggle/local disk budgets."""

    def __init__(self, workspace: Path, kaggle_limit_gb: float = 20.0):
        self.workspace = Path(workspace)
        self.kaggle_limit_gb = float(kaggle_limit_gb)

    def gpu_status(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "torch_installed": False,
            "torch_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "nvidia_smi_devices": _probe_nvidia_smi(),
            "primary_gpu": None,
            "free_vram_gb": 0.0,
            "used_vram_gb": 0.0,
            "total_vram_gb": 0.0,
        }
        try:
            import torch

            info["torch_installed"] = True
            info["torch_version"] = torch.__version__
            info["cuda_version"] = getattr(torch.version, "cuda", None)
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                count = torch.cuda.device_count()
                info["device_count"] = count
                devices: List[Dict[str, Any]] = []
                for idx in range(count):
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    alloc_b = torch.cuda.memory_allocated(idx)
                    reserved_b = torch.cuda.memory_reserved(idx)
                    free_gb = round(free_b / (1024 ** 3), 2)
                    total_gb = round(total_b / (1024 ** 3), 2)
                    used_gb = round(max(0.0, total_gb - free_gb), 2)
                    devices.append(
                        {
                            "index": idx,
                            "name": torch.cuda.get_device_name(idx),
                            "free_gb": free_gb,
                            "used_gb": used_gb,
                            "total_gb": total_gb,
                            "allocated_gb": round(alloc_b / (1024 ** 3), 2),
                            "reserved_gb": round(reserved_b / (1024 ** 3), 2),
                            "source": "torch.cuda",
                        }
                    )
                info["devices"] = devices
                if devices:
                    info["primary_gpu"] = devices[0]["name"]
                    info["free_vram_gb"] = devices[0]["free_gb"]
                    info["used_vram_gb"] = devices[0]["used_gb"]
                    info["total_vram_gb"] = devices[0]["total_gb"]
        except Exception as exc:
            info["torch_error"] = f"{type(exc).__name__}: {exc}"

        if not info["devices"] and info["nvidia_smi_devices"]:
            smi0 = info["nvidia_smi_devices"][0]
            info["primary_gpu"] = smi0["name"]
            info["free_vram_gb"] = smi0["free_gb"]
            info["used_vram_gb"] = smi0["used_gb"]
            info["total_vram_gb"] = smi0["total_gb"]
        return info

    def memory_status(self) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        return {
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_percent": round(vm.percent, 1),
            "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
            "cpu_count": os.cpu_count() or 1,
            "cpu_percent": psutil.cpu_percent(interval=None),
        }

    def disk_status(self) -> Dict[str, Any]:
        target = self.workspace if self.workspace.exists() else self.workspace.parent
        usage = shutil.disk_usage(str(target))
        workspace_bytes = 0
        if self.workspace.exists():
            for root, dirs, files in os.walk(self.workspace):
                if ".git" in dirs:
                    dirs.remove(".git")
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        workspace_bytes += fpath.stat().st_size
                    except OSError:
                        pass
        workspace_gb = round(workspace_bytes / (1024 ** 3), 3)
        kaggle_pct = round((workspace_gb / self.kaggle_limit_gb) * 100.0, 1) if self.kaggle_limit_gb > 0 else 0.0
        return {
            "path": str(self.workspace),
            "fs_total_gb": round(usage.total / (1024 ** 3), 2),
            "fs_free_gb": round(usage.free / (1024 ** 3), 2),
            "fs_used_pct": round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0,
            "workspace_used_gb": workspace_gb,
            "kaggle_budget_gb": self.kaggle_limit_gb,
            "kaggle_budget_used_pct": kaggle_pct,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "gpu": self.gpu_status(),
            "memory": self.memory_status(),
            "disk": self.disk_status(),
        }
