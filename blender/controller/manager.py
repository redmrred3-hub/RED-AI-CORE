"""Stage 9: Blender 5.1 Controller — detection, connection, command queue, execution, recovery."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any, Deque, Dict, List, Optional

from blender.communication.client import BlenderSocketClient
from blender.validation.schema import validate_blender_operation
from core.exceptions import BlenderConnectionError

log = logging.getLogger("red_ai.blender_controller")


@dataclass
class BlenderCommandRecord:
    command_id: str
    action: str
    params: Dict[str, Any]
    status: str = "queued"  # queued | executed | failed | queued_for_local_bundle
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BlenderController:
    """Detects Blender 5.1, manages live bridge connections, queues commands, and handles recovery."""

    def __init__(self, core: Any):
        self.core = core
        self.host = str(core.config.get("blender.host", "127.0.0.1"))
        self.port = int(core.config.get("blender.port", 9876))
        self.connect_timeout = float(core.config.get("blender.connect_timeout_sec", 5.0))
        self.command_timeout = float(core.config.get("blender.command_timeout_sec", 120.0))
        self.token = os.environ.get("RED_AI_BLENDER_TOKEN", "")
        self.client = BlenderSocketClient(self.host, self.port, timeout=self.command_timeout, token=self.token)
        self._process: Optional[subprocess.Popen] = None
        self._history: Deque[BlenderCommandRecord] = deque(maxlen=200)
        self._counter = 0

    def detect_blender(self) -> Dict[str, Any]:
        """Search explicit config, env var, PATH, standard install folders, and Windows Registry."""
        candidates: List[Path] = []
        configured = str(self.core.config.get("blender.executable_path", "") or "").strip()
        if configured:
            candidates.append(Path(configured))
        env_exe = os.environ.get("BLENDER_EXECUTABLE", "").strip()
        if env_exe:
            candidates.append(Path(env_exe))
        which_exe = shutil.which("blender")
        if which_exe:
            candidates.append(Path(which_exe))

        if platform.system() == "Windows":
            for root in (
                Path(r"C:\Program Files\Blender Foundation"),
                Path(r"D:\Program Files\Blender Foundation"),
                Path.home() / "AppData" / "Local" / "Programs" / "Blender Foundation",
            ):
                if root.is_dir():
                    for sub in sorted(root.iterdir(), reverse=True):
                        exe = sub / "blender.exe"
                        if exe.is_file():
                            candidates.append(exe)
        else:
            for p in (Path("/usr/bin/blender"), Path("/usr/local/bin/blender"), Path("/snap/bin/blender")):
                candidates.append(p)

        detected_path: Optional[Path] = None
        for cand in candidates:
            if cand.is_file():
                detected_path = cand
                break

        version_text = None
        if detected_path is not None:
            try:
                out = subprocess.check_output([str(detected_path), "--version"], text=True, timeout=8, stderr=subprocess.STDOUT)
                version_text = out.splitlines()[0].strip() if out else None
            except Exception:
                version_text = None

        return {
            "detected": detected_path is not None,
            "executable": str(detected_path) if detected_path else "",
            "version": version_text,
            "target_version": str(self.core.config.get("blender.target_version", "5.1")),
        }

    def status(self) -> Dict[str, Any]:
        detect = self.detect_blender()
        ping_resp = self.client.ping(connect_timeout=1.5)
        return {
            "blender_detected": detect["detected"],
            "executable": detect["executable"],
            "detected_version": detect["version"],
            "bridge_connected": ping_resp is not None,
            "bridge_info": ping_resp,
            "host": self.host,
            "port": self.port,
            "managed_process_alive": self._process is not None and self._process.poll() is None,
            "recent_commands": [asdict(r) for r in list(self._history)[-10:]],
        }

    def launch_blender(self, headless: bool = False, wait_sec: float = 10.0) -> Dict[str, Any]:
        if self.client.ping(connect_timeout=1.0):
            return {"launched": False, "already_running": True, "status": self.status()}

        detect = self.detect_blender()
        if not detect["detected"]:
            raise BlenderConnectionError(
                "Blender executable not found on this machine. Install Blender 5.1.1 or set BLENDER_EXECUTABLE.",
                code="BLENDER_NOT_INSTALLED",
                recoverable=False,
            )

        bridge_script = self.core.config.path("repo_root") / "blender" / "communication" / "bridge_server.py"
        cmd = [detect["executable"]]
        if headless:
            cmd.append("--background")
        cmd.extend(["--python", str(bridge_script)])

        env = os.environ.copy()
        env["RED_AI_BLENDER_HOST"] = self.host
        env["RED_AI_BLENDER_PORT"] = str(self.port)
        if self.token:
            env["RED_AI_BLENDER_TOKEN"] = self.token

        self._process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            if self.client.ping(connect_timeout=1.0):
                return {"launched": True, "pid": self._process.pid, "status": self.status()}
            if self._process.poll() is not None:
                break
            time.sleep(0.5)

        raise BlenderConnectionError(
            "Launched Blender process, but bridge server did not respond within timeout.",
            code="BLENDER_LAUNCH_TIMEOUT",
            recoverable=True,
        )

    def disconnect(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def execute_operation(
        self,
        op: Dict[str, Any],
        confirm_destructive: bool = False,
        auto_recover: bool = True,
    ) -> Dict[str, Any]:
        allowed_roots = [
            self.core.config.path("workspace"),
            self.core.config.path("exports_dir"),
            self.core.config.path("output_dir"),
        ]
        validated = validate_blender_operation(op, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
        self._counter += 1
        rec = BlenderCommandRecord(
            command_id=f"bl_{self._counter:05d}",
            action=validated["action"],
            params=validated["params"],
        )

        payload = {
            "action": validated["action"],
            "params": validated["params"],
            "confirmed": bool(confirm_destructive or not validated["destructive"]),
        }

        try:
            resp = self.client.send(payload, connect_timeout=self.connect_timeout)
        except BlenderConnectionError as exc:
            if auto_recover and self.detect_blender()["detected"]:
                log.warning("Blender bridge unreachable (%s); attempting launch recovery.", exc)
                self.launch_blender(headless=bool(self.core.config.get("blender.auto_launch_headless", False)))
                resp = self.client.send(payload, connect_timeout=self.connect_timeout)
            else:
                rec.status = "failed"
                rec.error = str(exc)
                self._history.append(rec)
                raise

        if not resp.get("ok"):
            rec.status = "failed"
            rec.error = str(resp.get("error", "Unknown Blender error"))
            self._history.append(rec)
            raise BlenderConnectionError(rec.error, code="BLENDER_EXECUTION_ERROR", recoverable=True)

        rec.status = "executed"
        rec.result = resp
        self._history.append(rec)
        if resp.get("object_name"):
            self.core.understanding.context.active_blender_object = resp["object_name"]
        self.core.logs.record_event("blender", validated["action"], "ok", resp)
        return resp

    def execute_batch(
        self,
        operations: List[Dict[str, Any]],
        confirm_destructive: bool = False,
        save_bundle_if_offline: bool = True,
    ) -> Dict[str, Any]:
        ping = self.client.ping(connect_timeout=1.5)
        if ping is None and not self.detect_blender()["detected"]:
            bundle_path = None
            if save_bundle_if_offline:
                bundle_path = self.core.blender_intelligence.save_instruction_bundle({"operations": operations})
            return {
                "executed_live": False,
                "reason": "Blender 5.1 bridge is not reachable and Blender is not installed in this runtime.",
                "operation_count": len(operations),
                "bundle_path": str(bundle_path) if bundle_path else None,
                "operations": operations,
            }

        results = []
        for op in operations:
            results.append(self.execute_operation(op, confirm_destructive=confirm_destructive))
        return {
            "executed_live": True,
            "operation_count": len(results),
            "results": results,
        }

    def inspect_scene(self) -> Dict[str, Any]:
        return self.execute_operation({"action": "inspect_scene", "params": {}})
