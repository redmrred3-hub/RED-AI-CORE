"""Session context management for resolving implicit object/model references."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional


@dataclass
class SessionContext:
    active_asset_id: Optional[str] = None
    active_mesh_path: Optional[str] = None
    active_image_path: Optional[str] = None
    active_blender_object: Optional[str] = None
    active_preset: Optional[str] = None
    last_task_type: Optional[str] = None
    last_plan: Optional[Dict[str, Any]] = None
    history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=50))
    chat_history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=40))

    def record_turn(self, prompt: str, task_type: str, outputs: Optional[Dict[str, Any]] = None) -> None:
        self.last_task_type = task_type
        if outputs:
            if outputs.get("asset_id"):
                self.active_asset_id = outputs["asset_id"]
            if outputs.get("mesh_path"):
                self.active_mesh_path = outputs["mesh_path"]
            if outputs.get("image_path"):
                self.active_image_path = outputs["image_path"]
            if outputs.get("blender_object"):
                self.active_blender_object = outputs["blender_object"]
            if outputs.get("preset"):
                self.active_preset = outputs["preset"]
        self.history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "prompt": prompt,
                "task_type": task_type,
                "active_mesh_path": self.active_mesh_path,
                "active_asset_id": self.active_asset_id,
            }
        )

    def append_chat(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.chat_history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "role": role,
                "content": content,
                "metadata": metadata or {},
            }
        )

    def gradio_chat_messages(self) -> List[Dict[str, str]]:
        return [{"role": m["role"], "content": m["content"]} for m in self.chat_history]

    def clear_chat(self) -> None:
        self.chat_history.clear()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["history"] = list(self.history)
        data["chat_history"] = list(self.chat_history)
        return data
