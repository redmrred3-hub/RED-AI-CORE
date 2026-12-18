"""Session context management for resolving implicit object/model references."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Optional


@dataclass
class SessionContext:
    active_asset_id: Optional[str] = None
    active_mesh_path: Optional[str] = None
    active_image_path: Optional[str] = None
    active_blender_object: Optional[str] = None
    last_task_type: Optional[str] = None
    history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=50))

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
        self.history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "prompt": prompt,
                "task_type": task_type,
                "active_mesh_path": self.active_mesh_path,
                "active_asset_id": self.active_asset_id,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["history"] = list(self.history)
        return data
