"""Stage 8: Natural-language Blender 5.1 Intelligence and Action Planner."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from blender.validation.schema import validate_blender_operation
from engines.texture.pbr_generator import MATERIAL_PRESETS, resolve_preset_name
from intelligence.extractor import extract_parameters


class BlenderIntelligence:
    """Translates natural-language Blender requests into validated allowlisted operations."""

    def __init__(self, core: Any):
        self.core = core

    def translate(
        self,
        prompt: str,
        asset_path: Optional[Path | str] = None,
        target_object: Optional[str] = None,
        confirm_destructive: bool = False,
    ) -> Dict[str, Any]:
        text = (prompt or "").strip()
        lower = text.lower()
        params = extract_parameters(text)
        operations: List[Dict[str, Any]] = []
        requires_confirmation = False

        active_asset = str(asset_path or self.core.understanding.context.active_mesh_path or "").strip() or None
        obj_name = target_object or self.core.understanding.context.active_blender_object

        if active_asset and any(k in lower for k in ("open blender", "import", "modify this object", "this object", "this model", "prepare this asset")):
            if Path(active_asset).is_file():
                operations.append({"action": "import_asset", "params": {"filepath": active_asset}})

        # Destructive phrases
        if any(k in lower for k in ("clear scene", "delete everything", "reset scene", "wipe scene")):
            operations.append({"action": "clear_scene", "params": {}})
            requires_confirmation = True
        elif any(k in lower for k in ("delete ", "remove object", "delete object")):
            operations.append({"action": "delete_object", "params": {"object_name": obj_name or "Cube"}})
            requires_confirmation = True

        # Creation instructions
        if "wooden table" in lower or ("table" in lower and any(w in lower for w in ("wood", "wooden", "make", "create", "build"))):
            dims = params.get("dimensions") or {"width_m": 1.8, "depth_m": 0.95, "height_m": 0.76}
            operations.append({"action": "build_wooden_table", "params": {"name": "Wooden_Table", **dims}})
            operations.append(
                {
                    "action": "create_pbr_material",
                    "params": {
                        "name": "M_Oak_Wood",
                        "base_color": [0.42, 0.24, 0.12, 1.0],
                        "roughness": 0.58,
                        "metallic": 0.0,
                    },
                }
            )
            operations.append({"action": "assign_material", "params": {"object_name": "Wooden_Table", "material_name": "M_Oak_Wood"}})
            operations.append({"action": "unwrap_uvs", "params": {"object_name": "Wooden_Table", "mode": "smart_project"}})
            obj_name = "Wooden_Table"
        elif any(p in lower for p in ("barrel", "crate", "pillar", "pedestal", "archway")):
            prop_type = next(p for p in ("barrel", "crate", "pillar", "pedestal", "archway") if p in lower)
            prop_name = f"RED_AI_{prop_type.capitalize()}"
            operations.append({"action": "build_procedural_prop", "params": {"prop_type": prop_type, "name": prop_name, "scale": 1.0}})
            operations.append({"action": "unwrap_uvs", "params": {"object_name": prop_name, "mode": "smart_project"}})
            obj_name = prop_name
        else:
            for prim in ("cube", "sphere", "cylinder", "cone", "plane", "torus", "monkey"):
                if re.search(rf"\b{prim}\b", lower):
                    operations.append(
                        {
                            "action": "create_primitive",
                            "params": {"primitive": prim, "name": f"RED_AI_{prim.capitalize()}", "size": 2.0, "location": [0.0, 0.0, 1.0]},
                        }
                    )
                    obj_name = f"RED_AI_{prim.capitalize()}"
                    break

        # Transform commands (scale / rotate)
        scale_match = re.search(r"\bscale\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*x?\b", lower)
        rot_match = re.search(r"\brotate\s+(?:by\s+)?(-?\d+(?:\.\d+)?)\s*(?:deg|degrees)?\b", lower)
        if scale_match or rot_match:
            t_params: Dict[str, Any] = {"object_name": obj_name}
            if scale_match:
                s_val = max(0.05, min(100.0, float(scale_match.group(1))))
                t_params["scale"] = [s_val, s_val, s_val]
            if rot_match:
                t_params["rotation_deg"] = [0.0, 0.0, float(rot_match.group(1))]
            operations.append({"action": "transform_object", "params": t_params})

        # Organize scene / collections
        if any(k in lower for k in ("organize", "collection", "apply transform")):
            operations.append({"action": "organize_scene", "params": {"collection": "RED_AI_Assets"}})

        # Camera & Lighting
        if "camera" in lower:
            operations.append(
                {
                    "action": "setup_camera",
                    "params": {"name": "RED_AI_Camera", "location": [4.5, -4.5, 3.0], "look_at": [0.0, 0.0, 0.8], "lens_mm": 50.0},
                }
            )
        if "lighting" in lower or "light" in lower:
            rig = "cyber_neon" if any(k in lower for k in ("neon", "cyber", "futuristic")) else ("sun_sky" if "sun" in lower else "studio_3point")
            operations.append({"action": "setup_lighting", "params": {"rig": rig, "energy": 1200.0}})

        # Geometry operations
        if any(k in lower for k in ("subdivide", "more detailed", "add detail")):
            operations.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "subdivide", "levels": 2}})
        if "bevel" in lower:
            operations.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "bevel", "width": 0.02, "segments": 3}})
        if any(k in lower for k in ("optimize", "optimise", "decimate", "low poly", "reduce")):
            operations.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "decimate", "ratio": 0.5}})
        if "smooth" in lower:
            operations.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "shade_smooth"}})
        if "remesh" in lower:
            operations.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "remesh", "voxel_size": 0.03}})

        # UV unwrap
        if "unwrap" in lower or re.search(r"\buvs?\b", lower):
            operations.append({"action": "unwrap_uvs", "params": {"object_name": obj_name, "mode": "smart_project", "angle_limit_deg": 66.0}})

        # Material application (when not already generated as wooden table)
        if ("material" in lower or "texture" in lower or "paint" in lower) and "wooden table" not in lower:
            preset_name = resolve_preset_name(prompt=text)
            preset = MATERIAL_PRESETS[preset_name]
            rgb = [round(c / 255.0, 3) for c in preset.base_rgb] + [1.0]
            mat_name = f"M_{preset_name}"
            operations.append(
                {
                    "action": "create_pbr_material",
                    "params": {
                        "name": mat_name,
                        "base_color": rgb,
                        "roughness": preset.roughness_base,
                        "metallic": preset.metallic_base,
                    },
                }
            )
            operations.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": mat_name}})

        # Unreal Engine preparation & export
        if "unreal" in lower or "ue5" in lower or "export" in lower:
            export_dir = self.core.config.path("exports_dir") / "Blender"
            export_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"SM_{self.core.files.sanitize_filename(params['asset_name'], fallback='Asset')}"
            fmt = "fbx" if ("unreal" in lower or "fbx" in lower) else "glb"
            operations.append({"action": "prepare_unreal_export", "params": {"object_name": obj_name, "asset_name": safe_name}})
            operations.append({"action": "export_asset", "params": {"filepath": str(export_dir / f"{safe_name}.{fmt}"), "format": fmt}})

        if not operations:
            operations.append({"action": "inspect_scene", "params": {}})

        # Validate every generated operation unless destructive confirmation is explicitly deferred
        allowed_roots = [self.core.config.path("workspace"), self.core.config.path("exports_dir"), self.core.config.path("output_dir")]
        validated_ops: List[Dict[str, Any]] = []
        blocked_destructive: List[Dict[str, Any]] = []
        for op in operations:
            if op["action"] in {"delete_object", "clear_scene"} and not confirm_destructive:
                blocked_destructive.append(op)
                continue
            validated_ops.append(validate_blender_operation(op, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive))

        return {
            "prompt": text,
            "target_blender_version": str(self.core.config.get("blender.target_version", "5.1")),
            "operations": validated_ops,
            "requires_confirmation": requires_confirmation and not confirm_destructive,
            "pending_destructive_operations": blocked_destructive,
        }

    def save_instruction_bundle(self, plan: Dict[str, Any], filename: str = "blender_ops_bundle.json") -> Path:
        """Save validated instructions to exports/ so Kaggle assets can be executed in local Blender 5.1.1."""
        out_dir = self.core.config.path("exports_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = out_dir / self.core.files.sanitize_filename(Path(filename).stem, fallback="blender_ops")
        bundle_path = bundle_path.with_suffix(".json")
        bundle_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return bundle_path
