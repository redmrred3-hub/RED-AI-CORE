"""Stage 10: Unreal Engine 5.8 Asset Preparation and Export Validation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.exceptions import ValidationError


class UnrealExporter:
    """Validates scale, naming, UVs, materials, and exports structured UE 5.8 asset bundles."""

    def __init__(self, core: Any):
        self.core = core

    def normalize_asset_name(self, raw_name: str, asset_type: str = "static_mesh") -> str:
        clean = self.core.files.sanitize_filename(raw_name, fallback="Asset")
        prefix_map = {
            "static_mesh": str(self.core.config.get("unreal.static_mesh_prefix", "SM_")),
            "material": str(self.core.config.get("unreal.material_prefix", "M_")),
            "texture": str(self.core.config.get("unreal.texture_prefix", "T_")),
        }
        prefix = prefix_map.get(asset_type, "SM_")
        if clean.startswith(prefix):
            return clean
        return f"{prefix}{clean}"

    def prepare_asset(
        self,
        mesh_path: Path | str,
        asset_name: Optional[str] = None,
        scale_to_centimeters: bool = False,
        apply_pbr_if_untextured: bool = True,
    ) -> Dict[str, Any]:
        src = Path(mesh_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source mesh not found for Unreal export: {src}")

        geom = self.core.geometry
        mesh = geom.load_mesh(src)
        stats = geom.inspect(mesh)

        if not stats["valid_geometry"]:
            raise ValidationError(
                f"Mesh failed geometry validation before Unreal export: {'; '.join(stats['issues'])}",
                code="UE_INVALID_GEOMETRY",
            )

        # Ensure UV coordinates exist (required by Unreal Engine materials & lightmaps)
        if not stats["has_uvs"]:
            mesh = geom.generate_uvs(mesh)
            stats = geom.inspect(mesh)

        ue_name = self.normalize_asset_name(asset_name or src.stem, "static_mesh")
        export_root = self.core.config.path("exports_dir") / "Unreal" / ue_name
        meshes_dir = export_root / "Meshes"
        materials_dir = export_root / "Materials"
        meshes_dir.mkdir(parents=True, exist_ok=True)
        materials_dir.mkdir(parents=True, exist_ok=True)

        warnings: List[str] = list(stats.get("warnings", []))
        extents = stats["extents_m"]
        max_dim = max(extents) if extents else 0.0
        if max_dim < 0.05:
            warnings.append(
                f"Asset extent is very small ({max_dim:.4f} m). Unreal Engine uses centimeters (1 unit = 1 cm); enable 100x scale."
            )
        elif max_dim > 500.0:
            warnings.append(f"Asset extent is very large ({max_dim:.2f} m); verify units before importing into UE 5.8.")

        max_tris = int(self.core.config.get("unreal.max_recommended_triangles", 250000))
        if stats["triangles"] > max_tris:
            warnings.append(
                f"Triangle count ({stats['triangles']}) exceeds recommended budget ({max_tris}); consider Nanite or decimation."
            )

        # Optional UE centimeter scaling for direct GLB meter->cm workflows
        export_mesh_obj = mesh.copy()
        if scale_to_centimeters:
            export_mesh_obj.apply_scale(float(self.core.config.get("unreal.unit_scale_cm", 100.0)))

        glb_path = meshes_dir / f"{ue_name}.glb"
        obj_path = meshes_dir / f"{ue_name}.obj"

        if apply_pbr_if_untextured:
            tex_res = self.core.texture.apply_material(
                mesh_path=src,
                output_path=glb_path,
                prefer_hunyuan_paint=False,
            )
            material_info = {
                "material_name": self.normalize_asset_name(tex_res["preset"], "material"),
                "preset": tex_res["preset"],
                "textures": tex_res["texture_maps"],
            }
            if scale_to_centimeters:
                # Re-export scaled GLB/OBJ cleanly if cm scaling was requested
                geom.export_mesh(export_mesh_obj, glb_path, fmt="glb")
        else:
            geom.export_mesh(export_mesh_obj, glb_path, fmt="glb")
            material_info = {"material_name": self.normalize_asset_name("Default", "material"), "textures": {}}

        geom.export_mesh(export_mesh_obj, obj_path, fmt="obj")

        # Attempt real FBX export via Blender 5.1 if connected or installed
        fbx_path = meshes_dir / f"{ue_name}.fbx"
        fbx_status: Dict[str, Any] = {"exported": False, "path": None, "reason": None}
        blender_ctrl = self.core.blender_controller
        if blender_ctrl.client.ping(connect_timeout=1.0) is not None:
            try:
                blender_ctrl.execute_batch(
                    [
                        {"action": "import_asset", "params": {"filepath": str(glb_path)}},
                        {"action": "prepare_unreal_export", "params": {"asset_name": ue_name}},
                        {"action": "export_asset", "params": {"filepath": str(fbx_path), "format": "fbx"}},
                    ]
                )
                if fbx_path.is_file() and fbx_path.stat().st_size > 0:
                    fbx_status = {"exported": True, "path": str(fbx_path), "reason": "Exported via Blender 5.1 FBX bridge"}
            except Exception as exc:
                fbx_status["reason"] = f"Blender FBX export failed: {exc}"
        else:
            fbx_status["reason"] = (
                "Blender 5.1 bridge not connected in this session; GLB & OBJ exported. "
                "Use GLB directly in UE 5.8 Interchange or run Blender bridge for FBX."
            )

        report = {
            "target_engine": f"Unreal Engine {self.core.config.get('unreal.target_version', '5.8')}",
            "live_unreal_connection": False,
            "live_control_note": "Offline Unreal Engine 5.8 asset validation & export bundle (no live UE Editor RPC).",
            "asset_name": ue_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_mesh": str(src),
            "export_root": str(export_root),
            "exports": {
                "glb": str(glb_path),
                "obj": str(obj_path),
                "fbx": fbx_status,
            },
            "scale_recommendation": {
                "blender_unit": "meters",
                "unreal_unit": "centimeters",
                "applied_scale_multiplier": 100.0 if scale_to_centimeters else 1.0,
                "ue_import_uniform_scale": 1.0 if scale_to_centimeters else 100.0,
            },
            "mesh_stats": stats,
            "material_compatibility": material_info,
            "warnings": warnings,
            "import_checklist": [
                f"Import {glb_path.name} (or .fbx via Blender) into Content/{ue_name}/.",
                "Enable Import Materials & Textures for GLB/Interchange.",
                "Keep Import Uniform Scale = 100.0 unless exported with scale_to_centimeters=True.",
                "Verify Nanite or LOD0 settings in UE 5.8 Static Mesh Editor.",
            ],
        }

        report_path = export_root / f"{ue_name}_UE58_Report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)
        self.core.logs.record_event("unreal_export", "prepare_asset", "ok", {"asset": ue_name, "glb": str(glb_path)})
        return report
