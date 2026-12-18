"""Stage 8/9: Allowlist validation, parameter checks, and safety gates for Blender 5.1."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Set

from core.exceptions import SecurityError, ValidationError


ALLOWED_PRIMITIVES: Set[str] = {"cube", "sphere", "cylinder", "cone", "plane", "torus", "monkey"}
ALLOWED_PROP_TYPES: Set[str] = {"barrel", "crate", "pillar", "pedestal", "archway"}
ALLOWED_MODIFIERS: Set[str] = {"subdivide", "bevel", "decimate", "smooth", "solidify", "remesh", "shade_smooth"}
ALLOWED_UV_MODES: Set[str] = {"smart_project", "cube_project", "lightmap_pack"}
ALLOWED_LIGHT_MODES: Set[str] = {"studio_3point", "sun_sky", "cyber_neon", "area"}
ALLOWED_IMPORT_EXTS: Set[str] = {".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply"}
ALLOWED_EXPORT_EXTS: Set[str] = {"glb", "fbx", "obj", "stl"}

ACTION_SPECS: Dict[str, Dict[str, Any]] = {
    "ping": {"destructive": False, "description": "Check Blender bridge liveness and version."},
    "inspect_scene": {"destructive": False, "description": "Return objects, poly counts, materials, lights, and cameras."},
    "create_primitive": {"destructive": False, "description": "Create a Blender primitive mesh."},
    "build_wooden_table": {"destructive": False, "description": "Build a multi-part procedural wooden table in Blender."},
    "build_procedural_prop": {"destructive": False, "description": "Build a multi-part barrel, crate, pillar, pedestal, or archway in Blender."},
    "import_asset": {"destructive": False, "description": "Import a validated 3D asset file into the Blender scene."},
    "transform_object": {"destructive": False, "description": "Translate, rotate, or scale a named or active object."},
    "modify_geometry": {"destructive": False, "description": "Apply safe geometry modifiers (subdivide, bevel, decimate, etc.)."},
    "create_pbr_material": {"destructive": False, "description": "Create a Principled BSDF material compatible with Blender 5.1."},
    "assign_material": {"destructive": False, "description": "Assign an existing material to an object."},
    "unwrap_uvs": {"destructive": False, "description": "Unwrap mesh UVs using Smart UV Project, Cube Project, or Lightmap Pack."},
    "setup_camera": {"destructive": False, "description": "Add or configure a scene camera."},
    "setup_lighting": {"destructive": False, "description": "Create studio, sun/sky, or cyber-neon lighting rigs."},
    "organize_scene": {"destructive": False, "description": "Organize collections, apply transforms, and rename objects."},
    "prepare_unreal_export": {"destructive": False, "description": "Apply UE 5.8 scale, naming, UV, and transform preparation."},
    "export_asset": {"destructive": False, "description": "Export selected or active assets to FBX, GLB, OBJ, or STL."},
    "delete_object": {"destructive": True, "description": "Delete a specific object (requires explicit confirmation)."},
    "clear_scene": {"destructive": True, "description": "Remove all objects in the scene (requires explicit confirmation)."},
}


def validate_blender_operation(
    op: Dict[str, Any],
    allowed_roots: Iterable[Path] | None = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Validate a single Blender operation against the strict allowlist and safety rules."""
    if not isinstance(op, dict):
        raise ValidationError("Blender operation must be a dictionary.", code="INVALID_BLENDER_OP")

    action = str(op.get("action", "")).strip()
    if action not in ACTION_SPECS:
        raise SecurityError(
            f"Blender action '{action}' is not in the RED AI allowlist.",
            code="DISALLOWED_BLENDER_ACTION",
        )

    spec = ACTION_SPECS[action]
    params = dict(op.get("params") or {})

    # Block any attempt to smuggle executable code or shell payloads
    for forbidden_key in ("code", "script", "python", "eval", "exec", "command", "shell"):
        if forbidden_key in params or forbidden_key in op:
            raise SecurityError(
                f"Arbitrary code/command field '{forbidden_key}' is forbidden in Blender operations.",
                code="UNSAFE_BLENDER_PAYLOAD",
            )

    if spec["destructive"] and not (confirm_destructive or bool(op.get("confirmed", False))):
        raise SecurityError(
            f"Destructive Blender action '{action}' requires explicit user confirmation.",
            code="CONFIRMATION_REQUIRED",
        )

    if action == "create_primitive":
        prim = str(params.get("primitive", "cube")).lower()
        if prim not in ALLOWED_PRIMITIVES:
            raise ValidationError(f"Unsupported primitive '{prim}'.", code="INVALID_PRIMITIVE")
        params["primitive"] = prim
        size = float(params.get("size", 2.0))
        if not (0.001 <= size <= 1000.0):
            raise ValidationError("Primitive size must be between 0.001 and 1000.0 meters.", code="INVALID_PARAM")
        params["size"] = size

    elif action == "build_procedural_prop":
        prop_type = str(params.get("prop_type", "crate")).lower()
        if prop_type not in ALLOWED_PROP_TYPES:
            raise ValidationError(f"Unsupported procedural prop '{prop_type}'.", code="INVALID_PROP")
        params["prop_type"] = prop_type
        scale = float(params.get("scale", 1.0))
        if not (0.05 <= scale <= 100.0):
            raise ValidationError("Prop scale must be between 0.05 and 100.0.", code="INVALID_PARAM")
        params["scale"] = scale

    elif action == "modify_geometry":
        mod = str(params.get("operation", "subdivide")).lower()
        if mod not in ALLOWED_MODIFIERS:
            raise ValidationError(f"Unsupported geometry operation '{mod}'.", code="INVALID_MODIFIER")
        params["operation"] = mod

    elif action == "unwrap_uvs":
        mode = str(params.get("mode", "smart_project")).lower()
        if mode not in ALLOWED_UV_MODES:
            raise ValidationError(f"Unsupported UV unwrap mode '{mode}'.", code="INVALID_UV_MODE")
        params["mode"] = mode

    elif action == "setup_lighting":
        rig = str(params.get("rig", "studio_3point")).lower()
        if rig not in ALLOWED_LIGHT_MODES:
            raise ValidationError(f"Unsupported lighting rig '{rig}'.", code="INVALID_LIGHT_RIG")
        params["rig"] = rig

    elif action == "import_asset":
        raw_path = params.get("filepath")
        if not raw_path:
            raise ValidationError("import_asset requires 'filepath'.", code="MISSING_FILEPATH")
        p = Path(str(raw_path)).resolve()
        if p.suffix.lower() not in ALLOWED_IMPORT_EXTS:
            raise ValidationError(f"Unsupported import format '{p.suffix}'.", code="INVALID_IMPORT_FORMAT")
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(p, root) for root in roots):
                raise SecurityError(f"Import path outside allowed roots: {p}", code="PATH_TRAVERSAL_BLOCKED")
        params["filepath"] = str(p)

    elif action == "export_asset":
        fmt = str(params.get("format", "glb")).lower().lstrip(".")
        if fmt not in ALLOWED_EXPORT_EXTS:
            raise ValidationError(f"Unsupported Blender export format '{fmt}'.", code="INVALID_EXPORT_FORMAT")
        raw_out = params.get("filepath")
        if not raw_out:
            raise ValidationError("export_asset requires 'filepath'.", code="MISSING_FILEPATH")
        out_p = Path(str(raw_out)).resolve()
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(out_p, root) for root in roots):
                raise SecurityError(f"Export path outside allowed roots: {out_p}", code="PATH_TRAVERSAL_BLOCKED")
        params["format"] = fmt
        params["filepath"] = str(out_p)

    return {"action": action, "params": params, "destructive": spec["destructive"]}


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False
