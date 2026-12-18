"""Task classification and natural-language intent parsing for RED AI."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional


@dataclass
class IntentMatch:
    primary_task: str
    confidence: float
    secondary_tasks: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


_BLENDER_PATTERNS = re.compile(
    r"\b(blender|open blender|bpy|cube|sphere|cylinder|table|chair|camera|lighting|light|"
    r"unwrap|uvs?|bevel|subdivide|decimate|remesh|modifier|scene|collection|move|rotate|scale)\b",
    re.IGNORECASE,
)
_UNREAL_PATTERNS = re.compile(
    r"\b(unreal|ue5|ue\s*5\.?8|fbx|game engine|import into unreal|prepare.*unreal)\b",
    re.IGNORECASE,
)
_MATERIAL_PATTERNS = re.compile(
    r"\b(material|materials|texture|textures|pbr|albedo|roughness|metallic|metal|wood|wooden|"
    r"concrete|rust|steel|armor|paint|shader|color|skin)\b",
    re.IGNORECASE,
)
_GEOMETRY_PATTERNS = re.compile(
    r"\b(detailed|detail|optimize|optimise|cleanup|clean up|repair|normals|retopo|simplify|"
    r"reduce faces|low poly|watertight|manifold|validate mesh|inspect mesh|fix mesh)\b",
    re.IGNORECASE,
)
_CREATION_PATTERNS = re.compile(
    r"\b(create|generate|make|build|model|design|synthesize|craft|render|produce)\b",
    re.IGNORECASE,
)
_IMAGE_REF_PATTERNS = re.compile(
    r"\b(from image|this image|uploaded image|photo|picture|reference image|image to 3d|img2?3d)\b",
    re.IGNORECASE,
)


def classify_intent(
    prompt: str = "",
    has_image: bool = False,
    has_mesh: bool = False,
) -> IntentMatch:
    """Classify a user request into one primary RED AI task plus optional follow-up stages."""
    text = (prompt or "").strip()
    lower = text.lower()
    reasons: List[str] = []
    secondary: List[str] = []

    if has_image and (not text or _IMAGE_REF_PATTERNS.search(lower) or not _BLENDER_PATTERNS.search(lower)):
        if _MATERIAL_PATTERNS.search(lower) and has_mesh:
            reasons.append("Mesh and material keywords present alongside image reference")
            return IntentMatch("material_texture", 0.90, [], reasons)
        reasons.append("Image input provided for Image-to-3D generation")
        if _MATERIAL_PATTERNS.search(lower):
            secondary.append("material_texture")
        if _UNREAL_PATTERNS.search(lower):
            secondary.append("unreal_export")
        return IntentMatch("image_to_3d", 0.94, secondary, reasons)

    if _UNREAL_PATTERNS.search(lower) and not _CREATION_PATTERNS.search(lower) and not _BLENDER_PATTERNS.search(lower):
        reasons.append("Unreal Engine export keywords matched")
        return IntentMatch("unreal_export", 0.92, [], reasons)

    # Explicit Blender command or Blender-targeted primitive/scene operation
    if "blender" in lower or (
        _BLENDER_PATTERNS.search(lower)
        and any(
            kw in lower
            for kw in (
                "open blender",
                "in blender",
                "create a cube",
                "add a camera",
                "create lighting",
                "add lighting",
                "unwrap the uv",
                "wooden table",
                "modify this object",
                "scene",
                "bevel",
                "subdivide",
            )
        )
    ):
        reasons.append("Explicit Blender operation or scene instruction detected")
        if _UNREAL_PATTERNS.search(lower):
            secondary.append("unreal_export")
        if _MATERIAL_PATTERNS.search(lower):
            secondary.append("material_texture")
        return IntentMatch("blender_operation", 0.93, secondary, reasons)

    # Requests modifying an existing mesh ("Make this object more detailed", "Add materials to this model")
    if _GEOMETRY_PATTERNS.search(lower) and (
        has_mesh or any(ref in lower for ref in ("this object", "this model", "this mesh", "the mesh", "it"))
    ):
        reasons.append("Geometry optimization/detailing request on existing model")
        if _MATERIAL_PATTERNS.search(lower):
            secondary.append("material_texture")
        if _UNREAL_PATTERNS.search(lower):
            secondary.append("unreal_export")
        return IntentMatch("geometry_process", 0.89, secondary, reasons)

    if _MATERIAL_PATTERNS.search(lower) and (
        has_mesh or any(ref in lower for ref in ("this object", "this model", "this mesh", "add materials", "apply a material"))
    ):
        reasons.append("Material/texture assignment request on existing model")
        if _UNREAL_PATTERNS.search(lower):
            secondary.append("unreal_export")
        return IntentMatch("material_texture", 0.91, secondary, reasons)

    if _UNREAL_PATTERNS.search(lower):
        reasons.append("Unreal Engine preparation requested")
        return IntentMatch("unreal_export", 0.87, [], reasons)

    if text and _CREATION_PATTERNS.search(lower):
        reasons.append("3D asset creation prompt detected")
        if _MATERIAL_PATTERNS.search(lower):
            secondary.append("material_texture")
        if _UNREAL_PATTERNS.search(lower):
            secondary.append("unreal_export")
        return IntentMatch("text_to_3d", 0.88, secondary, reasons)

    if has_mesh and _BLENDER_PATTERNS.search(lower):
        return IntentMatch("blender_operation", 0.80, [], ["Mesh context with Blender modifier keywords"])

    if text:
        reasons.append("Defaulting free-form object description to Text-to-3D pipeline")
        return IntentMatch("text_to_3d", 0.72, secondary, reasons)

    if has_mesh:
        return IntentMatch("geometry_process", 0.75, [], ["Mesh provided without prompt; defaulting to inspection"])

    return IntentMatch("system_command", 0.50, [], ["No prompt, image, or mesh provided"])
