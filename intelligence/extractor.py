"""Structured prompt parameter, style, material, and dimension extraction."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


_STYLE_KEYWORDS = [
    "futuristic",
    "realistic",
    "abandoned",
    "cyberpunk",
    "sci-fi",
    "military",
    "industrial",
    "medieval",
    "stylized",
    "minimalist",
    "weathered",
    "damaged",
    "clean",
    "low poly",
    "high detail",
]

_ARCHETYPES = {
    "vehicle": ("vehicle", "tank", "car", "truck", "rover", "apc", "mech", "ship", "aircraft", "drone"),
    "building": ("building", "house", "bunker", "warehouse", "tower", "factory", "ruin", "structure"),
    "furniture": ("table", "chair", "desk", "bench", "cabinet", "shelf", "crate"),
    "weapon": ("rifle", "sword", "cannon", "turret", "blade", "shield"),
    "primitive": ("cube", "box", "sphere", "cylinder", "cone", "plane", "torus"),
    "prop": ("barrel", "container", "crate", "helmet", "robot", "console", "generator"),
}

_MATERIAL_PRESETS = {
    "military_armor": ("military", "armor", "armored", "tank", "olive", "camo", "kevlar"),
    "weathered_concrete": ("abandoned", "concrete", "ruin", "building", "brick", "wall", "bunker"),
    "oak_wood": ("wood", "wooden", "oak", "timber", "plank", "table", "chair"),
    "brushed_steel": ("steel", "metal", "iron", "chrome", "metallic", "futuristic", "mech"),
    "carbon_fiber": ("carbon", "cyberpunk", "sci-fi", "drone", "stealth"),
    "rusted_iron": ("rust", "rusted", "corroded", "scrap"),
    "matte_plastic": ("plastic", "polymer", "matte"),
}

_DIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?(?:\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?)?",
    re.IGNORECASE,
)


def _to_meters(value: str, unit: Optional[str]) -> float:
    num = float(value)
    u = (unit or "m").lower()
    if u == "cm":
        return num / 100.0
    if u == "mm":
        return num / 1000.0
    if u == "ft":
        return num * 0.3048
    return num


def extract_parameters(prompt: str = "") -> Dict[str, Any]:
    """Extract styles, archetype, dimensions, quality targets, and material hints."""
    text = (prompt or "").strip()
    lower = text.lower()

    styles: List[str] = [s for s in _STYLE_KEYWORDS if s in lower]

    archetype = "generic_object"
    for cat, terms in _ARCHETYPES.items():
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in terms):
            archetype = cat
            break

    material_preset = None
    for preset, terms in _MATERIAL_PRESETS.items():
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in terms):
            material_preset = preset
            break

    dimensions = None
    dim_match = _DIM_RE.search(text)
    if dim_match:
        u1 = dim_match.group(2) or dim_match.group(4) or dim_match.group(6) or "m"
        u2 = dim_match.group(4) or u1
        u3 = dim_match.group(6) or u2
        dims = {
            "width_m": round(_to_meters(dim_match.group(1), u1), 4),
            "depth_m": round(_to_meters(dim_match.group(3), u2), 4),
        }
        if dim_match.group(5):
            dims["height_m"] = round(_to_meters(dim_match.group(5), u3), 4)
        dimensions = dims

    # Quality / resolution tuning from natural language
    steps = 30
    octree_resolution = 256
    if any(k in lower for k in ("high detail", "more detailed", "detailed", "ultra", "realistic")):
        steps = 40
        octree_resolution = 320
    elif any(k in lower for k in ("fast", "draft", "quick", "preview", "low poly")):
        steps = 20
        octree_resolution = 192

    # Clean asset name suggestion
    words = [re.sub(r"[^a-zA-Z0-9]", "", w) for w in text.split()]
    stop = {"a", "an", "the", "create", "generate", "make", "build", "add", "to", "this", "model", "object", "open", "blender", "and", "for"}
    filtered = [w for w in words if w and w.lower() not in stop]
    asset_name = "_".join(filtered[:4]) or "RED_AI_Asset"

    return {
        "styles": styles,
        "style": ", ".join(styles) if styles else "neutral",
        "archetype": archetype,
        "material_preset": material_preset or "brushed_steel",
        "dimensions": dimensions,
        "steps": steps,
        "guidance": 5.0,
        "octree_resolution": octree_resolution,
        "asset_name": asset_name,
        "wants_more_detail": any(k in lower for k in ("more detailed", "higher detail", "subdivide", "add detail")),
        "wants_optimization": any(k in lower for k in ("optimize", "optimise", "decimate", "low poly", "reduce")),
        "wants_unreal": "unreal" in lower or "ue5" in lower or "fbx" in lower,
    }
