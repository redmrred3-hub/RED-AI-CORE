"""Stage 6: Procedural UV-aware PBR Texture Generator and GLB Material Packer."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image
import pygltflib
import trimesh


@dataclass(frozen=True)
class PBRMaterialPreset:
    name: str
    base_rgb: tuple[int, int, int]
    secondary_rgb: tuple[int, int, int]
    roughness_base: float
    metallic_base: float
    pattern: str  # brushed | noise | wood | concrete | carbon | rusted
    bump_strength: float


MATERIAL_PRESETS: Dict[str, PBRMaterialPreset] = {
    "military_armor": PBRMaterialPreset("military_armor", (74, 84, 62), (52, 60, 44), 0.58, 0.35, "noise", 1.8),
    "weathered_concrete": PBRMaterialPreset("weathered_concrete", (134, 132, 126), (92, 90, 84), 0.88, 0.02, "concrete", 2.6),
    "oak_wood": PBRMaterialPreset("oak_wood", (148, 98, 56), (104, 64, 34), 0.62, 0.0, "wood", 1.5),
    "brushed_steel": PBRMaterialPreset("brushed_steel", (178, 184, 192), (140, 148, 158), 0.32, 0.92, "brushed", 1.0),
    "carbon_fiber": PBRMaterialPreset("carbon_fiber", (38, 42, 48), (22, 24, 28), 0.36, 0.25, "carbon", 1.4),
    "rusted_iron": PBRMaterialPreset("rusted_iron", (138, 68, 42), (76, 54, 48), 0.82, 0.55, "rusted", 2.8),
    "matte_plastic": PBRMaterialPreset("matte_plastic", (56, 62, 72), (44, 48, 56), 0.68, 0.0, "noise", 0.6),
    "cyber_neon_metal": PBRMaterialPreset("cyber_neon_metal", (24, 30, 46), (220, 28, 62), 0.28, 0.88, "carbon", 1.3),
}


def resolve_preset_name(prompt: str = "", explicit_preset: Optional[str] = None) -> str:
    if explicit_preset and explicit_preset in MATERIAL_PRESETS:
        return explicit_preset
    lower = (prompt or "").lower()
    mapping = [
        ("military_armor", ("military", "armor", "tank", "camo", "olive", "vehicle")),
        ("weathered_concrete", ("concrete", "abandoned", "building", "brick", "stone", "bunker")),
        ("oak_wood", ("wood", "wooden", "oak", "table", "timber", "plank")),
        ("rusted_iron", ("rust", "rusted", "corroded", "scrap")),
        ("carbon_fiber", ("carbon", "stealth", "drone")),
        ("cyber_neon_metal", ("neon", "cyberpunk", "red ai", "glow")),
        ("matte_plastic", ("plastic", "polymer", "matte")),
    ]
    for preset_name, terms in mapping:
        if any(t in lower for t in terms):
            return preset_name
    return "brushed_steel"


def _fbm_field(size: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = np.zeros((size, size), dtype=np.float32)
    weight = 0.5
    for grid in (8, 16, 32, 64, 128):
        coarse = rng.random((grid, grid), dtype=np.float32)
        up = np.array(
            Image.fromarray((coarse * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        field += up * weight
        weight *= 0.5
    field = (field - field.min()) / max(1e-6, float(field.max() - field.min()))
    return field


def _height_to_normal_map(height: np.ndarray, strength: float = 1.5) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def generate_pbr_texture_maps(
    preset_name: str,
    output_dir: Path,
    resolution: int = 512,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate tileable Albedo, Roughness, Metallic, Normal, and AO PNG maps."""
    preset = MATERIAL_PRESETS.get(preset_name, MATERIAL_PRESETS["brushed_steel"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    res = max(128, min(2048, int(resolution)))

    noise = _fbm_field(res, seed=seed)
    y_idx, x_idx = np.mgrid[0:res, 0:res]

    if preset.pattern == "wood":
        rings = np.sin((x_idx / max(1.0, res / 18.0)) + noise * 4.5) * 0.5 + 0.5
        grain = 0.65 * rings + 0.35 * noise
    elif preset.pattern == "brushed":
        row_noise = np.repeat(_fbm_field(res, seed=seed + 1)[:, :1], res, axis=1)
        grain = 0.7 * row_noise + 0.3 * noise
    elif preset.pattern == "carbon":
        weave = (((x_idx // 8) + (y_idx // 8)) % 2).astype(np.float32)
        grain = 0.6 * weave + 0.4 * noise
    elif preset.pattern in {"concrete", "rusted"}:
        pitting = np.clip((noise - 0.55) * 2.4, 0.0, 1.0)
        grain = 0.55 * noise + 0.45 * pitting
    else:
        grain = noise

    c1 = np.array(preset.base_rgb, dtype=np.float32)
    c2 = np.array(preset.secondary_rgb, dtype=np.float32)
    albedo = np.clip(c1[None, None, :] * (1.0 - grain[..., None]) + c2[None, None, :] * grain[..., None], 0, 255).astype(np.uint8)

    roughness = np.clip((preset.roughness_base + (grain - 0.5) * 0.25) * 255.0, 10, 250).astype(np.uint8)
    metallic_val = np.full_like(grain, preset.metallic_base) + ((0.5 - grain) * 0.15 if preset.metallic_base > 0.1 else 0.0)
    metallic = np.clip(metallic_val * 255.0, 0, 255).astype(np.uint8)
    ao = np.clip((0.75 + 0.25 * (1.0 - grain)) * 255.0, 80, 255).astype(np.uint8)
    normal = _height_to_normal_map(grain, strength=preset.bump_strength)

    # glTF 2.0 packs Occlusion=R, Roughness=G, Metallic=B
    orm = np.stack([ao, roughness, metallic], axis=-1)

    paths = {
        "albedo": output_dir / f"{preset.name}_albedo.png",
        "roughness": output_dir / f"{preset.name}_roughness.png",
        "metallic": output_dir / f"{preset.name}_metallic.png",
        "normal": output_dir / f"{preset.name}_normal.png",
        "ao": output_dir / f"{preset.name}_ao.png",
        "orm": output_dir / f"{preset.name}_orm.png",
    }

    Image.fromarray(albedo, mode="RGB").save(paths["albedo"])
    Image.fromarray(roughness, mode="L").save(paths["roughness"])
    Image.fromarray(metallic, mode="L").save(paths["metallic"])
    Image.fromarray(normal, mode="RGB").save(paths["normal"])
    Image.fromarray(ao, mode="L").save(paths["ao"])
    Image.fromarray(orm, mode="RGB").save(paths["orm"])

    return {
        "preset": preset.name,
        "resolution": res,
        "maps": {k: str(v) for k, v in paths.items()},
    }


def _png_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def pack_pbr_glb(
    mesh: trimesh.Trimesh,
    maps: Dict[str, str],
    output_glb: Path,
    material_name: str = "RED_AI_PBR_Material",
) -> Path:
    """Embed PBR Albedo, ORM (AO+Roughness+Metallic), and Normal textures into a GLB file."""
    output_glb = Path(output_glb)
    output_glb.parent.mkdir(parents=True, exist_ok=True)

    # Export clean geometry to GLB bytes in memory first
    buf = BytesIO()
    mesh.export(buf, file_type="glb")
    raw_glb = buf.getvalue()
    temp_path = output_glb.with_suffix(".tmp.glb")
    temp_path.write_bytes(raw_glb)
    try:
        gltf = pygltflib.GLTF2().load(str(temp_path))
    finally:
        if temp_path.exists():
            temp_path.unlink()

    images = []
    textures = []

    def _add_tex(tex_path_str: Optional[str]) -> Optional[int]:
        if not tex_path_str:
            return None
        p = Path(tex_path_str)
        if not p.is_file():
            return None
        images.append(pygltflib.Image(uri=_png_data_uri(p)))
        textures.append(pygltflib.Texture(source=len(images) - 1))
        return len(textures) - 1

    albedo_idx = _add_tex(maps.get("albedo"))
    orm_idx = _add_tex(maps.get("orm"))
    normal_idx = _add_tex(maps.get("normal"))

    pbr = pygltflib.PbrMetallicRoughness(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    if albedo_idx is not None:
        pbr.baseColorTexture = pygltflib.TextureInfo(index=albedo_idx)
    if orm_idx is not None:
        pbr.metallicRoughnessTexture = pygltflib.TextureInfo(index=orm_idx)

    mat = pygltflib.Material(name=material_name, pbrMetallicRoughness=pbr)
    if normal_idx is not None:
        normal_cls = getattr(pygltflib, "NormalMaterialTexture", getattr(pygltflib, "NormalTextureInfo", pygltflib.TextureInfo))
        mat.normalTexture = normal_cls(index=normal_idx)
    if orm_idx is not None:
        occ_cls = getattr(pygltflib, "OcclusionTextureInfo", pygltflib.TextureInfo)
        mat.occlusionTexture = occ_cls(index=orm_idx)

    gltf.images = images
    gltf.textures = textures
    gltf.materials = [mat]
    for mesh_obj in gltf.meshes or []:
        for prim in mesh_obj.primitives:
            prim.material = 0

    gltf.save(str(output_glb))
    return output_glb
