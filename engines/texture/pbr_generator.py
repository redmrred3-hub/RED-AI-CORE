"""Stage 6: Procedural Structured PBR Texture Generator & Front/Back Image Atlas Projection."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pygltflib
import trimesh


@dataclass(frozen=True)
class PBRMaterialPreset:
    name: str
    base_rgb: tuple[int, int, int]
    secondary_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    roughness_base: float
    metallic_base: float
    pattern: str
    bump_strength: float


MATERIAL_PRESETS: Dict[str, PBRMaterialPreset] = {
    "military_armor": PBRMaterialPreset("military_armor", (72, 82, 60), (46, 54, 38), (118, 126, 108), 0.52, 0.45, "armor", 2.2),
    "weathered_concrete": PBRMaterialPreset("weathered_concrete", (138, 136, 130), (88, 86, 80), (62, 60, 56), 0.90, 0.0, "concrete", 3.0),
    "oak_wood": PBRMaterialPreset("oak_wood", (152, 98, 52), (96, 56, 28), (64, 36, 18), 0.58, 0.0, "wood", 1.9),
    "polished_oak": PBRMaterialPreset("polished_oak", (166, 110, 56), (112, 68, 32), (82, 46, 20), 0.24, 0.0, "wood", 1.4),
    "dark_walnut": PBRMaterialPreset("dark_walnut", (58, 32, 18), (34, 18, 10), (78, 44, 24), 0.42, 0.0, "wood", 1.7),
    "brushed_steel": PBRMaterialPreset("brushed_steel", (186, 192, 200), (144, 152, 162), (220, 226, 232), 0.26, 0.95, "brushed", 1.4),
    "dark_industrial": PBRMaterialPreset("dark_industrial", (42, 46, 52), (26, 29, 34), (88, 94, 104), 0.46, 0.78, "armor", 2.0),
    "titanium_scifi": PBRMaterialPreset("titanium_scifi", (166, 174, 186), (104, 112, 126), (212, 220, 230), 0.30, 0.88, "armor", 1.8),
    "gold_brass": PBRMaterialPreset("gold_brass", (212, 170, 74), (142, 106, 36), (242, 212, 128), 0.24, 0.96, "brushed", 1.3),
    "carbon_fiber": PBRMaterialPreset("carbon_fiber", (34, 38, 44), (16, 18, 22), (62, 68, 78), 0.30, 0.28, "carbon", 2.0),
    "rusted_iron": PBRMaterialPreset("rusted_iron", (142, 64, 36), (72, 54, 48), (162, 168, 174), 0.84, 0.50, "rusted", 3.2),
    "matte_plastic": PBRMaterialPreset("matte_plastic", (52, 56, 64), (38, 42, 48), (74, 80, 90), 0.64, 0.0, "stipple", 1.0),
    "cyber_neon_metal": PBRMaterialPreset("cyber_neon_metal", (22, 24, 30), (14, 16, 22), (225, 29, 72), 0.24, 0.90, "cyber_panel", 1.8),
}

_COLOR_TINTS: Dict[str, tuple[int, int, int]] = {
    "red": (176, 42, 42),
    "crimson": (158, 24, 44),
    "blue": (46, 98, 178),
    "cobalt": (36, 78, 164),
    "cyan": (34, 168, 188),
    "green": (58, 118, 66),
    "olive": (74, 86, 56),
    "yellow": (204, 168, 44),
    "orange": (196, 98, 34),
    "purple": (118, 54, 158),
    "white": (222, 224, 228),
    "silver": (198, 204, 212),
    "black": (24, 26, 30),
    "dark": (34, 36, 42),
    "gold": (212, 170, 74),
    "brass": (196, 152, 62),
}


def resolve_preset_name(prompt: str = "", explicit_preset: Optional[str] = None) -> str:
    if explicit_preset and explicit_preset in MATERIAL_PRESETS:
        return explicit_preset
    lower = (prompt or "").lower()
    mapping = [
        ("dark_walnut", ("dark walnut", "walnut", "espresso", "mahogany")),
        ("polished_oak", ("polished oak", "glossy oak", "varnished wood", "varnished oak")),
        ("dark_industrial", ("dark industrial", "industrial dark", "dark metal", "charcoal metal")),
        ("military_armor", ("military", "armor", "tank", "camo", "olive", "vehicle")),
        ("weathered_concrete", ("concrete", "abandoned", "building", "brick", "stone", "bunker")),
        ("oak_wood", ("wood", "wooden", "oak", "table", "timber", "plank")),
        ("gold_brass", ("gold", "golden", "brass", "bronze", "copper")),
        ("titanium_scifi", ("titanium", "aerospace", "alloy", "spaceship", "hull")),
        ("rusted_iron", ("rust", "rusted", "corroded", "scrap")),
        ("carbon_fiber", ("carbon", "stealth", "drone")),
        ("cyber_neon_metal", ("neon", "cyberpunk", "red ai", "glow", "cyber", "emissive")),
        ("matte_plastic", ("plastic", "polymer", "matte")),
    ]
    for preset_name, terms in mapping:
        if any(t in lower for t in terms):
            return preset_name
    return "brushed_steel"


def modulate_preset(preset: PBRMaterialPreset, prompt: str = "") -> PBRMaterialPreset:
    """Adapt PBR base/accent palette and surface roughness/metallicity from natural-language descriptors."""
    lower = (prompt or "").lower()
    if not lower:
        return preset

    base = np.array(preset.base_rgb, dtype=np.float32)
    sec = np.array(preset.secondary_rgb, dtype=np.float32)
    acc = np.array(preset.accent_rgb, dtype=np.float32)
    rough = preset.roughness_base
    metal = preset.metallic_base

    for word, rgb in _COLOR_TINTS.items():
        if word in lower.split() or f" {word} " in f" {lower} ":
            tint = np.array(rgb, dtype=np.float32)
            if preset.pattern == "cyber_panel":
                # Keep dark chassis and tint emissive trim for cyber panels unless explicitly dark/white
                if word not in {"black", "dark"}:
                    acc = tint
            else:
                blend = 0.72 if word not in {"dark", "light"} else 0.55
                base = base * (1.0 - blend) + tint * blend
                sec = sec * (1.0 - blend * 0.8) + (tint * 0.58) * (blend * 0.8)
            break

    if any(k in lower for k in ("glossy", "polished", "mirror", "chrome", "shiny")):
        rough = max(0.08, rough * 0.45)
    elif any(k in lower for k in ("matte", "flat", "rough", "dusty", "weathered", "dirty")):
        rough = min(0.95, max(rough, 0.74))

    if any(k in lower for k in ("metallic", "chrome", "metal", "steel")):
        metal = max(metal, 0.85)
    elif any(k in lower for k in ("ceramic", "plastic", "rubber", "matte paint")):
        metal = min(metal, 0.08)

    return PBRMaterialPreset(
        name=preset.name,
        base_rgb=tuple(int(np.clip(v, 0, 255)) for v in base),
        secondary_rgb=tuple(int(np.clip(v, 0, 255)) for v in sec),
        accent_rgb=tuple(int(np.clip(v, 0, 255)) for v in acc),
        roughness_base=round(float(rough), 3),
        metallic_base=round(float(metal), 3),
        pattern=preset.pattern,
        bump_strength=preset.bump_strength,
    )


def _fbm_field(size: int, seed: int = 42, octaves: tuple[int, ...] = (8, 16, 32, 64, 128, 256)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = np.zeros((size, size), dtype=np.float32)
    weight = 0.5
    for grid in octaves:
        if grid > size:
            break
        coarse = rng.random((grid, grid), dtype=np.float32)
        up = np.array(
            Image.fromarray((coarse * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        field += up * weight
        weight *= 0.55
    field = (field - field.min()) / max(1e-6, float(field.max() - field.min()))
    return field


def _panel_seams(res: int, tiles: int = 4, seam_px: int = 3) -> np.ndarray:
    step = max(16, res // tiles)
    y_idx, x_idx = np.mgrid[0:res, 0:res]
    gx = np.minimum(x_idx % step, step - (x_idx % step))
    gy = np.minimum(y_idx % step, step - (y_idx % step))
    dist = np.minimum(gx, gy).astype(np.float32)
    return np.clip(1.0 - (dist / max(1.0, float(seam_px))), 0.0, 1.0)


def _height_to_normal_map(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def bake_mesh_uv_guides(
    mesh: trimesh.Trimesh,
    vertex_ao: np.ndarray,
    vertex_curvature: np.ndarray,
    resolution: int = 512,
) -> Dict[str, np.ndarray]:
    """Rasterize per-vertex geometric AO & edge curvature onto the mesh's 2D UV layout."""
    res = max(128, min(2048, int(resolution)))
    uvs = getattr(getattr(mesh, "visual", None), "uv", None)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if uvs is None or len(uvs) != len(mesh.vertices) or len(faces) == 0:
        return {
            "ao": np.ones((res, res), dtype=np.float32),
            "wear": np.zeros((res, res), dtype=np.float32),
        }

    uv_arr = np.clip(np.asarray(uvs, dtype=np.float32), 0.0, 1.0)
    # PIL Y=0 is top while UV V=0 is bottom
    px_x = uv_arr[:, 0] * (res - 1)
    px_y = (1.0 - uv_arr[:, 1]) * (res - 1)

    ao_img = Image.new("L", (res, res), 0)
    wear_img = Image.new("L", (res, res), 0)
    mask_img = Image.new("L", (res, res), 0)

    draw_ao = ImageDraw.Draw(ao_img)
    draw_wear = ImageDraw.Draw(wear_img)
    draw_mask = ImageDraw.Draw(mask_img)

    # Subsample ultra-dense meshes slightly if >40k faces while painting solid islands
    step = 1 if len(faces) <= 40000 else max(1, len(faces) // 40000)
    f_slice = faces[::step]
    f_ao = np.mean(vertex_ao[f_slice], axis=1)
    f_curv = np.clip(np.mean(vertex_curvature[f_slice], axis=1), 0.0, 1.0)

    for idx in range(len(f_slice)):
        a, b, c = f_slice[idx]
        poly = [
            (float(px_x[a]), float(px_y[a])),
            (float(px_x[b]), float(px_y[b])),
            (float(px_x[c]), float(px_y[c])),
        ]
        ao_val = int(np.clip(round(float(f_ao[idx]) * 255.0), 30, 255))
        wear_val = int(np.clip(round(float(f_curv[idx]) * 255.0), 0, 255))
        draw_ao.polygon(poly, fill=ao_val, outline=ao_val)
        draw_wear.polygon(poly, fill=wear_val, outline=wear_val)
        draw_mask.polygon(poly, fill=255, outline=255)

    # Dilate painted UV islands to prevent dark seam gutters and smooth transitions
    ao_dil = ao_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=1.2))
    wear_dil = wear_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=1.4))
    cov = np.asarray(mask_img.filter(ImageFilter.MaxFilter(5)), dtype=np.float32) > 127

    ao_arr = np.asarray(ao_dil, dtype=np.float32) / 255.0
    wear_arr = np.asarray(wear_dil, dtype=np.float32) / 255.0
    ao_out = np.where(cov, np.clip(ao_arr, 0.22, 1.0), 0.92).astype(np.float32)
    wear_out = np.where(cov, np.clip(wear_arr, 0.0, 1.0), 0.0).astype(np.float32)
    return {"ao": ao_out, "wear": wear_out}


def generate_pbr_texture_maps(
    preset_name: str,
    output_dir: Path,
    resolution: int = 512,
    seed: int = 42,
    prompt: str = "",
    baked_guides: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Generate structured tileable Albedo, Roughness, Metallic, Normal, AO, and ORM maps (with optional baked mesh AO/edge wear)."""
    base_preset = MATERIAL_PRESETS.get(preset_name, MATERIAL_PRESETS["brushed_steel"])
    preset = modulate_preset(base_preset, prompt=prompt)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    res = max(128, min(2048, int(resolution)))

    rng = np.random.default_rng(seed)
    noise = _fbm_field(res, seed=seed)
    fine = rng.random((res, res), dtype=np.float32)
    y_idx, x_idx = np.mgrid[0:res, 0:res]

    c1 = np.array(preset.base_rgb, dtype=np.float32)
    c2 = np.array(preset.secondary_rgb, dtype=np.float32)
    ca = np.array(preset.accent_rgb, dtype=np.float32)

    metallic_map = np.full((res, res), preset.metallic_base, dtype=np.float32)
    roughness_map = np.full((res, res), preset.roughness_base, dtype=np.float32)
    ao_map = np.clip(0.88 - 0.18 * noise, 0.45, 1.0)
    height_map = noise.copy()

    if preset.pattern == "armor":
        seams = _panel_seams(res, tiles=4, seam_px=max(2, res // 160))
        edge_wear = np.clip((seams - 0.25) * 1.4, 0.0, 1.0) * (noise > 0.48)
        camo_macro = (noise > 0.56).astype(np.float32) * 0.65
        albedo_f = c1 * (1.0 - camo_macro[..., None]) + c2 * camo_macro[..., None]
        albedo_f = albedo_f * (1.0 - seams[..., None] * 0.55) + ca * (edge_wear[..., None] * 0.45)
        albedo_f += (fine[..., None] - 0.5) * 10.0
        height_map = noise * 0.5 + fine * 0.15 - seams * 0.7
        roughness_map = np.clip(preset.roughness_base + (noise - 0.5) * 0.25 - edge_wear * 0.22 + seams * 0.2, 0.15, 0.95)
        metallic_map = np.clip(preset.metallic_base + edge_wear * 0.45 - seams * 0.2, 0.0, 1.0)
        ao_map = np.clip(0.92 - seams * 0.55 - noise * 0.12, 0.25, 1.0)

    elif preset.pattern == "wood":
        plank_h = max(16, res // 6)
        plank_seam = ((y_idx % plank_h) < max(2, res // 256)).astype(np.float32)
        plank_id = (y_idx // plank_h) * 37.0
        rings = np.sin(((y_idx + plank_id) / max(2.0, res / 42.0)) + noise * 7.5 + np.sin(x_idx / max(8.0, res / 8.0)) * 1.4) * 0.5 + 0.5
        grain = 0.62 * rings + 0.28 * noise + 0.10 * fine
        albedo_f = c1 * (1.0 - grain[..., None]) + c2 * grain[..., None]
        albedo_f = albedo_f * (1.0 - plank_seam[..., None] * 0.65)
        height_map = grain * 0.75 - plank_seam * 0.65
        roughness_map = np.clip(preset.roughness_base + (grain - 0.5) * 0.22 + plank_seam * 0.2, 0.25, 0.95)
        ao_map = np.clip(0.94 - plank_seam * 0.5 - grain * 0.1, 0.3, 1.0)

    elif preset.pattern == "brushed":
        streak_base = rng.random((res, max(8, res // 16)), dtype=np.float32)
        streaks = np.array(Image.fromarray((streak_base * 255).astype(np.uint8)).resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        seams = _panel_seams(res, tiles=3, seam_px=max(2, res // 180))
        blend = 0.65 * streaks + 0.25 * noise + 0.10 * fine
        albedo_f = c1 * (1.0 - blend[..., None] * 0.45) + c2 * (blend[..., None] * 0.45)
        albedo_f = albedo_f * (1.0 - seams[..., None] * 0.55)
        height_map = blend * 0.55 - seams * 0.75
        roughness_map = np.clip(preset.roughness_base + (blend - 0.5) * 0.16 + seams * 0.25, 0.12, 0.85)
        ao_map = np.clip(0.95 - seams * 0.55, 0.3, 1.0)

    elif preset.pattern == "carbon":
        cell = max(4, res // 64)
        twill = (((x_idx // cell) + (y_idx // cell)) % 4 < 2).astype(np.float32)
        fiber = 0.75 * twill + 0.25 * noise
        albedo_f = c1 * fiber[..., None] + c2 * (1.0 - fiber[..., None])
        height_map = twill * 0.65 + noise * 0.2
        roughness_map = np.clip(preset.roughness_base + (1.0 - twill) * 0.18, 0.15, 0.75)
        metallic_map = np.clip(preset.metallic_base + twill * 0.15, 0.0, 0.8)

    elif preset.pattern == "rusted":
        rust_mask = np.clip((noise - 0.42) * 2.8, 0.0, 1.0)
        pitting = np.clip((fine - 0.65) * 2.0, 0.0, 1.0) * rust_mask
        albedo_f = ca * (1.0 - rust_mask[..., None]) + c1 * (rust_mask[..., None] * 0.75) + c2 * (rust_mask[..., None] * 0.25)
        albedo_f -= pitting[..., None] * 35.0
        height_map = (1.0 - rust_mask) * 0.35 + noise * 0.45 - pitting * 0.5
        metallic_map = np.clip((1.0 - rust_mask) * 0.92, 0.0, 1.0)
        roughness_map = np.clip(0.28 + rust_mask * 0.64, 0.2, 0.96)
        ao_map = np.clip(0.92 - rust_mask * 0.28 - pitting * 0.25, 0.3, 1.0)

    elif preset.pattern == "concrete":
        speckle = (fine > 0.85).astype(np.float32) * 0.35 - (fine < 0.12).astype(np.float32) * 0.35
        crack = np.clip(1.0 - np.abs(noise - 0.50) * 32.0, 0.0, 1.0)
        albedo_f = c1 * (1.0 - noise[..., None] * 0.55) + c2 * (noise[..., None] * 0.55) + speckle[..., None] * 28.0
        albedo_f = albedo_f * (1.0 - crack[..., None] * 0.5)
        height_map = noise * 0.65 + fine * 0.25 - crack * 0.8
        roughness_map = np.clip(0.82 + noise * 0.14, 0.65, 0.98)
        ao_map = np.clip(0.9 - crack * 0.55 - noise * 0.15, 0.25, 1.0)

    elif preset.pattern == "cyber_panel":
        seams = _panel_seams(res, tiles=4, seam_px=max(2, res // 140))
        neon_trim = np.clip(seams - 0.45, 0.0, 1.0) * 2.0
        albedo_f = c1 * (1.0 - noise[..., None] * 0.35) + c2 * (noise[..., None] * 0.35)
        albedo_f = albedo_f * (1.0 - neon_trim[..., None]) + ca * neon_trim[..., None]
        height_map = noise * 0.35 - seams * 0.75
        roughness_map = np.clip(preset.roughness_base + seams * 0.2, 0.15, 0.85)
        metallic_map = np.clip(preset.metallic_base * (1.0 - neon_trim * 0.7), 0.1, 1.0)

    else:
        albedo_f = c1 * (1.0 - noise[..., None] * 0.4) + c2 * (noise[..., None] * 0.4) + (fine[..., None] - 0.5) * 14.0
        height_map = noise * 0.5 + fine * 0.35

    albedo = np.clip(albedo_f, 0, 255).astype(np.uint8)
    if baked_guides is not None:
        baked_ao = baked_guides.get("ao")
        baked_wear = baked_guides.get("wear")
        if baked_ao is not None and baked_ao.shape == (res, res):
            ao_map = np.clip(ao_map * (0.45 + 0.55 * baked_ao), 0.18, 1.0)
            albedo_f = albedo_f * (0.62 + 0.38 * baked_ao[..., None])
            roughness_map = np.clip(roughness_map + (1.0 - baked_ao) * 0.16, 0.10, 0.98)
            height_map = height_map - (1.0 - baked_ao) * 0.18
        if baked_wear is not None and baked_wear.shape == (res, res):
            wear_mask = np.clip(baked_wear * (0.45 + 0.55 * noise), 0.0, 1.0)
            albedo_f = albedo_f * (1.0 - wear_mask[..., None] * 0.55) + ca * (wear_mask[..., None] * 0.55)
            roughness_map = np.clip(roughness_map - wear_mask * 0.22, 0.08, 0.96)
            metallic_map = np.clip(metallic_map + wear_mask * 0.38, 0.0, 1.0)
            height_map = height_map + wear_mask * 0.12
        albedo = np.clip(albedo_f, 0, 255).astype(np.uint8)

    roughness = np.clip(roughness_map * 255.0, 12, 250).astype(np.uint8)
    metallic = np.clip(metallic_map * 255.0, 0, 255).astype(np.uint8)
    ao = np.clip(ao_map * 255.0, 50, 255).astype(np.uint8)
    normal = _height_to_normal_map(height_map, strength=preset.bump_strength)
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

    buf = BytesIO()
    mesh.export(buf, file_type="glb")
    temp_path = output_glb.with_suffix(".tmp.glb")
    temp_path.write_bytes(buf.getvalue())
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


def project_image_to_glb(
    mesh: trimesh.Trimesh,
    image_path: Path | str,
    output_glb: Path | str,
    material_name: str = "M_Projected_Preview",
) -> Path:
    """Project a front-view reference image onto front-facing triangles and synthesize a clean tone-matched back coat."""
    img_path = Path(image_path)
    out_glb = Path(output_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img)
    alpha = arr[..., 3]
    fg_mask = alpha > 64
    if fg_mask.any():
        ys, xs = np.where(fg_mask)
        crop = arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        fg_pixels = crop[crop[..., 3] > 64][:, :3]
        fill_rgb = np.median(fg_pixels, axis=0).astype(np.uint8) if len(fg_pixels) else np.array([128, 128, 128], dtype=np.uint8)
        rgb = crop[..., :3].copy()
        rgb[crop[..., 3] <= 64] = fill_rgb
        front_img = Image.fromarray(rgb, mode="RGB")
    else:
        front_img = img.convert("RGB")
        fill_rgb = np.median(np.array(front_img).reshape(-1, 3), axis=0).astype(np.uint8)

    # Build a 1024x512 split atlas: left half = crisp front photo, right half = smooth tone-matched & textured back coat
    tile = 512
    front_resized = front_img.resize((tile, tile), Image.Resampling.LANCZOS)
    back_base = front_resized.filter(ImageFilter.GaussianBlur(radius=38))
    coat_grain = (_fbm_field(tile, seed=77, octaves=(16, 32, 64)) - 0.5) * 14.0
    back_arr = (
        np.array(back_base, dtype=np.float32) * 0.52
        + fill_rgb.astype(np.float32) * 0.48
        + coat_grain[..., None]
    )
    back_resized = Image.fromarray(np.clip(back_arr, 0, 255).astype(np.uint8), mode="RGB")

    atlas = Image.new("RGB", (tile * 2, tile))
    atlas.paste(front_resized, (0, 0))
    atlas.paste(back_resized, (tile, 0))

    tex_path = out_glb.with_suffix(".projected_albedo.png")
    atlas.save(str(tex_path))

    # Map front-facing triangles (nz >= -0.05) to left atlas half [0.01..0.49] and rear triangles to right half [0.51..0.99]
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    tri_verts = verts[faces]  # (F, 3, 3)

    bmin = verts.min(axis=0)
    bspan = np.maximum(verts.max(axis=0) - bmin, 1e-6)
    u_raw = np.clip((tri_verts[..., 0] - bmin[0]) / bspan[0], 0.02, 0.98)
    v_raw = np.clip((tri_verts[..., 1] - bmin[1]) / bspan[1], 0.02, 0.98)

    is_front = fn[:, 2] >= -0.05
    u_atlas = np.where(is_front[:, None], u_raw * 0.48 + 0.01, 0.51 + (1.0 - u_raw) * 0.48)
    uvs = np.stack([u_atlas, v_raw], axis=-1).reshape(-1, 2).astype(np.float32)

    projected = trimesh.Trimesh(
        vertices=tri_verts.reshape(-1, 3),
        faces=np.arange(len(faces) * 3, dtype=np.int64).reshape(-1, 3),
        process=False,
    )
    projected.visual = trimesh.visual.TextureVisuals(uv=uvs)

    buf = BytesIO()
    projected.export(buf, file_type="glb")
    temp_path = out_glb.with_suffix(".tmp_proj.glb")
    temp_path.write_bytes(buf.getvalue())
    try:
        gltf = pygltflib.GLTF2().load(str(temp_path))
    finally:
        if temp_path.exists():
            temp_path.unlink()

    gltf.images = [pygltflib.Image(uri=_png_data_uri(tex_path))]
    gltf.textures = [pygltflib.Texture(source=0)]
    pbr = pygltflib.PbrMetallicRoughness(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=0.05,
        roughnessFactor=0.72,
        baseColorTexture=pygltflib.TextureInfo(index=0),
    )
    gltf.materials = [pygltflib.Material(name=material_name, pbrMetallicRoughness=pbr)]
    for mesh_obj in gltf.meshes or []:
        for prim in mesh_obj.primitives:
            prim.material = 0
    gltf.save(str(out_glb))
    return out_glb
