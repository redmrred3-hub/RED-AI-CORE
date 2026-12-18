"""Stage 5: 3D Mesh Inspection, Validation, Cleanup, UV Generation, Optimization, and Export."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from core.exceptions import ValidationError

log = logging.getLogger("red_ai.geometry")


class MeshProcessingEngine:
    """Validates, repairs, UV-unwraps, decimates, and exports 3D meshes."""

    SUPPORTED_FORMATS = {"glb", "gltf", "obj", "ply", "stl"}

    def __init__(self, core: Any):
        self.core = core

    @staticmethod
    def load_mesh(mesh_path: Path | str) -> trimesh.Trimesh:
        path = Path(mesh_path)
        if not path.is_file():
            raise FileNotFoundError(f"Mesh file not found: {path}")
        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValidationError(f"Scene contains no triangle geometry: {path}", code="EMPTY_MESH")
            loaded = trimesh.util.concatenate(geoms)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValidationError(f"Unsupported loaded mesh type: {type(loaded).__name__}", code="INVALID_MESH")
        if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
            raise ValidationError(f"Mesh has zero vertices or faces: {path}", code="EMPTY_MESH")
        return loaded

    def inspect(self, mesh_or_path: trimesh.Trimesh | Path | str, fast: bool = False) -> Dict[str, Any]:
        mesh = self.load_mesh(mesh_or_path) if not isinstance(mesh_or_path, trimesh.Trimesh) else mesh_or_path
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        has_nan = bool(np.isnan(verts).any() or np.isinf(verts).any())

        areas = np.asarray(mesh.area_faces, dtype=np.float64) if len(faces) else np.array([])
        degenerate_faces = int(np.sum(areas <= 1e-12)) if len(areas) else 0

        bounds = mesh.bounds.tolist() if mesh.bounds is not None else [[0, 0, 0], [0, 0, 0]]
        extents = mesh.extents.tolist() if mesh.extents is not None else [0.0, 0.0, 0.0]

        has_uvs = bool(
            getattr(mesh, "visual", None) is not None
            and getattr(mesh.visual, "uv", None) is not None
            and len(mesh.visual.uv) == len(verts)
        )
        has_vertex_normals = bool(getattr(mesh, "vertex_normals", None) is not None and len(mesh.vertex_normals) == len(verts))

        heavy_mesh = fast or len(faces) > 60000
        if heavy_mesh:
            components = 1
            is_watertight = False
            winding_ok = True
            euler_num = None
            volume = None
        else:
            try:
                components = len(mesh.split(only_watertight=False))
            except Exception:
                components = 1
            is_watertight = bool(mesh.is_watertight)
            winding_ok = bool(mesh.is_winding_consistent)
            euler_num = int(mesh.euler_number) if not has_nan else None
            volume = round(float(mesh.volume), 5) if is_watertight and not has_nan else None

        issues: List[str] = []
        warnings: List[str] = []
        min_faces = int(self.core.config.get("geometry.min_faces_valid", 4))

        if len(faces) < min_faces:
            issues.append(f"Mesh has too few faces ({len(faces)} < {min_faces}).")
        if has_nan:
            issues.append("Mesh contains NaN or Inf vertex coordinates.")
        if degenerate_faces > 0:
            warnings.append(f"Mesh has {degenerate_faces} zero-area/degenerate faces.")
        if not heavy_mesh and not is_watertight:
            warnings.append("Mesh is not watertight (open boundary edges detected).")
        if not heavy_mesh and not winding_ok:
            warnings.append("Mesh face winding / normal orientation is inconsistent.")
        if not has_uvs:
            warnings.append("Mesh has no UV coordinates yet.")
        if components > 12:
            warnings.append(f"Mesh has {components} disconnected components (possible floaters).")

        return {
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
            "triangles": int(len(faces)),
            "bounds_min": [round(float(x), 4) for x in bounds[0]],
            "bounds_max": [round(float(x), 4) for x in bounds[1]],
            "extents_m": [round(float(x), 4) for x in extents],
            "surface_area": round(float(mesh.area), 5) if not has_nan else 0.0,
            "volume": volume,
            "is_watertight": is_watertight,
            "is_winding_consistent": winding_ok,
            "euler_number": euler_num,
            "degenerate_faces": degenerate_faces,
            "disconnected_components": int(components),
            "has_uvs": has_uvs,
            "has_normals": has_vertex_normals,
            "has_nan_or_inf": has_nan,
            "valid_geometry": len(issues) == 0,
            "production_ready": len(issues) == 0 and has_uvs and winding_ok and degenerate_faces == 0,
            "issues": issues,
            "warnings": warnings,
        }

    @staticmethod
    def _remove_floaters(mesh: trimesh.Trimesh, min_face_ratio: float = 0.005) -> trimesh.Trimesh:
        try:
            parts = mesh.split(only_watertight=False)
        except Exception:
            return mesh
        if len(parts) <= 1:
            return mesh
        total_faces = max(1, len(mesh.faces))
        largest = max(parts, key=lambda p: len(p.faces))
        kept = [p for p in parts if (len(p.faces) / total_faces) >= min_face_ratio or p is largest]
        if not kept:
            return largest
        if len(kept) == 1:
            return kept[0]
        return trimesh.util.concatenate(kept)

    @staticmethod
    def generate_uvs(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Generate clean per-face triplanar/box-projected UVs (or xatlas charts if installed)."""
        # Unweld vertices slightly only if needed to avoid UV stretching across sharp 90-degree edges
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            return mesh

        # Use xatlas only for reasonably decimated meshes; xatlas can stall 10+ minutes on >45k Marching Cubes faces
        if len(faces) <= 45000:
            try:
                import xatlas

                vmapping, indices, uvs = xatlas.parametrize(verts.astype(np.float32), faces.astype(np.uint32))
                unwrapped = trimesh.Trimesh(vertices=verts[vmapping], faces=indices, process=False)
                unwrapped.visual = trimesh.visual.TextureVisuals(uv=np.clip(uvs, 0.0, 1.0))
                return unwrapped
            except Exception:
                pass

        # Deterministic triplanar/box UV projection per face (unwelds per-triangle for clean zero-seam stretching)
        tri_verts = verts[faces]  # (F, 3, 3)
        face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
        if len(face_normals) != len(faces):
            trimesh.repair.fix_normals(mesh)
            face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

        bmin = verts.min(axis=0)
        bspan = np.maximum(verts.max(axis=0) - bmin, 1e-6)
        norm_verts = (tri_verts - bmin) / bspan  # (F, 3, 3) in [0, 1]

        abs_n = np.abs(face_normals)
        dom_axis = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z

        uvs = np.zeros((len(faces), 3, 2), dtype=np.float32)
        mask_x = dom_axis == 0
        mask_y = dom_axis == 1
        mask_z = dom_axis == 2

        uvs[mask_x, :, 0] = norm_verts[mask_x, :, 1]
        uvs[mask_x, :, 1] = norm_verts[mask_x, :, 2]
        uvs[mask_y, :, 0] = norm_verts[mask_y, :, 0]
        uvs[mask_y, :, 1] = norm_verts[mask_y, :, 2]
        uvs[mask_z, :, 0] = norm_verts[mask_z, :, 0]
        uvs[mask_z, :, 1] = norm_verts[mask_z, :, 1]

        flat_verts = tri_verts.reshape(-1, 3)
        flat_faces = np.arange(len(flat_verts), dtype=np.int64).reshape(-1, 3)
        flat_uvs = np.clip(uvs.reshape(-1, 2), 0.0, 1.0)

        out = trimesh.Trimesh(vertices=flat_verts, faces=flat_faces, process=False)
        out.visual = trimesh.visual.TextureVisuals(uv=flat_uvs)
        return out

    @staticmethod
    def _vertex_cluster_decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
        """Pure-NumPy grid vertex clustering fallback when optional decimators are unavailable."""
        if len(mesh.faces) <= target_faces or target_faces < 4:
            return mesh
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        ratio = max(0.05, min(0.95, target_faces / float(len(faces))))
        grid_res = max(6, int(round(np.cbrt(len(verts) * ratio) * 1.4)))

        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        span = np.maximum(bmax - bmin, 1e-6)
        coords = np.floor(((verts - bmin) / span) * grid_res).astype(np.int64)
        _, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)

        new_verts = np.zeros((len(counts), 3), dtype=np.float64)
        np.add.at(new_verts, inverse, verts)
        new_verts /= counts[:, None]

        remapped = inverse[faces]
        valid = (remapped[:, 0] != remapped[:, 1]) & (remapped[:, 1] != remapped[:, 2]) & (remapped[:, 0] != remapped[:, 2])
        new_faces = remapped[valid]
        if len(new_faces) < 4:
            return mesh

        reduced = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=True)
        return reduced if len(reduced.faces) >= 4 else mesh

    def optimize(self, mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
        if len(mesh.faces) <= target_faces:
            return mesh
        # Try pymeshlab quadric edge collapse (available on Kaggle), fast_simplification, then pure-NumPy clustering
        try:
            import pymeshlab

            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices), face_matrix=np.asarray(mesh.faces)))
            ms.apply_filter(
                "meshing_decimation_quadric_edge_collapse",
                targetfacenum=int(target_faces),
                preserveboundary=True,
                preservenormal=True,
                preservetopology=True,
                autoclean=True,
            )
            cm = ms.current_mesh()
            if cm.face_number() >= 4:
                return trimesh.Trimesh(vertices=cm.vertex_matrix(), faces=cm.face_matrix(), process=False)
        except Exception:
            pass

        if hasattr(mesh, "simplify_quadric_decimation"):
            try:
                simplified = mesh.simplify_quadric_decimation(face_count=int(target_faces))
                if isinstance(simplified, trimesh.Trimesh) and len(simplified.faces) >= 4:
                    return simplified
            except Exception:
                pass
        return self._vertex_cluster_decimate(mesh, target_faces)

    def repair_and_clean(
        self,
        mesh: trimesh.Trimesh,
        remove_floaters: bool = True,
        repair_normals: bool = True,
    ) -> trimesh.Trimesh:
        cleaned = mesh.copy()
        verts = np.asarray(cleaned.vertices, dtype=np.float64)
        if np.isnan(verts).any() or np.isinf(verts).any():
            valid_mask = np.isfinite(verts).all(axis=1)
            if not valid_mask.any():
                raise ValidationError("All mesh vertices are NaN or Inf.", code="CORRUPT_GEOMETRY")
            remap = np.full(len(verts), -1, dtype=np.int64)
            remap[valid_mask] = np.arange(int(valid_mask.sum()))
            f = np.asarray(cleaned.faces, dtype=np.int64)
            keep_f = (remap[f[:, 0]] >= 0) & (remap[f[:, 1]] >= 0) & (remap[f[:, 2]] >= 0)
            cleaned = trimesh.Trimesh(vertices=verts[valid_mask], faces=remap[f[keep_f]], process=False)

        if self.core.config.get("geometry.remove_duplicate_vertices", True):
            cleaned.merge_vertices()
        if self.core.config.get("geometry.remove_degenerate_faces", True):
            cleaned.update_faces(cleaned.nondegenerate_faces())
            cleaned.update_faces(cleaned.unique_faces())
        cleaned.remove_unreferenced_vertices()

        if remove_floaters and len(cleaned.faces) <= 100000:
            cleaned = self._remove_floaters(cleaned)

        if repair_normals:
            try:
                if len(cleaned.faces) <= 60000:
                    trimesh.repair.fix_winding(cleaned)
                trimesh.repair.fix_normals(cleaned)
            except Exception as exc:
                log.debug("Normal repair warning: %s", exc)

        return cleaned

    def export_mesh(
        self,
        mesh: trimesh.Trimesh,
        output_path: Path | str,
        fmt: Optional[str] = None,
    ) -> Dict[str, Any]:
        out = Path(output_path)
        ext = (fmt or out.suffix.lstrip(".") or "glb").lower()
        if ext not in self.SUPPORTED_FORMATS:
            raise ValidationError(
                f"Unsupported trimesh export format '{ext}'. Supported: {sorted(self.SUPPORTED_FORMATS)}.",
                code="UNSUPPORTED_EXPORT_FORMAT",
            )
        out = out.with_suffix(f".{ext}")
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out), file_type=ext)
        if not out.is_file() or out.stat().st_size == 0:
            raise ValidationError(f"Export failed or produced empty file: {out}", code="EXPORT_FAILED")

        reloaded = self.load_mesh(out)
        return {
            "path": str(out),
            "format": ext,
            "size_bytes": out.stat().st_size,
            "verified_vertices": int(len(reloaded.vertices)),
            "verified_faces": int(len(reloaded.faces)),
        }

    def process(
        self,
        mesh_path: Path | str,
        output_path: Optional[Path | str] = None,
        optimize: bool = False,
        target_faces: Optional[int] = None,
        generate_uvs: bool = True,
        export_formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        src = Path(mesh_path)
        mesh = self.load_mesh(src)
        before_stats = self.inspect(mesh)

        processed = self.repair_and_clean(
            mesh,
            remove_floaters=True,
            repair_normals=bool(self.core.config.get("geometry.repair_normals", True)),
        )

        max_faces = int(target_faces or self.core.config.get("geometry.target_max_faces", 100000))
        if optimize and len(processed.faces) > max_faces:
            processed = self.optimize(processed, max_faces)

        if generate_uvs and self.core.config.get("geometry.auto_uv_unwrap", True):
            processed = self.generate_uvs(processed)
            try:
                trimesh.repair.fix_normals(processed)
            except Exception:
                pass

        after_stats = self.inspect(processed)

        base_out = Path(output_path) if output_path else (self.core.config.path("exports_dir") / f"{src.stem}_processed.glb")
        formats = export_formats or [base_out.suffix.lstrip(".") or "glb"]
        exports: Dict[str, Any] = {}
        for fmt in formats:
            target = base_out.with_suffix(f".{fmt.lower()}")
            exports[fmt.lower()] = self.export_mesh(processed, target, fmt=fmt)

        primary_export = next(iter(exports.values()))
        self.core.understanding.context.active_mesh_path = primary_export["path"]
        self.core.logs.record_event("geometry", "process", "ok", {"output": primary_export["path"], "faces": after_stats["faces"]})

        return {
            "source_path": str(src),
            "mesh_path": primary_export["path"],
            "exports": exports,
            "before_stats": before_stats,
            "after_stats": after_stats,
        }
