"""Safe workspace file operations, path sanitization, and hashing for RED AI."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional

from core.exceptions import SecurityError


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class FileManager:
    """Handles path containment, atomic writes, asset staging, and checksum verification."""

    def __init__(self, workspace: Path, allowed_roots: Optional[List[Path]] = None):
        self.workspace = Path(workspace).resolve()
        self.allowed_roots = [self.workspace]
        for root in allowed_roots or []:
            self.allowed_roots.append(Path(root).resolve())

    @staticmethod
    def sanitize_filename(name: str, fallback: str = "asset") -> str:
        cleaned = _SAFE_NAME_RE.sub("_", (name or "").strip()).strip("._")
        return cleaned[:96] or fallback

    def ensure_safe_path(self, target: Path | str, extra_roots: Optional[List[Path]] = None) -> Path:
        candidate = Path(target).resolve()
        roots = list(self.allowed_roots) + [Path(r).resolve() for r in (extra_roots or [])]
        for root in roots:
            try:
                candidate.relative_to(root)
                return candidate
            except ValueError:
                continue
        raise SecurityError(
            f"Access outside allowed workspace roots blocked: {candidate}",
            code="PATH_TRAVERSAL_BLOCKED",
        )

    @staticmethod
    def sha256(path: Path | str) -> str:
        file_path = Path(path)
        h = hashlib.sha256()
        with file_path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                h.update(chunk)
        return h.hexdigest()

    def copy_to_dir(self, src: Path | str, dest_dir: Path | str, filename: Optional[str] = None) -> Path:
        src_path = Path(src).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Source file does not exist: {src_path}")
        dest_root = self.ensure_safe_path(dest_dir)
        dest_root.mkdir(parents=True, exist_ok=True)
        out_name = self.sanitize_filename(filename or src_path.stem, fallback="file") + src_path.suffix.lower()
        dest_path = self.ensure_safe_path(dest_root / out_name)
        shutil.copy2(src_path, dest_path)
        return dest_path

    def file_summary(self, path: Path | str) -> Dict[str, object]:
        p = Path(path)
        if not p.is_file():
            return {"path": str(p), "exists": False}
        stat = p.stat()
        return {
            "path": str(p),
            "name": p.name,
            "exists": True,
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 3),
            "sha256": self.sha256(p),
        }
