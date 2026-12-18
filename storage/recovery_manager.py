"""Stage 12: Automated Checkpoints, Explicit Verifiable Backups, and Session Recovery."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import zipfile


class StorageAndRecoveryManager:
    """Manages session checkpoints, config/project backups, recovery reports, and Kaggle disk budgets."""

    def __init__(self, core: Any):
        self.core = core
        self.storage_dir = core.config.path("storage_dir")
        self.checkpoints_dir = self.storage_dir / "checkpoints"
        self.backups_dir = core.config.path("backups_dir")
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, name: str, state: Dict[str, Any]) -> Path:
        safe = self.core.files.sanitize_filename(name, fallback="checkpoint")
        cp_path = self.checkpoints_dir / f"{safe}.json"
        tmp_path = self.checkpoints_dir / f"{safe}.json.tmp"
        payload = {
            "checkpoint": safe,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "environment": self.core.config.environment,
            "context": self.core.understanding.context.to_dict(),
            "state": state,
        }
        tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp_path.replace(cp_path)
        return cp_path

    def load_checkpoint(self, name: str) -> Optional[Dict[str, Any]]:
        safe = self.core.files.sanitize_filename(name, fallback="checkpoint")
        cp_path = self.checkpoints_dir / f"{safe}.json"
        if not cp_path.is_file():
            return None
        return json.loads(cp_path.read_text(encoding="utf-8"))

    def latest_session_recovery(self) -> Dict[str, Any]:
        checkpoints = sorted(self.checkpoints_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        latest = None
        if checkpoints:
            try:
                latest = json.loads(checkpoints[0].read_text(encoding="utf-8"))
            except Exception as exc:
                latest = {"error": f"Failed reading latest checkpoint: {exc}"}
        return {
            "checkpoint_count": len(checkpoints),
            "latest_checkpoint_file": str(checkpoints[0]) if checkpoints else None,
            "latest_checkpoint": latest,
            "backups": self.list_backups(),
            "storage_health": self.storage_health(),
        }

    def storage_health(self) -> Dict[str, Any]:
        disk = self.core.hardware.disk_status()
        warn_pct = float(self.core.config.get("storage.disk_warning_threshold_pct", 80.0))
        is_kaggle = self.core.config.environment == "kaggle"
        warning = None
        if is_kaggle and disk["kaggle_budget_used_pct"] >= warn_pct:
            warning = (
                f"Kaggle working storage is at {disk['kaggle_budget_used_pct']}% of the "
                f"{disk['kaggle_budget_gb']} GB limit. Create a backup archive or export assets."
            )
        elif disk["fs_used_pct"] >= 92.0:
            warning = f"Local filesystem disk usage is high ({disk['fs_used_pct']}%)."

        return {
            "environment": self.core.config.environment,
            "temporary_storage_warning": (
                "Kaggle /kaggle/working storage is ephemeral across expired sessions; explicit backups/exports are required."
                if is_kaggle
                else "Local persistent filesystem active."
            ),
            "disk": disk,
            "warning": warning,
        }

    def create_backup_archive(self, include_outputs: bool = True) -> Dict[str, Any]:
        """Create a verifiable ZIP backup of config, library, checkpoints, logs, and optional exports."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        archive_path = self.backups_dir / f"red_ai_backup_{ts}.zip"
        active_cfg = self.core.config.save_user_config()

        targets: List[tuple[str, Path]] = [
            ("config/active_config.yaml", active_cfg),
            ("model_library", self.core.config.path("model_library_dir")),
            ("storage/checkpoints", self.checkpoints_dir),
            ("logs", self.core.config.path("logs_dir")),
        ]
        if include_outputs:
            targets.append(("exports", self.core.config.path("exports_dir")))
            targets.append(("output", self.core.config.path("output_dir")))

        manifest_files: List[Dict[str, Any]] = []
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_prefix, src in targets:
                if src.is_file():
                    zf.write(src, arcname=arc_prefix)
                    manifest_files.append(
                        {"arcname": arc_prefix, "size_bytes": src.stat().st_size, "sha256": self.core.files.sha256(src)}
                    )
                elif src.is_dir():
                    for item in src.rglob("*"):
                        if item.is_file() and item.name != ".gitkeep":
                            rel = item.relative_to(src).as_posix()
                            arcname = f"{arc_prefix}/{rel}"
                            zf.write(item, arcname=arcname)
                            manifest_files.append(
                                {"arcname": arcname, "size_bytes": item.stat().st_size, "sha256": self.core.files.sha256(item)}
                            )
            zf.writestr("manifest.json", json.dumps({"created_at": ts, "files": manifest_files}, indent=2))

        self._prune_old_backups()
        report = {
            "backup_path": str(archive_path),
            "archive_sha256": self.core.files.sha256(archive_path),
            "size_bytes": archive_path.stat().st_size,
            "file_count": len(manifest_files),
            "verified": zipfile.is_zipfile(archive_path),
            "created_at": ts,
        }
        self.core.logs.record_event("storage", "backup_created", "ok", report)
        return report

    def restore_backup_archive(self, archive_path: Path | str, destination_dir: Optional[Path | str] = None) -> Dict[str, Any]:
        arch = Path(archive_path)
        if not arch.is_file() or not zipfile.is_zipfile(arch):
            raise FileNotFoundError(f"Invalid or missing backup archive: {arch}")
        dest = Path(destination_dir) if destination_dir else self.core.config.path("workspace")
        dest.mkdir(parents=True, exist_ok=True)
        restored: List[str] = []
        with zipfile.ZipFile(arch, "r") as zf:
            for member in zf.namelist():
                if member == "manifest.json":
                    continue
                target = (dest / member).resolve()
                # Prevent Zip Slip traversal
                target.relative_to(dest.resolve())
                if member.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src_f, target.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    restored.append(str(target))
        return {"archive": str(arch), "destination": str(dest), "restored_files": len(restored)}

    def list_backups(self) -> List[Dict[str, Any]]:
        items = sorted(self.backups_dir.glob("red_ai_backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [
            {
                "name": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
                "modified_at": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
            for p in items
        ]

    def _prune_old_backups(self) -> None:
        keep = max(1, int(self.core.config.get("storage.max_backups_retained", 10)))
        items = sorted(self.backups_dir.glob("red_ai_backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in items[keep:]:
            try:
                stale.unlink()
            except OSError:
                pass
