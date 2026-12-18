"""Tests for Stages 11 & 12: Model Library, File Management, Checkpoints, Backup, and Recovery."""
from pathlib import Path
import zipfile

import trimesh


def test_model_library_crud_search_and_export_history(isolated_core, tmp_path: Path):
    isolated_core.library.create_project("sci_fi_vehicles")
    mesh_file = tmp_path / "rover.glb"
    trimesh.creation.box().export(str(mesh_file))

    rec = isolated_core.library.register_asset(
        name="Mars_Rover",
        source_type="text_to_3d",
        mesh_path=mesh_file,
        project="sci_fi_vehicles",
        prompt="futuristic exploration rover",
        tags=["vehicle", "sci-fi"],
    )
    assert Path(rec["mesh_path"]).is_file()
    assert rec["metadata"]["sha256"]

    found = isolated_core.library.list_assets(query="rover")
    assert len(found) == 1
    assert found[0]["asset_id"] == rec["asset_id"]

    exp = isolated_core.library.record_export(rec["asset_id"], target="unreal_5.8", fmt="glb", export_path=rec["mesh_path"])
    assert exp["export_id"].startswith("exp_")

    fetched = isolated_core.library.get_asset(rec["asset_id"])
    assert len(fetched["export_history"]) == 1

    assert isolated_core.library.delete_asset(rec["asset_id"]) is True
    assert isolated_core.library.get_asset(rec["asset_id"]) is None


def test_checkpoints_backup_and_recovery_restore(isolated_core, tmp_path: Path):
    mesh_file = tmp_path / "bunker.glb"
    trimesh.creation.box().export(str(mesh_file))
    isolated_core.library.register_asset(name="Bunker", source_type="test", mesh_path=mesh_file)
    cp = isolated_core.storage.save_checkpoint("session_01", {"stage": "geometry", "active": "Bunker"})
    assert cp.is_file()

    backup = isolated_core.storage.create_backup_archive(include_outputs=True)
    assert backup["verified"] is True
    assert backup["file_count"] >= 2
    assert zipfile.is_zipfile(backup["backup_path"])

    recovery = isolated_core.storage.latest_session_recovery()
    assert recovery["checkpoint_count"] >= 1
    assert recovery["latest_checkpoint"]["state"]["active"] == "Bunker"

    restore_dir = tmp_path / "restored_workspace"
    restored = isolated_core.storage.restore_backup_archive(backup["backup_path"], destination_dir=restore_dir)
    assert restored["restored_files"] >= 2
    assert (restore_dir / "config" / "active_config.yaml").is_file()
