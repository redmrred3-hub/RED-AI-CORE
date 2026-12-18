"""Pytest configuration and isolated workspace fixtures for RED AI CORE."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import RedAICore


@pytest.fixture
def isolated_core(tmp_path: Path) -> RedAICore:
    """Provide a clean RedAICore instance rooted in a temporary directory."""
    core = RedAICore(
        overrides={
            "app": {"environment": "local", "log_level": "DEBUG"},
            "paths": {
                "workspace": str(tmp_path),
                "assets_dir": str(tmp_path / "assets"),
                "model_library_dir": str(tmp_path / "model_library"),
                "exports_dir": str(tmp_path / "exports"),
                "storage_dir": str(tmp_path / "storage"),
                "logs_dir": str(tmp_path / "logs"),
                "backups_dir": str(tmp_path / "backups"),
            },
            "datasets": {
                "hunyuan3d_2_1_root": str(tmp_path / "fake_dataset" / "Hunyuan3D-2.1"),
                "hunyuan3d_repo_subpath": str(tmp_path / "third_party" / "Hunyuan3D-2.1"),
            },
        }
    )
    yield core
    core.shutdown()
