"""Tests for Stages 8, 9, 10: Blender Intelligence, Controller, Socket Bridge, and UE 5.8 Export."""
import json
from pathlib import Path
import socket
import threading

import pytest
import trimesh

from blender.validation.schema import validate_blender_operation
from core.exceptions import SecurityError, ValidationError


def test_blender_command_validation_and_safety(isolated_core, tmp_path: Path):
    # Valid operation passes
    ok = validate_blender_operation(
        {"action": "create_primitive", "params": {"primitive": "cube", "size": 2.0}},
        allowed_roots=[tmp_path],
    )
    assert ok["action"] == "create_primitive"

    # Arbitrary code/shell payload rejected
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "create_primitive", "params": {"code": "__import__('os').system('calc')"}})

    # Disallowed action rejected
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "run_arbitrary_python", "params": {}})

    # Destructive action blocked without confirmation
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "clear_scene", "params": {}}, confirm_destructive=False)

    # Destructive action allowed when confirmed
    confirmed = validate_blender_operation({"action": "clear_scene", "params": {}}, confirm_destructive=True)
    assert confirmed["destructive"] is True

    # Invalid primitive rejected
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_primitive", "params": {"primitive": "spaceship"}})

    # New allowlisted procedural prop validated
    prop_ok = validate_blender_operation(
        {"action": "build_procedural_prop", "params": {"prop_type": "barrel", "scale": 1.5}},
        allowed_roots=[tmp_path],
    )
    assert prop_ok["params"]["prop_type"] == "barrel"


def test_blender_intelligence_translations(isolated_core):
    for prompt, expected_action in [
        ("Create a cube.", "create_primitive"),
        ("Make a realistic wooden table.", "build_wooden_table"),
        ("Add a camera.", "setup_camera"),
        ("Create lighting.", "setup_lighting"),
        ("Apply a material.", "create_pbr_material"),
        ("Unwrap the UVs.", "unwrap_uvs"),
        ("Optimize this mesh.", "modify_geometry"),
        ("Prepare this asset for Unreal Engine.", "prepare_unreal_export"),
        ("Create a wooden barrel and scale by 2x", "build_procedural_prop"),
    ]:
        plan = isolated_core.blender_intelligence.translate(prompt)
        actions = [op["action"] for op in plan["operations"]]
        assert expected_action in actions, f"Expected {expected_action} in {actions} for '{prompt}'"


def test_blender_socket_controller_roundtrip(isolated_core):
    # Spin up an in-process mock Blender bridge TCP server on an ephemeral port
    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    stop_flag = threading.Event()

    def _serve():
        while not stop_flag.is_set():
            srv.settimeout(0.2)
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                raw = conn.recv(65536).decode("utf-8").strip()
                req = json.loads(raw)
                received.append(req)
                action = req["action"]
                if action == "ping":
                    resp = {"ok": True, "blender_version": "5.1.1"}
                elif action == "inspect_scene":
                    resp = {"ok": True, "objects": [{"name": "Wooden_Table", "type": "MESH"}]}
                else:
                    resp = {"ok": True, "action": action, "object_name": req.get("params", {}).get("name", "Wooden_Table")}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        ctrl = isolated_core.blender_controller
        ctrl.host = "127.0.0.1"
        ctrl.port = port
        ctrl.client.host = "127.0.0.1"
        ctrl.client.port = port

        plan = isolated_core.blender_intelligence.translate("Make a realistic wooden table")
        batch = ctrl.execute_batch(plan["operations"])
        assert batch["executed_live"] is True
        assert batch["operation_count"] == len(plan["operations"])

        scene = ctrl.inspect_scene()
        assert scene["ok"] is True
        assert scene["objects"][0]["name"] == "Wooden_Table"
        assert any(r["action"] == "build_wooden_table" for r in received)
    finally:
        stop_flag.set()
        t.join(timeout=2)
        srv.close()


def test_unreal_engine_5_8_export_preparation(isolated_core, tmp_path: Path):
    mesh = trimesh.creation.box(extents=(1.5, 2.0, 1.0))
    src = tmp_path / "armored_hull.glb"
    mesh.export(str(src))

    report = isolated_core.unreal_exporter.prepare_asset(mesh_path=src, asset_name="ArmoredHull")
    assert report["target_engine"] == "Unreal Engine 5.8"
    assert report["live_unreal_connection"] is False
    assert report["asset_name"] == "SM_ArmoredHull"
    assert Path(report["exports"]["glb"]).is_file()
    assert Path(report["exports"]["obj"]).is_file()
    assert Path(report["report_path"]).is_file()
    assert report["scale_recommendation"]["ue_import_uniform_scale"] == 100.0
