"""Tests for Stage 2: AI Understanding Engine."""
from pathlib import Path


def test_understanding_prompt_examples(isolated_core):
    p1 = isolated_core.understanding.analyze("Create a futuristic military vehicle.")
    assert p1["task_type"] == "text_to_3d"
    assert p1["parameters"]["archetype"] == "vehicle"
    assert "futuristic" in p1["parameters"]["styles"]

    p2 = isolated_core.understanding.analyze("Generate a realistic abandoned building.")
    assert p2["task_type"] == "text_to_3d"
    assert p2["parameters"]["archetype"] == "building"
    assert p2["parameters"]["material_preset"] == "weathered_concrete"

    # Simulate an active mesh in context
    mesh_file = isolated_core.config.path("output_dir") / "sample.glb"
    mesh_file.write_bytes(b"glTF")
    isolated_core.understanding.context.active_mesh_path = str(mesh_file)

    p3 = isolated_core.understanding.analyze("Make this object more detailed.")
    assert p3["task_type"] == "geometry_process"
    assert p3["resolved_inputs"]["mesh_path"] == str(mesh_file)

    p4 = isolated_core.understanding.analyze("Add materials to this model.")
    assert p4["task_type"] == "material_texture"
    assert p4["resolved_inputs"]["mesh_path"] == str(mesh_file)

    p5 = isolated_core.understanding.analyze("Open Blender and modify this object.")
    assert p5["task_type"] == "blender_operation"


def test_dimension_extraction(isolated_core):
    plan = isolated_core.understanding.analyze("Create a wooden table 2m x 100cm x 75cm")
    dims = plan["parameters"]["dimensions"]
    assert dims == {"width_m": 2.0, "depth_m": 1.0, "height_m": 0.75}
