"""Blender 5.1 Safe Socket Bridge Server (runs inside Blender's Python 3.13+ runtime).

Launch headless or GUI inside Blender 5.1+:
    blender --background --python blender/communication/bridge_server.py
    blender --python blender/communication/bridge_server.py
"""
from __future__ import annotations

import hmac
import json
import math
import os
from pathlib import Path
import queue
import socket
import threading
import traceback
from typing import Any, Dict, List, Optional

ALLOWED_ACTIONS = {
    "ping",
    "inspect_scene",
    "create_primitive",
    "build_wooden_table",
    "build_procedural_prop",
    "import_asset",
    "transform_object",
    "modify_geometry",
    "create_pbr_material",
    "assign_material",
    "unwrap_uvs",
    "setup_camera",
    "setup_lighting",
    "organize_scene",
    "prepare_unreal_export",
    "export_asset",
    "delete_object",
    "clear_scene",
}


def _set_principled_input(bsdf, names: List[str], value: Any) -> bool:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def _resolve_object(bpy, name: Optional[str]):
    if name and name in bpy.data.objects:
        return bpy.data.objects[name]
    if bpy.context.active_object is not None:
        return bpy.context.active_object
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    return meshes[-1] if meshes else None


def _select_only(bpy, obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    if obj is not None:
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj


def execute_bpy_action(action: str, params: Dict[str, Any], confirmed: bool = False) -> Dict[str, Any]:
    import bpy
    import mathutils

    if action not in ALLOWED_ACTIONS:
        return {"ok": False, "error": f"Disallowed action: {action}"}

    for bad in ("code", "script", "python", "eval", "exec", "command", "shell"):
        if bad in params:
            return {"ok": False, "error": f"Forbidden parameter '{bad}'"}

    if action == "ping":
        return {
            "ok": True,
            "blender_version": ".".join(map(str, bpy.app.version)),
            "scene": bpy.context.scene.name,
            "object_count": len(bpy.data.objects),
        }

    if action == "inspect_scene":
        objects = []
        for obj in bpy.data.objects:
            info = {
                "name": obj.name,
                "type": obj.type,
                "location": [round(float(v), 4) for v in obj.location],
                "dimensions": [round(float(v), 4) for v in obj.dimensions],
            }
            if obj.type == "MESH" and obj.data:
                info["vertices"] = len(obj.data.vertices)
                info["polygons"] = len(obj.data.polygons)
                info["uv_layers"] = [uv.name for uv in obj.data.uv_layers]
                info["materials"] = [m.name for m in obj.data.materials if m]
            objects.append(info)
        return {
            "ok": True,
            "blender_version": ".".join(map(str, bpy.app.version)),
            "unit_scale": bpy.context.scene.unit_settings.scale_length,
            "render_engine": bpy.context.scene.render.engine,
            "objects": objects,
        }

    if action == "create_primitive":
        prim = str(params.get("primitive", "cube")).lower()
        size = float(params.get("size", 2.0))
        loc = tuple(float(v) for v in params.get("location", [0.0, 0.0, 0.0]))
        creators = {
            "cube": lambda: bpy.ops.mesh.primitive_cube_add(size=size, location=loc),
            "sphere": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=size * 0.5, location=loc),
            "cylinder": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=size * 0.5, depth=size, location=loc),
            "cone": lambda: bpy.ops.mesh.primitive_cone_add(radius1=size * 0.5, depth=size, location=loc),
            "plane": lambda: bpy.ops.mesh.primitive_plane_add(size=size, location=loc),
            "torus": lambda: bpy.ops.mesh.primitive_torus_add(major_radius=size * 0.5, minor_radius=size * 0.15, location=loc),
            "monkey": lambda: bpy.ops.mesh.primitive_monkey_add(size=size, location=loc),
        }
        if prim not in creators:
            return {"ok": False, "error": f"Unknown primitive: {prim}"}
        creators[prim]()
        obj = bpy.context.active_object
        if params.get("name"):
            obj.name = str(params["name"])
        return {"ok": True, "object_name": obj.name, "polygons": len(obj.data.polygons)}

    if action == "build_wooden_table":
        name = str(params.get("name", "Wooden_Table"))
        width = float(params.get("width_m", 1.8))
        depth = float(params.get("depth_m", 0.95))
        height = float(params.get("height_m", 0.76))
        top_t = 0.06
        leg_w = 0.07
        leg_h = max(0.2, height - top_t)

        created = []
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, height - top_t * 0.5))
        top = bpy.context.active_object
        top.scale = (width, depth, top_t)
        bpy.ops.object.transform_apply(scale=True)
        created.append(top)

        dx = width * 0.5 - leg_w * 1.1
        dy = depth * 0.5 - leg_w * 1.1
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * dx, sy * dy, leg_h * 0.5))
                leg = bpy.context.active_object
                leg.scale = (leg_w, leg_w, leg_h)
                bpy.ops.object.transform_apply(scale=True)
                created.append(leg)

        bpy.ops.object.select_all(action="DESELECT")
        for o in created:
            o.select_set(True)
        bpy.context.view_layer.objects.active = top
        bpy.ops.object.join()
        table = bpy.context.active_object
        table.name = name
        return {"ok": True, "object_name": table.name, "polygons": len(table.data.polygons)}

    if action == "build_procedural_prop":
        prop_type = str(params.get("prop_type", "crate")).lower()
        name = str(params.get("name", f"RED_AI_{prop_type.capitalize()}"))
        sc = float(params.get("scale", 1.0))
        created = []
        if prop_type == "barrel":
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.45 * sc, depth=1.1 * sc, location=(0.0, 0.0, 0.55 * sc))
            created.append(bpy.context.active_object)
            for zoff in (0.14, 0.55, 0.96):
                bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.475 * sc, depth=0.055 * sc, location=(0.0, 0.0, zoff * sc))
                created.append(bpy.context.active_object)
        elif prop_type == "pillar":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.2 * sc))
            base = bpy.context.active_object
            base.scale = (0.95 * sc, 0.95 * sc, 0.4 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(base)
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.34 * sc, depth=3.0 * sc, location=(0.0, 0.0, 1.9 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 3.55 * sc))
            cap = bpy.context.active_object
            cap.scale = (1.0 * sc, 1.0 * sc, 0.3 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(cap)
        elif prop_type == "pedestal":
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.65 * sc, depth=0.18 * sc, location=(0.0, 0.0, 0.09 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.42 * sc, depth=0.85 * sc, location=(0.0, 0.0, 0.60 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.58 * sc, depth=0.14 * sc, location=(0.0, 0.0, 1.09 * sc))
            created.append(bpy.context.active_object)
        elif prop_type == "archway":
            for sx in (-1.05 * sc, 1.05 * sc):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, 0.0, 1.35 * sc))
                post = bpy.context.active_object
                post.scale = (0.45 * sc, 0.55 * sc, 2.7 * sc)
                bpy.ops.object.transform_apply(scale=True)
                created.append(post)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 2.9 * sc))
            lintel = bpy.context.active_object
            lintel.scale = (2.8 * sc, 0.65 * sc, 0.42 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(lintel)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5 * sc))
            box = bpy.context.active_object
            box.scale = (1.0 * sc, 1.0 * sc, 1.0 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(box)
            for rim_z in (0.12 * sc, 0.88 * sc):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, rim_z))
                rim = bpy.context.active_object
                rim.scale = (1.06 * sc, 1.06 * sc, 0.10 * sc)
                bpy.ops.object.transform_apply(scale=True)
                created.append(rim)

        bpy.ops.object.select_all(action="DESELECT")
        for o in created:
            o.select_set(True)
        bpy.context.view_layer.objects.active = created[0]
        if len(created) > 1:
            bpy.ops.object.join()
        prop_obj = bpy.context.active_object
        prop_obj.name = name
        return {"ok": True, "object_name": prop_obj.name, "prop_type": prop_type, "polygons": len(prop_obj.data.polygons)}

    if action == "import_asset":
        filepath = Path(str(params["filepath"]))
        if not filepath.is_file():
            return {"ok": False, "error": f"Asset not found: {filepath}"}
        ext = filepath.suffix.lower()
        before = set(bpy.data.objects.keys())
        if ext in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(filepath))
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(filepath))
        elif ext == ".obj":
            if hasattr(bpy.ops.wm, "obj_import"):
                bpy.ops.wm.obj_import(filepath=str(filepath))
            else:
                bpy.ops.import_scene.obj(filepath=str(filepath))
        elif ext == ".stl":
            if hasattr(bpy.ops.wm, "stl_import"):
                bpy.ops.wm.stl_import(filepath=str(filepath))
            else:
                bpy.ops.import_mesh.stl(filepath=str(filepath))
        elif ext == ".ply":
            if hasattr(bpy.ops.wm, "ply_import"):
                bpy.ops.wm.ply_import(filepath=str(filepath))
            else:
                bpy.ops.import_mesh.ply(filepath=str(filepath))
        else:
            return {"ok": False, "error": f"Unsupported extension: {ext}"}
        added = [n for n in bpy.data.objects.keys() if n not in before]
        return {"ok": True, "imported_objects": added}

    if action == "transform_object":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "No target object found in scene."}
        if "location" in params:
            obj.location = tuple(float(v) for v in params["location"])
        if "rotation_deg" in params:
            obj.rotation_euler = tuple(math.radians(float(v)) for v in params["rotation_deg"])
        if "scale" in params:
            obj.scale = tuple(float(v) for v in params["scale"])
        return {"ok": True, "object_name": obj.name}

    if action == "modify_geometry":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh object found."}
        _select_only(bpy, obj)
        op = str(params.get("operation", "subdivide")).lower()
        if op == "shade_smooth":
            bpy.ops.object.shade_smooth()
        elif op == "subdivide":
            mod = obj.modifiers.new(name="RED_AI_Subsurf", type="SUBSURF")
            levels = max(1, min(4, int(params.get("levels", 2))))
            mod.levels = levels
            mod.render_levels = levels
            bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "bevel":
            mod = obj.modifiers.new(name="RED_AI_Bevel", type="BEVEL")
            mod.width = float(params.get("width", 0.02))
            mod.segments = max(1, min(8, int(params.get("segments", 3))))
            bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "decimate":
            mod = obj.modifiers.new(name="RED_AI_Decimate", type="DECIMATE")
            mod.ratio = max(0.05, min(1.0, float(params.get("ratio", 0.5))))
            bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "smooth":
            mod = obj.modifiers.new(name="RED_AI_Smooth", type="SMOOTH")
            mod.iterations = max(1, min(20, int(params.get("iterations", 4))))
            bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "solidify":
            mod = obj.modifiers.new(name="RED_AI_Solidify", type="SOLIDIFY")
            mod.thickness = float(params.get("thickness", 0.03))
            bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "remesh":
            mod = obj.modifiers.new(name="RED_AI_Remesh", type="REMESH")
            mod.mode = "VOXEL"
            mod.voxel_size = max(0.005, float(params.get("voxel_size", 0.03)))
            bpy.ops.object.modifier_apply(modifier=mod.name)
        return {"ok": True, "object_name": obj.name, "polygons": len(obj.data.polygons), "vertices": len(obj.data.vertices)}

    if action == "create_pbr_material":
        name = str(params.get("name", "RED_AI_Material"))
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nodes.clear()
            bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
            out = nodes.new(type="ShaderNodeOutputMaterial")
            mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        _set_principled_input(bsdf, ["Base Color"], tuple(float(v) for v in params.get("base_color", [0.8, 0.8, 0.8, 1.0])))
        _set_principled_input(bsdf, ["Roughness"], float(params.get("roughness", 0.5)))
        _set_principled_input(bsdf, ["Metallic"], float(params.get("metallic", 0.0)))
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], float(params.get("specular", 0.5)))
        return {"ok": True, "material_name": mat.name}

    if action == "assign_material":
        obj = _resolve_object(bpy, params.get("object_name"))
        mat_name = str(params.get("material_name", ""))
        mat = bpy.data.materials.get(mat_name)
        if obj is None or obj.type != "MESH" or mat is None:
            return {"ok": False, "error": f"Object ({obj}) or material ({mat_name}) not found."}
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat
        return {"ok": True, "object_name": obj.name, "material_name": mat.name}

    if action == "unwrap_uvs":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh object for UV unwrap."}
        _select_only(bpy, obj)
        mode = str(params.get("mode", "smart_project")).lower()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        try:
            if mode == "cube_project":
                bpy.ops.uv.cube_project()
            elif mode == "lightmap_pack":
                bpy.ops.uv.lightmap_pack()
            else:
                angle_rad = math.radians(float(params.get("angle_limit_deg", 66.0)))
                bpy.ops.uv.smart_project(angle_limit=angle_rad, island_margin=0.02)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"ok": True, "object_name": obj.name, "uv_layers": [uv.name for uv in obj.data.uv_layers]}

    if action == "setup_camera":
        loc = tuple(float(v) for v in params.get("location", [4.5, -4.5, 3.0]))
        target = mathutils.Vector(tuple(float(v) for v in params.get("look_at", [0.0, 0.0, 0.8])))
        bpy.ops.object.camera_add(location=loc)
        cam = bpy.context.active_object
        cam.name = str(params.get("name", "RED_AI_Camera"))
        cam.data.lens = float(params.get("lens_mm", 50.0))
        direction = target - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.camera = cam
        return {"ok": True, "camera_name": cam.name}

    if action == "setup_lighting":
        rig = str(params.get("rig", "studio_3point")).lower()
        energy = float(params.get("energy", 1000.0))
        lights_created = []
        if rig == "sun_sky":
            bpy.ops.object.light_add(type="SUN", location=(5.0, -5.0, 10.0))
            sun = bpy.context.active_object
            sun.data.energy = 4.0
            lights_created.append(sun.name)
        elif rig == "cyber_neon":
            for lname, loc, color in [
                ("RED_AI_Key_Red", (-3.5, -3.5, 3.5), (1.0, 0.12, 0.25)),
                ("RED_AI_Rim_Blue", (3.5, 3.0, 3.0), (0.05, 0.72, 1.0)),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy
                lt.data.color = color
                lt.data.size = 2.0
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        else:
            for lname, loc, mult in [
                ("Key_Light", (4.0, -4.0, 5.0), 1.0),
                ("Fill_Light", (-4.5, -2.5, 3.0), 0.45),
                ("Rim_Light", (0.0, 4.5, 4.0), 0.75),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy * mult
                lt.data.size = 2.5
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        return {"ok": True, "rig": rig, "lights": lights_created}

    if action == "organize_scene":
        col_name = str(params.get("collection", "RED_AI_Assets"))
        col = bpy.data.collections.get(col_name) or bpy.data.collections.new(col_name)
        if col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(col)
        return {"ok": True, "collection": col.name}

    if action == "prepare_unreal_export":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh to prepare for Unreal Engine 5.8."}
        _select_only(bpy, obj)
        if params.get("asset_name"):
            obj.name = str(params["asset_name"])
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        if len(obj.data.uv_layers) == 0:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"ok": True, "object_name": obj.name, "uv_layers": [u.name for u in obj.data.uv_layers]}

    if action == "export_asset":
        filepath = Path(str(params["filepath"]))
        filepath.parent.mkdir(parents=True, exist_ok=True)
        fmt = str(params.get("format", filepath.suffix.lstrip("."))).lower()
        if fmt == "fbx":
            bpy.ops.export_scene.fbx(
                filepath=str(filepath),
                use_selection=False,
                apply_scale_options="FBX_SCALE_ALL",
                apply_unit_scale=True,
                axis_forward="-Z",
                axis_up="Y",
                mesh_smooth_type="FACE",
                add_leaf_bones=False,
            )
        elif fmt in {"glb", "gltf"}:
            bpy.ops.export_scene.gltf(filepath=str(filepath), export_format="GLB" if fmt == "glb" else "GLTF_SEPARATE")
        elif fmt == "obj":
            if hasattr(bpy.ops.wm, "obj_export"):
                bpy.ops.wm.obj_export(filepath=str(filepath))
            else:
                bpy.ops.export_scene.obj(filepath=str(filepath))
        elif fmt == "stl":
            if hasattr(bpy.ops.wm, "stl_export"):
                bpy.ops.wm.stl_export(filepath=str(filepath))
            else:
                bpy.ops.export_mesh.stl(filepath=str(filepath))
        else:
            return {"ok": False, "error": f"Unsupported export format: {fmt}"}
        return {"ok": True, "filepath": str(filepath), "size_bytes": filepath.stat().st_size if filepath.exists() else 0}

    if action == "delete_object":
        if not confirmed:
            return {"ok": False, "error": "Destructive action delete_object requires confirmation."}
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "Object not found."}
        name = obj.name
        bpy.data.objects.remove(obj, do_unlink=True)
        return {"ok": True, "deleted": name}

    if action == "clear_scene":
        if not confirmed:
            return {"ok": False, "error": "Destructive action clear_scene requires confirmation."}
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        return {"ok": True, "cleared": True}

    return {"ok": False, "error": f"Unhandled action: {action}"}


def start_bridge_server(host: str = "127.0.0.1", port: int = 9876, token: Optional[str] = None) -> None:
    import bpy

    task_queue: queue.Queue = queue.Queue()
    auth_token = token or os.environ.get("RED_AI_BLENDER_TOKEN", "")

    def _process_main_thread_queue():
        while not task_queue.empty():
            payload, done_event, box = task_queue.get_nowait()
            try:
                box["response"] = execute_bpy_action(
                    action=str(payload.get("action", "")),
                    params=dict(payload.get("params") or {}),
                    confirmed=bool(payload.get("confirmed", False)),
                )
            except Exception as exc:
                box["response"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            finally:
                done_event.set()
        return 0.05

    bpy.app.timers.register(_process_main_thread_queue, persistent=True)

    def _handle_client(conn: socket.socket):
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                return
            try:
                req = json.loads(data.decode("utf-8").strip())
            except Exception as exc:
                conn.sendall((json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}) + "\n").encode("utf-8"))
                return

            if auth_token:
                supplied = str(req.get("token", ""))
                if not hmac.compare_digest(auth_token, supplied):
                    conn.sendall((json.dumps({"ok": False, "error": "Unauthorized token"}) + "\n").encode("utf-8"))
                    return

            done = threading.Event()
            box: Dict[str, Any] = {}
            task_queue.put((req, done, box))
            done.wait(timeout=120.0)
            resp = box.get("response", {"ok": False, "error": "Blender main-thread execution timed out."})
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def _serve():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, int(port)))
        srv.listen(8)
        print(f"[RED AI Blender Bridge] Listening on {host}:{port} (Blender {'.'.join(map(str, bpy.app.version))})")
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()

    threading.Thread(target=_serve, daemon=True).start()
    return _process_main_thread_queue


if __name__ == "__main__":
    h = os.environ.get("RED_AI_BLENDER_HOST", "127.0.0.1")
    p = int(os.environ.get("RED_AI_BLENDER_PORT", "9876"))
    pump_queue = start_bridge_server(host=h, port=p)
    # If launched in --background mode, actively pump main-thread queue because GUI timers do not run
    import bpy

    if bpy.app.background:
        import time

        while True:
            pump_queue()
            time.sleep(0.05)
