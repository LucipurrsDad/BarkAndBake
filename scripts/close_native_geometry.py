# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Make a separate closed GLB with Blender's CPU voxel remesher."""

from math import isfinite
from pathlib import Path
import sys

import bmesh
import bpy


def close_geometry(source: Path, destination: Path, grid: int) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(objects) != 1:
        raise ValueError("Expected one mesh in the native GLB.")
    obj = objects[0]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    before = tuple(tuple(corner) for corner in obj.bound_box)
    span = max(obj.dimensions)
    if not isfinite(span) or span <= 0:
        raise ValueError("The original mesh has invalid bounds.")
    obj.data.materials.clear()
    obj.data.remesh_voxel_size = span / grid
    obj.data.use_remesh_preserve_volume = True
    if "FINISHED" not in bpy.ops.object.voxel_remesh():
        raise ValueError("Blender could not remesh the geometry.")
    bpy.context.view_layer.update()
    if any(abs(a - b) > span * .02 for old, new in zip(before, obj.bound_box) for a, b in zip(old, new)):
        raise ValueError("Voxel remesh changed the outer bounds by more than 2% of the mesh span.")

    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        volume = mesh.calc_volume(signed=True)
        if (not mesh.faces or not isfinite(volume) or volume <= 0
                or any(not vertex.is_manifold for vertex in mesh.verts)
                or any(not edge.is_manifold or not edge.is_contiguous for edge in mesh.edges)):
            raise ValueError("The remesh did not pass Blender's closed-surface check.")
    finally:
        mesh.free()
    if "FINISHED" not in bpy.ops.export_scene.gltf(
        filepath=str(destination), use_selection=True, export_materials="NONE",
    ):
        raise ValueError("Blender did not export the closed geometry.")


if __name__ == "__main__":
    source, destination, grid = sys.argv[sys.argv.index("--") + 1:]
    close_geometry(Path(source), Path(destination), int(grid))
