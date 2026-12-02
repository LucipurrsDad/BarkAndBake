# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run a native CLI inside a verified worker scope; sample the desktop's VRAM."""

from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from time import monotonic

import numpy as np
from PIL import Image

from bark_and_bake.guarded_job import read_record
from bark_and_bake.native_progress import NativeProgress
from bark_and_bake.reference import UPLOAD_LIMIT
from hy3dpaint.host_memory import MIB, ResourceLimit, required_worker_scope
from hy3dpaint.residency import write_json


RECOVERY_STATS = re.compile(r"  surface recovery: direct=(\d+) recovered=(\d+) weak=(\d+) unresolved=(\d+)")
NORMAL_STATS = re.compile(r"  normal bake: (\d+) texels \((\d+) no facing shell hit within radius -> flat, "
                          r"(\d+) hemisphere flips\) in [\d.]+s")


def surface_detail_report(log_path, normal_map):
    result = {"status": "unreported", "normal_map": normal_map}
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            line = line.rstrip("\n")
            if match := RECOVERY_STATS.fullmatch(line):
                direct, recovered, weak, unresolved = map(int, match.groups())
                result.update(status="baked", texels={
                    "direct": direct, "recovered": recovered, "weak": weak, "unresolved_before_inpaint": unresolved,
                })
            elif line == "  surface recovery: fallback":
                # Counts may describe a rejected xatlas bake rather than the exported fallback.
                result = {"status": "fallback", "normal_map": normal_map}
            elif normal_map and (match := NORMAL_STATS.fullmatch(line)):
                sampled, missed, flipped = map(int, match.groups())
                result["normal_projection"] = {"sampled": sampled, "flat_fallback": missed,
                                               "hemisphere_flips": flipped}
    return result


def amd_counter():
    devices = {path.resolve() for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
               if path.with_name("vendor").read_text().strip() == "0x1002"}
    if len(devices) != 1:
        raise ResourceLimit("The experimental native adapter requires one visible AMD PCI VRAM counter.")
    return devices.pop()


def vram_users(pci_device, proc_root=Path("/proc")):
    """Estimate VRAM held by this user's visible AMD DRM clients."""
    usage = Counter()
    clients = set()
    try:
        processes = list(proc_root.iterdir())
    except OSError:
        return usage
    for process in processes:
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            name = re.sub(r"[^a-zA-Z0-9_.+ -]", "?", (process / "comm").read_text(errors="replace").strip())
            descriptors = list((process / "fdinfo").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                fields = {key: value.strip() for key, _, value in
                          (line.partition(":") for line in descriptor.read_text(errors="replace").splitlines())}
                client = fields.get("drm-client-id")
                if (fields.get("drm-driver") != "amdgpu" or fields.get("drm-pdev") != pci_device
                        or client is None or client in clients):
                    continue
                memory = fields.get("drm-resident-vram", fields.get("drm-memory-vram", "0 KiB"))
                amount, unit = memory.split()
                kib = int(amount)
                if unit != "KiB" or kib <= 0:
                    continue
            except (OSError, ValueError):
                continue
            clients.add(client)
            usage[name or "Unknown app"] += kib * 1024
    return usage


def vram_admission_error(counter, total, free, working, reserve):
    required = working + reserve
    budget = (f"Needs {required // MIB:,} MiB free "
              f"({working // MIB:,} MiB worker + {reserve // MIB:,} MiB desktop reserve).")
    if total < required:
        return f"This preset exceeds GPU memory capacity ({total // MIB:,} MiB total). {budget}"
    apps = vram_users(counter.parent.name).most_common(4)
    shortfall = (required - free + MIB - 1) // MIB
    detail = (f"Not enough GPU memory (VRAM): {free // MIB:,} MiB free of {total // MIB:,} MiB. "
              f"{budget} Free at least {shortfall:,} MiB by closing unneeded apps or GPU previews, then retry.")
    if apps:
        largest = ", ".join(f"{app} (~{memory // MIB:,} MiB)" for app, memory in apps)
        detail += f" Largest visible GPU users: {largest}."
    return detail


def read_accessor(stream, data, bin_start, bin_size, index, kind, components):
    accessor = data["accessors"][index]
    view = data["bufferViews"][accessor["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4"} if kind == "SCALAR" else {5126: "<f4"}
    element = np.dtype(dtype[accessor["componentType"]])
    row = components * element.itemsize
    length = accessor["count"] * row
    view_offset = view.get("byteOffset", 0)
    offset = accessor.get("byteOffset", 0)
    if (accessor["type"] != kind or "sparse" in accessor or view.get("buffer", 0) != 0
            or view.get("byteStride", row) != row or length <= 0 or offset < 0 or view_offset < 0
            or offset + length > view["byteLength"] or view_offset + view["byteLength"] > bin_size):
        raise ValueError("The native GLB has an invalid geometry buffer.")
    stream.seek(bin_start + view_offset + offset)
    return np.frombuffer(stream.read(length), dtype=element)


def topology_report(vertices, faces):
    # Weld exact positions in the audit only, so UV charts and split normals
    # do not make a closed exported surface look open.
    _, vertices_by_position = np.unique(vertices, axis=0, return_inverse=True)
    faces = vertices_by_position.reshape(-1)[faces].astype(np.uint64)
    ordered_faces = np.sort(faces, axis=1)
    collapsed = np.any(ordered_faces[:, 1:] == ordered_faces[:, :-1], axis=1)
    unique_faces = np.unique(ordered_faces[~collapsed], axis=0)
    duplicates = len(faces) - int(collapsed.sum()) - len(unique_faces)
    faces = faces[~collapsed]
    boundary = nonmanifold = winding = 0
    if len(faces):
        start = faces.ravel()
        end = np.roll(faces, -1, axis=1).ravel()
        edges = (np.minimum(start, end) << 32) | np.maximum(start, end)
        order = np.argsort(edges)
        sorted_edges = edges[order]
        groups = np.r_[0, np.flatnonzero(sorted_edges[1:] != sorted_edges[:-1]) + 1]
        count = np.diff(groups, append=len(edges))
        forward = np.add.reduceat((start < end)[order], groups)
        boundary = int(np.count_nonzero(count == 1))
        nonmanifold = int(np.count_nonzero(count > 2))
        winding = int(np.count_nonzero((count == 2) & (forward != 1)))
    return {
        "edge_watertight": bool(len(faces) and not (boundary or nonmanifold or duplicates or collapsed.any())),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "winding_conflicts": winding,
        "collapsed_triangles": int(collapsed.sum()),
        "duplicate_triangles": duplicates,
    }


def mesh_report(path, atlas):
    reports = {}
    with path.open("rb") as stream:
        magic, version, size = struct.unpack("<4sII", stream.read(12))
        length, kind = struct.unpack("<I4s", stream.read(8))
        if (magic != b"glTF" or version != 2 or size != path.stat().st_size or size > UPLOAD_LIMIT
                or kind != b"JSON" or not 0 < length <= 16 * MIB):
            raise ValueError("The native engine returned an invalid or oversized GLB.")
        data = json.loads(stream.read(length))
        bin_size, bin_kind = struct.unpack("<I4s", stream.read(8))
        bin_start = stream.tell()
        if bin_kind != b"BIN\x00" or not bin_size or bin_start + bin_size != size:
            raise ValueError("The native GLB needs an embedded binary buffer.")
        buffers = data["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0] or not 0 <= bin_size - buffers[0]["byteLength"] <= 3:
            raise ValueError("The native GLB must be self-contained.")
        primitives = [p for mesh in data["meshes"] for p in mesh["primitives"]]
        positions, triangles = [], []
        vertex_offset = 0
        for primitive in primitives:
            if primitive.get("mode", 4) != 4:
                continue
            vertices = read_accessor(stream, data, bin_start, bin_size,
                                     primitive["attributes"]["POSITION"], "VEC3", 3).reshape(-1, 3)
            indices = read_accessor(stream, data, bin_start, bin_size, primitive["indices"], "SCALAR", 1)
            if indices.size % 3 or indices.max() >= len(vertices) or not np.isfinite(vertices).all():
                raise ValueError("The native GLB has invalid triangle geometry.")
            positions.append(vertices)
            triangles.append(indices.astype(np.int64).reshape(-1, 3) + vertex_offset)
            vertex_offset += len(vertices)
        if not triangles:
            raise ValueError("The native GLB has no valid triangle mesh.")
        if atlas:
            primitive = primitives[0]
            material = data["materials"][primitive["material"]]
            pbr = material["pbrMetallicRoughness"]
            maps = [pbr[role] for role in ("baseColorTexture", "metallicRoughnessTexture")]
            normal = material.get("normalTexture")
            if normal is not None:
                tangents = read_accessor(stream, data, bin_start, bin_size,
                                         primitive["attributes"]["TANGENT"], "VEC4", 4).reshape(-1, 4)
                if len(tangents) != len(positions[0]) or not np.isfinite(tangents).all():
                    raise ValueError("The native normal map needs one finite tangent per vertex.")
                maps.append(normal)
                reports["normal_map_size"] = atlas
            for texture in maps:
                image = data["images"][data["textures"][texture["index"]]["source"]]
                view = data["bufferViews"][image["bufferView"]]
                offset, length = view.get("byteOffset", 0), view["byteLength"]
                if (image["mimeType"] != "image/png" or view.get("buffer", 0) != 0
                        or offset < 0 or length < 24 or offset + length > bin_size):
                    raise ValueError("Native PBR maps must be embedded PNGs.")
                stream.seek(bin_start + offset)
                with Image.open(BytesIO(stream.read(length))) as map_image:
                    if map_image.format != "PNG" or map_image.size != (atlas, atlas):
                        raise ValueError("A native PBR map did not match the requested atlas size.")
                    map_image.verify()
    faces = np.concatenate(triangles)
    return {"number_of_faces": len(faces), "mesh_topology": topology_report(np.concatenate(positions), faces),
            **reports}


def closed_geometry(folder):
    """Validate the Blender companion independently of the native appearance GLB."""
    blender = shutil.which("blender")
    grid = 256
    outcome = {"method": "blender-voxel-remesh", "grid": grid}
    if blender is None:
        return {**outcome, "status": "skipped", "reason": "Blender was not found on PATH."}
    output = folder / "closed.glb"
    script = Path(__file__).resolve().parents[1] / "scripts" / "close_native_geometry.py"
    started = monotonic()
    try:
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--threads", "4",
                        "--python-exit-code", "1", "--python", str(script), "--",
                        str(folder / "asset.glb"), str(output), str(grid)],
                       stdin=subprocess.DEVNULL, check=True, timeout=45)
        report = mesh_report(output, None)
        topology = report["mesh_topology"]
        if not topology["edge_watertight"] or topology["winding_conflicts"]:
            raise ValueError("The exported GLB did not pass the closed-edge and winding checks.")
    except subprocess.TimeoutExpired:
        return {**outcome, "status": "rejected", "reason": "The Blender finishing pass timed out."}
    except subprocess.CalledProcessError:
        return {**outcome, "status": "rejected", "reason": "Blender could not produce a checked closed mesh."}
    except (OSError, ValueError, struct.error, KeyError, IndexError, TypeError) as error:
        return {**outcome, "status": "rejected", "reason": str(error)[:240]}
    return {**outcome, **report, "status": "closed", "time_seconds": monotonic() - started}


def execute(record, folder):
    scope, control, _, maximum, _ = required_worker_scope()
    host_working = record["host_working_mib"]
    if maximum < host_working * MIB:
        raise ResourceLimit(f"Not enough admitted system RAM: {maximum // MIB:,} MiB for the worker; "
                            f"this preset needs {host_working:,} MiB.")
    counter = amd_counter()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    reserve = max(2048, int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048"))) * MIB
    peak = int(counter.read_text())
    free = max(0, total - peak)
    working = record["gpu_working_mib"] * MIB
    if free < reserve + working:
        raise ResourceLimit(vram_admission_error(counter, total, free, working, reserve))
    progress = folder / "progress.json"

    def update(fraction, description):
        write_json(progress, {"fraction": fraction, "description": description})

    tracker = NativeProgress(bool(record["atlas"]), update)
    log_path = folder / "native.log"

    def forward_log(stream):
        block = stream.read(64 * 1024)
        if block:
            sys.stdout.buffer.write(block)
            sys.stdout.flush()
            tracker.feed(block)

    started = monotonic()
    update(.04, "Starting the native ROCm worker")
    (control / "active").touch()
    try:
        with (log_path.open("wb") as output, log_path.open("rb") as stream,
              subprocess.Popen(record["command"], stdout=output, stderr=subprocess.STDOUT) as child):
            try:
                while child.poll() is None:
                    peak = max(peak, int(counter.read_text()))
                    if total - peak < reserve:
                        raise ResourceLimit("Stopped native inference to protect the desktop VRAM reserve.")
                    forward_log(stream)
                    try:
                        child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                forward_log(stream)
            if child.returncode:
                # Keep the native CLI's diagnostic at the end of the guarded log.
                stream.seek(max(stream.tell(), log_path.stat().st_size - 8 * 1024))
                forward_log(stream)
                return child.returncode
        update(.92, "Check native mesh topology and material maps")
        report = mesh_report(folder / "asset.glb", record["atlas"])
        if record.get("surface_detail"):
            report["surface_detail"] = surface_detail_report(log_path, report.get("normal_map_size"))
        if record.get("close_geometry"):
            update(.95, "Close and verify separate TRELLIS.2 geometry")
            report["geometry_finish"] = closed_geometry(folder)
        report.update(time_seconds=monotonic() - started, peak_sampled_pci_vram_mib=peak // MIB,
                      worker_ram_peak_mib=int((scope / "memory.peak").read_text()) // MIB)
        write_json(folder / "response.json", {"result": [report]})
        return 0
    finally:
        (control / "active").unlink(missing_ok=True)


def main():
    request = Path(sys.argv[1])
    try:
        return execute(read_record(request, 32 * 1024), request.parent)
    except (OSError, ResourceLimit, ValueError, struct.error, KeyError, IndexError, TypeError) as error:
        write_json(request.parent / "response.json", {"error": str(error)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
