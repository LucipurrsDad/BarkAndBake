# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run a native CLI inside a verified worker scope; sample the desktop's VRAM."""

from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import monotonic

from PIL import Image

from bark_and_bake.guarded_job import read_record
from bark_and_bake.reference import UPLOAD_LIMIT
from hy3dpaint.host_memory import MIB, ResourceLimit, required_worker_scope
from hy3dpaint.residency import write_json


def amd_counter():
    devices = {path.resolve() for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
               if path.with_name("vendor").read_text().strip() == "0x1002"}
    if len(devices) != 1:
        raise ResourceLimit("The experimental native adapter requires one visible AMD PCI VRAM counter.")
    return devices.pop()


def mesh_report(path, atlas):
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
        accessors = data["accessors"]
        triangle_indices = sum(accessors[p["indices"]]["count"] for p in primitives
                               if p.get("mode", 4) == 4)
        if not triangle_indices or triangle_indices % 3:
            raise ValueError("The native GLB has no valid triangle mesh.")
        if atlas:
            pbr = data["materials"][primitives[0]["material"]]["pbrMetallicRoughness"]
            for role in ("baseColorTexture", "metallicRoughnessTexture"):
                image = data["images"][data["textures"][pbr[role]["index"]]["source"]]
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
    return {"number_of_faces": triangle_indices // 3}


def execute(record, folder):
    scope, control, _, maximum, _ = required_worker_scope()
    if maximum < record["host_working_mib"] * MIB:
        raise ResourceLimit("The native profile needs at least 12 GiB of admitted worker RAM.")
    counter = amd_counter()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    reserve = max(2048, int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048"))) * MIB
    peak = int(counter.read_text())
    if total - peak < reserve + record["gpu_working_mib"] * MIB:
        raise ResourceLimit("Insufficient graphics-inclusive VRAM for the native profile and desktop reserve.")
    progress = folder / "progress.json"
    started = monotonic()
    write_json(progress, {"fraction": .09, "description": "Native ROCm inference · memory monitoring active"})
    (control / "active").touch()
    try:
        with subprocess.Popen(record["command"]) as child:
            try:
                while child.poll() is None:
                    peak = max(peak, int(counter.read_text()))
                    if total - peak < reserve:
                        raise ResourceLimit("Stopped native inference to protect the desktop VRAM reserve.")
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
            if child.returncode:
                # Keep the native CLI's diagnostic at the end of the guarded log.
                return child.returncode
        write_json(progress, {"fraction": .92, "description": "Validate native GLB and material maps"})
        report = mesh_report(folder / "asset.glb", record["atlas"])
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
