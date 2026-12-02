# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Bark & Bake adapter for a separately installed ROCm trellis.cpp CLI."""

from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import shutil
import sys

from bark_and_bake.guarded_job import GuardedJobs, supervised
from bark_and_bake.models import BackendError, Capabilities, GenerationRequest, Operation, Result
from bark_and_bake.reference import check_image
from hy3dpaint.residency import write_json


@dataclass(frozen=True)
class NativeProfile:
    name: str
    family: str
    resolution: int
    atlas: int
    shape_vram_mib: int
    texture_vram_mib: int
    required: tuple[str, ...]
    paint: str


TRELLIS_BACKEND = "native:trellis2"
PROFILES = {
    "native:pixal3d": NativeProfile(
        "Pixal3D · ROCm (experimental)", "pixal3d", 1024, 4096, 8192, 9216,
        ("pixal3d_naf.gguf", "pixal3d_ss_flow.gguf", "pixal3d_shape_flow_512.gguf",
         "pixal3d_shape_flow_1024.gguf"), "pixal3d_tex_flow_1024.gguf"),
    TRELLIS_BACKEND: NativeProfile(
        "TRELLIS.2 · ROCm (experimental)", "trellis", 1024, 4096, 8192, 9216,
        ("ss_flow.gguf", "shape_flow_512.gguf", "shape_flow_1024.gguf"), "tex_flow_1024.gguf"),
}
SHARED = ("dinov3.gguf", "ss_dec.gguf", "shape_dec.gguf")
STEPS = 12
TRELLIS_STEP_CHOICES = (STEPS, 16, 20, 24, 28)
MAX_TOKENS = 12288


def is_gguf(path: Path) -> bool:
    try:
        with path.open("rb") as weights:
            return weights.read(4) == b"GGUF"
    except OSError:
        return False


class NativeWorker:
    name = "trellis.cpp · ROCm"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))

    def __init__(self, executable: Path, models: Path, jobs: GuardedJobs):
        self.executable = executable
        self.models = models
        self.jobs = jobs

    def _check_installation(self, profile, textured):
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise BackendError("The separately installed ROCm trellis-cli executable is missing.")
        required = SHARED + profile.required + ((profile.paint, "tex_dec.gguf") if textured else ())
        for name in required:
            if not is_gguf(self.models / name):
                raise BackendError(f"Missing or invalid {name}. See the native model library setup.")

    def _command(self, profile, seed, folder, textured, background, *, steps=STEPS):
        args = [str(self.executable), str(folder / "reference.png"), str(folder / "asset.glb"),
                "--models", str(self.models), "--model", profile.family, "--backend", "ROCm",
                "--gpu", "0", "--require-gpu", "--sched", "off", "--threads", "4",
                "--seed", str(seed), "--steps", str(steps), "--res", str(profile.resolution),
                "--max-tokens", str(MAX_TOKENS),
                "--bg-removal", "birefnet" if background == "birefnet" else "threshold"]
        if textured:
            args += ["--tex-res", str(profile.resolution), "--atlas", str(profile.atlas), "--webp", "off"]
        else:
            args.append("--no-texture")
        return args

    def run(self, request: GenerationRequest, cancelled, progress):
        profile = PROFILES.get(request.backend)
        if profile is None or request.local_model:
            raise BackendError("Select a configured native model.")
        self.capabilities.require(request)
        request.validate()
        if request.image is None:
            raise BackendError("Upload a reference image for this native model.")
        textured = request.operation == Operation.TEXTURED
        steps = STEPS
        if request.backend == TRELLIS_BACKEND and textured and request.native_steps is not None:
            if request.native_steps not in TRELLIS_STEP_CHOICES:
                choices = ", ".join(map(str, TRELLIS_STEP_CHOICES))
                raise BackendError(f"Choose one of these TRELLIS.2 sampling step counts: {choices}.")
            steps = int(request.native_steps)
        check_image(request.image)
        image = request.image.convert("RGBA")
        low, high = image.getchannel("A").getextrema()
        if high == 0:
            image = image.convert("RGB")  # Let the engine retry from the underlying colors.
        if low < 250 and high > 0:  # The pinned CLI checks for alpha below 250.
            background = "input-alpha"
        else:
            background = "birefnet" if is_gguf(self.models / "birefnet.gguf") else "threshold"
        self._check_installation(profile, textured)
        seed = secrets.randbelow(10_000_001) if request.shape.randomize else int(request.shape.seed)

        def prepare(folder):
            image.save(folder / "reference.png", format="PNG")
            record = folder / "native.json"
            write_json(record, {
                "command": self._command(profile, seed, folder, textured, background, steps=steps),
                "gpu_working_mib": profile.texture_vram_mib if textured else profile.shape_vram_mib,
                "host_working_mib": 12 * 1024,
                "atlas": profile.atlas if textured else None,
                "close_geometry": profile.family == "trellis",
            })
            runner = [sys.executable, "-u", "-m", "bark_and_bake.native_runner", str(record)]
            return supervised(f"Bark & Bake · {profile.name}", folder, runner), dict(os.environ)

        def finish(folder, result):
            report = {
                "asset_name": request.name.strip() or profile.name,
                "seed": seed,
                "model": profile.name,
                "params": {"geometry_resolution": profile.resolution, "steps": steps, "max_tokens": MAX_TOKENS,
                           "texture_field_resolution": profile.resolution if textured else None,
                           "atlas_size": profile.atlas if textured else None, "background_removal": background},
                **result[0],
            }
            root = self.jobs.storage.root
            staging = root / f".native-{folder.name}"
            destination = root / folder.name
            write_json(folder / "outputs.json", [str(staging)])
            staging.mkdir(mode=0o700)
            geometry = report.get("geometry_finish", {})
            closed = geometry.get("status") == "closed"
            if textured:
                shutil.copyfile(folder / "asset.glb", staging / "textured_mesh.glb")
            if closed or not textured:
                source = "closed.glb" if closed else "asset.glb"
                shutil.copyfile(folder / source, staging / "white_mesh.glb")
            if closed and not textured:
                report["native_mesh_topology"] = report["mesh_topology"]
                report["native_number_of_faces"] = report["number_of_faces"]
                report["mesh_topology"] = geometry["mesh_topology"]
                report["number_of_faces"] = geometry["number_of_faces"]
            shutil.copyfile(folder / "reference.png", staging / "reference.png")
            write_json(staging / "generation_report.json", report)
            staging.rename(destination)
            raw = self.jobs.storage.owned_file(destination / "white_mesh.glb") if closed or not textured else None
            original = self.jobs.storage.owned_file(destination / "textured_mesh.glb") if textured else None
            return Result(raw=raw, preview=original or raw, original=original, report=report, seed=seed)

        return self.jobs.run(cancelled, progress, prepare, finish)
