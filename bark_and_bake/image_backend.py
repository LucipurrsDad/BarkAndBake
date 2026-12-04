# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""The local image adapter, with no inference dependencies in the frontend."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

from PIL import Image, ImageOps

from bark_and_bake.guarded_job import GuardedJobs, read_record, supervised
from bark_and_bake.image_models import ImageModelLibrary, validate_settings
from bark_and_bake.models import BackendError
from bark_and_bake.reference import check_image
from hy3dpaint.residency import write_json


@dataclass(frozen=True)
class Reference:
    png: bytes
    metadata: dict

    def image(self):
        from io import BytesIO
        with Image.open(BytesIO(self.png)) as image:
            return image.copy()


def normalize(image):
    check_image(image)
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Choose a single still image.")
    image = ImageOps.exif_transpose(image)
    return image.convert("RGBA" if image.has_transparency_data else "RGB")


class ImageWorker:
    def __init__(self, library: ImageModelLibrary, runtime: Path, jobs: GuardedJobs):
        self.library = library
        self.runtime = runtime
        self.jobs = jobs

    def run(self, key, values, source, cancelled, progress):
        try:
            model = self.library.model(key)
            source = normalize(source) if source is not None else None
            settings = validate_settings(model.profile, values, has_image=source is not None)
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
            raise BackendError(str(error)) from error

        def prepare(folder):
            if source is not None:
                source.save(folder / "source.png")
            write_json(folder / "request.json", {
                "library": str(self.library.root), "model": key, "settings": settings,
            })
            command = supervised(f"Bark & Bake image · {model.profile.name}", folder, [
                str(self.runtime), "-u", "-m", "bark_and_bake.image_runner", str(folder),
            ], no_swap=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
            return command, env

        def finish(folder, result):
            png = folder / "reference.png"
            with Image.open(png) as image:
                if image.format != "PNG" or image.size != (settings["width"], settings["height"]):
                    raise ValueError("The image worker returned a different size or format.")
                image.verify()
            metadata = read_record(folder / "image-report.json", 256 * 1024)
            data = png.read_bytes()
            return Reference(data, {**metadata, "sha256": hashlib.sha256(data).hexdigest()})

        return self.jobs.run(cancelled, progress, prepare, finish)
