# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest

from PIL import Image

from bark_and_bake.controller import Session, SessionController
from bark_and_bake.image_backend import Reference
from bark_and_bake.image_models import PROFILES, validate_settings
from bark_and_bake.models import BackendError, Cancelled, Capabilities, GenerationRequest, Operation, Result
from bark_and_bake.storage import AssetStorage


def png(color):
    with BytesIO() as stream:
        Image.new("RGB", (256, 256), color).save(stream, "PNG")
        return stream.getvalue()


class ImageWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.storage = AssetStorage(Path(folder.name))
        self.session = Session()
        self.mesh_calls = []
        backend = SimpleNamespace(capabilities=Capabilities(frozenset({Operation.SHAPE})), run=self.mesh)
        self.reference = Reference(png("magenta"), {"source": "generated", "settings": {"seed": 17}})
        worker = SimpleNamespace(run=lambda *_: self.reference)
        self.controller = SessionController(backend, self.storage, worker)

    def mesh(self, request, _cancel, _progress):
        self.mesh_calls.append(request.image.getpixel((0, 0)))
        folder = self.storage.root / "verified"
        folder.mkdir(exist_ok=True)
        raw = folder / "white_mesh.glb"
        raw.write_bytes(b"mesh")
        return Result(raw=raw)

    def generate_image(self):
        return self.controller.generate_image(self.session, "test", {}, None, lambda *_: None)

    def generate_mesh(self):
        return self.controller.run(self.session, GenerationRequest(Operation.SHAPE, Image.new("RGB", (64, 64))),
                                   lambda *_: None)

    def test_review_is_authoritative_and_provenance_reaches_mesh(self):
        ref, identity, accepted = self.generate_image()
        self.assertFalse(accepted)
        self.assertIs(ref, self.reference)
        with self.assertRaisesRegex(BackendError, "Accept the reviewed reference"):
            self.generate_mesh()
        self.assertEqual(self.mesh_calls, [])
        with self.assertRaisesRegex(BackendError, "current image"):
            self.controller.accept_reference(self.session, "stale")
        self.controller.accept_reference(self.session, identity)
        result = self.generate_mesh()
        self.assertEqual(self.mesh_calls, [(255, 0, 255)])
        self.assertEqual(result.report["reference_provenance"]["settings"]["seed"], 17)
        saved = Path(self.controller.save_reference(self.session, identity))
        self.assertEqual(hashlib.sha256(saved.read_bytes()).digest(), hashlib.sha256(ref.png).digest())
        self.assertEqual(Path(self.controller.save_reference(self.session, identity)), saved)

    def test_cancelled_regeneration_holds_reference_and_mesh(self):
        previous, identity, _ = self.generate_image()
        self.controller.accept_reference(self.session, identity)
        mesh = self.generate_mesh()
        started = Event()
        errors = []

        def waiting(_key, _settings, _source, cancel, _progress):
            started.set()
            if cancel.wait(4):
                raise Cancelled("cancelled")
            raise BackendError("test did not cancel")

        def regenerate():
            try:
                self.generate_image()
            except BackendError as error:
                errors.append(error)

        self.controller.image_worker.run = waiting
        thread = Thread(target=regenerate)
        thread.start()
        try:
            self.assertTrue(started.wait(3))
            with self.assertRaisesRegex(BackendError, "already has"):
                self.generate_mesh()
        finally:
            self.controller.cancel(self.session)
            thread.join(5)
        self.assertIsInstance(errors[0], Cancelled)
        self.assertEqual(self.controller.reference(self.session), (previous, identity, True))
        self.assertIs(self.controller.result(self.session), mesh)

    def test_profile_admission_leaves_requested_quality_and_seed_unchanged(self):
        model = PROFILES["z-image"]
        settings = validate_settings(model, dict(prompt="Ceramic prop", width=1536, height=1024, steps=50,
                                                 seed=213, randomize=False), has_image=False)
        self.assertEqual((settings["width"], settings["height"], settings["steps"], settings["seed"]),
                         (1536, 1024, 50, 213))
        self.assertEqual(settings["vae_device"], "cpu")
        self.assertFalse(settings["tiled_vae"])
        self.assertEqual(validate_settings(model, {"prompt": "Ceramic prop", "vae_device": "gpu"},
                                           has_image=False)["vae_device"], "gpu")
        with self.assertRaisesRegex(ValueError, "decoding device"):
            validate_settings(PROFILES["flux-klein-base-4b"], {"prompt": "Ceramic prop", "vae_device": "cpu"},
                              has_image=False)
        with self.assertRaisesRegex(ValueError, "requires an input"):
            validate_settings(PROFILES["qwen-image-edit-2511"], {"prompt": "Make it blue"}, has_image=False)
        with self.assertRaisesRegex(ValueError, "does not support"):
            validate_settings(model, {"prompt": "Ceramic prop", "offload": "disk"}, has_image=False)
        with self.assertRaisesRegex(ValueError, "increments of 16"):
            validate_settings(model, {"prompt": "Ceramic prop", "width": 1025}, has_image=False)
