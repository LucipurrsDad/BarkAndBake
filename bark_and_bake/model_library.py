# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Discover local shape checkpoints supported by the guarded Hunyuan worker."""

from pathlib import Path
import re


def stage_legacy_config(checkpoint: Path, job: Path) -> Path | None:
    """Use the current worker's import paths without editing downloaded files."""
    def target(match):
        name = match[2]
        if name == b"models.SingleImageEncoder":
            return match[1] + b"bark_and_bake.legacy_dino.single_image_encoder"
        return match[1] + b"hy3dshape." + name

    source = (checkpoint / "config.yaml").read_bytes()
    config = re.sub(rb"""(?m)^([ \t]*target:[ \t]*['"]?)hy3dgen\.shapegen\.([\w.]+)""", target, source)
    if config == source:
        return None
    folder = job / checkpoint.parent.name / checkpoint.name
    folder.mkdir(mode=0o700, parents=True)
    (folder / "config.yaml").write_bytes(config)
    (folder / "model.fp16.ckpt").symlink_to(checkpoint / "model.fp16.ckpt")
    return folder


class ModelLibrary:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("The model library must be a directory.")

    def checkpoint(self, key: str) -> Path:
        if not isinstance(key, str):
            raise ValueError("Choose a checkpoint folder from the configured model library.")
        path = Path(key)
        if (path.is_absolute() or path.as_posix() != key or not 1 <= len(path.parts) <= 2
                or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,119}", part) for part in path.parts)):
            raise ValueError("Choose a checkpoint folder from the configured model library.")
        folder = self.root / path
        if "mv" in str(folder.parent):
            raise ValueError("This worker interprets 'mv' in the model root as multi-view. Use a single-view model root.")
        if not folder.is_dir() or folder.resolve() != folder:
            raise ValueError("The selected checkpoint folder is missing or is an alias.")
        for name in ("config.yaml", "model.fp16.ckpt"):
            file = folder / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size == 0:
                raise ValueError(f"The selected checkpoint folder needs a regular, nonempty {name}.")
        return folder

    def choices(self) -> list[tuple[str, str]]:
        """Allow a flat library or one intermediate folder per model family."""
        choices = [("Configured default", "")]
        for child in sorted(self.root.iterdir()):
            if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
                continue
            try:
                candidates = (child, *sorted(child.iterdir()))
            except OSError:
                continue
            for folder in candidates:
                key = folder.relative_to(self.root).as_posix()
                try:
                    self.checkpoint(key)
                except (OSError, ValueError):
                    continue
                choices.append((key, key))
        return choices
