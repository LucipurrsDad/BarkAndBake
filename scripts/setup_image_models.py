# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Install an official Diffusers snapshot in the Model Lab image library."""

import argparse
import shutil
from pathlib import Path
from uuid import uuid4

from bark_and_bake.image_models import ImageModelLibrary, PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Image library directory, usually MODEL_LIBRARY/image.")
    parser.add_argument("model", choices=PROFILES)
    parser.add_argument("--revision", help="Pin an official snapshot revision.")
    args = parser.parse_args()
    profile = PROFILES[args.model]
    if profile.license != "Apache-2.0":
        parser.error("This model is gated. Review BFL's license and obtain the weights yourself; see docs/image-models.md.")
    from huggingface_hub import snapshot_download

    root = args.library.expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / args.model
    if target.exists() or target.is_symlink():
        parser.error(f"{target} already exists. Use a separate library when comparing versions.")
    snapshot = snapshot_download(profile.repository, revision=args.revision, max_workers=3, allow_patterns=[
        "model_index.json", "LICENSE*", "NOTICE*", "README.md", "*/*.json", "*/*.txt", "*/*.safetensors",
        "*/*.model", "*/*.jinja", "*/*.tiktoken",
    ])
    # Validate before publishing the selector entry.
    staging = root / f".install-{uuid4().hex}"
    staging.mkdir(mode=0o700)
    try:
        (staging / args.model).symlink_to(snapshot, target_is_directory=True)
        ImageModelLibrary(staging).model(args.model)
        target.symlink_to(snapshot, target_is_directory=True)
    finally:
        shutil.rmtree(staging)
    print(f"Installed {profile.name}: {target}")


if __name__ == "__main__":
    main()
