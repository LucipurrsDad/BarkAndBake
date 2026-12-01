# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare a straight-alpha PNG from an intentionally green-screened still."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_dilation, binary_propagation, distance_transform_edt


class MatteUnavailable(ValueError):
    """The image cannot be safely keyed with the exact green-screen recipe."""


def key_alpha(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    delta = green - np.maximum(red, blue)
    strong = (green >= 185) & (delta >= 110) & (red <= 80) & (blue <= 80)
    seed = np.zeros_like(strong)
    seed[[0, -1], :] = strong[[0, -1], :]
    seed[:, [0, -1]] = strong[:, [0, -1]]
    if not seed.any():
        raise MatteUnavailable("No strong green on the image border; keep a reviewed alpha instead.")
    core = binary_propagation(seed, mask=strong)
    if core.mean() < .03:
        raise MatteUnavailable("Too little border-connected backing for the specified green key.")
    weak = (green >= 115) & (delta > 22) & (red < 155) & (blue < 155)
    fringe = binary_dilation(core, iterations=2) & weak & ~core
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    alpha[core] = 0
    alpha[fringe] = np.rint((110 - delta[fringe]).clip(0, 88) * (255 / 88)).astype(np.uint8)
    return alpha


def prepare(image):
    oriented = ImageOps.exif_transpose(image)
    rgba = np.array(oriented.convert("RGBA"))
    if rgba[:, :, 3].min() < 255:
        # Native alpha owns the matte; chroma is not evidence for replacing it.
        if not np.any(rgba[:, :, 3] >= 128):
            raise MatteUnavailable("Native alpha contains no opaque subject.")
        return Image.fromarray(rgba)
    rgb = rgba[:, :, :3]
    alpha = key_alpha(rgb)
    if not np.any(alpha >= 128):
        raise MatteUnavailable("The key removed the complete frame.")
    # Limit spill suppression to partially keyed pixels; protect opaque color.
    a = alpha.astype(float) / 255
    maximum = np.maximum(rgb[..., 0], rgb[..., 2])
    spill = np.maximum(0, rgb[..., 1].astype(np.int16) - maximum.astype(np.int16))
    edge = (alpha > 0) & (alpha < 255)
    rgb[..., 1][edge] = np.rint(rgb[..., 1][edge] - (1 - a[edge]) * spill[edge]).astype(np.uint8)
    # The checkpoint resizes RGBA channels before compositing white. Replace
    # hidden backing RGB with a plausible nearby edge color to avoid a green halo.
    hidden = alpha == 0
    nearest = distance_transform_edt(alpha < 128, return_distances=False, return_indices=True)
    rgb[hidden] = rgb[nearest[0][hidden], nearest[1][hidden]]
    rgba[..., 3] = alpha
    return Image.fromarray(rgba)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Use a PNG output for straight alpha.")
    if args.output.resolve() == args.input.resolve():
        parser.error("Choose a separate output.")
    with Image.open(args.input) as source:
        if getattr(source, "n_frames", 1) != 1:
            parser.error("Export and choose a single animation frame first.")
        result = prepare(source)
    with args.output.open("xb") as dest:
        result.save(dest, format="PNG")


if __name__ == "__main__":
    main()
