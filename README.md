# Bark & Bake

This repository contains the **independently authored Bark & Bake Gradio frontend preview**, CPU-only reference preparation, supervision utilities, and reconstruction research for Hunyuan 3D 2.1. It does **not** bundle the Tencent-derived inference backend or model weights. The preparation CLI and frontend can start without Torch, ROCm, or model downloads; generation requires a separately installed, compatible Bark & Bake worker.

## Independent application preview

This repository includes a modular, independently authored Gradio frontend that starts without inference models and connects to a separately installed **Bark & Bake-compatible** Hunyuan ROCm worker through its version-1 worker protocol. An unmodified upstream Tencent checkout is **not** sufficient. The frontend has been **published to GitHub `main` but has not replaced the existing installed desktop launcher**.

On the tested ROCm setup, **all 3 paired end-to-end production runs (6 total)** matched exactly on prepared RGB/alpha, initial shape and paint latent hashes, raw and painted geometry, UVs, decoded material maps/masks, and resolved texture coverage. **All 12 matched Blender comparison views were pixel-identical.** This validates frontend equivalence for the three tested configurations, **not** every optional experimental capability or every input.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m bark_and_bake
```

Open <http://127.0.0.1:7862>. Without a compatible backend, reference preparation and saved-file inspection work, but generation-dependent controls remain disabled. For inference, supply the existing worker paths as described in [installation and rollback](docs/application-install.md); the public repository does not install or replace the backend. See [architecture](docs/application-architecture.md), [backend interface](docs/backend-interface.md), [A/B validation](docs/application-validation.md), and [licenses](docs/application-licenses.md). **The installed production app and launcher remain unchanged.**

### Verified A/B texture coverage (November 30, 2026)

The percentages below are from the **same three reference images run through each frontend**, with identical outcomes for both. Coverage is broken down by non-overlapping acquisition/recovery stages; it is **not** a general performance guarantee.

| Reference | Strict projection | Same-face recovery | Targeted-view recovery | Unresolved | Verified textured mesh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Girl with a Pearl Earring | 93.64% | 1.50% | 4.33% | **0.53%** | 160,000 triangles |
| Crested bird | 50.38% | 6.24% | 11.58% | **31.81%** | 160,000 triangles |
| Backlit portrait | 75.94% | 8.07% | 9.64% | **6.35%** | 160,000 triangles |

All three paired exports contained lossless **4096×4096** textures and reimported in Blender. The bird's substantial unresolved region is a **shared backend limitation**, not a difference introduced by the new UI; percentages may differ by 0.01 point from rounding. Do not treat earlier approximately 99% results on other assets as a universal coverage claim.

**Frontend overhead and checks:** Idle RSS was **158 MiB** for the independent frontend versus **1,147 MiB** for the patched frontend (about **86% less**). The independent frontend passed **13 CPU tests** locally and in GitHub Actions without Torch. Cancellation, forced worker termination, resource admission, recovery, export, and ten-view ROCm CLIPSeg projection regression were exercised. The measured engine time varied by −0.4% to +2.2% across matched pairs; no inference-speed improvement is claimed. The production launcher was not changed. Refer to the [validation report](docs/application-validation.md) for exact conditions and caveats.

**Validation scope:** Automatic material reconstruction and Blender finishing have separate targeted checks, but they were disabled in the three main A/B generations. Landmark/ray-driven geometry deformation remains experimental and has **not** demonstrated successful correction of real generated meshes.

## How to use the tool

1. **Prepare a still.** Use one complete subject on a reviewed straight-alpha PNG or an even `#00FF00` screen. Keep toes, ears, tails, and accessory tips in frame.
2. **Make the upload PNG.** From this repository, install the three dependencies in an isolated environment and run the helper. Use a new output filename.

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install numpy Pillow scipy
   .venv/bin/python -m scripts.prepare_reference_key source.png clean-reference.png
   ```

3. **Generate and inspect.** Upload `clean-reference.png` to your installed Hunyuan 3D 2.1 application. If the app offers background removal, leave it off for reviewed alpha. Inspect the raw mesh from front, side, and rear before painting, and compare seeds if a part or silhouette is uncertain.

The helper reports an error rather than guessing a subject from an ordinary photograph or collage. In those cases, create and review an alpha matte before upload.

## Reference images for Hunyuan 3D 2.1

Research findings (November 2026): prepare one complete subject in a lossless sRGB PNG with reviewed straight alpha. Keep native RGB, readable structural boundaries, separated limbs and accessories, and roughly 8–12% source composition margin per side. Use a moderate three-quarter view when it reveals important surfaces, broad neutral lighting and modest modeling shadows. Avoid extreme foreshortening, clipped parts, background clutter, cast shadows and unnecessary lettering. For planar objects, validate thickness independently.

The stock shape processor crops the alpha bounding box, centers the subject and composites onto white. Retain default border_ratio=.15 (approximately 15% total blank allowance, not per side), RGB and CFG 5 as experimental baselines. The pinned DINOv2-family conditioner consumes 518×518 RGB, not alpha as a preservation mask. Native alpha is preferred; green is a matte extraction aid, not a model conditioning preference.

### Exact chromakey recipe

Generate an even saturated sRGB #00FF00 background (RGB 0,255,0), without gradient, floor, fog, shadows or spill. Prefer native alpha or an authored matte for green/turquoise or translucent subjects. Select a still from animations.

[`scripts/prepare_reference_key.py`](scripts/prepare_reference_key.py) applies EXIF orientation and preserves nonopaque native alpha. For opaque green-screen images, let `d = G − max(R,B)`. Remove 4-connected strong backing reached from the border (`G >= 185`, `d >= 110`, `R <= 80`, `B <= 80`); reject if there is no seed or backing is under 3% of the frame. Within two 4-connected dilation steps, feather pixels with `G >= 115`, `d > 22`, `R < 155`, `B < 155` using `alpha = round(255 × clamp((110 − d)/88, 0, 1))`. Despill partial-alpha pixels by removing the fraction `(1 − alpha/255)` of positive green excess. Preserve opaque RGB; fill fully transparent RGB from the nearest pixel with `alpha >= 128`. Review enclosed holes manually.

### Evidence and limits

Matte IoU against saved mattes: ShrinkGem 99.87%, Assman 2.0 99.45%, Armored Chihuahua 99.25%, ChiKaren 99.16%. These are matte agreement scores, not 3D accuracy. Two matched-seed Chihuahua tests preserved four legs with complete framing; clipped inputs produced volumetric busts, so clipping alone does not explain the original flat failure. No universal best camera, padding override or contrast transform has been established. Inspect raw clay from multiple angles before painting. Single-view hidden geometry remains ambiguous.

Local landmark correction reduced known damaged-mesh held-out 3D RMSE by 54.6%, but did not improve independent landmarks on real saved meshes. Sparse ray filtering improved AO buffers without outperforming dense rays on geometry. Both remain experimental. The material projection out-of-bounds defect was reproduced independently of GIF input and fixed locally, with all ten ROCm CLIPSeg views passing. These local changes are not represented as shipped in the older release.

## Research and source

- [Reference preparation and Tencent renderer audit](docs/reference-preparation.md)
- [Vision-assisted landmark correspondence](docs/landmark-vision.md) and [landmark, ray, and material experiments](docs/landmark-ray-correction.md)
- [Landmark proposal code](scripts/landmark_vision.py), [analytical ray reconstruction](tools/ray_reconstruction.py), and the [standalone Linux supervisor](docs/supervisor.md)

Upstream context: [Hunyuan3D 2.1 technical report](https://arxiv.org/abs/2506.15442) and [Tencent implementation](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1). The standalone source with SPDX headers is licensed under [GPL-3.0-only](LICENSES/GPL-3.0-only.txt). This public source tree includes the independent frontend but **not** the separately installed integrated Hunyuan inference backend, weights, legacy Tencent frontend, or private demo/test assets. It does not update the previous release archives or change the installed production launcher.
