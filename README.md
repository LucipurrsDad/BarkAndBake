# Bark & Bake

This repository contains the **independently authored Bark & Bake Gradio frontend preview**, CPU-only reference preparation, supervision utilities, and reconstruction research for Hunyuan 3D 2.1. It does **not** bundle the Tencent-derived inference backend or model weights. The preparation CLI and frontend can start without Torch, ROCm, or model downloads; generation requires a separately installed, compatible Bark & Bake worker.

## Dedicated to the Creation of Assman

This project was originally undertaken to bring Assman to life for the upcoming Ballwood game. What began as an attempt to generate a sufficiently detailed pair of heroic buttocks evolved into a comprehensive effort to improve local 3D inference, memory efficiency, texture fidelity and ROCm compatibility.

The Linux community gets a better inference pipeline because one developer refused to settle for inferior ass quality.

**Built for Assman. Improved for everyone.**

<p align="center">
  <img src="demo/assman/turntable.gif" width="448" alt="A twelve-second, 360-degree studio turntable of the finalized Assman character">
</p>

**Assman** is the official demonstration: generated with Hunyuan3D and finished with additional agent-assisted Blender refinement. The shag eyebrows, torn spandex, trim, and final material assignments include authored work. The final model is not a raw model output. The [original demo archive](https://github.com/LucipurrsDad/BarkAndBake/releases/tag/v0.001) contains the GLB, Blender source, comparison image, and Unreal import guide under `demo/assman/`, plus the interactive viewer under `demo/viewer/`.

## Model Lab: four backend choices

Model Lab selects **TRELLIS.2 Q8** by default when the native runtime is configured, with **Hunyuan3D 2.1** second in the **Backend** menu. The three added backends completed initial textured runs on a Radeon RX 9070 XT (16 GB VRAM):

| Backend | Texture workflow | First test observations |
| --- | --- | --- |
| **Hunyuan3D-2mini** | Standard single-view Mini for geometry, with the existing Hunyuan 2.1 4K paint stage | The facial geometry looked promising; lettering still came out poorly. |
| **Pixal3D Q8** · experimental | Native ROCm, 1024 geometry and PBR field, 4K atlas in the current trial | Ran on the first try; the result was a poor match for the sample robot. |
| **TRELLIS.2 Q8** · experimental | Native ROCm, 1024 geometry and PBR field, 4K atlas; automatic Blender-checked closed geometry | The earlier 512 preset completed, but the sample robot came out looking like a mailbox. |

These are initial observations, and the best backend may vary with the reference. The native options use their own PNG-backed PBR GLB exports and share the same one-job-at-a-time inference guard as Hunyuan. **Statistics** reports boundary and non-manifold edges after accounting for UV seams. Native engines keep a supplied alpha matte or remove the background from an opaque reference using optional BiRefNet weights or a built-in white-background threshold.

**TRELLIS.2 closed geometry:** If Blender is installed, TRELLIS.2 automatically voxel-remeshes and validates a geometry-only GLB. Download it from **Geometry**; in a textured job, the original 4K bake stays under **Appearance**. A failed or skipped repair keeps the native result, with the status under **Statistics → `geometry_finish`**.

**Bring your own weights.** Run `python3 -m scripts.setup_model_library --init` to create the local `models/` layout. The [Model Lab guide](docs/model-lab.md) lists the pinned downloads, checksum verification, compatible runtimes, and launch command. See [model and runtime notices](docs/application-licenses.md#separately-installed-models-and-runtimes) for the terms that accompany those downloads. The Model Lab launcher opens a separate app at <http://127.0.0.1:7872> with its own saved assets and settings.

**Finished results and desktop notices:** Ray-evidence downloads no longer break the browser preview of a completed save. Saved assets reopen with their evidence, including bakes where a single original textured GLB was renamed. Generation notices were confirmed to remain in KDE Plasma history after the popup fades.

## Independent application preview

This repository includes a modular, independently authored Gradio frontend that starts without inference models and connects to a separately installed **Bark & Bake-compatible** Hunyuan ROCm worker through its version-1 worker protocol. An unmodified upstream Tencent checkout is **not** sufficient. The frontend has been **published to GitHub `main` but has not replaced the existing installed desktop launcher**.

On the tested ROCm setup, **all 3 paired end-to-end production runs (6 total)** matched exactly on prepared RGB/alpha, initial shape and paint latent hashes, raw and painted geometry, UVs, decoded material maps/masks, and resolved texture coverage. **All 12 matched Blender comparison views were pixel-identical.** This validates frontend equivalence for the three tested configurations, **not** every optional experimental capability or every input.

### Try the preview

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m bark_and_bake
```

Open <http://127.0.0.1:7862>. Without a compatible backend, reference preparation and saved-file inspection work, but generation-dependent controls remain disabled. For inference, supply the existing worker paths as described in [installation and rollback](docs/application-install.md); the public repository does not install or replace the backend. See [architecture](docs/application-architecture.md), [backend interface](docs/backend-interface.md), [A/B validation](docs/application-validation.md), and [licenses](docs/application-licenses.md). **The installed production app and launcher remain unchanged.**

### Verified A/B texture coverage (November 30, 2026)

Both frontends produced the same coverage over occupied UV texels. **After recovery** includes strict projection plus the two non-overlapping recovery passes. Any later inpainting is excluded from measured coverage.

| Reference | Strict projection | Same-face added | Targeted-view added | After recovery | Unresolved before inpainting |
| --- | ---: | ---: | ---: | ---: | ---: |
| Girl with a Pearl Earring | 93.64% | 1.50 pp | 4.33 pp | 99.47% | 0.53% |
| Crested bird | 50.38% | 6.24 pp | 11.58 pp | 68.19% | 31.81% |
| Backlit portrait | 75.94% | 8.07 pp | 9.64 pp | 93.65% | 6.35% |

All six exports contained lossless **4096 × 4096** textures and reimported in Blender with **160,000 textured triangles** each. The bird's larger unresolved region appeared in both frontends. These percentages are asset-specific; see the [coverage breakdown](docs/application-validation.md#4k-uv-coverage-both-frontends) for the rounding convention.

**Frontend overhead and checks:** Idle RSS was **158 MiB** for the independent frontend versus **1,147 MiB** for the patched frontend (about **86% less**). At the time of the A/B, the independent frontend passed **13 CPU tests** locally and in GitHub Actions without Torch. Cancellation, forced worker termination, resource admission, recovery, export, and ten-view ROCm CLIPSeg projection regression were exercised. The measured engine time varied by −0.4% to +2.2% across matched pairs; no inference-speed improvement is claimed. The production launcher was not changed. Refer to the [validation report](docs/application-validation.md) for exact conditions and caveats.

**Validation scope:** Standalone material reconstruction and Blender finishing passed separate end-to-end checks. The automatic reconstruction flag and output mapping were tested separately on CPU; the six A/B generations had optional reconstruction disabled. Landmark/ray-driven geometry deformation remains experimental and has **not** demonstrated successful correction of real generated meshes.

## How to use the tool

1. **Prepare a still.** Use one complete subject on a reviewed straight-alpha PNG or an even `#00FF00` screen. Keep toes, ears, tails, and accessory tips in frame.
2. **Make the upload PNG.** From this repository, install the three dependencies in an isolated environment and run the helper. Use a new output filename.

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install numpy Pillow scipy
   .venv/bin/python -m scripts.prepare_reference_key source.png clean-reference.png
   ```

3. **Generate and inspect.** Upload `clean-reference.png` to your installed Hunyuan 3D 2.1 application. If the app offers background removal, leave it off for reviewed alpha. Inspect the raw mesh from front, side, and rear before painting, and compare seeds if a part or silhouette is uncertain.

The command-line helper only keys a known green screen or preserves an existing matte. In the workspace, upload an ordinary still and generate directly, or use **Prepare alpha / green key**. If the key cannot make a usable matte, the workspace passes the image on for automatic background removal during generation.

## Reference images for Hunyuan 3D 2.1

Research findings (November 2026): prepare one complete subject in a lossless sRGB PNG with reviewed straight alpha. Keep native RGB, readable structural boundaries, separated limbs and accessories, and roughly 8–12% source composition margin per side. Use a moderate three-quarter view when it reveals important surfaces, broad neutral lighting and modest modeling shadows. Avoid extreme foreshortening, clipped parts, background clutter, cast shadows and unnecessary lettering. For planar objects, validate thickness independently.

The stock shape processor crops the alpha bounding box, centers the subject and composites onto white. Retain default border_ratio=.15 (approximately 15% total blank allowance, not per side), RGB and CFG 5 as experimental baselines. The pinned DINOv2-family conditioner consumes 518×518 RGB, not alpha as a preservation mask. Native alpha is preferred; green is a matte extraction aid, not a model conditioning preference.

### Exact chromakey recipe

Generate an even saturated sRGB #00FF00 background (RGB 0,255,0), without gradient, floor, fog, shadows or spill. Prefer native alpha or an authored matte for green/turquoise or translucent subjects. Select a still from animations.

[`scripts/prepare_reference_key.py`](scripts/prepare_reference_key.py) applies EXIF orientation and preserves nonopaque native alpha. For opaque green-screen images, let `d = G − max(R,B)`. Remove 4-connected strong backing reached from the border (`G >= 185`, `d >= 110`, `R <= 80`, `B <= 80`); reject if there is no seed or backing is under 3% of the frame. Within two 4-connected dilation steps, feather pixels with `G >= 115`, `d > 22`, `R < 155`, `B < 155` using `alpha = round(255 × clamp((110 − d)/88, 0, 1))`. Despill partial-alpha pixels by removing the fraction `(1 − alpha/255)` of positive green excess. Preserve opaque RGB; fill fully transparent RGB from the nearest pixel with `alpha >= 128`. Review enclosed holes manually.

### Evidence and limits

Matte IoU against saved mattes: ShrinkGem 99.87%, Assman 2.0 99.45%, Armored Chihuahua 99.25%, ChiKaren 99.16%. These are matte agreement scores, not 3D accuracy. Two matched-seed Chihuahua tests preserved four legs with complete framing; clipped inputs produced volumetric busts, so clipping alone does not explain the original flat failure. No universal best camera, padding override or contrast transform has been established. Inspect raw clay from multiple angles before painting. Single-view hidden geometry remains ambiguous.

Local landmark correction reduced known damaged-mesh held-out 3D RMSE by 54.6%, but did not improve independent landmarks on real saved meshes. Sparse ray filtering improved AO buffers without outperforming dense rays on geometry. Both remain experimental. The separate worker used in the A/B has the diagonal material projection fix; all ten ROCm CLIPSeg views passed on retest. The historical `v0.001` release predates the independent preview.

## Research and source

- [Reference preparation and Tencent renderer audit](docs/reference-preparation.md)
- [Vision-assisted landmark correspondence](docs/landmark-vision.md) and [landmark, ray, and material experiments](docs/landmark-ray-correction.md)
- [Landmark proposal code](scripts/landmark_vision.py), [analytical ray reconstruction](tools/ray_reconstruction.py), and the [standalone Linux supervisor](docs/supervisor.md)

## Attribution and licensing

- **Bark & Bake contributors:** The independently authored source is [GPL-3.0-only](LICENSES/GPL-3.0-only.txt), as marked by its SPDX headers. The Assman turntable is part of the historical showcase.
- **Tencent Hunyuan:** [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) ([technical report](https://arxiv.org/abs/2506.15442)) and [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) use their respective Tencent Hunyuan community licenses.
- **Microsoft Research, TencentARC, and Piotr Wilkin:** [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [Pixal3D](https://github.com/TencentARC/Pixal3D) release their original code and checkpoints under MIT. The native ROCm adapter uses Wilkin’s [MIT-licensed `trellis.cpp`](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1).
- **Meta and the BiRefNet contributors:** The native image encoder uses [Meta’s DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), while the optional [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) matte model uses MIT. A GGUF conversion retains the original checkpoint’s terms.

The [full attribution and license inventory](docs/application-licenses.md) credits the GGUF converters and links to upstream notices. The inference backends and weights are obtained separately.
