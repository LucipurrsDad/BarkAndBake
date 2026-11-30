# Bark & Bake

## Reference images for Hunyuan 3D 2.1

Research findings (November 2026): prepare one complete subject in a lossless sRGB PNG with reviewed straight alpha. Keep native RGB, readable structural boundaries, separated limbs and accessories, and roughly 8–12% source composition margin per side. Use a moderate three-quarter view when it reveals important surfaces, broad neutral lighting and modest modeling shadows. Avoid extreme foreshortening, clipped parts, background clutter, cast shadows and unnecessary lettering. For planar objects, validate thickness independently.

The stock shape processor crops the alpha bounding box, centers the subject and composites onto white. Retain default border_ratio=.15 (approximately 15% total blank allowance, not per side), RGB and CFG 5 as experimental baselines. The pinned DINOv2-family conditioner consumes 518×518 RGB, not alpha as a preservation mask. Native alpha is preferred; green is a matte extraction aid, not a model conditioning preference.

### Exact chromakey recipe

Generate an even saturated sRGB #00FF00 background (RGB 0,255,0), without gradient, floor, fog, shadows or spill. Prefer native alpha or an authored matte for green/turquoise or translucent subjects. Select a still from animations.

In the locally researched application, run `python -m scripts.prepare_reference_key source.png clean-reference.png`. Apply EXIF orientation and preserve nonopaque native alpha. For opaque green-screen images, let d=G-max(R,B). Remove 4-connected strong backing reached from the border (G>=185, d>=110, R<=80, B<=80); reject if no seed or backing under 3% of frame. Within two 4-connected dilation steps, feather pixels with G>=115, d>22, R<155, B<155 using alpha=round(255*clamp((110-d)/88,0,1)). Despill partial-alpha pixels by removing the fraction (1-alpha/255) of positive green excess. Preserve opaque RGB; fill fully transparent RGB from nearest pixel with alpha>=128. Review enclosed holes manually. The script is in the local research tree and is not asserted to be present in this GitHub checkout or older release.

### Evidence and limits

Matte IoU against saved mattes: ShrinkGem 99.87%, Assman 2.0 99.45%, Armored Chihuahua 99.25%, ChiKaren 99.16%. These are matte agreement scores, not 3D accuracy. Two matched-seed Chihuahua tests preserved four legs with complete framing; clipped inputs produced volumetric busts, so clipping alone does not explain the original flat failure. No universal best camera, padding override or contrast transform has been established. Inspect raw clay from multiple angles before painting. Single-view hidden geometry remains ambiguous.

Local landmark correction reduced known damaged-mesh held-out 3D RMSE by 54.6%, but did not improve independent landmarks on real saved meshes. Sparse ray filtering improved AO buffers without outperforming dense rays on geometry. Both remain experimental. The material projection out-of-bounds defect was reproduced independently of GIF input and fixed locally, with all ten ROCm CLIPSeg views passing. These local changes are not represented as shipped in the older release.

Upstream context: [Hunyuan3D 2.1 technical report](https://arxiv.org/abs/2506.15442) and [Tencent implementation](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1). The local detailed research reports are `docs/reference-preparation.md` and `docs/landmark-ray-correction.md`.
