# Experimental vision-assisted landmark correspondence

**Outcome.** On 56 reviewable photo-to-clay landmarks, cached DINOv2-Giant matched **47/56** within 18 pixels. A geometry-gated DINOv2 variant matched **43/56**, cut wrong visible matches from **9 to 4**, and abstained on all six landmarks on the failed Chihuahua mesh. SuperPoint + LightGlue was the strongest on exact image transforms and about 22× faster than the hybrid on photo-to-clay, with **41/56** correct, **2** wrong and **13** missed. No method passed every visibility test. The study produced landmark proposals, observations and ground truth; it performed no mesh edits. The earlier reported 80.1% and 5.24% improvements measure correction on different synthetic tests and are not reproduced by these localization scores.

## Fixtures and controls

- All seven complex references from `~/Pictures/testing images`: Girl with a Pearl Earring, backlit portrait, dark lion, Mona Lisa, Lina hat portrait, crested bird and spotted dove. Added detailed Assman, ChiKaren, the exact saved failed Chihuahua, neko fishing, the saved opal gemstone (`553ac883…`) and copper locomotive. Existing scene meshes and masks were reused. No simple substitute subjects were used.
- Thirteen photo/clay pairs use pinned saved or reviewed cameras. The coordinates are **single-review visible 2D annotations**, in a 448×448 view; eye or lip centers and accessory points are manual estimates, not measurements of the object's true 3D position. `fit` and `hold` labels were set before inference. A match counts within 18 px (4.0% of image width), with per-point errors saved for applying tighter thresholds.
- Of 78 structural labels, 56 were reviewable, six were absent on the inspected thin Chihuahua slab, and 16 were ambiguous and left out of the accuracy denominator. In particular, the lion and Mona Lisa render orientations or shape do not support independent part identification. The lion's 0.965 silhouette fit still chose a broad flat face of the mesh. ChiKaren's mouth cavity and the gemstone's central facet junction are also uncertain; their estimates must not enter a fit.
- The same 13 references have a known 7°/0.89× affine transformation and translation, the same transform with strong RGB/contrast changes, and the same transform with one 24-pixel-radius occlusion per image. Neighboring landmarks swept into the disk also count as hidden: 14 total. Exact controls use 12 px tolerance (2.7%). Photometric repeatability compares predictions at identical coordinates before and after the appearance change.
- Separate exact **3D correspondence** controls use the existing Assman, neko fishing, copper locomotive and gemstone meshes, with 168,710–501,102 faces. For a second clay camera, orbit 13° and change lighting. A frontmost source triangle and barycentric point define the exact same point in the target. A depth test (0.016 normalized view units with a one-pixel neighborhood) marks 23 visible and one self-occluded; the latter is a single-sample result. The known point's 3D position is independent of the detector. This is a two-view correspondence test on a fixed mesh, not a test of recovered depth against the original photographed object.

## Results

`Correct / reviewable` penalizes abstentions in the denominator. False matches are claims outside tolerance for visible truth. Hidden claims are separate; an abstention never proves that a part is missing.

| Method | Photo → clay | Wrong / missed on visible photo → clay | Photo → clay held-out | Exact affine | Appearance | Other visible points in occluded cases | Exact 3D control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mask position only | 29/56 | 27 / 0 | 14/27 | 22/78 | 22/78 | 20/64 | 16/23 |
| Contour extrema | 15/56 | 4 / 37 | 9/27 | 15/78 | 15/78 | 12/64 | 7/23 |
| Multi-scale curvature and saliency | 29/56 | 22 / 5 | 16/27 | 31/78 | 33/78 | 28/64 | 15/23 |
| DINOv2-Giant | **47/56** | 9 / 0 | **24/27** | 76/78 | 73/78 | 62/64 | **22/23** |
| DINOv2 + geometric gates | 43/56 | 4 / 9 | 21/27 | 75/78 | 71/78 | 61/64 | **22/23** |
| SuperPoint + LightGlue | 41/56 | 2 / 13 | 16/27 | **78/78** | **77/78** | **64/64** | 20/23 |
| Grounding DINO Tiny | 4/56 | 4 / 48 | 1/27 | 7/78 | 6/78 | 7/64 | 1/23 |

| Method | Median proposed photo → clay error | Photo Chihuahua claims / 6 absent | Disk-occluded claims / 14 hidden | Self-occluded claims / 1 hidden | Appearance repeat: ≤12px / proposed both / eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask position only | 17.05 px | 6 | 14 | 1 | 78 / 78 / 78 |
| Contour extrema | 9.43 px | 1 | 6 | 0 | 24 / 24 / 78 |
| Curvature/saliency | 14.04 px | 6 | 14 | 1 | 69 / 78 / 78 |
| DINOv2 | 9.72 px | 6 | 14 | 1 | 74 / 78 / 78 |
| Hybrid | 7.21 px | 0 | 2 | 1 | 72 / 74 / 78 |
| SuperPoint + LightGlue | 5.66 px | 0 | 9 | 1 | 77 / 77 / 78 |
| Grounding DINO Tiny | 26.72 px | 0 | 1 | 0 | 9 / 12 / 78 |

- **Held-out correction check:** Fit a 2D similarity transform from only proposed landmarks marked `fit` (three or more noncollinear coordinates), then project independent `hold` points. On photo→clay, median held error was 17.09 px for DINOv2 (27/27 eligible scored), 16.07 px for the hybrid (15/27), 18.90 px for LightGlue (22/27), and 19.64 px for the position-only prior (27/27). On the known 3D controls, the position prior had **9.57 px** median held error versus **16.05 px** for both DINO variants (11/11 each). Better point matches therefore did not guarantee a better global transformation. These medians have different coverage if fewer points were scored.
- **Case differences:** Hybrid recovered 6/6 reviewable ChiKaren points but abstained on the uncertain mouth. It matched 6/7 on neko, 5/6 each on Assman and locomotive, and 2/5 on the gemstone. LightGlue returned no gemstone photo-to-clay queries; contour extrema matched 4/5 there. Both DINO variants matched 5/5 gemstone points on the same-mesh 3D control where the two appearances were clay. Color-dependent matching and geometric visibility are different problems.
- **Texture safeguard:** Eight negative prompts cover boot glint, clipboard lettering, sleeve stripes, painted or pigmented patches, and gemstone flare/inclusion. Structural-seeded methods skipped these **by annotation**, so their zero proposals do not measure automatic pigment rejection. Grounding DINO proposed boxes for 3/8 negatives in the affine and appearance cases and 0/8 on the photo-to-clay target. One view and a valid surface hit do not prove that a highlight or marking is a structural point.
- **Localization vs matching:** The two deterministic and all descriptor methods use a manually provided point/feature class on the reference; the target coordinates are withheld. They do not discover named landmarks on the source. Grounding DINO used only feature text on both sides: 10/102 unique source points were correct within 18 px, with only 3/56 reviewable photo/clay pairs correct on **both** sides. This run does not establish a reliable hands-free named landmark detector.
- **Sparse match diagnostic:** All 3,177 raw foreground LightGlue links on the exact affine images and all 2,608 on appearance variants pass 12 px reprojection. Those links include arbitrary image features and cannot be treated as physical landmarks.

## Models, hardware and policy

| Candidate | Tested use | Median timed photo/clay case | Peak process RSS | Peak GPU allocation / allocator reservation |
| --- | --- | ---: | ---: | ---: |
| Classical methods combined | CPU contour, multi-scale corners/curvature, mask prior | 0.015 s | 117 MiB | — |
| [DINOv2-Giant](https://huggingface.co/facebook/dinov2-giant) | Cached patch descriptors; cosine search, plus mask band/drift, distinct-alternative margin and reverse-match gates in the hybrid | 2.05 s | 5,327 MiB | 4,648 / 4,916 MiB |
| [SuperPoint + LightGlue](https://huggingface.co/ETH-CVG/lightglue_superpoint) | Foreground paired keypoints; local displacement for a named seed | 0.094 s | 1,881 MiB | 771 / 814 MiB |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Text-conditioned part boxes, evaluated by box center | 0.529 s | 1,933 MiB | 1,594 / 1,822 MiB |

Timed sections include model preprocessing and matching; they exclude initial model load and common PNG/mask preparation. The DINO timing includes both proposal variants; reusing an encoded source brings the median affine case to 1.04 s. Learned passes ran locally on RX 9070 XT via PyTorch `2.10.0+rocm7.0`, Transformers `5.24.1`. Pinned snapshots: DINOv2 `611a9d42f2335e0f921f1e313ad3c1b7178d206d`, LightGlue `5f5f626efee99f37dbc9eafea879d24d297aeab8`, Grounding DINO `a2bb814dd30d776dcf7e30523b00659f4f141c71`. Each pass used the shared watchdog lease, measured host headroom, bounded ROCm allocation, and verified cgroup RAM plus PCI VRAM reclamation before the next model. The existing DINOv2 cache was reused; the other two models were downloaded as safetensors and then run offline. The LightGlue snapshot's card flags SuperPoint's noncommercial research restriction; that checkpoint was used locally for evaluation and is not in the handoff.

Useful untested follow-ups: [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) with part-specific prompts and an independently checked point refinement stage, keypoint models with suitable domain labels such as [SLEAP](https://sleap.ai/) or [MMPose](https://mmpose.readthedocs.io/), and [MASt3R](https://github.com/naver/mast3r) for dense calibrated-view matching. The first is box-oriented, the next two typically need domain-appropriate labeled data, and the last is a correspondence model rather than a named landmark detector. Their ROCm runtime, memory, suitability and weight terms are unverified here. The previous general-purpose Ollama vision work measured defect diagnosis, a different task; its weights were not resident for this trial.

## CPU-only handoff

The [landmark proposal methods](../scripts/landmark_vision.py) are available as source. The private CPU handoff contains 56 annotated comparisons, the complete method candidates (including rejects and match evidence), paired images, human labels, cameras, meshes, and SHA-256 manifests. A mathematical follow-up with that handoff does not require weights or GPU replay. The data schema is described here for reproducibility; source images and meshes are not included in this repository.

1. `cases.json` defines condition, visibility label, point IDs with `fit`/`hold` roles, the exact 2D affine transform where applicable, and both cameras and exact 3D points for the geometry cases. `annotations.json` gives the same human input plus the original texture-negative cues. Manual photo/clay labels designate approximate **visible** features only. `uncertain` labels are unscored; `absent` and `occluded` are distinct truth states.
2. `mesh-landmarks.json` holds each method's uncalibrated confidence and visibility proposal, rounded XY, reason, and a target-mesh triangle/witness if one exists within 3 px. Confidence values are method-specific scores, not calibrated probabilities. `visible` on a proposal means it emitted a coordinate. A triangle hit only locates that pixel on the candidate surface and is **not** evidence of correct depth or feature identity. A `null` witness is not a 3D constraint. IDs and coordinates live in the 448-pixel frames; one can rasterize the bundled mesh with `world_to_view`, then apply `pixels_per_unit` and `pixel_offset`, and scale from camera size to 448. Image X is right, Y down, greater view Z is nearer; array pixel `(x,y)` is sampled at raster coordinate `(x+.5,y+.5)`.
3. `verification.json` checks camera projection and barycentric reconstruction against the supplied meshes. Use the exact-3D paired cases to test loss/regularization, per-part or local transforms, and rejection without relying on photo-derived pseudo-depth. Feed `fit` points only into any optimization and score `hold` independently. Start with identity on clean controls; assess held-out reprojection, geometry drift, new triangle inversions/degeneracy and visibility mistakes before any production trial. The saved results demonstrate limits for autonomous matching; they do not qualify automatic edits.
