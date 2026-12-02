# Public source status

**Build stage:** Model Lab on port 7872 serves the experimental TRELLIS.2 Surface Detail preset, alongside the existing sampling slider and 4K presets. The desktop launcher uses the separate patched CLI only when Surface Detail is enabled.

## Completed

- Added a how-to guide and the runnable straight-alpha PNG helper.
- Added the reference, landmark, and ray reports, plus independent landmark and ray math and the Linux supervisor source.
- Implemented typed generation and artifact interfaces, isolated Gradio sessions, a subprocess adapter for the existing guarded worker, original artwork, and the CPU regression suite.
- Recorded the existing production snapshot, settings and three fixed reference hashes for paired evaluation.
- Completed all three patched-frontend baseline generations. Each reimported with 160,000 textured triangles. The first independent-frontend generation acquired the shared lease after Arm A exited.
- Completed all three independent generations. Geometry, textures, coverage, prepared pixels and actual latent hashes matched in all three pairs. The repeated ten-view ROCm material projection passed.
- Verified lifecycle reclamation, named saves, Blender review and duplicate
  correction, 4K material reconstruction, cached previews, export reimport,
  browser preference reload, and the original full-screen animation.
- Checked the standalone source inventory and tested a clean Python
  environment without Torch. Kept private run evidence, model files, and
  the separately installed backend outside the publication tree.
- Published the standalone preview to `main`. Added the measured strict,
  recovered, and pre-inpaint unresolved UV coverage to the README and
  documented the separate recovery contributions in the validation report.
- Added an opt-in local Hunyuan checkpoint picker beside the backend label,
  using the existing guarded worker and separate shape/paint settings.
- Verified the draft's boot and actual stock checkpoint discovery in a
  separate CPU-only frontend. Ran all 15 CPU tests without starting inference.
- Reviewed open-weight candidates for the 16 GB AMD workflow, distinguishing
  installed controls, checkpoint compatibility, and unreleased native adapters.
- Checked stage-by-stage memory handling in the installed Hunyuan worker and
  pinned native CLI; recorded the active-stage limit in the model lab plan.
- Staged the standard Mini and both native Q8 families in an external models
  folder and verified all 16 pinned files. Added the backend menu, a separate
  launcher, model setup and checksum scripts, and guarded native adapters.
- Passed 19 CPU tests and confirmed the local launcher serves all four
  backend choices without opening a GPU device or submitting a worker.
- Fixed Gradio delivery of ray evidence and included it when reopening a save.
  Saved assets can also recover a uniquely renamed original textured GLB.
- Added a job-local Mini config translation and DINOv2 checkpoint load hook.
  Verified a real Mini ROCm shape run, GLB delivery, ray downloads and worker
  reclamation. The original checkpoint and installed runtime are unchanged.
- Moved generation notices into the frontend and verified a live Plasma
  `Notify` request with a 15-second timeout and `transient=false`.
- Passed all 22 CPU tests and replayed the preview response for two previously
  affected saved textured assets, including their ray-evidence files.
- Restored the original Assman dedication and turntable in the README, with
  the full demo linked through the existing v0.001 release.
- Confirmed Mini, Pixal3D and TRELLIS.2 textured runs and KDE notification
  retention in user testing. Recorded first visual observations and the
  native runs' sampled memory in the Model Lab guide.
- Removed the native alpha gate and let the workspace defer to automatic
  removal when the green key cannot form a matte. Verified an opaque sample
  through BiRefNet, TRELLIS.2 geometry export, and guarded worker reclamation.
- Set both native presets to 1024 geometry and PBR field with 4096 PNG atlases.
  Added a topology check for each native GLB that merges UV seams for analysis
  without editing the result. Passed 25 CPU tests and checked earlier raw and
  baked GLBs.
- Verified both 4K textured exports and worker reclamation on the built-in
  robot. Neither passed the watertight edge test: both had zero boundary
  edges, but TRELLIS.2 had 292 non-manifold edges and Pixal3D had 1,954.
- Reimported both GLBs in Blender, confirmed the edge counts, and reviewed
  front/rear overlays. TRELLIS.2 defects project mainly around the faceplate
  and lower body; Pixal3D's densest cluster is on the folded underside.
- Rechecked the seven upstream `trellis.cpp` v0.4.3 Radeon 8060S ROCm
  showcase GLBs with the same topology audit. All seven had zero boundary
  edges and 17–10,110 non-manifold edges. Found similar Pixal3D reports
  outside this ROCm runtime, but no matched ROCm topology comparison.
- Probed watertight TRELLIS.2 finishing on the existing robot without
  rerunning inference. Blender voxel remesh produced a closed geometry-only
  GLB in a 0.93 s remesh pass. Native tetrahedral remesh also produced clean
  edges, but its topology-preserving QEM took 190 s on this sample before
  baking. A faster 6.6 s simplifier reintroduced 426 non-manifold edges.
- Made the bounded Blender pass automatic for TRELLIS.2. Closed geometry is
  published only after validation, and the native 4K textured GLB is kept
  byte-for-byte. Replayed both shape-only and textured results under the
  worker guard: closing and validation took 1.8 s and 2.8 s, respectively.
  Passed 27 CPU tests, including save/reopen and rejected-remesh fallback.
- Replaced the stuck 9% native progress update with streamed CLI stages and
  sampler steps for both native engines. Verified 1024 cascade log replay and
  observed live shape, PBR, UV and Blender progress in a guarded TRELLIS.2
  smoke run.
- Added README and license-inventory credits for the Model Lab runtimes,
  upstream models, and pinned GGUF conversions. Clarified the separate
  DINOv3 terms and documented the source of the installed BiRefNet GGUF.
- Put TRELLIS.2 first and Hunyuan3D 2.1 second in Model Lab. The Hunyuan-only
  configuration keeps its existing default. All 29 CPU tests passed.
- Added a TRELLIS.2 textured sampling selector with 12 as the default and
  16 and 20 as options. Matched Assman runs with seed 1234 took 9:46, 12:23,
  and 15:03, respectively; all three returned verified closed geometry
  alongside the 4K bake. The 20-step result showed finer front-side detail.
- Added VRAM admission numbers and Linux per-app estimates to native startup
  errors after an otherwise viable run was blocked by open Blender viewports.
  Passed all 30 CPU tests.
- Updated the README to lead with the local bring-your-own-model workflow,
  with setup links, supported backends, and the upload-to-export steps.
- Reproduced a completed Hunyuan job hidden by a reclamation check after its
  scope exited. Allowed bounded desktop VRAM drift after scope removal and
  added specific cleanup diagnostics. The completed GLB was intact.
- Extended browser preferences to remember the backend, generation settings,
  and export options, with defaults for missing models and support for the
  earlier checkbox preferences.
- Added 24- and 28-step TRELLIS.2 textured sampling choices and extended CPU
  coverage of the API enum, restored preferences, and native job settings.
- Replaced the fixed step choices with an integer slider. Kept the browser
  preference key so existing selections carry forward. Covered the default,
  saved preferences, invalid counts, and native arguments at both limits.
  Passed all 33 CPU tests and verified that a browser reload restored 64.
- Added an opt-in TRELLIS.2-only path with a 450k face target, same-facing sparse
  PBR recovery, a geometry-derived normal map and reported pre-inpaint coverage.
  Built a separate ROCm CLI, passed three native controls and 35 app CPU tests,
  and validated the preset in an isolated frontend. Synthetic 4K bake and
  dense-mesh ray comparisons isolated promising improvements from capture.
- Restarted the Model Lab user service after the Hunyuan worker was idle.
  Closing the browser had left the previous service loaded. Verified the live
  checkbox appears for TRELLIS.2 and is wired to Generate textured.
- The user reported better detail and no noticeable slowdown. A matched
  reference, seed and 20-step pair retained 47% more triangles; saved worker
  times were 15:00 and 16:12. Prepared the source and MIT patch for publication.

## Next

- Repeat the matched TRELLIS.2 comparison on other references to measure
  timing and resource variability. Qualify higher capture resolution and true
  multi-view conditioning separately.
