# Public source status

**Build stage:** Published base Model Lab plus a local-only 4K native preset trial. Wait for user testing before publishing the trial.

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

## Next

- Test the 4K native presets locally on more references. Compare open edges,
  non-manifold edges, geometry fidelity and resource peaks before publication.
- Validate landmark or ray-driven correction on additional real assets with independent views before considering production integration.
- Broaden frontend preview testing to more ROCm configurations. Any future
  integrated backend distribution needs a separate license and asset review.
