# Local model library and evaluation plan

**Prepared as a separate draft.** The installed Bark & Bake Preview and any running jobs are independent of the model lab. The model picker has passed CPU checks; no alternative checkpoint has qualified for production. The comparison target is single-still or straight-alpha input, editable lossless 4K PBR, sensible geometry, validated GLB/Blender/Unreal handoffs, and guarded operation on a Radeon RX 9070 XT (16 GB) with 64 GB system RAM.

## Add your own compatible shape model

The frontend and engine are separate. The current **Hunyuan** adapter understands a [specific worker protocol](backend-interface.md). Its **Shape model** picker changes the shape checkpoint for the selected request; painting still uses the configured Hunyuan 2.1 PBR worker. Choosing a checkpoint won't load weights or affect another page's selection or a job already submitted.

Start the draft with `--model-library PATH` and a configured single-view Hunyuan worker. See [the connection options](application-install.md). Use a dedicated library outside the save and state directories. To test alongside another frontend, use a different port and separate save/state directories. For example, add these arguments to the draft's normal backend launch:

```sh
--model-library "$MODEL_LIBRARY" --port 7872 \
--save-dir "$MODEL_LAB_SAVES" --state-dir "$MODEL_LAB_STATE"
```

Put a trusted, compatible checkpoint directory into that library and click **Refresh models**:

```text
models/
├── My single-view experiment/
│   ├── config.yaml
│   └── model.fp16.ckpt
└── Another-model-family/
    └── single-view-shape/
        ├── config.yaml
        └── model.fp16.ckpt
```

Choose the relative folder under **Shape model**. **Configured default** keeps the launched backend's normal model path and subfolder. The app checks for both files and rechecks availability before starting a job; compatibility is verified by the worker on load. The picker doesn't download models, load arbitrary uploads, follow checkpoint aliases or symlinks, or turn other architectures into Hunyuan checkpoints. Use checkpoint/config pairs from sources you trust. This particular worker expects FP16 `.ckpt` plus `config.yaml`, rather than a standalone `.safetensors` or `.gguf`. The worker interprets `mv` anywhere in the model root as multi-view, so use library/model root names without that substring.

The model change uses the existing disposable worker and the same RAM limits, desktop GPU budget, shared lease, and cleanup checks. Even with a separate port, keep heavyweight tests sequential. The worker records the resolved shape checkpoint path and the configured paint model in the generation report.

## Which models to try

| Priority | Model | Why it fits | Evidence and compatibility |
| --- | --- | --- | --- |
| Production control | [Hunyuan3D 2.1 / Paint PBR 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Keep the current result quality, recovery masks, 4K maps and Unreal handoff as the baseline. | Six matched runs on the RX 9070 XT peaked at **11,482–12,654 MiB graphics-inclusive VRAM** with the patched worker. Upstream's quoted texture-generation demand is **21 GB**, so use the installed patched worker. Already installed. |
| First in-app experiment | [Hunyuan3D-2mini, standard single-view](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/main/hunyuan3d-dit-v2-mini) | Test a smaller shape checkpoint while holding the familiar paint stage fixed. Good candidate for quick shape iteration on characters and props. | Its published FP16 checkpoint is **3.82 GB on disk** versus **7.37 GB** for the stock 2.1 shape file. That's download size, not peak VRAM or proof of better throughput. Installed worker compatibility and mesh quality still require a shape-only smoke test. Start with standard Mini, not Fast, Turbo, or multi-view. |
| First alternative engine | [Pixal3D](https://github.com/TencentARC/Pixal3D) via [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1) | Pixel-aligned conditioning is worth testing for lettering, surface detail, trim and other visible details that drift in single-view generation. | Local native ROCm/Vulkan binaries and Q8 files already exist. Camera, PNG exporter and shared encoder smoke tests passed. Full generation, peak RAM/VRAM, and 4K production parity are unverified. Start with a pre-matted image and the native **1024 geometry / 1024 texture** candidate; use the port's own camera defaults. Requires a separate guarded adapter. |
| Second alternative engine | [TRELLIS.2 4B](https://github.com/microsoft/TRELLIS.2) via [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1) | A different geometry and PBR representation to compare on thin pieces, complex topology and occlusions. | The official Python implementation calls for **24 GB NVIDIA VRAM**, so it is not the first choice on this AMD desktop. Local native Q8 weights and binaries exist; the shared encoder is verified, not full generation. Start at **512** as a separate fit test, then try the 1024 profile if it fits. Requires a separate guarded adapter. |
| Optional rough draft | [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) | Useful as a fast placeholder/proportions baseline if quality iteration is the bottleneck. | Upstream quotes about **6 GB VRAM** for one image and documents CUDA, CPU and experimental MPS. AMD GPU compatibility is unverified. It provides UV textures and material estimates and is not a substitute for the checked 4K PBR workflow. Separate runtime, adapter and license review. |

[UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0) is worth revisiting for geometry refinement if a deliberately selected coarse mesh needs another pass; it isn't a replacement for texture painting, and its CUDA-oriented setup and ROCm fit are unqualified.

Do not copy Pixal3D/TRELLIS GGUFs into the Hunyuan library. An alternate architecture needs its own installed runtime and a guarded adapter that exposes capabilities and outputs. For the native route, verify explicit ROCm/Vulkan device selection, disable hidden CPU fallback, measure PCI VRAM and cgroup RAM under load, and verify reclamation before offering a browser control. Converted core GGUFs, shared vision encoders, and auxiliary checkpoints can carry different terms; keep them separate from the GPL frontend.

## What already moves between RAM and VRAM?

- **Installed Hunyuan:** automatic. The worker stages the shape and paint components, holds idle paint weights in system RAM, and returns the diffusion and RealESRGAN weights to RAM between GPU stages. The picker uses that same policy.
- **Native Pixal3D and TRELLIS.2 (`trellis.cpp`):** weights load and release by stage. [The pinned CLI source](https://github.com/pwilkin/trellis.cpp/blob/v0.8.1/src/trellis_cli.cpp) does this for the encoder, flows, and decoders. The active flow's weights and GPU intermediates still have to fit. The [native Pixal3D notes](https://github.com/pwilkin/trellis.cpp/blob/v0.8.1/docs/pixal3d/README.md#naf) identify the 1024 texture stage as the memory peak and document a smaller `--max-tokens` profile for 16 GB devices. Qualify that separately because it can change detail.
- **Official Python runtimes:** [Pixal3D](https://github.com/TencentARC/Pixal3D#inference) has an explicit `--low_vram` setting and lowers its default resolution from 1536 to 1024 when enabled. [TRELLIS.2's Python pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) stages modules by default, but the official NVIDIA memory requirement still applies to that supported runtime.

Ollama's split of a model across GPU and CPU is runtime-specific. The frontend cannot apply it to unrelated engines. For a native trial, keep the built-in staging, check the worst stage against desktop-inclusive VRAM and the host reserve, and label any smaller-token or lower-resolution run explicitly. Treat a stage that cannot fit as a failed profile rather than silently switching the pipeline to CPU.

## Smallest useful comparison

1. Reuse the same reviewed alpha and settings. First confirm that **Configured default** and the same installed 2.1 checkpoint opened through the picker both reach shape generation. Use a fixed seed and separate test saves.
2. Try the standard Mini on that same reference as **shape only**. Compare silhouette, hands/feet/accessories, thickness, triangles and failure/retry behavior from front, side and rear. Log wall time, peak graphics-inclusive VRAM, worker RAM, and cleanup. The same seed identifies a repeat within a model; different model architectures do not share the same initial latent.
3. Only paint candidates worth keeping. Compare **strict coverage, same-face recovery, targeted recovery, and unresolved before inpainting**, plus decoded PBR maps and Blender reimport. A larger atlas alone doesn't imply more authored texture detail.
4. Use the same source for Pixal3D and TRELLIS.2, but record their resolutions, camera, quantization, atlas settings, backend, device and seed as distinct profiles. Start with one subject per guarded trial; qualify the full workflow before treating either engine as a launcher option.
