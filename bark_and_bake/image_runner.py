# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Image inference inside the existing isolated, GPU-exclusive worker scope."""

from contextlib import contextmanager
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from bark_and_bake.guarded_job import read_record
from bark_and_bake.image_attention import install_z_image_attention
from bark_and_bake.image_models import ImageModelLibrary, validate_settings
from bark_and_bake.native_runner import amd_counter, vram_admission_error
from hy3dpaint.host_memory import GIB, MIB, HostBudget, ResourceLimit, gpu_allocator_budget, gpu_limits, host_sample
from hy3dpaint.residency import write_json


@contextmanager
def sample_resources(host, counter, reserve, trace):
    done = Event()
    before = host_sample()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    stats = {"gpu_baseline_bytes": int(counter.read_text()), "host_swap_baseline_bytes": before.swap_used,
             "adapter_total_bytes": total, "desktop_reserve_bytes": reserve}

    def sample():
        device = int(counter.read_text())
        current = host_sample()
        readings = {
            "peak_adapter_vram_bytes": device,
            "peak_worker_cgroup_bytes": host.usage(),
            "peak_worker_resident_bytes": host.resident(),
            "peak_worker_swap_bytes": int((host.scope / "memory.swap.current").read_text()),
            "peak_host_ram_used_bytes": current.total - current.available,
            "peak_host_swap_bytes": current.swap_used,
        }
        for name, amount in readings.items():
            stats[name] = max(amount, stats.get(name, 0))
        if total - device < reserve:
            stats["desktop_reserve_breached"] = True
            (host.control / "abort").touch()

    def watch():
        next_log = monotonic()
        while not done.wait(.25):
            try:
                sample()
                if monotonic() >= next_log or stats.get("desktop_reserve_breached"):
                    write_json(trace, {"kind": "image worker peaks", **stats})
                    next_log = monotonic() + 2
            except OSError:
                (host.control / "abort").touch()
                return

    sample()
    monitor = Thread(target=watch, daemon=True)
    monitor.start()
    try:
        yield stats
    finally:
        done.set()
        monitor.join()
        sample()
        write_json(trace, {"kind": "image worker peaks", **stats})


def stream_transformer(component_cls, folder, dtype, device):
    """Read native safetensors on demand, without casting or copying a whole checkpoint."""
    from accelerate import init_empty_weights
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook
    from accelerate.utils import OffloadedWeightsLoader
    from safetensors import safe_open

    config = component_cls.load_config(folder)
    with init_empty_weights():
        transformer = component_cls.from_config(config).eval()
    indices = list(folder.glob("*.safetensors.index.json"))
    if indices:
        weights = read_record(indices[0], 16 * MIB)["weight_map"]
    else:
        path, = folder.glob("*.safetensors")
        with safe_open(path, framework="pt", device="cpu") as archive:
            weights = dict.fromkeys(archive.keys(), path.name)
    params = dict(transformer.named_parameters())
    if not params.keys() <= weights.keys():
        first = next(iter(params.keys() - weights.keys()))
        raise ValueError(f"The streamed transformer checkpoint is missing {first}.")
    keep_fp32 = set(transformer._keep_in_fp32_modules or ())
    index = {}
    for name, param in params.items():
        if param.is_floating_point() and not keep_fp32.intersection(name.split(".")):
            param.data = param.data.to(dtype=dtype)
        index[name] = {"safetensors_file": str(folder / weights[name]), "weight_name": name,
                       "dtype": str(param.dtype).removeprefix("torch.")}
    loader = OffloadedWeightsLoader(index=index, device="cpu")
    add_hook_to_module(transformer, AlignDevicesHook(execution_device=device, io_same_device=True))
    attach_align_device_hook(transformer, execution_device=device, offload=True, weights_map=loader,
                             preload_module_classes=transformer._no_split_modules)
    return transformer


def load_pipeline(model, settings, dtype, device, progress):
    import diffusers
    from diffusers.hooks import apply_group_offloading

    cls = getattr(diffusers, model.profile.pipeline)
    options = dict(torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True, local_files_only=True)
    offload = settings["offload"]
    supplied = {}
    if offload == "disk":
        # The encoder is CPU-backed. The larger diffusion transformer is read
        # block by block from the immutable source safetensors on every pass.
        index = read_record(model.path / "model_index.json", 256 * 1024)
        for name in ("transformer", "text_encoder"):
            progress(.08, f"Preparing {name} for streamed offload")
            module, kind = index[name]
            component_cls = getattr(importlib.import_module(module), kind)
            if name == "transformer":
                component = stream_transformer(component_cls, model.path / name, dtype, device)
            else:
                component = component_cls.from_pretrained(
                    model.path / name, **options, attn_implementation="sdpa").eval()
                apply_group_offloading(component, onload_device=device, offload_type="leaf_level")
            supplied[name] = component
    pipeline = cls.from_pretrained(model.path, **options, **supplied)
    if offload == "model":
        pipeline.enable_model_cpu_offload(device=device)
    elif offload == "blocks":
        pipeline.enable_group_offload(onload_device=device, offload_type="block_level", num_blocks_per_group=1,
                                      exclude_modules=["vae"])
    if offload in ("blocks", "disk") and settings["vae_device"] == "gpu":
        # Its encode/decode entry points are not regular model forwards.
        pipeline.vae.to(device)
    if settings["tiled_vae"]:
        pipeline.vae.enable_tiling()
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def generate(folder, host):
    import torch

    started = monotonic()
    request = read_record(folder / "request.json", 256 * 1024)
    model = ImageModelLibrary(Path(request["library"])).model(request["model"])
    profile = model.profile
    source_file = folder / "source.png"
    source = None
    if source_file.is_file():
        with Image.open(source_file) as image:
            source = image.convert("RGB")
    # The frontend has already picked the seed. Validate again without rolling it.
    requested = request["settings"]
    settings = validate_settings(profile, {**requested, "randomize": False}, has_image=source is not None)
    settings["randomize"] = requested["randomize"]
    counter = amd_counter()
    reserve, manual_cap = gpu_limits()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    free = total - int(counter.read_text())
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ResourceLimit("Image inference needs one visible AMD adapter and a native ROCm PyTorch runtime.")
    if settings["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise ResourceLimit("This adapter/runtime does not support requested BF16.")
    requested_area = settings["width"] * settings["height"]
    device = torch.device("cuda:0")
    if abs(torch.cuda.get_device_properties(device).total_memory - total) > 512 * MIB:
        raise ResourceLimit("Selected ROCm adapter does not match the AMD PCI VRAM counter.")
    budget = min(gpu_allocator_budget(free, reserve, manual_cap), torch.cuda.get_device_properties(device).total_memory)
    # Leave space for attention, VAE and externally allocated HIP buffers. These are
    # admission estimates; the allocator and shared watchdog remain the hard limits.
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[settings["precision"]]
    components = model.component_bytes
    if settings["precision"] == "fp32":
        components = {name: size * 2 for name, size in components.items()}
    activation = int((1.3 + 1.45 * requested_area / 1024**2) * GIB)
    if source is not None:
        activation += GIB
    minimum = max(components.values()) + activation if settings["offload"] == "model" else 2 * GIB + activation
    if budget < minimum:
        raise ResourceLimit(vram_admission_error(counter, total, free, minimum + 1536 * MIB, reserve)
                            + f" Allocator budget: {budget // MIB:,} MiB. Try block offload or explicitly change resolution.")
    if settings["offload"] == "disk":
        needed_ram = components["text_encoder"] + 6 * GIB
    else:
        needed_ram = sum(components.values()) + 3 * GIB
    available = host.safe_budget(host_sample())
    if needed_ram > available:
        raise ResourceLimit(f"{profile.name} estimates {needed_ram / GIB:.1f} GiB worker RAM with "
                            f"{settings['offload']} offload; {available / GIB:.1f} GiB is admitted after the desktop reserve. "
                            "No model, precision, steps or size were changed.")
    torch.cuda.set_per_process_memory_fraction(budget / torch.cuda.get_device_properties(device).total_memory, device)
    if not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled():
        raise ResourceLimit("The ROCm runtime must provide PyTorch SDPA attention.")
    if profile.pipeline == "ZImagePipeline":
        install_z_image_attention()

    def progress(fraction, description):
        host.check(lambda: False, torch.cuda.empty_cache, lambda _state, note: print(note, flush=True))
        write_json(folder / "progress.json", {"fraction": fraction, "description": description})

    def step(_pipe, index, _timestep, _tensors):
        count = index + 1
        progress(.2 + .7 * (count / settings["steps"]), f"Diffusion {count}/{settings['steps']}")
        return {}

    prompt = settings["prompt"]
    if settings["asset_mode"] and settings["asset_prompt"]:
        prompt += "\n\n" + settings["asset_prompt"]
    with sample_resources(host, counter, reserve, folder / "memory.json") as stats, torch.inference_mode():
        progress(.04, f"Loading {profile.name} · {settings['precision']} · {settings['offload']} offload")
        pipe = load_pipeline(model, settings, dtype, device, progress)
        progress(.18, "Encoding the prompt and preparing the native-resolution image")
        kwargs = dict(
            prompt=prompt, height=settings["height"], width=settings["width"], num_inference_steps=settings["steps"],
            generator=torch.Generator("cpu").manual_seed(settings["seed"]), callback_on_step_end=step,
            callback_on_step_end_tensor_inputs=[],
        )
        kwargs[profile.guidance_arg or "guidance_scale"] = settings["guidance"]
        if profile.negative:
            kwargs["negative_prompt"] = settings["negative_prompt"] or (" " if settings["guidance"] > 1 else None)
        if source is not None:
            kwargs["image"] = source
        kwargs.update({name: settings[name] for name in profile.advanced})
        decode_started = False

        def before_decode(_module, _args):
            nonlocal decode_started
            if not decode_started:
                decode_started = True
                torch.cuda.empty_cache()
                progress(.92, "Decoding pixels with the VAE" + (" · tiled" if settings["tiled_vae"] else ""))

        if settings["vae_device"] == "cpu":
            latents = pipe(**kwargs, output_type="latent").images.to("cpu")
            vae, processor = pipe.vae, pipe.image_processor
            pipe.remove_all_hooks()
            del pipe
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            progress(.92, "Decoding the native image on CPU" + (" · tiled" if settings["tiled_vae"] else ""))
            vae.to("cpu")
            latents = (latents.to(vae.dtype) / vae.config.scaling_factor) + vae.config.shift_factor
            image, = processor.postprocess(vae.decode(latents, return_dict=False)[0], output_type="pil")
        else:
            decode_hook = pipe.vae.decoder.register_forward_pre_hook(before_decode)
            try:
                image, = pipe(**kwargs).images
                torch.cuda.synchronize()
            finally:
                decode_hook.remove()
        if image.size != (settings["width"], settings["height"]):
            raise RuntimeError(f"Pipeline returned {image.size[0]}×{image.size[1]} instead of the requested size.")
        stats["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
        stats["peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved()
        progress(.95, "Saving the PNG; releasing the inference worker")
    report = {
        "source": "generated", "model": model.key, "profile": model.profile_key, "official_model": profile.repository,
        "revision": model.revision, "prompt": prompt, "settings": settings, "native_resolution": list(image.size),
        "input_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest() if source is not None else None,
        "runtime": {"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(),
                    "pci": counter.parent.name},
        "seconds": round(monotonic() - started, 3), "resources": stats,
    }
    png_info = PngInfo()
    png_info.add_itxt("bark-and-bake", json.dumps(report, ensure_ascii=False))
    image.save(folder / "reference.png", pnginfo=png_info)
    write_json(folder / "image-report.json", report)


def main(folder):
    host = HostBudget()
    host.start()
    try:
        generate(folder, host)
        write_json(folder / "response.json", {"result": ["reference.png"]})
    except Exception as error:
        write_json(folder / "response.json", {"error": str(error) or type(error).__name__})
        raise
    finally:
        host.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
