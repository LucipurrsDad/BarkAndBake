# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Render a controlled production-reference comparison using guarded workers."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from bark_and_bake.guarded_job import read_record
from bark_and_bake.image_models import ImageModelLibrary, REFERENCE_PROMPT
from hy3dpaint.residency import write_json


SUBJECTS = {
    "vehicle": "An industrial mining rover with six individual rubber wheels, a rust-red riveted steel chassis, "
               "amber glass canopy, readable panel seams, and a short articulated cargo boom.",
    "humanoid": "A full-body adult science-fiction mechanic in a neutral stance, five-finger work gloves, "
                "visible boots, readable face and believable human proportions.",
    "creature": "A stylized stout mushroom creature, two independent arms and feet, lime cap with cream flecks, "
                "a grumpy expressive face, and a broad simple silhouette.",
    "organic-prop": "A clustered rootball with an irregular cracked oak core, four curling roots, "
                    "rough bark and small patches of olive moss, isolated as a prop.",
    "translucent": "A yellow-green translucent gelatin creature with wet specular glints, suspended grit, "
                   "internal air bubbles and a broad foot. True translucent jelly, not solid plastic.",
    "clothing": "A full-body trail explorer in neutral stance with an open waxed-canvas jacket, pleated pants, "
                "layered fabric, stitched seams, a shoulder satchel, buckles, and believable hanging straps.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--subject", action="append", choices=SUBJECTS)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, help="Use matched steps instead of each profile's quality default.")
    parser.add_argument("--seed", type=int, default=824613)
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    library = ImageModelLibrary(args.library)
    run = args.output.expanduser().resolve() / uuid4().hex[:12]
    run.mkdir(mode=0o700, parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    results = []
    for key in args.model:
        installed = library.model(key)
        if installed.profile.use == "edit":
            parser.error(f"{key} is edit-only. Use a separately recorded input/edit benchmark.")
        for subject in args.subject or SUBJECTS:
            job = run / key / subject
            job.mkdir(mode=0o700, parents=True)
            settings = dict(installed.profile.defaults(), prompt=SUBJECTS[subject], asset_mode=True,
                            asset_prompt=REFERENCE_PROMPT, width=args.size, height=args.size, seed=args.seed,
                            randomize=False, tiled_vae=args.tiled)
            if args.steps is not None:
                settings["steps"] = args.steps
            write_json(job / "request.json", {"library": str(library.root), "model": key, "settings": settings})
            receipt = job / "lifecycle.json"
            with (job / "worker.log").open("wb") as output:
                code = subprocess.run([
                    sys.executable, "-u", "-m", "scripts.watchdog", "--no-swap", "--reason",
                    f"Image benchmark · {key}/{subject}", "--lifecycle", str(receipt), "--",
                    sys.executable, "-u", "-m", "bark_and_bake.image_runner", str(job),
                ], env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            item = {"model": key, "subject": subject, "exit": code, "job": str(job.relative_to(run))}
            if (job / "image-report.json").is_file():
                item["report"] = read_record(job / "image-report.json", 256 * 1024)
            results.append(item)
            write_json(run / "results.json", results)
            print(f"{key}/{subject}: exit {code} · {job}", flush=True)
            if not receipt.is_file() or not read_record(receipt, 1024)["settled"]:
                raise SystemExit("Reclamation unverified. Stopping benchmark.")
            if code and not (job / "response.json").is_file():
                raise SystemExit("Supervisor stopped the benchmark before a result. See worker.log.")


if __name__ == "__main__":
    main()
