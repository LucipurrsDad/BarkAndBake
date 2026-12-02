# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Translate trellis.cpp v0.8.1 stage and sampler messages into UI progress."""

import re


STAGE = re.compile(rb"^\[([1-7])/[67]\] (.*)")
STEP = re.compile(rb"^\[flow\] \[[.#]+\]\s+(\d{1,4})/(\d{1,4})\b")
MAX_LINE = 4096


class NativeProgress:
    def __init__(self, textured, update):
        self.textured = textured
        self.update = update
        self.stage = 0
        self.fraction = 0.0
        self.pending = b""
        self.passes = []
        self.sampling = None

    def _show(self, fraction, description):
        fraction = round(fraction, 4)
        if fraction >= self.fraction:
            self.fraction = fraction
            self.update(fraction, description)

    def _stage(self, stage, detail):
        if stage <= self.stage:
            return
        self.stage = stage
        self.sampling = None
        self.passes = []
        if stage == 3:
            self.passes = [(.20, .32, "Sample sparse structure", "Decode sparse structure")]
        elif stage == 4:
            end = .64 if self.textured else .76
            if b"cascade" in detail:
                middle = .43 if self.textured else .49
                self.passes = [
                    (.34, middle, "Sample coarse geometry", "Prepare the high-resolution shape grid"),
                    (middle + .01, end, "Refine high-resolution geometry", "Prepare to decode geometry"),
                ]
            else:
                self.passes = [(.34, end, "Sample geometry", "Prepare to decode geometry")]
        elif stage == 6:
            self.passes = [(.70, .83, "Sample PBR materials", "Decode PBR materials")]
        if self.passes:
            start, _, label, _ = self.passes[0]
            self._show(start, label)
        else:
            fraction, label = {
                1: (.09, "Prepare reference and background"),
                2: (.14, "Encode image features"),
                5: (.67 if self.textured else .80, "Decode the triangle mesh"),
                7: (.85, "Remesh and simplify") if self.textured else (.88, "Export geometry"),
            }[stage]
            self._show(fraction, label)

    def _line(self, line):
        line = line.strip()
        if match := STAGE.match(line):
            self._stage(int(match[1]), match[2])
        elif match := STEP.match(line):
            step, total = map(int, match.groups())
            if total == 0 or step > total:
                return
            if step == 0 and self.sampling is None and self.passes:
                self.sampling = self.passes.pop(0)
            if self.sampling:
                start, end, label, following = self.sampling
                self._show(start + (end - start) * step / total, f"{label} · step {step}/{total}")
                if step == total:
                    self._show(end, following)
                    self.sampling = None
        elif self.stage == 7 and self.textured:
            if line.startswith(b"normal map: BVH"):
                self._show(.87, "Prepare the dense surface for normal baking")
            elif line.startswith(b"uv_bake:") and b"components" in line:
                self._show(.88, "Unwrap UVs and bake the atlas")
            elif line.startswith(b"surface recovery: direct="):
                self._show(.89, "Bake surface normals and finish material maps")
            elif line.startswith((b"uv_bake: atlas", b"uv_chart_project: atlas", b"uv_box_project: atlas")):
                self._show(.90, "Encode textures and write the GLB")

    def feed(self, block):
        lines = (self.pending + block).replace(b"\r", b"\n").split(b"\n")
        self.pending = lines.pop()[-MAX_LINE:]
        for line in lines:
            if len(line) <= MAX_LINE:
                self._line(line)
