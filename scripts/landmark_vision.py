# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Experimental landmark proposals. These routines never receive a target annotation."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter


def distance(a, b):
    return np.linalg.norm(np.subtract(a, b), axis=-1)


def proposal(xy=None, confidence=0, reason="", **evidence):
    return {
        "xy": None if xy is None else np.asarray(xy).round(3).tolist(),
        "confidence": round(float(confidence), 5),
        "visibility": "uncertain" if xy is None else "visible",
        "reason": reason,
        **evidence,
    }


class Frame:
    def __init__(self, rgba):
        self.mask = rgba[:, :, 3] >= 128
        alpha = rgba[:, :, 3:4] / 255
        self.rgb = (rgba[:, :, :3] * alpha + 38 * (1 - alpha)).astype("uint8")
        y, x = self.mask.nonzero()
        self.origin = np.array([x.min(), y.min()])
        self.span = np.maximum([x.max() - x.min(), y.max() - y.min()], 1)
        self.inside = distance_transform_edt(self.mask)
        self.outside = distance_transform_edt(~self.mask)


def frame_prior(source, target, point):
    return target.origin + (point - source.origin) / source.span * target.span


def contour_points(mask):
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [contour[:, 0, :] for contour in contours if len(contour) >= 20]


def peaks(score, limit=600):
    y, x = np.nonzero((score > 0) & (score == maximum_filter(score, size=7)))
    order = np.argsort(-score[y, x], kind="stable")[:limit]
    return np.column_stack([x[order], y[order]]), score[y[order], x[order]]


def contour_extrema(frame):
    points = []
    for contour in contour_points(frame.mask):
        directions = np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)])
        points.extend(contour[np.argmax(contour @ directions, axis=0)])
    xy = np.unique(np.asarray(points).reshape(-1, 2), axis=0)
    return xy, np.ones(len(xy))


def saliency(frame):
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY).astype("float32") / 255
    interior = np.zeros_like(gray)
    for scale in (1.5, 3, 6):
        response = cv2.cornerMinEigenVal(gaussian_filter(gray, scale), 5) * scale**2
        interior += np.minimum(response / max(float(np.quantile(response[frame.mask], .99)), 1e-6), 1) / 3
    interior[frame.inside < 4] = 0
    curvature = np.zeros_like(gray)
    for contour in contour_points(frame.mask):
        x, y = contour.T
        for arc in (5, 11, 21):
            before = np.roll(contour, arc, axis=0) - contour
            after = np.roll(contour, -arc, axis=0) - contour
            denom = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
            cosine = (before * after).sum(axis=1) / np.maximum(denom, 1)
            curvature[y, x] += (1 + cosine.clip(-1, 1)) / 6
    return peaks(curvature), peaks(interior)


def classical(source, target, queries, method):
    if method == "contour":
        boundary = contour_extrema(target)
        interior = (np.empty((0, 2)), np.empty(0))
    else:
        boundary, interior = saliency(target)
    results = {}
    for key, point, kind in queries:
        xy, strength = boundary if kind == "boundary" else interior
        if not len(xy):
            results[key] = proposal(reason="no candidate in feature class")
            continue
        delta = distance(xy, frame_prior(source, target, point))
        rank = strength - delta / 24
        best = int(rank.argmax())
        if delta[best] > 42:
            results[key] = proposal(reason="no nearby supported feature")
            continue
        confidence = strength[best] * np.exp(-delta[best] / 36)
        results[key] = proposal(xy[best], confidence, "frame prior and target feature response")
    return results


class Vision:
    def __init__(self, method, checkpoint, device, size):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.size = size
        torch.set_num_threads(4)
        if device == "cuda":
            if not torch.version.hip or not torch.cuda.is_available():
                raise RuntimeError("The GPU pass requires the Bark & Bake ROCm runtime.")
            free, total = torch.cuda.mem_get_info()
            if free < 7 * 1024**3:
                raise RuntimeError("Insufficient GPU headroom for the bounded landmark worker.")
            torch.cuda.set_per_process_memory_fraction(min(.45, (free - 2 * 1024**3) / total))
        if method == "grounding":
            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                checkpoint, local_files_only=True, disable_custom_kernels=True
            )
        else:
            self.processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
            self.model = AutoModel.from_pretrained(checkpoint, local_files_only=True, attn_implementation="eager")
        self.model = self.model.to(device).eval()
        self.cache = {}

    def encode(self, frame, cache=False):
        torch = self.torch
        key = frame.rgb.tobytes() if cache else None
        if key is not None and key in self.cache:
            return self.cache[key].to(self.device)
        with torch.inference_mode():
            inputs = self.processor(
                frame.rgb, do_resize=False, do_center_crop=False, return_tensors="pt"
            ).to(self.device)
            features = self.model(**inputs).last_hidden_state[0, 1:]
            patch = self.model.config.patch_size
            grid = features.reshape(self.size // patch, self.size // patch, -1).permute(2, 0, 1)[None]
        if key is not None:
            self.cache[key] = grid.cpu()
        return grid

    def sample(self, grid, xy):
        functional = self.torch.nn.functional
        pos = self.torch.as_tensor(xy, dtype=grid.dtype, device=self.device)
        pos = (2 * (pos + .5) / self.size - 1)[None, None, :, :]
        rows = functional.grid_sample(grid, pos, padding_mode="border", align_corners=False)[0, :, 0, :].T
        return functional.normalize(rows, dim=1)

    def dino(self, source, target, queries):
        torch = self.torch
        src = self.encode(source, cache=True)
        dst = self.encode(target)
        outputs, hybrid = {}, {}
        y, x = np.nonzero(target.outside[::4, ::4] <= 2)
        grid = np.column_stack((4 * x, 4 * y))
        if not len(grid) or not queries:
            return outputs, hybrid
        points = np.stack([point for _, point, _ in queries])
        with torch.inference_mode():
            similarities = (self.sample(src, points) @ self.sample(dst, grid).T).cpu().numpy()
            for (key, point, kind), similarity in zip(queries, similarities):
                best = int(similarity.argmax())
                xy = grid[best]
                outputs[key] = proposal(xy, similarity[best], "DINOv2 cosine")
                prior = frame_prior(source, target, point)
                drift = distance(grid, prior)
                gx, gy = grid.T
                band = (target.inside[gy, gx] <= 11 if kind == "boundary" else target.inside[gy, gx] > 2)
                valid = band & (drift <= max(36, target.span.max() * .24))
                if not valid.any():
                    hybrid[key] = proposal(reason="no compatible target support")
                    continue
                rank = np.where(valid, similarity - .0012 * drift, -np.inf)
                best = int(rank.argmax())
                xy = grid[best]
                competitors = valid & (distance(grid, xy) >= 25)
                margin = float(rank[best] - rank[competitors].max()) if competitors.any() else 1.
                sx0, sy0 = np.maximum(0, np.floor(point - 52).astype(int))
                sx1, sy1 = np.minimum(self.size, np.ceil(point + 53).astype(int))
                sy, sx = np.nonzero(source.outside[sy0:sy1:4, sx0:sx1:4] <= 2)
                inverse_grid = np.column_stack((sx0 + 4 * sx, sy0 + 4 * sy))
                if not len(inverse_grid):
                    hybrid[key] = proposal(reason="no supported inverse neighborhood")
                    continue
                reverse = self.sample(dst, [xy]) @ self.sample(src, inverse_grid).T
                cycle_error = float(distance(point, inverse_grid[int(reverse.argmax())]))
                evidence = {"cosine": float(similarity[best]), "margin": margin, "cycle_error_px": cycle_error}
                if similarity[best] < .46 or margin < .015 or cycle_error > 18:
                    hybrid[key] = proposal(reason="ambiguous descriptor or reverse match", **evidence)
                else:
                    hybrid[key] = proposal(xy, similarity[best], "DINOv2 with deterministic gates", **evidence)
        return outputs, hybrid

    def lightglue(self, source, target, queries):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor([source.rgb, target.rgb], do_resize=False, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            rows = self.processor.post_process_keypoint_matching(
                outputs, [[source.mask.shape, target.mask.shape]], threshold=.2
            )[0]
        a, b, scores = [rows[key].cpu().numpy() for key in ("keypoints0", "keypoints1", "matching_scores")]
        ax, ay = np.clip(np.rint(a).astype(int), 0, self.size - 1).T
        bx, by = np.clip(np.rint(b).astype(int), 0, self.size - 1).T
        foreground = (source.outside[ay, ax] <= 2) & (target.outside[by, bx] <= 2)
        a, b, scores = a[foreground], b[foreground], scores[foreground]
        result = {}
        for key, point, _ in queries:
            delta = distance(a, point)
            if not len(delta) or delta.min() > 32:
                result[key] = proposal(reason="no nearby foreground SuperPoint match")
                continue
            index = int(np.argmax(np.where(delta <= 32, scores - delta / 38, -np.inf)))
            xy = b[index] + (point - a[index])
            result[key] = proposal(xy, scores[index], "local SuperPoint displacement",
                                   source_keypoint=a[index].tolist(), target_keypoint=b[index].tolist())
        return result, {"source_xy": a.tolist(), "target_xy": b.tolist(), "scores": scores.tolist()}

    def ground(self, frame, labels):
        torch = self.torch
        # One phrase per feature; use its token span to avoid assigning a larger
        # part box to several IDs through a shared token such as "left".
        phrases = [phrase.lower().rstrip(".") for _, phrase in labels]
        text = ". ".join(phrases) + "."
        with torch.inference_mode():
            inputs = self.processor(images=frame.rgb, text=text, return_tensors="pt").to(self.device)
            output = self.model(**inputs)
        encoding = self.processor.tokenizer(text, return_offsets_mapping=True)
        offsets = encoding["offset_mapping"]
        confidence = output.logits[0].sigmoid().cpu().numpy()
        boxes = output.pred_boxes[0].cpu().numpy() * self.size
        result = {}
        start = 0
        for (key, _), phrase in zip(labels, phrases):
            stop = start + len(phrase)
            token_ids = [i for i, (a, b) in enumerate(offsets) if start <= a < b <= stop]
            start = stop + 2
            scores = confidence[:, token_ids].mean(axis=1)
            eligible = (boxes[:, 2] * boxes[:, 3] <= .16 * self.size**2)
            ranked = np.where(eligible, scores, -1)
            index = int(ranked.argmax())
            if ranked[index] < .22:
                result[key] = proposal(reason="no sufficiently local grounded box")
            else:
                result[key] = proposal(boxes[index, :2], scores[index], "grounded box center",
                                       box_cxcywh=boxes[index].round(3).tolist())
        return result
