# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Independent analytical sparse-ray allocation and reconstruction."""

import numpy as np


def offset_windows(shape, dy, dx):
    height, width = shape
    return (np.s_[max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)],
            np.s_[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)])


def allocate_rays(face, points, normals, blocker, priority, *, adaptive):
    valid = face >= 0
    y, x = np.nonzero(valid)
    counts = np.zeros(face.shape, np.uint8)
    if not len(x):
        return counts
    # Favor a repeatable quarter-grid but spread any replacement samples.
    pattern = ((x + 3 * y) & 1) + 2 * (y & 1)
    noise = ((17 * x + 43 * y + 3 * x * y) % 127) / 127
    order = np.argsort(pattern + .5 * noise)
    budget = 2 * len(x)
    whole, remainder = divmod(budget, 8)
    count = whole + bool(remainder)
    if adaptive:
        edges = np.zeros(face.shape, float)
        depth = np.nan_to_num(points[..., 2])
        lit = blocker < 0
        for dy, dx in ((0, 1), (1, 0)):
            a, b = offset_windows(face.shape, dy, dx)
            geometric = (abs(depth[a] - depth[b]) > .026)
            geometric |= (normals[a] * normals[b]).sum(axis=-1) < .90
            change = np.where(valid[a] & valid[b], geometric | (lit[a] != lit[b]), valid[a] != valid[b])
            edges[a] += change
            edges[b] += change
        keep = order[:(count + 1) // 2]
        score = edges[y, x] + 1.75 * priority[y, x] + .35 * noise
        score[keep] = -np.inf
        order = np.r_[keep, np.argsort(-score)[:count - len(keep)]]
    selected = order[:count]
    counts[y[selected], x[selected]] = 8
    if remainder:
        counts[y[selected[-1]], x[selected[-1]]] = remainder
    return counts


def reconstruct(buffers, charts, *, guided):
    """Interpolate AO with local depth, normals, chart and direct-visibility checks."""
    face = buffers["face"]
    valid = face >= 0
    anchors = buffers["anchors"][..., 0]
    sampled = np.isfinite(anchors)
    counts = buffers["sample_counts"]
    ao = np.nan_to_num(anchors)
    depth = np.nan_to_num(buffers["points"][..., 2])
    normal = buffers["normal"]
    shadow = buffers["blocker"] >= 0
    chart = np.where(valid, charts[np.maximum(face, 0)], -1)
    total = np.zeros(face.shape, float)
    weighted = np.zeros(face.shape, float)
    nearest = np.full(face.shape, np.inf)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            distance2 = dx * dx + dy * dy
            if distance2 > 25:
                continue
            a, b = offset_windows(face.shape, dy, dx)
            eligible = valid[a] & sampled[b]
            if not guided:
                choose = eligible & (distance2 < nearest[a])
                weighted[a][choose] = ao[b][choose]
                nearest[a][choose] = distance2
                continue
            delta = abs(depth[a] - depth[b])
            agreement = (normal[a] * normal[b]).sum(axis=-1)
            eligible &= (delta < .055) & (agreement >= .86) & (chart[a] == chart[b]) & (shadow[a] == shadow[b])
            # Confidence is lower when local AO has high Bernoulli variance.
            variance = ((ao[b] * (1 - ao[b])) + .10) / np.maximum(counts[b], 1)
            weight = (np.exp(-distance2 / 9 - (delta / .027)**2) * agreement.clip(0, 1)**8
                      * eligible / (1 + 26 * variance))
            total[a] += weight
            weighted[a] += weight * ao[b]
    if guided:
        estimate = np.divide(weighted, total, out=np.zeros_like(total), where=total > 1e-6)
        confidence = total / (total + .45)
    else:
        estimate = weighted
        confidence = np.isfinite(nearest).astype(float)
    estimate[sampled] = anchors[sampled]
    confidence[sampled] = (counts[sampled] / 8).clip(0, 1)
    return estimate, confidence
