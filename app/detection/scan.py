"""Every place on an image scored, and one proposal kept per object."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import pooled_at

POINTS_PER_BLOCK = 20000        # snippet places described at once


@dataclass
class Proposal:
    image: object               # the project's ImageData
    x: float                    # original pixels, 0 at the left edge
    y: float
    class_name: str
    score: float                # how sure that something is there (0..1)
    class_score: float          # how sure of the class, given something is


def default_step(spec) -> float:
    """Places a sixth of a snippet apart (in resampled pixels)."""
    return max(4.0, spec.pixels / 6.0)


def grid_probabilities(torch, detector, prepared, step: float | None = None):
    """(xs, ys, probs): places every ``step`` resampled pixels and the
    head's probabilities at each, probs[row, column, output]."""
    step = step or default_step(detector.spec)
    height, width = prepared.shape
    xs = np.arange(step / 2.0, width, step)
    ys = np.arange(step / 2.0, height, step)
    outputs = len(detector.classes) + 1
    probs = np.empty((len(ys), len(xs), outputs), np.float32)
    rows = max(1, POINTS_PER_BLOCK // max(1, len(xs)))
    for r0 in range(0, len(ys), rows):
        r1 = min(len(ys), r0 + rows)
        gy, gx = np.meshgrid(ys[r0:r1], xs, indexing="ij")
        found = pooled_at(prepared.cells, detector.spec.pixels,
                          gx.ravel(), gy.ravel())
        probs[r0:r1] = detector.probabilities(torch, found).reshape(
            r1 - r0, len(xs), outputs)
    return xs, ys, probs


def find_objects(torch, detector, prepared, threshold: float = 0.5,
                 step: float | None = None,
                 spacing: float | None = None) -> list[Proposal]:
    """The objects on one image: the places where the head is surest that
    something (not background) is there, at least ``threshold`` sure and
    no two within ``spacing`` resampled pixels (half a snippet unless
    given) - one proposal for one object."""
    spec = detector.spec
    step = step or default_step(spec)
    spacing = spacing or spec.pixels / 2.0
    xs, ys, probs = grid_probabilities(torch, detector, prepared, step)
    objectness = 1.0 - probs[..., 0]
    padded = np.pad(objectness, 1, constant_values=-1.0)
    around = sliding_window_view(padded, (3, 3)).max(axis=(2, 3))
    rows, columns = np.nonzero((objectness >= around)
                               & (objectness >= threshold))
    order = np.argsort(objectness[rows, columns])[::-1]
    kept: list[tuple[float, float]] = []
    proposals = []
    for i in order:
        r, c = rows[i], columns[i]
        r0, r1 = max(0, r - 1), min(len(ys), r + 2)
        c0, c1 = max(0, c - 1), min(len(xs), c + 2)
        weight = np.clip(objectness[r0:r1, c0:c1], 0.0, None)
        gy, gx = np.meshgrid(ys[r0:r1], xs[c0:c1], indexing="ij")
        total = weight.sum()
        x = float((weight * gx).sum() / total) if total > 0 else xs[c]
        y = float((weight * gy).sum() / total) if total > 0 else ys[r]
        if any((x - kx) ** 2 + (y - ky) ** 2 < spacing ** 2 for kx, ky in kept):
            continue
        kept.append((x, y))
        score = float(objectness[r, c])
        best = int(np.argmax(probs[r, c, 1:]))
        proposals.append(Proposal(
            prepared.image, x / prepared.fx, y / prepared.fy,
            detector.classes[best], score,
            float(probs[r, c, 1 + best] / score) if score > 0 else 0.0))
    return proposals
