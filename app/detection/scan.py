"""Every place on an image scored, and one proposal kept per object.

The image is scored on a grid of places a sixth of a snippet apart, in
the resampled picture, tile by tile (SCAN_CORE pixels square, with the
picture round each its snippets need): the cost is the picture's area,
and the memory one tile's. Then the places the head is surest something
is at are kept, no two within half a snippet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import tile_cells
from .train import Stopped

SCAN_CORE = 2048                # a scan tile's square (resampled px)


@dataclass
class Proposal:
    image: object               # the Source (or anything with .path, .name)
    x: float                    # original pixels, 0 at the left edge
    y: float
    class_name: str
    score: float                # how sure that something is there (0..1)
    class_score: float          # how sure of the class, given something is


def default_step(spec) -> float:
    """Places a sixth of a snippet apart (in resampled pixels)."""
    return max(4.0, spec.pixels / 6.0)


def tile_rects(width: int, height: int,
               core: int = SCAN_CORE) -> list[tuple[int, int, int, int]]:
    """The scan's tiles of a resampled picture ``width`` x ``height``:
    (x0, y0, x1, y1), row by row."""
    columns = max(1, int(np.ceil(width / core)))
    rows = max(1, int(np.ceil(height / core)))
    return [(c * core, r * core, min(width, (c + 1) * core),
             min(height, (r + 1) * core))
            for r in range(rows) for c in range(columns)]


def grid_axes(reader, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The scan's places across and down the resampled picture."""
    return (np.arange(step / 2.0, reader.out_width, step),
            np.arange(step / 2.0, reader.out_height, step))


@dataclass
class TileGrid:
    """The grid places inside one tile and the head's probabilities at
    each: xs[c0:c1] across, ys[r0:r1] down, probs[row, column, output]."""
    c0: int
    c1: int
    r0: int
    r1: int
    probs: np.ndarray
    tile: object                # features.Tile, its picture kept if asked


def tile_grid(torch, trunk, detector, reader, rect, xs, ys,
              keep_rgb: bool = False) -> "TileGrid | None":
    """The head's probabilities at the places of the grid (xs, ys) inside
    ``rect`` (x0, y0, x1, y1). None where the tile holds no place, or no
    data (nothing is there to find)."""
    x0, y0, x1, y1 = rect
    c0, c1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1)
    r0, r1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1)
    if c1 <= c0 or r1 <= r0:
        return None
    size = detector.spec.pixels
    tile = tile_cells(torch, trunk, reader, x0, y0, x1, y1, size,
                      keep_rgb=keep_rgb)
    if tile is None:
        return None
    gx, gy = np.meshgrid(xs[c0:c1], ys[r0:r1])
    outputs = len(detector.classes) + 1
    probs = detector.probabilities(torch, tile.pooled(
        size, gx.ravel(), gy.ravel())).reshape(r1 - r0, c1 - c0, outputs)
    return TileGrid(int(c0), int(c1), int(r0), int(r1), probs, tile)


def grid_probabilities(torch, trunk, detector, reader, step=None,
                       should_stop=None, progress=None, core=SCAN_CORE):
    """(xs, ys, probs): places every ``step`` resampled pixels over the
    picture ``reader`` (snippet.Resampled) reads, and the head's
    probabilities at each, probs[row, column, output]. A tile with no
    data in it is background throughout."""
    step = step or default_step(detector.spec)
    xs, ys = grid_axes(reader, step)
    outputs = len(detector.classes) + 1
    probs = np.zeros((len(ys), len(xs), outputs), np.float32)
    probs[..., 0] = 1.0
    rects = tile_rects(reader.out_width, reader.out_height, core)
    for done, rect in enumerate(rects):
        if should_stop is not None and should_stop():
            raise Stopped()
        if progress is not None:
            progress(done, len(rects))
        grid = tile_grid(torch, trunk, detector, reader, rect, xs, ys)
        if grid is not None:
            probs[grid.r0:grid.r1, grid.c0:grid.c1] = grid.probs
    if progress is not None:
        progress(len(rects), len(rects))
    return xs, ys, probs


def peaks(xs, ys, probs, threshold: float, spacing: float) -> list[tuple]:
    """(x, y, score, class index, class score) in the grid's pixels: the
    places where something-is-here (1 - P(background)) is at least
    ``threshold`` and highest of its 3 x 3, surest first, none within
    ``spacing`` of a surer one, each moved to the weighted centre of its
    3 x 3."""
    objectness = 1.0 - probs[..., 0]
    if objectness.size == 0:
        # An image narrower than half a step has no grid (2026-12-10: it
        # was "could not be read").
        return []
    padded = np.pad(objectness, 1, constant_values=-1.0)
    around = sliding_window_view(padded, (3, 3)).max(axis=(2, 3))
    rows, columns = np.nonzero((objectness >= around)
                               & (objectness >= threshold))
    order = np.argsort(objectness[rows, columns])[::-1]
    # The places kept, by the square of side ``spacing`` they are in: one
    # nearer than ``spacing`` is in the same square or one beside it, so
    # only those nine are looked through (2026-12-10: looking through every
    # place kept took a minute on a 10,000-pixel image of weak scores).
    kept: dict[tuple[int, int], list[tuple[float, float]]] = {}
    out = []
    for i in order:
        r, c = rows[i], columns[i]
        r0, r1 = max(0, r - 1), min(len(ys), r + 2)
        c0, c1 = max(0, c - 1), min(len(xs), c + 2)
        weight = np.clip(objectness[r0:r1, c0:c1], 0.0, None)
        gy, gx = np.meshgrid(ys[r0:r1], xs[c0:c1], indexing="ij")
        total = weight.sum()
        x = float((weight * gx).sum() / total) if total > 0 else xs[c]
        y = float((weight * gy).sum() / total) if total > 0 else ys[r]
        if spacing > 0:
            cx, cy = math.floor(x / spacing), math.floor(y / spacing)
            if any((x - kx) ** 2 + (y - ky) ** 2 < spacing ** 2
                   for ax in (cx - 1, cx, cx + 1)
                   for ay in (cy - 1, cy, cy + 1)
                   for kx, ky in kept.get((ax, ay), ())):
                continue
            kept.setdefault((cx, cy), []).append((x, y))
        score = float(objectness[r, c])
        best = int(np.argmax(probs[r, c, 1:]))
        out.append((x, y, score, best,
                    float(probs[r, c, 1 + best] / score) if score > 0 else 0.0))
    return out


def find_objects(torch, trunk, detector, source, threshold: float = 0.5,
                 step: float | None = None, spacing: float | None = None,
                 should_stop=None, progress=None,
                 reader=None) -> list[Proposal]:
    """The objects on one image (a train.Source): the places where the
    head is surest that something (not background) is there, at least
    ``threshold`` sure and no two within ``spacing`` resampled pixels
    (half a snippet unless given) - one proposal for one object."""
    spec = detector.spec
    step = step or default_step(spec)
    spacing = spacing or spec.pixels / 2.0
    own = reader is None
    if own:
        reader = source.resampled().__enter__()
    try:
        xs, ys, probs = grid_probabilities(torch, trunk, detector, reader,
                                           step, should_stop, progress)
    finally:
        if own:
            reader.__exit__(None, None, None)
    return [Proposal(source, x / reader.fx, y / reader.fy,
                     detector.classes[best], score, class_score)
            for x, y, score, best, class_score
            in peaks(xs, ys, probs, threshold, spacing)]
