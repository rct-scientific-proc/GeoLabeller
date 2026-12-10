"""ResNet18 run over a (resampled) picture, and the description of a
snippet anywhere on it.

The network without its last two layers turns a picture into 512 numbers
for every 32 x 32 block of it (a "cell"). A snippet's description is the
average of the cells it covers, each weighted by how much of it the
snippet covers - the network's own last step (average pooling) done over
the snippet's square. Running the network once over the picture costs a
fraction of cutting out every snippet and running it on each (measured
2026-12-09 on this machine's CPU: ~7 s against ~29 s for a 6000 x 6000
image).

A picture is worked a tile at a time (``tile_cells``): the cells of a
rectangle, with enough picture round it - CONTEXT pixels beyond the reach
of any snippet inside - that a snippet anywhere in it is described as it
would be from the whole picture.
"""
from __future__ import annotations

import importlib
import math
import threading
from dataclasses import dataclass

import numpy as np

from .train import Stopped

CELL = 32                       # pixels a side of one cell of the features
FEATURES = 512
# ResNet18's ImageNet weights rounded to half precision (and worked in 32
# bits): the network GeoLabeller Slim ships, rounded the same way, so the
# two apps describe a place alike and share training sets and detectors
# (Ryan, 2026-12-09).
# A change of network changes every image's mark (update.image_mark):
# a training set cut with another is cut again.
NETWORK = "resnet18-imagenet-fp16"
CONTEXT = 128                   # picture round a tile's reach (resampled px)
# As Model Review's learner (app/model_review/learner.py).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


_trunk = None
_trunk_lock = threading.Lock()


def torch_module():
    """PyTorch, imported where it is needed - through importlib, as
    model_review/learner.py does: the installed build leaves it out, and
    build/check_frozen_imports.py fails a build whose code names it."""
    return importlib.import_module("torch")


def load_trunk(torch):
    """ResNet18 with ImageNet's weights rounded to half precision
    (NETWORK), without its pooling and last layer, ready to run - one for
    the process, made on first use. torchvision fetches the weights once
    (they are cached on disk)."""
    global _trunk
    with _trunk_lock:
        if _trunk is None:
            torchvision = importlib.import_module("torchvision")
            net = torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.DEFAULT)
            net.load_state_dict({
                name: (value.half().float() if value.is_floating_point()
                       else value)
                for name, value in net.state_dict().items()})
            trunk = torch.nn.Sequential(*list(net.children())[:-2])
            trunk.eval()
            for parameter in trunk.parameters():
                parameter.requires_grad_(False)
            _trunk = trunk
        return _trunk


def feature_map(torch, trunk, rgb: np.ndarray, tile: int = 2048,
                margin: int = 128) -> np.ndarray:
    """(h, w, 512) float32 features of ``rgb`` (H x W x 3 uint8), one per
    cell: h = ceil(H / 32), w = ceil(W / 32).

    Worked in tiles of ``tile`` pixels with ``margin`` pixels of the
    picture round each, so a large image fits in memory and a tile's edge
    is not taken for the picture's. The bottom and right are mirrored out
    to a whole cell.
    """
    height, width = rgb.shape[:2]
    h, w = -(-height // CELL), -(-width // CELL)
    pad_y, pad_x = h * CELL - height, w * CELL - width
    if pad_y or pad_x:
        rgb = np.pad(rgb, ((0, pad_y), (0, pad_x), (0, 0)), mode="symmetric")
    mean = np.array(IMAGENET_MEAN, np.float32) * 255.0
    std = np.array(IMAGENET_STD, np.float32) * 255.0
    out = np.empty((h, w, FEATURES), np.float32)
    step, extra = max(1, tile // CELL), margin // CELL
    with torch.inference_mode():
        for cy0 in range(0, h, step):
            for cx0 in range(0, w, step):
                cy1, cx1 = min(h, cy0 + step), min(w, cx0 + step)
                ay0, ax0 = max(0, cy0 - extra), max(0, cx0 - extra)
                ay1, ax1 = min(h, cy1 + extra), min(w, cx1 + extra)
                crop = rgb[ay0 * CELL:ay1 * CELL, ax0 * CELL:ax1 * CELL]
                x = (crop.astype(np.float32) - mean) / std
                x = torch.from_numpy(np.ascontiguousarray(
                    x.transpose(2, 0, 1)))[None]
                cells = trunk(x)[0].permute(1, 2, 0).numpy()
                out[cy0:cy1, cx0:cx1] = cells[cy0 - ay0:cy1 - ay0,
                                              cx0 - ax0:cx1 - ax0]
    return out


def _axis(centres: np.ndarray, size: float, cells: int, span: int):
    """Which cells a snippet of ``size`` px centred at each of ``centres``
    covers along one axis, and how much of each: (index, weight), both
    n x span, the weights of a row summing to 1 (a snippet hanging over
    the picture's edge is the average of what is inside)."""
    low = centres - size / 2.0
    first = np.floor(low / CELL).astype(np.int64)
    index = first[:, None] + np.arange(span)[None, :]
    cell_low = index * CELL
    cover = (np.minimum(low[:, None] + size, cell_low + CELL)
             - np.maximum(low[:, None], cell_low))
    cover = np.clip(cover, 0.0, None) * ((index >= 0) & (index < cells))
    total = cover.sum(axis=1, keepdims=True)
    weight = cover / np.where(total > 0, total, 1.0)
    return np.clip(index, 0, cells - 1), weight.astype(np.float32)


def pooled_at(cells: np.ndarray, size: float, xs, ys) -> np.ndarray:
    """(n, 512) descriptions of the snippets of ``size`` px (in the
    resampled picture) centred at (xs[i], ys[i]), from its feature map."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    h, w, depth = cells.shape
    span = int(np.ceil(size / CELL)) + 1
    iy, wy = _axis(ys, size, h, span)
    ix, wx = _axis(xs, size, w, span)
    out = np.zeros((len(xs), depth), np.float32)
    for a in range(span):
        for b in range(span):
            weight = wy[:, a] * wx[:, b]
            some = weight > 0
            if some.any():
                out[some] += weight[some, None] * cells[iy[some, a], ix[some, b]]
    return out


@dataclass
class Tile:
    """The cells of one rectangle of a resampled picture: cells[0, 0]'s
    corner is resampled pixel (ox, oy). ``rgb`` is the picture they were
    made from, when kept."""
    ox: int
    oy: int
    cells: np.ndarray
    rgb: "np.ndarray | None" = None

    def pooled(self, size: float, xs, ys) -> np.ndarray:
        """pooled_at for places in the resampled picture's pixels."""
        return pooled_at(self.cells, size,
                         np.asarray(xs, np.float64) - self.ox,
                         np.asarray(ys, np.float64) - self.oy)

    def chips(self, size: int, xs, ys) -> np.ndarray:
        """(n, size, size, 3) uint8: the snippets centred at the places
        (resampled pixels), cut from the kept picture as
        snippet.Resampled.chips cuts them from the whole one."""
        out = np.empty((len(xs), size, size, 3), np.uint8)
        for i, (x, y) in enumerate(zip(xs, ys)):
            left = int(round(float(x) - size / 2.0)) - self.ox
            top = int(round(float(y) - size / 2.0)) - self.oy
            out[i] = self.rgb[top:top + size, left:left + size]
        return out


def tile_cells(torch, trunk, reader, x0: float, y0: float, x1: float,
               y1: float, size: float, half: bool = False,
               keep_rgb: bool = False) -> "Tile | None":
    """The cells snippets of ``size`` px centred anywhere in the resampled
    rectangle [x0, x1) x [y0, y1) need, read through ``reader``
    (snippet.Resampled) with CONTEXT px of picture beyond them, aligned
    to the cell grid of the whole picture. None where it is all black
    (no data): nothing is there to find. ``half`` keeps them as float16,
    for a trainer holding many; ``keep_rgb`` keeps the picture."""
    reach = size / 2.0 + CONTEXT
    ox0 = int(math.floor((x0 - reach) / CELL)) * CELL
    oy0 = int(math.floor((y0 - reach) / CELL)) * CELL
    ox1 = int(math.ceil((x1 + reach) / CELL)) * CELL
    oy1 = int(math.ceil((y1 + reach) / CELL)) * CELL
    rgb = reader.read(ox0, oy0, ox1 - ox0, oy1 - oy0)
    if not rgb.any():
        return None
    cells = feature_map(torch, trunk, rgb, tile=max(rgb.shape[:2]) + CELL,
                        margin=0)
    return Tile(ox0, oy0, cells.astype(np.float16) if half else cells,
                rgb if keep_rgb else None)


PLACE_CORE = 512                # places read together, a square this wide


def read_places(torch, trunk, reader, rxs, rys, size: int,
                core: float = PLACE_CORE, should_stop=None):
    """(snippets, descriptions, read) of the places (rxs[i], rys[i]) in the
    resampled picture: each snippet as Resampled.chips cuts it, (n, size,
    size, 3) uint8, and its description as the scan computes it - the
    cells round it, with their context, pooled - (n, 512) float32. The
    places are read in squares of ``core`` shared by those inside, so a
    cluster costs one run of the network. ``read`` is False for a place
    on no data (all black round it), whose rows are zeros."""
    rxs = np.asarray(rxs, np.float64)
    rys = np.asarray(rys, np.float64)
    n = len(rxs)
    chips = np.zeros((n, size, size, 3), np.uint8)
    described = np.zeros((n, FEATURES), np.float32)
    read = np.zeros(n, bool)
    done = np.zeros(n, bool)
    for i in np.lexsort((rxs, rys)):
        if done[i]:
            continue
        if should_stop is not None and should_stop():
            from .train import Stopped
            raise Stopped()
        x0, y0 = rxs[i] - core / 2.0, rys[i] - core / 2.0
        inside = np.flatnonzero((~done) & (rxs >= x0) & (rxs < x0 + core)
                                & (rys >= y0) & (rys < y0 + core))
        done[inside] = True
        tile = tile_cells(torch, trunk, reader, x0, y0, x0 + core,
                          y0 + core, size, keep_rgb=True)
        if tile is None:
            continue
        described[inside] = tile.pooled(size, rxs[inside], rys[inside])
        chips[inside] = tile.chips(size, rxs[inside], rys[inside])
        read[inside] = True
    return chips, described, read


def pooled_chips(torch, trunk, chips: np.ndarray, net_px: int = 0,
                 batch: int = 64, should_stop=None) -> np.ndarray:
    """(n, 512): each of ``chips`` (n, h, w, 3 uint8) through the trunk
    and averaged over the picture - ResNet18's own pooling - after
    enlarging it to ``net_px`` (bilinear) when given. ``should_stop`` is
    asked before each batch (train.Stopped)."""
    mean = np.array(IMAGENET_MEAN, np.float32) * 255.0
    std = np.array(IMAGENET_STD, np.float32) * 255.0
    parts = []
    with torch.inference_mode():
        for start in range(0, len(chips), batch):
            if should_stop is not None and should_stop():
                raise Stopped()
            x = (chips[start:start + batch].astype(np.float32) - mean) / std
            x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
            if net_px and net_px != x.shape[-1]:
                x = torch.nn.functional.interpolate(
                    x, size=(net_px, net_px), mode="bilinear",
                    align_corners=False)
            parts.append(trunk(x).mean(dim=(2, 3)).numpy())
    return (np.concatenate(parts) if parts
            else np.zeros((0, FEATURES), np.float32))
