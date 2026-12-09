"""ResNet18 run over a whole (resampled) image, and the description of a
snippet anywhere on it.

The network without its last two layers turns a picture into 512 numbers
for every 32 x 32 block of it (a "cell"). A snippet's description is the
average of the cells it covers, each weighted by how much of it the
snippet covers - the network's own last step (average pooling) done over
the snippet's square. Running the network once over the picture costs a
fraction of cutting out every snippet and running it on each (measured
2026-12-09 on this machine's CPU: ~7 s against ~29 s for a 6000 x 6000
image).
"""
from __future__ import annotations

import numpy as np

CELL = 32                       # pixels a side of one cell of the features
FEATURES = 512
# As Model Review's learner (app/model_review/learner.py).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_trunk(torch):
    """ResNet18 with ImageNet's weights, without its pooling and last
    layer, ready to run. torchvision fetches the weights once."""
    import torchvision
    net = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.DEFAULT)
    trunk = torch.nn.Sequential(*list(net.children())[:-2])
    trunk.eval()
    return trunk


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
