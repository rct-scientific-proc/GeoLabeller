"""What an object is, learned from the project's labels.

Ryan, 2026-12-09: an image with any label on it has every object on it
labelled. So on a labelled image the snippets on a label are examples of
its class, and every snippet well away from all labels is an example of
background - decoys, tracks, texture and all.

The head is small (512 -> 256 -> classes + background) and learns on
ResNet18's frozen descriptions. After a first fit it looks at the labelled
images itself: whatever it is sure of away from every label is a mistake,
and those places go back in as background for a second fit (hard
negatives).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .features import feature_map, pooled_at
from .snippet import SnippetSpec, read_scaled, scale_of

BACKGROUND = "background"


@dataclass
class Prepared:
    """One image read for the detector: its features and how its original
    pixels map onto the resampled picture they came from."""
    image: object               # the project's ImageData
    cells: np.ndarray           # feature map, (h, w, 512)
    shape: tuple[int, int]      # resampled picture's height, width
    fx: float                   # original x -> resampled x
    fy: float
    seconds: float = 0.0
    rgb: np.ndarray | None = None   # the resampled picture, when kept

    def to_resampled(self, x, y):
        return np.asarray(x, np.float64) * self.fx, np.asarray(y, np.float64) * self.fy


def prepare(torch, trunk, image, spec: SnippetSpec,
            keep_pixels: bool = False) -> Prepared | None:
    """Read ``image`` (an ImageData) for ``spec``; None without
    georeferencing, which a size in metres needs. ``keep_pixels`` keeps
    the resampled picture, for a second look at proposals
    (classify.py)."""
    scale = scale_of(image, spec)
    if scale is None:
        return None
    began = time.perf_counter()
    rgb, fx, fy = read_scaled(image.path, scale)
    cells = feature_map(torch, trunk, rgb)
    return Prepared(image, cells, rgb.shape[:2], fx, fy,
                    time.perf_counter() - began,
                    rgb if keep_pixels else None)


@dataclass
class Detector:
    spec: SnippetSpec
    classes: list[str]          # object classes; the head's 0 is background
    mean: np.ndarray
    std: np.ndarray
    head: object                # torch module
    report: dict = field(default_factory=dict)

    def probabilities(self, torch, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))
        with torch.inference_mode():
            return torch.softmax(self.head(x), dim=1).numpy()


def _fit(torch, X: np.ndarray, y: np.ndarray, outputs: int, seed: int,
         steps: int = 2500, batch: int = 256):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    x = torch.from_numpy(((X - mean) / std).astype(np.float32))
    t = torch.from_numpy(y.astype(np.int64))
    head = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(256, outputs))
    counts = np.bincount(y, minlength=outputs).astype(np.float64)
    # Balanced, softened: background outnumbers every class many times.
    weights = np.sqrt(len(y) / (outputs * np.maximum(counts, 1.0)))
    loss_of = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32))
    optimiser = torch.optim.AdamW(head.parameters(), lr=1e-3,
                                  weight_decay=1e-4)
    head.train()
    for _ in range(steps):
        pick = torch.randint(len(t), (batch,), generator=generator)
        optimiser.zero_grad()
        loss = loss_of(head(x[pick]), t[pick])
        loss.backward()
        optimiser.step()
    head.eval()
    return head, mean, std


def _label_points(prepared: Prepared):
    """Every label on the image, in resampled pixels: (xs, ys, classes)."""
    labels = prepared.image.labels
    xs, ys = prepared.to_resampled([l.pixel_x for l in labels],
                                   [l.pixel_y for l in labels])
    return xs, ys, [l.class_name for l in labels]


def _far_from(xs, ys, label_xs, label_ys, distance: float) -> np.ndarray:
    if len(label_xs) == 0:
        return np.ones(len(xs), bool)
    dx = xs[:, None] - label_xs[None, :]
    dy = ys[:, None] - label_ys[None, :]
    return (dx * dx + dy * dy).min(axis=1) > distance * distance


def examples(prepared: Prepared, classes: list[str], spec: SnippetSpec,
             negatives: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Descriptions and targets (0 background, 1.. the classes) from one
    labelled image: each label's snippet, and a little either side of it
    (the scan's places fall anywhere near an object), and ``negatives``
    snippets well away from every label."""
    size = float(spec.pixels)
    label_xs, label_ys, names = _label_points(prepared)
    index = {name: i + 1 for i, name in enumerate(classes)}
    jitter = 0.08 * size
    offsets = [(dx, dy) for dx in (-jitter, 0.0, jitter)
               for dy in (-jitter, 0.0, jitter)]
    px, py, target = [], [], []
    for x, y, name in zip(label_xs, label_ys, names):
        if name not in index:
            continue
        for dx, dy in offsets:
            px.append(x + dx)
            py.append(y + dy)
            target.append(index[name])
    height, width = prepared.shape
    nx = rng.uniform(0, width, negatives * 3)
    ny = rng.uniform(0, height, negatives * 3)
    keep = _far_from(nx, ny, label_xs, label_ys, 0.5 * size)
    nx, ny = nx[keep][:negatives], ny[keep][:negatives]
    xs = np.concatenate([np.asarray(px), nx])
    ys = np.concatenate([np.asarray(py), ny])
    y = np.concatenate([np.asarray(target, np.int64),
                        np.zeros(len(nx), np.int64)])
    return pooled_at(prepared.cells, size, xs, ys), y


def train(torch, prepared: list[Prepared], classes: list[str],
          spec: SnippetSpec, negatives: int = 400, mining_rounds: int = 1,
          mined_per_image: int = 150, seed: int = 0) -> Detector:
    """A detector for ``classes`` from labelled images (and images that
    are all background: hard negative sources, with no labels)."""
    from .scan import grid_probabilities
    began = time.perf_counter()
    rng = np.random.default_rng(seed)
    parts = [examples(p, classes, spec, negatives, rng) for p in prepared]
    X = np.concatenate([part[0] for part in parts])
    y = np.concatenate([part[1] for part in parts])
    head, mean, std = _fit(torch, X, y, len(classes) + 1, seed)
    detector = Detector(spec, list(classes), mean, std, head)
    report = {"positives": int((y > 0).sum()), "negatives": int((y == 0).sum()),
              "mined": []}
    for round_ in range(mining_rounds):
        mined_X = []
        for p in prepared:
            xs, ys, probs = grid_probabilities(torch, detector, p)
            gx, gy = np.meshgrid(xs, ys)
            objectness = 1.0 - probs[..., 0]
            label_xs, label_ys, _names = _label_points(p)
            far = _far_from(gx.ravel(), gy.ravel(), label_xs, label_ys,
                            0.5 * spec.pixels)
            score = np.where(far, objectness.ravel(), -1.0)
            worst = np.argsort(score)[::-1][:mined_per_image]
            worst = worst[score[worst] > 0.2]
            if len(worst):
                mined_X.append(pooled_at(p.cells, spec.pixels,
                                         gx.ravel()[worst], gy.ravel()[worst]))
        count = sum(len(m) for m in mined_X)
        report["mined"].append(count)
        if not count:
            break
        X = np.concatenate([X] + mined_X)
        y = np.concatenate([y, np.zeros(count, np.int64)])
        head, mean, std = _fit(torch, X, y, len(classes) + 1, seed + round_ + 1)
        detector = Detector(spec, list(classes), mean, std, head)
    report["seconds"] = time.perf_counter() - began
    detector.report = report
    return detector
