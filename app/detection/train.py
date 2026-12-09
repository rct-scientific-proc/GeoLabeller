"""What an object is, learned from the project's labels.

Ryan, 2026-12-09: an image with any label on it has every object on it
labelled. So on a labelled image the snippets on a label are examples of
its class, and every snippet well away from all labels is an example of
background - decoys, tracks, texture and all.

The head is small (512 -> 256 -> classes + background) and learns on
ResNet18's frozen descriptions. After a first fit it looks at the
background it was shown itself: whatever it is sure of away from every
label is a mistake, and those places go back in as background for a
second fit (hard negatives).

Training reads tiles, not whole images (2026-12-09): a square round each
cluster of labels, and a few random squares of each fully labelled image
for background, capped in number - the cost of a training is the number
of tiles, whatever the size of the images.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .features import tile_cells
from .snippet import Resampled, SnippetSpec, resampled_size

BACKGROUND = "background"
TRAIN_CORE = 512                # a training tile's square (resampled px)
JITTER = 0.08                   # a label's examples either side, of a snippet
NEGATIVES_PER_TILE = 40
MIN_NEGATIVES = 3000            # in all: a few images give more a tile
MAX_NEGATIVES_PER_TILE = 500
IGNORED_JITTER = 4              # examples round an ignored place besides it
BACKGROUND_TILES = 2            # random tiles of a fully labelled image
MAX_OBJECT_TILES = 600          # tiles round labels at most
MAX_BACKGROUND_TILES = 300
MINED_PER_TILE = 15
MINED_FLOOR = 0.2               # a mistake is at least this sure
FIT_STEPS = 2500


class Stopped(Exception):
    """The user asked to stop."""


@dataclass
class Source:
    """One image as the detector sees it, taken from the project on the
    GUI thread (the project may change while a job runs). Places are
    original pixels."""
    path: str
    name: str
    group: str
    width: int                  # original pixels
    height: int
    scale: tuple                # resampled px per original px (scale_of)
    display: object = None      # the group's DisplaySettings
    objects: list = field(default_factory=list)   # (x, y, class) taught
    others: list = field(default_factory=list)    # (x, y): not background,
                                                  # not taught (rejected, or
                                                  # a class left out)
    ignored: list = field(default_factory=list)   # (x, y): background
    complete: bool = False      # every object on it is labelled

    def resampled(self) -> Resampled:
        return Resampled(self.path, self.scale, self.display)

    def factors(self) -> tuple[float, float]:
        out_w, out_h = resampled_size(self.width, self.height, self.scale)
        return out_w / self.width, out_h / self.height

    def size(self) -> tuple[int, int]:
        return resampled_size(self.width, self.height, self.scale)


@dataclass
class Detector:
    spec: SnippetSpec
    classes: list[str]          # object classes; the head's 0 is background
    mean: np.ndarray
    std: np.ndarray
    head: object                # torch module
    report: dict = field(default_factory=dict)

    def probabilities(self, torch, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(((np.asarray(X, np.float32) - self.mean)
                              / self.std).astype(np.float32))
        with torch.inference_mode():
            return torch.softmax(self.head(x), dim=1).numpy()


def make_head(torch, inputs: int, outputs: int):
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(256, outputs))


SPREAD_FLOOR = 0.1


def spread(X: np.ndarray) -> np.ndarray:
    """Each feature's standard deviation, never under SPREAD_FLOOR of the
    typical one. Many of ResNet's features are nearly always zero after
    its last ReLU: divided by their own tiny spread, a little of one on
    ground unlike any it learnt from becomes a huge number and the head
    is certain of an object there (2026-12-09: 50 false places on the
    bare ground of an image at another resolution)."""
    std = X.std(axis=0)
    floor = SPREAD_FLOOR * float(np.median(std))
    return np.maximum(std, floor) + 1e-6


def _fit(torch, X: np.ndarray, y: np.ndarray, outputs: int, seed: int,
         steps: int = FIT_STEPS, batch: int = 256, should_stop=None):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    X = np.asarray(X, np.float32)
    mean = X.mean(axis=0)
    std = spread(X)
    x = torch.from_numpy(((X - mean) / std).astype(np.float32))
    t = torch.from_numpy(y.astype(np.int64))
    head = make_head(torch, X.shape[1], outputs)
    counts = np.bincount(y, minlength=outputs).astype(np.float64)
    # Balanced, softened: background outnumbers every class many times.
    weights = np.sqrt(len(y) / (outputs * np.maximum(counts, 1.0)))
    loss_of = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32))
    optimiser = torch.optim.AdamW(head.parameters(), lr=1e-3,
                                  weight_decay=1e-4)
    head.train()
    for step in range(steps):
        if should_stop is not None and step % 100 == 0 and should_stop():
            raise Stopped()
        pick = torch.randint(len(t), (batch,), generator=generator)
        optimiser.zero_grad()
        loss = loss_of(head(x[pick]), t[pick])
        loss.backward()
        optimiser.step()
    head.eval()
    return head, mean, std


def _far_from(xs, ys, other_xs, other_ys, distance: float) -> np.ndarray:
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    if len(other_xs) == 0:
        return np.ones(len(xs), bool)
    dx = xs[:, None] - np.asarray(other_xs)[None, :]
    dy = ys[:, None] - np.asarray(other_ys)[None, :]
    return (dx * dx + dy * dy).min(axis=1) > distance * distance


# -- the tiles ----------------------------------------------------------------

@dataclass
class Square:
    """A tile to read: its core in resampled pixels."""
    source: int                 # index into the sources
    x0: float
    y0: float
    x1: float
    y1: float
    objects: bool               # made round labels (else background)


def _core_at(cx: float, cy: float, width: int, height: int,
             side: float) -> tuple:
    """A square of ``side`` centred at (cx, cy), moved inside the
    picture where it fits, the picture itself where it is smaller."""
    def axis(c, extent):
        if extent <= side:
            return 0.0, float(extent)
        low = min(max(c - side / 2.0, 0.0), extent - side)
        return low, low + side
    x0, x1 = axis(cx, width)
    y0, y1 = axis(cy, height)
    return x0, y0, x1, y1


def plan(sources: list[Source], rng, core: float = TRAIN_CORE) -> list[Square]:
    """The squares to read: round every label and ignored place (each in
    one square), and BACKGROUND_TILES random ones on each fully labelled
    image; capped (MAX_*), the caps taken at random."""
    object_squares, background = [], []
    for index, source in enumerate(sources):
        fx, fy = source.factors()
        width, height = source.size()
        points = [(x * fx, y * fy) for x, y, _name in source.objects]
        points += [(x * fx, y * fy) for x, y in source.ignored]
        points.sort(key=lambda p: (p[1], p[0]))
        done = [False] * len(points)
        for i, (px, py) in enumerate(points):
            if done[i]:
                continue
            x0, y0, x1, y1 = _core_at(px, py, width, height, core)
            for j in range(i, len(points)):
                qx, qy = points[j]
                if not done[j] and x0 <= qx < x1 and y0 <= qy < y1:
                    done[j] = True
            object_squares.append(Square(index, x0, y0, x1, y1, True))
        if source.complete:
            for _ in range(BACKGROUND_TILES):
                cx = rng.uniform(0, width)
                cy = rng.uniform(0, height)
                background.append(Square(index, *_core_at(cx, cy, width,
                                                          height, core),
                                         False))
    if len(object_squares) > MAX_OBJECT_TILES:
        keep = rng.choice(len(object_squares), MAX_OBJECT_TILES, replace=False)
        object_squares = [object_squares[i] for i in sorted(keep)]
    if len(background) > MAX_BACKGROUND_TILES:
        keep = rng.choice(len(background), MAX_BACKGROUND_TILES, replace=False)
        background = [background[i] for i in sorted(keep)]
    return object_squares + background


@dataclass
class Described:
    """A read square: its cells (float16) and its examples."""
    source: int
    square: Square
    tile: object                # features.Tile
    X: np.ndarray               # descriptions
    y: np.ndarray               # 0 background, 1.. the classes
    near_x: np.ndarray          # every label and ignored place, resampled,
    near_y: np.ndarray          # that background must keep away from
    complete: bool


def describe(torch, trunk, sources: list[Source], squares: list[Square],
             classes: list[str], spec: SnippetSpec, rng, progress=None,
             should_stop=None) -> list[Described]:
    """Read each square, file by file, and take its examples:
    - each taught label in its core, and JITTER of a snippet either side
      (the scan's places fall anywhere near an object);
    - on a fully labelled image, NEGATIVES_PER_TILE places of its core
      more than half a snippet from every label - more when there are
      few such squares, MIN_NEGATIVES in all (2026-12-09: trained on two
      small images, 40 a tile found 7-11 of 12 objects on a third,
      200 a tile 9-12);
    - each ignored place, and a little either side of it."""
    progress = progress or (lambda text, done, total: None)
    size = float(spec.pixels)
    index = {name: i + 1 for i, name in enumerate(classes)}
    jitter = JITTER * size
    offsets = [(dx, dy) for dx in (-jitter, 0.0, jitter)
               for dy in (-jitter, 0.0, jitter)]
    complete = sum(1 for square in squares
                   if sources[square.source].complete)
    per_tile = min(MAX_NEGATIVES_PER_TILE,
                   max(NEGATIVES_PER_TILE,
                       math.ceil(MIN_NEGATIVES / max(complete, 1))))
    by_source: dict = {}
    for square in squares:
        by_source.setdefault(square.source, []).append(square)
    out: list[Described] = []
    done = 0
    for source_index, todo in by_source.items():
        source = sources[source_index]
        fx, fy = source.factors()
        ox = np.array([x * fx for x, _y, _n in source.objects]
                      + [x * fx for x, _y in source.others])
        oy = np.array([y * fy for _x, y, _n in source.objects]
                      + [y * fy for _x, y in source.others])
        ix = np.array([x * fx for x, _y in source.ignored])
        iy = np.array([y * fy for _x, y in source.ignored])
        try:
            reader = source.resampled().__enter__()
        except Exception:  # noqa: BLE001 - an unreadable image is left out
            done += len(todo)
            continue
        try:
            for square in todo:
                if should_stop is not None and should_stop():
                    raise Stopped()
                progress(f"Reading {source.name}", done, len(squares))
                done += 1
                tile = tile_cells(torch, trunk, reader, square.x0, square.y0,
                                  square.x1, square.y1, size, half=True)
                if tile is None:
                    continue
                px, py, target = [], [], []

                def inside(x, y):
                    return (square.x0 <= x < square.x1
                            and square.y0 <= y < square.y1)
                for x, y, name in source.objects:
                    x, y = x * fx, y * fy
                    if name in index and inside(x, y):
                        for dx, dy in offsets:
                            px.append(x + dx)
                            py.append(y + dy)
                            target.append(index[name])
                for x, y in zip(ix, iy):
                    if inside(x, y):
                        for k in range(IGNORED_JITTER + 1):
                            dx, dy = ((0.0, 0.0) if k == 0 else
                                      rng.uniform(-jitter, jitter, 2))
                            px.append(x + dx)
                            py.append(y + dy)
                            target.append(0)
                if source.complete:
                    nx = rng.uniform(square.x0, square.x1, per_tile * 3)
                    ny = rng.uniform(square.y0, square.y1, per_tile * 3)
                    keep = _far_from(nx, ny, ox, oy, 0.5 * size)
                    nx = nx[keep][:per_tile]
                    ny = ny[keep][:per_tile]
                    px += list(nx)
                    py += list(ny)
                    target += [0] * len(nx)
                if not px:
                    continue
                X = tile.pooled(size, px, py)
                out.append(Described(
                    source_index, square, tile, X,
                    np.asarray(target, np.int64),
                    np.concatenate([ox, ix]) if len(ix) else ox,
                    np.concatenate([oy, iy]) if len(iy) else oy,
                    source.complete))
        finally:
            reader.__exit__(None, None, None)
    progress("Read", len(squares), len(squares))
    return out


def _grid(square: Square, step: float):
    xs = np.arange(square.x0 + step / 2.0, square.x1, step)
    ys = np.arange(square.y0 + step / 2.0, square.y1, step)
    gx, gy = np.meshgrid(xs, ys)
    return gx.ravel(), gy.ravel()


def fit(torch, described: list[Described], classes: list[str],
        spec: SnippetSpec, mining_rounds: int = 1, seed: int = 0,
        progress=None, should_stop=None, steps: int = FIT_STEPS) -> Detector:
    """A detector for ``classes`` from ``described`` squares, with
    ``mining_rounds`` rounds of hard negatives: the places of the fully
    labelled squares it is surest of, away from every label."""
    from .scan import default_step
    progress = progress or (lambda text, done, total: None)
    began = time.perf_counter()
    if not described:
        raise ValueError("nothing to learn from")
    X = np.concatenate([d.X for d in described]).astype(np.float32)
    y = np.concatenate([d.y for d in described])
    outputs = len(classes) + 1
    progress("Learning", 0, mining_rounds + 1)
    head, mean, std = _fit(torch, X, y, outputs, seed, steps=steps,
                           should_stop=should_stop)
    detector = Detector(spec, list(classes), mean, std, head)
    report = {"positives": int((y > 0).sum()),
              "negatives": int((y == 0).sum()), "mined": [],
              "tiles": len(described),
              "images": len({d.source for d in described})}
    step = default_step(spec)
    for round_ in range(mining_rounds):
        mined = []
        for d in described:
            if not d.complete:
                continue
            if should_stop is not None and should_stop():
                raise Stopped()
            gx, gy = _grid(d.square, step)
            if not len(gx):
                continue
            found = d.tile.pooled(spec.pixels, gx, gy)
            objectness = 1.0 - detector.probabilities(torch, found)[:, 0]
            far = _far_from(gx, gy, d.near_x, d.near_y, 0.5 * spec.pixels)
            score = np.where(far, objectness, -1.0)
            worst = np.argsort(score)[::-1][:MINED_PER_TILE]
            worst = worst[score[worst] > MINED_FLOOR]
            if len(worst):
                mined.append(found[worst])
        count = sum(len(m) for m in mined)
        report["mined"].append(count)
        if not count:
            break
        progress("Learning from its mistakes", round_ + 1, mining_rounds + 1)
        X = np.concatenate([X] + [m.astype(np.float32) for m in mined])
        y = np.concatenate([y, np.zeros(count, np.int64)])
        head, mean, std = _fit(torch, X, y, outputs, seed + round_ + 1,
                               steps=steps, should_stop=should_stop)
        detector = Detector(spec, list(classes), mean, std, head)
    report["seconds"] = time.perf_counter() - began
    detector.report = report
    return detector
