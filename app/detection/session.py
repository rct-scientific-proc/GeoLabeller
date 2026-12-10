"""Training and running the detector on a project: what the window asks
for, worked out here without Qt.

Training (Ryan, 2026-12-09) works from the training set (trainingset.py),
an HDF5 file of snippets that grows with the project:

1. the file is brought up to date with the project's labels
   (update.py): every label's snippet at the square's size in metres,
   resampled to the snippet size; the ground away from the labels on
   fully labelled images as hard negatives, up to ``ratio`` times the
   labels; each row given a split - train, validate, test - at random,
   every class near the shares asked (70 / 15 / 15 unless set);
2. the rows of the classes taught are taken, with at most ``ratio`` hard
   negatives for each label in every split, and the head learns on the
   train split with the focal loss in batches of ``batch``, epoch by
   epoch, keeping the epoch whose validation loss was best;
3. ``mining`` rounds: the detector looks at fully labelled images, and
   where it is sure of something away from every label is a mistake,
   kept in the file as a hard negative, split like the rest; it learns
   again;
4. the second look's classifier learns from the labels' own snippets,
   enlarged, in eight turns (cached in the file);
5. both are scored on the test split, which neither learnt from.

The project is read on the GUI thread (``update.project_facts``,
``scan_sources``) into plain copies, and the work (``train_job``,
``update_job``, ``scan_job``) runs on a thread of its own on those, so
the user can go on labelling while it runs. A job takes
``progress(text, done, total)`` and ``should_stop()``, and gives back its
result, or raises train.Stopped.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone

import numpy as np

from .. import display_settings
from ..labels import REVIEW_REJECTED
from . import classify, scan, train, update
from . import trainingset as ts
from .detections import Notes, record_of
from .model import Model
from .snippet import SnippetSpec, resampled_size, scale_of

MIN_LABELS = 10                 # a class is taught from this many labels
# Mining looks at scan tiles of the fully labelled images, taken at random
# until their area is MINING_AREA resampled pixels - not whole images, so a
# round costs the same however large they are (Ryan, 2026-12-09: "Looking
# for mistakes" took too long). Half the CIFAR test set's 20 labelled
# images: with one detector, the mistakes found grow with the area (64 M
# px 136-149, 128 M 287-326, all 534), and 128 M kept its average
# precision on the blind run (0.955, all 0.950) where 64 M lost some
# (0.941, twice the false places).
MINING_AREA = 128_000_000
MINED_PER_IMAGE = 100           # mistakes kept from one image at most
# Why a training is refused when the train split holds no hard negative
# (2026-12-10): the head would never see ground with nothing on it.
NO_GROUND_TO_LEARN = (
    "no hard negatives to learn from: no labelled image has ground half a "
    "square or more from its labels - try a smaller square, or label larger "
    "images")
MINED_FLOOR = 0.2               # a mistake is at least this sure
NAMER_PER_CLASS = 500           # labels of a class the second look learns
LOOK_BATCH = 32                 # labels' snippets described at once


@dataclass
class Settings:
    """What a training is told; the window remembers them."""
    metres: float = 30.0
    pixels: int = 100
    left_out: list = field(default_factory=list)    # classes not taught
    split: list = field(default_factory=lambda: [70, 15, 15])   # percent
    ratio: float = 10.0         # hard negatives at most, per label
    batch: int = 64
    epochs: int = 100           # at most; early stopping ends most sooner
    mining: int = 1
    second_look: bool = True
    views: int = classify.VIEWS
    threshold: float = 0.5
    seed: int = 0

    def spec(self) -> SnippetSpec:
        return SnippetSpec(float(self.metres), int(self.pixels))

    def shares(self) -> tuple:
        total = float(sum(self.split))
        return tuple(s / total for s in self.split)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "Settings":
        """Settings from remembered ones: a value that cannot be one is
        left at its default (2026-12-09: an infinite number escaped as
        OverflowError, and a key such as "__class__" passed for a
        setting; 2026-12-10: a NaN ratio or threshold passed, "false"
        read as true, and a negative seed made every training fail)."""
        out = cls()
        if not isinstance(data, dict):
            return out
        names = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in names:
                continue
            current = getattr(out, key)
            try:
                if key == "split":
                    value = [int(v) for v in value]
                elif isinstance(current, list):
                    value = [str(v) for v in value] \
                        if isinstance(value, list) else current
                elif isinstance(current, bool):
                    value = _strict_bool(value)
                    if value is None:
                        continue
                else:
                    value = type(current)(value)
            except (TypeError, ValueError, OverflowError):
                continue
            setattr(out, key, value)
        if not math.isfinite(out.metres):
            return cls()
        try:
            out.spec()
        except ValueError:
            return cls()
        if (len(out.split) != 3 or any(s < 0 for s in out.split)
                or out.split[0] <= 0 or sum(out.split) != 100):
            out.split = [70, 15, 15]
        out.views = out.views if out.views in (1, 2, 8) else classify.VIEWS
        out.mining = min(max(int(out.mining), 0), 5)
        if math.isnan(out.ratio):
            out.ratio = cls.ratio
        if math.isnan(out.threshold):
            out.threshold = cls.threshold
        if not 0 <= out.seed < 2 ** 63:
            out.seed = cls.seed
        out.ratio = min(max(float(out.ratio), 1.0), 100.0)
        out.batch = min(max(int(out.batch), 8), 4096)
        out.epochs = min(max(int(out.epochs), 1), 1000)
        out.threshold = min(max(float(out.threshold), 0.05), 0.99)
        return out


def _strict_bool(value):
    """A remembered yes or no: True, False, 1, 0, "true", "false" in
    any case; None for anything else."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    return None


# -- the project, read on the GUI thread -------------------------------------

def class_counts(project, notes: Notes | None = None) -> Counter:
    """Labels of each class that could be taught: not rejected."""
    counts: Counter = Counter()
    for image in project.images.values():
        for label in image.labels:
            if getattr(label, "review", "") != REVIEW_REJECTED:
                counts[label.class_name] += 1
    return counts


def class_order(project) -> list[str]:
    counts = class_counts(project)
    return list(project.classes) + sorted(set(counts) - set(project.classes))


def taught_classes(project, settings: Settings,
                   notes: Notes | None = None) -> list[str]:
    """The classes a training would teach: MIN_LABELS labels or more,
    and not left out; in the project's order."""
    counts = class_counts(project, notes)
    return [name for name in class_order(project)
            if counts.get(name, 0) >= MIN_LABELS
            and name not in settings.left_out]


def is_complete(image, notes: Notes) -> bool:
    """update.is_complete, by the proposals file's notes."""
    return update.is_complete(image, notes.imported)


def signature(facts: update.Facts, settings: Settings,
              classes: list[str]) -> str:
    """What a training learns from (update.signature) with the settings
    that change what is learnt."""
    return update.signature(facts, (
        settings.metres, settings.pixels, list(settings.split),
        settings.ratio, settings.batch, settings.epochs, settings.mining,
        settings.second_look, settings.views, list(classes)))


def needs_scan(image, notes: Notes) -> bool:
    """An image a run looks at: not fully labelled, not a hard negative
    source (all background, by the user's word)."""
    if getattr(image, "hard_negative_source", False):
        return False
    return not image.labels or not is_complete(image, notes)


def _source(image, scale) -> train.Source:
    return train.Source(
        path=image.path, name=image.name, group=image.group or "",
        width=int(image.original_width), height=int(image.original_height),
        scale=scale, display=display_settings.for_image(image.path))


def scan_sources(images, spec: SnippetSpec, notes: Notes) -> tuple:
    """(sources, left out): the images of ``images`` a run looks at, and
    how many it cannot (no georeferencing)."""
    out, no_ground = [], 0
    for image in images:
        if not needs_scan(image, notes):
            continue
        scale = scale_of(image, spec)
        if scale is None:
            no_ground += 1
            continue
        out.append(_source(image, scale))
    return out, no_ground


def square_px(source, spec: SnippetSpec) -> float:
    """The snippet's square in the image's own pixels."""
    return spec.pixels / max(source.scale[0], 1e-9)


# -- the rows a training learns from ------------------------------------------

@dataclass
class Chosen:
    """The rows of the training set a fit learns from."""
    rows: np.ndarray            # row indices
    y: np.ndarray               # 0 background, 1.. the classes
    split: np.ndarray
    classes: list

    def counts(self) -> dict:
        out = {}
        for s, name in enumerate(ts.SPLIT_NAMES):
            here = self.split == s
            out[name] = {"labels": int((here & (self.y > 0)).sum()),
                         "hard_negatives": int((here & (self.y == 0)).sum())}
        return out


def taught_in(table: ts.Table, settings: Settings, order: list[str]) -> list:
    """The classes taught: MIN_LABELS label rows or more in the file, not
    left out; in the project's order."""
    active = table.active() & (table.kinds == ts.LABEL)
    counts = Counter(table.classes[c] for c in table.labels[active])
    names = [n for n in order if n in counts] + sorted(set(counts) - set(order))
    return [n for n in names if counts[n] >= MIN_LABELS
            and n not in settings.left_out]


def choose_rows(table: ts.Table, classes: list[str], ratio: float,
                rng) -> Chosen:
    """Every active label row of ``classes``; and, split by split, hard
    negatives up to ``ratio`` times that split's labels: the ignored
    places first (the user's own word), then the detector's mistakes up
    to half of what is left, then background, either kind taking up what
    the other leaves."""
    index = {name: i + 1 for i, name in enumerate(classes)}
    active = table.active()
    names = table.classes
    rows, ys, splits = [], [], []
    labels = [r for r in np.flatnonzero(active & (table.kinds == ts.LABEL))
              if names[table.labels[r]] in index]
    for s in range(3):
        mine = [r for r in labels if table.split[r] == s]
        rows += mine
        ys += [index[names[table.labels[r]]] for r in mine]
        cap = int(math.floor(ratio * len(mine)))
        here = active & (table.split == s)
        ignored = np.flatnonzero(here & (table.kinds == ts.IGNORED))
        mistakes = np.flatnonzero(here & (table.kinds == ts.MISTAKE))
        background = np.flatnonzero(here & (table.kinds == ts.BACKGROUND))
        take = list(_some(ignored, cap, rng))
        left = cap - len(take)
        m = min(len(mistakes), max(left // 2, left - len(background)))
        take += list(_some(mistakes, m, rng))
        take += list(_some(background, cap - len(take), rng))
        rows += take
        ys += [0] * len(take)
        splits += [s] * (len(mine) + len(take))
    order = np.argsort(rows, kind="stable")
    return Chosen(np.asarray(rows, np.int64)[order],
                  np.asarray(ys, np.int64)[order],
                  np.asarray(splits, np.int64)[order], list(classes))


def _some(rows: np.ndarray, count: int, rng) -> np.ndarray:
    count = max(0, int(count))
    if len(rows) <= count:
        return rows
    return np.sort(rng.choice(rows, count, replace=False))


# -- scores -----------------------------------------------------------------------

def average_precision(scores: np.ndarray, truth: np.ndarray) -> float:
    """Area under the precision-recall curve of ``scores`` for ``truth``,
    precision made non-increasing (as evaluate.summary)."""
    if not truth.any():
        return 0.0
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(truth[order])
    precision = hits / np.arange(1, len(order) + 1)
    recall = hits / truth.sum()
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.diff(np.concatenate([[0.0], recall]))
    return float((steps * envelope).sum())


def detector_scores(probs: np.ndarray, y: np.ndarray, classes: list,
                    threshold: float) -> dict:
    """The detector on test rows: of the labels, how many it is sure of
    (``threshold``) and names right; of the hard negatives, how many it
    takes for objects; average precision of something-is-here; and per
    class, precision and recall."""
    objectness = 1.0 - probs[:, 0]
    named = np.argmax(probs[:, 1:], axis=1) + 1 if probs.shape[1] > 1 \
        else np.ones(len(y), np.int64)
    is_object = y > 0
    found = objectness >= threshold
    hits = found & is_object
    out = {
        "threshold": float(threshold),
        "labels": int(is_object.sum()),
        "hard_negatives": int((~is_object).sum()),
        "recall": _ratio(hits.sum(), is_object.sum()),
        "precision": _ratio(hits.sum(), found.sum()),
        "false_alarms": _ratio((found & ~is_object).sum(), (~is_object).sum()),
        "class_right": _ratio((hits & (named == y)).sum(), hits.sum()),
        "average_precision": round(average_precision(objectness, is_object),
                                   4),
        "classes": {}}
    for c, name in enumerate(classes, start=1):
        said = found & (named == c)
        right = said & (y == c)
        out["classes"][name] = {
            "labels": int((y == c).sum()),
            "recall": _ratio(right.sum(), (y == c).sum()),
            "precision": _ratio(right.sum(), said.sum())}
    return out


def namer_scores(probs: np.ndarray, y: np.ndarray, classes: list) -> dict:
    """The second look on the test labels: how often it names the class."""
    named = np.argmax(probs, axis=1) if len(probs) else np.zeros(0, np.int64)
    out = {"labels": int(len(y)), "right": _ratio((named == y).sum(), len(y)),
           "classes": {}}
    for c, name in enumerate(classes):
        out["classes"][name] = {
            "labels": int((y == c).sum()),
            "right": _ratio(((named == c) & (y == c)).sum(), (y == c).sum())}
    return out


def _ratio(a, b) -> float | None:
    return round(float(a) / float(b), 4) if b else None


def scores_summary(scores: dict | None) -> str:
    """One line of the test split's scores for the window."""
    if not scores or not scores.get("detector"):
        return ""
    d = scores["detector"]

    def pct(value):
        return "-" if value is None else f"{value:.0%}"
    text = (f"On the test split ({d['labels']} labels, {d['hard_negatives']} "
            f"hard negatives) at {d['threshold']:.2f}: found "
            f"{pct(d['recall'])} of the labels (precision "
            f"{pct(d['precision'])}) and took {pct(d['false_alarms'])} of the "
            f"hard negatives for objects; average precision "
            f"{d['average_precision']:.2f}; class right {pct(d['class_right'])}")
    n = scores.get("namer")
    if n and n.get("labels"):
        text += f" ({pct(n['right'])} with the second look)"
    return text


# -- training ---------------------------------------------------------------------

@dataclass
class TrainResult:
    model: Model
    applied: update.Applied
    held: dict | None           # trainingset.describe_file after
    seconds: float = 0.0
    mined: list = field(default_factory=list)       # rows added a round


@dataclass
class UpdateResult:
    applied: update.Applied
    held: dict | None
    seconds: float = 0.0


def update_job(facts: update.Facts, settings: Settings, set_path,
               progress=None, should_stop=None) -> UpdateResult:
    """Bring the training set at ``set_path`` up to date with ``facts``.
    Runs on a worker thread."""
    from .features import load_trunk, torch_module
    torch = torch_module()
    progress = progress or (lambda text, done, total: None)
    began = time.perf_counter()
    progress("Loading ResNet18", 0, 1)
    trunk = load_trunk(torch)
    with ts.TrainingSet(set_path, settings.metres, settings.pixels) as tset:
        applied = _update(torch, trunk, tset, facts, settings, progress,
                          should_stop)
    return UpdateResult(applied, ts.describe_file(set_path),
                        time.perf_counter() - began)


def _update(torch, trunk, tset, facts, settings, progress, should_stop):
    rng = np.random.default_rng()
    progress("Comparing the training set with the labels", 0, 1)
    plan = update.plan_update(tset.table(), facts, settings.pixels,
                              settings.ratio, settings.shares(), rng)
    return update.apply_update(torch, trunk, tset, plan, facts, progress,
                               should_stop)


def train_job(facts: update.Facts, order: list[str], settings: Settings,
              set_path, signature_: str = "", progress=None,
              should_stop=None) -> TrainResult:
    """Update the training set, learn from it, mine, score on the test
    split (see the module). ``order``: the project's classes, in order.
    Runs on a worker thread."""
    from .features import load_trunk, torch_module
    torch = torch_module()
    progress = progress or (lambda text, done, total: None)
    began = time.perf_counter()
    spec = settings.spec()
    rng = np.random.default_rng(settings.seed)
    progress("Loading ResNet18", 0, 1)
    trunk = load_trunk(torch)
    with ts.TrainingSet(set_path, settings.metres, settings.pixels) as tset:
        applied = _update(torch, trunk, tset, facts, settings, progress,
                          should_stop)
        table = tset.table()
        classes = taught_in(table, settings, order)
        if not classes:
            raise ValueError(f"no class has {MIN_LABELS} labels in the "
                             "training set to learn from")
        detector, chosen, X = _fit_detector(torch, tset, table, classes,
                                            settings, spec, rng, progress,
                                            should_stop)
        mined = []
        for round_ in range(settings.mining):
            progress(f"Looking for its mistakes (round {round_ + 1} of "
                     f"{settings.mining})", 0, 1)
            added = mine(torch, trunk, detector, tset, facts, classes,
                         settings, rng, progress, should_stop)
            mined.append(added)
            if not added:
                break
            table = tset.table()
            detector, chosen, X = _fit_detector(torch, tset, table, classes,
                                                settings, spec, rng, progress,
                                                should_stop)
        test = chosen.split == ts.TEST
        scores = {"detector": detector_scores(
            detector.probabilities(torch, X[test]), chosen.y[test], classes,
            settings.threshold) if test.any() else None}
        namer = None
        if settings.second_look:
            namer, scores["namer"] = _fit_namer(
                torch, trunk, tset, table, classes, settings, rng, progress,
                should_stop)
    held = ts.describe_file(set_path)
    detector.report.update({"mined": mined, "split": chosen.counts()})
    counts = {"labels": int((chosen.y > 0).sum()),
              "hard_negatives": int((chosen.y == 0).sum()),
              "images": len({int(table.sources[r]) for r in chosen.rows}),
              "split": chosen.counts()}
    model = Model(detector, namer, settings.to_dict(), signature_, None,
                  counts, datetime.now(timezone.utc).strftime(
                      "%Y-%m-%dT%H:%M:%SZ"),
                  scores=scores, training_set=str(set_path))
    return TrainResult(model, applied, held, time.perf_counter() - began,
                       mined)


def _fit_detector(torch, tset, table, classes, settings, spec, rng,
                  progress, should_stop):
    chosen = choose_rows(table, classes, settings.ratio, rng)
    if not (chosen.split == ts.TRAIN).any():
        raise ValueError("nothing in the training split to learn from")
    # A head that never sees ground with nothing on it calls everything an
    # object, and its test-split scores look perfect: refused instead.
    if not ((chosen.split == ts.TRAIN) & (chosen.y == 0)).any():
        raise ValueError(NO_GROUND_TO_LEARN)
    progress("Reading the training set", 0, 1)
    X = tset.features(chosen.rows)
    fitted = train.fit_focal(
        torch, X, chosen.y, chosen.split, len(classes) + 1,
        batch=settings.batch, max_epochs=settings.epochs,
        seed=settings.seed, progress=progress, should_stop=should_stop)
    detector = train.Detector(spec, list(classes), fitted.mean, fitted.std,
                              fitted.head)
    detector.report = {"epochs": fitted.epochs,
                       "best_epoch": fitted.best_epoch,
                       "validation_loss": round(fitted.loss, 5),
                       "labels": int((chosen.y > 0).sum()),
                       "hard_negatives": int((chosen.y == 0).sum())}
    return detector, chosen, X


def mining_tiles(images, rng, area: float = MINING_AREA) -> list:
    """(image, rect) pairs: scan tiles (scan.tile_rects) of ``images``
    (update.ImageFacts) taken at random until their area is ``area``
    resampled pixels, each image's together, in its own tile order."""
    every = []
    for i, f in enumerate(images):
        width, height = resampled_size(f.width, f.height, f.scale)
        every += [(i, rect) for rect in scan.tile_rects(width, height)]
    taken, total = [], 0.0
    for k in rng.permutation(len(every)):
        if total >= area:
            break
        i, rect = every[int(k)]
        taken.append((i, rect))
        total += float(rect[2] - rect[0]) * float(rect[3] - rect[1])
    order = {pair: n for n, pair in enumerate(every)}
    taken.sort(key=lambda pair: order[pair])
    return [(images[i], rect) for i, rect in taken]


@dataclass
class Mistake:
    """A place mine() may keep: how sure the detector was of something
    there, where (the resampled picture's pixels, and the image's own),
    and - once kept - its snippet and description, cut from the tile that
    found it."""
    score: float
    rx: float
    ry: float
    x: float
    y: float
    chip: np.ndarray | None = None
    described: np.ndarray | None = None


def surest_mistakes(pool: list, reach, most: int = MINED_PER_IMAGE) -> list:
    """The surest of ``pool`` (Mistake), at most ``most``, none within
    ``reach`` (across, down, in the image's pixels) of a surer one kept;
    equal scores in the pool's order."""
    kept: list = []
    for m in sorted(pool, key=lambda m: -m.score):
        if len(kept) >= most:
            break
        if kept and not update._far_px([m.x], [m.y], [k.x for k in kept],
                                       [k.y for k in kept], reach)[0]:
            continue
        kept.append(m)
    return kept


def mine(torch, trunk, detector, tset, facts: update.Facts, classes,
         settings: Settings, rng, progress=None, should_stop=None,
         area: float = MINING_AREA) -> int:
    """The detector's surest mistakes on scan tiles of the fully labelled
    images (mining_tiles: ``area`` resampled pixels taken at random),
    added to the file as hard negatives, split like the rest. A mistake
    is a place it is at least MINED_FLOOR sure of, more than KEEP_AWAY of
    a snippet from every label and from the hard negatives already there.
    Every tile of an image is looked at, and the image keeps its
    MINED_PER_IMAGE surest, none within KEEP_AWAY of a surer one
    (surest_mistakes, after each tile: one dropped is not taken back),
    written top to bottom - an order two near-equal scores cannot swap,
    so the splits drawn do not hang on them. A mistake's snippet and
    description are cut from the tile that found it, as the scan saw it.
    Returns how many.

    2026-12-10 (Ryan: mining always trains on the most confident errors):
    before, an image kept the first it met in tile order, and once it had
    MINED_PER_IMAGE its other tiles were not looked at."""
    progress = progress or (lambda text, done, total: None)
    complete = [f for f in facts.images if f.complete]
    tiles = mining_tiles(complete, rng, area)
    table = tset.table()
    held: dict = {}
    active = table.active() & np.isin(table.kinds, (ts.MISTAKE, ts.IGNORED))
    for r in np.flatnonzero(active):
        path = table.source_paths[int(table.sources[r])]
        held.setdefault(path, []).append((table.xs[r], table.ys[r]))
    spacing = settings.pixels / 2.0
    step = scan.default_step(detector.spec)
    by_image: dict = {}
    for f, rect in tiles:
        by_image.setdefault(id(f), (f, []))[1].append(rect)
    added, done = 0, 0
    for f, rects in by_image.values():
        kept: list = []
        try:
            with f.source().resampled() as reader:
                xs, ys = scan.grid_axes(reader, step)
                reach = update.keep_away_px(f, settings.pixels)
                nx, ny = f.near()
                there = held.get(f.path, [])
                for rect in rects:
                    if should_stop is not None and should_stop():
                        raise train.Stopped()
                    done += 1
                    progress(f"Looking for mistakes on {f.name} (square "
                             f"{done} of {len(tiles)})", done - 1, len(tiles))
                    grid = scan.tile_grid(torch, trunk, detector, reader,
                                          rect, xs, ys, keep_rgb=True)
                    if grid is None:
                        continue
                    found = scan.peaks(xs[grid.c0:grid.c1],
                                       ys[grid.r0:grid.r1], grid.probs,
                                       MINED_FLOOR, spacing)
                    if not found:
                        continue
                    rx = np.array([q[0] for q in found])
                    ry = np.array([q[1] for q in found])
                    px, py = rx / reader.fx, ry / reader.fy
                    far = update._far_px(px, py, nx, ny, reach)
                    if there:
                        far &= update._far_px(px, py,
                                              [q[0] for q in there],
                                              [q[1] for q in there], reach)
                    fresh = [Mistake(float(found[k][2]), float(rx[k]),
                                     float(ry[k]), float(px[k]), float(py[k]))
                             for k in np.flatnonzero(far)]
                    if not fresh:
                        continue
                    kept = surest_mistakes(kept + fresh, reach,
                                           MINED_PER_IMAGE)
                    new = [m for m in kept if m.chip is None]
                    if not new:
                        continue
                    cx = np.array([m.rx for m in new])
                    cy = np.array([m.ry for m in new])
                    chips = grid.tile.chips(settings.pixels, cx, cy)
                    described = grid.tile.pooled(settings.pixels, cx, cy)
                    for m, chip, d in zip(new, chips, described):
                        m.chip, m.described = chip.copy(), d.copy()
        except train.Stopped:
            raise
        except Exception:  # noqa: BLE001 - an unreadable image is passed by
            continue
        if not kept:
            continue
        kept.sort(key=lambda m: (m.y, m.x))
        rows = [ts.NewRow(f.path, m.x, m.y, ts.HARD_NEGATIVE, ts.MISTAKE)
                for m in kept]
        current = tset.table()
        splits = ts.assign_splits([r.class_name for r in rows],
                                  [""] * len(rows), ts.split_counts(current),
                                  {}, settings.shares(), rng)
        for row, s_ in zip(rows, splits):
            row.split = int(s_)
        tset.append(rows, np.stack([m.chip for m in kept]),
                    np.stack([m.described for m in kept]),
                    {f.path: f.mark})
        added += len(rows)
    progress("Looking for mistakes", len(tiles), len(tiles))
    return added


def _fit_namer(torch, trunk, tset, table, classes, settings, rng, progress,
               should_stop):
    """The second look: from up to NAMER_PER_CLASS labels of each class
    (those already described first), each label's views of its own
    snippet enlarged, learnt on the train split, kept by the validate
    split, scored on the test split."""
    index = {name: i for i, name in enumerate(classes)}
    active = table.active() & (table.kinds == ts.LABEL)
    looked = set(int(r) for r in table.looked)
    chosen = []
    for name in classes:
        rows = [int(r) for r in np.flatnonzero(active)
                if table.classes[table.labels[r]] == name]
        seen = [r for r in rows if r in looked]
        fresh = [r for r in rows if r not in looked]
        rng.shuffle(seen)
        rng.shuffle(fresh)
        chosen += (seen + fresh)[:NAMER_PER_CLASS]
    chosen.sort()
    todo = [r for r in chosen if r not in looked]
    for start in range(0, len(todo), LOOK_BATCH):
        if should_stop is not None and should_stop():
            raise train.Stopped()
        progress("Describing the labels' snippets for the second look",
                 start, len(todo))
        part = todo[start:start + LOOK_BATCH]
        views = classify.describe(torch, trunk, tset.images(part), ts.VIEWS,
                                  should_stop=should_stop)
        tset.add_looks(part, np.stack(views, axis=1))
    looks = tset.looks(chosen)
    rows = [r for r in chosen if r in looks]
    if not rows:
        return None, None
    v = settings.views
    y = np.array([index[table.classes[table.labels[r]]] for r in rows])
    split = np.array([int(table.split[r]) for r in rows])
    stack = np.stack([looks[r][:v] for r in rows])      # (n, v, 512)
    train_like = split != ts.TEST
    X = stack[train_like].reshape(-1, stack.shape[-1])
    fitted = train.fit_focal(
        torch, X, np.repeat(y[train_like], v),
        np.repeat(split[train_like], v), len(classes), batch=settings.batch,
        max_epochs=settings.epochs, seed=settings.seed,
        alpha=train.class_alphas(np.bincount(y[split == ts.TRAIN],
                                             minlength=len(classes)),
                                 background=False),
        should_stop=should_stop)
    namer = classify.Classifier(classes, fitted.head, fitted.mean, fitted.std,
                                v)
    test = split == ts.TEST
    scores = None
    if test.any():
        probs = namer.probabilities(torch, [stack[test][:, k]
                                            for k in range(v)])
        scores = namer_scores(probs, y[test], classes)
    return namer, scores


# -- scanning --------------------------------------------------------------------

def _scan_one(torch, trunk, detector, namer, source, spec, threshold,
              should_stop, progress=None) -> list:
    with source.resampled() as reader:
        found = scan.find_objects(torch, trunk, detector, source, threshold,
                                  should_stop=should_stop, progress=progress,
                                  reader=reader)
        if namer is not None and found:
            classify.name_proposals(torch, trunk, namer, reader, found,
                                    spec.pixels, should_stop)
    return found


@dataclass
class ScanResult:
    records: list               # Model Review records
    covered: list               # paths of the images looked at
    unreadable: list = field(default_factory=list)  # (name, why)
    stopped: bool = False
    seconds: float = 0.0
    by_image: dict = field(default_factory=dict)    # path -> [records]

    def summary(self) -> str:
        images = len(self.covered)
        parts = [f"{len(self.records)} proposal"
                 f"{'' if len(self.records) == 1 else 's'} on {images} "
                 f"image{'' if images == 1 else 's'}"]
        if self.unreadable:
            parts.append(f"{len(self.unreadable)} could not be read")
        if self.stopped:
            parts.append("stopped early")
        return "; ".join(parts)


def scan_job(sources: list, model: Model, threshold: float, progress=None,
             should_stop=None) -> ScanResult:
    """Every image of ``sources`` scanned, image by image; a stop keeps
    what is done. Runs on a worker thread."""
    from .features import load_trunk, torch_module
    torch = torch_module()
    progress = progress or (lambda text, done, total: None)
    began = time.perf_counter()
    trunk = load_trunk(torch)
    spec = model.spec
    result = ScanResult([], [])
    for i, source in enumerate(sources):
        if should_stop is not None and should_stop():
            result.stopped = True
            break

        def tiles(done, total, i=i, source=source):
            progress(f"Looking at {source.name}", i * 100 + int(
                100 * done / max(total, 1)), len(sources) * 100)
        try:
            found = _scan_one(torch, trunk, model.detector, model.namer,
                              source, spec, threshold, should_stop, tiles)
        except train.Stopped:
            result.stopped = True
            break
        except Exception as exc:  # noqa: BLE001 - said in the summary
            result.unreadable.append((source.name,
                                      f"{type(exc).__name__}: {exc}"))
            continue
        records = [record_of(p, source, square_px(source, spec))
                   for p in found]
        result.records += records
        result.by_image[source.path] = records
        result.covered.append(source.path)
    progress("Done", len(sources) * 100, len(sources) * 100)
    result.seconds = time.perf_counter() - began
    return result
