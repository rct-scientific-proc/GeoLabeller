"""Bringing the training set (trainingset.py) up to date with the project.

What the project says is read on the GUI thread (``project_facts``) into
ImageFacts - plain copies - and the rest runs on the worker:

``plan_update`` (no reading, no torch) compares the file's rows with the
facts and says which rows are no longer right and which to add:

- every label with a class that was not rejected is a row of its class,
  cut at its place. A label deleted, rejected, given another class or
  moved more than SAME_PLACE_PX marks its row removed, and a label without
  a row (new, moved, re-classed) gets one;
- every proposal a person ignored in Model Review is a hard negative row;
- on a fully labelled image (any label a person placed: Ryan, 2026-12-09)
  the ground away from every label is background: hard negative rows cut
  at random places more than KEEP_AWAY of a snippet from any label, in
  squares of BACKGROUND_SQUARE resampled pixels (one run of the network
  reads a square), as many in all as ``ratio`` times the labels, shared
  out over the images by their area. A background row that a new label
  now sits near, or on an image no longer fully labelled, is removed;
- an image whose pixels would now come out otherwise - its Display
  Settings or its ground size changed (``image_mark``) - has every row
  removed and is cut again; so has an image that left the project.

New rows get their split at random, every class near the shares asked
(trainingset.assign_splits): the labels of one linked object together.

``apply_update`` then reads the new rows' snippets and descriptions image
by image (features.read_places) and writes each image's as it is done, so
a Stop keeps what was read.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .. import display_settings
from ..labels import REVIEW_REJECTED
from . import trainingset as ts
from .snippet import resampled_size, scale_of
from .train import Source, Stopped

SAME_PLACE_PX = 0.5             # a label moved less keeps its row
KEEP_AWAY = 0.5                 # of a snippet: background no nearer a label
BACKGROUND_SQUARE = 512         # resampled px: background cut in squares
PER_SQUARE = 40                 # background places in one square at most


@dataclass
class FactLabel:
    id: int
    object_id: str
    x: float                    # original pixels
    y: float
    class_name: str


@dataclass
class ImageFacts:
    """One image as training sees it, copied on the GUI thread."""
    path: str
    name: str
    group: str
    width: int                  # original pixels
    height: int
    scale: tuple                # resampled px per original px
    display: object             # DisplaySettings
    mark: str                   # image_mark: how its pixels come out
    complete: bool              # every object on it is labelled
    labels: list = field(default_factory=list)      # FactLabel
    others: list = field(default_factory=list)      # (x, y): rejected labels
    ignored: list = field(default_factory=list)     # (x, y)

    def source(self, taught=None) -> Source:
        """As the scan and the miner want it: ``taught`` classes' labels
        are its objects, every other label one of its others."""
        out = Source(self.path, self.name, self.group, self.width,
                     self.height, self.scale, self.display)
        for label in self.labels:
            if taught is None or label.class_name in taught:
                out.objects.append((label.x, label.y, label.class_name))
            else:
                out.others.append((label.x, label.y))
        out.others += list(self.others)
        out.ignored = list(self.ignored)
        out.complete = self.complete
        return out

    def factors(self) -> tuple:
        out_w, out_h = resampled_size(self.width, self.height, self.scale)
        return out_w / self.width, out_h / self.height

    def area(self) -> float:
        out_w, out_h = resampled_size(self.width, self.height, self.scale)
        return float(out_w) * float(out_h)

    def near(self) -> tuple:
        """(xs, ys): every label's place, original pixels."""
        places = [(lab.x, lab.y) for lab in self.labels] + list(self.others)
        return (np.array([p[0] for p in places], np.float64),
                np.array([p[1] for p in places], np.float64))


def image_mark(image, scale, display) -> str:
    """A fingerprint of how an image's snippets come out: its Display
    Settings, its ground size and the network that describes them. A row
    cut under another mark is cut again."""
    from .features import NETWORK
    payload = json.dumps({"network": NETWORK,
                          "display": display.to_dict() if display else None,
                          "scale": [round(float(s), 9) for s in scale],
                          "size": [int(image.original_width),
                                   int(image.original_height)]},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def is_complete(image, imported: set) -> bool:
    """Every object on the image is labelled (Ryan, 2026-12-09: any label
    means all are) - unless every label on it came from the detector's
    own proposals, which say only what the detector found; or the user
    marked it a hard negative source (no objects at all)."""
    if getattr(image, "hard_negative_source", False):
        return True
    return any(label.id not in imported for label in image.labels)


@dataclass
class Facts:
    images: list                # ImageFacts, by path
    no_ground: int = 0          # images left out: not georeferenced

    def by_path(self) -> dict:
        return {f.path: f for f in self.images}

    def label_counts(self) -> dict:
        out: dict = {}
        for f in self.images:
            for label in f.labels:
                out[label.class_name] = out.get(label.class_name, 0) + 1
        return out


def project_facts(project, spec, notes) -> Facts:
    """Every image training can learn from: one with labels, a hard
    negative source, or one with ignored proposals on it - and
    georeferenced, the square being measured in metres."""
    out, no_ground = [], 0
    for image in project.images.values():
        ignored = notes.ignored.get(image.path, [])
        hard = bool(getattr(image, "hard_negative_source", False))
        if not image.labels and not hard and not ignored:
            continue
        scale = scale_of(image, spec)
        if scale is None:
            no_ground += 1
            continue
        display = display_settings.for_image(image.path)
        facts = ImageFacts(
            path=image.path, name=image.name, group=image.group or "",
            width=int(image.original_width),
            height=int(image.original_height), scale=tuple(scale),
            display=display, mark=image_mark(image, scale, display),
            complete=is_complete(image, notes.imported),
            ignored=[(float(x), float(y)) for x, y in ignored])
        for label in image.labels:
            place = (float(label.pixel_x), float(label.pixel_y))
            name = label.class_name or ""
            # A label of the class the H5 export reserves (which an import
            # can still bring) is kept away from but not learnt as a class:
            # in the file it would be a hard negative marked as a label.
            if (getattr(label, "review", "") == REVIEW_REJECTED or not name
                    or name == ts.HARD_NEGATIVE):
                facts.others.append(place)
            else:
                facts.labels.append(FactLabel(
                    int(label.id), str(getattr(label, "object_id", "") or ""),
                    place[0], place[1], name))
        out.append(facts)
    out.sort(key=lambda f: f.path)
    return Facts(out, no_ground)


def signature(facts: Facts, extra=()) -> str:
    """A fingerprint of what a training learns from: each image's labels
    (places, classes), ignored places, whether it is fully labelled and
    how its pixels come out; with ``extra`` (settings that change what
    is learnt). Equal fingerprints, nothing new to learn."""
    digest = hashlib.sha256()
    digest.update(repr(tuple(extra)).encode())
    for f in facts.images:
        digest.update(repr((
            f.path, f.mark, f.complete,
            sorted((round(lab.x, 1), round(lab.y, 1), lab.class_name)
                   for lab in f.labels),
            sorted((round(x, 1), round(y, 1)) for x, y in f.others),
            sorted((round(x, 1), round(y, 1)) for x, y in f.ignored)))
            .encode())
    return digest.hexdigest()


# -- the plan -------------------------------------------------------------------

@dataclass
class Plan:
    remove: list                # rows to mark removed
    add: list                   # trainingset.NewRow, splits set
    keep: int = 0               # rows that stay

    def counts(self) -> dict:
        out = {"remove": len(self.remove)}
        for kind, name in ts.KIND_NAMES.items():
            out[name] = sum(1 for r in self.add if r.kind == kind)
        return out


def _far(xs, ys, near_x, near_y, distance) -> np.ndarray:
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    if not len(near_x) or not len(xs):
        return np.ones(len(xs), bool)
    dx = xs[:, None] - np.asarray(near_x)[None, :]
    dy = ys[:, None] - np.asarray(near_y)[None, :]
    return (dx * dx + dy * dy).min(axis=1) > distance * distance


def keep_away_px(facts: ImageFacts, pixels: int) -> tuple:
    """KEEP_AWAY of a snippet in the image's own pixels, across and down."""
    fx, fy = facts.factors()
    return KEEP_AWAY * pixels / fx, KEEP_AWAY * pixels / fy


def _far_px(xs, ys, near_x, near_y, reach) -> np.ndarray:
    """Far by an ellipse (``reach`` across, down) from every near place."""
    rx, ry = reach
    return _far(np.asarray(xs, np.float64) / rx,
                np.asarray(ys, np.float64) / ry,
                np.asarray(near_x, np.float64) / rx,
                np.asarray(near_y, np.float64) / ry, 1.0)


def plan_update(table: ts.Table, facts: Facts, pixels: int, ratio: float,
                shares, rng) -> Plan:
    """What to remove and add to bring the file to the project (see the
    module). ``ratio``: background rows wanted, times the labels."""
    by_path = facts.by_path()
    n = len(table)
    active = table.active()
    remove = []
    source_ok = []
    for path, mark in zip(table.source_paths, table.source_marks):
        f = by_path.get(path)
        source_ok.append(f is not None and f.mark == mark)
    labels_of = {f.path: {lab.id: lab for lab in f.labels}
                 for f in facts.images}
    has_row: set = set()            # (path, label id) with a row kept
    ignored_kept: dict = {}         # path -> [ignored places with a row]
    background_held: dict = {}      # path -> background rows kept
    for r in range(n):
        if not active[r]:
            continue
        s = int(table.sources[r])
        path = table.source_paths[s]
        kind = int(table.kinds[r])
        x, y = float(table.xs[r]), float(table.ys[r])
        f = by_path.get(path)
        keep = bool(source_ok[s])
        if keep and kind == ts.LABEL:
            lab = labels_of[path].get(int(table.label_ids[r]))
            # Linked or unlinked since: cut again, so the object's views
            # are split together (2026-12-09: the row was kept unlinked,
            # and the object could be in two splits).
            keep = (lab is not None and (path, lab.id) not in has_row
                    and lab.class_name == table.classes[table.labels[r]]
                    and lab.object_id == table.object_ids[r]
                    and abs(lab.x - x) <= SAME_PLACE_PX
                    and abs(lab.y - y) <= SAME_PLACE_PX)
            if keep:
                has_row.add((path, lab.id))
        elif keep and kind == ts.IGNORED:
            keep = any(abs(ix - x) <= SAME_PLACE_PX and abs(iy - y)
                       <= SAME_PLACE_PX for ix, iy in f.ignored)
            if keep:
                ignored_kept.setdefault(path, []).append((x, y))
        elif keep:                      # background or a mistake
            nx, ny = f.near()
            keep = f.complete and bool(_far_px(
                [x], [y], nx, ny, keep_away_px(f, pixels))[0])
            if keep and kind == ts.BACKGROUND:
                background_held[path] = background_held.get(path, 0) + 1
        if not keep:
            remove.append(r)
    kept = int(active.sum()) - len(remove)

    # The labels and ignored places without a row.
    new_labels, new_ignored = [], []
    for f in facts.images:
        for lab in f.labels:
            if (f.path, lab.id) not in has_row:
                new_labels.append(ts.NewRow(f.path, lab.x, lab.y,
                                            lab.class_name, ts.LABEL,
                                            label_id=lab.id,
                                            object_id=lab.object_id))
        held = ignored_kept.get(f.path, [])
        for x, y in f.ignored:
            if not any(abs(hx - x) <= SAME_PLACE_PX and abs(hy - y)
                       <= SAME_PLACE_PX for hx, hy in held):
                new_ignored.append(ts.NewRow(f.path, x, y, ts.HARD_NEGATIVE,
                                             ts.IGNORED))
                held = held + [(x, y)]

    # Background: ratio x the labels, shared out by area.
    label_rows = len(has_row) + len(new_labels)
    complete = [f for f in facts.images if f.complete]
    wanted = int(math.ceil(max(0.0, float(ratio)) * label_rows))
    new_background = []
    area = sum(f.area() for f in complete)
    if wanted and area > 0:
        for f in complete:
            share = int(round(wanted * f.area() / area))
            short = share - background_held.get(f.path, 0)
            if short > 0:
                new_background += background_places(f, short, pixels, rng)

    # Splits: every class (the hard negatives one) near the shares.
    from_table = ts.split_counts(_without(table, remove))
    objects = ts.object_splits(_without(table, remove))
    add = new_labels + new_ignored + new_background
    splits = ts.assign_splits([r.class_name for r in add],
                              [r.object_id for r in add], from_table,
                              objects, shares, rng)
    for row, split in zip(add, splits):
        row.split = int(split)
    return Plan(sorted(remove), add, kept)


def _without(table: ts.Table, remove) -> ts.Table:
    """The table as it will be with ``remove`` removed."""
    if not len(remove):
        return table
    removed = table.removed.copy()
    removed[np.asarray(remove, np.int64)] = True
    copy = ts.Table(**{**table.__dict__, "removed": removed})
    return copy


def background_places(f: ImageFacts, count: int, pixels: int, rng) -> list:
    """``count`` NewRows of background on ``f``: random squares of
    BACKGROUND_SQUARE resampled px, up to PER_SQUARE random places in
    each more than KEEP_AWAY of a snippet from every label."""
    fx, fy = f.factors()
    out_w, out_h = resampled_size(f.width, f.height, f.scale)
    side = float(BACKGROUND_SQUARE)
    nx, ny = f.near()
    reach = keep_away_px(f, pixels)
    out = []
    squares = int(math.ceil(count / PER_SQUARE)) * 3 + 3
    for _ in range(squares):
        if len(out) >= count:
            break
        sx0 = rng.uniform(0, max(0.0, out_w - side))
        sy0 = rng.uniform(0, max(0.0, out_h - side))
        sw, sh = min(side, out_w), min(side, out_h)
        take = min(PER_SQUARE, count - len(out))
        xs = (sx0 + rng.uniform(0, sw, take * 3)) / fx
        ys = (sy0 + rng.uniform(0, sh, take * 3)) / fy
        far = _far_px(xs, ys, nx, ny, reach)
        for x, y in list(zip(xs[far], ys[far]))[:take]:
            out.append(ts.NewRow(f.path, float(x), float(y), ts.HARD_NEGATIVE,
                                 ts.BACKGROUND))
    return out


# -- reading and writing ----------------------------------------------------------

@dataclass
class Applied:
    added: dict = field(default_factory=dict)       # kind name -> rows
    removed: int = 0
    unread: int = 0             # rows on no data, or an image not read
    unreadable: list = field(default_factory=list)  # (image name, why)


def apply_update(torch, trunk, training_set: ts.TrainingSet, plan: Plan,
                 facts: Facts, progress=None, should_stop=None) -> Applied:
    """Mark the plan's removed rows, then read and add its new rows image
    by image, each image's written when it is read: a Stop (train.Stopped
    raised after the images done are in) keeps what was read."""
    progress = progress or (lambda text, done, total: None)
    out = Applied()
    training_set.set_removed(plan.remove)
    out.removed = len(plan.remove)
    by_path = facts.by_path()
    groups: dict = {}
    for row in plan.add:
        groups.setdefault(row.path, []).append(row)
    total = len(plan.add)
    done = 0
    for path, rows in groups.items():
        f = by_path[path]
        progress(f"Cutting {len(rows)} snippet{'' if len(rows) == 1 else 's'}"
                 f" of {f.name}", done, total)
        try:
            read = read_rows(torch, trunk, f, rows, training_set.pixels,
                             should_stop)
        except Stopped:
            raise                   # what is read is in the file already
        except Exception as exc:  # noqa: BLE001 - an unreadable image
            out.unreadable.append((f.name, f"{type(exc).__name__}: {exc}"))
            out.unread += len(rows)
            done += len(rows)
            continue
        chips, described, ok = read
        kept = [row for row, good in zip(rows, ok) if good]
        out.unread += len(rows) - len(kept)
        if kept:
            training_set.append(kept, chips[ok], described[ok],
                                {path: f.mark})
            for row in kept:
                name = ts.KIND_NAMES[row.kind]
                out.added[name] = out.added.get(name, 0) + 1
        done += len(rows)
    progress("The training set is up to date", total, total)
    return out


def read_rows(torch, trunk, f: ImageFacts, rows: list, pixels: int,
              should_stop=None):
    """(snippets, descriptions, read) of ``rows`` on the image ``f``."""
    from .features import read_places
    with f.source().resampled() as reader:
        rxs, rys = reader.to_resampled([r.x for r in rows],
                                       [r.y for r in rows])
        return read_places(torch, trunk, reader, rxs, rys, pixels,
                           should_stop=should_stop)
