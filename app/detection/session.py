"""Training and running the detector on a project: what the window asks
for, worked out here without Qt.

The project is read on the GUI thread (``training_sources``,
``scan_sources``) into Sources - plain copies of what the work needs - and
the work (``train_job``, ``scan_job``) runs on a thread of its own on
those, so the user can go on labelling while it runs. A job takes
``progress(text, done, total)`` and ``should_stop()``, and gives back its
result, or raises train.Stopped.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from .. import display_settings
from ..labels import REVIEW_REJECTED
from . import classify, evaluate, scan, train
from .detections import Notes, record_of
from .model import Model
from .snippet import SnippetSpec, scale_of

MIN_LABELS = 10                 # a class is taught from this many labels
CHECK_SHARE = 0.25              # of the fully labelled images, held back
CHECK_MIN_IMAGES = 4            # fully labelled images a check needs
CHECK_MAX_IMAGES = 6            # held-back images scanned at most


@dataclass
class Settings:
    """What a training is told; the window remembers them."""
    metres: float = 30.0
    pixels: int = 100
    left_out: list = field(default_factory=list)    # classes not taught
    mining: int = 1
    second_look: bool = True
    views: int = classify.VIEWS
    check: bool = True
    threshold: float = 0.5
    seed: int = 0

    def spec(self) -> SnippetSpec:
        return SnippetSpec(float(self.metres), int(self.pixels))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "Settings":
        out = cls()
        if not isinstance(data, dict):
            return out
        for key, value in data.items():
            if not hasattr(out, key):
                continue
            current = getattr(out, key)
            try:
                if isinstance(current, list):
                    value = [str(v) for v in value] \
                        if isinstance(value, list) else current
                elif isinstance(current, bool):
                    value = bool(value)
                else:
                    value = type(current)(value)
            except (TypeError, ValueError):
                continue
            setattr(out, key, value)
        try:
            out.spec()
        except ValueError:
            return cls()
        out.views = out.views if out.views in (1, 2, 8) else classify.VIEWS
        out.mining = min(max(int(out.mining), 0), 3)
        out.threshold = min(max(float(out.threshold), 0.05), 0.99)
        return out


# -- the project, read on the GUI thread -------------------------------------

def class_counts(project, notes: Notes | None = None) -> Counter:
    """Labels of each class that could be taught: not rejected."""
    counts: Counter = Counter()
    for image in project.images.values():
        for label in image.labels:
            if getattr(label, "review", "") != REVIEW_REJECTED:
                counts[label.class_name] += 1
    return counts


def taught_classes(project, settings: Settings,
                   notes: Notes | None = None) -> list[str]:
    """The classes a training would teach: MIN_LABELS labels or more,
    and not left out; in the project's order."""
    counts = class_counts(project, notes)
    order = list(project.classes) + sorted(set(counts) - set(project.classes))
    return [name for name in order
            if counts.get(name, 0) >= MIN_LABELS
            and name not in settings.left_out]


def is_complete(image, notes: Notes) -> bool:
    """Every object on the image is labelled (Ryan, 2026-12-09: any label
    means all are) - unless every label on it came from the detector's
    own proposals, which say only what the detector found."""
    return any(label.id not in notes.imported for label in image.labels)


def _source(image, spec: SnippetSpec, scale) -> train.Source:
    return train.Source(
        path=image.path, name=image.name, group=image.group or "",
        width=int(image.original_width), height=int(image.original_height),
        scale=scale, display=display_settings.for_image(image.path))


@dataclass
class Gathered:
    sources: list               # train.Source
    no_ground: int = 0          # images left out: not georeferenced
    signature: str = ""


def training_sources(project, settings: Settings, notes: Notes,
                     classes: list[str]) -> Gathered:
    """Every image training learns from: one with labels, a hard
    negative source, or one with ignored proposals on it."""
    spec = settings.spec()
    taught = set(classes)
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
        source = _source(image, spec, scale)
        for label in image.labels:
            place = (float(label.pixel_x), float(label.pixel_y))
            if (getattr(label, "review", "") != REVIEW_REJECTED
                    and label.class_name in taught):
                source.objects.append(place + (label.class_name,))
            else:
                source.others.append(place)
        source.ignored = list(ignored)
        source.complete = hard or is_complete(image, notes)
        out.append(source)
    out.sort(key=lambda s: s.path)
    return Gathered(out, no_ground, signature(out, settings, classes))


def signature(sources: list, settings: Settings, classes: list[str]) -> str:
    """A fingerprint of what a training would learn from: the places and
    classes on each image, whether it counts as fully labelled, and the
    settings. Equal fingerprints, nothing to learn anew."""
    digest = hashlib.sha256()
    digest.update(repr((settings.metres, settings.pixels, settings.mining,
                        settings.second_look, settings.views,
                        list(classes))).encode())
    for source in sources:
        digest.update(repr((source.path, source.complete,
                            sorted((round(x, 1), round(y, 1), c)
                                   for x, y, c in source.objects),
                            sorted((round(x, 1), round(y, 1))
                                   for x, y in source.others),
                            sorted((round(x, 1), round(y, 1))
                                   for x, y in source.ignored))).encode())
    return digest.hexdigest()


def needs_scan(image, notes: Notes) -> bool:
    """An image a run looks at: not fully labelled, not a hard negative
    source (all background, by the user's word)."""
    if getattr(image, "hard_negative_source", False):
        return False
    return not image.labels or not is_complete(image, notes)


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
        out.append(_source(image, spec, scale))
    return out, no_ground


def square_px(source: train.Source, spec: SnippetSpec) -> float:
    """The snippet's square in the image's own pixels."""
    return spec.pixels / max(source.scale[0], 1e-9)


# -- training -------------------------------------------------------------------

@dataclass
class TrainResult:
    model: Model
    check: dict | None          # the held-back check's scores, or None
    check_note: str = ""        # why there was no check
    seconds: float = 0.0


def _check_radius(source: train.Source, spec: SnippetSpec) -> float:
    """A label counts as found within a quarter of the square."""
    return 0.25 * square_px(source, spec)


def _check_sets(sources, settings: Settings, rng):
    """(held back, note): fully labelled images with taught objects."""
    complete = [i for i, s in enumerate(sources) if s.complete and s.objects]
    if not settings.check:
        return [], "the check was switched off"
    if len(complete) < CHECK_MIN_IMAGES:
        return [], (f"a check needs {CHECK_MIN_IMAGES} fully labelled "
                    f"images; there are {len(complete)}")
    count = min(CHECK_MAX_IMAGES,
                max(1, int(round(CHECK_SHARE * len(complete)))))
    held = sorted(int(i) for i in rng.choice(complete, count, replace=False))
    return held, ""


def train_job(sources: list, classes: list[str], settings: Settings,
              signature_: str = "", progress=None, should_stop=None
              ) -> TrainResult:
    """Read, check (a quarter of the fully labelled images held back,
    trained without and scanned), then train on everything. Runs on a
    worker thread."""
    from .features import load_trunk, torch_module
    torch = torch_module()
    progress = progress or (lambda text, done, total: None)
    began = time.perf_counter()
    spec = settings.spec()
    rng = np.random.default_rng(settings.seed)
    if not classes:
        raise ValueError(f"no class has {MIN_LABELS} labels to learn from")
    progress("Loading ResNet18", 0, 1)
    trunk = load_trunk(torch)
    squares = train.plan(sources, rng)
    described = train.describe(torch, trunk, sources, squares, classes, spec,
                               rng, progress, should_stop)
    if not any((d.y > 0).any() for d in described):
        raise ValueError("none of the labels could be read")
    chips = targets = owners = None
    named = None
    if settings.second_look:
        chips, targets, owners = classify.label_chips(
            sources, classes, spec, rng, progress=progress,
            should_stop=should_stop)
        if len(chips):
            progress("Describing the labels' snippets", 0, 1)
            named = classify.describe(torch, trunk, chips, settings.views)
    held, check_note = _check_sets(sources, settings, rng)
    check = None
    if held:
        progress("Checking on held-back images", 0, 1)
        kept = [d for d in described if d.source not in held]
        trial = train.fit(torch, kept, classes, spec, settings.mining,
                          settings.seed, should_stop=should_stop)
        trial_namer = None
        if named is not None:
            mask = ~np.isin(owners, held)
            if mask.any() and len(set(targets[mask])) >= 1:
                trial_namer = classify.fit_classifier(
                    torch, [view[mask] for view in named], targets[mask],
                    classes, settings.views, seed=settings.seed,
                    should_stop=should_stop)
        check = _run_check(torch, trunk, trial, trial_namer,
                           [sources[i] for i in held], settings, progress,
                           should_stop)
    progress("Training on everything", 0, 1)
    detector = train.fit(torch, described, classes, spec, settings.mining,
                         settings.seed, progress, should_stop)
    namer = None
    if named is not None:
        namer = classify.fit_classifier(torch, named, targets, classes,
                                        settings.views, seed=settings.seed,
                                        should_stop=should_stop)
    counts = {"images": len({d.source for d in described}),
              "labels": sum(len(s.objects) for s in sources),
              "complete": sum(1 for s in sources if s.complete),
              "ignored": sum(len(s.ignored) for s in sources),
              "tiles": len(described)}
    model = Model(detector, namer, settings.to_dict(), signature_, check,
                  counts, datetime.now(timezone.utc).strftime(
                      "%Y-%m-%dT%H:%M:%SZ"))
    return TrainResult(model, check, check_note,
                       time.perf_counter() - began)


def _run_check(torch, trunk, detector, namer, held, settings, progress,
               should_stop) -> dict:
    spec = settings.spec()
    proposals, known = [], []
    for i, source in enumerate(held):
        progress(f"Checking on {source.name}", i, len(held))
        found = _scan_one(torch, trunk, detector, namer, source, spec,
                          evaluate_floor(settings), should_stop)
        proposals += found
        radius = _check_radius(source, spec)
        known += [evaluate.Known(source.name, x, y, name, radius)
                  for x, y, name in source.objects]
    records = evaluate.match(proposals, known)
    result = evaluate.summary(records, known, len(held),
                              thresholds=(settings.threshold,))
    row = result["rows"][0]
    return {"images": len(held), "objects": result["objects"],
            "average_precision": round(result["average_precision"], 4),
            "threshold": settings.threshold,
            "recall": round(row["recall"], 4),
            "precision": round(row["precision"], 4),
            "false_per_image": round(row["false_per_image"], 3),
            "class_right": round(row["class_right"], 4)}


def evaluate_floor(settings: Settings) -> float:
    """Proposals kept for scoring a check: below the threshold too, so
    average precision sees the whole curve."""
    return min(0.1, settings.threshold)


def check_summary(check: dict | None) -> str:
    if not check:
        return ""
    return (f"Held back {check['images']} image"
            f"{'' if check['images'] == 1 else 's'} "
            f"({check['objects']} objects): at {check['threshold']:.2f} it "
            f"found {check['recall']:.0%}, {check['precision']:.0%} of what "
            f"it proposed was right, {check['false_per_image']:.1f} false "
            f"a image, class right {check['class_right']:.0%}; average "
            f"precision {check['average_precision']:.2f}")


# -- scanning --------------------------------------------------------------------

def _scan_one(torch, trunk, detector, namer, source, spec, threshold,
              should_stop, progress=None) -> list:
    with source.resampled() as reader:
        found = scan.find_objects(torch, trunk, detector, source, threshold,
                                  should_stop=should_stop, progress=progress,
                                  reader=reader)
        if namer is not None and found:
            classify.name_proposals(torch, trunk, namer, reader, found,
                                    spec.pixels)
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
