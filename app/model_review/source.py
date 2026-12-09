"""The model team's file of mistakes, read and matched onto the project.

The file (asked for 2026-10-05, as simple as it could be made): a JSON
list, one record per chip -

    {"image": "survey_03.tif", "image_width": 8192, "image_height": 6144,
     "x": 1812.4, "y": 640.9, "class": "vessel", "score": 0.97}

``image`` is the file's name, in any directory or none: it is matched to
the project's images by name. ``x`` and ``y`` are the chip's centre in
decimal pixels of an image ``image_width`` by ``image_height``; the
project's image may be the same picture at another resolution, and the
centre is scaled across by the ratio of the sizes. (Fractions of the
image work by the same rule: width and height of 1, x and y in 0..1.)
Without a stated size the centre is taken at the image's own. ``class``
is what the model called it, ``score`` how sure it was, 0..1.

A few spellings are accepted for a field (``file`` for ``image``,
``confidence`` for ``score``, ...) and a {"chips": [...]} wrapper is
read like the bare list, so a file written casually still loads.

What is kept and what is not (the user's rules, 2026-10-05):

- a record whose class is not one of the project's classes is dropped;
- a record whose image is not in the project is rejected; the rest of
  the file still loads;
- a name the project holds twice (the same file in two groups) is
  matched by the longest shared folder tail when the record gives a
  directory, and rejected as ambiguous when it does not.

Qt-free.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .. import gdal_config
from ..debug_log import debug
from .ledger import Verdict, image_key, outcome_from_record

_IMAGE_KEYS = ("image", "file", "filename", "path", "image_path")
_X_KEYS = ("x", "pixel_x", "col", "column")
_Y_KEYS = ("y", "pixel_y", "row")
_WIDTH_KEYS = ("image_width", "width", "w")
_HEIGHT_KEYS = ("image_height", "height", "h")
_CLASS_KEYS = ("class", "predicted", "class_name", "label", "prediction")
_SCORE_KEYS = ("score", "confidence", "probability", "prob", "p")
# What the file says of the chip in words, if anything (2.9.16): the
# first of these holding a non-empty string - a null or empty one does
# not hide a later key (2.9.17); none with words means no description.
_DESCRIPTION_KEYS = ("description", "note", "comment", "reason")
_LIST_KEYS = ("chips", "items", "records", "mistakes", "predictions")
# What reading a review file may raise for the file's own fault - said as
# "Could not read ... as a file of chips" - and not for the program's
# (JSONDecodeError and UnicodeDecodeError are ValueErrors). OverflowError
# is a note's label id that is an infinite number (3.0.0: it escaped).
READ_ERRORS = (OSError, ValueError, OverflowError)


@dataclass(frozen=True)
class Candidate:
    """One chip as the file gives it."""
    index: int                  # its place in the file
    image: str                  # as written: a name, or a path
    x: float
    y: float
    image_width: int | None
    image_height: int | None
    predicted: str
    score: float
    review: dict | None = None  # the record's note (ledger.OUTCOME_KEY)
    description: str = ""       # the file's words on it (2.9.16)

    @property
    def name(self) -> str:
        return Path(self.image.replace("\\", "/")).name


@dataclass
class Chip:
    """A candidate matched onto one of the project's images.

    ``pixel_x`` / ``pixel_y`` is where the label will go: the file's
    centre until the user re-centres the chip on the object (or
    Auto-center does). ``source_x`` / ``source_y`` is the centre as the
    file gave it, which is what the memory records and the next round
    is matched by - the model will flag the same clutter near there
    again, not near where the person put the label.
    """
    key: int                    # the candidate's index: the grid's id
    image_path: str             # the project's key for the image
    image_name: str             # its file name
    group: str
    pixel_x: float              # centre at the project image's resolution
    pixel_y: float
    predicted: str
    score: float
    rescaled: bool = False      # the file stated another size
    verdict: str | None = None  # a class, ledger.IGNORE, or not yet
    earlier: Verdict | None = None   # the file's note: reviewed before
    label_gone: bool = False    # ...but the label it names is gone
    # Labels already on the image within the distance (labelled.py),
    # nearest first - the chip's own label, the note's, left out.
    near: list = field(default_factory=list)
    # A verdict on a chip labelled already goes onto that label; this
    # asks for a new label beside it instead (2.9.4).
    as_new: bool = False
    image_width: int = 0        # the image's size, for the chip's frame
    image_height: int = 0
    source_x: float = 0.0       # the centre as the file gave it
    source_y: float = 0.0
    file_x: float = 0.0         # ...as written, in the file's own pixels:
    file_y: float = 0.0         # what tells its record apart (2.9.15)
    description: str = ""       # the file's words on it (2.9.16)
    anchor_x: float = 0.0       # the centre as the project has it
    anchor_y: float = 0.0       # (2.8.11): its label's, else the
                                # file's; a move since is to import
    # The label the chip is seated on, by id (2.10.1): a note's label
    # is tested against the note's own position when taken, and once
    # held is followed wherever the map moves it.
    held: int | None = None

    def reviewed_before(self) -> bool:
        """Has the file a note on the chip that still stands: ignored,
        or a label that is still there. A note whose label went - by
        hand, or an import undone - no longer counts: the labels are
        the truth, and the chip is plain again."""
        return self.earlier is not None and not self.label_gone

    def labelled_already(self) -> bool:
        """Is there a label on the image within the distance that is
        not the chip's own (2.9.4)."""
        return not self.reviewed_before() and bool(self.near)

    def nearest(self):
        """The nearest such label (labelled.Near), or None."""
        return self.near[0] if self.near else None

    def moved(self) -> bool:
        return (self.pixel_x, self.pixel_y) != (self.source_x, self.source_y)

    def moved_since_import(self) -> bool:
        return (self.pixel_x, self.pixel_y) != (self.anchor_x, self.anchor_y)

    def settle(self):
        """The centre as it stands is what the project now has."""
        self.anchor_x, self.anchor_y = self.pixel_x, self.pixel_y

    def seat(self, pixel_x: float, pixel_y: float):
        """The project has the chip here - its label's place: the
        centre and the anchor both (2.8.14)."""
        self.recenter(pixel_x, pixel_y)
        self.settle()

    def anchor_at(self, pixel_x: float, pixel_y: float):
        """The project has the chip here, and a move staged from its
        old place stays staged: the anchor alone (2.8.17)."""
        self.anchor_x, self.anchor_y = float(pixel_x), float(pixel_y)

    def unseat(self):
        """The project has nothing of the chip: the file's centre
        is the anchor again, no label held. A move staged here stays."""
        self.anchor_x, self.anchor_y = self.source_x, self.source_y
        self.held = None

    def offset(self) -> float:
        """How far the centre has been moved from the file's, in pixels."""
        return math.hypot(self.pixel_x - self.source_x,
                          self.pixel_y - self.source_y)

    def recenter(self, pixel_x: float, pixel_y: float):
        """Put the centre - where the label will go - here, inside the
        image."""
        x, y = float(pixel_x), float(pixel_y)
        if self.image_width and self.image_height:
            x = min(max(x, 0.0), self.image_width - 1e-6)
            y = min(max(y, 0.0), self.image_height - 1e-6)
        self.pixel_x, self.pixel_y = x, y

    def restore_centre(self):
        """The centre back to where the project has it: its
        label's, when one was imported, else the file's. (Back to
        the file's whatever the project had, a cleared chip read as
        moved and importing it moved nothing, 2.8.14.)"""
        self.pixel_x, self.pixel_y = self.anchor_x, self.anchor_y


@dataclass
class MatchReport:
    """What a file came to, once matched."""
    total: int = 0              # well-formed records
    malformed: int = 0          # records that could not be read
    matched: int = 0
    duplicates: int = 0         # the same chip given twice in the file
    unknown_class: Counter = field(default_factory=Counter)  # class -> n
    no_image: Counter = field(default_factory=Counter)       # name -> n
    ambiguous: Counter = field(default_factory=Counter)      # name -> n
    unreadable: Counter = field(default_factory=Counter)     # name -> n

    @property
    def rejected(self) -> int:
        return (sum(self.no_image.values()) + sum(self.ambiguous.values())
                + sum(self.unreadable.values()))

    @property
    def dropped(self) -> int:
        return sum(self.unknown_class.values())

    def summary(self) -> str:
        parts = [f"{self.matched} chip{'' if self.matched == 1 else 's'} "
                 "matched"]
        if self.dropped:
            names = ", ".join(sorted(self.unknown_class))
            parts.append(f"{self.dropped} of a class the project does not "
                         f"have ({names})")
        if self.no_image:
            n = sum(self.no_image.values())
            parts.append(f"{n} on {len(self.no_image)} image"
                         f"{'' if len(self.no_image) == 1 else 's'} not in "
                         f"the project ({_some(self.no_image)})")
        if self.ambiguous:
            n = sum(self.ambiguous.values())
            parts.append(f"{n} on a name the project holds more than once "
                         f"({_some(self.ambiguous)})")
        if self.unreadable:
            n = sum(self.unreadable.values())
            parts.append(f"{n} on an image whose size could not be read "
                         f"({_some(self.unreadable)})")
        if self.duplicates:
            parts.append(f"{self.duplicates} given twice, folded")
        if self.malformed:
            parts.append(f"{self.malformed} record"
                         f"{'' if self.malformed == 1 else 's'} unreadable")
        return "; ".join(parts)


def _some(names, limit: int = 4) -> str:
    """A few of the names, and how many more."""
    shown = sorted(names)[:limit]
    text = ", ".join(shown)
    more = len(names) - len(shown)
    return f"{text}, and {more} more" if more > 0 else text


# -- reading --------------------------------------------------------------

def _first(record: dict, keys):
    for key in keys:
        if key in record:
            return record[key]
    return None


def _number(value) -> float | None:
    """A finite float, or None. An integer too large for a float - a
    run of hundreds of digits - is no number, as an infinite one is
    (3.0.0: its OverflowError escaped the reader)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _whole(value) -> int | None:
    number = _number(value)
    if number is None or number <= 0:
        return None
    return int(round(number))


def _text(value) -> str:
    """A string with something in it, stripped; anything else is ""."""
    return value.strip() if isinstance(value, str) else ""


def _first_text(record: dict, keys) -> str:
    """The first of ``keys`` whose value has words in it (see _text)."""
    for key in keys:
        text = _text(record.get(key))
        if text:
            return text
    return ""


def parse_candidates(data) -> tuple:
    """(candidates, malformed) from the decoded JSON: a list of records,
    or an object holding one under a known name."""
    if isinstance(data, dict):
        for key in _LIST_KEYS:
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise ValueError("not a list of chips, and no list inside")
    if not isinstance(data, list):
        raise ValueError("not a list of chips")
    candidates, malformed = [], 0
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            malformed += 1
            continue
        image = _first(record, _IMAGE_KEYS)
        x = _number(_first(record, _X_KEYS))
        y = _number(_first(record, _Y_KEYS))
        predicted = _first(record, _CLASS_KEYS)
        score = _number(_first(record, _SCORE_KEYS))
        if (not isinstance(image, str) or not image.strip() or x is None
                or y is None or not isinstance(predicted, str)
                or not predicted.strip()):
            malformed += 1
            continue
        candidates.append(Candidate(
            index=index, image=image.strip(), x=x, y=y,
            image_width=_whole(_first(record, _WIDTH_KEYS)),
            image_height=_whole(_first(record, _HEIGHT_KEYS)),
            predicted=predicted.strip(),
            score=0.0 if score is None else score,
            review=outcome_from_record(record),
            description=_first_text(record, _DESCRIPTION_KEYS)))
    return candidates, malformed


def read_candidates(path) -> tuple:
    """(candidates, malformed) from a JSON file. Raises ValueError for a
    file that is not a list of chips, OverflowError for a note whose
    label id is an infinite number, OSError/JSONDecodeError as usual:
    READ_ERRORS, which the window says as a file it could not read."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return parse_candidates(data)


# -- matching -------------------------------------------------------------

def _tail_overlap(local_path: str, given: str) -> int:
    """How many folder names, counted from the file inward, the two
    paths share."""
    local = str(local_path).replace("\\", "/").split("/")
    other = str(given).replace("\\", "/").split("/")
    shared = 0
    for a, b in zip(reversed(local[:-1]), reversed(other[:-1])):
        if a.lower() != b.lower():
            break
        shared += 1
    return shared


def file_size(path) -> tuple | None:
    """(width, height) read from the raster's header, or None."""
    try:
        with gdal_config.opened(path) as src:
            return int(src.width), int(src.height)
    except Exception as exc:                   # noqa: BLE001 - unreadable
        debug(f"model review: cannot read {path}: {type(exc).__name__}: "
              f"{exc}")
        return None


def _image_size(image, size_of) -> tuple | None:
    if image.original_width and image.original_height:
        return int(image.original_width), int(image.original_height)
    size = size_of(image.path)
    if size is not None:
        # Remembered, as Add Directory would have: the next read is free.
        image.original_width, image.original_height = size
    return size


def match_candidates(candidates, project, malformed: int = 0,
                     size_of=file_size) -> tuple:
    """(chips, report): every candidate the project can take, placed on
    its image at that image's resolution. ``size_of(path)`` reads a
    raster's size when the project did not record it."""
    report = MatchReport(total=len(candidates), malformed=malformed)
    classes = set(project.classes)
    by_name: dict = {}
    for path, image in project.images.items():
        by_name.setdefault(image_key(image.path or path), []).append(
            (path, image))
    chips = []
    seen: set = set()
    for candidate in candidates:
        if candidate.predicted not in classes:
            report.unknown_class[candidate.predicted] += 1
            continue
        # The same chip twice - a file concatenated, a run repeated - would
        # be two labels at one spot; the first stays, the rest are counted.
        # By the image as the record writes it: by its file name alone, a
        # chip on each of two same-named images in two groups was one
        # chip given twice (2.8.16).
        same = (candidate.image.replace("\\", "/").lower(),
                candidate.predicted, round(candidate.x, 1),
                round(candidate.y, 1), candidate.image_width,
                candidate.image_height)
        if same in seen:
            report.duplicates += 1
            continue
        seen.add(same)
        found = by_name.get(image_key(candidate.image), [])
        if not found:
            report.no_image[candidate.name] += 1
            continue
        if len(found) > 1:
            scores = {path: _tail_overlap(path, candidate.image)
                      for path, _image in found}
            best = max(scores.values())
            found = [(path, image) for path, image in found
                     if scores[path] == best]
            if len(found) > 1 or best == 0:
                report.ambiguous[candidate.name] += 1
                continue
        path, image = found[0]
        size = _image_size(image, size_of)
        if size is None:
            report.unreadable[candidate.name] += 1
            continue
        width, height = size
        px, py, rescaled = candidate.x, candidate.y, False
        if (candidate.image_width and candidate.image_height
                and (candidate.image_width, candidate.image_height)
                != (width, height)):
            px = candidate.x * width / candidate.image_width
            py = candidate.y * height / candidate.image_height
            rescaled = True
        # Inside the image: 0 <= x < width is what every reader needs.
        px = min(max(px, 0.0), width - 1e-6)
        py = min(max(py, 0.0), height - 1e-6)
        chip = Chip(key=candidate.index, image_path=path,
                    image_name=Path(str(image.path or path).replace(
                        "\\", "/")).name,
                    group=image.group or "", pixel_x=px, pixel_y=py,
                    predicted=candidate.predicted,
                    score=candidate.score, rescaled=rescaled,
                    image_width=width, image_height=height,
                    source_x=px, source_y=py, anchor_x=px, anchor_y=py,
                    file_x=float(candidate.x), file_y=float(candidate.y),
                    description=candidate.description)
        if candidate.review is not None:
            # The file's note (2.9.4): the chip was reviewed before.
            note = candidate.review
            chip.earlier = Verdict(
                image=chip.image_name, pixel_x=px, pixel_y=py,
                predicted=candidate.predicted, score=float(candidate.score),
                became=note["became"], label_id=note["label_id"],
                by=note["by"], at=note["at"], group=chip.group,
                label_x=note.get("label_x"), label_y=note.get("label_y"),
                source=note.get("source", ""))
        chips.append(chip)
        report.matched += 1
    return chips, report


def called(chip) -> str:
    """What the file said of the chip, in a few words: "model: vessel
    0.97"."""
    return f"model: {chip.predicted} {chip.score:.2f}"


def by_class(chips) -> dict:
    """The chips by predicted class, each list from most to least sure
    (ties in the file's order)."""
    grouped: dict = {}
    for chip in sorted(chips, key=lambda c: (-c.score, c.key)):
        grouped.setdefault(chip.predicted, []).append(chip)
    return grouped
