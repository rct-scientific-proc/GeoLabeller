"""The detector's two files beside the project, and what the proposals
file remembers.

    project.geolabel -> project.detections.json   the proposals, in Model
                                                  Review's format
                     -> project.detector.h5       the trained detector
                                                  (model.py; a .detector.pt
                                                  before 2026-12-09 still
                                                  reads)

The proposals file is also the memory of what a person said of them:
Model Review writes each verdict into it as a note on the proposal's
record (model_review/outcomes.py). So a run adds to the file rather than
replacing it - Find Candidates' rule (2.9.4-2.10.2, outcomes.keep_earlier):
a proposal found again takes the note of the one it replaces; an answered
one not found again stays; and every record of an image the run did not
look at stays as it was. Only the unanswered proposals of the images
looked at are replaced by the run's.

Training reads the notes back (``read_notes``): an ignored proposal is
background at its place, and a label made from a proposal is one the
detector found, not one a person placed - an image whose labels all came
that way is not fully labelled.

Qt-free.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..model_review.ledger import DEFAULT_TOLERANCE_PX, IGNORE
from ..model_review.outcomes import _named_among, keep_earlier, read_records
from ..version import app_version

PROPOSALS_SUFFIX = ".detections.json"
DETECTOR_SUFFIX = ".detector.h5"
OLD_DETECTOR_SUFFIX = ".detector.pt"     # formats 1 and 2 (torch.save's)


def proposals_path(project_path) -> Path:
    path = Path(project_path)
    return path.with_name(path.stem + PROPOSALS_SUFFIX)


def detector_path(project_path) -> Path:
    """Where a training keeps the detector."""
    path = Path(project_path)
    return path.with_name(path.stem + DETECTOR_SUFFIX)


def kept_detector(project_path) -> "Path | None":
    """The detector beside the project to read: detector_path's, else
    one kept before format 3 (.detector.pt), else None."""
    path = detector_path(project_path)
    if path.exists():
        return path
    old = path.with_name(Path(project_path).stem + OLD_DETECTOR_SUFFIX)
    return old if old.exists() else None


def record_of(proposal, source, square_px: float) -> dict:
    """A proposal (scan.Proposal on a train.Source) as Model Review's
    record. ``square_px`` is the snippet's square in the image's own
    pixels: half of it is the size a re-run's proposal may lie off the
    one before and still be it (carry_over's reach)."""
    return {
        "image": source.path,
        "image_width": int(source.width),
        "image_height": int(source.height),
        "x": round(float(proposal.x), 2),
        "y": round(float(proposal.y), 2),
        "class": proposal.class_name,
        "score": round(float(proposal.score), 4),
        "class_score": round(float(proposal.class_score), 4),
        "size_px": round(float(square_px) / 2.0, 1),
        "description": (f"Detector: {proposal.score:.0%} sure something is "
                        f"here, {proposal.class_score:.0%} that it is a "
                        f"{proposal.class_name}"),
    }


@dataclass
class Written:
    chips: int = 0              # records in the file now
    kept: int = 0               # answered, on images looked at, not found again
    elsewhere: int = 0          # on images the run did not look at
    set_aside: str = ""         # the name an unreadable file was kept under


def aside_path(path) -> Path:
    """Where an unreadable proposals file at ``path`` is kept: beside
    it, "<name>.unreadable.json", then "-2", "-3"... when that is taken."""
    path = Path(path)
    stem = path.name[:-len(".json")] if path.name.endswith(".json") \
        else path.name
    number = 1
    while True:
        tail = "" if number == 1 else f"-{number}"
        aside = path.with_name(f"{stem}.unreadable{tail}.json")
        if not aside.exists():
            return aside
        number += 1


def write(path, records: list, covered, images, meta: dict | None = None,
          tolerance: float = DEFAULT_TOLERANCE_PX) -> Written:
    """Write the run's ``records`` into the file at ``path`` with what
    it keeps (see the module). ``covered``: the paths of the images the
    run looked at; ``images``: the paths of the project's images, by
    which an earlier record names its image. The file is read here, as
    it stands - a verdict given while the run was under way is kept -
    and replaced whole or not at all: an OSError when the one there
    cannot be opened (it must not pass for empty) or the new one cannot
    be written.

    A file there that is not a proposals file (not UTF-8, not JSON, or
    holding no list of chips) is not written over: it is kept beside
    as aside_path names it, and the run's file written new (2026-12-09:
    it was taken for empty and replaced, any notes in it lost)."""
    path = Path(path)
    set_aside = ""
    try:
        earlier, notes = read_records(path, strict=True)
    except ValueError:
        aside = aside_path(path)
        os.replace(path, aside)
        set_aside = aside.name
        earlier, notes = [], {}
    kept, answers, elsewhere = keep_earlier(
        records, earlier, notes, list(covered), list(images) or list(covered),
        tolerance)
    data = {
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "creator": f"GeoLabeller {app_version()}",
    }
    data.update(meta or {})
    data["chips"] = list(records) + kept
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)    # only a failed write leaves one
    return Written(len(data["chips"]), answers, elsewhere, set_aside)


@dataclass
class Notes:
    """What the proposals file says people did with its proposals."""
    imported: set = field(default_factory=set)      # label ids made or
                                                    # taken over from one
    ignored: dict = field(default_factory=dict)     # image path -> [(x, y)]
    noted: int = 0


def read_notes(path, images) -> Notes:
    """The notes of the file at ``path`` (none when there is no file, or
    one that cannot be read: training does without them), placed on the
    project images of ``images`` (paths) its records name."""
    out = Notes()
    try:
        records, notes = read_records(path)
    except OSError:
        return out
    named = _named_among(list(images))
    for index, verdict in notes.items():
        out.noted += 1
        if verdict.became == IGNORE:
            record = records[index] if index < len(records) else None
            image = named(verdict.image) if not isinstance(record, dict) \
                else named(str(record.get("image", verdict.image)))
            if image is not None:
                out.ignored.setdefault(image, []).append(
                    (float(verdict.pixel_x), float(verdict.pixel_y)))
        elif verdict.label_id is not None:
            out.imported.add(int(verdict.label_id))
    return out
