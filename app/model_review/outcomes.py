"""The review file as the memory (2.9.4).

Model Review used to keep what each chip became in the project file
(top-level "model_review", formats 5.0 to 5.2). The users asked for
that history out of the project: the labels are the truth of what is
labelled, and a chip near one is told so by comparison with them
(labelled.py), every time, as labels come and go. What a label cannot
carry - a chip looked at and ignored, and which label an import made
or took over for a chip - is written back into the review file itself,
on the chip's own record, under "review":

    {"image": "survey_03.tif", "x": 1812.4, "y": 640.9, "class": "vessel",
     "score": 0.97,
     "review": {"became": "vessel", "label_id": 12,
                "label_x": 1820.0, "label_y": 644.5,
                "by": "Ryan", "at": "2026-10-27T10:00:00Z"}}

"became" is a class name, or "ignore". "label_x" / "label_y" is where
the label was when the note was written, in pixels at the project's
resolution (2.10.1): what the chip finds its own label by on the next
open, whatever the chip size is set to. An open writes the place of a
note of before 2.10.1, which has none (2.10.2), and never rewrites one
a note stores (2.10.3). The file is rewritten whole and
atomically with every other field as it was - and every key of another
tool's inside a note (2.10.3) - so the model team's file
stays theirs with a note per chip. A file that cannot be written - read
only, a share without rights - is said once; the chips keep their
outcomes for the session.

Qt-free.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .ledger import NOTE_KEYS, OUTCOME_KEY, image_key, outcome_to_dict
from .source import (_CLASS_KEYS, _IMAGE_KEYS, _LIST_KEYS, _X_KEYS,
                     _Y_KEYS, _first, _number)


def _records_of(data):
    """The list of records inside the decoded JSON - the list itself,
    so a change to a record is a change to ``data``."""
    if isinstance(data, dict):
        for key in _LIST_KEYS:
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError("not a list of chips, and no list inside")
    if not isinstance(data, list):
        raise ValueError("not a list of chips")
    return data


def write_outcomes(path, outcomes: dict, misplaced=None,
                   anchors=None) -> int:
    """Write ``outcomes`` - record index -> Verdict, or None to take a
    note away - into the file at ``path``, every other field kept, and
    atomically: the file is whole or untouched. Returns how many
    records changed. OSError when the file cannot be written. A record
    that is no longer the chip's - the file replaced since it was
    opened, its image another - takes no note; its index goes into
    ``misplaced`` when a list is given (2.9.6).

    ``anchors`` - record index -> (image name, x, y, predicted class),
    the chip's record as it was opened - tells the chip's record from
    another at its index: a file rewritten in place since it was
    opened, with the first verdicts kept, took a note written by index
    and image alone onto another spot, which then hid as done and
    claimed the label (2.9.15)."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    records = _records_of(data)
    anchors = anchors or {}
    changed = 0
    for index, verdict in outcomes.items():
        if not (0 <= index < len(records)) or not isinstance(records[index],
                                                              dict):
            if misplaced is not None:
                misplaced.append(index)
            continue
        record = records[index]
        anchor = anchors.get(index)
        image = verdict.image if verdict is not None else (
            anchor[0] if anchor else None)
        if not _same_record(record, image, anchor):
            if misplaced is not None:
                misplaced.append(index)
            continue
        if verdict is None:
            if record.pop(OUTCOME_KEY, None) is not None:
                changed += 1
        else:
            note_into(record, verdict)
            changed += 1
    if not changed:
        return 0
    # The team's own characters kept, not escaped: the file stays theirs
    # to read (2.9.6) - but half a surrogate pair, which a \ud800 escape
    # reads as and UTF-8 cannot hold, is U+FFFD (3.0.0: the write raised
    # UnicodeEncodeError, and every verdict after it went unnoted).
    text = whole_characters(json.dumps(data, indent=1, ensure_ascii=False))
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, path)
    finally:
        # Only a write that failed leaves one: a read-only file, which
        # an open may now try to write (the labels' places, 2.10.2),
        # would gain a copy of itself beside it at every open.
        temp.unlink(missing_ok=True)
    return changed


_HALF_PAIRS = re.compile("[\ud800-\udfff]")


def whole_characters(text: str) -> str:
    """``text`` with every half of a surrogate pair - all a decoded
    JSON string can hold of one: json pairs two halves that meet - as
    U+FFFD, the character a UTF-8 reader makes of one (3.0.0)."""
    return _HALF_PAIRS.sub("\ufffd", text)


def note_into(record: dict, verdict):
    """The verdict's note onto the record, merged into the note it has
    (retest 2026-11-16 R2, 2.10.3): the keys GeoLabeller writes are set,
    or taken away where the verdict has none; any other key - another
    tool's, inside "review" - is kept. Replaced whole, such a key went
    at the first write, and since 2.10.2 an open writes old notes."""
    note = outcome_to_dict(verdict)
    old = record.get(OUTCOME_KEY)
    if not isinstance(old, dict):
        record[OUTCOME_KEY] = note
        return
    for key in NOTE_KEYS:
        if key not in note:
            old.pop(key, None)
    old.update(note)


def _same_record(record: dict, image, anchor) -> bool:
    """Is the record the chip's: its image the note's, by file name -
    the one thing both are sure to agree on - and, with the chip's
    record as opened in hand (``anchor``), at the same spot and of the
    same class, which tell it from the record a rewritten file put at
    its index. Without an anchor, the image is all there is to check."""
    name = None
    for key in _IMAGE_KEYS:
        if isinstance(record.get(key), str):
            name = record[key]
            break
    if (name is not None and image is not None
            and image_key(name) != image_key(image)):
        return False
    if anchor is None:
        return True
    _image, x, y, predicted = anchor
    record_x = _number(_first(record, _X_KEYS))
    record_y = _number(_first(record, _Y_KEYS))
    if (record_x is None or record_y is None
            or abs(record_x - float(x)) > 0.5
            or abs(record_y - float(y)) > 0.5):
        return False
    found = _first(record, _CLASS_KEYS)
    return not isinstance(found, str) or found.strip() == predicted
