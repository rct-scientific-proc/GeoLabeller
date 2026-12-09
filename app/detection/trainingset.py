"""The training set (Ryan, 2026-12-09): the snippet of every label, cut at
the square's size in metres and resampled to the snippet size, and
snippets of the ground nobody labelled on fully labelled images - the
hard negatives - kept in an HDF5 file that grows as labels are added.

It is a file in MIC's format (MIC/h5_format.md), so the ML team's trainer
reads it as it is: ``images`` (the snippets as the app draws them),
``labels``, ``gt``, ``split`` (0 train, 1 validate, 2 test), ``classes``
with ``hard_negative`` last, and ``removed`` for rows no longer wanted.
Beside those, aligned to the rows: which label a row was cut for, what
kind of row it is, where it was cut, and its description as the scan
computes one (``features``: ResNet18's cells round the place, pooled), so
a training reads no imagery. The second look's descriptions of each
label's snippet (eight views, enlarged) are kept in a table of their own.

Rows are only ever added. A label that is deleted, moved or given
another class marks its row ``removed`` and gets a new one; a row's split
never changes unless the user asks for the set to be split again. The
row count is written last, so an update cut short leaves the file as it
was (the rows past the count are dropped when it is next opened).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from . import features as _features

FORMAT = 1
MARK = "geolabeller_training"               # the attribute that says it is one
HARD_NEGATIVE = "hard_negative"             # MIC's class, always last
LABEL, BACKGROUND, IGNORED, MISTAKE = 0, 1, 2, 3
KIND_NAMES = {LABEL: "label", BACKGROUND: "background", IGNORED: "ignored",
              MISTAKE: "mistake"}
TRAIN, VALIDATE, TEST = 0, 1, 2
SPLIT_NAMES = ("train", "validate", "test")
FEATURES = 512
VIEWS = 8                                   # the second look's, all kept
META_CHUNK = 4096
FEATURE_CHUNK = 256

_ROW_COLUMNS = (("labels", "uint16"), ("gt", "bool"), ("split", "uint8"),
                ("removed", "bool"), ("label_ids", "int64"),
                ("kinds", "uint8"), ("sources", "int32"),
                ("xs", "float64"), ("ys", "float64"))
_TEXT = h5py.string_dtype("utf-8")


def default_path(project_path, metres: float, pixels: int) -> Path:
    """The training set beside a project for a square and snippet size
    (unless the user chose another file): one a size, so a change of the
    square starts another and going back finds the first again."""
    path = Path(project_path)
    return path.with_name(f"{path.stem}.training-{float(metres):g}m-"
                          f"{int(pixels)}px.h5")


class NotATrainingSet(ValueError):
    """The file holds something else (an HDF5 export, say)."""


class OtherSize(ValueError):
    """The file holds snippets of another square or snippet size."""

    def __init__(self, metres: float, pixels: int):
        super().__init__(f"it holds {metres:g} m snippets at {pixels} px")
        self.metres, self.pixels = metres, pixels


@dataclass
class NewRow:
    """A row to add: where it is cut, what it is."""
    path: str
    x: float                    # the image's own pixels
    y: float
    class_name: str             # HARD_NEGATIVE for every kind but LABEL
    kind: int
    split: int = TRAIN
    label_id: int = -1
    object_id: str = ""


@dataclass
class Table:
    """Every row's facts (no pixels, no descriptions)."""
    classes: list
    labels: np.ndarray
    gt: np.ndarray
    split: np.ndarray
    removed: np.ndarray
    label_ids: np.ndarray
    kinds: np.ndarray
    sources: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    object_ids: list
    source_paths: list
    source_marks: list
    looked: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def class_names(self) -> list:
        return [self.classes[i] for i in self.labels]

    def active(self) -> np.ndarray:
        return ~self.removed


def _decode(values) -> list:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v)
            for v in values]


_ATTRS = ("metres", "pixels", "rows", "looks", "sources_count")
# The datasets each count (an attribute) says how many rows of are in.
_COUNTED = (("rows", ("images", "object_ids", "features")
             + tuple(name for name, _d in _ROW_COLUMNS)),
            ("looks", ("look_rows", "look_features")),
            ("sources_count", ("source_paths", "source_marks")))
_DATASETS = ("classes",) + tuple(name for _c, names in _COUNTED
                                 for name in names)


def _damage(f) -> str | None:
    """What makes a file marked as a training set unusable, or None. Its
    classes must end with hard_negative, once (MIC's rule): ensure_classes
    and the hard negatives' index rely on it. A dataset may hold more rows
    than its count (an update cut short), never fewer."""
    missing = ([name for name in _ATTRS if name not in f.attrs]
               + [name for name in _DATASETS if name not in f])
    if missing:
        return f"it is damaged (it has no {', '.join(missing)})"
    short = [name for count, names in _COUNTED for name in names
             if f[name].shape[0] < int(f.attrs[count])]
    if short:
        return f"it is damaged (rows missing from {', '.join(short)})"
    classes = _decode(f["classes"][()])
    if classes.count(HARD_NEGATIVE) != 1 or classes[-1] != HARD_NEGATIVE:
        return f"its classes do not end with {HARD_NEGATIVE}, as MIC's must"
    return None


class TrainingSet:
    """An open training set: ``TrainingSet(path, metres, pixels)`` makes
    one where there is none. Raises NotATrainingSet for another kind of
    file and OtherSize for one of another snippet; ``close()`` when
    done (or use it as a context manager)."""

    def __init__(self, path, metres: float, pixels: int, create=True):
        self.path = Path(path)
        # A folder first: on Windows its size is 0, and it was "not found"
        # or "a folder" by whether one might be made (2026-12-09).
        if self.path.is_dir():
            raise NotATrainingSet("it is a folder")
        there = self.path.exists() and self.path.stat().st_size > 0
        if not there and not create:
            raise FileNotFoundError(str(self.path))
        if not there and (metres is None or pixels is None):
            raise ValueError("a new training set needs its square and its "
                             "snippet size")
        self._f = h5py.File(self.path, "a" if there else "w")
        try:
            if there:
                self._check(metres, pixels)
                self._drop_uncommitted()
            else:
                self._create(metres, pixels)
            self.metres = float(self._f.attrs["metres"])
            self.pixels = int(self._f.attrs["pixels"])
        except BaseException:
            self._f.close()
            self._f = None
            if not there:
                self.path.unlink(missing_ok=True)   # nothing half made
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    # -- layout -------------------------------------------------------------

    def _create(self, metres: float, pixels: int):
        f = self._f
        p = int(pixels)
        f.create_dataset("images", shape=(0, p, p, 3),
                         maxshape=(None, p, p, 3), dtype="uint8",
                         chunks=(1, p, p, 3), compression="gzip",
                         compression_opts=4)
        for name, dtype in _ROW_COLUMNS:
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype,
                             chunks=(META_CHUNK,))
        f.create_dataset("object_ids", shape=(0,), maxshape=(None,),
                         dtype=_TEXT, chunks=(META_CHUNK,))
        f.create_dataset("features", shape=(0, FEATURES),
                         maxshape=(None, FEATURES), dtype="float16",
                         chunks=(FEATURE_CHUNK, FEATURES))
        for name in ("source_paths", "source_marks"):
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=_TEXT,
                             chunks=(256,))
        f.create_dataset("look_rows", shape=(0,), maxshape=(None,),
                         dtype="int64", chunks=(META_CHUNK,))
        f.create_dataset("look_features", shape=(0, VIEWS, FEATURES),
                         maxshape=(None, VIEWS, FEATURES), dtype="float16",
                         chunks=(64, VIEWS, FEATURES))
        f.create_dataset("classes", data=np.array([HARD_NEGATIVE],
                                                  dtype=_TEXT))
        f.attrs[MARK] = FORMAT
        f.attrs["metres"] = float(metres)
        f.attrs["pixels"] = int(pixels)
        f.attrs["height"] = f.attrs["width"] = int(pixels)
        f.attrs["channels"] = 3
        f.attrs["trunk"] = _features.NETWORK
        f.attrs["rows"] = 0
        f.attrs["looks"] = 0
        f.attrs["sources_count"] = 0
        f.attrs["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _check(self, metres: float, pixels: int):
        f = self._f
        if MARK not in f.attrs:
            raise NotATrainingSet(
                "it is not a Find Objects training set" + (
                    " (it looks like an HDF5 export: GeoLabeller adds to "
                    "an export only through Export)" if "images" in f
                    else ""))
        if int(f.attrs[MARK]) > FORMAT:
            raise NotATrainingSet("a newer GeoLabeller wrote it")
        damage = _damage(f)
        if damage:
            raise NotATrainingSet(damage)
        held = (float(f.attrs["metres"]), int(f.attrs["pixels"]))
        if metres is not None and (abs(held[0] - float(metres)) > 1e-6
                                   or held[1] != int(pixels)):
            raise OtherSize(*held)

    def _drop_uncommitted(self):
        """Rows past the committed count are an update cut short."""
        f = self._f
        rows, looks = int(f.attrs["rows"]), int(f.attrs["looks"])
        sources = int(f.attrs["sources_count"])
        for name in ("images", "object_ids", "features") + tuple(
                name for name, _d in _ROW_COLUMNS):
            if f[name].shape[0] != rows:
                f[name].resize(rows, axis=0)
        for name in ("look_rows", "look_features"):
            if f[name].shape[0] != looks:
                f[name].resize(looks, axis=0)
        for name in ("source_paths", "source_marks"):
            if f[name].shape[0] != sources:
                f[name].resize(sources, axis=0)

    # -- reading ------------------------------------------------------------

    def __len__(self) -> int:
        return int(self._f.attrs["rows"])

    @property
    def classes(self) -> list:
        return _decode(self._f["classes"][()])

    def table(self) -> Table:
        f = self._f
        n = len(self)
        columns = {name: f[name][:n] for name, _d in _ROW_COLUMNS}
        return Table(
            classes=self.classes, object_ids=_decode(f["object_ids"][:n]),
            source_paths=_decode(f["source_paths"][()]),
            source_marks=_decode(f["source_marks"][()]),
            looked=f["look_rows"][:int(f.attrs["looks"])], **columns)

    def features(self, rows) -> np.ndarray:
        """(len(rows), 512) float32, in the order given."""
        return self._read_rows("features", rows).astype(np.float32)

    def images(self, rows) -> np.ndarray:
        return self._read_rows("images", rows)

    def _read_rows(self, name, rows) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        if not len(rows):
            return np.zeros((0,) + self._f[name].shape[1:],
                            self._f[name].dtype)
        order = np.argsort(rows)
        sorted_rows = rows[order]
        unique, inverse = np.unique(sorted_rows, return_inverse=True)
        data = self._f[name]
        # Read in runs of consecutive rows: h5py's fancy indexing is slow
        # row by row on a chunked dataset.
        parts, start = [], 0
        while start < len(unique):
            end = start + 1
            while end < len(unique) and unique[end] == unique[end - 1] + 1:
                end += 1
            parts.append(data[unique[start]:unique[end - 1] + 1])
            start = end
        block = np.concatenate(parts)[inverse]
        out = np.empty_like(block)
        out[order] = block
        return out

    def looks(self, rows) -> dict:
        """{row: (VIEWS, 512) float32} for those of ``rows`` looked at."""
        f = self._f
        held = f["look_rows"][:int(f.attrs["looks"])]
        where = {int(r): i for i, r in enumerate(held)}
        wanted = [(int(r), where[int(r)]) for r in rows if int(r) in where]
        if not wanted:
            return {}
        idx = np.array([i for _r, i in wanted])
        feats = self._read_rows("look_features", idx).astype(np.float32)
        return {r: feats[k] for k, (r, _i) in enumerate(wanted)}

    # -- writing ------------------------------------------------------------

    def ensure_classes(self, names) -> list:
        """The class list with ``names`` in it, before hard_negative (MIC:
        always last, as opening the file checked); the hard negatives'
        indices follow it."""
        classes = self.classes
        new = [n for n in dict.fromkeys(names)
               if n and n != HARD_NEGATIVE and n not in classes]
        if not new:
            return classes
        old_hn = classes.index(HARD_NEGATIVE)
        classes = [c for c in classes if c != HARD_NEGATIVE] + new \
            + [HARD_NEGATIVE]
        new_hn = len(classes) - 1
        labels = self._f["labels"]
        n = len(self)
        for start in range(0, n, 1 << 20):
            block = labels[start:min(n, start + (1 << 20))]
            block[block == old_hn] = new_hn
            labels[start:start + len(block)] = block
        del self._f["classes"]
        self._f.create_dataset("classes", data=np.array(classes, dtype=_TEXT))
        return classes

    def source_index(self, path: str, mark: str) -> int:
        """The index of ``path`` in the source table, read with display
        ``mark``: a new entry when the path is new or its mark changed."""
        f = self._f
        count = int(f.attrs["sources_count"])
        paths = _decode(f["source_paths"][:count])
        marks = _decode(f["source_marks"][:count])
        for i in range(count - 1, -1, -1):
            if paths[i] == path and marks[i] == mark:
                return i
        for name, value in (("source_paths", path), ("source_marks", mark)):
            f[name].resize(count + 1, axis=0)
            f[name][count] = value
        f.attrs["sources_count"] = count + 1
        return count

    def append(self, rows: list, images: np.ndarray, features: np.ndarray,
               marks: dict) -> range:
        """Add ``rows`` (NewRow) with their snippets and descriptions;
        ``marks`` gives each path's display fingerprint. Returns the
        rows' indices."""
        if not rows:
            return range(len(self), len(self))
        _refuse(rows, images, features, self.pixels)
        f = self._f
        classes = self.ensure_classes([r.class_name for r in rows])
        index = {name: i for i, name in enumerate(classes)}
        sources = {path: self.source_index(path, marks.get(path, ""))
                   for path in dict.fromkeys(r.path for r in rows)}
        n, k = len(self), len(rows)
        values = {
            "labels": np.array([index[r.class_name] for r in rows], "uint16"),
            "gt": np.array([r.kind == LABEL for r in rows], bool),
            "split": np.array([r.split for r in rows], "uint8"),
            "removed": np.zeros(k, bool),
            "label_ids": np.array([r.label_id for r in rows], "int64"),
            "kinds": np.array([r.kind for r in rows], "uint8"),
            "sources": np.array([sources[r.path] for r in rows], "int32"),
            "xs": np.array([r.x for r in rows], "float64"),
            "ys": np.array([r.y for r in rows], "float64"),
        }
        for name, data in values.items():
            f[name].resize(n + k, axis=0)
            f[name][n:] = data
        f["object_ids"].resize(n + k, axis=0)
        f["object_ids"][n:] = [r.object_id or "" for r in rows]
        f["images"].resize(n + k, axis=0)
        f["images"][n:] = np.asarray(images, np.uint8)
        f["features"].resize(n + k, axis=0)
        f["features"][n:] = np.asarray(features, np.float16)
        # An image's rows are cut again when the network changes
        # (update.image_mark), so this names the one the rows came from.
        f.attrs["trunk"] = _features.NETWORK
        f.attrs["rows"] = n + k             # last: the rows are in
        f.flush()
        return range(n, n + k)

    def add_looks(self, rows, looks: np.ndarray):
        """The second look's descriptions (len(rows), VIEWS, 512) of rows."""
        if not len(rows):
            return
        f = self._f
        n, k = int(f.attrs["looks"]), len(rows)
        f["look_rows"].resize(n + k, axis=0)
        f["look_rows"][n:] = np.asarray(rows, "int64")
        f["look_features"].resize(n + k, axis=0)
        f["look_features"][n:] = np.asarray(looks, np.float16)
        f.attrs["looks"] = n + k
        f.flush()

    def set_removed(self, rows):
        rows = sorted(set(int(r) for r in rows))
        if not rows:
            return
        removed = self._f["removed"]
        for r in rows:
            removed[r] = True
        self._f.flush()

    def set_splits(self, rows, values):
        data = self._f["split"]
        for r, v in sorted(zip((int(r) for r in rows), values)):
            data[r] = int(v)
        self._f.flush()


def _refuse(rows, images, features, pixels: int) -> None:
    """ValueError for rows that do not fit, before anything is written
    (2026-12-09: a row of class "" failed after its image was entered as
    a source; a label of class hard_negative went in as one; one snippet
    for two rows was spread over both)."""
    for r in rows:
        if r.kind not in KIND_NAMES:
            raise ValueError(f"a row of no known kind ({r.kind})")
        if r.split not in (TRAIN, VALIDATE, TEST):
            raise ValueError(f"a row of no known split ({r.split})")
        if not r.class_name:
            raise ValueError("a row without a class")
        if (r.kind == LABEL) == (r.class_name == HARD_NEGATIVE):
            raise ValueError(
                f"{r.class_name!r} is not a class for {KIND_NAMES[r.kind]} "
                f"rows: labels have their own classes, every other row is "
                f"a {HARD_NEGATIVE}")
    k = len(rows)
    if np.shape(images) != (k, pixels, pixels, 3):
        raise ValueError(f"{k} rows need {k} snippets of {pixels} px, not "
                         f"{np.shape(images)}")
    if np.shape(features) != (k, FEATURES):
        raise ValueError(f"{k} rows need {k} descriptions of {FEATURES}, "
                         f"not {np.shape(features)}")


def describe_file(path) -> dict | None:
    """What a training set holds, without opening it for writing: None
    when it is missing or not one."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with h5py.File(path, "r") as f:
            if MARK not in f.attrs or _damage(f):
                return None
            n = int(f.attrs["rows"])
            metres, pixels = float(f.attrs["metres"]), int(f.attrs["pixels"])
            classes = _decode(f["classes"][()])
            labels = f["labels"][:n]
            removed = f["removed"][:n]
            kinds = f["kinds"][:n]
            split = f["split"][:n]
    except (OSError, KeyError, ValueError):
        return None
    active = ~removed
    hn = len(classes) - 1               # hard_negative (_damage checked)
    per_class = {classes[c]: int(((labels == c) & active).sum())
                 for c in range(len(classes)) if c != hn}
    return {"metres": metres, "pixels": pixels, "rows": n,
            "active": int(active.sum()),
            "labels": per_class,
            "background": int(((kinds == BACKGROUND) & active).sum()),
            "ignored": int(((kinds == IGNORED) & active).sum()),
            "mistakes": int(((kinds == MISTAKE) & active).sum()),
            "split": [int(((split == s) & active).sum()) for s in range(3)],
            "bytes": os.path.getsize(path)}


# -- splitting -------------------------------------------------------------------

def assign_splits(new_classes, new_objects, existing_counts, object_splits,
                  shares, rng) -> list:
    """A split for each new row, at random but keeping every class near
    ``shares`` (train, validate, test fractions): the rows in a random
    order, each to the split furthest below its share of the class. A
    row of a linked object goes where the object's other views are
    (``object_splits``; "" is no object), so no object is in two. A new
    object's split is chosen when the first of its views comes up, and
    all its views are counted then, so the choices after see them
    (2026-12-09: counted a view at a time as each came up, twenty 3-view
    objects of a class went 57 / 0 / 3, not 42 / 9 / 9).

    ``existing_counts`` maps class -> [train, validate, test] counts of
    the rows already there (removed ones left out)."""
    shares = np.asarray(shares, float)
    shares = shares / shares.sum()
    counts = {name: np.array(c, float) for name, c in existing_counts.items()}
    totals = dict.fromkeys(new_classes, 0)
    for name in new_classes:
        totals[name] += 1
    for name, extra in totals.items():
        counts.setdefault(name, np.zeros(3))
    final = {name: counts[name].sum() + totals.get(name, 0)
             for name in counts}
    objects = dict(object_splits)
    views: dict = {}
    for i, obj in enumerate(new_objects):
        if obj:
            views.setdefault(obj, []).append(i)
    out = [TRAIN] * len(new_classes)
    done = [False] * len(new_classes)
    for i in rng.permutation(len(new_classes)):
        if done[i]:
            continue
        name, obj = new_classes[i], new_objects[i]
        if obj and obj in objects:
            choice = objects[obj]
        else:
            deficit = shares * final[name] - counts[name]
            best = np.flatnonzero(np.isclose(deficit, deficit.max()))
            choice = int(rng.choice(best))
            if obj:
                objects[obj] = choice
        for k in (views[obj] if obj else [i]):
            counts[new_classes[k]][choice] += 1
            out[k] = choice
            done[k] = True
    return out


def split_counts(table: Table) -> dict:
    """class -> [train, validate, test] of the rows not removed."""
    out: dict = {}
    active = table.active()
    for c, s, a in zip(table.labels, table.split, active):
        if a:
            out.setdefault(table.classes[c], [0, 0, 0])[int(s)] += 1
    return out


def object_splits(table: Table) -> dict:
    """linked object -> the split its rows are in."""
    out = {}
    for obj, s, a in zip(table.object_ids, table.split, table.active()):
        if obj and a:
            out.setdefault(obj, int(s))
    return out
