"""Export labelled GeoTIFFs to the HDF5 CNN dataset format.

Examples (``gt=True``) are cut around the labels themselves: one H x W snippet
centred on each label, plus eight more shifted by a configurable offset - up,
down, left, right and the four diagonals - so an object is never sliced by a
window edge and appears at nine known positions.

Hard negatives (``gt=False``, class ``"hard_negative"``) come from sliding the
same H x W window over the raster with a given overlap, skipping any window
that overlaps an example crop - so no ground is ever taught as both an object
and not-an-object.

The datasets are resizable and written incrementally (streamed to disk), so an
export can be huge without exhausting memory, and a later export can **append**
to the same file - e.g. export the visible "Train" layers, then turn on the
"Validate" layers and append them with a different split value.

A file records the settings it was written with, so re-exporting into it (say
after adding more labels) reuses the same tiling instead of making the user
re-enter it - see ``read_settings``.

Contents:
- ``H5DatasetWriter`` - create/append + streamed writes (no Qt).
- ``export_image`` - cut one raster's examples and negatives into a writer.
- ``H5ExportWorker`` - runs the export off the UI thread.
- ``H5ExportDialog`` - the setup dialog.
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from rasterio.windows import Window
import h5py
from h5py import h5, h5a, h5d, h5o, h5p, h5s
from PyQt5.QtCore import QObject, QTimer, pyqtSignal

# The framing and stretch live with the snippet service now, so the
# sidebar/orientation views and the exports can never frame differently.
from .masks import entry_in_window, prepare_entry
from . import gdal_config
from .snippets import (centered_window, no_data, cached_band_scaling,
                       _window_pixels)
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QLineEdit, QSpinBox, QComboBox, QRadioButton, QPushButton,
    QDialogButtonBox, QFileDialog, QCheckBox,
)

from .debug_log import debug
from .labels import valid_confidence
from . import settings_scope

HARD_NEGATIVE = "hard_negative"


@dataclass
class ExportImage:
    """One raster's contribution to an export.

    ``labels`` become gt=True example crops. ``protect`` are labels whose
    ground must not be written as a hard negative even though they are not
    being exported - every other object on the image, whatever its class.
    Keeping the two apart is the whole point: protection used to be a side
    effect of exporting, so exporting a subset of an image's labels (one
    linked object, or none at all) silently offered the rest as background.
    """

    path: str
    labels: list = field(default_factory=list)
    # False slides the hard-negative window over this raster as well.
    examples_only: bool = False
    # The image's free-text location tag, recorded on every snippet cut here.
    location: str = ""
    # Additional labels to keep clear of the negative grid. The exported
    # labels are always protected; this is what is protected *as well*, so
    # the default can never protect less than before.
    protect: list = field(default_factory=list)
    # The raster's pixel dimensions, when the project knows them. Used only
    # by estimate_export, so the dialog can count what a run would write
    # without opening a single file; the export itself reads the real size.
    src_width: int = 0
    src_height: int = 0

# How far, in pixels, the eight surrounding example crops sit from the one
# centred on the label - see _positive_windows. A quarter of the default 64px
# snippet: enough to vary where the object lands, small enough to keep it well
# clear of the crop edge.
DEFAULT_POSITIVE_OFFSET = 16

# An export answers two independent questions - which images contribute
# gt=True examples, and which get the hard-negative window slid over them.
# They used to share one list of five radio buttons, which left most
# combinations unreachable: "examples from everything, negatives only from
# the layers I have toggled on" could not be said at all, and neither could
# "negatives and nothing else".
#
# Where the example crops come from:
EXAMPLES_NONE = "none"                    # negatives only
EXAMPLES_OBJECT = "object"                # the selected object(s), every view
EXAMPLES_OBJECT_VISIBLE = "object_visible"   # ...only on toggled-on layers
EXAMPLES_VISIBLE = "visible"              # toggled-on layers that have labels
EXAMPLES_ALL = "all"                      # every loaded layer that has labels

# Which images the hard-negative window is slid over:
NEGATIVES_NONE = "none"                   # true positives only
NEGATIVES_SAME = "same"                   # only images contributing examples
NEGATIVES_VISIBLE = "visible"             # every toggled-on layer
NEGATIVES_FLAGGED = "flagged"             # flagged hard-negative sources only
NEGATIVES_ALL = "all"                     # every loaded layer

SPLIT_CHOICES = {"Train (0)": 0, "Validate (1)": 1, "Test (2)": 2}
CHANNEL_CHOICES = {"RGB (3 channels)": 3, "Grayscale (1 channel)": 1}
COMPRESSION_CHOICES = {"None": None, "gzip": "gzip", "lzf": "lzf"}
# Pixel storage for the images dataset. uint8 applies the per-raster display
# stretch (the historical behaviour); float32 keeps float sources in their
# NATIVE units (no stretch - physical values stay comparable across images)
# and normalizes integer sources by their dtype's full range (uint8 / 255),
# always as one grayscale channel so the file only grows ~4/3 over 3-channel
# uint8. float16 is the same values at half precision (three significant
# figures, nothing beyond +-65504): half the file, and what the training
# side widens to float32 anyway.
PIXEL_FORMAT_CHOICES = {"uint8 (stretched 0-255)": "uint8",
                        "float32 grayscale (native / 0-1)": "float32",
                        "float16 grayscale (native / 0-1, half precision)":
                            "float16"}
FLOAT_FORMATS = ("float32", "float16")


def is_float_format(pixel_dtype: str) -> bool:
    """Does this pixel format store native-scale floats (one channel)?"""
    return pixel_dtype in FLOAT_FORMATS

# One sample per chunk (default) makes shuffled random-access reads cheap during
# training: a single-index read fetches exactly one sample instead of a whole
# multi-sample chunk (and, with compression, decompressing it). This is separate
# from the write buffer below.
_DEFAULT_CHUNK = 1
# Rows buffered in memory before a bulk write - independent of the HDF5 chunk
# size, so a chunk of 1 doesn't force one resize/write per sample.
_FLUSH_BATCH = 512
# ...but capped by bytes as well, because the row count says nothing about
# what a row costs: the dialog allows snippets up to 8192 px, and 512 rows
# of 1024 px RGB is ~1.5 GiB buffered plus another ~1.5 GiB for the stack
# the write builds. Whichever limit is reached first triggers the flush.
_FLUSH_BYTES = 64 * 1024 * 1024
# The 1-D label/gt/split datasets are tiny per element, so a larger chunk keeps
# metadata overhead low with negligible read amplification.
_META_CHUNK = 4096
# Aligned per-sample string columns, written only when a run has values for
# them. See _H5DatasetWriter._flush_string_column.
_STRING_COLUMNS = ("locations", "object_ids")
# Aligned per-sample NUMERIC columns, in groups created together on demand -
# the first time a sample has a value for the group - with rows written
# before that backfilled with the group's "unset" fill. An export with
# nothing to say writes no such dataset, so it stays byte-identical and
# files written before the columns existed still take appends. See
# H5DatasetWriter._flush_numeric_group.
#
#   confidence     1-5, the labeller's rating; 0 = unrated, and every hard
#                  negative (the ML team's convention)
#   orientation    the label's pixel angle and true-north heading, NaN
#                  where there is none - 0 is an angle, so it cannot mean
#                  "none" - and whether it was propagated from a linked
#                  label. The pixel angle holds in the crop as stored: a
#                  crop is a plain window of the source raster, which only
#                  translates it.
#   nodata         how many of the sample's pixels carried no data in the
#                  source and were filled in: with the window's own mean
#                  in the float formats; in uint8 they stay as their
#                  values draw, a NaN black. No data is the application's
#                  one definition (snippets.no_data, 2.10.2):
#                  where the file's alpha band or mask band says so, else
#                  where EVERY band holds the nodata value - a pixel one
#                  band of which alone holds it is data, and was counted
#                  (and in the float formats replaced) before - or where
#                  a band the sample is made of is NaN, +inf or -inf.
#                  0 for a sample cut whole from real ground. A consumer
#                  can weight or drop a sample that is mostly made up -
#                  a swath-edge crop used to carry NaN unseen.
_NUMERIC_GROUPS = {
    "confidence": (("confidence", "uint8", 0),),
    "orientation": (("orientation_px_rad", "float32", float("nan")),
                    ("orientation_deg", "float32", float("nan")),
                    ("orientation_derived", "bool", False)),
    "nodata": (("nodata_filled", "uint32", 0),),
}
_NUMERIC_COLUMNS = tuple(name for group in _NUMERIC_GROUPS.values()
                         for name, _dtype, _fill in group)
# Label rows read at a time when re-indexing an existing file's classes; 1M
# uint16 is a couple of MB, so even a huge dataset migrates in bounded memory.
_SCAN_BLOCK = 1 << 20
# Every dataset an append grows by ``resize`` (``classes`` is rewritten
# whole, so it need not be resizable).
_GROWN_ON_APPEND = (("images", "labels", "gt", "split", "mask_pixels",
                     "mask_sample", "mask_names")
                    + _STRING_COLUMNS + _NUMERIC_COLUMNS)
# The one sentence a fixed-size file is refused with: the dialog shows it
# in place of "snippets will be appended" and the writer raises it.
FIXED_SIZE_REFUSAL = (
    "Cannot append: this file was rewritten by another tool "
    "(optimize_h5.py does this) and its datasets are fixed-size, so it "
    "must be re-created - export to a new file, or have that tool write "
    "resizable datasets.")
# A folder named as the output (3.0.0): read_settings used to give None
# for one, so the dialog promised an append that the writer then failed
# with the HDF5 library's own words.
FOLDER_REFUSAL = ("Cannot export into a folder - name the .h5 file to "
                  "write (or one to append to) instead.")
# What the dialog says under an output file of no bytes. It is written as a
# new dataset - there is nothing in it to append to or lose - and it used
# to be promised an append like any other existing file (3.0.0).
EMPTY_FILE_NOTE = "Empty file - it will be written as a new dataset."
APPEND_NOTE = "Existing file - snippets will be appended."
# How many problems of one kind the finished message lists before it
# says how many more there were.
LISTED_PROBLEMS = 5
# The settings key the last export's options are kept under, as JSON text,
# so the next dialog opens with them after a restart too (3.0.0; they
# lived in memory only). The C++ app reads the same key.
LAST_OPTIONS_KEY = "h5_export/last_options"


def _unrelated_refusal(f) -> str:
    """Why an export cannot go into ``f``, an HDF5 file with no ``images``
    holding something else - or "" when it holds nothing (or images).

    The export used to write its datasets beside whatever was there. That
    run succeeded, but every later append was refused for good: another
    tool's one-per-row column is kept in step with the images, and a
    dataset of five values beside 42 samples reads as one left short
    ("images has 42 but foo has 5"). Nothing can tell an unrelated
    dataset from a curation column gone short, so the file is refused up
    front, left exactly as it was, and the export goes to a new file.
    """
    if "images" in f:
        return ""
    names = sorted(f.keys())
    if not names:
        return ""
    shown = ", ".join(names[:3])
    if len(names) > 3:
        shown += f" and {len(names) - 3} more"
    return ("Cannot export into this file: it holds other data "
            f"({shown}) and no snippet dataset, and a dataset written "
            "beside it could never be appended to - export to a new file "
            "instead.")


def _fixed_size_refusal(f) -> str:
    """Why ``f`` cannot take an append, or "" when it can.

    h5py resizes only a dataset created with an unlimited ``maxshape``.
    The training side's ``optimize_h5.py`` (its purge / reorder step)
    rewrites a file with plain ``create_dataset`` calls - fixed-size, and
    with ``--compression`` chunked but still capped at its length - and
    nothing here used to look: the dialog promised an append, the writer
    rewrote ``classes``, and the first flush failed on ``images.resize``
    (audit 2026-11-05 M4). Checked over ``images`` and every one of the
    writer's own columns the file holds, before anything is written.
    """
    for name in _GROWN_ON_APPEND:
        if name in f and f[name].maxshape[0] is not None:
            return FIXED_SIZE_REFUSAL
    return ""


def _make_growable(f, name):
    """Make the one-dimensional dataset ``name`` of ``f`` again with no
    limit on its length, and nothing else changed.

    HDF5 cannot lift a dataset's limit in place, so it is made anew: the
    same type, values and creation properties - chunking (a contiguous one
    is chunked by _META_CHUNK, as it must be to grow), filters, fill value,
    whether it records times and attribute order - and the same
    attributes, each in its own type, in the order the file lists them.
    The new dataset is complete before the old one goes, and takes the
    old link's name and character set.
    """
    old = f[name]
    rows = old.shape[0]
    data = old[()]
    tid = old.id.get_type()
    dcpl = old.id.get_create_plist()
    if dcpl.get_layout() != h5d.CHUNKED:
        dcpl.set_chunk((_META_CHUNK,))
    info = h5o.get_info(old.id)
    dcpl.set_obj_track_times(bool(info.ctime or info.mtime))
    space = h5s.create_simple((rows,), (h5s.UNLIMITED,))
    made = h5d.create(f.id, None, tid, space, dcpl=dcpl)
    if rows:
        made.write(h5s.ALL, h5s.ALL, np.ascontiguousarray(data))
    order = (h5.INDEX_CRT_ORDER
             if dcpl.get_attr_creation_order() & h5p.CRT_ORDER_TRACKED
             else h5.INDEX_NAME)
    names = []
    h5a.iterate(old.id, names.append, index_type=order)
    for attr_name in names:
        source = h5a.open(old.id, attr_name)
        copy = h5a.create(made, attr_name, source.get_type(),
                          source.get_space())
        if source.get_space().get_simple_extent_type() != h5s.NULL:
            values = np.empty(source.shape, dtype=source.dtype)
            source.read(values)
            copy.write(values)
    link = f.id.links.get_info(name.encode("utf-8"))
    lcpl = h5p.create(h5p.LINK_CREATE)
    lcpl.set_create_intermediate_group(True)
    lcpl.set_char_encoding(link.cset)
    del f[name]
    h5o.link(made, f.id, name.encode("utf-8"), lcpl=lcpl)


def read_settings(path) -> dict | None:
    """Return the settings an existing dataset was written with, else ``None``.

    Snippet size, channels, chunking and compression are read back from the
    ``images`` dataset itself (so files written before the overlap attribute
    existed still work); the overlap is only available as an attribute. Any
    unreadable or non-dataset file gives ``None``. A dataset the writer
    could not grow carries the reason under ``"refusal"`` (M4), so the
    dialog can say so before an export is run.

    A path no export can write to at all - a folder, or an HDF5 file
    holding other data and no snippet dataset - gives the refusal alone,
    ``{"refusal": ...}``, in the writer's own words (3.0.0).
    """
    if not path:
        return None
    if os.path.isdir(path):
        return {"refusal": FOLDER_REFUSAL}
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    try:
        with h5py.File(path, "r") as f:
            if "images" not in f:
                refusal = _unrelated_refusal(f)
                return {"refusal": refusal} if refusal else None
            if f["images"].ndim != 4:
                return None
            images = f["images"]
            _, height, width, channels = images.shape
            settings = {
                "height": int(height),
                "width": int(width),
                "channels": int(channels),
                "chunk": int(images.chunks[0]) if images.chunks else _DEFAULT_CHUNK,
                "compression": images.compression,
                # Read from the dataset itself, so files written before the
                # float32 option existed correctly report uint8.
                "pixel_dtype": str(images.dtype),
            }
            if "overlap" in f.attrs:
                settings["overlap"] = float(f.attrs["overlap"])
            if "split_negatives" in f.attrs:
                settings["split_negatives"] = bool(f.attrs["split_negatives"])
            if "negative_ratio" in f.attrs:
                settings["negative_ratio"] = tuple(
                    float(v) for v in f.attrs["negative_ratio"])
            if "positive_offset" in f.attrs:
                settings["positive_offset"] = int(f.attrs["positive_offset"])
            refusal = _fixed_size_refusal(f)
            if refusal:
                settings["refusal"] = refusal
            return settings
    except Exception:  # noqa: BLE001 - a bad/locked file just has no settings
        return None


def existing_file_note(path) -> str:
    """What the dialog says under an output path that is not a dataset it
    reads settings from and is not refused: an existing file is appended
    to, one of no bytes is written as new (3.0.0), and a path with no file
    yet says nothing."""
    if not path or not os.path.isfile(path):
        return ""
    return EMPTY_FILE_NOTE if os.path.getsize(path) == 0 else APPEND_NOTE


def listed_problems(problems, limit=LISTED_PROBLEMS) -> str:
    """``(path, why)`` pairs as the finished message lists them: one line
    each for the first ``limit``, then how many more there were - the
    message used to stop at five with no word of the rest (3.0.0)."""
    lines = [f"- {os.path.basename(path)}: {why}"
             for path, why in problems[:limit]]
    if len(problems) > limit:
        lines.append(f"...and {len(problems) - limit:,} more.")
    return "\n".join(lines)


# -- the last export's options, kept across restarts ---------------------------

_LAST_INTS = ("height", "width", "channels", "split_value", "chunk",
              "positive_offset")
_LAST_TEXTS = ("pixel_dtype", "examples_scope", "negatives_scope",
               "out_path")


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def parse_last_options(text) -> dict:
    """The options a stored text holds, each of the type the dialog
    takes; anything else - text that is no JSON object, a key it does not
    know, a value of the wrong type - is left out, so the dialog keeps its
    own default for it."""
    try:
        data = json.loads(text) if isinstance(text, str) and text else {}
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        if key in _LAST_INTS:
            if isinstance(value, int) and not isinstance(value, bool):
                out[key] = value
        elif key == "overlap":
            if _is_number(value):
                out[key] = float(value)
        elif key in _LAST_TEXTS:
            if isinstance(value, str):
                out[key] = value
        elif key == "compression":
            if value is None or isinstance(value, str):
                out[key] = value
        elif key == "split_negatives":
            if isinstance(value, bool):
                out[key] = value
        elif key == "negative_ratio":
            if (isinstance(value, list) and len(value) == 3
                    and all(_is_number(v) for v in value)):
                out[key] = tuple(float(v) for v in value)
        elif key == "object_ids":
            if (isinstance(value, list)
                    and all(isinstance(v, str) for v in value)):
                out[key] = list(value)
    return out


def last_options_text(options: dict) -> str:
    """``options`` as the text kept in the settings."""
    return json.dumps(options)


def load_last_options() -> dict:
    """The last export's options, as the previous session left them."""
    try:
        text = settings_scope.settings().value(LAST_OPTIONS_KEY, "")
    except Exception:  # noqa: BLE001 - no memory is an empty one
        return {}
    return parse_last_options(text if isinstance(text, str) else "")


def save_last_options(options: dict):
    """Keep ``options`` for the next dialog, in this session and the next."""
    settings_scope.settings().setValue(LAST_OPTIONS_KEY,
                                       last_options_text(options))


def _float_window_pixels(src, window, nodata, stats=None):
    """Read a window as an (H, W, 1) float32 grayscale array, or ``None``.

    The float32 pixel format keeps values MEANINGFUL rather than displayable:
    float sources (sonar dB, elevation) pass through in their native units,
    exactly as stored - so the same physical value reads the same in every
    image - while integer sources are divided by their dtype's full range
    (uint8 by 255, uint16 by 65535) to land in [0, 1]. No contrast stretch is
    ever applied. Multi-band integer imagery collapses to the same luminance
    the uint8 grayscale export uses; multi-band float imagery takes band 1
    (mixing physical units through luminance weights would mean nothing).
    Entirely-nodata windows return None, like the uint8 reader.

    Pixels without data are filled with the mean of the window's real
    pixels - a value from the window's own range, so a swath-edge crop
    trains on nothing it could not contain - and their count goes to
    ``stats["nodata"]`` when a dict is given. Left as read, a NaN or a
    -9999 went straight into the training set.

    "Without data" is the one definition, ``snippets.no_data``, asked of
    ``src`` (``nodata`` is no longer consulted) for the bands used here:
    a pixel one band of which alone held the nodata value used to be
    replaced by the mean though it was data (hunt M6, 2.10.2).
    """
    data = src.read(window=window)
    integer = np.issubdtype(data.dtype, np.integer)
    luminance = data.shape[0] >= 3 and integer
    missing = no_data(src, data, window=window,
                      used=range(3) if luminance else (0,))
    if luminance:
        gray = (0.299 * data[0].astype(np.float32)
                + 0.587 * data[1].astype(np.float32)
                + 0.114 * data[2].astype(np.float32))
    else:
        gray = data[0].astype(np.float32)
    if integer:
        gray /= float(np.iinfo(data.dtype).max)
    filled = 0 if missing is None else int(missing.sum())
    if filled == gray.size:
        return None                 # nothing real in the bands used
    if filled:
        gray[missing] = float(gray[~missing].mean())
    if stats is not None:
        stats["nodata"] = filled
    return np.ascontiguousarray(gray[..., np.newaxis])


def _snippet_positions(total: int, window: int, step: int) -> list[int]:
    """Top-left offsets tiling ``[0, total)`` with a final shifted-to-fit one."""
    if total < window:
        return []
    positions = list(range(0, total - window + 1, max(1, step)))
    if positions[-1] != total - window:
        positions.append(total - window)
    return positions


def estimate_export(images, width, height, overlap, channels,
                    positive_offset, pixel_dtype="uint8",
                    class_names=None) -> dict:
    """What an export would contain, without reading a single raster.

    Everything here is arithmetic on label positions and the grid step, so
    the dialog can answer "how big is this?" as the user types. Returns
    ``examples``, ``negatives``, ``per_class`` ({name: count}) and ``bytes``
    - an estimate of the image data alone, which dominates the file.

    ``images`` are :class:`ExportImage`; each must carry ``src_width`` and
    ``src_height`` for its negatives to be counted (they come from the
    project, so no header read is needed). An image whose size is unknown
    (0) contributes one example per label - the least its labels write -
    and no negative estimate. An image known to be smaller than a snippet
    contributes nothing, as the export writes nothing from it (it used to
    be counted one example per label; 3.0.0).
    """
    offset = max(0, int(positive_offset))
    step_x = max(1, int(round(width * (1.0 - overlap))))
    step_y = max(1, int(round(height * (1.0 - overlap))))
    examples = 0
    negatives = 0
    per_class: dict = {}
    for request in images:
        src_w = int(getattr(request, "src_width", 0) or 0)
        src_h = int(getattr(request, "src_height", 0) or 0)
        crops = {}
        names = []
        if src_w >= width and src_h >= height:
            # A crop is counted under the class of the label it is framed
            # on - the label its object id comes from in the export.
            owners: dict = {}
            crops = _positive_windows(
                [(float(l.pixel_x), float(l.pixel_y), 0, "")
                 for l in request.labels],
                src_w, src_h, width, height, offset, owners=owners)
            names = [request.labels[owners[pos]].class_name for pos in crops]
        elif src_w <= 0 or src_h <= 0:
            # Unknown: every label still yields a crop at least; we cannot
            # say how the ring merges at the edges.
            names = [l.class_name for l in request.labels]
        examples += len(names)
        for name in names:
            per_class[name] = per_class.get(name, 0) + 1

        if request.examples_only or src_w < width or src_h < height:
            continue
        guarded = set(crops)
        if request.protect:
            guarded |= set(_positive_windows(
                [(float(l.pixel_x), float(l.pixel_y), 0, "")
                 for l in request.protect], src_w, src_h, width, height,
                offset))
        xs = _snippet_positions(src_w, width, step_x)
        ys = _snippet_positions(src_h, height, step_y)
        blocked = _excluded_grid(guarded, xs, ys, width, height)
        negatives += int(blocked.size - blocked.sum())

    stored_channels = 1 if is_float_format(pixel_dtype) else channels
    itemsize = {"float32": 4, "float16": 2}.get(pixel_dtype, 1)
    total = examples + negatives
    if class_names:
        per_class = {name: per_class.get(name, 0) for name in class_names
                     if per_class.get(name)}
    return {"examples": examples, "negatives": negatives,
            "total": total, "per_class": per_class,
            "bytes": total * width * height * stored_channels * itemsize}


def format_estimate(estimate: dict) -> str:
    """The estimate as the one line the dialog shows."""
    if not estimate["total"]:
        return "Nothing to export with these settings."
    size = estimate["bytes"]
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            readable = (f"{size:.0f} {unit}" if unit == "bytes"
                        else f"{size:.1f} {unit}")
            break
        size /= 1024.0
    parts = [f"{estimate['total']:,} snippets",
             f"{estimate['examples']:,} examples",
             f"{estimate['negatives']:,} hard negatives"]
    spread = ", ".join(f"{name} {count:,}"
                       for name, count in estimate["per_class"].items())
    line = "  \u00b7  ".join(parts) + f"  \u00b7  ~{readable}"
    return line + (f"\n{spread}" if spread else "")


class H5DatasetWriter:
    """Create or append to the HDF5 dataset, buffering and streaming rows.

    ``classes`` is the full ordered class list (project classes with
    ``"hard_negative"`` last). On append the existing file's H/W/C must match;
    a class list that has since gained or moved classes is migrated in place
    (see ``_reconcile_classes``), and what changed is reported on
    ``added_classes`` / ``dropped_classes``.
    """

    def __init__(self, path, height, width, channels, classes,
                 chunk=_DEFAULT_CHUNK, compression=None, overlap=None,
                 split_negatives=None, negative_ratio=None,
                 positive_offset=None, pixel_dtype="uint8"):
        """Open ``path`` for create-or-append and prepare the datasets.

        ``chunk`` and ``compression`` apply only when the file is *created*;
        appending reuses the existing datasets' storage properties (chunking and
        compression are fixed at creation time) - the mask table made on an
        append too takes the images' own (3.0.0). ``overlap`` is recorded as an
        attribute - it doesn't affect storage, it is kept so a later export into
        this file can offer the same tiling (see ``read_settings``).

        A file that is refused - a folder, a dataset of another size or
        pixel type, a fixed-size or misaligned one, one holding other data,
        one with samples of a class the project no longer has - raises
        ``ValueError`` and is left exactly as it was found: every check is
        made before anything is written (3.0.0).
        """
        self.height, self.width, self.channels = height, width, channels
        self.classes = list(classes)
        self.pixel_dtype = str(pixel_dtype)
        self._chunk = max(1, int(chunk))
        self._compression = compression
        self._compression_opts = None
        self._n = 0
        self._img_buf, self._lbl_buf, self._gt_buf, self._split_buf = [], [], [], []
        # Buffered bytes, so the flush is bounded by memory as well as
        # by row count (see _FLUSH_BYTES).
        self._img_bytes = 0
        self._mask_bytes = 0
        # Painted snippet masks ride along in their own aligned table:
        # mask_pixels[j] is a binary (H, W) layer belonging to sample row
        # mask_sample[j], named mask_names[j]. A separate table (rather than
        # a per-sample dataset) keeps overlapping masks and any per-sample
        # count lossless. Datasets are created on demand so legacy files
        # append cleanly and mask-free exports stay byte-identical.
        self._mask_px_buf, self._mask_row_buf, self._mask_name_buf = [], [], []
        self._mask_n = 0
        # Aligned per-sample string columns, each created on demand - only
        # once a non-empty value is seen - so an export that never uses one
        # stays byte-identical and legacy files append cleanly; rows written
        # before the first value read back as "".
        #
        #   locations   the project's per-image location tag
        #   object_ids  which linked object a sample is a view of ("" for a
        #               hard negative, which is a view of nothing)
        self._str_bufs = {name: [] for name in _STRING_COLUMNS}
        # Aligned per-sample numeric columns, likewise on demand - see
        # _NUMERIC_GROUPS.
        self._num_bufs = {name: [] for name in _NUMERIC_COLUMNS}
        # Set when appending to a file whose class list has since changed.
        self.added_classes, self.dropped_classes = [], []

        self._foreign: list = []
        if os.path.isdir(path):
            raise ValueError(FOLDER_REFUSAL)
        there = os.path.exists(path)
        already = there and os.path.getsize(path) > 0
        # A file of no bytes holds nothing to append to, and is written as
        # a new one - deliberately, whichever way the HDF5 library takes an
        # empty file opened to append (2.0 opens it; 1.14 refused it as no
        # HDF5 file at all). A missing file is made as before.
        self._f = h5py.File(path, "a" if already or not there else "w")
        try:
            if already and "images" in self._f:
                self._validate_existing()
                self._n = self._f["images"].shape[0]
                if "mask_pixels" in self._f:
                    self._mask_n = self._f["mask_pixels"].shape[0]
            else:
                refusal = _unrelated_refusal(self._f) if already else ""
                if refusal:
                    raise ValueError(refusal)
                self._create()
        except BaseException:
            self._f.close()
            raise
        self._has_str = {name: name in self._f for name in _STRING_COLUMNS}
        self._has_group = {
            group: any(name in self._f for name, _d, _f in columns)
            for group, columns in _NUMERIC_GROUPS.items()}
        # Most recently used, so an append made with different settings becomes
        # the default next time round.
        if overlap is not None:
            self._f.attrs["overlap"] = float(overlap)
        if split_negatives is not None:
            self._f.attrs["split_negatives"] = bool(split_negatives)
        if negative_ratio is not None:
            self._f.attrs["negative_ratio"] = np.asarray(
                negative_ratio, dtype="float64")
        if positive_offset is not None:
            self._f.attrs["positive_offset"] = int(positive_offset)

    def _create(self):
        """Create the resizable, chunked datasets."""
        f = self._f
        f.create_dataset(
            "images",
            shape=(0, self.height, self.width, self.channels),
            maxshape=(None, self.height, self.width, self.channels),
            dtype=self.pixel_dtype,
            chunks=(self._chunk, self.height, self.width, self.channels),
            compression=self._compression)
        for name, dtype in (("labels", "uint16"), ("gt", "bool"),
                            ("split", "uint8")):
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype,
                             chunks=(_META_CHUNK,))
        f.attrs["height"] = self.height
        f.attrs["width"] = self.width
        f.attrs["channels"] = self.channels
        self._write_classes()

    def _write_classes(self):
        """(Re)write the classes dataset."""
        if "classes" in self._f:
            del self._f["classes"]
        self._f.create_dataset(
            "classes",
            data=np.array(self.classes, dtype=h5py.string_dtype("utf-8")))

    def _validate_existing(self):
        """Ensure an existing file is compatible for appending."""
        f = self._f
        if (int(f.attrs.get("height", -1)) != self.height
                or int(f.attrs.get("width", -1)) != self.width
                or int(f.attrs.get("channels", -1)) != self.channels):
            raise ValueError(
                "Cannot append: the existing file's snippet size is "
                f"{f.attrs.get('height')}x{f.attrs.get('width')}x"
                f"{f.attrs.get('channels')}, not "
                f"{self.height}x{self.width}x{self.channels}.")
        existing_dtype = str(f["images"].dtype)
        if existing_dtype != self.pixel_dtype:
            raise ValueError(
                f"Cannot append: the existing file stores {existing_dtype} "
                f"pixels, not {self.pixel_dtype} - mixing the two would "
                "give the samples two different value scales.")
        # Every check first - the fixed-size and alignment ones, the other
        # tools' columns, the classes - and only then is anything written:
        # a refused file is left exactly as found (M4). The foreign columns
        # used to be re-made before the class check, so an append refused
        # for a class the project had lost had already changed the file
        # (3.0.0).
        refusal = _fixed_size_refusal(f)
        if refusal:
            raise ValueError(refusal)
        self._validate_alignment()
        foreign = self._foreign_columns()
        existing = list(f["classes"].asstr()[:]) if "classes" in f else []
        if existing != self.classes:
            self._check_classes(existing)
        # The append goes ahead.
        self._adopt_foreign_columns(foreign)
        if existing != self.classes:
            self._reconcile_classes(existing)
        # The mask table, made on first use, takes the images' own storage,
        # not this export's: the dialog locks both to the file's, but the
        # writer used to make it with whatever it was handed (3.0.0).
        images = f["images"]
        if images.chunks:
            self._chunk = int(images.chunks[0])
        self._compression = images.compression
        self._compression_opts = images.compression_opts

    # Aligned one-per-sample columns another tool added to the file - the
    # training side's curation mask ``removed`` (one bool per sample) -
    # kept in step on append: resized with the images and the new rows
    # given the column's zero (False: not removed). Left short, the
    # training side refused the whole file after the first append.
    def _foreign_columns(self) -> list:
        """The other tools' aligned columns, checked - changing nothing."""
        f = self._f
        rows = f["images"].shape[0]
        own = {"images", "classes", "labels", "gt", "split", "mask_pixels",
               "mask_sample", "mask_names"}
        own |= set(_STRING_COLUMNS) | set(_NUMERIC_COLUMNS)
        foreign = []
        for name, node in list(f.items()):
            if (name in own or not isinstance(node, h5py.Dataset)
                    or node.ndim != 1 or node.dtype.kind not in "biuf"):
                continue
            if node.shape[0] != rows:
                raise ValueError(
                    f"Cannot append: this file's datasets disagree about how "
                    f"many samples it holds - images has {rows} but "
                    f"{name} has {node.shape[0]}; export to a new file "
                    "instead.")
            foreign.append(name)
        return foreign

    def _adopt_foreign_columns(self, foreign):
        """Make every one of ``foreign`` grow with the images.

        One that cannot grow past its length (another tool's plain
        assignment, or a limited maxshape) is made again with no limit and
        everything else kept - its type, values, chunking, filters, fill
        value, attributes. It used to come back with this writer's own
        storage and without its attributes (3.0.0).
        """
        for name in foreign:
            if self._f[name].maxshape[0] is not None:
                _make_growable(self._f, name)
        self._foreign = list(foreign)

    def _validate_alignment(self):
        """Refuse to append to a file whose aligned columns disagree.

        images / labels / gt / split / locations / object_ids / confidence
        / orientation_* are read by row index - sample i is images[i] with class labels[i] - so they
        only mean anything while they are the same length. A flush writes
        them one after another and is not atomic: an I/O failure partway
        (a full disk) can resize images and stop before labels, and _n is
        not advanced, so the file is left short in one column and long in
        another. Appending to it would stack more rows on the mismatch and
        every sample after the break would carry the wrong class.

        Nothing here repairs it - truncating would throw away rows, and
        guessing which column is right is not this code's business. It
        stops, and says where.
        """
        f = self._f
        rows = f["images"].shape[0]
        for name in (("labels", "gt", "split") + _STRING_COLUMNS
                     + _NUMERIC_COLUMNS):
            if name not in f:
                continue
            if f[name].shape[0] != rows:
                raise ValueError(
                    f"Cannot append: this file's datasets disagree about how "
                    f"many samples it holds - images has {rows} but "
                    f"{name} has {f[name].shape[0]}. It was probably left "
                    f"part-written by an export that failed mid-flush; "
                    f"export to a new file instead.")

    def _reconcile_classes(self, existing):
        """Bring an existing file's label indices onto the new class list.

        ``labels`` holds indices into ``classes``, so adding a class renumbers
        the ones after it - and since ``hard_negative`` is always last, *any*
        new class shifts it. Left alone, the file's existing hard negatives
        would silently read as examples of some other class.

        Rows are therefore remapped by class *name*, which makes appending
        safe across added, inserted and reordered classes. The one case with
        no answer is a class that has left the project while rows in the file
        still use it: those rows can't be renamed, so that is still refused -
        by ``_check_classes``, before this is called.
        """
        f = self._f
        labels = f["labels"] if "labels" in f else None
        new_index = {name: i for i, name in enumerate(self.classes)}
        missing = [name for name in existing if name not in new_index]

        # Missing classes that no row uses just fall off the list.
        self.dropped_classes = list(missing)
        self.added_classes = [n for n in self.classes if n not in existing]

        if labels is not None and labels.shape[0] and existing:
            lut = np.array([new_index.get(name, 0) for name in existing],
                           dtype="uint16")
            if not np.array_equal(lut, np.arange(lut.size, dtype="uint16")):
                total = labels.shape[0]
                for start in range(0, total, _SCAN_BLOCK):
                    stop = min(start + _SCAN_BLOCK, total)
                    block = labels[start:stop]
                    # clip guards a corrupt index rather than raising deep in
                    # the middle of a rewrite.
                    labels[start:stop] = lut[np.clip(block, 0, lut.size - 1)]
        self._write_classes()

    def _check_classes(self, existing):
        """Refuse the append when rows of the file use a class the new
        list no longer has - before anything is written."""
        f = self._f
        labels = f["labels"] if "labels" in f else None
        kept = set(self.classes)
        missing = [name for name in existing if name not in kept]
        if missing and labels is not None and labels.shape[0]:
            gone = [existing.index(name) for name in missing]
            in_use = self._used_indices(labels, gone)
            stranded = sorted(name for name, i in zip(missing, gone)
                              if i in in_use)
            if stranded:
                raise ValueError(
                    "Cannot append: the file has samples labelled "
                    f"{', '.join(repr(n) for n in stranded)}, which the "
                    "project no longer has. Add the class back under the same "
                    "name, or export to a new file.")

    @staticmethod
    def _used_indices(labels, candidates):
        """Which of ``candidates`` actually appear in the labels dataset."""
        remaining, found = set(candidates), set()
        total = labels.shape[0]
        for start in range(0, total, _SCAN_BLOCK):
            block = labels[start:min(start + _SCAN_BLOCK, total)]
            for index in list(remaining):
                if bool(np.any(block == index)):
                    found.add(index)
                    remaining.discard(index)
            if not remaining:
                break
        return found

    def add(self, image_hwc, label_index, gt, split_value,
            location: str = "", object_id: str = "", confidence: int = 0,
            orientation: "tuple | None" = None,
            nodata_filled: int = 0) -> int:
        """Buffer one sample; flushes when a batch has accumulated.

        Returns the sample's global row index, so masks (and any future
        per-sample sidecar) can reference it before the flush happens.

        ``location`` is the sample's free-text location tag ("" when
        untagged). ``object_id`` names the linked object this sample is a
        view of - the same id every other view of it carries, so a consumer
        can group the views of one object, hold all of them out of a split
        together, and tell whether a file already contains an object before
        appending it again. Empty for a hard negative.

        ``confidence`` is the label's 1-5 rating, 0 when unrated (and for a
        hard negative). ``orientation`` is ``(px_rad, deg, derived)`` with
        None for what is unknown, or None when there is no orientation.
        ``nodata_filled`` is how many of the sample's pixels were filled in
        for want of data (see _NUMERIC_GROUPS).
        """
        self._img_buf.append(image_hwc)
        self._lbl_buf.append(label_index)
        self._gt_buf.append(gt)
        self._split_buf.append(split_value)
        self._str_bufs["locations"].append(str(location or ""))
        self._str_bufs["object_ids"].append(str(object_id or ""))
        self._num_bufs["confidence"].append(valid_confidence(confidence))
        px_rad, deg, derived = orientation or (None, None, False)
        nan = float("nan")
        self._num_bufs["orientation_px_rad"].append(
            nan if px_rad is None else float(px_rad))
        self._num_bufs["orientation_deg"].append(
            nan if deg is None or px_rad is None else float(deg))
        self._num_bufs["orientation_derived"].append(
            bool(derived) and px_rad is not None)
        self._num_bufs["nodata_filled"].append(max(0, int(nodata_filled)))
        self._img_bytes += getattr(image_hwc, "nbytes", 0)
        row = self._n + len(self._img_buf) - 1
        if (len(self._img_buf) >= _FLUSH_BATCH
                or self._img_bytes >= _FLUSH_BYTES):
            self._flush()
        return row

    def add_mask(self, sample_row: int, name: str, mask):
        """Buffer one named binary mask belonging to sample ``sample_row``."""
        pixels = np.asarray(mask, dtype="uint8")
        self._mask_px_buf.append(pixels)
        self._mask_row_buf.append(int(sample_row))
        self._mask_name_buf.append(str(name))
        self._mask_bytes += pixels.nbytes
        if (len(self._mask_px_buf) >= _FLUSH_BATCH
                or self._mask_bytes >= _FLUSH_BYTES):
            self._flush_masks()

    def _ensure_mask_datasets(self):
        """Create the mask table lazily (legacy files gain it on first use)."""
        f = self._f
        if "mask_pixels" in f:
            return
        f.create_dataset(
            "mask_pixels",
            shape=(0, self.height, self.width),
            maxshape=(None, self.height, self.width),
            dtype="uint8",
            chunks=(self._chunk, self.height, self.width),
            compression=self._compression,
            compression_opts=self._compression_opts)
        f.create_dataset("mask_sample", shape=(0,), maxshape=(None,),
                         dtype="int64", chunks=(_META_CHUNK,))
        f.create_dataset(
            "mask_names", shape=(0,), maxshape=(None,),
            dtype=h5py.string_dtype("utf-8"), chunks=(_META_CHUNK,))

    def _flush_masks(self):
        if not self._mask_px_buf:
            return
        self._ensure_mask_datasets()
        f = self._f
        end = self._mask_n + len(self._mask_px_buf)
        f["mask_pixels"].resize(end, axis=0)
        f["mask_pixels"][self._mask_n:end] = np.stack(self._mask_px_buf)
        f["mask_sample"].resize(end, axis=0)
        f["mask_sample"][self._mask_n:end] = np.asarray(
            self._mask_row_buf, dtype="int64")
        f["mask_names"].resize(end, axis=0)
        f["mask_names"][self._mask_n:end] = self._mask_name_buf
        self._mask_n = end
        self._mask_px_buf.clear()
        self._mask_row_buf.clear()
        self._mask_name_buf.clear()
        self._mask_bytes = 0

    def _flush(self):
        """Write buffered samples to the resizable datasets."""
        if not self._img_buf:
            return
        f = self._f
        b = len(self._img_buf)
        end = self._n + b
        f["images"].resize(end, axis=0)
        f["images"][self._n:end] = np.stack(self._img_buf)
        for name, buf, dt in (("labels", self._lbl_buf, "uint16"),
                              ("gt", self._gt_buf, "bool"),
                              ("split", self._split_buf, "uint8")):
            f[name].resize(end, axis=0)
            f[name][self._n:end] = np.asarray(buf, dtype=dt)
        for name in _STRING_COLUMNS:
            self._flush_string_column(name, end)
        for group in _NUMERIC_GROUPS:
            self._flush_numeric_group(group, end)
        for name in getattr(self, "_foreign", ()):
            f[name].resize(end, axis=0)
            f[name][self._n:end] = np.zeros(b, dtype=f[name].dtype)
        self._n = end
        self._img_buf.clear(); self._lbl_buf.clear()
        self._gt_buf.clear(); self._split_buf.clear()
        for buf in self._str_bufs.values():
            buf.clear()
        for buf in self._num_bufs.values():
            buf.clear()
        self._img_bytes = 0

    def _flush_string_column(self, name: str, end: int):
        """Write one aligned string column, creating it on first use.

        The dataset appears the first time a non-empty value is seen, sized
        to the rows already written so those read back as "" and every row
        stays aligned with ``images``. An export with nothing to say in this
        column writes no dataset at all, which is what keeps files written
        before the column existed appendable.
        """
        buf = self._str_bufs[name]
        f = self._f
        if not self._has_str.get(name) and any(buf):
            f.create_dataset(
                name, shape=(self._n,), maxshape=(None,),
                dtype=h5py.string_dtype("utf-8"), chunks=(_META_CHUNK,))
            self._has_str[name] = True
        if self._has_str.get(name):
            f[name].resize(end, axis=0)
            f[name][self._n:end] = buf

    def _flush_numeric_group(self, group: str, end: int):
        """Write one group of aligned numeric columns, creating it the first
        time a sample in it has a value.

        Created sized to the rows already written, filled with the group's
        "unset" value, so every row stays aligned with ``images`` and rows
        from before read as unrated / no orientation. A group with nothing
        to say writes no dataset at all.
        """
        columns = _NUMERIC_GROUPS[group]
        f = self._f
        if not self._has_group[group]:
            if not self._group_wanted(group):
                return
            self._has_group[group] = True
        for name, dtype, fill in columns:
            if name not in f:
                f.create_dataset(name, shape=(self._n,), maxshape=(None,),
                                 dtype=dtype, chunks=(_META_CHUNK,),
                                 fillvalue=fill)
            f[name].resize(end, axis=0)
            f[name][self._n:end] = np.asarray(self._num_bufs[name],
                                              dtype=dtype)

    def mark(self) -> tuple:
        """Where the file stands now, for :meth:`rollback`: the rows and
        mask rows added so far, buffered or written, and which of the
        on-demand datasets exist or are owed to rows added already - a
        column the next flush makes for rows buffered before the mark
        holds their values, and must outlive a rollback to the mark."""
        owed_str = {name: self._has_str[name] or any(self._str_bufs[name])
                    for name in _STRING_COLUMNS}
        owed_group = {group: self._has_group[group]
                      or self._group_wanted(group)
                      for group in _NUMERIC_GROUPS}
        return (self._n + len(self._img_buf),
                self._mask_n + len(self._mask_px_buf),
                owed_str, owed_group,
                "mask_pixels" in self._f or bool(self._mask_px_buf))

    def _group_wanted(self, group: str) -> bool:
        """Whether a buffered sample has a value in ``group`` - what makes
        the next flush create it."""
        first, _dtype, fill = _NUMERIC_GROUPS[group][0]
        values = self._num_bufs[first]
        if isinstance(fill, float) and np.isnan(fill):
            return any(not np.isnan(v) for v in values)
        return any(v != fill for v in values)

    def _aligned_names(self) -> list:
        """Every one-per-sample dataset the file holds now."""
        f = self._f
        return [name for name in (("images", "labels", "gt", "split")
                                  + _STRING_COLUMNS + _NUMERIC_COLUMNS
                                  + tuple(self._foreign))
                if name in f]

    def rollback(self, mark):
        """Take back every sample and mask added since ``mark``.

        What is still buffered is dropped; what a flush already wrote is
        cut off again (a resize, which costs nothing like the write did),
        and a column or the mask table made since is deleted - so the file
        is as if those samples had never been offered. The export calls
        this for an image that fails part way: its samples used to stay
        in the file, unlisted and, for a mask with no name, uncounted
        (3.0.0).
        """
        rows, masks, had_str, had_group, had_masks = mark
        f = self._f
        if rows >= self._n:
            keep = rows - self._n
            for buf in ((self._img_buf, self._lbl_buf, self._gt_buf,
                         self._split_buf) + tuple(self._str_bufs.values())
                        + tuple(self._num_bufs.values())):
                del buf[keep:]
            self._img_bytes = sum(getattr(a, "nbytes", 0)
                                  for a in self._img_buf)
        else:
            for buf in ((self._img_buf, self._lbl_buf, self._gt_buf,
                         self._split_buf) + tuple(self._str_bufs.values())
                        + tuple(self._num_bufs.values())):
                buf.clear()
            self._img_bytes = 0
            for name in self._aligned_names():
                f[name].resize(rows, axis=0)
            self._n = rows
        if masks >= self._mask_n:
            keep = masks - self._mask_n
            for buf in (self._mask_px_buf, self._mask_row_buf,
                        self._mask_name_buf):
                del buf[keep:]
            self._mask_bytes = sum(a.nbytes for a in self._mask_px_buf)
        else:
            for buf in (self._mask_px_buf, self._mask_row_buf,
                        self._mask_name_buf):
                buf.clear()
            self._mask_bytes = 0
            for name in ("mask_pixels", "mask_sample", "mask_names"):
                if name in f:
                    f[name].resize(masks, axis=0)
            self._mask_n = masks
        # Made since the mark for the taken-back rows alone (every row
        # kept reads as its unset value there): gone again, so a later
        # sample with a value makes it afresh, sized to the rows then
        # written.
        for name in _STRING_COLUMNS:
            if self._has_str[name] and not had_str[name]:
                if name in f:
                    del f[name]
                self._has_str[name] = False
        for group, columns in _NUMERIC_GROUPS.items():
            if self._has_group[group] and not had_group[group]:
                for name, _dtype, _fill in columns:
                    if name in f:
                        del f[name]
                self._has_group[group] = False
        if not had_masks and "mask_pixels" in f:
            for name in ("mask_pixels", "mask_sample", "mask_names"):
                if name in f:
                    del f[name]

    def close(self) -> int:
        """Flush, close the file and return the total sample count."""
        try:
            self._flush()
            self._flush_masks()
        finally:
            total = self._n
            self._f.close()
        return total


def _positive_windows(pts, img_width, img_height, width, height, offset,
                      owners: "dict | None" = None):
    """The example crops for every label: ``{(x0, y0): (class_index, object_id)}``.

    Each label yields a crop centred on it plus eight more shifted by
    ``offset`` px - up, down, left, right and the four diagonals. The object is
    therefore always whole and always at a known position, while the ring gives
    the network the same translation variety that blind tiling produces at
    inference time.

    Every crop is nudged back inside the raster, so a label near an edge still
    contributes - it just yields fewer than nine, because crops pushed against
    the same edge land on each other and are kept once. An object that close to
    the border sits near its crop edge in the dataset, which is exactly how a
    tile will present it at inference.

    Two labels close together can also generate the same crop; it is kept once,
    for whichever label sits nearest its centre - and that label's object id
    goes with it, so the crop names the object it is actually framed on.

    ``pts`` are ``(x, y, class_index, object_id)``. Pass a dict as
    ``owners`` to have it filled with ``{(x0, y0): index into pts}`` - which
    label each crop is framed on, so the export can write that label's
    confidence and orientation with it (the same label its object id
    comes from).
    """
    windows: dict[tuple[int, int], tuple[int, str, float]] = {}
    max_x, max_y = img_width - width, img_height - height
    if max_x < 0 or max_y < 0:
        return {}

    def offer(x0, y0, x, y, class_index, object_id, index):
        """Record a crop, keeping whichever label sits nearest its centre."""
        x0 = min(max(x0, 0), max_x)
        y0 = min(max(y0, 0), max_y)
        away = max(abs(x - (x0 + width / 2.0)), abs(y - (y0 + height / 2.0)))
        held = windows.get((x0, y0))
        if held is None or away < held[2]:
            windows[(x0, y0)] = (class_index, object_id, away, index)

    # Pass 1: the exactly-centred crop for every label, using the same centring
    # rule as the sub-image GeoTIFF export. Dicts keep insertion order, so these
    # are written to the dataset before any shifted copy - the first snippet of
    # each label is the one framed exactly like its sub-image.
    bases = []
    for index, (x, y, class_index, object_id) in enumerate(pts):
        base_x, base_y = centered_window(
            x, y, width, height, img_width, img_height)
        # The window centred on the label before any edge shift: where the
        # offset copies are measured from, and the crop that needs no
        # explaining. The dialog's estimate runs this for every label of
        # the project, so a centred crop logs nothing (20,000 lines cost it
        # a third of its time); a crop the edge shifted is logged, so a
        # real off-centre export can be traced to its label.
        centre_x = int(round(x)) - width // 2
        centre_y = int(round(y)) - height // 2
        bases.append((centre_x, centre_y, x, y, class_index, object_id, index))
        offer(base_x, base_y, x, y, class_index, object_id, index)
        if (base_x, base_y) != (centre_x, centre_y):
            debug(f"h5 centre crop: label px ({x:.1f}, {y:.1f}) on "
                  f"{img_width}x{img_height} -> window ({base_x}, {base_y}), "
                  f"label at ({x - base_x:.1f}, {y - base_y:.1f}) of "
                  f"{width}x{height}")

    # Pass 2: the eight offsets, measured from the window centred on the
    # label BEFORE the edge shift - offer() shifts each copy inside the
    # image on its own. Measured from the shifted crop, a label 6 px from
    # an edge got three copies pushed clean off it, written as gt=True
    # crops of empty ground (audit 2026-10-28, 2.9.11). Copies the edge
    # pushes onto one spot are kept once, as ever.
    if offset > 0:
        for centre_x, centre_y, x, y, class_index, object_id, index in bases:
            for dy in (-offset, 0, offset):
                for dx in (-offset, 0, offset):
                    if dx == 0 and dy == 0:
                        continue  # already placed in pass 1
                    offer(centre_x + dx, centre_y + dy, x, y, class_index,
                          object_id, index)

    if owners is not None:
        owners.update({pos: held[3] for pos, held in windows.items()})
    return {pos: (held[0], held[1]) for pos, held in windows.items()}


def _excluded_grid(positive_positions, xs, ys, width, height):
    """Grid windows overlapping any example crop, which cannot be negatives.

    A hard negative must not share a single pixel with an example, or the same
    ground would be taught as both. A grid window at ``x0`` overlaps a crop at
    ``px`` exactly when ``px - width < x0 < px + width``, a contiguous run of
    the sorted offsets, so each crop marks its own block.
    """
    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    if not positive_positions or mask.size == 0:
        return mask
    xs_arr, ys_arr = np.asarray(xs), np.asarray(ys)
    for px, py in positive_positions:
        ix0 = int(np.searchsorted(xs_arr, px - width, side="right"))
        ix1 = int(np.searchsorted(xs_arr, px + width, side="left"))
        iy0 = int(np.searchsorted(ys_arr, py - height, side="right"))
        iy1 = int(np.searchsorted(ys_arr, py + height, side="left"))
        mask[iy0:iy1, ix0:ix1] = True
    return mask


def _negative_split_pool(count, ratio, rng):
    """A shuffled array of ``count`` split values in the given proportions.

    Quotas are exact rather than rolled per snippet, so an image with a
    handful of hard negatives still splits 70/15/15 instead of landing them
    all in one set by chance. Cumulative boundaries keep every share
    non-negative whatever the ratio rounds to.
    """
    if count <= 0:
        return np.empty(0, dtype="uint8")
    train = min(int(round(count * ratio[0])), count)
    upto_validate = min(max(int(round(count * (ratio[0] + ratio[1]))), train),
                        count)
    pool = np.empty(count, dtype="uint8")
    pool[:train] = 0
    pool[train:upto_validate] = 1
    pool[upto_validate:] = 2
    rng.shuffle(pool)
    return pool


def _prepare_entry_named(entry) -> dict:
    """A painted mask read for the export, or the reason it cannot be: its
    window and runs (masks.prepare_entry), and the name it is written
    under - asked for here, before any crop, not when the first crop it
    touches is written."""
    prepared = prepare_entry(entry)
    if "name" not in prepared:
        raise KeyError("name")
    return prepared


def export_image(writer, path, labels, height, width, overlap, channels,
                 split_value, class_to_index, hard_negative_index,
                 cancel_check=None, negative_ratio=None, rng=None,
                 positive_offset=DEFAULT_POSITIVE_OFFSET,
                 examples_only=False, location="", pixel_dtype="uint8",
                 protect_labels=(), skipped_masks=None):
    """Extract one raster's examples and hard negatives into ``writer``.

    Returns ``(added, negative_counts, excluded)`` - the number of snippets
    added, how many hard negatives went to each split, and how many grid
    windows were withheld for overlapping an example.

    Examples are cut around the labels themselves: one crop centred on each
    label and eight more shifted by ``positive_offset`` px (see
    ``_positive_windows``), so an object is never sliced by a window edge that
    happened to fall across it.

    Hard negatives come from sliding a window over the raster, skipping any
    that overlaps an example crop - so no ground is ever taught as both an
    object and not-an-object. Windows never cross the image edge (a final
    window is shifted to fit), so every snippet is exactly HxW.

    ``protect_labels`` are labels that are NOT being exported here but whose
    ground must still be kept out of the negative grid: every other object
    on this raster, whatever its class. Without them the rule "nothing
    labelled becomes a hard negative" only held because every run happened
    to export every label it knew about - exporting one linked object, or
    exporting negatives alone, would have offered the rest as background.
    They are protected with the same crop footprint the exported labels get,
    so the guarded area does not depend on which labels were chosen.

    With ``negative_ratio`` set, this image's hard negatives are shared out
    over train/validate/test in those proportions instead of all taking
    ``split_value``; examples always take ``split_value``.

    With ``examples_only`` set, only the label-bearing example crops are
    written - the hard-negative sliding window never runs.

    ``location`` is the image's free-text location tag; every snippet cut
    from this raster (examples and negatives alike) records it in the
    ``locations`` dataset.

    ``pixel_dtype`` selects how snippet pixels are stored: "uint8" applies
    the per-raster display stretch (the historical behaviour, honouring
    ``channels``); "float32" writes one grayscale channel of native-scale
    values with NO stretch (see :func:`_float_window_pixels`).

    Every painted mask is read before anything is written. One of an
    exported label that cannot be read - its numbers wrong, or no name -
    fails the image (raises) with nothing of it written; a name used to be
    asked for only once the first crop it touched was being written, with
    the crops before it already in. One of a label that is only
    protected is left out instead, its ground still guarded, and why is
    appended to ``skipped_masks`` (as "label <id>: <why>") when a list is
    given: it used to fail the whole image for a label not even being
    exported (3.0.0).
    """
    added = 0
    negative_counts = [0, 0, 0]
    step_x = max(1, int(round(width * (1.0 - overlap))))
    step_y = max(1, int(round(height * (1.0 - overlap))))

    # Label pixel positions + resolved class indices (drop unknown classes).
    pts, pt_labels = [], []
    for lab in labels:
        ci = class_to_index.get(lab.class_name)
        if ci is not None:
            pts.append((float(lab.pixel_x), float(lab.pixel_y), ci,
                        str(getattr(lab, "object_id", "") or "")))
            pt_labels.append(lab)

    # Every painted mask on this image, in source-pixel anchoring - the
    # protected labels' too, since an object-scoped export crops ground
    # their masks lie on. Each example crop gets every mask that intersects
    # it (re-anchored by pure translation), so the mask table stays true to
    # the ground even where crops overlap or a neighbouring object's mask
    # leaks into the window; built from the exported labels alone, a
    # masked hull 20 px from the one exported was taught as background.
    # Prepared once for the whole image, not once per crop: each of these
    # is asked about every one of the nine crops of every label, and the
    # RLE parse in front of that read used to be repeated every time.
    exported = {id(lab) for lab in labels}
    mask_entries = [_prepare_entry_named(entry) for lab in labels
                    for entry in getattr(lab, "masks", []) or []]
    for lab in protect_labels or ():
        if id(lab) in exported:
            continue
        for entry in getattr(lab, "masks", []) or []:
            try:
                mask_entries.append(_prepare_entry_named(entry))
            except Exception as exc:  # noqa: BLE001 - left out, and said
                if skipped_masks is not None:
                    skipped_masks.append(
                        f"label {getattr(lab, 'id', '?')}: {exc}")

    # Opened as the canvas opens: without listing the folder for sidecars
    # (2.6 ms against 0.4 ms per open in a folder of 13,000).
    with gdal_config.opened(path) as src:
        nodata = src.nodata
        as_float = is_float_format(pixel_dtype)
        # One contrast stretch per raster (None for uint8 sources), so every
        # snippet of this image is scaled identically - and the one every
        # display surface shares, sampled once per file however many
        # exports ask (0.8 s a 16-bit image without overviews). The float32
        # format never stretches, so it skips the sampling read.
        scaling = None if as_float else cached_band_scaling(src)

        def window_pixels(win):
            """The window's pixels and how many of them were filled in."""
            stats = {}
            if as_float:
                arr = _float_window_pixels(src, win, nodata, stats=stats)
                if arr is not None and pixel_dtype == "float16":
                    arr = arr.astype(np.float16)     # buffered at half size
            else:
                arr = _window_pixels(src, win, channels, nodata,
                                     scaling=scaling, stats=stats)
            return arr, stats.get("nodata", 0)

        offset = max(0, int(positive_offset))
        owners: dict = {}
        positives = _positive_windows(
            pts, src.width, src.height, width, height, offset, owners=owners)

        for (x0, y0), (class_index, object_id) in positives.items():
            if cancel_check and cancel_check():
                return added, negative_counts, 0
            arr, filled = window_pixels(Window(x0, y0, width, height))
            if arr is None:
                continue  # entirely nodata
            # The label this crop is framed on - its object id's label -
            # supplies the rating and orientation written with it.
            owner = pt_labels[owners[(x0, y0)]]
            row = writer.add(
                arr, class_index, True, split_value, location=location,
                object_id=object_id,
                confidence=getattr(owner, "confidence", 0),
                orientation=(getattr(owner, "orientation_px_rad", None),
                             getattr(owner, "orientation_deg", None),
                             getattr(owner, "orientation_derived", False)),
                nodata_filled=filled)
            for entry in mask_entries:
                layer = entry_in_window(entry, x0, y0, width, height)
                if layer.any():
                    writer.add_mask(row, entry["name"], layer)
            added += 1

        if examples_only:
            # No hard negatives wanted: the sliding window never runs.
            return added, negative_counts, 0

        xs = _snippet_positions(src.width, width, step_x)
        ys = _snippet_positions(src.height, height, step_y)
        # Guarded ground: the crops actually being written, plus the crops
        # every other labelled object on this raster WOULD occupy. The class
        # index is irrelevant here - a label of a class this export does not
        # carry (or does not want) still marks ground that is not background.
        guarded = set(positives)
        if protect_labels:
            guarded |= set(_positive_windows(
                [(float(l.pixel_x), float(l.pixel_y), 0, "")
                 for l in protect_labels],
                src.width, src.height, width, height, offset))
        excluded = _excluded_grid(guarded, xs, ys, width, height)

        pool, taken = None, 0
        if negative_ratio is not None:
            # Quotas cover every window that will be a hard negative. Windows
            # dropped for being all nodata simply leave the tail of the
            # shuffled pool unused, which takes a random share from each split
            # rather than skewing one.
            pool = _negative_split_pool(
                int(excluded.size - excluded.sum()), negative_ratio,
                rng if rng is not None else np.random.default_rng())

        for iy, y0 in enumerate(ys):
            for ix, x0 in enumerate(xs):
                if cancel_check and cancel_check():
                    return added, negative_counts, int(excluded.sum())
                if excluded[iy, ix]:
                    continue  # shares ground with an example
                arr, filled = window_pixels(Window(x0, y0, width, height))
                if arr is None:
                    continue  # entirely nodata
                negative_split = split_value
                if pool is not None and taken < pool.size:
                    negative_split = int(pool[taken])
                    taken += 1
                writer.add(arr, hard_negative_index, False, negative_split,
                           location=location, nodata_filled=filled)
                negative_counts[negative_split] += 1
                added += 1
    return added, negative_counts, int(excluded.sum())


class H5ExportWorker(QObject):
    """Runs the HDF5 export off the UI thread."""

    progress = pyqtSignal(int, int, int)   # (image_index, total_images, samples)
    finished = pyqtSignal(object, str)     # (summary dict or None, error)

    def __init__(self, out_path, images, options):
        """Store the output path, image list and export options.

        ``images`` is a list of :class:`ExportImage`. The per-image
        ``examples_only`` lets one run mix labels-only images with flagged
        hard-negative sources, which are slid in full; ``protect`` carries
        the labels that must stay out of the negative grid without being
        exported.
        """
        super().__init__()
        self._out_path = out_path
        self._images = images
        self._options = options
        self._cancelled = False

    def cancel(self):
        """Request cancellation (checked between snippets and images)."""
        self._cancelled = True

    def process(self):
        """Build the dataset and emit a summary (or an error).

        An image that fails part way is taken back out of the file
        (H5DatasetWriter.rollback), so the samples counted are the samples
        written; the summary's ``skipped_masks`` lists the unreadable masks
        of labels that were only protected, left out (3.0.0).
        """
        opts = self._options
        writer = None
        errors = []
        skipped_masks = []
        # One generator for the whole export, so each image's negatives are
        # shuffled independently but the run stays self-contained.
        rng = np.random.default_rng()
        negative_counts = [0, 0, 0]
        excluded = 0
        try:
            # Inside the try: a class list without hard_negative used to
            # raise out of process() before any signal, and the export
            # never finished (3.0.0).
            classes = opts["classes"]
            class_to_index = {name: i for i, name in enumerate(classes)}
            if HARD_NEGATIVE not in classes:
                # In these words whatever the Python: 3.14's list.index
                # no longer names the value.
                raise ValueError(f"'{HARD_NEGATIVE}' is not in list")
            hard_negative_index = classes.index(HARD_NEGATIVE)
            split_value = opts["split_value"]
            if split_value not in (0, 1, 2):
                # -1 used to count the negatives as test (the list's end)
                # and write 255 in the split column (3.0.0).
                raise ValueError(
                    "split_value must be 0 (train), 1 (validate) or 2 "
                    f"(test), not {split_value!r}.")
            negative_ratio = (opts.get("negative_ratio")
                              if opts.get("split_negatives") else None)
            writer = H5DatasetWriter(
                self._out_path, opts["height"], opts["width"],
                opts["channels"], classes,
                chunk=opts.get("chunk", _DEFAULT_CHUNK),
                compression=opts.get("compression"),
                overlap=opts.get("overlap"),
                split_negatives=opts.get("split_negatives"),
                # Recorded only when it was used: the spin boxes' values
                # with the split off were written as the file's ratio
                # (3.0.0).
                negative_ratio=negative_ratio,
                positive_offset=opts.get("positive_offset"),
                pixel_dtype=opts.get("pixel_dtype", "uint8"))
            total_images = len(self._images)
            samples = 0
            for i, request in enumerate(self._images):
                if self._cancelled:
                    break
                self.progress.emit(i, total_images, samples)
                if not os.path.exists(request.path):
                    errors.append((request.path, "file not found"))
                    continue
                mark = writer.mark()
                notes = []
                try:
                    added, negatives, dropped = export_image(
                        writer, request.path, request.labels,
                        opts["height"], opts["width"],
                        opts["overlap"], opts["channels"], split_value,
                        class_to_index, hard_negative_index,
                        cancel_check=lambda: self._cancelled,
                        negative_ratio=negative_ratio, rng=rng,
                        positive_offset=opts.get(
                            "positive_offset", DEFAULT_POSITIVE_OFFSET),
                        examples_only=request.examples_only,
                        location=request.location,
                        pixel_dtype=opts.get("pixel_dtype", "uint8"),
                        protect_labels=request.protect,
                        skipped_masks=notes)
                except Exception as e:  # noqa: BLE001 - report, keep going
                    # Nothing of a failed image stays in the file.
                    writer.rollback(mark)
                    errors.append((request.path, str(e)))
                    continue
                samples += added
                excluded += dropped
                # split_idx, not i: reusing the outer image index here
                # left it stuck at 2 after the first image with negatives,
                # so every later progress signal reported a stale index.
                for split_idx, count in enumerate(negatives):
                    negative_counts[split_idx] += count
                skipped_masks.extend((request.path, note) for note in notes)
            added_classes = writer.added_classes
            dropped_classes = writer.dropped_classes
            total = writer.close()
            writer = None
            self.finished.emit(
                {"total": total, "path": self._out_path,
                 "cancelled": self._cancelled, "errors": errors,
                 "skipped_masks": skipped_masks,
                 "added_classes": added_classes,
                 "dropped_classes": dropped_classes,
                 "split_negatives": bool(negative_ratio),
                 "negative_counts": negative_counts,
                 "excluded": excluded}, "")
        except Exception as e:  # noqa: BLE001 - surfaced to the user
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            self.finished.emit(None, str(e))


def _choice_label(choices: dict, value):
    """Reverse-lookup a combo label from its value, or None."""
    for label, choice in choices.items():
        if choice == value:
            return label
    return None


class H5ExportDialog(QDialog):
    """Setup dialog for the HDF5 dataset export.

    Settings carry over between exports: ``defaults`` pre-fills the widgets
    (the caller's last-used options), and once the output path points at an
    existing dataset its own recorded settings take over - the ones that are
    fixed at creation time are shown but locked.
    """

    def __init__(self, counts=None, parent=None, defaults=None,
                 selection=None, estimator=None):
        """Build the dialog.

        ``counts`` sizes the scope options - keys ``all``, ``visible``,
        ``labelled_all``, ``labelled_visible``, ``flagged_all`` and
        ``flagged_visible``, each an image count, all defaulting to 0.

        ``selection`` is what turns this into the per-object dialog: keys
        ``ids`` (the chosen object ids), ``instances`` and
        ``instances_visible`` (how many images they appear in) and
        ``classes`` ({class name: count} across those instances, so a linked
        object whose views disagree about a class shows the disagreement
        before it is exported). ``None`` for the whole-project export.

        ``estimator`` is called with this dialog and must return an
        ``estimate_export`` dict - what the current settings would write.
        It runs on every change, so it must not touch the filesystem.
        """
        super().__init__(parent)
        self._counts = dict(counts or {})
        self._selection = dict(selection) if selection else None
        self._estimator = estimator
        # One count per burst of changes, not one per control: the estimate
        # walks every label of the project (1.4 s at 20,000), and restoring
        # the last export's settings below used to run it eight times
        # before the dialog had even shown. Made before any widget, since
        # the first scope toggle already asks for a count.
        self._estimate_timer = QTimer(self)
        self._estimate_timer.setSingleShot(True)
        self._estimate_timer.setInterval(150)
        self._estimate_timer.timeout.connect(self._count_estimate)
        self._defaults = dict(defaults or {})
        # Why the output file cannot take an append ("" while it can) -
        # read with the path, consulted by every Export-enable check (M4).
        self._path_refusal = ""
        self.setWindowTitle("Export HDF5 Dataset")
        self.setMinimumWidth(500)
        self._build_ui()

    def _build_ui(self):
        """Assemble the dialog widgets."""
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Extract H x W pixel snippets from the images with a sliding window "
            "and write the HDF5 CNN dataset. Snippets containing a label become "
            "genuine examples; all others are hard negatives. Existing files "
            "are appended to."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # Where the examples come from. When the dialog was opened on an
        # object, that object leads the list and is preselected.
        n = self._counts
        ex_box = QGroupBox("Examples (gt=true) from")
        ex_layout = QVBoxLayout(ex_box)
        self._example_buttons = []
        if self._selection:
            summary = self._selection_summary()
            layout.addWidget(self._selection_banner(summary))
            self._add_example_option(
                ex_layout, EXAMPLES_OBJECT,
                f"The selected object - every image it appears in "
                f"({self._selection.get('instances', 0)})",
                "Export the true-positive snippets for this object alone, "
                "from every image it was labelled in.")
            self._add_example_option(
                ex_layout, EXAMPLES_OBJECT_VISIBLE,
                f"The selected object - only layers toggled on "
                f"({self._selection.get('instances_visible', 0)})",
                "The same, restricted to the images currently toggled on in "
                "the viewer.",
                enabled=self._selection.get("instances_visible", 0) > 0)
        self._add_example_option(
            ex_layout, EXAMPLES_VISIBLE,
            f"Layers toggled on, with labels ({n.get('labelled_visible', 0)})",
            "Every label on the images toggled on in the viewer.",
            enabled=n.get("labelled_visible", 0) > 0)
        self._add_example_option(
            ex_layout, EXAMPLES_ALL,
            f"All loaded layers, with labels ({n.get('labelled_all', 0)})",
            "Every label in the project's loaded imagery, visible or not.",
            enabled=n.get("labelled_all", 0) > 0)
        self._add_example_option(
            ex_layout, EXAMPLES_NONE, "Nothing - hard negatives only",
            "Write no examples at all: just the sliding-window negatives "
            "chosen below, which is how a set is topped up with negatives "
            "from a new area.")
        layout.addWidget(ex_box)

        # ...and, independently, which images get slid for hard negatives.
        neg_box = QGroupBox("Hard negatives (gt=false) from")
        neg_layout = QVBoxLayout(neg_box)
        self._negative_buttons = []
        self._add_negative_option(
            neg_layout, NEGATIVES_NONE, "Nothing - true positives only",
            "No sliding window runs; the file gets example crops alone.")
        self._add_negative_option(
            neg_layout, NEGATIVES_SAME,
            "Only the images that contribute examples",
            "Slide the same images the examples came from, and no others - "
            "so the export contains no image made up entirely of negatives.")
        self._add_negative_option(
            neg_layout, NEGATIVES_VISIBLE,
            f"Layers toggled on ({n.get('visible', 0)})",
            "Slide every image toggled on in the viewer, labelled or not.",
            enabled=n.get("visible", 0) > 0)
        self._add_negative_option(
            neg_layout, NEGATIVES_FLAGGED,
            f"Flagged hard-negative sources only "
            f"({n.get('flagged_all', 0)})",
            "Only the images flagged as hard-negative sources (right click "
            "an image on the canvas): confusers with no true positives.",
            enabled=n.get("flagged_all", 0) > 0)
        self._add_negative_option(
            neg_layout, NEGATIVES_ALL,
            f"All loaded layers ({n.get('all', 0)})",
            "Slide every loaded image.",
            enabled=n.get("all", 0) > 0)
        layout.addWidget(neg_box)

        # Nothing labelled is ever offered as background, whatever these two
        # say - every label on an image guards its ground (see export_image).
        guard = QLabel(
            "Labelled ground is never written as a hard negative, whichever "
            "images are slid.")
        guard.setWordWrap(True)
        layout.addWidget(guard)

        # Options
        opts = QGroupBox("Snippet options")
        form = QFormLayout(opts)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, 8192)
        self.height_spin.setValue(64)
        # The usable offset range depends on the snippet size.
        self.height_spin.valueChanged.connect(self._update_ok_enabled)
        form.addRow("Snippet height (px):", self.height_spin)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 8192)
        self.width_spin.setValue(64)
        self.width_spin.valueChanged.connect(self._update_ok_enabled)
        form.addRow("Snippet width (px):", self.width_spin)

        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 95)
        self.overlap_spin.setValue(50)
        self.overlap_spin.setSuffix(" %")
        form.addRow("Overlap:", self.overlap_spin)

        self.channel_combo = QComboBox()
        self.channel_combo.addItems(list(CHANNEL_CHOICES.keys()))
        form.addRow("Channels:", self.channel_combo)

        self.pixel_format_combo = QComboBox()
        self.pixel_format_combo.addItems(list(PIXEL_FORMAT_CHOICES.keys()))
        self.pixel_format_combo.setToolTip(
            "uint8 stores display-stretched bytes (each raster's 2-98 "
            "percentile window). float32 stores one grayscale channel of "
            "NATIVE-scale values: float imagery (sonar dB, elevation) "
            "passes through unchanged, so the same physical value reads "
            "the same in every image, and integer imagery is divided by "
            "its full range (uint8 by 255) to land in 0-1. float16 is the "
            "same at half precision - three significant figures, nothing "
            "beyond +-65504 - in half the file. (New files only.)")
        self.pixel_format_combo.currentTextChanged.connect(
            self._on_pixel_format_changed)
        form.addRow("Pixel format:", self.pixel_format_combo)

        self.offset_check = QCheckBox("Add 8 offset copies of each example")
        self.offset_check.setChecked(True)
        self.offset_check.setToolTip(
            "When on, every label yields the centred snippet plus eight more "
            "shifted by the offset below - up, down, left, right and the "
            "diagonals - so the object appears at nine known positions. When "
            "off, only the centred snippet is exported.")
        self.offset_check.toggled.connect(self._on_offset_toggled)
        form.addRow("", self.offset_check)

        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(1, 4096)
        self.offset_spin.setValue(DEFAULT_POSITIVE_OFFSET)
        self.offset_spin.setSuffix(" px")
        self.offset_spin.setToolTip(
            "Shift distance for the eight offset copies. Hard negatives that "
            "would overlap any example crop are left out.")
        self.offset_spin.valueChanged.connect(self._update_ok_enabled)
        form.addRow("Example offset:", self.offset_spin)

        self._offset_note = QLabel("")
        self._offset_note.setWordWrap(True)
        self._offset_note.setStyleSheet("color: #cc0000;")
        form.addRow("", self._offset_note)

        self.split_combo = QComboBox()
        self.split_combo.addItems(list(SPLIT_CHOICES.keys()))
        self.split_combo.setToolTip(
            "Which set this batch's snippets belong to. Hard negatives take "
            "this too, unless they are split by the ratio below.")
        form.addRow("Split (this batch):", self.split_combo)

        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(1, 8192)
        self.chunk_spin.setValue(1)
        self.chunk_spin.setToolTip(
            "HDF5 samples per chunk. 1 = fastest shuffled reads during "
            "training; larger favours sequential reads. (New files only.)")
        form.addRow("Chunk (samples):", self.chunk_spin)

        self.compress_combo = QComboBox()
        self.compress_combo.addItems(list(COMPRESSION_CHOICES.keys()))
        self.compress_combo.setToolTip(
            "Compression for the images dataset. None = fastest random reads. "
            "(New files only.)")
        form.addRow("Image compression:", self.compress_combo)
        layout.addWidget(opts)

        # Hard-negative split
        neg_box = QGroupBox("Hard negatives")
        self._neg_box = neg_box  # greyed out when no negatives are written
        neg_layout = QVBoxLayout(neg_box)
        self.split_negatives_check = QCheckBox(
            "Split hard negatives across train / validate / test")
        self.split_negatives_check.setToolTip(
            "Share each image's hard negatives out over all three sets in the "
            "ratio below, instead of putting them all in the batch's split. "
            "Labelled snippets are unaffected. Quotas are per image, so every "
            "image is represented in every set.")
        self.split_negatives_check.toggled.connect(self._on_split_negatives)
        neg_layout.addWidget(self.split_negatives_check)

        ratio_row = QHBoxLayout()
        self.negative_ratio_spins = {}
        for name, default in (("Train", 70), ("Validate", 15), ("Test", 15)):
            ratio_row.addWidget(QLabel(f"{name}:"))
            spin = QSpinBox()
            spin.setRange(0, 100)
            spin.setValue(default)
            spin.setSuffix(" %")
            spin.setEnabled(False)  # the checkbox starts clear
            spin.valueChanged.connect(self._update_ok_enabled)
            self.negative_ratio_spins[name] = spin
            ratio_row.addWidget(spin)
        ratio_row.addStretch(1)
        neg_layout.addLayout(ratio_row)

        self._ratio_note = QLabel("")
        self._ratio_note.setStyleSheet("color: #cc0000;")
        neg_layout.addWidget(self._ratio_note)
        layout.addWidget(neg_box)

        # Output file
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output .h5:"))
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("dataset.h5 (existing file is appended)")
        self.out_edit.textChanged.connect(self._on_out_path_changed)
        out_row.addWidget(self.out_edit, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._choose_file)
        out_row.addWidget(browse)
        layout.addLayout(out_row)

        self._append_note = QLabel("")
        self._append_note.setStyleSheet("color: #0066cc;")
        layout.addWidget(self._append_note)

        # Labels the export cannot reach whatever is chosen above.
        self.unreachable_label = QLabel("")
        self.unreachable_label.setWordWrap(True)
        unreachable = self._unreachable_note()
        if unreachable:
            self.unreachable_label.setText(unreachable)
        layout.addWidget(self.unreachable_label)

        # What the current settings would actually write. Pure arithmetic
        # on the label positions and the grid step - no raster is opened -
        # so it can follow every keystroke. Without it the only way to find
        # out was to press Export: at 64 px with 50% overlap one 12k x 12k
        # mosaic is about 140,000 windows, and the difference between a 2 GB
        # file and a 200 GB one is one spin box.
        self.estimate_label = QLabel("")
        self.estimate_label.setWordWrap(True)
        layout.addWidget(self.estimate_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        # An opening pair for the two axes. Opened on an object, the useful
        # default is that object's true positives and nothing else; opened
        # from the menu it is what the single "All loaded layers" scope used
        # to mean - every labelled image exported and every image slid.
        if self._selection:
            self._select_value(self._example_buttons, EXAMPLES_OBJECT)
            self._select_value(self._negative_buttons, NEGATIVES_NONE)
        else:
            self._select_value(self._example_buttons, EXAMPLES_ALL)
            self._select_value(self._negative_buttons, NEGATIVES_ALL)

        # Last: setting the path fires _on_out_path_changed, which needs every
        # widget above to exist, and lets the file's own settings win over the
        # caller's defaults.
        self._apply_settings(self._defaults)
        self.out_edit.setText(self._defaults.get("out_path", ""))
        self._on_out_path_changed()
        # The axes may have been set before their toggled signals were
        # connected, so run the handler once for the initial enabled states.
        self._on_scope_changed()
        for spin in (self.height_spin, self.width_spin, self.overlap_spin,
                     self.offset_spin):
            spin.valueChanged.connect(self._refresh_estimate)
        self.offset_check.toggled.connect(self._refresh_estimate)
        self.channel_combo.currentIndexChanged.connect(self._refresh_estimate)
        self.pixel_format_combo.currentIndexChanged.connect(
            self._refresh_estimate)
        # The first count on the spot, so the dialog opens with its number
        # showing; the restores above each asked for one, now coalesced.
        self._estimate_timer.stop()
        self._count_estimate()

    def _refresh_estimate(self, *_args):
        """Show what the current settings would write - once the changes
        have stopped for a moment."""
        if self._estimator is None:
            return
        self._estimate_timer.start()

    def _count_estimate(self):
        """Run the estimate and show it."""
        if self._estimator is None:
            return
        try:
            estimate = self._estimator(self)
        except Exception as exc:      # noqa: BLE001 - a count must not block
            debug(f"h5 estimate failed: {type(exc).__name__}: {exc}")
            self.estimate_label.setText("")
            return
        self.estimate_label.setText(format_estimate(estimate)
                                    if estimate else "")

    def _apply_settings(self, settings):
        """Set the widgets from a settings dict; missing keys are left alone."""
        if not settings:
            return
        for key, spin in (("height", self.height_spin),
                          ("width", self.width_spin),
                          ("chunk", self.chunk_spin)):
            if settings.get(key) is not None:
                spin.setValue(int(settings[key]))
        if settings.get("positive_offset") is not None:
            offset = int(settings["positive_offset"])
            # 0 means the file was built without the eight offset copies.
            self.offset_check.setChecked(offset > 0)
            if offset > 0:
                self.offset_spin.setValue(offset)
        if settings.get("overlap") is not None:
            self.overlap_spin.setValue(int(round(float(settings["overlap"]) * 100)))
        if settings.get("split_negatives") is not None:
            self.split_negatives_check.setChecked(
                bool(settings["split_negatives"]))
        # The remembered axes, when they still apply. An object scope is
        # never restored: it belongs to the selection this dialog was opened
        # on, not to the last export. And a dialog opened ON an object keeps
        # its own pair (this object, no negatives): the last whole-project
        # export's scopes used to replace it and offer to slide every loaded
        # image again (audit 2026-11-05 M5).
        if self._selection is None:
            wanted = settings.get("examples_scope")
            if wanted in (EXAMPLES_VISIBLE, EXAMPLES_ALL, EXAMPLES_NONE):
                self._select_value(self._example_buttons, wanted)
            if settings.get("negatives_scope"):
                self._select_value(self._negative_buttons,
                                   settings["negatives_scope"])
        ratio = settings.get("negative_ratio")
        if ratio is not None and len(ratio) == 3:
            for spin, share in zip(
                    (self.negative_ratio_spins["Train"],
                     self.negative_ratio_spins["Validate"],
                     self.negative_ratio_spins["Test"]), ratio):
                spin.setValue(int(round(float(share) * 100)))
        for key, choices, combo in (
                ("channels", CHANNEL_CHOICES, self.channel_combo),
                ("split_value", SPLIT_CHOICES, self.split_combo),
                ("compression", COMPRESSION_CHOICES, self.compress_combo),
                ("pixel_dtype", PIXEL_FORMAT_CHOICES,
                 self.pixel_format_combo)):
            if key in settings:
                label = _choice_label(choices, settings[key])
                if label is not None:
                    combo.setCurrentText(label)

    def _add_example_option(self, box, value, text, tip, enabled=True):
        """One radio on the examples axis."""
        self._add_option(box, self._example_buttons, value, text, tip,
                         enabled)

    def _add_negative_option(self, box, value, text, tip, enabled=True):
        """One radio on the hard-negatives axis."""
        self._add_option(box, self._negative_buttons, value, text, tip,
                         enabled)

    def _add_option(self, box, bucket, value, text, tip, enabled):
        button = QRadioButton(text)
        button.setToolTip(tip)
        button.setEnabled(enabled)
        button.toggled.connect(self._on_scope_changed)
        box.addWidget(button)
        bucket.append((value, button))

    def _unreachable_note(self) -> str:
        """What this export cannot include, and why - or "".

        An image the project has labels for but the canvas has not loaded
        (its file was missing at open, or a relocation was declined) cannot
        contribute: the export reads pixels, and there are none to read.
        Better said here, before the export, than discovered by counting
        rows afterwards.
        """
        if self._selection:
            missing = self._selection.get("instances_unloaded", 0)
            if missing:
                return (f"{missing} image(s) this object was labelled in are "
                        "not loaded, and cannot be exported. Load them (or "
                        "relocate their files) to include those views.")
            return ""
        missing = self._counts.get("unloaded_labelled", 0)
        if missing:
            return (f"{missing} labelled image(s) are not loaded and cannot "
                    "be exported, whichever scope is chosen. Their labels "
                    "will be missing from the file.")
        return ""

    def _selection_summary(self) -> str:
        """One line naming the object(s) and how their views are classed."""
        ids = self._selection.get("ids") or []
        classes = self._selection.get("classes") or {}
        spread = ", ".join(f"{name} x{count}"
                           for name, count in sorted(classes.items()))
        who = (f"Object {ids[0][:8]}..." if len(ids) == 1
               else f"{len(ids)} objects")
        return (f"{who}   seen in {self._selection.get('instances', 0)} "
                f"image(s)   {spread}")

    def _selection_banner(self, summary: str) -> QLabel:
        """The object header, and a warning when its views disagree."""
        text = summary
        if len(self._selection.get("classes") or {}) > 1:
            # Not an error: the instances are exported under their own class
            # names, as any other export would. But two names on one linked
            # object is usually a disagreement worth settling first.
            text += ("\nThese views do not agree on a class. Each snippet is "
                     "written under its own label's class.")
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _checked_value(self, bucket, fallback):
        for value, button in bucket:
            if button.isChecked():
                return value
        return fallback

    def _select_value(self, bucket, wanted):
        """Check the option for ``wanted``, or the first enabled one."""
        for value, button in bucket:
            if value == wanted and button.isEnabled():
                button.setChecked(True)
                return True
        for _value, button in bucket:
            if button.isEnabled():
                button.setChecked(True)
                return False
        return False

    def examples_scope(self) -> str:
        """Which images contribute gt=True crops - an EXAMPLES_* value."""
        return self._checked_value(self._example_buttons, EXAMPLES_NONE)

    def negatives_scope(self) -> str:
        """Which images get slid for negatives - a NEGATIVES_* value."""
        return self._checked_value(self._negative_buttons, NEGATIVES_NONE)

    def selected_object_ids(self) -> list:
        """The object ids this dialog was opened on ([] when it was not)."""
        return list((self._selection or {}).get("ids") or [])

    def _fixed_widgets(self):
        """The widgets an existing file dictates.

        Storage layout (size, channels, chunking, compression) is fixed once
        the datasets exist. The object radius is not, but changing it would
        mix two extraction rules in one dataset, so a file keeps the one it
        was built with.
        """
        return (self.height_spin, self.width_spin, self.channel_combo,
                self.pixel_format_combo, self.chunk_spin, self.compress_combo,
                self.offset_spin, self.offset_check)

    def _on_pixel_format_changed(self, *_):
        """float storage is always single-channel grayscale."""
        is_float = is_float_format(PIXEL_FORMAT_CHOICES.get(
            self.pixel_format_combo.currentText()))
        if is_float:
            label = _choice_label(CHANNEL_CHOICES, 1)
            if label is not None:
                self.channel_combo.setCurrentText(label)
            self.channel_combo.setEnabled(False)
        elif self.pixel_format_combo.isEnabled():
            # Not file-locked (that path disables both combos together).
            self.channel_combo.setEnabled(True)

    def _on_split_negatives(self, enabled):
        """Enable the ratio inputs only while the split is switched on."""
        for spin in self.negative_ratio_spins.values():
            spin.setEnabled(enabled)
        self._update_ok_enabled()

    def _on_scope_changed(self, _checked=False):
        """Keep the split controls and the OK button in step with the axes."""
        self._neg_box.setEnabled(self._writes_negatives())
        self._update_ok_enabled()
        self._refresh_estimate()

    def _writes_negatives(self) -> bool:
        """Will this export write any hard negatives at all?

        Governs whether the split controls and their 100% check matter.
        """
        return self.negatives_scope() != NEGATIVES_NONE

    def _writes_anything(self) -> bool:
        """The one nonsense pair: no examples AND no negatives."""
        return (self.examples_scope() != EXAMPLES_NONE
                or self._writes_negatives())

    def _on_offset_toggled(self, enabled):
        """Enable the offset distance only while the copies are switched on."""
        self.offset_spin.setEnabled(enabled)
        self._update_ok_enabled()

    def _ratio_total(self) -> int:
        """The three ratio percentages summed."""
        return sum(s.value() for s in self.negative_ratio_spins.values())

    def _update_ok_enabled(self):
        """Export needs a path, a ratio totalling 100% and a usable offset."""
        has_path = bool(self.out_edit.text().strip())
        # The ratio only matters when negatives will actually be written.
        ratio_ok = (not self._writes_negatives()
                    or not self.split_negatives_check.isChecked()
                    or self._ratio_total() == 100)
        self._ratio_note.setText(
            "" if ratio_ok
            else f"The three shares must add up to 100% (currently "
                 f"{self._ratio_total()}%).")

        # Past half the snippet the label falls outside its own offset crops,
        # which would file snippets of empty ground as examples. Only applies
        # while the offset copies are switched on.
        limit = min(self.height_spin.value(), self.width_spin.value()) // 2
        offset_ok = (not self.offset_check.isChecked()
                     or self.offset_spin.value() < limit)
        self._offset_note.setText(
            "" if offset_ok
            else f"Offset must be under half the snippet ({limit} px), or the "
                 "object falls outside its own examples.")
        # An export with neither examples nor negatives would write an
        # empty file; it is the one pair of axis choices that means nothing.
        # A refused output file keeps Export off whatever else changes (M4).
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(
            has_path and ratio_ok and offset_ok and self._writes_anything()
            and not self._path_refusal)

    def _on_out_path_changed(self):
        """Adopt an existing target file's settings and enable/disable Export."""
        text = self.out_edit.text().strip()
        settings = read_settings(text)
        # A dataset the writer cannot grow is refused here, in the writer's
        # own words, instead of promised an append that fails at the first
        # flush (M4); the size widgets stay editable for the next path.
        self._path_refusal = (settings or {}).get("refusal", "")
        self._update_ok_enabled()

        if settings is not None and not self._path_refusal:
            # Snippet size, channels and storage are fixed once the datasets
            # exist; overlap is only a default, so it stays editable.
            self._apply_settings(settings)
            for widget in self._fixed_widgets():
                widget.setEnabled(False)
            self._append_note.setStyleSheet("color: #0066cc;")
            self._append_note.setText(
                "Existing dataset - snippets will be appended using its "
                "snippet size, channels, object radius and storage settings.")
            return

        for widget in self._fixed_widgets():
            widget.setEnabled(True)
        # Re-enabling everything may have freed the channels combo although
        # float32 (grayscale-only) is still selected.
        self._on_pixel_format_changed()
        if self._path_refusal:
            self._append_note.setStyleSheet("color: #cc0000;")
            self._append_note.setText(self._path_refusal)
            return
        self._append_note.setStyleSheet("color: #0066cc;")
        self._append_note.setText(existing_file_note(text))

    def _choose_file(self):
        """Pick an output .h5 (new or existing to append to)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export HDF5 Dataset", self.out_edit.text() or "dataset.h5",
            "HDF5 (*.h5 *.hdf5)", options=QFileDialog.DontConfirmOverwrite)
        if path:
            if not path.lower().endswith((".h5", ".hdf5")):
                path += ".h5"
            self.out_edit.setText(path)

    def output_path(self) -> str:
        """Return the chosen output .h5 path."""
        return self.out_edit.text().strip()

    def options(self) -> dict:
        """Return the export options (without ``classes``, added by the caller)."""
        return {
            "height": self.height_spin.value(),
            "width": self.width_spin.value(),
            "overlap": self.overlap_spin.value() / 100.0,
            "channels": CHANNEL_CHOICES[self.channel_combo.currentText()],
            "pixel_dtype": PIXEL_FORMAT_CHOICES[
                self.pixel_format_combo.currentText()],
            "split_value": SPLIT_CHOICES[self.split_combo.currentText()],
            "chunk": self.chunk_spin.value(),
            # 0 disables the eight offset copies (centred snippet only).
            "positive_offset": (self.offset_spin.value()
                                if self.offset_check.isChecked() else 0),
            "compression": COMPRESSION_CHOICES[self.compress_combo.currentText()],
            # The two axes; MainWindow turns them into the per-image
            # example/slide decisions the worker takes.
            "examples_scope": self.examples_scope(),
            "negatives_scope": self.negatives_scope(),
            "object_ids": self.selected_object_ids(),
            "split_negatives": (self.split_negatives_check.isChecked()
                                and self._writes_negatives()),
            "negative_ratio": tuple(
                self.negative_ratio_spins[name].value() / 100.0
                for name in ("Train", "Validate", "Test")),
        }
