"""Label data model and storage for point annotations."""
import copy
import hashlib
import json
import math
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from affine import Affine
from pyproj import Geod, Transformer
from rasterio.crs import CRS

from .debug_log import debug
from . import group_splits as _group_splits
from .display_settings import settings_from_project_data
from .identity import valid_attribution
from .model_review.ledger import verdicts_from_project_data
from .waypoint_io import plan_import

# WGS84 CRS (EPSG:4326)
WGS84 = CRS.from_epsg(4326)


def canonical_path(path: str) -> str:
    """One spelling for one file, so an image cannot become two.

    Qt's file dialog hands back "C:/dir/a.tif" while a directory walk
    builds "C:\\dir\\a.tif", and a plain dict has no idea those are the
    same raster: Add Directory on a folder and then Add Images on a file
    inside it produced two project images and two canvas layers, with the
    already-loaded guard unable to fire.

    normpath settles "..", doubled separators and trailing slashes. On
    Windows the separator is then written as "/": both spellings address
    the same file there, and "/" is what this application's own dialogs
    produce, so it is what most saved projects already hold and the choice
    that rewrites fewest of them on load. On POSIX nothing is swapped - a
    backslash is an ordinary character in a filename there, not a
    separator. Carrying a project between the two platforms is the
    relocation feature's job, not this one's.
    """
    if not path:
        return path
    canonical = os.path.normpath(path)
    if os.sep == "\\":
        canonical = canonical.replace("\\", "/")
    return canonical


class ImagePaths(dict):
    """``LabelProject.images``, keyed by :func:`canonical_path`.

    A dict subclass rather than normalising at each call site: there are
    dozens of those across the canvas, the panels and the exports, and one
    of them forgetting is the whole bug. Every read and write goes through
    the same spelling here, whatever the caller was handed.
    """

    def __setitem__(self, key, value):
        super().__setitem__(canonical_path(key), value)

    def __getitem__(self, key):
        return super().__getitem__(canonical_path(key))

    def __delitem__(self, key):
        super().__delitem__(canonical_path(key))

    def __contains__(self, key):
        return super().__contains__(canonical_path(key))

    def get(self, key, default=None):
        return super().get(canonical_path(key), default)

    def pop(self, key, *default):
        return super().pop(canonical_path(key), *default)

    def setdefault(self, key, default=None):
        return super().setdefault(canonical_path(key), default)


# The one ellipsoid in the application: label distances, the exported
# geodesic_* fields and the orientation headings all measure on it.
GEOD = Geod(ellps="WGS84")

# Transformers to and from WGS84, shared by every ImageData with the same
# CRS. Building one costs about a third of a millisecond, which is nothing
# per image and 26,000 constructions - most of a 4.7 s frozen first
# autosave - across a 13k-image project, where the images overwhelmingly
# share one CRS. Keyed by EPSG; the same pattern as canvas.py's
# _stored_meta_transformers. Built and used on the UI thread.
_wgs84_transformers: dict = {}

# A CRS key -> the length of a turn in its units for a geographic CRS,
# None for a projected one (ImageData._own_x).
_turns: dict = {}


def _transformer_pair(crs_key):
    """(to_wgs84, from_wgs84) for a CRS, built at most once.

    ``crs_key`` is an EPSG code, or the WKT of a CRS that has none -
    pyproj accepts either, and both are hashable, so one cache serves both.
    """
    pair = _wgs84_transformers.get(crs_key)
    if pair is None:
        pair = (Transformer.from_crs(crs_key, 4326, always_xy=True),
                Transformer.from_crs(4326, crs_key, always_xy=True))
        _wgs84_transformers[crs_key] = pair
    return pair


def geodesic_distance(lat1: float, lon1: float,
                      lat2: float, lon2: float) -> float:
    """Distance in metres between two WGS84 points, on the WGS84 ellipsoid.

    Args:
        lat1, lon1: First point (degrees)
        lat2, lon2: Second point (degrees)

    Returns:
        Distance in meters

    This used to be a Haversine on a sphere of mean radius, while the
    orientation maths next door measured true-north headings on the
    ellipsoid - two earth models in one project, and the fields written
    from this one are named geodesic_*. The sphere reads short by 0.12% at
    10 degrees, 0.25% at 40 and 0.36% at 60: half a metre on a 200 m
    vessel at mid-latitude. Small, but it was systematic, it was in the
    stored measurements and the export, and the name said otherwise.
    Geod.inv costs the same as the hand-rolled formula did (0.5 us),
    so there was nothing to weigh against it.
    """
    _azimuth, _back_azimuth, distance = GEOD.inv(lon1, lat1, lon2, lat2)
    return abs(distance)


# How sure the labeller is of a label, for the ML team: which snippets to
# train on, and which matter less to get exactly right. A whole number from
# CONFIDENCE_MIN (lowest) to CONFIDENCE_MAX (highest); CONFIDENCE_UNSET for
# a label nobody has rated - in the model, and in the H5 export.
CONFIDENCE_UNSET = 0
CONFIDENCE_MIN, CONFIDENCE_MAX = 1, 5


def valid_confidence(value) -> int:
    """``value`` if it is a rating (a whole number 1-5), else unset (0).

    Strict on purpose. A 6, a 2.5, "3" or True found in a file is not a
    rating anyone gave, and the ML team would train on whatever this
    returns - so anything that is not plainly a rating reads as unset.
    """
    if type(value) is int and CONFIDENCE_MIN <= value <= CONFIDENCE_MAX:
        return value
    return CONFIDENCE_UNSET


# A label's review, from the Snippet Editor's Review section (format 4.7):
# unreviewed until someone marks it. Rejected labels stay in the project
# and are left out of the HDF5 and sub-image exports.
REVIEW_UNREVIEWED = ""
REVIEW_ACCEPTED = "accepted"
REVIEW_REJECTED = "rejected"
REVIEW_RECHECK = "recheck"
REVIEW_STATES = (REVIEW_UNREVIEWED, REVIEW_ACCEPTED, REVIEW_REJECTED,
                 REVIEW_RECHECK)


def valid_review(value) -> str:
    """``value`` if it is a review status, else unreviewed - strict, like
    valid_confidence: a status nobody gave must not exclude a label."""
    return value if isinstance(value, str) and value in REVIEW_STATES \
        else REVIEW_UNREVIEWED


# -- what a file may put in the model (hunt M9, 2.10.2) ----------------------
#
# A project, a ground truth file, a recovery copy and a project to combine
# all come in through LabelProject.load, and it used to take each field as
# the file had it. A file written by a script rather than by this
# application - a quoted number, a class given as an index, a null where a
# position belongs - loaded, and then failed wherever the value was first
# used: Save and the autosave for good, or every later open of the project
# it had been imported into. Each field is now brought to its declared type
# as it is read, or the file is refused in one sentence that names the
# image, the label and the field.

class ProjectFileError(ValueError):
    """The file cannot be taken in as a project. The message is the one
    sentence the user is shown, after "Failed to open project:"."""


_MISSING = object()         # a field the file does not have at all


def _found(value) -> str:
    """How a refusal says what the file holds."""
    if value is _MISSING:
        return "missing"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and not _finite(value):
        return "NaN" if value != value else (
            "Infinity" if value > 0 else "-Infinity")
    if isinstance(value, (int, float)):
        return f"the number {value!r:.40}"
    if isinstance(value, str):
        return f"the text {value[:40]!r}"
    return "a list" if isinstance(value, list) else "a set of fields"


def _refuse(where: str, field: str, value, wanted: str):
    raise ProjectFileError(
        f"{where}: {field} is {_found(value)}, not {wanted}.")


def _finite(value) -> bool:
    """A float that is neither NaN nor an infinity (their difference from
    themselves is NaN, never zero)."""
    return value - value == 0.0


def _number(value, where: str, field: str):
    """A finite number as the file has it, or the float a text spells
    ("42.5"); anything else is refused - a bool and a container too."""
    if isinstance(value, float):
        if _finite(value):
            return value
    elif isinstance(value, int) and not isinstance(value, bool):
        try:
            float(value)
            return value
        except OverflowError:
            pass
    elif isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if _finite(number):
            return number
    _refuse(where, field, value, "a number")


def _number_or_none(value, where: str, field: str):
    """As _number, for a value that may be unset: None for null and for
    a number that is not finite - how a missing value is written by tools
    that have no null (NaN from a spreadsheet or a data frame)."""
    if value is None:
        return None
    number = value
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            pass
    if isinstance(number, float) and not _finite(number):
        return None
    return _number(value, where, field)


def _whole(value, where: str, field: str) -> int:
    """A whole number: an int, a float without a fraction (300.0) or a
    text that spells one."""
    if isinstance(value, bool):
        _refuse(where, field, value, "a whole number")
    if isinstance(value, int):
        return value
    number = value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                number = float(value)
            except ValueError:
                pass
    if isinstance(number, float) and number.is_integer():
        return int(number)
    _refuse(where, field, value, "a whole number")


def _text(value, where: str, field: str, default=""):
    """Text as it is; a number as its text (a description written as 5 is
    "5"); ``default`` for null and for a number that is not finite."""
    if isinstance(value, str):
        return value
    if value is None:
        return default
    if isinstance(value, float):
        return str(value) if _finite(value) else default
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    _refuse(where, field, value, "text")


def _list(value, where: str, field: str) -> list:
    """A list; an empty one for null."""
    if isinstance(value, list):
        return value
    if value is None:
        return []
    _refuse(where, field, value, "a list")


def _texts(value, where: str, field: str, each: str) -> list:
    """A list of texts, each read as _text reads one; null: none."""
    texts = []
    for item in _list(value, where, field):
        text = _text(item, where, each, None)
        if text is None:
            _refuse(where, each, item, "text")
        texts.append(text)
    return texts


def _fields(value, where: str, field: str) -> dict:
    """One entry of the file - a label, an image, a waypoint: a JSON
    object, nothing else."""
    if isinstance(value, dict):
        return value
    _refuse(where, field, value, "a set of fields")


@dataclass
class PointLabel:
    """A single point label annotation."""

    # Unique identifier (sequential, used internally)
    id: int

    # Class/category name
    class_name: str

    # Pixel coordinates relative to the image (absolute pixel values)
    pixel_x: float  # column (x)
    pixel_y: float  # row (y)

    # Coordinates in WGS84. Both None for a label whose file gave it no
    # ground position - null, NaN, or a latitude off the globe, from a
    # script that knew only pixels (hunt M9, 2.10.2). ImageData.ground_of
    # then answers from the image's georeferencing, and what is saved is
    # a number again, as the format has it.
    lon: Optional[float]
    lat: Optional[float]

    # Unique ID for this specific label (UUID v4) - always unique per label
    unique_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Object ID for linking labels across images (UUID v4)
    # Linked labels share the same object_id
    object_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Physical dimensions in meters (user-supplied or auto-measured).
    # None means the dimension has not been set for this label.
    length_m: Optional[float] = None
    width_m: Optional[float] = None

    # Free text describing this particular labelled object.
    #
    # Deliberately per-label, not per-object: linking labels makes them the
    # same object seen in different images, and what is worth writing down is
    # usually what differs between those views. Nothing copies this across an
    # object group - unlike a size, which the Snippet Editor's Size section
    # does copy across one when the user asks it to.
    description: str = ""

    # The object's orientation, drawn by the user in the orientation editor.
    #
    # orientation_px_rad: unit-circle principal angle of the drawn
    # start->end vector in un-warped source-pixel space, radians in
    # (-pi, pi] (x = +column, y = up the columns; top-right to bottom-left
    # is about -3*pi/4). orientation_deg: the same vector as a TRUE-north
    # heading, degrees clockwise in [0, 360); None for non-geo imagery.
    # Per label even when linked - two views of one object are two
    # measurements, and their disagreement is signal.
    orientation_px_rad: Optional[float] = None
    orientation_deg: Optional[float] = None
    # True when this orientation was NOT drawn by hand but propagated from a
    # linked label: the group's shared true-north heading was re-derived into
    # THIS image's pixel space through its georeferencing. Cleared the moment
    # the user draws over it. Lets consumers (and the editor's colouring)
    # tell measured orientations from inherited ones.
    orientation_derived: bool = False

    # The labeller's confidence in this label, 1 (lowest) to 5 (highest), or
    # CONFIDENCE_UNSET (0) until someone rates it - set in the Snippet
    # Editor. Per label, like the orientation: each view of a linked object
    # is rated on its own snippet. See valid_confidence.
    confidence: int = CONFIDENCE_UNSET

    # The review status (see valid_review): "" until someone checks it in
    # the Snippet Editor. A rejected label is kept, drawn dimmed, and left
    # out of the HDF5 and sub-image exports.
    review: str = REVIEW_UNREVIEWED

    # Who did what (format 4.8, app/identity.py): {field: {"by", "at"}} for
    # who created the label and who last set each of its values. Empty for
    # labels made before user names, or with none set.
    attribution: dict = field(default_factory=dict)

    # Named binary masks painted on this label's snippet in the mask editor.
    # Each entry is a dict {name, x0, y0, width, height, rle}. As of format
    # 4.0 the window is the FULL source image (x0=y0=0, width/height = the
    # image's), so the rle is co-registered with the imagery; the rle is a
    # row-major run-length encoding of the binary layer (see app/masks.py
    # for the exact encoding). Format 3.9 wrote the paint-time snippet crop
    # instead - readers honor whatever window an entry records, and
    # from_dict migrates windowed entries when it knows the image size.
    # Masks are independent layers - several may overlap on one snippet -
    # and per label, like every other per-view annotation.
    masks: list = field(default_factory=list)

    # Human-readable name for the linked-object group - the readable
    # companion to object_id's UUID. The exact opposite contract to
    # description: this MUST always be identical across every label sharing
    # an object_id. Only LabelProject.set_group_id may change it (it applies
    # the change to the whole group), and link/unlink keep it consistent.
    group_id: str = ""

    def to_dict(self, image_width: int = 0, image_height: int = 0) -> dict:
        """Convert to dictionary for serialization.

        Args:
            image_width: Original image width for percentage calculation
            image_height: Original image height for percentage calculation
        """
        # Calculate percentage coordinates if dimensions are provided
        if image_width > 0 and image_height > 0:
            pct_x = self.pixel_x / image_width
            pct_y = self.pixel_y / image_height
        else:
            # Fallback to absolute if dimensions unknown
            pct_x = self.pixel_x
            pct_y = self.pixel_y

        d = {
            "id": self.id,
            "unique_id": self.unique_id,
            "class_name": self.class_name,
            "pixel_x": pct_x,
            "pixel_y": pct_y,
            # Without a ground position: 0.0, as the format writes it for
            # imagery that has none (ImageData.to_dict puts the pixel's
            # own position here when the image can say where that is).
            "lon": 0.0 if self.lon is None else self.lon,
            "lat": 0.0 if self.lat is None else self.lat,
            "object_id": self.object_id
        }
        if self.length_m is not None:
            d["length_m"] = self.length_m
        if self.width_m is not None:
            d["width_m"] = self.width_m
        # Written only when set, so projects without descriptions are
        # unchanged and older readers see exactly what they saw before.
        if self.description:
            d["description"] = self.description
        if self.group_id:
            d["group_id"] = self.group_id
        if self.orientation_px_rad is not None:
            d["orientation_px_rad"] = self.orientation_px_rad
        if self.orientation_deg is not None:
            d["orientation_deg"] = self.orientation_deg
        if self.orientation_derived:
            d["orientation_derived"] = True
        # Written only when rated (format 4.5), like the description, so a
        # project that never rates anything serialises exactly as before.
        if self.confidence != CONFIDENCE_UNSET:
            d["confidence"] = self.confidence
        # Likewise the review (format 4.7).
        if self.review != REVIEW_UNREVIEWED:
            d["review"] = self.review
        if self.attribution:
            d["attribution"] = {k: dict(v) for k, v in
                                sorted(self.attribution.items())}
        if self.masks:
            d["masks"] = self.masks
        return d

    @classmethod
    def from_dict(cls, data: dict, image_width: int = 0, image_height: int = 0,
                  version: str = "2.1", on: str = "") -> "PointLabel":
        """Create from dictionary.

        Args:
            data: Dictionary with label data
            image_width: Original image width for converting percentages back to pixels
            image_height: Original image height for converting percentages back to pixels
            version: Project version for interpreting pixel coordinates
            on: The image's name, for the sentence a refusal is worded in

        Every field comes out as its declared type, or ProjectFileError
        is raised (hunt M9, 2.10.2). A label written as this application
        writes one passes the single test below; any other goes through
        _checked, field by field.
        """
        get = data.get
        label_id, class_name = get("id"), get("class_name")
        pixel_x = get("pixel_x", get("x", 0))
        pixel_y = get("pixel_y", get("y", 0))
        lon, lat = get("lon"), get("lat")
        length_m, width_m = get("length_m"), get("width_m")
        px_rad, deg = get("orientation_px_rad"), get("orientation_deg")
        description, group_id = get("description", ""), get("group_id", "")
        unique_id, object_id = get("unique_id"), get("object_id")
        # (x - x == 0.0: a float that is finite, without a call.)
        if not (type(label_id) is int and type(class_name) is str
                and type(pixel_x) is float and type(pixel_y) is float
                and type(lon) is float and lon - lon == 0.0
                and type(lat) is float and -90.0 <= lat <= 90.0
                and type(description) is str and type(group_id) is str
                and type(unique_id) is str and unique_id
                and type(object_id) is str and object_id
                and (length_m is None or type(length_m) is float
                     and length_m - length_m == 0.0)
                and (width_m is None or type(width_m) is float
                     and width_m - width_m == 0.0)
                and (px_rad is None or type(px_rad) is float
                     and px_rad - px_rad == 0.0)
                and (deg is None or type(deg) is float
                     and deg - deg == 0.0)):
            (label_id, class_name, pixel_x, pixel_y, lon, lat, length_m,
             width_m, px_rad, deg, description, group_id, unique_id,
             object_id) = cls._checked(data, on)

        # Version 2.1+ stores percentages, convert back to absolute pixels
        # (older versions store absolute pixel coordinates).
        if version >= "2.1" and image_width > 0 and image_height > 0:
            pixel_x = pixel_x * image_width
            pixel_y = pixel_y * image_height
        if not (pixel_x - pixel_x == 0 and pixel_y - pixel_y == 0):
            # NaN, an infinity, or a fraction too large to be a pixel.
            bad = "pixel_x" if pixel_x - pixel_x != 0 else "pixel_y"
            _refuse(cls._where(data, on), bad, get(bad, get(bad[-1])),
                    "a place in the image")

        masks = get("masks")
        if masks:
            masks = cls._normalized_masks(
                _list(masks, cls._where(data, on), "masks"),
                image_width, image_height, cls._where(data, on))
        elif masks is None or isinstance(masks, list):
            masks = []
        else:
            _refuse(cls._where(data, on), "masks", masks, "a list")

        return cls(
            id=label_id,
            class_name=class_name,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            lon=lon,
            lat=lat,
            unique_id=unique_id,
            object_id=object_id,
            length_m=length_m,
            width_m=width_m,
            description=description,
            group_id=group_id,
            orientation_px_rad=px_rad,
            orientation_deg=deg,
            orientation_derived=bool(get("orientation_derived", False)),
            confidence=valid_confidence(get("confidence")),
            review=valid_review(get("review")),
            attribution=valid_attribution(get("attribution")),
            masks=masks
        )

    @staticmethod
    def _where(data: dict, on: str) -> str:
        """How a refusal names a label: by its id when that is one, and
        by its image."""
        label_id = data.get("id")
        return ((f"Label {label_id}" if type(label_id) is int else "A label")
                + (f" on image {on}" if on else ""))

    @classmethod
    def _checked(cls, data: dict, on: str) -> tuple:
        """A label's fields, each brought to its declared type - for a
        label not written the way this application writes one.

        A number may be spelled as text. A number in a free-text field
        (description, group id) is its text. lat / lon that are null, not
        finite or off the globe are no ground position: both None. An
        identifier the file does not have is made up, as it always was.
        Refused, naming the label and the field: an id that is not a
        whole number, a class that is not text (a class index is not a
        class), a pixel position that is not a finite number, and a bool
        or a container anywhere a number or text belongs.
        """
        get = data.get
        where = cls._where(data, on)
        label_id = _whole(get("id", _MISSING), where, "id")
        class_name = get("class_name", _MISSING)
        if not isinstance(class_name, str):
            _refuse(where, "class_name", class_name, "text")
        pixel_x = _number(get("pixel_x", get("x", 0)), where, "pixel_x")
        pixel_y = _number(get("pixel_y", get("y", 0)), where, "pixel_y")
        lon = _number_or_none(get("lon"), where, "lon")
        lat = _number_or_none(get("lat"), where, "lat")
        if lon is None or lat is None or not -90.0 <= lat <= 90.0:
            lon = lat = None
        return (
            label_id, class_name, pixel_x, pixel_y, lon, lat,
            _number_or_none(get("length_m"), where, "length_m"),
            _number_or_none(get("width_m"), where, "width_m"),
            _number_or_none(get("orientation_px_rad"), where,
                            "orientation_px_rad"),
            _number_or_none(get("orientation_deg"), where,
                            "orientation_deg"),
            _text(get("description"), where, "description"),
            _text(get("group_id"), where, "group_id"),
            # Generate UUIDs if not present (backwards compatibility)
            _text(get("unique_id"), where, "unique_id")
            or str(uuid.uuid4()),
            _text(get("object_id"), where, "object_id")
            or str(uuid.uuid4()))

    @staticmethod
    def _normalized_masks(entries, image_width: int, image_height: int,
                          where: str = "A label") -> list:
        """Stored mask entries upgraded to the current on-disk form.

        Two migrations happen here, so any load-and-save modernizes the
        file: the pre-release integer-array rle becomes the compact string
        (an array cost one pretty-printed line per run), and 3.9's
        snippet-window anchoring becomes 4.0's full-image anchoring - the
        runs are recomputed arithmetically, never through an image-sized
        array. Without the image dimensions (or on a corrupt rle) the entry
        is kept as stored; readers honor whatever window it records.

        What an entry holds is of the right type, or the file is refused
        (hunt M9, 2.10.2): the window four whole numbers, the name text,
        the rle text or a list of whole numbers. What it SAYS - runs that
        do not add up - is still the readers' to fail on.
        """
        from app.masks import entry_to_full_image
        masks = []
        for m in entries:
            m = dict(_fields(m, where, "a mask"))
            for key in ("x0", "y0", "width", "height"):
                if key in m and type(m[key]) is not int:
                    m[key] = _whole(m[key], where, f"a mask's {key}")
            if "name" in m and type(m["name"]) is not str:
                m["name"] = _text(m["name"], where, "a mask's name")
            rle = m.get("rle")
            if isinstance(rle, list):
                m["rle"] = ",".join(
                    str(r if type(r) is int
                        else _whole(r, where, "a mask's rle")) for r in rle)
            elif rle is not None and not isinstance(rle, str):
                _refuse(where, "a mask's rle", rle, "text")
            if image_width > 0 and image_height > 0:
                try:
                    m = entry_to_full_image(m, image_width, image_height)
                except (KeyError, ValueError, TypeError):
                    pass    # keep the entry as stored; fail loudly on use
            masks.append(m)
        return masks


@dataclass
class Waypoint:
    """A named geographic bookmark, independent of any image.

    Waypoints record a place worth returning to (a site to revisit, a
    reference point, somewhere to check later). Unlike labels they belong to
    the project rather than to an image, carry no class, and are never
    exported as training data - they exist purely for navigation.
    """

    # Sequential identifier, unique within the project.
    id: int

    # Short user-facing name; auto-generated as "WP n" and freely renamed.
    name: str

    # Position in WGS84 degrees.
    lat: float
    lon: float

    def to_dict(self) -> dict:
        """Convert to a dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Waypoint":
        """Create from a serialized dictionary.

        Checked as a label's fields are (hunt M9, 2.10.2). A waypoint IS
        its position, so one without a finite latitude and longitude on
        the globe is refused rather than kept somewhere it never was.
        """
        get = _fields(data, "The project", "a waypoint").get
        name = get("name", "")
        where = f"Waypoint {name!r:.40}" if isinstance(name, str) and name \
            else "A waypoint"
        lat = float(_number(get("lat", 0.0), where, "lat"))
        if not -90.0 <= lat <= 90.0:
            _refuse(where, "lat", get("lat"), "a latitude")
        return cls(
            id=_whole(get("id", 0), where, "id"),
            name=_text(name, where, "name"),
            lat=lat,
            lon=float(_number(get("lon", 0.0), where, "lon")),
        )


@dataclass
class ImageData:
    """Data for a single image including its labels."""

    # Full file path to the image
    path: str

    # Filename without extension
    name: str

    # Group path (e.g., "folder/subfolder")
    group: str

    # Labels on this image
    labels: list[PointLabel] = field(default_factory=list)

    # Original image dimensions (as read from disk)
    original_width: int = 0
    original_height: int = 0

    # Reader info: {extension: reader_name} e.g., {"h5": "custom_hdf5"} or
    # {"tif": "default"}
    reader: dict[str, str] = field(default_factory=dict)

    # Affine transform coefficients [a, b, c, d, e, f] mapping pixel -> CRS coordinates
    # X = a*col + b*row + c, Y = d*col + e*row + f
    affine_coeffs: Optional[list[float]] = None

    # CRS EPSG code for the affine transform (e.g., 3857 for Web Mercator)
    crs_epsg: Optional[int] = None

    # WKT of the CRS, written ONLY when it has no EPSG code - a local grid,
    # an ESRI-defined projection, a custom datum. Without it those images
    # keep an affine with no CRS at all: no lat/lon, no corners or geodesic
    # fields in the export, and the zero-I/O load path skips them, so every
    # project open re-reads their headers. Empty for the ordinary case.
    crs_wkt: Optional[str] = None

    # This image holds confusers but no true positives, and the user wants the
    # model to see them: the H5 export can opt in to sliding the whole image
    # into gt=False hard negatives even under a labels-only scope.
    hard_negative_source: bool = False

    # Free-text location tag, e.g. "New York Area". Stored per image so it
    # survives regrouping, but normally applied to a whole group at once
    # (right-click a group > Set Location...). Rides into the H5 export as
    # the per-sample locations dataset. Empty means untagged.
    location: str = ""

    def get_affine(self) -> Optional[Affine]:
        """Get the Affine transform object, or None if not set."""
        if self.affine_coeffs is None or len(self.affine_coeffs) != 6:
            return None
        return Affine(*self.affine_coeffs)

    def set_affine(self, affine: Affine, crs: CRS):
        """Set the affine transform and CRS.

        Args:
            affine: Affine transform (pixel to projected coordinates)
            crs: Coordinate reference system
        """
        self.affine_coeffs = [affine.a, affine.b, affine.c,
                              affine.d, affine.e, affine.f]
        # to_epsg() returns None for any CRS pyproj cannot match to the
        # registry with confidence. Keep the WKT for those rather than
        # storing an affine whose coordinates mean nothing.
        self.crs_epsg = crs.to_epsg()
        self.crs_wkt = None if self.crs_epsg is not None else crs.to_wkt()
        # Invalidate cached transformers so they are rebuilt for the new CRS
        self._to_wgs84_transformer = None
        self._from_wgs84_transformer = None
        self._cached_transformer_epsg = None

    def get_crs(self) -> Optional[CRS]:
        """Get the CRS object, or None if not set."""
        if self.crs_epsg is not None:
            return CRS.from_epsg(self.crs_epsg)
        if self.crs_wkt:
            try:
                return CRS.from_wkt(self.crs_wkt)
            except Exception:      # unparseable WKT: no worse than none
                return None
        return None

    def crs_key(self):
        """What names this image's CRS: its EPSG code, else its WKT."""
        if self.crs_epsg is not None:
            return self.crs_epsg
        return self.crs_wkt or None

    def _ensure_transformers(self) -> bool:
        """Lazily build and cache pyproj transformers for this image's CRS.

        Returns True if transformers are available, False if no CRS is set.
        Cached transformers are reused across calls and invalidated when the
        image's CRS changes (e.g. via :meth:`set_affine`).
        """
        key = self.crs_key()
        if key is None:
            return False
        # Use private attrs lazily; getattr() avoids needing dataclass fields
        # which would otherwise affect equality/serialization.
        cached_key = getattr(self, "_cached_transformer_epsg", None)
        if (cached_key != key
                or getattr(self, "_to_wgs84_transformer", None) is None
                or getattr(self, "_from_wgs84_transformer", None) is None):
            # Shared per CRS rather than built per image - see
            # _wgs84_transformers.
            try:
                (self._to_wgs84_transformer,
                 self._from_wgs84_transformer) = _transformer_pair(key)
            except Exception:      # a CRS pyproj cannot use at all
                self._cached_transformer_epsg = None
                return False
            self._cached_transformer_epsg = key
        return True

    def pixel_to_latlon(self, pixel_x: float, pixel_y: float) -> Optional[tuple[float, float]]:
        """Convert pixel coordinates to WGS84 lat/lon.

        Args:
            pixel_x: Pixel X coordinate (column)
            pixel_y: Pixel Y coordinate (row)

        Returns:
            Tuple of (lat, lon) in WGS84, or None if transform not available
        """
        affine = self.get_affine()
        if affine is None or not self._ensure_transformers():
            return None

        # Apply affine transform: pixel -> projected coordinates
        x_proj, y_proj = affine * (pixel_x, pixel_y)

        # Transform from image CRS to WGS84 (always_xy: lon, lat order)
        lon, lat = self._to_wgs84_transformer.transform(x_proj, y_proj)
        if not -180.0 <= lon <= 180.0 and math.isfinite(lon):
            # A geographic file written past 180 degrees says 180.01: the
            # same meridian within -180..180, as a click on the map gives
            # (TiledLayer.pixel_to_latlon). Move label, a label without
            # lat / lon and the KML said 180.01 (retest whole R1, 2.10.3).
            lon = (lon + 180.0) % 360.0 - 180.0
        return (lat, lon)

    def latlon_to_pixel(self, lat: float, lon: float) -> Optional[tuple[float, float]]:
        """Convert WGS84 lat/lon to pixel coordinates.

        Args:
            lat: Latitude in degrees (WGS84)
            lon: Longitude in degrees (WGS84)

        Returns:
            Tuple of (pixel_x, pixel_y), or None if transform not available
        """
        affine = self.get_affine()
        if affine is None or not self._ensure_transformers():
            return None

        # Transform from WGS84 to image CRS (always_xy: lon/lat -> x/y)
        x_proj, y_proj = self._from_wgs84_transformer.transform(lon, lat)
        x_proj = self._own_x(x_proj, affine)

        # Apply inverse affine: projected -> pixel coordinates
        pixel_x, pixel_y = ~affine * (x_proj, y_proj)
        return (pixel_x, pixel_y)

    def _own_x(self, x: float, affine: Affine) -> float:
        """``x`` where a geographic file written past 180 degrees has it.

        pixel_to_latlon gives a longitude within -180..180, and a click on
        the map stores one; such a file's own run on past 180 (179.99 to
        180.01), a whole turn away, so the way back brings the answer to
        the turn nearest the file's middle (tile_reader.own_x). Every
        other file - projected, or geographic within -180..180 - keeps
        the transformer's answer (retest whole R1, 2.10.3).
        """
        turn = _turns.get(self.crs_key(), False)
        if turn is False:
            crs = self.get_crs()
            turn = (2.0 * math.pi / crs.units_factor[1]
                    if crs is not None and crs.is_geographic else None)
            _turns[self.crs_key()] = turn
        if turn is None:
            return x
        w = self.original_width or 0
        h = self.original_height or 0
        xs = [(affine * (c, r))[0] for c, r in ((0, 0), (w, 0), (0, h), (w, h))]
        if -turn / 2.0 <= min(xs) and max(xs) <= turn / 2.0:
            return x
        middle = (affine * (w / 2.0, h / 2.0))[0]
        return x + turn * round((middle - x) / turn)

    def ground_of(self, label: PointLabel) -> Optional[tuple[float, float]]:
        """(lat, lon) of a label on this image, or None.

        Its own when it has them, as every label placed here does. A
        label that came from a file without a ground position (lat / lon
        None: hunt M9, 2.10.2) is where its pixel falls by this image's
        georeferencing - what a click on that pixel would have recorded;
        None when the image cannot say (no georeferencing, or a pixel
        that is nowhere on the ground). Whoever needs a label's place on
        the ground asks here rather than reading lat / lon.
        """
        if label.lat is not None and label.lon is not None:
            return label.lat, label.lon
        place = self.pixel_to_latlon(label.pixel_x, label.pixel_y)
        if place is None or not (math.isfinite(place[0])
                                 and math.isfinite(place[1])):
            return None
        return place

    def get_corner_coords(self) -> Optional[dict[str, tuple[float, float]]]:
        """Get WGS84 lat/lon coordinates for the 4 image corners.

        Returns:
            Dict with keys 'top_left', 'top_right', 'bottom_right', 'bottom_left',
            each containing (lat, lon), or None if transform not available
        """
        if self.original_width <= 0 or self.original_height <= 0:
            return None

        w, h = self.original_width, self.original_height
        corners = {
            'top_left': self.pixel_to_latlon(0, 0),
            'top_right': self.pixel_to_latlon(w, 0),
            'bottom_right': self.pixel_to_latlon(w, h),
            'bottom_left': self.pixel_to_latlon(0, h)
        }

        # Return None if any corner failed
        if any(v is None for v in corners.values()):
            return None
        return corners

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        # Pre-compute the WGS84 coordinate of the left image edge at every
        # label's row in a single vectorised pyproj call, instead of one
        # transform per label. This is the dominant cost when serialising
        # images with many labels.
        left_edge_by_label: dict[int, tuple[float, float]] = {}
        if (self.affine_coeffs is not None and self.crs_key() is not None
                and self.labels and self._ensure_transformers()):
            affine = self.get_affine()
            # Project pixel (0, pixel_y) to native CRS via affine, then
            # batch-transform all native points to WGS84 in one call.
            xs_proj: list[float] = []
            ys_proj: list[float] = []
            for label in self.labels:
                x_proj, y_proj = affine * (0.0, label.pixel_y)
                xs_proj.append(x_proj)
                ys_proj.append(y_proj)
            lon_arr, lat_arr = self._to_wgs84_transformer.transform(
                xs_proj, ys_proj
            )
            for idx in range(len(self.labels)):
                left_edge_by_label[idx] = (lat_arr[idx], lon_arr[idx])

        # Build label dicts with distance from left edge
        label_dicts = []
        for idx, label in enumerate(self.labels):
            label_dict = label.to_dict(self.original_width, self.original_height)

            lat, lon = label.lat, label.lon
            if lat is None or lon is None:
                # No ground position of its own (see ground_of): written
                # as where its pixel is, so the file holds numbers, as
                # the format says. When the image cannot say either, the
                # 0.0 already in label_dict stands and nothing is
                # measured from it - geodesic_distance raised here, at
                # every save and autosave.
                ground = self.ground_of(label)
                if ground is None:
                    label_dicts.append(label_dict)
                    continue
                lat, lon = ground
                label_dict["lat"], label_dict["lon"] = lat, lon

            # Calculate distance from left edge of image to label position
            left_edge = left_edge_by_label.get(idx)
            if left_edge is not None:
                distance_m = geodesic_distance(
                    left_edge[0], left_edge[1],  # left edge lat, lon
                    lat, lon                     # label lat, lon
                )
                label_dict["geodesic_distance"] = round(distance_m, 3)

            label_dicts.append(label_dict)

        d = {
            "path": self.path,
            "name": self.name,
            "group": self.group,
            "labels": label_dicts,
            "original_width": self.original_width,
            "original_height": self.original_height}
        # Always include reader info - use "default" for standard GeoTIFFs
        ext = Path(self.path).suffix.lstrip('.').lower() or "tif"
        if self.reader:
            d["reader"] = self.reader
        else:
            d["reader"] = {ext: "default"}

        # Include transform if available
        if self.affine_coeffs is not None:
            d["affine_coeffs"] = self.affine_coeffs
        if self.crs_epsg is not None:
            d["crs_epsg"] = self.crs_epsg
        elif self.crs_wkt:
            d["crs_wkt"] = self.crs_wkt

        # Written only when set, so projects without the flag are unchanged
        # and older readers see exactly what they saw before.
        if self.hard_negative_source:
            d["hard_negative_source"] = True
        if self.location:
            d["location"] = self.location

        # Corner coordinates and geodesic extents for ground truth export.
        d.update(self._derived_geometry())

        return d

    def _derived_geometry(self) -> dict:
        """The corners_wgs84 / geodesic extent block, computed at most once.

        These are convenience fields - the ICD marks them derived, never
        read back - and they depend only on the affine, the CRS and the
        image size, none of which change while a project is open. They were
        recomputed from scratch on every save and every 60-second autosave:
        four pyproj transforms per image, 52,000 of them on a 13k-image
        project, on the UI thread.

        Returns a fresh copy each call, because the snapshot is handed to a
        background writer while the user carries on editing.
        """
        signature = (tuple(self.affine_coeffs) if self.affine_coeffs else None,
                     self.crs_key(), self.original_width,
                     self.original_height)
        cached = getattr(self, "_derived_cache", None)
        if cached is None or cached[0] != signature:
            block = {}
            corners = self.get_corner_coords()
            if corners is not None:
                block["corners_wgs84"] = {
                    name: {"lat": lat, "lon": lon}
                    for name, (lat, lon) in corners.items()}
                tl = corners["top_left"]
                tr = corners["top_right"]
                bl = corners["bottom_left"]
                block["geodesic_width_m"] = round(
                    geodesic_distance(tl[0], tl[1], tr[0], tr[1]), 3)
                block["geodesic_height_m"] = round(
                    geodesic_distance(tl[0], tl[1], bl[0], bl[1]), 3)
            self._derived_cache = (signature, block)
            cached = self._derived_cache

        block = dict(cached[1])
        if "corners_wgs84" in block:
            block["corners_wgs84"] = {name: dict(value) for name, value
                                      in block["corners_wgs84"].items()}
        return block

    @classmethod
    def from_dict(cls, data: dict, version: str = "2.1") -> "ImageData":
        """Create from dictionary.

        The image's own fields are brought to their declared types as a
        label's are, or the file is refused naming the image and the
        field (hunt M9, 2.10.2): the path text, the name text (a number
        is its text), the size two whole numbers, the transform six
        finite numbers or none at all, the EPSG code a whole number.
        """
        get = _fields(data, "The project", "an image").get
        path, name = get("path", _MISSING), get("name", _MISSING)
        on = (name if isinstance(name, str) and name
              else os.path.basename(path) if isinstance(path, str) else "")
        where = f"Image {on}" if on else "An image"
        if not isinstance(path, str):
            _refuse(where, "path", path, "text")
        if name is _MISSING or name is None:
            _refuse(where, "name", name, "text")
        name = _text(name, where, "name")

        width, height = get("original_width", 0), get("original_height", 0)
        if type(width) is not int:
            width = 0 if width is None else _whole(
                width, where, "original_width")
        if type(height) is not int:
            height = 0 if height is None else _whole(
                height, where, "original_height")

        # Handle reader field - can be dict or legacy reader_ext string
        reader = get("reader")
        if reader is None:
            reader = {}
        elif not isinstance(reader, dict):
            _refuse(where, "reader", reader, "a set of fields")
        elif not all(type(value) is str for value in reader.values()):
            reader = {key: _text(value, where, f"reader {key}")
                      for key, value in reader.items()}
        if not reader and get("reader_ext"):
            # Convert legacy reader_ext to new format
            reader = {_text(get("reader_ext"), where, "reader_ext"): "custom"}

        affine = get("affine_coeffs")
        if affine is not None:
            if not (isinstance(affine, (list, tuple)) and len(affine) == 6):
                _refuse(where, "affine_coeffs", affine, "six numbers")
            if not all(type(c) is float and c - c == 0.0 for c in affine):
                affine = [_number(c, where, "a coefficient of affine_coeffs")
                          for c in affine]
        crs_epsg = get("crs_epsg")
        if crs_epsg is not None and type(crs_epsg) is not int:
            crs_epsg = _whole(crs_epsg, where, "crs_epsg")

        labels = []
        for index, entry in enumerate(
                _list(get("labels"), where, "labels"), start=1):
            if type(entry) is not dict:
                _fields(entry, where, f"label number {index}")
            labels.append(PointLabel.from_dict(entry, width, height, version,
                                               on))
        return cls(
            path=path,
            name=name,
            group=_text(get("group"), where, "group"),
            labels=labels,
            original_width=width,
            original_height=height,
            reader=reader,
            affine_coeffs=affine,
            crs_epsg=crs_epsg,
            crs_wkt=_text(get("crs_wkt"), where, "crs_wkt", None),
            hard_negative_source=bool(get("hard_negative_source", False)),
            location=_text(get("location"), where, "location")
        )

    # How many labels may be taken out one at a time before the places
    # are retaken: the search below a remembered place grows with it.
    _RETAKE_AFTER = 64

    def index_of(self, label: PointLabel) -> int:
        """Where ``label`` sits in ``labels``; ``len(labels)`` when it is
        not there.

        The places are taken in one walk and remembered, and a remembered
        place is checked by identity before it is trusted, so a list
        rebuilt elsewhere costs one walk more, never a wrong answer. A
        label taken out through ``take_out`` shifts those after it one
        place down, so a label is looked for that many places below its
        remembered one first. Finding every label by its own walk made a
        history step on a scene of 10,000 labels 2.5 s of scanning, and
        removing half of them one by one another second (audit 2026-11-05
        P5, 2.10.1).
        """
        labels = self.labels
        at = getattr(self, "_label_at", None)
        if at is not None:
            place = at.get(id(label))
            if place is not None:
                lowest = max(place - self._taken_out, 0)
                for i in range(min(place, len(labels) - 1), lowest - 1, -1):
                    if labels[i] is label:
                        return i
        self._label_at = at = {id(lab): i for i, lab in enumerate(labels)}
        self._taken_out = 0
        return at.get(id(label), len(labels))

    def take_out(self, label: PointLabel) -> bool:
        """Remove ``label`` from ``labels``; False when it is not there."""
        i = self.index_of(label)
        if i == len(self.labels):
            return False
        del self.labels[i]
        self._taken_out += 1
        if self._taken_out > self._RETAKE_AFTER:
            self._label_at = None
        return True


@dataclass
class LabelProject:
    """Container for all images, labels, and classes in a project."""

    # User-defined class names
    classes: list[str] = field(default_factory=list)

    # Preset description strings for the active-description picker: like the
    # class list, but for PointLabel.description. Selecting one makes every
    # newly placed label carry it (e.g. labelling a whole "spring" pass
    # without retyping); a label's description itself stays free text, and
    # editing this list never touches existing labels - the presets are only
    # a faster way to fill the field.
    descriptions: list[str] = field(default_factory=list)

    # Preset mask names for the mask editor's picker. Mask names are what
    # the exported channels are keyed by, and typing one per snippet is
    # how a survey ends up with "hull", "Hull" and "hul" as three
    # different masks - discovered at export, when it is expensive. A
    # typed name still works and joins this list; editing the list never
    # renames a mask already painted.
    mask_names: list[str] = field(default_factory=list)

    # Images with their labels, keyed by canonical_path so the same file
    # reached two ways is one entry - see ImagePaths.
    images: dict[str, ImageData] = field(default_factory=ImagePaths)

    # Named geographic bookmarks, in the order they were added
    waypoints: list[Waypoint] = field(default_factory=list)

    # Display Settings per project group path (format 4.6): only groups
    # that set their own; sub-groups inherit (display_settings.resolve).
    display_settings: dict = field(default_factory=dict)

    # Which set each group's images are for - "train", "validate" or
    # "test" - by project group path (format 5.4): only groups that say
    # something of their own; sub-groups inherit (group_splits.resolve).
    # For the software that trains on the project's labels.
    group_splits: dict = field(default_factory=dict)

    # Model Review's memory as projects of formats 5.0 to 5.2 kept it
    # (app/model_review/ledger.py): one Verdict per chip of the model
    # team's mistakes that a person looked at. The window moves each
    # entry into the review file its chip is in as that file is opened
    # (2.9.4), and the entry goes from here once the file holds it. Until
    # then it is written back at every save (3.0.0, Ryan: "Keep them
    # until moved"): from 2.9.4 to 2.11.7 a project saved before its
    # review file was opened lost them, unsaid.
    model_review: list = field(default_factory=list)

    # Auto-increment ID counter for labels
    _next_id: int = 1

    # Auto-increment ID counter for waypoints (independent of labels)
    _next_waypoint_id: int = 1

    # Index mapping object_id -> set of label_ids for O(1) linked label lookup
    _object_id_index: dict[str, set[int]] = field(default_factory=dict)

    # Index mapping label_id -> (image_path, label) for O(1) label lookup
    _label_id_index: dict[int, tuple[str, PointLabel]] = field(default_factory=dict)

    def _index_object_id(self, label: PointLabel):
        """Add a label to the object_id index only."""
        if label.object_id not in self._object_id_index:
            self._object_id_index[label.object_id] = set()
        self._object_id_index[label.object_id].add(label.id)

    def _unindex_object_id(self, label: PointLabel):
        """Remove a label from the object_id index only."""
        if label.object_id in self._object_id_index:
            self._object_id_index[label.object_id].discard(label.id)
            if not self._object_id_index[label.object_id]:
                del self._object_id_index[label.object_id]

    def _index_label(self, label: PointLabel, image_path: str):
        """Add a label to all indexes."""
        self._index_object_id(label)
        self._label_id_index[label.id] = (image_path, label)

    def _unindex_label(self, label: PointLabel):
        """Remove a label from all indexes."""
        self._unindex_object_id(label)
        if label.id in self._label_id_index:
            del self._label_id_index[label.id]

    def _rebuild_index(self):
        """Rebuild all indexes from scratch (used after loading)."""
        self._object_id_index.clear()
        self._label_id_index.clear()
        for image_path, image in self.images.items():
            for label in image.labels:
                self._index_label(label, image_path)

    def add_class(self, class_name: str) -> bool:
        """Add a new class. Returns True if added, False if already exists."""
        if class_name and class_name not in self.classes:
            self.classes.append(class_name)
            return True
        return False

    def remove_class(self, class_name: str):
        """Remove a class and all labels with that class."""
        if class_name in self.classes:
            self.classes.remove(class_name)
            # Remove labels with this class from all images
            for image in self.images.values():
                # Unindex labels being removed
                for label in image.labels:
                    if label.class_name == class_name:
                        self._unindex_label(label)
                image.labels = [
                    l for l in image.labels if l.class_name != class_name]

    def rename_class(self, old: str, new: str) -> int:
        """Give the class ``old`` the name ``new`` everywhere it is said:
        the class list, every label of the class on every image, and
        Model Review's memory of what a chip became (what the model
        called it is the model's own word and stays). When ``new`` is a
        class already the two merge under it: ``old`` leaves the list and
        ``new`` keeps its place, and so its colour. Returns how many
        labels changed; nothing changes, and 0, for a class not in the
        list, an empty name or the same name (2.9.2)."""
        if old not in self.classes or not new or new == old:
            return 0
        if new in self.classes:
            self.classes.remove(old)
        else:
            self.classes[self.classes.index(old)] = new
        count = 0
        for image in self.images.values():
            for label in image.labels:
                if label.class_name == old:
                    label.class_name = new
                    count += 1
        for verdict in self.model_review:
            if verdict.became == old:
                verdict.became = new
        return count

    def add_image(self, path: str, name: str, group: str = "",
                  original_width: int = 0, original_height: int = 0,
                  reader: dict[str, str] | None = None,
                  affine: 'Affine | None' = None,
                  crs: 'CRS | None' = None) -> ImageData:
        """Add an image to the project (or return existing one).

        Args:
            path: Full file path to the image
            name: Filename without extension
            group: Group path (e.g., "folder/subfolder")
            original_width: Original image width in pixels
            original_height: Original image height in pixels
            reader: Reader info dict {extension: reader_name}, None for default GeoTIFF
            affine: Optional Affine transform (pixel -> projected coords)
            crs: Optional CRS for the affine transform
        """
        path = canonical_path(path)
        if path not in self.images:
            self.images[path] = ImageData(
                path=path, name=name, group=group,
                original_width=original_width, original_height=original_height,
                reader=reader or {}
            )
        img = self.images[path]
        # Update transform if provided and not already set
        if affine is not None and crs is not None and img.affine_coeffs is None:
            img.set_affine(affine, crs)
        return img

    def update_image_group(self, path: str, group: str):
        """Update the group for an image."""
        if path in self.images:
            self.images[path].group = group

    def relocate_image(self, old_path: str, new_path: str) -> bool:
        """Move an image entry to a new path, labels and flags riding along.

        The images dict is keyed by path, so a relocation re-keys the entry;
        everything about the image - labels, description texts, the
        hard-negative flag - lives inside the ImageData and moves with it.
        Refuses (returns False) when the entry is unknown or the new path is
        already taken by another image, rather than merging two label sets.
        """
        if old_path not in self.images or new_path in self.images:
            return False
        image = self.images.pop(old_path)
        image.path = new_path
        self.images[new_path] = image
        # The label index is keyed by path, so re-point every label on this
        # image. Left stale, get_label_by_id returns nothing for them -
        # link, measure and describe silently do nothing, and remove_label
        # unindexes a label it can no longer reach, so the "deleted" label
        # survives in image.labels and is written on the next save.
        for label in image.labels:
            self._label_id_index[label.id] = (new_path, label)
        return True

    def set_hard_negative_source(self, path: str, flagged: bool):
        """Mark or unmark an image as a hard-negative source."""
        if path in self.images:
            self.images[path].hard_negative_source = bool(flagged)

    def add_label(
        self,
        class_name: str,
        pixel_x: float,
        pixel_y: float,
        lon: float,
        lat: float,
        image_name: str,
        image_group: str = "",
        image_path: str = "",
        description: str = ""
    ) -> PointLabel:
        """Add a new point label to an image.

        ``description`` seeds the label's free-text description (the active
        preset when one is selected); it stays editable per label.
        """
        # Ensure image exists
        if image_path not in self.images:
            self.add_image(image_path, image_name, image_group)

        label = PointLabel(
            id=self._next_id,
            class_name=class_name,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            lon=lon,
            lat=lat,
            description=description
        )
        self._next_id += 1
        self.images[image_path].labels.append(label)
        # Register in indexes
        self._index_label(label, image_path)
        return label

    def move_label(self, label_id: int, pixel_x: float, pixel_y: float,
                   lon: float, lat: float, image_path: str = "",
                   image_name: str = "", image_group: str = "") -> bool:
        """Put a label somewhere else: on its own image, or - given an
        ``image_path`` that is not its own - on another, which it then
        belongs to. Everything else recorded on it is the caller's to
        keep or drop. False when there is no such label.
        """
        entry = self._label_id_index.get(label_id)
        if entry is None:
            return False
        old_path, label = entry
        label.pixel_x, label.pixel_y = float(pixel_x), float(pixel_y)
        # None stays None: a label without a ground position, moved on an
        # image that has none to give it (see ImageData.ground_of).
        label.lon = None if lon is None else float(lon)
        label.lat = None if lat is None else float(lat)
        if image_path and canonical_path(image_path) != canonical_path(
                old_path):
            if image_path not in self.images:
                self.add_image(image_path, image_name, image_group)
            old_image = self.images.get(old_path)
            if old_image is not None:
                old_image.labels = [other for other in old_image.labels
                                    if other is not label]
            self.images[image_path].labels.append(label)
            self._label_id_index[label_id] = (image_path, label)
        return True

    def remove_image(self, path: str) -> "ImageData | None":
        """Remove an image AND all its labels from the project.

        This is what makes the layer panel's "Remove" a real deletion:
        without it, removed images survived in the project and every one of
        them came back on the next open. Returns the removed entry (labels
        already unindexed), or None when the path is unknown.
        """
        image = self.images.pop(path, None)
        if image is None:
            return None
        for label in image.labels:
            self._unindex_label(label)
        return image

    def remove_label(self, label_id: int):
        """Remove a label by ID from its image: the index names the label
        and its image, the image knows the label's place (P5, 2.10.1)."""
        entry = self._label_id_index.get(label_id)
        if entry is None:
            return
        image_path, label = entry
        self._unindex_label(label)
        image = self.images.get(image_path)
        if image is not None:
            image.take_out(label)

    def get_all_labels(self) -> list[tuple["ImageData", PointLabel]]:
        """Get all labels with their associated image data."""
        result = []
        for image in self.images.values():
            for label in image.labels:
                result.append((image, label))
        return result

    def get_label_by_id(self,
                        label_id: int) -> tuple["ImageData",
                                                PointLabel] | tuple[None,
                                                                    None]:
        """Get a label and its image by label ID. O(1) via index."""
        if label_id in self._label_id_index:
            image_path, label = self._label_id_index[label_id]
            if image_path in self.images:
                return self.images[image_path], label
        return None, None

    def link_labels(self, label_id1: int, label_id2: int) -> str | None:
        """Link two labels with the same object_id.

        If either label already has an object_id, both labels get that ID.
        If neither has one, a new UUID v4 is generated.

        Returns the object_id used, or None if either label wasn't found.
        """
        _, label1 = self.get_label_by_id(label_id1)
        _, label2 = self.get_label_by_id(label_id2)

        if not label1 or not label2:
            return None

        # Determine which object_id to use
        if label1.object_id:
            object_id = label1.object_id
        elif label2.object_id:
            object_id = label2.object_id
        else:
            object_id = str(uuid.uuid4())

        # If both have different object_ids, merge them (all labels with
        # label2's id get label1's id)
        if label1.object_id and label2.object_id and label1.object_id != label2.object_id:
            old_id = label2.object_id
            # Get all label_ids that need to be moved (from the index)
            labels_to_move = list(self._object_id_index.get(old_id, set()))
            for image in self.images.values():
                for label in image.labels:
                    if label.id in labels_to_move:
                        self._unindex_object_id(label)
                        label.object_id = object_id
                        self._index_object_id(label)
        else:
            # Update object_id index for both labels (label_id index unchanged)
            self._unindex_object_id(label1)
            self._unindex_object_id(label2)
            label1.object_id = object_id
            label2.object_id = object_id
            self._index_object_id(label1)
            self._index_object_id(label2)

        # group_id is shared by contract. The first label's name wins a
        # conflict (mirroring how its object_id wins above); a group with no
        # name adopts whatever the other side brings.
        merged_group_id = label1.group_id or label2.group_id
        if merged_group_id:
            self._apply_group_id(object_id, merged_group_id)

        return object_id

    def _apply_group_id(self, object_id: str, group_id: str):
        """Stamp one group_id onto every label sharing *object_id*."""
        for lid in self._object_id_index.get(object_id, set()):
            _, label = self.get_label_by_id(lid)
            if label is not None:
                label.group_id = group_id

    def set_group_id(self, label_id: int, group_id: str) -> list[int]:
        """Set the shared group name on a label's whole linked group.

        This is the ONLY way group_id should change: the contract is that
        every label sharing an object_id always carries the same group_id,
        so the update is applied to all of them in one move. Returns the ids
        of every label changed (just the one, for an unlinked label).
        """
        _, label = self.get_label_by_id(label_id)
        if label is None:
            return []
        group_id = group_id.strip()
        self._apply_group_id(label.object_id, group_id)
        return sorted(self._object_id_index.get(label.object_id, {label_id}))

    def unlink_label(self, label_id: int):
        """Remove a label from its object group by giving it a new unique UUID.

        The departing label also loses the group's shared name - group_id
        describes the linked group it is no longer part of. The labels that
        stay keep theirs.
        """
        _, label = self.get_label_by_id(label_id)
        if label:
            self._unindex_object_id(label)
            label.object_id = str(uuid.uuid4())
            label.group_id = ""
            self._index_object_id(label)

    def get_linked_labels(
            self, label_id: int) -> list[tuple["ImageData", PointLabel]]:
        """Get all labels linked to the given label (same object_id).

        Returns labels only if there are 2 or more with the same object_id.
        Uses the object_id index for O(1) lookup.
        """
        _, source_label = self.get_label_by_id(label_id)
        if not source_label or not source_label.object_id:
            return []

        # Use the index to get all label_ids with the same object_id
        linked_label_ids = self._object_id_index.get(source_label.object_id, set())

        # Only proceed if there are actually linked labels (more than 1)
        if len(linked_label_ids) <= 1:
            return []

        # Build result list by looking up each label_id
        result = []
        for lid in linked_label_ids:
            image, label = self.get_label_by_id(lid)
            if image and label:
                result.append((image, label))

        return result

    @property
    def label_count(self) -> int:
        """Get total number of labels across all images."""
        return sum(len(img.labels) for img in self.images.values())

    # ------------------------------------------------------------------
    # Waypoints: named geographic bookmarks, independent of the images
    # ------------------------------------------------------------------

    def add_waypoint(self, lat: float, lon: float,
                     name: str = "") -> Waypoint:
        """Add a waypoint, auto-naming it "WP n" when no name is given."""
        wp = Waypoint(
            id=self._next_waypoint_id,
            name=name.strip() or f"WP {self._next_waypoint_id}",
            lat=lat,
            lon=lon,
        )
        self._next_waypoint_id += 1
        self.waypoints.append(wp)
        return wp

    def get_waypoint(self, waypoint_id: int) -> Optional[Waypoint]:
        """Return the waypoint with this id, or None."""
        for wp in self.waypoints:
            if wp.id == waypoint_id:
                return wp
        return None

    def remove_waypoint(self, waypoint_id: int) -> bool:
        """Remove a waypoint by id. Returns True if one was removed."""
        for i, wp in enumerate(self.waypoints):
            if wp.id == waypoint_id:
                del self.waypoints[i]
                return True
        return False

    def rename_waypoint(self, waypoint_id: int, name: str) -> bool:
        """Rename a waypoint. Blank names are ignored, keeping the old one."""
        wp = self.get_waypoint(waypoint_id)
        if wp is None or not name.strip():
            return False
        wp.name = name.strip()
        return True

    @property
    def waypoint_count(self) -> int:
        """Number of waypoints in the project."""
        return len(self.waypoints)

    def to_dict(self) -> dict:
        """The whole project as plain data, ready for json.dump.

        Both save() and the crash-recovery snapshot serialise through this.
        They used to build the dictionary separately, and when waypoints were
        added only save() learned about them - so a crash quietly lost every
        waypoint in the project while restoring the labels. One serialiser
        means a new field cannot reach one path and miss the other.

        Pure Python and no I/O, so the caller can build this on the UI thread
        and hand it to a background writer.
        """
        return {
            # Single-digit minors only ("4.0" came after "3.9", never
            # "3.10"): the ICD pins readers to STRING comparison.
            "version": "5.4",
            # Copied, not referenced: the recovery snapshot is handed to a
            # background writer and the user carries on editing meanwhile.
            # The image and waypoint entries are freshly built dictionaries,
            # so they are already detached from the project.
            "classes": list(self.classes),
            "images": [img.to_dict() for img in self.images.values()],
            "waypoints": [wp.to_dict() for wp in self.waypoints],
            "_next_id": self._next_id,
            "_next_waypoint_id": self._next_waypoint_id,
            # Written only when any exist, so projects without description
            # presets serialise exactly as they did before 4.2.
            **({"descriptions": list(self.descriptions)}
               if self.descriptions else {}),
            # Likewise for mask-name presets, added at 4.4.
            **({"mask_names": list(self.mask_names)}
               if self.mask_names else {}),
            # Per-group display settings, added at 4.6: only groups that
            # set their own, so a project without any is unchanged.
            **({"display_settings": {
                group: settings.to_dict()
                for group, settings in sorted(self.display_settings.items())}}
               if self.display_settings else {}),
            # Train / validate / test by group, added at 5.4: likewise
            # only groups that say something of their own.
            **({"group_splits":
                _group_splits.to_project_data(self.group_splits)}
               if self.group_splits else {}),
            # Model Review verdicts of 5.0 to 5.2 not yet moved into their
            # review file: written back until they are (3.0.0; 2.9.4 to
            # 2.11.7 dropped them at the first save). Where 5.2 wrote
            # them, so the format stayed 5.3: a reader of 5.0 and later
            # knows the key, and 2.9.4 and later read it to move it.
            **({"model_review": [v.to_dict() for v in self.model_review]}
               if self.model_review else {}),
        }

    def save(self, file_path: str | Path):
        """Save project to JSON file.

        Written to a temp file beside the destination and renamed over it,
        so the copy already on disk survives a failure mid-write. Opening
        the destination with "w" truncates it before a single byte of the
        new project is written: a full disk, a dropped share or the
        process going away partway through left an unparseable .geolabel
        where the user's work had been, with the autosave snapshot as the
        only remaining copy. The recovery writer has always worked this
        way (_write_recovery_snapshot in main_window).

        The temp file must sit in the destination's own directory -
        os.replace is only atomic within one filesystem - and is removed
        if the write fails. The exception is re-raised either way: the
        caller shows "Failed to save project" on it, and a save that
        quietly did nothing would be worse than the truncation.
        """
        destination = Path(file_path)
        tmp_path = destination.with_suffix(destination.suffix + ".tmp")
        data = self.to_dict()
        try:
            # One call: json.dump streams through the Python encoder and
            # took five times as long for the same bytes (2.9.11).
            with open(tmp_path, 'w', encoding='utf-8') as f:
                f.write(json.dumps(data, indent=2))
            os.replace(tmp_path, destination)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass          # never mask the real failure with cleanup
            raise
        # What was written, so a caller can fingerprint it without building
        # the whole dict a second time (see content_digest).
        return data

    def content_digest(self, data: dict | None = None) -> str:
        """A fingerprint of everything this project would save.

        SHA-256 of the canonical JSON of to_dict(): keys sorted, no
        whitespace, so the same content always gives the same digest and
        any change to what would be written gives a different one. That is
        what "are there unsaved changes?" actually means - not whether some
        edit remembered to say so, which is easy to forget and impossible
        to audit. Changing a value back is, correctly, no change.

        Pass ``data`` when the dict already exists (save() returns it).
        Cost: about 0.2 s warm for a 13,000-image project. SHA-256 because
        this app runs on FIPS-enabled machines, where MD5 and SHA-1 raise.
        """
        if data is None:
            data = self.to_dict()
        # The id counters are bookkeeping, not work: they only ever rise
        # (2.9.11), so counted here an edit undone would leave the project
        # "changed" for good. What names a label by id across sessions -
        # a review file's note - is guarded by distance, not by the counter.
        data = {key: value for key, value in data.items()
                if key not in ("_next_id", "_next_waypoint_id")}
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, file_path: str | Path) -> "LabelProject":
        """Load project from JSON file.

        Raises ProjectFileError - one sentence naming the image, the
        label and the field - for a file whose values are not of the
        types the format gives them (hunt M9, 2.10.2; see _checked).
        Open, Import Ground Truth, Combine and the recovery restore all
        read through here and show that sentence; nothing of a refused
        file reaches a project.
        """
        # UTF-8, as the ICD says the file is: with the locale's codec a
        # file another tool wrote with accented class names came back
        # mangled, or would not open at all (2.9.11).
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ProjectFileError(
                f"The file is not a GeoLabeller project: it holds "
                f"{_found(data)} where a project's fields belong.")
        get = data.get
        top = "The project"

        project = cls()
        project.classes = _list(get("classes"), top, "classes")
        for name in project.classes:
            if not isinstance(name, str):
                # Not made text: 2 may be a class's place in some list.
                _refuse(top, "a class name", name, "text")
        # Description presets arrived in 4.2; older projects have none.
        project.descriptions = _texts(get("descriptions"), top,
                                      "descriptions", "a description preset")
        # Mask-name presets arrived in 4.4, likewise.
        project.mask_names = _texts(get("mask_names"), top,
                                    "mask_names", "a mask name preset")

        def read(key, reader):
            # Both readers fall back to a default on what they cannot
            # read; what gets past that is a value of the wrong kind.
            try:
                return reader(get(key))
            except (TypeError, ValueError, KeyError, IndexError,
                    AttributeError, OverflowError):
                raise ProjectFileError(
                    f"{top}: {key} holds a value of the wrong "
                    "kind.") from None

        # Display settings arrived in 4.6, likewise.
        project.display_settings = read("display_settings",
                                        settings_from_project_data)
        # Train / validate / test by group arrived in 5.4, likewise.
        project.group_splits = _group_splits.from_project_data(
            get("group_splits"))
        # Model Review verdicts of 5.0 to 5.2 not yet moved into the
        # review file they belong to (2.9.4): kept, and written back,
        # until they are (3.0.0).
        project.model_review = read("model_review",
                                    verdicts_from_project_data)
        next_id = get("_next_id")
        project._next_id = 1 if next_id is None else _whole(
            next_id, top, "_next_id")

        # Waypoints arrived in 3.3; older projects simply have none. The id
        # counter is rebuilt from the data when absent, so a hand-edited file
        # can never hand out an id that is already taken.
        project.waypoints = [Waypoint.from_dict(w) for w in _list(
            get("waypoints"), top, "waypoints")]
        next_waypoint_id = get("_next_waypoint_id")
        project._next_waypoint_id = (
            max((w.id for w in project.waypoints), default=0) + 1
            if next_waypoint_id is None
            else _whole(next_waypoint_id, top, "_next_waypoint_id"))

        version = get("version", "1.0")
        if not isinstance(version, str):
            # Compared as text below; a number guessed into text could
            # send a current file down the 1.0 branch, where it is empty.
            _refuse(top, "version", version, 'text such as "5.4"')

        if version >= "2.0":
            # Image-centric format (2.0 and later)
            for img_data in _list(get("images"), top, "images"):
                image = ImageData.from_dict(img_data, version)
                image.path = canonical_path(image.path)
                existing = project.images.get(image.path)
                if existing is None:
                    project.images[image.path] = image
                    continue
                # Two entries for one raster: a project written before
                # paths were canonical could hold the same file under both
                # separator spellings, each with its own labels. Merge
                # rather than let the second overwrite the first - this is
                # the only chance to repair it, and dropping a user's
                # labels to tidy up a key is not a trade worth making.
                debug(f"merging duplicate image entry: {image.path}")
                existing.labels.extend(image.labels)
                if not existing.location and image.location:
                    existing.location = image.location
                existing.hard_negative_source = (
                    existing.hard_negative_source
                    or image.hard_negative_source)
                if existing.affine_coeffs is None:
                    existing.affine_coeffs = image.affine_coeffs
                    existing.crs_epsg = image.crs_epsg
                    existing.crs_wkt = image.crs_wkt
        else:
            # Legacy format (version 1.0) - convert from label-centric
            for label_data in _list(get("labels"), top, "labels"):
                entry = _fields(label_data, top, "a label").get
                image_path = entry("image_path") or ""
                if not isinstance(image_path, str):
                    _refuse(top, "a label's image_path", image_path, "text")
                image_name = _text(entry("image_name"), top,
                                   "a label's image_name")
                image_group = _text(entry("image_group"), top,
                                    "a label's image_group")

                if image_path and image_path not in project.images:
                    project.images[image_path] = ImageData(
                        path=image_path,
                        name=image_name,
                        group=image_group
                    )

                if image_path:
                    (label_id, class_name, pixel_x, pixel_y, lon,
                     lat) = PointLabel._checked(label_data, image_name)[:6]
                    label = PointLabel(
                        id=label_id,
                        class_name=class_name,
                        pixel_x=pixel_x,
                        pixel_y=pixel_y,
                        lon=lon,
                        lat=lat
                    )
                    project.images[image_path].labels.append(label)

            # Also check for image_paths from v1 format
            for path in _list(get("image_paths"), top, "image_paths"):
                if not isinstance(path, str):
                    _refuse(top, "an image path", path, "text")
                if path not in project.images:
                    name = Path(path).stem
                    project.images[path] = ImageData(
                        path=path, name=name, group="")

        # Rebuild the object_id index after loading
        project._rebuild_index()
        # Never hand out an id a label already holds. The stored counter is
        # authoritative for files this application wrote, but a truncated,
        # merged or hand-edited file can carry a stale one - and a duplicate
        # id makes two labels indistinguishable to every index and to
        # remove_label, which would delete both.
        highest = max((label_id for label_id in project._label_id_index),
                      default=0)
        project._next_id = max(project._next_id, highest + 1)
        # The shared-group_id contract holds for files this application
        # wrote, but a hand-edited or merged file can arrive with a group
        # disagreeing with itself. Repair on load - first non-empty name in
        # the group wins - so every consumer downstream can rely on the
        # invariant instead of re-checking it.
        for object_id, label_ids in project._object_id_index.items():
            if len(label_ids) < 2:
                continue
            names = []
            for lid in sorted(label_ids):
                _, label = project.get_label_by_id(lid)
                if label is not None and label.group_id:
                    names.append(label.group_id)
            if names and len(set(names)) >= 1:
                first = names[0]
                if any(n != first for n in names) or len(names) != len(label_ids):
                    project._apply_group_id(object_id, first)

        return project

    def clear(self):
        """Clear all labels but keep images and classes."""
        for image in self.images.values():
            image.labels.clear()
        # The id counter stays: an id once given out is never given
        # again, so nothing that names a label by id - a review file's
        # notes - can land on a later stranger (2.9.11).
        self._object_id_index.clear()
        self._label_id_index.clear()



def combine_projects(project1: "LabelProject",
                     project2: "LabelProject") -> "LabelProject":
    """Merge two projects into a new one, taking everything from both.

    Everything means everything the format carries: classes, images and
    their labels, per-image settings, waypoints and description presets.
    The merge used to copy only classes, images and labels, so combining
    two annotators' work silently produced a file with no waypoints, no
    description presets, and - for an image both had opened - only the
    first project's location tag and hard-negative flag.

    Neither input is modified; ids that collide are renumbered.
    """
    combined = LabelProject()
    combined.classes = list(dict.fromkeys(
        list(project1.classes) + list(project2.classes)))

    def clone_image(image: ImageData) -> ImageData:
        """Deep-copy an ImageData (and its labels) via serialization."""
        return ImageData.from_dict(image.to_dict())

    max_id = 0
    for path, image in project1.images.items():
        cloned = clone_image(image)
        combined.images[path] = cloned
        for label in cloned.labels:
            max_id = max(max_id, label.id)

    # project2's label ids are shifted clear of project1's.
    id_offset = max_id
    for path, image in project2.images.items():
        cloned = clone_image(image)
        for label in cloned.labels:
            label.id += id_offset
            max_id = max(max_id, label.id)
        existing = combined.images.get(path)
        if existing is None:
            combined.images[path] = cloned
            continue
        existing.labels.extend(cloned.labels)
        # An image in both projects: neither side's per-image settings are
        # authoritative, so take whichever is set rather than dropping the
        # second annotator's.
        existing.hard_negative_source = (existing.hard_negative_source
                                         or cloned.hard_negative_source)
        if not existing.location and cloned.location:
            existing.location = cloned.location

    combined.descriptions = list(dict.fromkeys(
        list(project1.descriptions) + list(project2.descriptions)))
    combined.mask_names = list(dict.fromkeys(
        list(project1.mask_names) + list(project2.mask_names)))
    # Display settings: the first project's win; the second fills in
    # groups the first never set.
    combined.display_settings = {**project2.display_settings,
                                 **project1.display_settings}
    # Train / validate / test by group, the same way.
    combined.group_splits = {**project2.group_splits,
                             **project1.group_splits}
    # Both projects' review memories: every verdict either gave. The
    # second's entries name the labels they made by id, and those ids
    # were shifted above: left as written, a later re-review of such a
    # chip edited whichever of the first project's labels carried the
    # number (2.8.14).
    combined.model_review = copy.deepcopy(list(project1.model_review))
    for verdict in copy.deepcopy(list(project2.model_review)):
        if verdict.label_id is not None:
            verdict.label_id += id_offset
        combined.model_review.append(verdict)

    # Both projects number waypoints from 1, so their ids collide; add
    # them through add_waypoint to renumber, keeping the names. The
    # second project's waypoints that the first holds already - every
    # one, when the two are copies of one project that two people worked
    # on - are left out by Import Waypoints' rule: the same place and the
    # same name, case and padding aside (2.11.7; they were doubled).
    for waypoint in project1.waypoints:
        combined.add_waypoint(waypoint.lat, waypoint.lon, waypoint.name)
    new, _already = plan_import(combined, list(project2.waypoints))
    for waypoint in new:
        combined.add_waypoint(waypoint.lat, waypoint.lon, waypoint.name)

    combined._next_id = max_id + 1
    combined._rebuild_index()
    return combined


def mask_names_in_use(project: "LabelProject") -> list[str]:
    """Every mask name actually painted in ``project``, first seen first.

    Seeds the preset list for projects that predate it: the names are
    already there, in the masks, and nobody should have to retype what
    they have spent a survey painting.
    """
    names: dict[str, None] = {}
    for image in project.images.values():
        for label in image.labels:
            for mask in label.masks or ():
                name = str(mask.get("name", "")).strip()
                if name:
                    names.setdefault(name, None)
    return list(names)
