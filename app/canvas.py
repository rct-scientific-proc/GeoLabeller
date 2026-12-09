"""Map canvas for displaying GeoTIFF images with tiled rendering."""
import math
import os
import traceback
from bisect import bisect_left, bisect_right
from enum import Enum, auto
from pathlib import Path

import numpy as np
import rasterio
from collections import deque

from PyQt5 import sip
from PyQt5.QtCore import (Qt, pyqtSignal, QRect, QRectF, QLineF, QPointF,
                          QSize, QTimer, QThread, QObject, QThreadPool,
                          QRunnable, QPropertyAnimation)

from PyQt5.QtGui import (
    QImage,
    QPixmap,
    QWheelEvent,
    QTransform,
    QPen,
    QBrush,
    QColor,
    QFont,
    QCursor,
    QPainter,
    QPainterPath)
from PyQt5.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsTextItem,
    QGraphicsSimpleTextItem, QGraphicsPathItem, QGraphicsRectItem, QMenu,
    QRubberBand, QWidget, QLabel, QGraphicsOpacityEffect
)
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.warp import transform as warp_transform

from .labels import geodesic_distance
from .debug_log import debug
from .labels import ImagePaths, canonical_path
from .snippets import (NoDataByBand, apply_band_stretch, cached_band_scaling,
                       no_data, told_from_bands)
from . import display_settings
from .display_settings import (apply_lut, colour_table, palette_rgb,
                               paletted_band)
from . import gdal_config
from .tile_reader import (TILE_SIZE as DETAIL_TILE_SIZE, level_grid_for,
                          own_x, read_tile, scaled_grid, tile_bounds,
                          tile_span, tiles_for_bounds)


# Web Mercator CRS
WEB_MERCATOR = CRS.from_epsg(3857)
TILE_SIZE = 512  # Pixels per tile

# Pixel zone: non-georeferenced images are placed beyond valid Web Mercator bounds.
# Scene units are scaled so pixel images have similar visual size to typical geo images.
PIXEL_ZONE_ORIGIN_X = 25_000_000.0  # Well beyond WEB_MERCATOR_MAX (~20M)
PIXEL_ZONE_ORIGIN_Y = 0.0
PIXEL_ZONE_SCALE = 50.0  # Scene units per pixel (makes images ~similar size to geo layers)
PIXEL_ZONE_GROUP_GAP = 5000.0  # Gap between group columns in scene units

# The scene's east edge - Web Mercator's x at 180 degrees - and the width
# of the world in it. An image whose footprint crosses the 180 degree
# meridian is laid out past this edge, in one piece (TiledLayer._wraps),
# and may reach as far as _WRAP_LIMIT_X: well short of the pixel zone.
WORLD_EDGE = math.pi * 6378137.0
WORLD_WIDTH = 2.0 * WORLD_EDGE
_WRAP_LIMIT_X = PIXEL_ZONE_ORIGIN_X - 500_000.0

# Ceiling on the pixels one reprojected pyramid level may occupy.
#
# A layer is held in memory as a single RGBA array covering the WHOLE image at
# the displayed level (4 bytes/px), and reprojection needs float32 source and
# destination bands on top, so peak use is roughly 12 bytes per pixel. Memory
# therefore scales with the image, not with the screen - which is why a very
# large mosaic used to take the process with it: at full resolution a
# 100k x 100k source asks for ~37 GB of RGBA and over 100 GB at peak.
#
# Levels finer than this cap are refused, so such an image stays viewable
# (just no sharper than the cap allows) instead of crashing. 150 MP is ~600 MB
# of RGBA and ~1.8 GB peak, and leaves ordinary imagery - including a
# 10000 x 10000 tile at 100 MP - loading at full resolution as before.
#
# The real fix is to read only the visible window per tile, which would make
# memory independent of image size and retire this cap.
MAX_LEVEL_PIXELS = 150_000_000

# Ceiling for the whole-image array of a layer whose detail comes from windowed
# tiles. That array is then only a backdrop - it fills the gaps until tiles
# arrive and behind anything they don't cover - so it wants to be cheap and
# quick rather than detailed. Chasing the zoom with it would reintroduce the
# very cost the tiles exist to avoid.
BACKDROP_MAX_PIXELS = 4_000_000
# Decimation is by doubling, and this bounds the doubling: a raster would
# have to be a million pixels across per screen pixel to reach it, so it is
# a runaway guard rather than a limit anyone meets.
_MAX_DECIMATION = 1 << 20
# Re-reading a file to hold FEWER pixels has to be worth the read, and
# this is where the line sits: 64 KB of RGBA freed.
#
# Below it the read is waste. A 256x256 image showing 1/4 that the zoom
# would rather have at 1/16 frees 3,904 pixels - 16 KB - for a whole open
# and reproject, and a zoom-out gesture crossing four level boundaries
# paid that four times, each step replacing what was on screen with
# something blurrier.
#
# Above it the read earns its keep. The same image at FULL resolution is
# 67,340 pixels, so coarsening frees 263 KB - and a mission of 400 such
# images left at 1/1 while zoomed out holds 105 MB for nothing. An
# earlier, blunter floor of a quarter-megapixel could never be reached by
# an image this size at all, which welded it at full resolution however
# far the view went out.
#
# Refining is never withheld this way; only coarsening, which is an
# optimisation rather than something the user asked to see.
_COARSEN_MIN_SAVING = 16_384

# Ceiling on the pixels held for images that are loaded but not on screen -
# the cycle's neighbours and the images just stepped off. ~256 MB of RGBA.
WARM_MAX_PIXELS = 64_000_000


class LoadCancelled(Exception):
    """A background load noticed its cancel flag part-way through.

    The read/reproject of a large image runs for seconds; before this, a
    superseded load could only bail before it started or after it finished,
    so a burst of zooming kept workers busy producing arrays nobody wanted
    while the level the user settled on waited for a free thread.
    """


def _as_uint8(band, scaling=None, band_index=0):
    """The band as display uint8, copying only when work is actually needed.

    ``scaling`` is the per-file stretch from cached_band_scaling: without
    it, float or 16-bit imagery clips to 0..255 - sonar-style negative dB
    values rendered as solid black. uint8 imagery passes through untouched.
    """
    band = apply_band_stretch(band, scaling, band_index)
    if band.dtype == np.uint8:
        return band
    if np.issubdtype(band.dtype, np.floating):
        # NaN cast to an integer is undefined in C (0 on x86, and numpy
        # warns); decide it here instead of inheriting whatever the
        # platform does.
        band = np.nan_to_num(band, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(band, 0, 255).astype(np.uint8)

def _rgba_pixmap(rgba: np.ndarray) -> QPixmap:
    """A pixmap from a contiguous (H, W, 4) uint8 array.

    fromImage deep-copies into the pixmap, so the array only has to
    outlive this call.
    """
    height, width = rgba.shape[:2]
    image = QImage(rgba.data, width, height, 4 * width,
                   QImage.Format_RGBA8888)
    return QPixmap.fromImage(image)


# A marker rejected in review is drawn at this opacity.
REJECTED_OPACITY = 0.3

# View > Label Markers (2.9.2): how the labels of one linked object are
# drawn. A dozen views of one wreck were a dozen circles over it, and
# the users had to zoom in to find the wreck. Every label as its own
# marker (as before); one marker per object with the other views as
# small dots, still there to click; or one marker per object alone.
MARKERS_EVERY = "every"
MARKERS_DOTS = "dots"
MARKERS_ONE = "one"
MARKER_MODES = (MARKERS_EVERY, MARKERS_DOTS, MARKERS_ONE)
DOT_FACTOR = 0.4                # a dot's size as a fraction of a marker's
ROLE_FULL, ROLE_DOT, ROLE_HIDDEN = "full", "dot", "hidden"

# View > Hover Snippet (2.9.2): the mouse rested this long on a marker,
# Ctrl held, asks for the label's snippet.
HOVER_REST_MS = 350

class _ActiveBrackets(QGraphicsPathItem):
    """Four corner brackets around a label marker: "this label is on the
    image being shown".

    White over a dark edge, so they read on bright imagery and dark alike
    - which one flat colour does not. A child of the marker's ellipse, so
    position, visibility, opacity and removal come for free.
    """

    # Brackets' outer size as a multiple of the marker: outside the
    # linked-group ring (1.9), so both show on a linked label.
    FACTOR = 2.9

    def __init__(self, marker_size: float, parent):
        super().__init__(parent)
        self.setFlag(QGraphicsItem.ItemStacksBehindParent, True)
        self.resize(marker_size)

    def resize(self, marker_size: float):
        """Fit the brackets to a marker ``marker_size`` scene units across."""
        self._line = marker_size / 5.0
        half = marker_size * self.FACTOR / 2.0
        arm = half * 0.45
        path = QPainterPath()
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            path.moveTo(sx * half, sy * (half - arm))
            path.lineTo(sx * half, sy * half)
            path.lineTo(sx * (half - arm), sy * half)
        self.setPath(path)
        # The item's own pen is the dark edge's width: it is what sizes
        # the bounding rect, and the painting below stays inside it.
        edge = QPen(QColor(0, 0, 0, 210), self._line * 2.2)
        edge.setCapStyle(Qt.SquareCap)
        edge.setJoinStyle(Qt.MiterJoin)
        self.setPen(edge)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(self.pen())
        painter.drawPath(self.path())
        line = QPen(QColor(255, 255, 255), self._line)
        line.setCapStyle(Qt.SquareCap)
        line.setJoinStyle(Qt.MiterJoin)
        painter.setPen(line)
        painter.drawPath(self.path())


class _Caption:
    """A label marker's caption - the class, the size measured, the count
    of views - made into a scene item only when the marker is first
    drawn.

    Every marker used to carry a QGraphicsTextItem (a text document and
    a font of its own) from the moment it was added: 0.9 s of the 1.8 s
    a rebuild of 20,000 markers cost, for captions mostly off screen.
    The parts are kept here, and the item - a QGraphicsSimpleTextItem in
    the canvas's one caption font, seven times cheaper to make - is
    built by the canvas when the marker comes into view (audit
    2026-11-05 P6, 2.10.1). The names are the item's own, so the canvas
    reads and sets a caption the same way built or not.
    """

    __slots__ = ("parts", "text", "visible", "opacity", "tooltip",
                 "x", "y", "z", "group", "item")

    # A QGraphicsTextItem drew its text inside a 4 px document margin;
    # the caption keeps that offset from the marker's corner.
    _MARGIN_PX = 4

    def __init__(self, base: str, x: float, y: float, z: float, group):
        self.parts = [base, "", ""]     # class; size measured; view count
        self.text = base
        self.visible = True
        self.opacity = 1.0
        self.tooltip = ""
        self.x, self.y, self.z = x, y, z
        self.group = group
        self.item: "QGraphicsSimpleTextItem | None" = None

    def data(self, slot: int):
        return self.parts[slot]

    def setData(self, slot: int, value):
        self.parts[slot] = value or ""

    def toPlainText(self) -> str:
        return self.text

    def setPlainText(self, text: str):
        self.text = text
        if self.item is not None:
            self.item.setText(text)

    def isVisible(self) -> bool:
        return self.visible

    def setVisible(self, on: bool):
        self.visible = bool(on)
        if self.item is not None:
            self.item.setVisible(self.visible)

    def setPos(self, x: float, y: float):
        self.x, self.y = x, y
        if self.item is not None:
            self.item.setPos(x, y)

    def setOpacity(self, opacity: float):
        self.opacity = opacity
        if self.item is not None:
            self.item.setOpacity(opacity)

    def setToolTip(self, tooltip: str):
        self.tooltip = tooltip
        if self.item is not None:
            self.item.setToolTip(tooltip)

    def zValue(self) -> float:
        return self.z

    def parentItem(self):
        return self.group

    def build(self, font: QFont):
        """Make the scene item, in the overlay group, as recorded."""
        item = QGraphicsSimpleTextItem(self.text, self.group)
        item.setFont(font)
        item.setBrush(QBrush(Qt.white))
        item.setPen(QPen(Qt.NoPen))
        # Ignore the view transform so the caption stays upright and a
        # constant on-screen size whatever the zoom; its own transform
        # still applies, in pixels, and gives the margin.
        item.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        item.setTransform(QTransform.fromTranslate(self._MARGIN_PX,
                                                   self._MARGIN_PX))
        item.setPos(self.x, self.y)
        item.setZValue(self.z)
        item.setOpacity(self.opacity)
        if self.tooltip:
            item.setToolTip(self.tooltip)
        item.setVisible(self.visible)
        self.item = item

    def drop(self, scene):
        """Take the scene item down, if there is one."""
        if self.item is not None:
            scene.removeItem(self.item)
            self.item = None


# Waterfall mode: a bottom-level group's images shown one at a time as their
# pixels are stored on disk (raw, no reprojection: row 0 at the top), Space
# stepping through them as in Cycle (2026-12-05; it was one long column the
# view glided along until then). Each image has its own place in the pixel
# zone, one below the other, so no two overlap - a click or a marker can only
# ever be on the image it is drawn on. Gap between them, in scene units.
WATERFALL_GAP = 2000.0


class CanvasMode(Enum):
    """Canvas interaction modes."""
    PAN = auto()      # Default pan/zoom mode
    LABEL = auto()    # Point labeling mode
    CYCLE = auto()    # Cycle through layers in a group
    VIEW_CYCLE = auto()  # Cycle through layers visible in current view
    RULER = auto()    # Measure ground distance by dragging
    WATERFALL = auto()  # Group's images one at a time, as stored on disk
    LABELED_CYCLE = auto()  # Cycle the group's images that have labels
    OBJECT_CYCLE = auto()   # Cycle the images one linked object is on


# Cycle-style modes: left click labels, right-drag pans, wheel zooms.
CYCLE_MODES = (CanvasMode.CYCLE, CanvasMode.VIEW_CYCLE, CanvasMode.WATERFALL,
               CanvasMode.LABELED_CYCLE, CanvasMode.OBJECT_CYCLE)

# Modes that step through layers one at a time (Space advances one layer):
# every cycle-style mode, Waterfall too since it stopped gliding (2026-12-05).
STEP_CYCLE_MODES = (CanvasMode.CYCLE, CanvasMode.VIEW_CYCLE,
                    CanvasMode.LABELED_CYCLE, CanvasMode.OBJECT_CYCLE,
                    CanvasMode.WATERFALL)

# Modes where a left click places a label.
LABELING_MODES = (CanvasMode.LABEL,) + CYCLE_MODES


_crosshair = None


def _crosshair_cursor() -> QCursor:
    """A crosshair cursor that stays visible on any background.

    ``Qt.CrossCursor`` is a bare black cross on Windows, which all but
    vanishes against the dark canvas outside the loaded imagery; this one
    draws a white underlay beneath the black cross so it carries its own
    contrast. Built once, on first use (a QPixmap needs the QApplication).
    """
    global _crosshair
    if _crosshair is None:
        size = 25  # odd, so the hotspot is an exact pixel centre
        centre = size // 2
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor(255, 255, 255), 3))
        painter.drawLine(centre, 0, centre, size - 1)
        painter.drawLine(0, centre, size - 1, centre)
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        painter.drawLine(centre, 0, centre, size - 1)
        painter.drawLine(0, centre, size - 1, centre)
        painter.end()
        _crosshair = QCursor(pixmap, centre, centre)
    return _crosshair


# -- where an image's data is, for framing it (2026-11-20) --------------------

# A row or a column of the picture counts as holding data when at least
# this many of its pixels do: a stray speck in an empty margin - JPEG
# noise in a collar, one odd pixel - does not stretch the frame to it.
MIN_DATA_PIXELS = 2

# Rows of the picture looked at in one go: a mask of the whole picture is a
# byte a pixel, and the plain-file load measures it at the top of its peak
# (test_fix_2103_pixfix holds that peak to 2.10.1's).
FRACTION_ROWS = 32


def data_fraction(rgba) -> "tuple | None":
    """(left, top, right, bottom) of the data in a loaded picture, as
    fractions of its width and height, one picture pixel wider all round
    so a frame never clips data; None when the whole picture is data, or
    none of it is (nothing to frame by but the raster).

    The data is the picture's opaque pixels - nodata, an alpha or mask
    band's collar, a rotated footprint's wedges, all drawn transparent
    (snippets.no_data). Users' images carry empty columns at the start
    and the end, empty rows, holes: a cycle step framed the raster, empty
    margins and all, and the image sat off to one side of the view.
    """
    if rgba is None or getattr(rgba, "ndim", 0) != 3 or rgba.shape[2] < 4:
        return None
    height, width = rgba.shape[:2]
    if not height or not width:
        return None
    alpha = rgba[:, :, 3]
    per_row = np.empty(height, dtype=np.intp)
    per_col = np.zeros(width, dtype=np.intp)
    for start in range(0, height, FRACTION_ROWS):
        data = alpha[start:start + FRACTION_ROWS] > 0
        per_row[start:start + len(data)] = np.count_nonzero(data, axis=1)
        per_col += np.count_nonzero(data, axis=0)
    rows = np.flatnonzero(per_row >= MIN_DATA_PIXELS)
    cols = np.flatnonzero(per_col >= MIN_DATA_PIXELS)
    if not rows.size or not cols.size:
        # Data too thin for the rule (a one-pixel line): any data at all.
        rows, cols = np.flatnonzero(per_row), np.flatnonzero(per_col)
        if not rows.size:
            return None
    left, right = max(int(cols[0]) - 1, 0), min(int(cols[-1]) + 2, width)
    top, bottom = max(int(rows[0]) - 1, 0), min(int(rows[-1]) + 2, height)
    if (left, top, right, bottom) == (0, 0, width, height):
        return None
    return (left / width, top / height, right / width, bottom / height)


class TiledLayer:
    """Manages tiled rendering for a single raster layer.

    Supports lazy loading - only loads bounds quickly, full raster data is loaded
    on demand when the layer becomes visible.
    """

    # Does the footprint cross the 180 degree meridian (bug hunt 2026-11-16
    # M5, 2.10.2)? Web Mercator splits such a footprint - its west part at
    # the scene's east edge, its east part at the west edge, a world away -
    # so GDAL's default grid for it is the world wide and a row or none
    # high: nothing was drawn, and nothing said. Such a layer's grid is
    # carried on past the east edge instead (_wrapped_scene_grid), where
    # the image is in one piece; the warp into it is the same warp into
    # EPSG:3857, which gives a column past the edge the ground of the same
    # column a world width back. Everything that treats such a layer
    # differently - its level grids, a click's longitude, a marker's place
    # - asks this first, so no other layer does one thing differently.
    # Decided where a file's default grid is worked out, carried in the
    # header from then on. A class default: a layer made without __init__
    # (as tests make them) is an ordinary one.
    _wraps = False

    def __init__(self, file_path: str, lazy: bool = False,
                 geo: bool = True, metadata: dict | None = None,
                 dst_crs=None):
        """Initialize a tiled layer.

        Args:
            file_path: Path to the GeoTIFF file
            lazy: If True, only load bounds initially, defer full data loading
            geo: If True (default), place this layer in the scene's projection.
                If False, use raw pixel coordinates.
            dst_crs: The scene's projection - what this layer's bounds and
                pixels are expressed in. Defaults to Web Mercator, which is
                what the whole canvas used before it was a choice. A source
                already in this projection is not resampled at all (see
                _same_grid_as); anything else is reprojected into it.
            metadata: Prefetched header data (an AsyncFileLoader layer_data
                dict). When given with lazy=True the constructor does not
                touch the file at all - the directory import already opened
                every file off-thread and computed exactly these values, and
                re-opening each one here ran on the UI thread, stuttering the
                window for the whole import on network shares.
        """
        self.file_path = file_path
        self._dst_crs = dst_crs if dst_crs is not None else WEB_MERCATOR
        self.name = Path(file_path).stem  # File name without extension
        self.group_path = ""  # Group hierarchy (e.g., "folder/subfolder")
        # How this layer is drawn (Display Settings): which bands, and the
        # per-channel lookup table. A background load's throwaway layer
        # gets the live layer's through the metadata, so it reads the same
        # bands.
        self.display = ((metadata or {}).get("display")
                        or display_settings.DEFAULT)
        self.visible = True
        self.bounds = None  # (west, south, east, north) in Web Mercator or pixel coords
        self.tiles: dict[tuple[int, int], QGraphicsPixmapItem] = {}
        # Full-resolution detail read a tile at a time, drawn over the coarse
        # whole-image tiles above. Keyed by (level, tx, ty); only populated for
        # images too large to hold whole (see MapCanvas._uses_detail_tiles).
        self.detail_tiles: dict[tuple[int, int, int], QGraphicsPixmapItem] = {}
        # The level the canvas last asked detail tiles for; a queued tile
        # arriving at any other level is stale and dropped.
        self._detail_level: int | None = None
        # Destination grid per level, so tile geometry needs no file access.
        self._level_grid_cache: dict[int, tuple] = {}
        self.z_value = 0
        self.geo = geo  # Whether this is a georeferenced layer

        # Original image info for coordinate transforms
        self._src_crs = None  # Original CRS
        self._src_transform = None  # Original geotransform
        self._src_width = 0
        self._src_height = 0

        # Cached pyproj transformer (WGS84 -> native CRS). Built lazily and
        # reused across calls to avoid the per-call cost of constructing a
        # transformer inside rasterio.warp.transform.
        self._wgs84_to_native_transformer: Transformer | None = None
        self._wgs84_to_native_crs = None
        # Cached transformer for the reverse direction (native CRS -> WGS84),
        # used to map a clicked pixel back to lat/lon in waterfall mode.
        self._native_to_wgs84_transformer: Transformer | None = None
        self._native_to_wgs84_crs = None

        # Image data (kept in memory after reprojection)
        self._rgba_data: np.ndarray | None = None
        # Where its data is in it (data_fraction), measured with each
        # picture and kept when the picture is let go; frame_bounds frames
        # by it.
        self._data_fraction: "tuple | None" = None
        self._width = 0
        self._height = 0

        # Tile grid info
        self._n_tiles_x = 0
        self._n_tiles_y = 0

        # Pyramid / overview info (populated when the source file is opened).
        # `_overviews` holds decimation factors from src.overviews(1)
        # (e.g. [2, 4, 8, 16, 32, 64]); empty when the file has no pyramids.
        # `_src_level_dims` holds the (width, height) of each overview level.
        self._overviews: list[int] = []
        # Whether that list is an answer or an absence. A project file does
        # not record pyramid factors, so a layer built from stored metadata
        # has not been asked yet - and reading the empty list as "no
        # pyramids" made the first load full resolution (up to the 150 MP
        # cap) for an image that may have a 1/64 overview sitting there.
        self._overviews_known = False
        self._src_level_dims: list[tuple[int, int]] = []
        # Full-resolution reprojected dimensions, kept stable across level
        # switches so overview selection always compares against native res.
        self._full_width = 0
        # The full-resolution REPROJECTED grid, (affine, width, height), as
        # one unit. Constant for a file, and what every level load
        # recomputed with calculate_default_transform to learn what it
        # already knew: ~1.6 ms a call, a third of a coarse read. Learned by
        # the first geo load and carried in the header from then on.
        #
        # Kept apart from _full_width/_full_height deliberately: the pixel
        # zone writes SOURCE dimensions into those, so a layer coming back
        # from the waterfall would otherwise reuse the wrong grid - it did,
        # and its bounds landed 8 km off.
        self._full_grid = None
        self._full_height = 0
        # Overview decimation factor of the data currently in `_rgba_data`.
        self._loaded_level = 1
        # Level-of-detail scheduling: the level the view currently wants, and
        # the level (if any) being loaded in a background thread.
        self._target_level = 1
        self._loading_level: int | None = None
        # The in-flight background load runnable for this layer (if any), so it
        # can be cancelled when superseded by a newer zoom or culled from view.
        self._pending_runnable = None
        # Ground metres per source pixel, worked out once on demand and
        # then fixed: the affine and CRS do not change under a loaded layer.
        self._source_mpp: float | None = None
        # The message from the last load failure, or None. Retrying a load
        # that cannot work costs a blocking open per tile-update pass, so a
        # failed layer is skipped until something could have changed:
        # free_data, a relocation, or an explicit retry.
        self._load_failed = None
        # (level, tx, ty) of detail tiles whose read raised. Forgotten with
        # the pixels (free_data), like _load_failed: until then a tile
        # that failed was asked for again on every tile pass - a missing
        # large image zoomed in cost 5,200 reads in 3 s, and a dead share
        # kept the tile threads blocked in opens that could not succeed.
        self._failed_tiles: set = set()

        # Lazy loading state
        self._lazy = lazy
        self._fully_loaded = False

        if lazy and self._apply_prefetched_metadata(metadata):
            return
        if geo:
            if lazy:
                self._load_bounds_only()
            else:
                self._load_and_reproject()
                self._fully_loaded = True
        else:
            if lazy:
                self._load_pixel_bounds_only()
            else:
                self._load_pixel_data()
                self._fully_loaded = True

    def source_metres_per_pixel(self) -> float | None:
        """Ground metres covered by one source pixel, or None.

        Measured on the ellipsoid between the centres of two neighbouring
        source pixels, so it is right for any CRS - projected in metres,
        projected in feet, or geographic in degrees. Cached: the affine and
        the CRS do not change under a loaded layer.
        """
        if self._source_mpp is None and self._src_transform is not None:
            try:
                here = self.pixel_to_latlon(0.5, 0.5)
                across = self.pixel_to_latlon(1.5, 0.5)
                if here is not None and across is not None:
                    self._source_mpp = geodesic_distance(
                        here[1], here[0], across[1], across[0]) or None
            except Exception:      # noqa: BLE001 - a ruler must not raise
                self._source_mpp = None
        return self._source_mpp

    def header_metadata(self) -> dict:
        """This layer's header, in the shape a lazy TiledLayer accepts.

        A background load builds a THROWAWAY layer for the file - nothing
        is shared with the live one - and that constructor read the header
        again to establish bounds before the reprojection read it a second
        time. The live layer already knows all of it, so handing this over
        turns two GDAL opens per level load into one. Everything here is
        either recomputed by the load itself (bounds, the reprojected
        dimensions, the real overview factors) or ignored for a non-geo
        layer, so a stale value cannot survive into the result.

        ``overviews`` is None when this layer has never been opened, which
        is the honest answer and keeps "unknown" distinct from "none" in
        the throwaway too.
        """
        return {
            "file_path": self.file_path,
            "group_path": self.group_path,
            "display": self.display,
            "bounds": self.bounds,
            "width": self._full_width,
            "height": self._full_height,
            "full_grid": self._full_grid,
            "dst_crs": self._dst_crs,
            "src_crs": self._src_crs,
            "src_transform": self._src_transform,
            "src_width": self._src_width,
            "src_height": self._src_height,
            "overviews": (list(self._overviews)
                          if self._overviews_known else None),
            "geo": self.geo,
            "wraps": self._wraps,
        }

    def _apply_prefetched_metadata(self, metadata: dict | None) -> bool:
        """Populate lazy-load state from an off-thread header read.

        Returns False when the metadata is missing or incomplete, in which
        case the caller falls back to opening the file - correctness first,
        the optimisation only when everything needed is actually there.
        """
        if not metadata:
            return False
        needed = ("src_width", "src_height", "width", "height", "bounds")
        if any(metadata.get(key) in (None, 0) for key in needed):
            return False
        if self.geo and metadata.get("src_crs") is None:
            return False   # the geo path requires a CRS; let the opener raise

        if metadata.get("dst_crs") is not None:
            self._dst_crs = metadata["dst_crs"]
        self._src_crs = metadata.get("src_crs")
        self._src_transform = metadata.get("src_transform")
        self._full_grid = metadata.get("full_grid")
        # Across the 180 degree meridian (see _wraps): the grid that says
        # where comes with the flag, or the flag is not taken.
        self._wraps = bool(metadata.get("wraps")
                           and self._full_grid is not None)
        self._src_width = int(metadata["src_width"])
        self._src_height = int(metadata["src_height"])
        factors = metadata.get("overviews")
        self._overviews_known = factors is not None
        factors = list(factors or [])
        self._overviews = factors
        self._src_level_dims = [
            (max(1, self._src_width // f), max(1, self._src_height // f))
            for f in factors]

        width, height = int(metadata["width"]), int(metadata["height"])
        self._full_width = width
        self._full_height = height
        self._width = width
        self._height = height
        self._n_tiles_x = math.ceil(width / TILE_SIZE)
        self._n_tiles_y = math.ceil(height / TILE_SIZE)
        if self.geo:
            self.bounds = tuple(metadata["bounds"])
        # Non-geo bounds are assigned by the pixel-zone layout, exactly as
        # after _load_pixel_bounds_only.
        return True

    def _same_grid_as(self, src) -> bool:
        """Can this source be placed in the scene without resampling?

        Three things have to hold. The projections must match, or the
        pixels mean something different in the scene. The transform must
        be axis-aligned, because the canvas maps a layer's array onto its
        bounds linearly - true of anything a warp produces, false of a
        rotated source. And it must be north-up, since the array's first
        row has to be the scene's top edge.

        When all three hold the file's own affine IS the mapping into the
        scene, Qt applies it while painting, and the warp - between two
        thirds and 94% of what a load costs - does not happen.
        """
        if not self.geo or src.crs is None or self._dst_crs is None:
            return False
        if src.crs != self._dst_crs:
            return False
        t = src.transform
        return (t.b == 0.0 and t.d == 0.0 and t.a > 0.0 and t.e < 0.0)

    def _load_bounds_only(self):
        """Load only the bounds and metadata, not the full raster data.

        This is much faster than full loading and sufficient for:
        - Determining layer extents
        - Showing the layer in the tree
        - Zoom-to-layer calculations
        """
        with gdal_config.opened(self.file_path) as src:
            # Store original image info
            self._src_crs = src.crs
            self._src_transform = src.transform
            self._src_width = src.width
            self._src_height = src.height
            self._read_overview_metadata(src)

            if src.crs is None:
                raise ValueError(
                    f"No CRS found in '{self.file_path}'. "
                    "The file may not be a valid GeoTIFF."
                )

            # Bounds in the scene's projection, without loading pixels.
            # A source already in it needs no computing at all: its own grid
            # IS the scene grid.
            dst_crs = self._dst_crs
            if self._same_grid_as(src):
                transform = src.transform
                width, height = src.width, src.height
            else:
                transform, width, height = calculate_default_transform(
                    src.crs, dst_crs, src.width, src.height, *src.bounds
                )
                # A default grid wider than half the world is that of a
                # footprint across the 180 degree meridian, or of a raster
                # that really is that wide: looked at again (hunt M5).
                grid = _grid_across_180(
                    transform.a * width, dst_crs, src.crs, src.transform,
                    src.width, src.height)
                if grid is not None or self._wraps:
                    self._lay_past_the_edge(grid)
                if grid is not None:
                    transform, width, height = grid

            self._full_width = width
            self._full_height = height
            self._width = width
            self._height = height

            # Store bounds in Web Mercator
            self.bounds = rasterio.transform.array_bounds(
                height, width, transform)
            west, south, east, north = self.bounds

            # Calculate tile grid
            self._n_tiles_x = math.ceil(width / TILE_SIZE)
            self._n_tiles_y = math.ceil(height / TILE_SIZE)

    def _lay_past_the_edge(self, grid):
        """A read of the file has decided _wraps: ``grid`` is this layer's
        full-resolution grid carried on past the scene's east edge, or
        None for a footprint that does not - or no longer does - cross
        the 180 degree meridian (hunt M5)."""
        self._wraps = grid is not None
        self._full_grid = grid
        self._level_grid_cache.clear()

    def ensure_loaded(self, level: int | None = None, cancel_check=None):
        """Ensure raster data is loaded, optionally at a specific overview level.

        Args:
            level: Overview decimation factor to load. When ``None`` the
                currently loaded level is kept (or full resolution on first
                load). Reloads only when the data is missing or the requested
                level differs from what is loaded.
            cancel_check: Optional callable polled between the expensive
                stages of the load; returning True raises LoadCancelled,
                abandoning the partial work. Background runnables pass their
                cancel flag so a superseded load frees its worker in a
                band's time instead of running to completion.
        """
        target = self._loaded_level if level is None else max(1, level)
        if not self._fully_loaded or self._loaded_level != target:
            if self.geo:
                self._load_and_reproject(target, cancel_check=cancel_check)
            else:
                self._load_pixel_data(target, cancel_check=cancel_check)
            self._fully_loaded = True

    def is_fully_loaded(self) -> bool:
        """Check if full raster data has been loaded."""
        return self._fully_loaded

    def has_overviews(self) -> bool:
        """Return True if the source file exposes pyramid overviews."""
        return bool(self._overviews)

    def select_overview_level(self, scene_units_per_pixel: float) -> int:
        """Return the coarsest overview decimation factor suitable for display.

        Args:
            scene_units_per_pixel: Size of one on-screen pixel in scene units
                (Web Mercator metres for geo layers). Larger = more zoomed out.

        Returns:
            A decimation factor where 1 means full resolution. Returns 1 when
            the view is zoomed in past native resolution, or when there is
            nothing to measure against (no extent, no size, a nonsense scale).

        A file with no pyramid is decimated by powers of two instead of by
        its overview factors. It used to be pinned at full resolution on the
        grounds that there was nothing cheaper to show - but a windowed read
        with out_shape decimates any raster (see budget_level, and the
        first load of every image, which happens before any pyramid is
        known). What a missing pyramid really costs is that the read is
        slower per pixel, not that it is unavailable: on a 36 MP
        pyramid-less GeoTIFF, full resolution took 4,031 ms and held 144 MB
        against 174 ms and 2 MB at 1/8. Zoomed out over a survey that was
        the difference between imagery appearing at once and one image
        arriving per second.
        """
        return self.budget_level(self._zoom_level(scene_units_per_pixel))

    def _zoom_level(self, scene_units_per_pixel: float) -> int:
        """The decimation the zoom asks for, before any memory cap: the
        deepest overview no finer than a screen pixel, doubled past the
        pyramid's end - or up from full resolution, with no pyramid -
        while the zoom is coarser still. 1 when there is nothing to
        measure against."""
        full_width = self._full_width or self._width
        if (full_width <= 0 or scene_units_per_pixel <= 0
                or self.bounds is None):
            return 1

        # Scene units covered by one full-resolution data pixel.
        west, _south, east, _north = self.bounds
        native_res = (east - west) / full_width
        if native_res <= 0:
            return 1

        # Pick the largest decimation factor whose level resolution is still no
        # finer than one screen pixel (overviews are sorted ascending).
        best = 1
        for f in self._overviews:
            if native_res * f <= scene_units_per_pixel:
                best = f
            else:
                break
        # Then keep doubling past the deepest overview if the zoom is still
        # coarser than it. A pyramid stops where whoever built it stopped -
        # gdaladdo's usual "2 4 8" leaves a 36 MP image bottoming out at
        # 0.56 MP - and a survey seen from far out wants far less than that.
        # Reading past the end is not expensive: GDAL decimates from the
        # coarsest level it does have (measured 77 ms at the deepest
        # overview, 18 ms four steps past it).
        while (best < _MAX_DECIMATION
                and native_res * (best * 2) <= scene_units_per_pixel):
            best *= 2
        return best

    def resolution_level(self, scene_units_per_pixel: float) -> int:
        """The level the zoom wants, ignoring the whole-image memory cap.

        Detail tiles are bounded by the viewport rather than the image, so they
        can honour the zoom even where holding that level whole never could -
        which is the entire point of reading them windowed.

        The zoom's level whatever the pyramid (2.9.14): with none, or past
        its end, the read is decimated like the backdrop's. It used to be
        full resolution whenever the overview list was empty - which it
        also is before the first read reports it - so a saved project's
        large images read and held every full-resolution tile at fit
        zoom, a gigabyte for eight 16 MP images, and a pyramid-less one
        never let them go (audit 2026-10-28 H8). Tiles asked for before
        the pyramid is known are the same tiles the known pyramid asks
        for, so nothing waits on it.
        """
        return self._zoom_level(scene_units_per_pixel)

    def detail_grid(self, level: int):
        """Cached ``(transform, width, height)`` of this layer's level grid.

        Needs no file access - the source CRS, transform and size are already
        known - so working out which tiles a view needs is pure arithmetic.
        """
        level = max(1, int(level))
        cached = self._level_grid_cache.get(level)
        if cached is None:
            if self._src_crs is None or self._src_transform is None:
                return None
            if self._wraps:
                # Its own grid, not GDAL's default, which wraps (hunt M5).
                cached = scaled_grid(self._full_grid, level)
                self._level_grid_cache[level] = cached
                return cached
            cached = level_grid_for(
                self._src_crs, self._src_transform, self._src_width,
                self._src_height, self._dst_crs, level)
            self._level_grid_cache[level] = cached
        return cached

    def budget_level(self, level: int, max_pixels: int | None = None) -> int:
        """Coarsen ``level`` until the whole reprojected array fits in memory.

        The zoom decides how much detail is *wanted*; this decides how much can
        actually be held (see ``MAX_LEVEL_PIXELS``). Returns ``level`` unchanged
        whenever it already fits, which is the case for ordinary imagery - the
        cap only engages on the very large mosaics that would otherwise exhaust
        memory and take the process down.
        """
        limit = MAX_LEVEL_PIXELS if max_pixels is None else max(1, max_pixels)
        level = max(1, level)
        if self.level_pixel_count(level) <= limit:
            return level

        # Prefer a real overview factor: those are cheap to read, since GDAL
        # serves them straight from the pyramid.
        for factor in self._overviews:
            if factor > level and self.level_pixel_count(factor) <= limit:
                return factor

        # The pyramid doesn't go coarse enough (or there isn't one). Decimating
        # by an arbitrary factor still works - a windowed read with out_shape
        # uses the nearest overview and reduces from there - it is just slower.
        factor = level
        while factor < _MAX_DECIMATION and self.level_pixel_count(factor) > limit:
            factor *= 2
        return factor

    def level_pixel_count(self, level: int) -> int:
        """Approximate RGBA pixel count of the array at the given level."""
        fw = self._full_width or self._width
        fh = self._full_height or self._height
        level = max(1, level)
        return (fw // level) * (fh // level)

    def coarsest_level(self) -> int:
        """Return the coarsest available overview decimation factor (or 1)."""
        return self._overviews[-1] if self._overviews else 1

    def apply_level_result(self, result: dict) -> None:
        """Apply raster data computed (possibly off-thread) for one level.

        Sets the RGBA buffer, dimensions, tile grid and level metadata. Geo
        layers get their Web Mercator bounds updated; non-geo layers keep their
        existing pixel-zone bounds.
        """
        self._rgba_data = result['rgba']
        # Measured with the picture, on the worker that read it.
        self._data_fraction = result.get('data_fraction')
        self._width = result['width']
        self._height = result['height']
        if result.get('full_width'):
            self._full_width = result['full_width']
        if result.get('full_height'):
            self._full_height = result['full_height']
        if result.get('full_grid') is not None:
            self._full_grid = result['full_grid']
        if (result.get('wraps') is not None
                and result['wraps'] != self._wraps):
            # The read decided otherwise than the header it was given
            # (see _wraps): the level grids kept are the other kind's.
            self._wraps = result['wraps']
            self._level_grid_cache.clear()
        if result.get('overviews'):
            self._overviews = result['overviews']
        if result.get('overviews') is not None:
            # The result comes from a real open, so this settles it either
            # way: a file with no pyramids is now known to have none.
            self._overviews_known = True
        if result.get('level_dims'):
            self._src_level_dims = result['level_dims']
        self._src_crs = result['src_crs']
        self._src_transform = result['src_transform']
        self._src_width = result['src_width']
        self._src_height = result['src_height']
        self._n_tiles_x = math.ceil(self._width / TILE_SIZE)
        self._n_tiles_y = math.ceil(self._height / TILE_SIZE)
        if self.geo:
            self.bounds = result['bounds']
        self._loaded_level = result['level']
        self._fully_loaded = True

    def _read_overview_metadata(self, src) -> None:
        """Read pyramid/overview metadata from an open rasterio dataset.

        Populates ``self._overviews`` with the decimation factors reported by
        ``src.overviews(1)`` (e.g. ``[2, 4, 8, 16, 32, 64]``) and
        ``self._src_level_dims`` with the (width, height) of each level. Both
        are left empty when the file has no overviews.
        """
        try:
            factors = list(src.overviews(1))
        except Exception:
            factors = []
        self._overviews = factors
        self._overviews_known = True
        self._src_level_dims = [
            (max(1, src.width // f), max(1, src.height // f)) for f in factors
        ]
        if factors:
            debug(f"pyramid {Path(self.file_path).name}: "
                  f"overviews={factors} level_dims={self._src_level_dims}")

    @staticmethod
    def _checkpoint(cancel_check):
        """Abandon the load here if it has been cancelled meanwhile."""
        if cancel_check is not None and cancel_check():
            raise LoadCancelled()

    def _load_and_reproject(self, level: int = 1, cancel_check=None):
        """Load GeoTIFF and reproject to Web Mercator at the given overview level.

        Args:
            level: Overview decimation factor (1 = full resolution). Source
                pixels are read from the matching pyramid level via a decimated
                ``out_shape`` so the full image is never decoded when zoomed out.
        """
        with gdal_config.opened(self.file_path) as src:
            # Store original image info for coordinate transforms
            self._src_crs = src.crs
            self._src_transform = src.transform
            self._src_width = src.width
            self._src_height = src.height
            self._read_overview_metadata(src)

            if src.crs is None:
                raise ValueError(
                    f"No CRS found in '{self.file_path}'. "
                    "The file may not be a valid GeoTIFF."
                )

            level = max(1, level)

            dst_crs = self._dst_crs
            same_grid = self._same_grid_as(src)
            if same_grid:
                # No reprojection: the source grid is the scene grid, so the
                # full-resolution "reprojected" grid is the source's own.
                transform = src.transform
                width, height = src.width, src.height
                self._full_grid = (transform, width, height)
                self._full_width, self._full_height = width, height
            elif self._full_grid is not None:
                # Already known - from this layer's own first geo load, or
                # handed over in the header by the live layer. The same
                # arithmetic on the same bounds gives the same answer.
                transform, width, height = self._full_grid
                self._full_width = width
                self._full_height = height
            else:
                transform, width, height = calculate_default_transform(
                    src.crs, dst_crs, src.width, src.height, *src.bounds
                )
                # As in _load_bounds_only: a layer that reached here with
                # no grid from a header has not been asked yet (hunt M5).
                grid = _grid_across_180(
                    transform.a * width, dst_crs, src.crs, src.transform,
                    src.width, src.height)
                if grid is not None:
                    self._wraps = True
                    transform, width, height = grid
                # Remember the full-resolution grid (used for overview level
                # selection, and to spare the next load this call) before
                # reducing for this level.
                self._full_grid = (transform, width, height)
                self._full_width = width
                self._full_height = height

            # Hard floor on memory, applied here rather than only where the
            # level is chosen: a non-lazy layer loads straight from __init__ at
            # level 1, so a very large image would otherwise allocate itself
            # whole before any level selection ran. Cheap to do now - the
            # transform above is arithmetic on the bounds, not a read.
            budgeted = self.budget_level(level)
            if budgeted != level:
                debug(f"memory cap: {Path(self.file_path).name} level {level} "
                      f"needs {self.level_pixel_count(level) / 1e6:.0f} MP; "
                      f"loading at 1/{budgeted} instead")
                level = budgeted

            # Decimated source read shape (served from the nearest overview),
            # and the source transform scaled to match that read shape.
            rd_w = max(1, src.width // level)
            rd_h = max(1, src.height // level)
            src_read_transform = src.transform * src.transform.scale(
                src.width / rd_w, src.height / rd_h)

            if same_grid:
                # The destination IS the decimated source read: same shape,
                # same affine. Every reproject below becomes an assignment.
                transform = src_read_transform
                width, height = rd_w, rd_h
            elif level > 1 and self._wraps:
                # The full grid's own corner and extent, coarser: asked
                # for dst_width and dst_height GDAL would wrap the grid
                # round the world again (hunt M5).
                transform, width, height = scaled_grid(
                    (transform, width, height), level)
            elif level > 1:
                dst_w = max(1, width // level)
                dst_h = max(1, height // level)
                transform, width, height = calculate_default_transform(
                    src.crs, dst_crs, src.width, src.height, *src.bounds,
                    dst_width=dst_w, dst_height=dst_h
                )

            # Optimization: reproject band 1 as float32 to detect nodata/padding,
            # then reproject remaining bands directly as uint8 (faster, less memory).
            # Padding areas are identical for all bands after reprojection.

            # Per-file display stretch: None for uint8; for float or 16-bit
            # imagery the same mapping the snippets use (percentiles 2-98
            # unless the group's Display Settings say otherwise), so the
            # canvas and every snippet view agree. Without it the clip
            # below rendered e.g. negative-dB float32 sonar as solid black.
            band_scaling = cached_band_scaling(src, self.display.stretch)

            band = paletted_band(self.display, src)
            if band is not None:
                # The file's own colour table (Display Settings): the
                # index band, reprojected nearest - an index is a
                # category, not a quantity - then each value's colour.
                self._checkpoint(cancel_check)
                src_values = src.read(band, out_shape=(rd_h, rd_w))
                empty = no_data(src, src_values, [band])
                src_values = src_values.astype(np.float32)
                if empty is not None:
                    src_values[empty] = np.nan
                del empty
                if same_grid:
                    dst_values = src_values
                else:
                    dst_values = np.full((height, width), np.nan,
                                         dtype=np.float32)
                    reproject(
                        source=src_values,
                        destination=dst_values,
                        src_transform=src_read_transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=dst_crs,
                        resampling=Resampling.nearest,
                        src_nodata=np.nan,
                        dst_nodata=np.nan,
                        num_threads=gdal_config.WARP_THREADS
                    )
                del src_values
                nodata_mask = np.isnan(dst_values)
                coloured = palette_rgb(dst_values, colour_table(src, band))
                del dst_values
                r, g, b = (coloured[:, :, 0], coloured[:, :, 1],
                           coloured[:, :, 2])
            else:
                # Band 1: reproject as float32 to detect nodata
                self._checkpoint(cancel_check)
                # The bands drawn as red, green and blue (Display Settings);
                # by default the file's first three, or its only one.
                chosen = self.display.source_bands(src.count)
                first = chosen[0]
                extra = [b for b in dict.fromkeys(chosen) if b != first]
                # No data is told of a pixel, not of the first band drawn
                # (snippets.no_data; hunt M6, 2.10.2): that band alone at
                # the nodata value used to cut a hole in the picture.
                # Where it is told from the bands' values the others are
                # read before the first is warped; otherwise - the
                # ordinary file - one at a time, as they always were.
                # Each is told as it is read and held as the bytes it
                # will be warped from, not raw (retest pixels R2, 2.10.3):
                # every band held raw put a fifth to a half on the peak.
                held = {}
                told = NoDataByBand(src) if told_from_bands(src) else None
                if told is not None:
                    for i in extra:
                        self._checkpoint(cancel_check)
                        raw = src.read(i, out_shape=(rd_h, rd_w))
                        told.add(i, raw)
                        raw = apply_band_stretch(raw, band_scaling, i - 1)
                        if raw.dtype != np.uint8:
                            # A NaN casts to no byte in particular: it is
                            # no data, zeroed below.
                            with np.errstate(invalid="ignore"):
                                raw = np.clip(raw, 0, 255).astype(np.uint8)
                        held[i] = raw
                        del raw
                src_band1 = src.read(first, out_shape=(rd_h, rd_w))
                if told is None:
                    empty = no_data(src, [src_band1], [first])
                else:
                    told.add(first, src_band1)
                    empty = told.result()
                    del told
                    if empty is not None:
                        for plane in held.values():
                            plane[empty] = 0        # as the loop below would
                src_band1 = src_band1.astype(np.float32)
                if empty is not None:
                    src_band1[empty] = np.nan
                if held:
                    empty = None    # every band still to warp is marked
                src_band1 = apply_band_stretch(src_band1, band_scaling, first - 1)

                self._checkpoint(cancel_check)
                if same_grid:
                    dst_band1 = src_band1
                else:
                    dst_band1 = np.full((height, width), np.nan, dtype=np.float32)
                    reproject(
                        source=src_band1,
                        destination=dst_band1,
                        src_transform=src_read_transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=dst_crs,
                        resampling=Resampling.bilinear,
                        src_nodata=np.nan,
                        dst_nodata=np.nan,
                        num_threads=gdal_config.WARP_THREADS
                    )
                # ~4 bytes/px of source float32 with no further use; at the
                # 150 MP budget that is ~600 MB held across the whole of the
                # rest of this function unless dropped now.
                del src_band1

                # The mask of what is drawn, off the first band: NaN where
                # no pixel with data reached - the padding, the same for
                # all bands, and the pixels marked above.
                nodata_mask = np.isnan(dst_band1)

                # Convert band 1 to uint8 - in place: two float copies of
                # the frame were the peak of the load (retest pixels R2).
                np.nan_to_num(dst_band1, copy=False, nan=0.0)
                np.clip(dst_band1, 0, 255, out=dst_band1)
                band1_uint8 = dst_band1.astype(np.uint8)
                del dst_band1  # Free memory

                # Reproject remaining bands directly as uint8 (faster)
                planes = {first: band1_uint8}
                if extra:
                    for i in extra:
                        self._checkpoint(cancel_check)
                        src_band = held.pop(i, None)
                        if src_band is None:    # held: stretched, bytes
                            src_band = apply_band_stretch(
                                src.read(i, out_shape=(rd_h, rd_w)),
                                band_scaling, i - 1)
                        # The pixels without data (told from the raw
                        # values, before the stretch maps a sentinel like
                        # any other) are zeroed - 0 is the uint8
                        # reproject's nodata - ahead of the byte
                        # conversion, which has no answer for a NaN.
                        if empty is not None:
                            src_band[empty] = 0
                        if src_band.dtype != np.uint8:
                            src_band = np.clip(src_band, 0, 255).astype(np.uint8)

                        if same_grid:
                            dst_band = src_band
                        else:
                            dst_band = np.zeros((height, width), dtype=np.uint8)
                            reproject(
                                source=src_band,
                                destination=dst_band,
                                src_transform=src_read_transform,
                                src_crs=src.crs,
                                dst_transform=transform,
                                dst_crs=dst_crs,
                                resampling=Resampling.bilinear,
                                src_nodata=0,
                                dst_nodata=0,
                                num_threads=gdal_config.WARP_THREADS
                            )
                        planes[i] = dst_band

                r, g, b = (planes[c] for c in chosen)

            # Build RGBA array
            rgba_full = np.zeros((height, width, 4), dtype=np.uint8)
            rgba_full[:, :, 0] = r
            rgba_full[:, :, 1] = g
            rgba_full[:, :, 2] = b
            # Set alpha to 0 for nodata/padded pixels, 255 for valid pixels.
            # Written into the slice directly: np.where(mask, 0, 255) built a
            # full-frame default-int array first - 8 bytes per pixel, 1.2 GB
            # at the 150 MP budget - only to throw it away after one astype.
            rgba_full[:, :, 3] = 255
            rgba_full[:, :, 3][nodata_mask] = 0

            self._rgba_data = rgba_full
            self._data_fraction = data_fraction(rgba_full)

            # Store bounds in Web Mercator
            self.bounds = rasterio.transform.array_bounds(
                height, width, transform)
            west, south, east, north = self.bounds

            # Calculate tile grid
            self._width = width
            self._height = height
            self._n_tiles_x = math.ceil(width / TILE_SIZE)
            self._n_tiles_y = math.ceil(height / TILE_SIZE)
            self._loaded_level = level

    def _load_pixel_bounds_only(self):
        """Load only dimensions for a non-georeferenced image (no CRS/reprojection).

        Bounds are set later by the canvas layout manager via set_pixel_bounds().
        """
        with gdal_config.opened(self.file_path) as src:
            self._src_width = src.width
            self._src_height = src.height
            # Capture georeferencing if present so a clicked pixel can still be
            # mapped to lat/lon while the image is displayed raw (waterfall).
            self._src_crs = _usable_crs(src.crs)
            self._src_transform = src.transform
            self._read_overview_metadata(src)

            width = src.width
            height = src.height

            self._full_width = width
            self._full_height = height
            self._width = width
            self._height = height
            self._n_tiles_x = math.ceil(width / TILE_SIZE)
            self._n_tiles_y = math.ceil(height / TILE_SIZE)

            # Bounds will be assigned by the pixel zone layout manager
            # Use placeholder bounds at origin; will be overwritten
            self.bounds = (0, 0, width, height)

    def _load_pixel_data(self, level: int = 1, cancel_check=None):
        """Load a non-georeferenced image directly as pixel data (no reprojection).

        Args:
            level: Overview decimation factor (1 = full resolution). Pixels are
                read at a decimated ``out_shape`` served from the matching
                pyramid level.
        """
        # Preserve bounds if already assigned by set_pixel_bounds()
        saved_bounds = self.bounds

        with gdal_config.opened(self.file_path) as src:
            self._src_width = src.width
            self._src_height = src.height
            # Keep any georeferencing so pixel -> lat/lon works in waterfall mode.
            self._src_crs = _usable_crs(src.crs)
            self._src_transform = src.transform
            self._read_overview_metadata(src)

            self._full_width = src.width
            self._full_height = src.height

            level = max(1, level)
            # Same memory floor as the georeferenced path: a raw image large
            # enough to exhaust memory is decimated rather than read whole.
            budgeted = self.budget_level(level)
            if budgeted != level:
                debug(f"memory cap: {Path(self.file_path).name} level {level} "
                      f"needs {self.level_pixel_count(level) / 1e6:.0f} MP; "
                      f"loading at 1/{budgeted} instead")
                level = budgeted
            width = max(1, src.width // level)
            height = max(1, src.height // level)

            band_scaling = cached_band_scaling(src, self.display.stretch)
            self._checkpoint(cancel_check)
            band = paletted_band(self.display, src)
            if band is not None:
                # The file's own colour table: each value's colour.
                values = src.read(band, out_shape=(height, width))
                empty = no_data(src, values, [band])
                values = values.astype(np.float32)
                if empty is not None:
                    values[empty] = np.nan
                coloured = palette_rgb(values, colour_table(src, band))
                del values
                r, g, b = (coloured[:, :, 0], coloured[:, :, 1],
                           coloured[:, :, 2])
            else:
                chosen = self.display.source_bands(src.count)
                first = chosen[0]
                band1 = src.read(first, out_shape=(height, width))
                # Nodata read from the RAW band, before the stretch maps it to
                # some ordinary-looking value. The geo path and the detail
                # tiles have always turned nodata into transparency; this one
                # painted it opaque - and for NaN it painted an undefined byte,
                # so a swath exterior that is invisible on the map showed up as
                # a black block in waterfall. Told of a pixel, not of the
                # first band drawn (snippets.no_data; hunt M6, 2.10.2):
                # where it is told from the bands' values each band is
                # told as it is read, and kept only as the bytes drawn
                # (retest pixels R2, 2.10.3) - nothing is held raw.
                told = NoDataByBand(src) if told_from_bands(src) else None
                if told is None:
                    empty = no_data(src, [band1], [first])
                else:
                    told.add(first, band1)
                # _as_uint8 skips the copy for an already-uint8 read; nearly
                # all supported imagery is uint8.
                planes = {first: _as_uint8(band1, band_scaling, first - 1)}
                del band1
                for index in dict.fromkeys(chosen):
                    if index not in planes:
                        self._checkpoint(cancel_check)
                        raw = src.read(index, out_shape=(height, width))
                        if told is not None:
                            told.add(index, raw)
                        planes[index] = _as_uint8(
                            raw, band_scaling, index - 1)
                        del raw
                if told is not None:
                    empty = told.result()
                    del told
                r, g, b = (planes[c] for c in chosen)

            rgba = np.zeros((height, width, 4), dtype=np.uint8)
            rgba[:, :, 0] = r
            rgba[:, :, 1] = g
            rgba[:, :, 2] = b
            rgba[:, :, 3] = 255
            if empty is not None and empty.any():
                rgba[:, :, 3][empty] = 0

            self._rgba_data = rgba
            self._data_fraction = data_fraction(rgba)
            self._width = width
            self._height = height
            self._n_tiles_x = math.ceil(width / TILE_SIZE)
            self._n_tiles_y = math.ceil(height / TILE_SIZE)
            self._loaded_level = level

            # Restore bounds if they were already set (by set_pixel_bounds)
            if saved_bounds and saved_bounds != (0, 0, width, height):
                self.bounds = saved_bounds
            else:
                self.bounds = (0, 0, width, height)

    def set_pixel_bounds(self, origin_x: float, origin_y: float):
        """Set the bounds for a non-georeferenced layer at the given origin.

        Places the image so that its top-left corner is at (origin_x, origin_y)
        in scene coordinates, scaled by PIXEL_ZONE_SCALE.
        """
        w = self._width * PIXEL_ZONE_SCALE
        h = self._height * PIXEL_ZONE_SCALE
        self.bounds = (origin_x, origin_y, origin_x + w, origin_y + h)

    def get_tile_bounds(self,
                        tx: int,
                        ty: int) -> tuple[int,
                                          int,
                                          int,
                                          int,
                                          float,
                                          float,
                                          float,
                                          float]:
        """Get pixel and world bounds for a tile.

        Returns (px_left, px_top, px_right, px_bottom, world_west, world_south, world_east, world_north)
        """
        west, south, east, north = self.bounds

        # Pixel bounds
        px_left = tx * TILE_SIZE
        px_top = ty * TILE_SIZE
        px_right = min((tx + 1) * TILE_SIZE, self._width)
        px_bottom = min((ty + 1) * TILE_SIZE, self._height)

        # Calculate world coords per pixel
        world_per_pixel_x = (east - west) / self._width
        world_per_pixel_y = (north - south) / self._height

        # World bounds based on actual pixel bounds
        tile_west = west + px_left * world_per_pixel_x
        tile_east = west + px_right * world_per_pixel_x
        tile_north = north - px_top * world_per_pixel_y
        tile_south = north - px_bottom * world_per_pixel_y

        return px_left, px_top, px_right, px_bottom, tile_west, tile_south, tile_east, tile_north

    def get_visible_tile_indices(
            self, view_bounds: tuple[float, float, float, float]) -> list[tuple[int, int]]:
        """Get list of tile indices that intersect with the view bounds.

        Args:
            view_bounds: (west, south, east, north) in Web Mercator

        Returns:
            List of (tx, ty) tile indices. Uses O(1) calculation instead of iterating all tiles.
        """
        view_west, view_south, view_east, view_north = view_bounds
        layer_west, layer_south, layer_east, layer_north = self.bounds

        # Check if view intersects layer at all
        if (view_east < layer_west or view_west > layer_east or
                view_north < layer_south or view_south > layer_north):
            return []

        # Clamp view bounds to layer bounds
        clamped_west = max(view_west, layer_west)
        clamped_east = min(view_east, layer_east)
        clamped_south = max(view_south, layer_south)
        clamped_north = min(view_north, layer_north)

        # Convert world coordinates to pixel coordinates first, then derive
        # tile indices.  This is consistent with get_tile_bounds() which
        # computes tile world extents from pixel bounds.  Using the old
        # _tile_world_width/_tile_world_height (uniform world-space division)
        # caused mismatches for edge tiles whose pixel count is smaller than
        # TILE_SIZE.
        world_per_pixel_x = (layer_east - layer_west) / self._width
        world_per_pixel_y = (layer_north - layer_south) / self._height

        # Pixel coordinates corresponding to clamped view edges
        px_left = (clamped_west - layer_west) / world_per_pixel_x
        px_right = (clamped_east - layer_west) / world_per_pixel_x
        px_top = (layer_north - clamped_north) / world_per_pixel_y
        px_bottom = (layer_north - clamped_south) / world_per_pixel_y

        # Tile indices from pixel coordinates
        tx_min = max(0, int(px_left / TILE_SIZE))
        tx_max = min(self._n_tiles_x - 1, int(px_right / TILE_SIZE))
        ty_min = max(0, int(px_top / TILE_SIZE))
        ty_max = min(self._n_tiles_y - 1, int(px_bottom / TILE_SIZE))

        return [(tx, ty) for ty in range(ty_min, ty_max + 1)
                for tx in range(tx_min, tx_max + 1)]

    def create_tile_pixmap(self, tx: int, ty: int) -> QPixmap | None:
        """Create a QPixmap for a specific tile.

        Returns None if pixel data isn't loaded yet: loading is done off the UI
        thread by the canvas LOD scheduler, and tiles are (re)built once the
        data has been applied, so this must never block on a load.
        """
        if self._rgba_data is None:
            return None

        px_left, px_top, px_right, px_bottom, _, _, _, _ = self.get_tile_bounds(
            tx, ty)

        height = px_bottom - px_top
        width = px_right - px_left

        if height == 0 or width == 0:
            return None

        # Build a QImage that points directly at the slice within _rgba_data
        # without copying. The slice is non-contiguous (its rows are spaced by
        # the parent array's full row stride), so we tell QImage the actual
        # row stride via `bytesPerLine`. The parent buffer has enough bytes;
        # numpy's slice memoryview reports a smaller nbytes and would be
        # rejected, so we wrap the raw address with sip.voidptr instead.
        # QPixmap.fromImage() immediately deep-copies into Qt's native pixmap
        # format, so the numpy buffer only needs to outlive that single call
        # (self._rgba_data does).
        tile_view = self._rgba_data[px_top:px_bottom, px_left:px_right]
        lut = self.display.lut()
        if lut is not None:
            # Display Settings' brightness, contrast and gamma: applied
            # here, to the tile being drawn, so a slider redraws the tiles
            # without reading the file again.
            adjusted = apply_lut(tile_view, lut)
            image = QImage(adjusted.data, width, height, 4 * width,
                           QImage.Format_RGBA8888)
            return QPixmap.fromImage(image)
        bytes_per_line = self._rgba_data.strides[0]
        ptr = sip.voidptr(tile_view.ctypes.data)
        image = QImage(
            ptr,
            width,
            height,
            bytes_per_line,
            QImage.Format_RGBA8888
        )
        return QPixmap.fromImage(image)

    def set_visibility(self, visible: bool):
        """Set visibility for all tiles."""
        self.visible = visible
        for item in self.tiles.values():
            item.setVisible(visible)
        for item in self.detail_tiles.values():
            item.setVisible(visible)

    def set_z_value(self, z: float):
        """Set z-value for all tiles, keeping detail above the coarse ones."""
        self.z_value = z
        for item in self.tiles.values():
            item.setZValue(z)
        for item in self.detail_tiles.values():
            item.setZValue(z + 0.5)

    def free_data(self, scene: QGraphicsScene | None = None):
        """Release pixel data from memory, keeping bounds and metadata.

        Removes rendered tiles from the scene and frees the RGBA array.
        The layer can be reloaded later via ensure_loaded(), and that
        reload is allowed to try again even if the last one failed.
        """
        self._load_failed = None
        self._failed_tiles.clear()
        if scene is not None:
            for item in self.tiles.values():
                scene.removeItem(item)
            self.tiles.clear()
            for item in self.detail_tiles.values():
                scene.removeItem(item)
            self.detail_tiles.clear()
        self._rgba_data = None
        # _data_fraction is kept: where the data lies does not change when
        # memory is let go, and a cycle coming back to this image frames
        # its data at once rather than the raster first. The next picture
        # measures it again.
        self._fully_loaded = False

    def remove_from_scene(self, scene: QGraphicsScene):
        """Remove all tiles from the scene."""
        for item in self.tiles.values():
            scene.removeItem(item)
        self.tiles.clear()
        for item in self.detail_tiles.values():
            scene.removeItem(item)
        self.detail_tiles.clear()

    def frame_bounds(self) -> "tuple | None":
        """(west, south, east, north) to frame the layer by: the rectangle
        of its data once a picture has shown where that is
        (data_fraction), else its bounds. The fractions go with the
        picture, so the frame follows the layer wherever it is laid out
        (the waterfall's stack, the far side of 180 degrees)."""
        if self.bounds is None:
            return None
        fraction = self._data_fraction
        if fraction is None:
            return self.bounds
        west, south, east, north = self.bounds
        width, height = east - west, north - south
        left, top, right, bottom = fraction
        return (west + left * width, north - bottom * height,
                west + right * width, north - top * height)

    def data_at(self, x: float, y: float) -> "bool | None":
        """Whether the picture holds data at world (x, y) - as drawn,
        nodata transparent - or None when there is no picture to ask
        (2.10.8: a cycle stops only at objects on an image's data)."""
        rgba = self._rgba_data
        if rgba is None or self.bounds is None or rgba.ndim != 3:
            return None
        west, south, east, north = self.bounds
        if not (west <= x <= east and south <= y <= north):
            return False
        height, width = rgba.shape[:2]
        col = min(int((x - west) / max(east - west, 1e-12) * width),
                  width - 1)
        row = min(int((north - y) / max(north - south, 1e-12) * height),
                  height - 1)
        return bool(rgba[row, col, 3] > 0) if rgba.shape[2] >= 4 else True

    def contains_point(self, easting: float, northing: float) -> bool:
        """Check if a point (in Web Mercator) is within this layer's bounds."""
        if self.bounds is None:
            return False
        west, south, east, north = self.bounds
        return west <= easting <= east and south <= northing <= north

    def get_center(self) -> tuple[float, float]:
        """Get the center point of this layer in Web Mercator coordinates."""
        if self.bounds is None:
            return (0, 0)
        west, south, east, north = self.bounds
        return ((west + east) / 2, (south + north) / 2)

    def distance_to_center(self, easting: float, northing: float) -> float:
        """Calculate distance from a point to this layer's center."""
        cx, cy = self.get_center()
        return math.sqrt((easting - cx) ** 2 + (northing - cy) ** 2)

    def _get_wgs84_to_native_transformer(self) -> Transformer:
        """Return a cached WGS84 -> native CRS transformer, building it on first use.

        Cached for the lifetime of the layer (rebuilt only if the source CRS
        changes, which should not happen after load).
        """
        if (self._wgs84_to_native_transformer is None
                or self._wgs84_to_native_crs is not self._src_crs):
            # always_xy=True makes input/output (lon, lat) / (x, y) consistent
            self._wgs84_to_native_transformer = Transformer.from_crs(
                4326, self._src_crs, always_xy=True
            )
            self._wgs84_to_native_crs = self._src_crs
        return self._wgs84_to_native_transformer

    def latlon_to_pixel(self, lon: float, lat: float) -> tuple[float, float]:
        """Convert WGS84 lat/lon to pixel coordinates in the original image.

        Args:
            lon: Longitude in degrees (WGS84)
            lat: Latitude in degrees (WGS84)

        Returns:
            Tuple of (pixel_x, pixel_y) where pixel_x is column and pixel_y is row.
            Values are floats for sub-pixel precision.
        """
        # Transform from WGS84 to the image's native CRS using a cached transformer
        transformer = self._get_wgs84_to_native_transformer()
        x_native, y_native = transformer.transform(lon, lat)
        if self._wraps:
            # As the file writes that longitude (hunt M5; see own_x).
            x_native = own_x(self._src_crs, self._src_transform,
                             self._src_width, self._src_height, x_native)

        # Use inverse of geotransform to get pixel coordinates
        # ~transform gives the inverse transform
        col, row = ~self._src_transform * (x_native, y_native)

        return (col, row)

    def _get_native_to_wgs84_transformer(self) -> Transformer:
        """Cached transformer from the source CRS to WGS84 (lon/lat)."""
        if (self._native_to_wgs84_transformer is None
                or self._native_to_wgs84_crs is not self._src_crs):
            self._native_to_wgs84_transformer = Transformer.from_crs(
                self._src_crs, 4326, always_xy=True)
            self._native_to_wgs84_crs = self._src_crs
        return self._native_to_wgs84_transformer

    def pixel_to_latlon(self, px: float, py: float) -> "tuple[float, float] | None":
        """Convert a source pixel (col, row) to WGS84 (lon, lat).

        Returns None when the image has no georeferencing (a plain raster), in
        which case a pixel has no meaningful lat/lon.
        """
        if self._src_transform is None or self._src_crs is None:
            return None
        x_native, y_native = self._src_transform * (px, py)
        lon, lat = self._get_native_to_wgs84_transformer().transform(
            x_native, y_native)
        if self._wraps and not -180.0 <= lon <= 180.0:
            # A geographic file written past 180 degrees says 180.01:
            # the same meridian, within -180..180 (hunt M5).
            lon = (lon + 180.0) % 360.0 - 180.0
        return (lon, lat)

    def scene_to_pixel(self, easting: float, northing: float) -> tuple[float, float]:
        """Convert scene coordinates to pixel coordinates for non-geo layers.

        Scene units are scaled by PIXEL_ZONE_SCALE relative to source pixels.
        Pixel Y=0 is the top of the image (north), increasing downward.
        """
        if self.bounds is None:
            return (0, 0)
        west, _, _, north = self.bounds
        pixel_x = (easting - west) / PIXEL_ZONE_SCALE
        pixel_y = (north - northing) / PIXEL_ZONE_SCALE
        return (pixel_x, pixel_y)


class AsyncFileLoader(QObject):
    """Worker object for loading GeoTIFF files asynchronously in a background thread.

    Emits signals as files are loaded, allowing the UI to update progressively.
    """

    # Emitted when a file is successfully loaded: (file_path, layer_data_dict)
    file_loaded = pyqtSignal(str, dict)

    # Emitted when a file fails to load: (file_path, error_message)
    file_error = pyqtSignal(str, str)

    # Emitted when a batch of files is complete: (loaded_count, error_count)
    batch_complete = pyqtSignal(int, int)

    # Emitted instead of batch_complete when the batch was cancelled, so a
    # superseded loader can never look like a finished one.
    cancelled = pyqtSignal()

    # Emitted periodically during loading: (files_processed, total_files)
    progress_update = pyqtSignal(int, int)

    def __init__(self):
        """Initialize the loader with an empty file queue and no cancellation."""
        super().__init__()
        # (file_path, group_path)
        self._files_to_load: list[tuple[str, str]] = []
        self._cancelled = False
        self._assume_no_sidecars = False

    def set_files(self, files: list[tuple[str, str]],
                  assume_no_sidecars: bool = False):
        """Set the list of files to load.

        Args:
            files: List of (file_path, group_path) tuples
            assume_no_sidecars: The caller scanned the directory and saw no
                sidecar files (.tfw/.ovr/.aux.xml/...), so GDAL's per-open
                directory listing can be skipped - it exists only to find
                them, and costs almost half of a header open. Never set it
                for files whose folders were not scanned.
        """
        self._files_to_load = files
        self._cancelled = False
        self._assume_no_sidecars = assume_no_sidecars

    def cancel(self):
        """Cancel the loading operation."""
        self._cancelled = True

    def process(self):
        """Process all files in the queue. Run this in a worker thread."""
        loaded_count = 0
        error_count = 0
        total = len(self._files_to_load)

        env_options = {}
        if self._assume_no_sidecars:
            env_options["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
        with rasterio.Env(**env_options):
            loaded_count, error_count = self._process_files(total)

        if self._cancelled:
            # A cancelled loader must go quiet. Its batch_complete used to
            # arrive after the replacement loader had started, and the slot
            # then wait()ed on the NEW loader - freezing the window for the
            # whole second batch and running the completion handlers twice.
            self.cancelled.emit()
            return
        self.batch_complete.emit(loaded_count, error_count)

    def _process_files(self, total: int) -> tuple:
        loaded_count = 0
        error_count = 0
        for i, (file_path, group_path) in enumerate(self._files_to_load):
            if self._cancelled:
                break

            try:
                with rasterio.open(file_path) as src:
                    src_crs = src.crs
                    # A CRS with no path to the scene: a plain picture,
                    # as a file with no CRS is (hunt M4, 2.10.2). The
                    # WKT names the CRS here and for the estimate below,
                    # which asked for it itself: one ask, as before.
                    crs_wkt = src_crs.to_wkt() if src_crs is not None else None
                    local_crs = (src_crs is not None
                                 and not crs_placeable(src_crs, crs_wkt))
                    if local_crs:
                        src_crs = None
                    src_transform = src.transform
                    src_width = src.width
                    src_height = src.height
                    # The UI thread builds the layer from this dict without
                    # reopening the file, so it needs the pyramid factors too.
                    try:
                        overviews = list(src.overviews(1))
                    except Exception:
                        overviews = []

                    full_grid = None
                    if src_crs is not None:
                        # The cheap boundary-sampled estimate first (the
                        # same provisional bounds a fast project load uses;
                        # the first display recomputes exact values). The
                        # full calculate_default_transform costs ~2ms per
                        # image - half of what made a 13k directory load
                        # take a minute.
                        est = None
                        try:
                            est = _scene_grid_estimate(
                                src.crs, src.transform,
                                src.width, src.height, src_key=crs_wkt)
                        except Exception:
                            est = None
                        if est is not None:
                            bounds, width, height = est
                        else:
                            transform, width, height = \
                                calculate_default_transform(
                                    src.crs, WEB_MERCATOR,
                                    src.width, src.height, *src.bounds)
                            bounds = rasterio.transform.array_bounds(
                                height, width, transform)
                        # Wider than half the world: across the 180
                        # degree meridian, perhaps (TiledLayer._wraps).
                        full_grid = _grid_across_180(
                            bounds[2] - bounds[0], WEB_MERCATOR, src.crs,
                            src.transform, src.width, src.height)
                        if full_grid is not None:
                            bounds, width, height = _grid_extent(full_grid)
                        geo = True
                    else:
                        width = src.width
                        height = src.height
                        bounds = (0, 0, width, height)
                        geo = False

                # Emit the loaded data
                layer_data = {
                    'file_path': file_path,
                    'group_path': group_path,
                    'bounds': bounds,
                    'width': width,
                    'height': height,
                    'src_crs': src_crs,
                    'src_transform': src_transform,
                    'src_width': src_width,
                    'src_height': src_height,
                    'overviews': overviews,
                    'geo': geo,
                    'local_crs': local_crs,
                    'full_grid': full_grid,
                    'wraps': full_grid is not None,
                }
                self.file_loaded.emit(file_path, layer_data)
                loaded_count += 1

            except Exception as e:
                self.file_error.emit(file_path, str(e))
                error_count += 1

            # Emit progress every 10 files or at the end
            if (i + 1) % 10 == 0 or i == total - 1:
                self.progress_update.emit(i + 1, total)

        return loaded_count, error_count


# The WKT of a CRS -> can imagery in it be placed in the scene?
_placeable_crs: dict = {}


def crs_placeable(crs, wkt=None) -> bool:
    """Has this CRS a transformation to the scene?

    A LOCAL_CS / engineering CRS - the site grid a photogrammetry or
    sonar package writes - has none, and none to latitude and longitude
    either. Every route that adds an image asks here, and adds such a
    file as a plain picture, the way a file without a CRS is added. It
    used to be sent down the georeferenced path because it HAS a CRS;
    the transform raised there, and the image was dropped without a word
    (bug hunt 2026-11-16 M4, 2.10.2).

    Answered once per CRS and kept: finding out means building a
    transformer, milliseconds each. ``wkt`` is the CRS's WKT, for a
    caller that already holds it.

    For the UI thread and the directory loader's thread only, like
    every other use of pyproj here: on a thread of a QThreadPool - where
    a level load or a tile read runs - pyproj takes the process down
    with an access violation. A load asks _usable_crs instead.
    """
    if crs is None:
        return False
    if wkt is None:
        wkt = crs.to_wkt()
    known = _placeable_crs.get(wkt)
    if known is None:
        try:
            Transformer.from_crs(crs, WEB_MERCATOR, always_xy=True)
            known = True
        except Exception:      # noqa: BLE001 - pyproj's ProjError, CRSError
            known = False
        _placeable_crs[wkt] = known
    return known


def _usable_crs(crs):
    """``crs`` for a layer shown as raw pixels - or None for one already
    found to have no path to the map (crs_placeable), so that the picture
    is a plain one everywhere: asked for a pixel's latitude and
    longitude, such a CRS raised (hunt M4, 2.10.2).

    The answer is looked up, never worked out: a load runs on a pool
    thread, where pyproj must not be used. Whatever adds a raw-pixel
    layer asks crs_placeable on the UI thread first
    (MapCanvas.add_pixel_layer does), so it is here to be found.
    """
    if crs is not None and _placeable_crs.get(crs.to_wkt()) is False:
        return None
    return crs


# Cached per-CRS transformers for the metadata bounds estimate: one
# project's (or directory's) images overwhelmingly share a CRS, and
# Transformer construction is the expensive part of the computation.
_stored_meta_transformers: dict = {}
_WEB_MERCATOR_WKT = WEB_MERCATOR.to_wkt()


def _scene_grid_estimate(src_crs, src_transform,
                         src_width: int, src_height: int, dst_crs=None,
                         src_key=None):
    """Estimated scene-projection (bounds, width, height) for a source grid.

    A sampling of the source boundary transformed through a cached
    transformer: sub-metre of rasterio's calculate_default_transform at a
    tiny fraction of its cost (~0.03ms vs ~2.2ms per image), and
    provisional either way - the first real load recomputes the exact
    values (apply_level_result overwrites them). Returns None when the
    CRS cannot be transformed finitely; the caller falls back to the
    full computation.

    ``src_key`` is anything that names the source CRS cheaply - the EPSG
    code or the WKT the caller already holds; without one the WKT is
    asked for (0.1 ms). The cache used to be keyed on ``to_epsg()``,
    which for a CRS with no code searches the whole PROJ database to say
    so: 37 ms per image, eight minutes to open 13,000 images on a local
    grid.
    """
    dst_crs = dst_crs if dst_crs is not None else WEB_MERCATOR
    if src_crs == dst_crs:
        # Already in the scene's projection: its own grid is the answer,
        # exactly, with nothing to estimate.
        return (rasterio.transform.array_bounds(
            src_height, src_width, src_transform), src_width, src_height)
    if src_key is None:
        src_key = src_crs.to_wkt()
    key = (src_key, _WEB_MERCATOR_WKT if dst_crs is WEB_MERCATOR
           else dst_crs.to_wkt())
    transformer = _stored_meta_transformers.get(key)
    if transformer is None:
        transformer = Transformer.from_crs(
            src_crs, dst_crs, always_xy=True)
        _stored_meta_transformers[key] = transformer

    left, bottom, right, top = rasterio.transform.array_bounds(
        src_height, src_width, src_transform)
    xs = np.linspace(left, right, 6)
    ys = np.linspace(bottom, top, 6)
    edge_x = np.concatenate(
        [xs, xs, np.full(6, left), np.full(6, right)])
    edge_y = np.concatenate(
        [np.full(6, bottom), np.full(6, top), ys, ys])
    gx, gy = transformer.transform(edge_x, edge_y)
    if not (np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))):
        return None
    west, east = float(np.min(gx)), float(np.max(gx))
    south, north = float(np.min(gy)), float(np.max(gy))
    if east <= west or north <= south:
        return None
    # Split the source pixel count by the projected aspect ratio.
    aspect = (east - west) / (north - south)
    width = max(1, round((src_width * src_height * aspect) ** 0.5))
    height = max(1, round(width / aspect))
    return (west, south, east, north), width, height


# The source boundary as _wrapped_scene_grid walks it: 21 points to an
# edge (GDAL's own count), as fractions of the width and of the height,
# round the ring from pixel (0, 0). Point 41 is the opposite corner.
_RING_STEPS = np.linspace(0.0, 1.0, 21)
_RING_COLS = np.concatenate(
    [_RING_STEPS, np.ones(21), _RING_STEPS[::-1], np.zeros(21)])
_RING_ROWS = np.concatenate(
    [np.zeros(21), _RING_STEPS, np.ones(21), _RING_STEPS[::-1]])


def _wrapped_scene_grid(src_crs, src_transform, src_width: int,
                        src_height: int):
    """The full-resolution scene grid ``(transform, width, height)`` of a
    raster whose footprint crosses the 180 degree meridian, carried on
    past the scene's east edge - or None for any other raster (bug hunt
    2026-11-16 M5, 2.10.2; see TiledLayer._wraps).

    The footprint crosses when, walking the source boundary, the scene x
    jumps by more than half the world between two points: a longitude
    that jumped by more than 180 degrees. The far side is then moved one
    world width east, and what must come out is one piece that starts
    this side of the edge and ends short of the pixel zone. A footprint
    round a pole, a whole-world raster and one written 0..360 are not
    one piece there and stay as they were.

    The grid is the tight box round that piece, in square pixels of the
    source's own size along its diagonal: GDAL's default for a north-up
    image, without the wrap. The warp into it is the ordinary warp into
    EPSG:3857 - Web Mercator's x is the longitude, so a column past the
    edge takes the ground of the same column a world width back, by the
    same datum path as every other layer.

    Through GDAL's own transform, not pyproj: this can run where a level
    load does, on a pool thread, where pyproj must not be used.
    """
    try:
        xs, ys = src_transform * (_RING_COLS * src_width,
                                  _RING_ROWS * src_height)
        gx, gy = warp_transform(src_crs, WEB_MERCATOR, xs.tolist(),
                                ys.tolist())
    except Exception:      # noqa: BLE001 - a point GDAL will not place
        return None
    gx, gy = np.asarray(gx, dtype=float), np.asarray(gy, dtype=float)
    if not (np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))):
        return None
    if not (np.abs(np.diff(gx, append=gx[0])) > WORLD_EDGE).any():
        return None                     # does not cross the meridian
    ux = np.where(gx < 0.0, gx + WORLD_WIDTH, gx)
    if (np.abs(np.diff(ux, append=ux[0])) > WORLD_EDGE).any():
        return None                     # not one piece past the edge
    west, east = float(ux.min()), float(ux.max())
    south, north = float(gy.min()), float(gy.max())
    if not (west < WORLD_EDGE < east < _WRAP_LIMIT_X and south < north):
        return None
    pixel = (math.hypot(ux[41] - ux[0], gy[41] - gy[0])
             / math.hypot(src_width, src_height))
    if not pixel > 0.0:
        return None
    return (Affine(pixel, 0.0, west, 0.0, -pixel, north),
            max(1, int((east - west) / pixel + 0.5)),
            max(1, int((north - south) / pixel + 0.5)))


def _grid_across_180(scene_width: float, dst_crs, src_crs, src_transform,
                     src_width: int, src_height: int):
    """_wrapped_scene_grid for a raster whose default scene grid - GDAL's,
    or the estimate - came out ``scene_width`` wide; None otherwise.

    A footprint across the 180 degree meridian has a default grid as
    wide as the world, so only a grid wider than half of it is looked at
    again: for every other image this is one comparison (hunt M5). Only
    in a Web Mercator scene, which is where the edge is.
    """
    if scene_width <= WORLD_EDGE or dst_crs is not WEB_MERCATOR:
        return None
    return _wrapped_scene_grid(src_crs, src_transform, src_width,
                               src_height)


def _grid_extent(grid) -> tuple:
    """``(bounds, width, height)`` of a grid, as an estimate gives them."""
    transform, width, height = grid
    return (rasterio.transform.array_bounds(height, width, transform),
            width, height)


class _OrderedIds:
    """A set of layer ids that remembers the order they arrived in.

    The tile-update pass walks the visible layers and dispatches their
    loads, and the loader pool is FIFO, so whatever order this iterates
    in is the order imagery appears on screen. Until 1.9.1 the pass
    walked `self._layers` - a dict, so insertion order, which is the
    order images were added and therefore the order of the tree. Swapping
    it for a plain set (fc1c71e, to stop the pass costing something
    proportional to the whole project rather than to what is on screen)
    kept the speed and lost the order: a set iterates by hash, so a group
    loaded in an arbitrary order and users noticed imagery "popping in
    randomly" where it used to sweep through the group.

    A dict gives both - insertion order, and membership in one lookup.
    Only the handful of set operations the canvas actually uses are here;
    anything else should be added deliberately rather than inherited.
    """

    __slots__ = ("_ids",)

    def __init__(self):
        self._ids: dict = {}

    def add(self, layer_id: str) -> None:
        # An id already present keeps its place: being shown twice does
        # not make a layer newer than its neighbours.
        self._ids[layer_id] = None

    def discard(self, layer_id: str) -> None:
        self._ids.pop(layer_id, None)

    def clear(self) -> None:
        self._ids.clear()

    def __contains__(self, layer_id: str) -> bool:
        return layer_id in self._ids

    def __iter__(self):
        return iter(self._ids)

    def __len__(self) -> int:
        return len(self._ids)

    def __repr__(self) -> str:
        return f"_OrderedIds({list(self._ids)!r})"


def stored_layer_metadata(file_path: str, group_path: str,
                          src_width: int, src_height: int,
                          affine_coeffs, crs_epsg,
                          crs_wkt=None) -> "dict | None":
    """Build an AsyncFileLoader-shaped layer_data dict WITHOUT touching disk.

    The project file records each image's dimensions, affine transform and
    CRS (ImageData.affine_coeffs / crs_epsg), which is everything a lazy
    TiledLayer needs - so a project whose entries carry them can construct
    all its layers with zero file opens, and a 17k-image load stops paying
    17k rasterio header reads up front.

    The Web Mercator bounds and full-resolution grid are computed by
    transforming a sampling of the source boundary through a cached
    transformer: sub-metre of rasterio's calculate_default_transform at a
    tiny fraction of its cost, and provisional either way - the first real
    load recomputes the exact values (apply_level_result overwrites them).

    Returns None when the stored metadata is incomplete; the caller falls
    back to the file-opening path.
    """
    if (not affine_coeffs or len(affine_coeffs) != 6
            or (not crs_epsg and not crs_wkt)
            or not src_width or not src_height):
        return None
    try:
        src_transform = Affine(*affine_coeffs)
        # A CRS with no EPSG code (a local grid, an ESRI projection) is
        # carried as WKT instead - it loads with zero I/O just the same.
        src_crs = (CRS.from_epsg(int(crs_epsg)) if crs_epsg
                   else CRS.from_wkt(crs_wkt))
        est = _scene_grid_estimate(
            src_crs, src_transform, src_width, src_height,
            src_key=int(crs_epsg) if crs_epsg else crs_wkt)
        if est is None:
            return None
        bounds, width, height = est
        # Wider than half the world: across the 180 degree meridian,
        # perhaps - then the grid is exact, and past the scene's east
        # edge (TiledLayer._wraps).
        full_grid = _grid_across_180(
            bounds[2] - bounds[0], WEB_MERCATOR, src_crs, src_transform,
            int(src_width), int(src_height))
        if full_grid is not None:
            bounds, width, height = _grid_extent(full_grid)
        return {
            'file_path': file_path,
            'group_path': group_path,
            'bounds': bounds,
            'width': width,
            'height': height,
            'src_crs': src_crs,
            'src_transform': src_transform,
            'src_width': int(src_width),
            'src_height': int(src_height),
            # Pyramid factors are not recorded in the project. None means
            # UNKNOWN (not "none"): the first load asks for a cheap coarse
            # level rather than assuming full resolution is the only
            # option, and the real factors arrive with its result.
            'overviews': None,
            'geo': True,
            'full_grid': full_grid,
            'wraps': full_grid is not None,
        }
    except Exception as exc:  # noqa: BLE001 - fall back to opening the file
        debug(f"stored metadata rejected for "
              f"{Path(file_path).name}: {type(exc).__name__}: {exc}")
        return None


class AsyncFileLoaderThread(QThread):
    """Thread wrapper for AsyncFileLoader."""

    # Forward signals from the loader
    file_loaded = pyqtSignal(str, dict)
    file_error = pyqtSignal(str, str)
    batch_complete = pyqtSignal(int, int)
    cancelled = pyqtSignal()
    progress_update = pyqtSignal(int, int)

    def __init__(self, parent=None):
        """Create the wrapped AsyncFileLoader and forward its signals."""
        super().__init__(parent)
        self._loader = AsyncFileLoader()

        # Connect internal signals to forwarded signals
        self._loader.file_loaded.connect(self.file_loaded.emit)
        self._loader.file_error.connect(self.file_error.emit)
        self._loader.batch_complete.connect(self.batch_complete.emit)
        self._loader.cancelled.connect(self.cancelled.emit)
        self._loader.progress_update.connect(self.progress_update.emit)

    def set_files(self, files: list[tuple[str, str]],
                  assume_no_sidecars: bool = False):
        """Set files to load (see AsyncFileLoader.set_files)."""
        self._loader.set_files(files, assume_no_sidecars)

    def cancel(self):
        """Cancel loading, and stop forwarding what is already in flight.

        The forwarding goes too, and that is the point. A superseded
        loader is cancelled, waited for and deleted - but the worker's
        emissions cross threads, so they are QUEUED, and they arrive
        after the wrapper they were aimed at has gone. PyQt then raises

            AttributeError: 'AsyncFileLoaderThread' does not have a
            signal with the signature file_loaded(QString,PyQt_PyObject)

        on the main thread, from inside event delivery, where nothing is
        in a position to catch it. It reached the process-wide excepthook
        and took the window with it: importing a second directory while
        the first was still loading closed the application.

        Breaking the connections drops those queued deliveries with them.
        A cancelled batch has nothing left to say anyway - that is what
        cancelling means.
        """
        self._loader.cancel()
        self._stop_forwarding()

    def _stop_forwarding(self) -> None:
        """Break the worker's connections to this wrapper's signals."""
        for name in ("file_loaded", "file_error", "batch_complete",
                     "cancelled", "progress_update"):
            try:
                getattr(self._loader, name).disconnect()
            except Exception as exc:      # noqa: BLE001
                # Nothing connected, or gone already. This runs while a
                # loader is being abandoned; it must never raise.
                debug(f"loader forwarding for {name} not broken: "
                      f"{type(exc).__name__}: {exc}")

    def run(self):
        """Run the loading in the background thread."""
        self._loader.process()


class ThrobberWidget(QWidget):
    """A small self-contained spinner overlay shown while imagery is loading.

    Draws a rotating arc with a QTimer (no image assets), so the user knows a
    background load is in progress. Transparent to mouse events so it never
    intercepts map interaction.
    """

    def __init__(self, parent=None):
        """Create a hidden 44x44 spinner attached to *parent*."""
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFixedSize(44, 44)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(80)  # ~12 fps rotation
        self._timer.timeout.connect(self._advance)
        self.hide()

    def start(self):
        """Show the spinner and start it animating (idempotent)."""
        if not self._timer.isActive():
            self._timer.start()
        self.show()
        self.raise_()

    def stop(self):
        """Stop animating and hide the spinner."""
        self._timer.stop()
        self.hide()

    def _advance(self):
        """Rotate the arc one step and repaint."""
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, event):
        """Paint a translucent disc with a rotating white arc."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        # Translucent background disc for contrast over any imagery.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 120))
        painter.drawEllipse(self.rect())
        # Rotating arc (a ~270 degree gap sweeps around).
        arc_rect = self.rect().adjusted(11, 11, -11, -11)
        pen = QPen(QColor(255, 255, 255, 235), 4)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(arc_rect, -self._angle * 16, -270 * 16)
        painter.end()


def _emit_safely(signal, *args):
    """Emit a signal, ignoring a receiver that has already been torn down.

    Background jobs can finish after the canvas (or the whole app) has gone,
    leaving the signal's C++ object deleted; that is not an error worth
    reporting.
    """
    try:
        signal.emit(*args)
    except RuntimeError:
        pass


class _TileLoadSignals(QObject):
    """Signals for one background detail-tile read.

    Both carry the emitting runnable, for the same reason the level-load
    signals do: the handlers must not act on a stale event just because its
    (layer_id, level, tx, ty) key matches a newer read's.
    """
    # layer_id, level, tx, ty, rgba array (or None when empty), runnable
    finished = pyqtSignal(str, int, int, int, object, object)
    failed = pyqtSignal(str, int, int, int, object)


class _TileLoadRunnable(QRunnable):
    """Reproject a single detail tile off the UI thread.

    Opens its own dataset handle: GDAL datasets are not safe to share between
    threads, and the open is cheap next to the read itself.
    """

    def __init__(self, layer_id: str, file_path: str, level: int,
                 tx: int, ty: int, signals: "_TileLoadSignals", grid=None,
                 dst_crs=None, display=None, wraps: bool = False):
        """Store the tile identity and the signal group to report through.

        ``grid`` is the layer's cached level grid; every tile of a level
        shares it, and recomputing it per tile cost each read a redundant
        densified CRS transform of the whole image bounds. ``dst_crs`` is
        the scene's projection, the same one the layer was given.
        ``wraps`` is the layer's own flag (TiledLayer._wraps).
        """
        super().__init__()
        self._layer_id = layer_id
        self._file_path = file_path
        self._level = level
        self._tx = tx
        self._ty = ty
        self._signals = signals
        self._grid = grid
        self._dst_crs = dst_crs if dst_crs is not None else WEB_MERCATOR
        self._display = display
        self._wraps = wraps
        self._cancelled = False

    def cancel(self):
        """Request cancellation; checked before the read and again after."""
        self._cancelled = True

    def run(self):
        """Read and reproject the tile, handing the array to the UI thread.

        The whole body is guarded: an exception escaping a QRunnable dies in
        the worker thread without a trace, and the tile would then stay
        "pending" forever, never retried and never reported.
        """
        try:
            if self._cancelled:
                self._fail()
                return
            with gdal_config.opened(self._file_path) as src:
                rgba = read_tile(src, self._dst_crs, self._level,
                                 self._tx, self._ty, grid=self._grid,
                                 display=self._display, wraps=self._wraps)
            if self._cancelled:
                self._fail()
                return
            _emit_safely(self._signals.finished, self._layer_id, self._level,
                         self._tx, self._ty, rgba, self)
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            debug(f"tile read FAILED: {Path(self._file_path).name} "
                  f"level={self._level} ({self._tx},{self._ty}): "
                  f"{type(exc).__name__}: {exc}")
            self._fail()

    def _fail(self):
        """Report that this tile produced nothing, so it stops being pending.

        Reaching the signal at all can fail once the canvas has been torn
        down, which _emit_safely cannot guard against on its own.
        """
        try:
            _emit_safely(self._signals.failed, self._layer_id, self._level,
                         self._tx, self._ty, self)
        except RuntimeError:
            pass


class _LevelLoadSignals(QObject):
    """Signals for a background overview-level load.

    Every signal carries the runnable that emitted it, so the UI-thread
    handlers can tell a live load from a stale one by identity. Matching on
    (layer_id, level) is not enough: a cancelled load's queued event can
    arrive after a NEW load of the same level was dispatched, and would then
    clear the new load's tracking - orphaning it - or resurrect data the
    user just freed.
    """
    finished = pyqtSignal(str, int, object, object)  # +result, runnable
    error = pyqtSignal(str, int, str, object)        # +message, runnable
    cancelled = pyqtSignal(str, int, object)         # +runnable


class _LevelLoadRunnable(QRunnable):
    """Compute a layer's RGBA data at a given overview level off the UI thread.

    Uses a throwaway TiledLayer so no state is shared with the live layer; the
    finished numpy array and metadata are handed back to the main thread via a
    queued signal for application there.
    """

    def __init__(self, layer_id: str, file_path: str, geo: bool, level: int,
                 signals: "_LevelLoadSignals", metadata: dict | None = None):
        """Store the layer identity, level and signal group for the load job.

        ``metadata`` is the live layer's header (see
        TiledLayer.header_metadata): it saves the throwaway layer from
        reading the file a second time just to find its bounds.
        """
        super().__init__()
        self._layer_id = layer_id
        self._file_path = file_path
        self._geo = geo
        self._level = level
        self._signals = signals
        self._metadata = metadata
        self._cancelled = False

    def cancel(self):
        """Request cancellation. Checked before (and after) the expensive load;
        a still-queued runnable then bails without touching the disk. Safe to
        call from the UI thread (a plain bool flag under the GIL)."""
        self._cancelled = True

    def run(self):
        """Compute the layer's RGBA data for the level off the UI thread and
        emit the result (or an error/cancellation) back to the main thread.

        The whole body is guarded: an exception escaping a QRunnable dies in
        the worker thread with no traceback, and the load counter would never
        be balanced - leaving the spinner turning for a load that already gave
        up.
        """
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            try:
                self._safe_emit(self._signals.error, self._layer_id,
                                self._level, str(exc), self)
            except RuntimeError:
                # The canvas went away mid-load, taking the signal object with
                # it. There is nobody to notify and nothing has gone wrong.
                return
            debug(f"level load FAILED: {self._layer_id} level={self._level}: "
                  f"{type(exc).__name__}: {exc}")

    def _run(self):
        """Do the load and emit exactly one terminal signal."""
        # Bail cheaply if superseded/culled while still queued.
        if self._cancelled:
            self._safe_emit(self._signals.cancelled, self._layer_id,
                            self._level, self)
            return
        try:
            tmp = TiledLayer(self._file_path, lazy=True, geo=self._geo,
                             metadata=self._metadata)
            # The flag is polled between the load's expensive stages, so a
            # superseded zoom frees this worker within one band's read
            # instead of holding it for the whole reprojection.
            tmp.ensure_loaded(level=self._level,
                              cancel_check=lambda: self._cancelled)
            result = {
                'rgba': tmp._rgba_data,
                'width': tmp._width,
                'height': tmp._height,
                'bounds': tmp.bounds,
                'full_width': tmp._full_width,
                'full_height': tmp._full_height,
                'full_grid': tmp._full_grid,
                'wraps': tmp._wraps,
                'overviews': tmp._overviews,
                'level_dims': tmp._src_level_dims,
                'src_crs': tmp._src_crs,
                'src_transform': tmp._src_transform,
                'src_width': tmp._src_width,
                'src_height': tmp._src_height,
                'level': tmp._loaded_level,
                'data_fraction': tmp._data_fraction,
            }
        except LoadCancelled:
            self._safe_emit(self._signals.cancelled, self._layer_id,
                            self._level, self)
            return
        except Exception as e:  # report any load failure back to the UI thread
            self._safe_emit(
                self._signals.error, self._layer_id, self._level, str(e), self)
            return
        # Discard the result if the view moved on while we were reprojecting.
        if self._cancelled:
            self._safe_emit(self._signals.cancelled, self._layer_id,
                            self._level, self)
            return
        self._safe_emit(self._signals.finished, self._layer_id, self._level,
                        result, self)

    @staticmethod
    def _safe_emit(signal, *args):
        """Emit a signal, ignoring a receiver that was already torn down."""
        _emit_safely(signal, *args)


class CanvasNotice(QLabel):
    """A short message over the canvas that goes away by itself.

    For things worth seeing but not worth stopping for - the end of a cycle,
    say. The status bar was too easy to miss for those; a dialog would stop
    the user mid-stride and take the focus Space needs. So: a label over the
    top of the view that takes no focus, lets every click through, and fades
    after a few seconds. Showing it again while it is up restarts the clock,
    rather than stacking a second one on top.
    """

    SHOW_MS = 2500
    FADE_MS = 300

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background: rgba(24, 24, 28, 210); color: white;"
            "border-radius: 6px; padding: 6px 14px; font-weight: 600;")
        self._opacity = QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity)
        self._fade = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade.setDuration(self.FADE_MS)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.finished.connect(self.hide)
        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.setInterval(self.SHOW_MS)
        self.hide_timer.timeout.connect(self._fade.start)
        self.hide()

    def flash(self, text: str):
        """Show ``text`` now, fully opaque, for another SHOW_MS."""
        # stop() does not emit finished(), so a fade already under way
        # cannot hide the fresh message.
        self._fade.stop()
        self._opacity.setOpacity(1.0)
        self.setText(text)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self.hide_timer.start()

    def reposition(self):
        """Centre along the top of the view."""
        parent = self.parentWidget()
        if parent is not None:
            self.move(max(0, (parent.width() - self.width()) // 2), 16)

    def is_showing(self) -> bool:
        """Up, as far as the notice itself is concerned - whether or not
        its window happens to be on screen."""
        return not self.isHidden()

class MapCanvas(QGraphicsView):
    """Canvas widget for displaying geospatial raster layers with tiling."""

    # Signal emitted when mouse moves: (longitude, latitude, layer_name,
    # group_path)
    coordinates_changed = pyqtSignal(float, float, str, str, bool)  # x, y, layer, group, is_pixel
    # The image under the cursor ("" over none) and where, for the
    # status bar's value readout (2.8.1): path, x, y, is_pixel.
    cursor_probe = pyqtSignal(str, float, float, bool)
    # A layer has read its file (its first level landed): the file
    # path. The project's record of an unlabelled image is brought up
    # to date then, if the file was cropped meanwhile (2.8.8).
    layer_read = pyqtSignal(str)

    # Signal emitted when a label is placed: (pixel_x, pixel_y, lon, lat,
    # image_name, image_group, image_path)
    label_placed = pyqtSignal(float, float, float, float, str, str, str)

    # Signal emitted when a label is removed: (label_id, image_path)
    # A click that resolved to a layer but fell outside its pixels (the
    # transparent margin a rotated raster leaves inside its bounding box).
    # Carries the message for the status bar.
    label_rejected = pyqtSignal(str)

    # Right-click a label > Export Object Snippets: the CNN workflow is
    # "give me every view of this one object", so the object a label belongs
    # to is the selection unit, not the label and not the class.
    export_object_requested = pyqtSignal(int)      # label_id
    # (label_id): step through the images this label's linked object is
    # on, starting at this label's (Object Cycle, 2026-11-19).
    object_cycle_requested = pyqtSignal(int)
    # Labels > Find Objects (2026-12-09): the images round this label
    find_objects_near_requested = pyqtSignal(int)     # label_id

    label_removed = pyqtSignal(int, str)

    # View > Hover Snippet (2.9.2): the mouse rested on a label's marker
    # with Ctrl held, (label_id, image_path); and left it, or the user
    # did something else - the snippet shown for it goes.
    label_hover_requested = pyqtSignal(int, str)
    label_hover_ended = pyqtSignal()

    # Signal emitted when two labels are linked: (label_id1, label_id2)
    labels_linked = pyqtSignal(int, int)

    # Signal emitted when a label is unlinked: (label_id)
    label_unlinked = pyqtSignal(int)

    # A label's description should be edited: (label_id). The text itself is
    # not carried - main_window owns the project and prompts for it.
    label_describe_requested = pyqtSignal(int)

    # The shared group name of a label's linked group should be edited:
    # (label_id). Same ownership split as the description.
    label_group_id_requested = pyqtSignal(int)
    # Right-click a label > Change Class > name: (label_id, class name).
    label_class_change_requested = pyqtSignal(int, str)

    # Signal emitted when user wants to highlight linked labels: (label_id)

    # Waypoint requests raised from the canvas, handled by the main window
    # (which owns the project). Add carries a WGS84 (lon, lat); the rest carry
    # a waypoint id.
    waypoint_add_requested = pyqtSignal(float, float)

    # The image under the cursor should flip its hard-negative-source flag:
    # (layer_id). The canvas only shows the toggle; the project owns the flag,
    # so main_window flips it and syncs the checked state back down.
    hard_negative_toggle_requested = pyqtSignal(str)

    # The topmost image under the cursor should be hidden ("Unselect layer"):
    # (layer_id). Routed through the layer panel's uncheck path so every
    # checkbox stays in sync, same as "Unselect layers outside view".
    layer_unselect_requested = pyqtSignal(str)
    waypoint_goto_requested = pyqtSignal(int)
    waypoint_rename_requested = pyqtSignal(int)
    waypoint_remove_requested = pyqtSignal(int)

    # Signal emitted when link mode state changes: (is_active, message)
    link_mode_changed = pyqtSignal(bool, str)
    # Right-click a label > Move, then a click on its new place:
    # (label_id, pixel_x, pixel_y, lon, lat, image name, group, file path)
    # - the image being the one clicked, which may not be the label's own.
    label_move_requested = pyqtSignal(int, float, float, float, float,
                                      str, str, str)
    # Move mode on or off, with the status text to show (as link mode).
    move_mode_changed = pyqtSignal(bool, str)

    # Signal emitted when chain-link mode state changes: (is_active, message).
    # Lets the main window sync the toolbar toggle and the status bar.
    chain_link_changed = pyqtSignal(bool, str)

    # Signal emitted while the ruler is measuring: (is_active, message)
    ruler_changed = pyqtSignal(bool, str)

    # Signal emitted when background imagery loading starts/stops: (is_loading)
    loading_changed = pyqtSignal(bool)

    # (file_path, message) the first time a layer's imagery will not load.
    # Without it a folder gone from a network share produced nothing but
    # debug lines and a blank canvas.
    layer_load_failed = pyqtSignal(str, str)

    # Signal emitted when the view rotation changes: (degrees). Non-zero means
    # the view no longer points north-up, so lat/lon rulers become meaningless.

    # Signal emitted when user requests to hide layers outside view: (list of
    # layer_ids to hide)
    hide_layers_outside_view = pyqtSignal(list)

    # Signal emitted when user requests to show layers inside view: (list of
    # layer_ids to show)
    show_layers_in_view = pyqtSignal(list)

    # Signal emitted when user requests to toggle layer visibility: (layer_id)
    toggle_layer_visibility_requested = pyqtSignal(str)

    # Signal emitted when Space is pressed in cycle mode
    cycle_next_requested = pyqtSignal()

    # Signal emitted when Ctrl+Space is pressed in cycle mode (go backwards)
    cycle_prev_requested = pyqtSignal()

    # How far (view pixels) the right button must move before a right-press in a
    # labeling mode counts as a pan-drag rather than a click. Below this, the
    # release opens the label context menu; at or above it, the view pans.
    _RIGHT_DRAG_PIXELS = 4

    # Don't zoom past a very small view; small enough for metre-scale objects.
    _MIN_VIEW_SIZE = 0.5
    # Rolling scene rect: QGraphicsView maps the scene rect to int device pixels
    # for its scrollbars/painting, so a huge fixed scene rect overflows int at
    # high zoom (tiles vanish, cursor glitches). Instead we keep the scene rect
    # only a few viewports large (in scene units) and re-centre it on the view -
    # its device extent then stays tiny, so the view can zoom in arbitrarily far.
    # Detail tiles are drawn this far above their layer's coarse tiles, which
    # sit at z = layer index. Comfortably below the label base (layer count +
    # offset), so labels and waypoints still render on top.
    _DETAIL_Z_OFFSET = 0.5

    # Where the overlay group sits among the tiles. Layer z-values are layer
    # order indices, so this only has to be past any believable image count.
    _OVERLAY_Z = 1e9
    # Guard against a runaway request: a viewport plus its prefetch margin is a
    # few dozen tiles, so this only ever trims pathological cases.
    _MAX_DETAIL_TILES = 200

    _SCENE_RECT_MARGIN = 2.0          # viewports of padding around the view
    _SCENE_RECT_DEVICE_TARGET = 5e8   # re-roll once the rect maps beyond this
    # A small scene rect keeps the *size* bounded, but Web Mercator positions are
    # huge (~2.5e7), so `position * scale` still overflows int at deep zoom even
    # for a tiny rect far from the origin. The floating origin fixes this: when
    # the view centre's scene coordinate maps beyond this many device pixels, we
    # rebase the origin onto the view so scene coordinates return to near zero.
    _REBASE_DEVICE_THRESHOLD = 3e8

    def __init__(self):
        """Set up the graphics scene, view interaction, mode/link/measure state,
        layer storage, overlays and background level-loading pool."""
        super().__init__()
        self._scene = QGraphicsScene()
        self.setScene(self._scene)

        # Floating origin. Web Mercator coordinates are huge (up to ~2.5e7), and
        # QGraphicsView maps scene->device through int scrollbars, so at deep
        # zoom `scene_coord * scale` overflows 2^31 - the view jumps and images
        # vanish. To avoid this, all geo-anchored items (tiles, labels) are
        # children of `_origin_group`, positioned in world coordinates but
        # shifted by `-_origin`, so their *scene* coordinates stay small no
        # matter where in the world we are. `_origin` is the world coordinate
        # currently sitting at scene (0, 0); rebased as needed while zooming.
        #   scene = world - _origin     world = scene + _origin
        # (world here means Web Mercator with Y flipped: x = easting, y = -north)
        self._origin = QPointF(0.0, 0.0)
        self._origin_group = QGraphicsRectItem()
        self._origin_group.setFlag(QGraphicsItem.ItemHasNoContents, True)
        self._scene.addItem(self._origin_group)

        # Everything drawn *on* the imagery - labels, waypoints - lives in
        # here rather than beside the tiles. A layer's z-value is its index in
        # the layer order, so it climbs without limit as images are added, and
        # anything sharing that scale has to be re-stamped above the highest
        # one every time the order changes. Labels were; waypoints were not,
        # so a waypoint drawn while five images were open sat at z 1011 and
        # disappeared under the imagery once the project passed a thousand
        # layers. Stacking overlays as a group settles it structurally: the
        # group is one item as far as the tiles are concerned, its z is a
        # constant no layer count can reach, and z-values inside it only have
        # to order overlays against each other.
        self._overlay_group = QGraphicsRectItem(self._origin_group)
        self._overlay_group.setFlag(QGraphicsItem.ItemHasNoContents, True)
        self._overlay_group.setZValue(self._OVERLAY_Z)

        # Enable pan and zoom
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMouseTracking(True)

        # Set background and allow dragging on empty space
        self.setBackgroundBrush(Qt.darkGray)
        # Web Mercator bounds: approximately -20037508 to +20037508 meters
        # Extended to include pixel zone (non-georeferenced images placed at X > 25M)
        WEB_MERCATOR_MAX = 20037508.34  # meters (at 180° longitude)
        SCENE_MAX = 30_000_000  # Enough to include pixel zone
        # The full pannable world (Web Mercator + pixel zone). The scene rect is
        # rolled to a small window around the view for zoom (see
        # _refresh_scene_rect), but panning is always clamped to this whole
        # extent so you can move freely well beyond the loaded imagery.
        self._world_rect_base = QRectF(
            -WEB_MERCATOR_MAX * 1.1,             # left (west)
            -SCENE_MAX,                          # top (Y is flipped: -north)
            WEB_MERCATOR_MAX * 1.1 + SCENE_MAX,  # width (extends into pixel zone)
            SCENE_MAX * 2)                       # height
        self.setSceneRect(self._world_rect_base)

        # Canvas mode
        self._mode = CanvasMode.PAN

        # Guard against re-entrancy while rolling the scene rect (setSceneRect
        # can itself trigger scrollContentsBy).
        self._suppress_scene_rect = False

        # Current absolute view rotation in degrees (0 = north-up). Non-zero in
        # image-up cycle mode, where the view is rotated onto an image's grid.
        self._current_class = ""  # Currently selected class for labeling

        # Link mode state
        self._link_mode_active = False
        self._link_source_label_id: int | None = None
        # The image whose labels wear the "on this image" brackets (the
        # one a cycle is showing), as a path key; and label ids by the key
        # of the image they are on, so a cycle step touches the labels of
        # two images rather than every marker in the project.
        self._active_image_key: str | None = None
        self._labels_by_image: dict[str, set] = {}
        # View > Label Markers (2.9.2): label id -> object id and object
        # id -> label ids, for one marker per linked object; which label
        # of an object the user asked to see (a reveal); each marker's
        # (role, count) as last applied; the images whose markers a
        # layer toggle hid. The pass that applies the mode runs once per
        # event-loop turn, however many changes asked for it.
        self._marker_mode = MARKERS_EVERY
        self._object_of: dict[int, str] = {}
        self._labels_of_object: dict[str, set] = {}
        self._preferred: dict[str, int] = {}
        self._marker_role: dict[int, tuple] = {}
        self._hidden_image_keys: set = set()
        # The markers by position, for the hit test: ((x, y, label id,
        # draw order) sorted by x, and the xs alone to bisect), built on
        # the first click after a marker came or went. The hit test used
        # to walk every marker and answer the first in range - the oldest,
        # not the one under the cursor - at 45 ms a click for 20,000.
        self._marker_index: "tuple[list, list] | None" = None
        # The marker size every marker was last sized for, or None when
        # some may differ. A cycle step between images of one size used to
        # re-size every marker at an unchanged zoom: 50 ms a step at 20,000.
        self._markers_sized_for: float | None = None
        self._marker_pass_timer = QTimer(self)
        self._marker_pass_timer.setSingleShot(True)
        self._marker_pass_timer.setInterval(0)
        self._marker_pass_timer.timeout.connect(self._apply_marker_mode)
        # View > Hover Snippet (2.9.2): on, the label under the resting
        # mouse, and the one whose snippet is up.
        self._hover_enabled = False
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_REST_MS)
        self._hover_timer.timeout.connect(self._hover_fire)
        self._hover_at = None           # where the mouse came to rest
        self._hover_shown: int | None = None
        # The label being moved (right-click > Move), waiting for the click
        # that says where to; and its marker's pen, to put back.
        self._move_label_id: int | None = None
        self._move_original_pen = None
        # A layer zoom_to_layer framed before its picture showed where its
        # data is, and the view it left: framed again by its data when the
        # picture comes, if the view is still that one (2026-11-20).
        self._frame_waiting: "tuple | None" = None
        # A gesture waiting on a label - that Move, a Link with, a Link
        # by Box - ends when the label is removed (hunt M13, 2.10.2). A
        # marker also goes in order to be drawn again (an undo, a class
        # edit, the waterfall), so whether the label went is asked once
        # whoever removed the marker has finished.
        self._gesture_check_timer = QTimer(self)
        self._gesture_check_timer.setSingleShot(True)
        self._gesture_check_timer.setInterval(0)
        self._gesture_check_timer.timeout.connect(
            self._end_gestures_without_a_label)

        # Chain-link mode state: while active, left-clicking labels links them
        # all into one object (each click links immediately); N starts a new
        # chain. Highlighted items are remembered with their original pens so
        # the highlight can be undone.
        self._chain_link_active = False
        self._chain_link_anchor: int | None = None
        # The short-message overlay, made on first use (show_notice).
        self._notice: "CanvasNotice | None" = None
        # Box-link mode: entered from a label's context menu ("Link by
        # Box"). The user drags a desktop-style box; on release every label
        # inside is linked to the ANCHOR label the menu was opened on, then
        # the mode ends. One shot, one obvious owner.
        self._box_link_anchor: "int | None" = None
        self._box_link_band: QRubberBand | None = None
        self._box_link_origin = None        # QPoint while dragging, else None
        self._chain_members: set[int] = set()
        self._chain_highlighted: list = []

        # Ruler mode state (drag to measure ground distance).
        self._ruler_dragging = False
        self._ruler_start = None  # QPointF: drag start in scene coords
        self._ruler_line: QGraphicsLineItem | None = None
        self._ruler_text: QGraphicsTextItem | None = None
        # Crosshair dropped by "Go to Coordinates" (see mark_location).
        self._location_marker: QGraphicsPathItem | None = None
        # The layers across 180 degrees, and the (layer count, next id)
        # they were found at (see _ground_x).
        self._wrapping_ids: tuple = ()
        self._wrapping_key = None
        # Waypoint markers: waypoint_id -> (marker, name text). Parented to the
        # floating-origin group, so they ride along with every rebase.
        self._waypoint_items: dict = {}
        # Find Objects' proposals for the image a cycle shows (2026-12-09)
        self._proposal_items: list = []
        # User toggle from the waypoints panel.
        self._waypoints_visible = True
        # Suppressed while waterfall mode is active: the stacked images are raw
        # pixels with no geography, so a geographic marker means nothing there.
        self._waypoints_suppressed = False
        # Right-drag panning while in ruler mode.
        self._ruler_panning = False
        self._ruler_pan_start = None  # QPoint: last pan position (view coords)

        # Label graphics items: label_id -> (ellipse_item, caption)
        self._label_items: dict[int,
                                tuple[QGraphicsEllipseItem, _Caption]] = {}
        # The markers whose caption has no scene item yet: made when the
        # marker is first drawn, through paintEvent (P6, 2.10.1).
        self._captions_pending: set[int] = set()
        # The one font every caption is drawn in.
        self._caption_font = QFont("Arial", 8)
        self._caption_font.setBold(True)
        # A marker's outline colour and fill by its class colour, made
        # once per colour rather than per marker.
        self._marker_looks: dict[int, tuple[QColor, QBrush]] = {}
        # Z-value offset for labels (added to max layer z-value to ensure
        # labels are always on top)

        # Layer storage
        self._layers: dict[str, TiledLayer] = {}
        self._layer_order: list[str] = []
        # The z the next layer appended gets: one past the highest stamped.
        # It was the order's length, which after a removal had compacted
        # the order fell below the survivors' z - a new image then drew
        # (and hit-tested) underneath older ones.
        self._next_z = 0
        # (name, group) -> layer, for a label whose image is not loaded
        # under its path. Built when first asked after a change rather
        # than walked per label: a marker rebuild with a quarter of the
        # images missing scanned every layer for each of their labels.
        self._layers_by_name_group: dict | None = None
        # The united world clamp, and what it was computed from. Rebuilding
        # it means a QRectF per layer INCLUDING every hidden lazy one a
        # loaded project adds - 13.6 ms at 20k layers, paid about once per
        # viewport of panning. Cached in WORLD coords, so the floating
        # origin can move under it without a recompute.
        self._world_rect_cache = None
        # Ids left in _layer_order whose layer is gone. Removing one by one
        # scanned the list twice per call, so removing a group of k layers
        # from n was O(k*n) - 0.85 s for 5,000 of 20,000. Both readers of
        # the order skip ids that are not in _layers, so a removed id can
        # sit there harmlessly until enough have piled up to be worth one
        # rebuild.
        self._layer_order_stale = 0
        # file_path -> layer_id for duplicate detection
        # file path -> layer id. An ImagePaths, so every lookup gets the
        # same spelling whatever the caller was handed: the two add routes
        # used to make two layers for one raster, because Qt's dialog and
        # os.walk write the separators differently.
        self._path_to_layer: dict[str, str] = ImagePaths()
        self._next_id = 1

        # Pixel zone layout: group_path -> (origin_x, max_width)
        # Tracks column positions for non-georeferenced image groups
        self._pixel_zone_groups: dict[str, tuple[float, float]] = {}
        self._pixel_zone_next_x = PIXEL_ZONE_ORIGIN_X

        # File paths of images flagged as hard-negative sources. Owned by the
        # project; main_window mirrors it here so the context menu can show
        # the toggle's current state without a round trip.
        self._hard_negative_paths: set[str] = set()

        # Waterfall mode state: while active, a group's layers are re-laid-out
        # one below the other in the pixel zone. Original bounds are saved so
        # the normal layout can be restored on exit; layers that were
        # georeferenced are switched to raw display and flipped back
        # afterwards.
        self._waterfall_active = False
        self._waterfall_saved_bounds: dict[str, tuple] = {}
        self._waterfall_layer_order: list[str] = []
        self._waterfall_was_geo: set[str] = set()
        # Projected label markers (labels shown on other images that contain
        # them): list of (label_id, ellipse_item, text_item).
        self._waterfall_projection_items: list = []
        self._waterfall_infos: list = []     # what they were made from
        # The same items by the layer they are drawn on: they are shown
        # and hidden with it, as its own labels are (one image at a time).
        self._waterfall_projections_on: dict[str, list] = {}

        # Tile update timer (debounce rapid view changes)
        self._tile_update_timer = QTimer()
        self._tile_update_timer.setSingleShot(True)
        self._tile_update_timer.timeout.connect(self._update_visible_tiles)

        # Coarse-tile pixmap construction beyond the per-pass budget is
        # drained here, a bounded batch per event-loop turn, so a level
        # landing for a huge image no longer freezes the window while every
        # visible tile is copied into a pixmap in one synchronous pass.
        self._tile_build_queue: deque = deque()   # (layer_id, (tx, ty))
        self._tile_build_queued: set = set()
        self._tile_build_timer = QTimer()
        self._tile_build_timer.setSingleShot(True)
        self._tile_build_timer.timeout.connect(self._drain_tile_build_queue)

        # Coordinates emit throttle: coalesce mouseMoveEvent emissions so the
        # status bar isn't updated on every single pixel of mouse motion.
        # _pending_coords holds the latest payload; the timer fires at most
        # ~33 fps and emits only when the payload differs from the last one.
        self._coords_emit_timer = QTimer()
        self._coords_emit_timer.setSingleShot(True)
        self._coords_emit_timer.setInterval(30)
        self._coords_emit_timer.timeout.connect(self._flush_pending_coords)
        self._pending_coords: tuple | None = None
        self._last_emitted_coords: tuple | None = None

        # Background loader for expensive (fine) overview levels. `_level_load_
        # signals` keeps the per-job signal objects alive until they deliver.
        self._level_load_pool = QThreadPool(self)
        self._level_load_pool.setMaxThreadCount(
            min(4, max(1, QThread.idealThreadCount() - 1)))
        self._level_load_signals: set = set()

        # Detail tiles: full-resolution pixels for the visible area only, used
        # where an image is too large to hold whole. Separate pool from the
        # whole-image loads so a queue of tiles can't starve the coarse
        # backdrop that keeps the canvas populated.
        self._tile_pool = QThreadPool(self)
        self._tile_pool.setMaxThreadCount(
            min(4, max(1, QThread.idealThreadCount() - 1)))
        self._tile_signals: set = set()
        # (layer_id, level, tx, ty) -> runnable, for cancelling on scroll-out.
        self._pending_tiles: dict = {}
        # layer_id -> {(level, tx, ty)} that came back with no data in them.
        # read_tile can only answer that after a windowed read, a stretch and
        # a reproject, and the answer does not change until the level does -
        # but nothing recorded it, so every update pass (one per 50 ms while
        # panning) asked again. Half the tiles of a diagonal survey strip
        # are empty, and those reads kept the ones with data waiting.
        self._empty_tiles: dict = {}
        # Layers detail tiles have been asked for since their last clear:
        # the only ones that can have tiles placed, reads in flight or
        # verdicts. Every tile pass clears every other visible layer, and
        # scanning the pending table for each of them cost 240 ms a pass
        # with 2,000 tiles of one large image in flight.
        self._detailed: set = set()

        # Images held in memory while off screen, so stepping onto them is
        # instant (see warm_layers). Insertion order is least-recently-wanted
        # first, which is the order they are released in. Values record how
        # an entry got here: "cycle" (prefetched neighbours, released when
        # the cycle ends) or "hidden" (kept on being hidden, released only by
        # the budget or Free Group).
        self._warmed: dict[str, str] = {}
        # What each non-"offscreen" entry is charged against the budget, and
        # the running sum of it. Without these the trim had to add up the
        # whole pool on every call just to learn whether it had anything to
        # do - and it is called once per layer hidden, so unchecking a group
        # of k layers walked the pool k times.
        self._warmed_charge: dict[str, int] = {}
        self._warmed_pixels: int = 0
        # Layer ids currently shown. A 20k-image project has all of them
        # hidden until the user picks some, and the hit test, the tile pass
        # and the cull all only care about the shown ones - walking every
        # layer instead cost 2.7 ms per mouse move at 20k.
        # What the scene's coordinates MEAN. Web Mercator, as it always
        # has been - but a value now rather than a constant in six places,
        # because a layer already in the scene's projection needs no
        # reprojecting, and reprojecting is most of what a load costs.
        # Everything the canvas builds is handed this.
        self.scene_crs = WEB_MERCATOR
        self._visible_layer_ids = _OrderedIds()
        # Set when a pass culls a loaded layer; the trim then runs once for
        # the pass instead of once per culled layer.
        self._offscreen_trim_pending = False

        # Background-load tracking for the loading spinner. `_active_loads`
        # counts in-flight overview loads; the throbber shows while > 0.
        self._active_loads = 0
        self._loading_active = False
        self._throbber = ThrobberWidget(self)
        self._throbber.move(12, 12)

    def add_layer(self, file_path: str, lazy: bool = True,
                  visible: bool = True,
                  metadata: dict | None = None) -> str | None:
        """Add a GeoTIFF layer to the canvas. Returns existing layer_id if already loaded.

        Lazy by default: only bounds and metadata are read here, and the pixels
        arrive through the background level-of-detail path (coarse preview
        first, then the level the zoom actually wants). Loading eagerly instead
        decoded and reprojected the whole image on the UI thread before this
        call returned, which froze the window for as long as that took - many
        seconds on a large mosaic - for a layer that may not even be visible.
        Everything callers read straight afterwards (source dimensions, CRS,
        transform, bounds) is populated either way.

        Args:
            file_path: Path to the GeoTIFF file
            lazy: If True, only load bounds initially (faster for bulk imports)
            visible: Whether the layer should be visible initially
        """
        # Check if this file is already loaded
        file_path = canonical_path(file_path)
        if file_path in self._path_to_layer:
            return self._path_to_layer[file_path]

        try:
            layer = TiledLayer(file_path, lazy=lazy, metadata=metadata,
                               dst_crs=self.scene_crs)
            layer.visible = visible
            display = self._resolve_display(layer)
            if display.band_choice() != layer.display.band_choice() \
                    and layer.is_fully_loaded():
                layer.free_data()   # loaded eagerly with the default bands
            layer.display = display

            layer_id = f"layer_{self._next_id}"
            self._next_id += 1

            self._layers[layer_id] = layer
            self._layers_by_name_group = None
            if visible:
                self._visible_layer_ids.add(layer_id)
            self._layer_order.append(layer_id)
            self._path_to_layer[file_path] = layer_id
            # Appending goes on top: only the NEW layer needs a z-value.
            # Restamping every layer here made bulk imports quadratic.
            layer.set_z_value(self._next_z)
            self._next_z += 1
            if layer._wraps:
                self._move_markers_past_the_edge(layer)
                if visible and self._waypoint_items:
                    self._place_waypoints_again()   # retest map R2, 2.10.3

            # Only update tiles if visible (skip for hidden layers)
            if visible:
                self._update_visible_tiles()

            # Fit view on first layer
            if len(self._layers) == 1:
                west, south, east, north = layer.bounds
                self._reset_origin_group(
                    QPointF((west + east) / 2.0, -(south + north) / 2.0))
                rect = self._world_rect_to_scene(
                    QRectF(west, -north, east - west, north - south))
                self._fit_view(rect)

            return layer_id

        except Exception as e:
            # debug(), not print(): the frozen build has no stdout at all.
            debug(f"error loading {file_path}: "
                  f"{type(e).__name__}: {e}")
            debug(traceback.format_exc())
            return None

    def _move_markers_past_the_edge(self, layer: TiledLayer):
        """A layer across the 180 degree meridian has been added after
        some of its image's markers were drawn: those on the far side of
        the meridian stand at the scene's west edge, where Web Mercator
        has their longitude, and go one world width east, where the layer
        shows that ground (hunt M5; add_label_marker puts the later ones
        there itself)."""
        for label_id in self._labels_by_image.get(
                self._image_key(layer.file_path), ()):
            item = self._label_items.get(label_id)
            if item is None:
                continue
            ellipse, caption = item
            if ellipse.pos().x() < 0.0:
                ellipse.setPos(ellipse.pos().x() + WORLD_WIDTH,
                               ellipse.pos().y())
                caption.setPos(caption.x + WORLD_WIDTH, caption.y)
                self._marker_index = None

    def add_pixel_layer(self, file_path: str, group_path: str = "",
                        lazy: bool = True, visible: bool = True,
                        metadata: dict | None = None) -> str | None:
        """Add a non-georeferenced image layer to the pixel zone.

        Lazy by default for the same reason as add_layer: the pixels come in
        through the background loader rather than blocking this call.

        Images in the same group are stacked (same position, cycled via visibility).
        Each group occupies a separate column in the pixel zone.

        Args:
            file_path: Path to the image file
            group_path: Group hierarchy for column layout
            lazy: If True, only load bounds initially
            visible: Whether the layer should be visible initially
        """
        file_path = canonical_path(file_path)
        if file_path in self._path_to_layer:
            return self._path_to_layer[file_path]

        try:
            layer = TiledLayer(file_path, lazy=lazy, geo=False,
                               metadata=metadata, dst_crs=self.scene_crs)
            # A CRS with no path to the map is not kept: asked here, on
            # the UI thread, so that this layer's loads find the answer
            # (_usable_crs; hunt M4).
            if (layer._src_crs is not None
                    and not crs_placeable(layer._src_crs)):
                layer._src_crs = None
            layer.visible = visible
            layer.group_path = group_path
            display = self._resolve_display(layer)
            if display.band_choice() != layer.display.band_choice() \
                    and layer.is_fully_loaded():
                layer.free_data()   # loaded eagerly with the default bands
            layer.display = display

            # Assign pixel zone position based on group
            origin_x = self._get_pixel_zone_column(group_path, layer._width)
            layer.set_pixel_bounds(origin_x, PIXEL_ZONE_ORIGIN_Y)

            layer_id = f"layer_{self._next_id}"
            self._next_id += 1

            self._layers[layer_id] = layer
            self._layers_by_name_group = None
            # Shown from the start, like add_layer. Left out of the shown
            # set, File > Add Image on a plain .tif was ticked but never
            # drawn - no tile pass looked at it - until unticked and ticked
            # again, and a Label click on it placed nothing.
            if visible:
                self._visible_layer_ids.add(layer_id)
            self._layer_order.append(layer_id)
            self._path_to_layer[file_path] = layer_id
            # Same incremental stamp as add_layer: appending goes on top.
            layer.set_z_value(self._next_z)
            self._next_z += 1
            # Its labels' markers follow its visibility (see
            # _set_label_visibility_for_image); an image that opens hidden
            # starts there, so markers built before it is first ticked
            # are hidden too, not drawn over the image shown in its place.
            key = self._image_key(file_path)
            if visible:
                self._hidden_image_keys.discard(key)
            else:
                self._hidden_image_keys.add(key)

            if visible:
                self._update_visible_tiles()

            return layer_id

        except Exception as e:
            # debug(), not print(): the frozen build has no stdout at all.
            debug(f"error loading pixel layer {file_path}: "
                  f"{type(e).__name__}: {e}")
            debug(traceback.format_exc())
            return None

    def _get_pixel_zone_column(self, group_path: str, layer_width: int) -> float:
        """Get or create a pixel zone column for a group.

        All images in the same group share the same X origin (stacked).
        Different groups get different columns.

        Returns:
            The X origin for this group's column.
        """
        if group_path in self._pixel_zone_groups:
            origin_x, max_width = self._pixel_zone_groups[group_path]
            # Update max width if this image is wider
            scaled_width = layer_width * PIXEL_ZONE_SCALE
            if scaled_width > max_width:
                self._pixel_zone_groups[group_path] = (origin_x, scaled_width)
            return origin_x

        # Allocate a new column
        origin_x = self._pixel_zone_next_x
        scaled_width = layer_width * PIXEL_ZONE_SCALE
        self._pixel_zone_groups[group_path] = (origin_x, scaled_width)
        self._pixel_zone_next_x = origin_x + scaled_width + PIXEL_ZONE_GROUP_GAP
        return origin_x

    def is_in_pixel_zone(self, easting: float) -> bool:
        """Check if a scene X coordinate is in the pixel zone."""
        return easting >= PIXEL_ZONE_ORIGIN_X

    # ------------------------------------------------------------------
    # Waterfall mode: a group's images as their pixels are stored on disk
    # (raw, no reprojection), shown one at a time by the window's cycle.
    # ------------------------------------------------------------------

    def layout_waterfall(self, layer_ids: list[str]) -> float:
        """Lay the given layers out raw, one below the other (tree order).

        Georeferenced layers are switched to RAW pixel display (no reprojection
        or warping); their source CRS/geotransform is kept so a clicked pixel
        can still be mapped to lat/lon. Each layer's bounds are overwritten
        with its own place in the pixel zone (originals saved for restore on
        exit), all sharing a common left edge, none overlapping. The window
        shows one of them at a time; each layer's labels (and the labels
        projected onto it) are shown and hidden with it.

        Returns the total height of the layout in scene units.
        """
        self._waterfall_active = True
        # The stack is raw pixels in the pixel zone, so geographic waypoints
        # have nothing to point at here; hide them until the mode is left.
        self._suppress_waypoints(True)
        self._waterfall_layer_order = []
        origin_x = PIXEL_ZONE_ORIGIN_X
        # Scene Y grows downward and scene north = -y: the first image's top
        # sits at north=0 and each subsequent image is placed below it.
        north = 0.0
        for layer_id in layer_ids:
            layer = self._layers.get(layer_id)
            if layer is None:
                continue
            # Show georeferenced images as raw pixels while stacked. The flip
            # happens before the dimension read below so ensure_loaded takes
            # the cheap raw path rather than a full reprojection.
            was_geo = layer.geo
            if was_geo:
                self._waterfall_was_geo.add(layer_id)
                layer.geo = False
                layer._fully_loaded = False
                self._cancel_layer_load(layer)
                # The reprojected array is no longer what this layer shows,
                # and clearing _fully_loaded hides it from every budget:
                # it used to sit allocated - up to 600 MB per pyramid-less
                # image - until the user panned onto that image again or
                # ran Free Group. Tiles are cleared below regardless.
                layer.free_data(self._scene)
                # Where the data lies was measured on the reprojected
                # picture: fractions of the map's rectangle, not of the
                # stored pixels. Kept, a step framed the raw image by
                # them - off-centre or cut short on an image with an
                # empty edge (2026-12-05). The raw picture measures again.
                layer._data_fraction = None
            # The stack is sized from source pixel dimensions; read them if
            # this (lazy) layer has never been opened.
            if layer._src_width <= 0 or layer._src_height <= 0:
                try:
                    layer.ensure_loaded(1)
                except Exception:
                    pass
            if layer._src_width <= 0 or layer._src_height <= 0:
                # Unreadable: leave it out of the stack, and put the geo flag
                # back - it never enters _waterfall_saved_bounds, so the
                # restore loop in clear_waterfall would not undo the flip and
                # the layer would be stuck displaying raw forever.
                if was_geo:
                    layer.geo = True
                    self._waterfall_was_geo.discard(layer_id)
                continue
            if layer_id not in self._waterfall_saved_bounds:
                self._waterfall_saved_bounds[layer_id] = layer.bounds
            w = layer._src_width * PIXEL_ZONE_SCALE
            h = layer._src_height * PIXEL_ZONE_SCALE
            south = north - h
            layer.bounds = (origin_x, south, origin_x + w, north)
            # Old tiles were positioned from the previous bounds; drop them so
            # they rebuild at the stacked location (with raw data).
            self._clear_layer_tiles(layer)
            # Shown raw, its labels follow its switch (a georeferenced
            # image's labels stay on the map whether it is shown or not):
            # those of the images not being looked at hide with them.
            self._set_label_visibility_for_image(layer.file_path,
                                                 layer.visible)
            self._waterfall_layer_order.append(layer_id)
            north = south - WATERFALL_GAP
        total_height = -north  # from y=0 down to the bottom of the last image
        self._invalidate_world_rect()       # the layers have moved
        self._update_visible_tiles()
        return total_height

    def clear_waterfall(self):
        """Restore the normal layout after leaving waterfall mode."""
        self.clear_waterfall_projections()
        for layer_id, bounds in self._waterfall_saved_bounds.items():
            layer = self._layers.get(layer_id)
            if layer is None:
                continue
            layer.bounds = bounds
            # Layers shown raw go back to reprojected display.
            if layer_id in self._waterfall_was_geo:
                layer.geo = True
                layer._fully_loaded = False
                self._cancel_layer_load(layer)
                layer.free_data(self._scene)    # raw array, same reason
                layer._data_fraction = None     # the raw picture's
                # A geo image's labels stay on the map whether or not it
                # is shown; a hide while stacked must not outlive the stack.
                self._hidden_image_keys.discard(
                    self._image_key(layer.file_path))
            self._clear_layer_tiles(layer)
        self._waterfall_was_geo.clear()
        self._waterfall_saved_bounds.clear()
        self._waterfall_layer_order = []
        self._waterfall_active = False
        self._invalidate_world_rect()       # back where they were
        # Geography applies again, so waypoints come back.
        self._suppress_waypoints(False)
        self._update_visible_tiles()

    def _scene_to_web(self, scene_pt: QPointF) -> tuple[float, float]:
        """Convert a scene point to Web Mercator (easting, northing).

        Accounts for the floating origin: world = scene + _origin, and scene Y
        is -northing. See the _origin docstring in __init__.
        """
        return (scene_pt.x() + self._origin.x(),
                -(scene_pt.y() + self._origin.y()))

    def _web_to_scene(self, easting: float, northing: float) -> QPointF:
        """Convert Web Mercator (easting, northing) to a scene point."""
        return QPointF(easting - self._origin.x(),
                       -northing - self._origin.y())

    def _world_rect_to_scene(self, rect_world: QRectF) -> QRectF:
        """Translate a rect expressed in world coords (x=easting, y=-north) into
        scene coords by subtracting the floating origin."""
        return rect_world.translated(-self._origin.x(), -self._origin.y())

    def _get_view_bounds(self) -> tuple[float, float, float, float]:
        """Get current view bounds in Web Mercator coordinates."""
        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        # Scene coords -> world (easting, northing), honouring the floating origin.
        west, north = self._scene_to_web(rect.topLeft())
        east, south = self._scene_to_web(rect.bottomRight())
        return (west, south, east, north)

    def _view_scale(self) -> float:
        """Return the view's uniform scale factor (view pixels per scene unit).

        ``transform().m11()`` is only the scale while the view is unrotated - it
        becomes ``scale * cos(theta)`` once rotated (image-up cycle mode) - so
        derive the scale from the transform's determinant instead.
        """
        det = abs(self.transform().determinant())
        return math.sqrt(det) if det > 0 else 0.0

    def _scene_units_per_pixel(self) -> float:
        """Return the size of one on-screen pixel in scene units.

        Scene units are Web Mercator metres for geo layers. Larger values mean
        the view is more zoomed out. Derived from the view transform's
        horizontal scale factor (view-pixels per scene-unit).
        """
        scale = self._view_scale()
        return 1.0 / scale if scale > 0 else 0.0

    def view_ruler_scale(self) -> tuple[float, str]:
        """What one view pixel covers: (amount, "m") or (amount, "px").

        Geographic display gives ground metres. The pixel zone - the
        waterfall stack and non-georeferenced imagery - is raw source
        pixels, and those DO have a ground size whenever the image kept
        its georeferencing, which is the same thing that lets measuring
        work mid-waterfall. So the ruler reads in metres there too, taken
        from the image under the middle of the view.

        It falls back to source pixels, labelled as such, for a raster with
        no georeferencing at all. Before this it printed the pixel zone's
        raw scene units under an "m" - numbers that were not metres and
        not pixels either.

        The scale is per image, so it steps when the view centre crosses
        from one stacked image to the next at a different resolution. That
        is not the old crawl: that came from decoding the stack's synthetic
        northing into a latitude that changed continuously as you glided.
        """
        units_per_pixel = self._scene_units_per_pixel()
        if units_per_pixel <= 0:
            return 0.0, "m"

        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        easting, northing = self._scene_to_web(rect.center())
        if not self.is_in_pixel_zone(easting):
            _lon, lat = self._web_mercator_to_wgs84(0.0, northing)
            return units_per_pixel * math.cos(math.radians(lat)), "m"

        source_pixels = units_per_pixel / PIXEL_ZONE_SCALE
        layer = self._pixel_zone_layer_for_scale(easting, northing)
        if layer is not None:
            metres = layer.source_metres_per_pixel()
            if metres:
                return source_pixels * metres, "m"
        return source_pixels, "px"

    def _pixel_zone_layer_for_scale(self, easting: float,
                                    northing: float) -> "TiledLayer | None":
        """The stacked image whose scale the ruler should read, or None.

        The one under the middle of the view, and when the middle is in a
        gap between two stacked images - which a glide crosses between
        every pair - the nearest one instead. Requiring a hit made the
        ruler flip from metres to pixels and back on every gap, which is
        the flicker this whole readout was once rewritten to stop.
        """
        hit = self._layer_id_at(easting, northing)
        if hit is not None:
            return self._layers.get(hit)

        candidates = (self._waterfall_layer_order if self._waterfall_active
                      else list(self._visible_layer_ids))
        nearest = None
        best = None
        for layer_id in candidates:
            layer = self._layers.get(layer_id)
            if layer is None or layer.bounds is None:
                continue
            west, south, east, north = layer.bounds
            # Distance from the view centre to the image's box, zero inside.
            dx = max(west - easting, 0.0, easting - east)
            dy = max(south - northing, 0.0, northing - north)
            gap = dx * dx + dy * dy
            if best is None or gap < best:
                nearest, best = layer, gap
        return nearest

    def view_ground_resolution(self) -> float:
        """Ground metres per view pixel, or 0.0 where there are none."""
        amount, unit = self.view_ruler_scale()
        return amount if unit == "m" else 0.0

    def _effective_cull_bounds(self) -> tuple[float, float, float, float]:
        """View bounds used for layer/tile culling decisions: the viewport.

        (Waterfall inflated them by viewports above and below while it
        glided along its column of images; it steps one image at a time
        since 2026-12-05, its neighbours read ahead as a cycle's are.)
        """
        return self._get_view_bounds()

    def _update_visible_tiles(self):
        """Load tiles that are visible, unload tiles that aren't."""
        cull_bounds = self._effective_cull_bounds()
        units_per_pixel = self._scene_units_per_pixel()

        for layer_id in list(self._visible_layer_ids):
            layer = self._layers.get(layer_id)
            if layer is None:
                self._visible_layer_ids.discard(layer_id)
                continue

            # Cull layers entirely outside the (possibly inflated) viewport:
            # they must not trigger any pyramid loading. Drop any tiles they
            # may still hold and cancel an in-flight load so we don't keep
            # decoding off-screen data.
            if not self._layer_intersects_view(layer, cull_bounds):
                if layer.tiles:
                    self._clear_layer_tiles(layer)
                if layer.detail_tiles:
                    self._clear_detail_tiles(layer_id, layer)
                self._cancel_layer_load(layer)
                # Its pixels are kept - a small pan back must not re-read
                # them - but under the same budget everything else is
                # under. Held with no budget at all, a glide through a
                # 200-image waterfall accumulated every image it passed.
                if layer.is_fully_loaded():
                    self._warm_hold(layer_id, "offscreen", layer)
                    self._offscreen_trim_pending = True
                continue

            if self._warmed.get(layer_id) == "offscreen":
                self._warm_release(layer_id)    # back in view, budgeted no more

            # Level-of-detail: pick an overview level for the current zoom and
            # (re)load this layer off-thread if it differs from what is loaded.
            self._apply_layer_lod(layer_id, layer, units_per_pixel)

            # Only build tiles for layers that already have data; unloaded ones
            # rebuild in _on_level_loaded once their background load lands.
            if layer.is_fully_loaded():
                self._rebuild_layer_tiles(layer)

            # Then the windowed detail on top, where the whole-image array
            # cannot reach the zoom's level.
            self._update_detail_tiles(layer_id, layer)

        if self._offscreen_trim_pending:
            # Once per pass, not once per culled layer: _trim_warmed walks
            # the whole pool. In-view layers are protected by the visible
            # check inside it (they are still layer.visible), so the ones
            # evicted are the least recently seen off-screen images.
            self._offscreen_trim_pending = False
            self._trim_offscreen()

    @staticmethod
    def _layer_intersects_view(
            layer: TiledLayer,
            view_bounds: tuple[float, float, float, float]) -> bool:
        """Return True if a layer's bounds overlap the current view bounds."""
        if layer.bounds is None:
            return False
        lw, ls, le, ln = layer.bounds
        vw, vs, ve, vn = view_bounds
        return not (le < vw or lw > ve or ln < vs or ls > vn)

    # How many coarse tiles one pass may build synchronously. Each is up to a
    # 1 MB pixmap copy plus a scene insert, so this bounds the UI-thread cost
    # of any single pass at a few milliseconds; everything beyond it drains
    # through _tile_build_queue between paints, nearest the view centre first.
    _TILE_BUILD_BUDGET = 16

    def _rebuild_layer_tiles(self, layer: TiledLayer):
        """Add/remove a single layer's tiles to match the current view.

        Uses the effective cull bounds, so in waterfall mode tiles within the
        prefetch margin are built ahead of scrolling in and retained after
        scrolling out.

        Building is centre-out and budgeted: the first _TILE_BUILD_BUDGET
        tiles are made immediately (a typical viewport fits entirely in
        that), the rest are queued for the event loop. A 150 MP pyramid-less
        image used to build ~576 pixmaps in one synchronous pass here -
        roughly half a gigabyte of copying at the exact moment its load
        finished.
        """
        view_bounds = self._effective_cull_bounds()
        visible_indices = set(layer.get_visible_tile_indices(view_bounds))
        current_indices = set(layer.tiles.keys())

        # Remove tiles no longer visible
        for idx in current_indices - visible_indices:
            self._scene.removeItem(layer.tiles[idx])
            del layer.tiles[idx]

        layer_id = self._path_to_layer.get(layer.file_path)
        if layer_id is not None:
            self._drop_queued_builds(layer_id, visible_indices)

        missing = visible_indices - current_indices
        if not missing:
            return
        # The centroid of the wanted set stands in for the view centre: for a
        # viewport-clipped set they coincide, and for a whole image at fit
        # zoom the image centre IS the view centre.
        cx = sum(t[0] for t in missing) / len(missing)
        cy = sum(t[1] for t in missing) / len(missing)
        ordered = sorted(
            missing, key=lambda t: (t[0] - cx) ** 2 + (t[1] - cy) ** 2)

        for idx in ordered[:self._TILE_BUILD_BUDGET]:
            self._build_layer_tile(layer, idx)

        rest = ordered[self._TILE_BUILD_BUDGET:]
        if rest:
            if layer_id is None:
                return
            for idx in rest:
                key = (layer_id, idx)
                if key not in self._tile_build_queued:
                    self._tile_build_queued.add(key)
                    self._tile_build_queue.append(key)
            self._tile_build_timer.start(0)

    def _drop_queued_builds(self, layer_id: str, wanted: set):
        """Forget queued coarse-tile builds this layer no longer wants.

        The drain checked only that the layer still existed, was visible
        and was loaded - never that the view still wanted the tile. A
        pyramid-less layer never reloads a level, so nothing else purged
        the queue: a 150 MP image queued ~560 tiles at fit zoom and, after
        a wheel-zoom, built every one of them off-screen ahead of the
        dozen the new view actually needed.
        """
        if not self._tile_build_queue:
            return
        kept = [key for key in self._tile_build_queue
                if key[0] != layer_id or key[1] in wanted]
        if len(kept) != len(self._tile_build_queue):
            dropped = {key for key in self._tile_build_queue
                       if key[0] == layer_id and key[1] not in wanted}
            self._tile_build_queued -= dropped
            self._tile_build_queue.clear()
            self._tile_build_queue.extend(kept)

    def _drain_tile_build_queue(self):
        """Build one budget's worth of queued tiles, then yield to the loop."""
        budget = self._TILE_BUILD_BUDGET
        while self._tile_build_queue and budget > 0:
            layer_id, idx = self._tile_build_queue.popleft()
            self._tile_build_queued.discard((layer_id, idx))
            layer = self._layers.get(layer_id)
            # The world may have moved on since this was queued.
            if (layer is None or not layer.visible
                    or not layer.is_fully_loaded() or idx in layer.tiles):
                continue
            self._build_layer_tile(layer, idx)
            budget -= 1
        if self._tile_build_queue:
            self._tile_build_timer.start(0)

    def _build_layer_tile(self, layer: TiledLayer, idx: tuple):
        """Construct and place one coarse tile's pixmap item."""
        tx, ty = idx
        pixmap = layer.create_tile_pixmap(tx, ty)
        if pixmap is None:
            return

        # Parent to the floating-origin group so the tile's *scene*
        # position stays small at deep zoom (setPos below is in world coords).
        item = QGraphicsPixmapItem(pixmap, self._origin_group)

        # Standard axis-aligned scaling for GeoTIFF layers
        px_left, px_top, px_right, px_bottom, tile_west, tile_south, tile_east, tile_north = layer.get_tile_bounds(
            tx, ty)

        pixel_width = px_right - px_left
        pixel_height = px_bottom - px_top
        scale_x = (tile_east - tile_west) / pixel_width
        scale_y = (tile_north - tile_south) / pixel_height

        transform = QTransform()
        transform.scale(scale_x, scale_y)
        item.setTransform(transform)
        item.setPos(tile_west, -tile_north)

        item.setZValue(layer.z_value)
        item.setVisible(layer.visible)

        layer.tiles[idx] = item

    def _clear_layer_tiles(self, layer: TiledLayer):
        """Remove all of a layer's tiles from the scene."""
        for item in layer.tiles.values():
            self._scene.removeItem(item)
        layer.tiles.clear()
        # Queued builds refer to the grid being cleared; a level change would
        # otherwise build tiles for indices that no longer mean the same ground.
        if self._tile_build_queued:
            layer_id = self._path_to_layer.get(layer.file_path)
            if layer_id is not None:
                self._tile_build_queue = deque(
                    k for k in self._tile_build_queue if k[0] != layer_id)
                self._tile_build_queued = {
                    k for k in self._tile_build_queued if k[0] != layer_id}

    # ------------------------------------------------------------------
    # Detail tiles: full-resolution pixels for the visible area only.
    #
    # An image small enough to hold whole is served entirely by the tiles above,
    # cut from one reprojected array. That array is what limits how far a very
    # large mosaic can be zoomed, since it covers the WHOLE image at the
    # displayed level. For those, the coarse array stays on as a backdrop and
    # the detail the zoom actually asks for is read a tile at a time here, so
    # the cost follows the viewport instead of the image.
    # ------------------------------------------------------------------

    def _uses_detail_tiles(self, layer: TiledLayer) -> bool:
        """Whether this layer needs windowed detail rather than the whole image.

        Any georeferenced image whose full-resolution array is bigger than
        a backdrop may be. Zoomed out, the zoom-sized backdrop carries the
        view on its own and no tiles are read; zoomed in, the backdrop stays
        within its budget and windowed tiles carry the detail.

        This used to be gated on the 150 MP memory ceiling instead - only
        an image too large to hold whole got tiles - so a 16 MP image
        zoomed in to 10 m of ground (a label click) decoded and warped the
        whole raster at full resolution: 2,441 ms and 64 MB held, to show
        thirteen metres of four kilometres. One windowed tile of that view
        costs 178 ms and 1 MB. Measured across 1.6.0 to 1.9.5, this was
        the same at every version: not a regression, but the cost users
        were feeling.

        Waterfall mode is excluded: it rewrites bounds into the pixel zone,
        so the geographic tile grid means nothing there.
        """
        return (not self._waterfall_active
                and layer.geo
                and layer.bounds is not None
                and layer._src_crs is not None
                and layer.level_pixel_count(1) > BACKDROP_MAX_PIXELS)

    def _update_detail_tiles(self, layer_id: str, layer: TiledLayer):
        """Bring a layer's detail tiles in line with the current view."""
        if not self._uses_detail_tiles(layer) or not layer.visible:
            self._clear_detail_tiles(layer_id, layer)
            return
        if layer._load_failed is not None:
            # The file could not be read for the backdrop; tiles read it
            # the same way. Asking anyway sent every wanted tile to the
            # pool on every pass until the failure was answered.
            return

        units_per_pixel = self._scene_units_per_pixel()
        level = layer.resolution_level(units_per_pixel)
        if level >= self._backdrop_level(layer, units_per_pixel):
            # The coarse whole-image array is already at least this detailed,
            # so tiles would add nothing. Compared against the level the
            # backdrop is ACTUALLY loaded at - the same expression
            # _desired_level uses, so the two cannot drift apart. Against
            # the 150 MP cap instead, a pyramided mosaic had a band of two
            # or more zoom levels where the backdrop was all there was and
            # every backdrop pixel covered several screen pixels - the
            # range a user zooms through to orient.
            self._clear_detail_tiles(layer_id, layer)
            return

        grid = layer.detail_grid(level)
        if grid is None:
            return
        layer._detail_level = level
        self._detailed.add(layer_id)
        grid_transform, grid_w, grid_h = grid

        view = self._effective_cull_bounds()
        # A quarter-viewport margin on every side: tiles a small pan is
        # about to need start reading early, and tiles it just left stay
        # instead of being discarded at the exact edge and re-read the
        # moment the pan reverses. (Never in Waterfall: its raw layout
        # has no geographic tile grid - _uses_detail_tiles.)
        mx = (view[2] - view[0]) * 0.25
        my = (view[3] - view[1]) * 0.25
        view = (view[0] - mx, view[1] - my, view[2] + mx, view[3] + my)
        wanted = set()
        for tx, ty in tiles_for_bounds(grid_transform, grid_w, grid_h, view,
                                       DETAIL_TILE_SIZE):
            wanted.add((level, tx, ty))
        # Centre-out: the ground the user is looking at sharpens first, and
        # the runaway cap trims the corners rather than everything right of
        # an arbitrary column. (Dispatch below follows this order too - the
        # pool runs FIFO, so enqueue order is arrival order.)
        centre_col, centre_row = ~grid_transform * (
            (view[0] + view[2]) / 2.0, (view[1] + view[3]) / 2.0)
        ctx, cty = centre_col / DETAIL_TILE_SIZE, centre_row / DETAIL_TILE_SIZE
        ordered = sorted(
            wanted,
            key=lambda k: (k[1] - ctx) ** 2 + (k[2] - cty) ** 2)
        # A pathological zoom could ask for thousands; the viewport plus its
        # margin is a few dozen, so the cap only ever trims runaway requests
        # (and keeps the pool from being swamped).
        ordered = ordered[:self._MAX_DETAIL_TILES]
        wanted = set(ordered)

        # Drop what is no longer wanted - including every tile at another
        # level, since the zoom has moved on.
        for key in list(layer.detail_tiles):
            if key not in wanted:
                self._scene.removeItem(layer.detail_tiles.pop(key))
        for key in list(self._pending_tiles):
            if key[0] == layer_id and key[1:] not in wanted:
                self._pending_tiles.pop(key).cancel()

        for key in ordered:
            if key in layer.detail_tiles:
                continue
            if (layer_id,) + key in self._pending_tiles:
                continue
            self._dispatch_tile_load(layer_id, layer, *key)

    def _tile_known_empty(self, layer_id: str, level: int,
                          tx: int, ty: int) -> bool:
        """Has this tile already been read and found to hold no data?"""
        return (level, tx, ty) in self._empty_tiles.get(layer_id, ())

    def _forget_empty_tiles(self, layer_id: str):
        """Drop what was learned about a layer's empty tiles."""
        self._empty_tiles.pop(layer_id, None)

    def _dispatch_tile_load(self, layer_id: str, layer: TiledLayer,
                            level: int, tx: int, ty: int):
        """Queue one detail tile for background reading."""
        if self._tile_known_empty(layer_id, level, tx, ty):
            return          # read once, nothing in it, and that will not change
        if (level, tx, ty) in layer._failed_tiles:
            return          # read once, could not be; nothing has changed since
        signals = _TileLoadSignals()
        self._tile_signals.add(signals)
        signals.finished.connect(self._on_detail_tile_loaded)
        signals.failed.connect(self._on_detail_tile_failed)
        for signal in (signals.finished, signals.failed):
            signal.connect(
                lambda *_a, s=signals: self._tile_signals.discard(s))

        runnable = _TileLoadRunnable(
            layer_id, layer.file_path, level, tx, ty, signals,
            grid=layer.detail_grid(level), dst_crs=self.scene_crs,
            display=layer.display, wraps=layer._wraps)
        self._pending_tiles[(layer_id, level, tx, ty)] = runnable
        self._tile_pool.start(runnable)

    def _on_detail_tile_loaded(self, layer_id: str, level: int, tx: int,
                               ty: int, rgba, runnable=None):
        """Place a finished detail tile above the coarse backdrop."""
        key = (layer_id, level, tx, ty)
        # Only the read this key is actually waiting on may deliver. A
        # cancelled read can finish anyway (the cancel raced its final flag
        # check) and its queued event must not install a tile - nor evict the
        # entry of a newer read for the same key, which would leave that one
        # to arrive "unexpected" and the tile to be read a third time.
        if self._pending_tiles.get(key) is not runnable:
            return
        del self._pending_tiles[key]
        layer = self._layers.get(layer_id)
        if layer is None:
            return
        if rgba is None:
            # Covered by the grid but holding no data - the nodata wedge of
            # a reprojected image, or the blank side of a survey strip.
            # Remembered so the next pass does not read it all over again.
            # (A read that FAILED arrives at _on_detail_tile_failed instead
            # and is not remembered: that one may well be transient.)
            self._empty_tiles.setdefault(layer_id, set()).add((level, tx, ty))
            return
        # The view may have moved on while this was reading.
        if not self._uses_detail_tiles(layer) or not layer.visible:
            return
        # The zoom may have moved to a different level: installing this tile
        # would break the one-level-on-screen invariant until the next update
        # pass happened to cull it.
        if level != layer._detail_level:
            return
        grid = layer.detail_grid(level)
        if grid is None:
            return
        grid_transform, grid_w, grid_h = grid
        x0, y0, x1, y1 = tile_span(grid_w, grid_h, tx, ty, DETAIL_TILE_SIZE)
        if x1 <= x0 or y1 <= y0:
            return

        item = QGraphicsPixmapItem(
            _rgba_pixmap(apply_lut(rgba, layer.display.lut())),
            self._origin_group)
        # The tile as read, kept with its item so a Display Settings slider
        # can redraw it without reading it again; it goes when the item does.
        item.raw_rgba = rgba
        height, width = rgba.shape[:2]
        west, south, east, north = tile_bounds(
            grid_transform, x0, y0, x1, y1)
        transform = QTransform()
        transform.scale((east - west) / width, (north - south) / height)
        item.setTransform(transform)
        item.setPos(west, -north)
        # Above the coarse tiles of every layer, below the labels.
        item.setZValue(layer.z_value + self._DETAIL_Z_OFFSET)
        item.setVisible(layer.visible)

        old = layer.detail_tiles.pop((level, tx, ty), None)
        if old is not None:
            self._scene.removeItem(old)
        layer.detail_tiles[(level, tx, ty)] = item

    def _on_detail_tile_failed(self, layer_id: str, level: int, tx: int,
                               ty: int, runnable=None):
        """A tile that produced nothing is no longer pending.

        A cancelled read may be asked for again when the view returns; one
        that FAILED is remembered on the layer, since the same read would
        fail the same way, until its pixels are dropped and reloaded.
        """
        key = (layer_id, level, tx, ty)
        if self._pending_tiles.get(key) is not runnable:
            return
        del self._pending_tiles[key]
        if getattr(runnable, "_cancelled", False):
            return
        layer = self._layers.get(layer_id)
        if layer is not None:
            layer._failed_tiles.add((level, tx, ty))

    def _clear_detail_tiles(self, layer_id: str, layer: TiledLayer):
        """Remove a layer's detail tiles and cancel any still reading."""
        if layer_id not in self._detailed and not layer.detail_tiles:
            # Nothing asked for since the last clear: no reads in flight
            # to cancel, so the pending table is not scanned (see
            # _detailed). A verdict delivered out of the blue still goes.
            self._forget_empty_tiles(layer_id)
            return
        self._detailed.discard(layer_id)
        layer._detail_level = None
        # The verdicts are per level, and this is what runs when the level
        # changes, so they go with the tiles.
        self._forget_empty_tiles(layer_id)
        for item in layer.detail_tiles.values():
            self._scene.removeItem(item)
        layer.detail_tiles.clear()
        for key in list(self._pending_tiles):
            if key[0] == layer_id:
                self._pending_tiles.pop(key).cancel()

    def _backdrop_level(self, layer: TiledLayer,
                        units_per_pixel: float) -> int:
        """The level of a whole-image array that is only a backdrop.

        Two ceilings, both of which have to hold: no more than the
        backdrop budget can afford, and no finer than the zoom can show.

        The budget alone used to decide it, so every image too large to
        hold whole decoded ~4 MP no matter how far out the view was -
        sighting a survey of big mosaics meant 4 MP per image to draw
        something twenty pixels wide. Measured on a pyramided 36 MP
        GeoTIFF: 268 ms at the 4 MP cap, 16 ms at the level the zoom
        actually wanted, per image, on the same four loader threads.

        Also the answer for a layer nothing has opened yet: there is no
        pyramid to choose from, but a read decimated to what the zoom can
        show is cheap whether or not one turns out to exist, and the read
        reports the real factors either way.
        """
        return layer.budget_level(
            layer.select_overview_level(units_per_pixel),
            BACKDROP_MAX_PIXELS)

    def _desired_level(self, layer: TiledLayer, units_per_pixel: float) -> int:
        """The overview level this layer should be holding at this zoom."""
        if not layer._overviews_known:
            # Nothing has opened this file yet. The read that answers this
            # also reports the real pyramid factors, after which the
            # normal choice applies.
            return self._backdrop_level(layer, units_per_pixel)
        if self._uses_detail_tiles(layer):
            # Windowed tiles carry the detail; this array is only the
            # backdrop behind them.
            return self._backdrop_level(layer, units_per_pixel)
        return layer.select_overview_level(units_per_pixel)

    def _apply_layer_lod(self, layer_id: str, layer: TiledLayer,
                         units_per_pixel: float):
        """Choose the overview level for the current zoom and load it off-thread.

        Never blocks the UI thread: any (re)load is dispatched to the background
        pool. Whatever is already loaded stays on screen as a preview until the
        new level is applied by _on_level_loaded. Panning at a fixed zoom, once
        loaded, is a no-op.
        """
        if layer._load_failed is not None:
            return      # nothing to retry until the imagery could be back
        if not layer._overviews_known:
            if not layer.is_fully_loaded():
                level = self._desired_level(layer, units_per_pixel)
                layer._target_level = level
                self._dispatch_level_load(layer_id, layer, level)
            return
        desired = self._desired_level(layer, units_per_pixel)
        if desired > 1 and layer.level_pixel_count(1) > MAX_LEVEL_PIXELS:
            # Detail is capped rather than zoom-limited; say so once per change
            # so "it stops getting sharper" has a visible reason.
            if layer._target_level != desired:
                debug(f"memory cap: {layer.name} limited to 1/{desired} "
                      f"({layer.level_pixel_count(desired) / 1e6:.0f} MP of "
                      f"{layer.level_pixel_count(1) / 1e6:.0f} MP full res)")
        if (layer.is_fully_loaded() and layer._loaded_level
                and desired > layer._loaded_level):
            freed = (layer.level_pixel_count(layer._loaded_level)
                     - layer.level_pixel_count(desired))
            if freed < _COARSEN_MIN_SAVING:
                # Already small enough that shrinking it further would cost
                # more than it saves. Settle the target where the data is,
                # so nothing keeps asking for a level nobody will load.
                layer._target_level = layer._loaded_level
                return

        layer._target_level = desired

        if layer.is_fully_loaded() and layer._loaded_level == desired:
            # Already showing the desired level. If a load for a *different*
            # level is still in flight (e.g. a high-res refine the user just
            # zoomed back out of), it's now obsolete - cancel it.
            if (layer._loading_level is not None
                    and layer._loading_level != desired):
                self._cancel_layer_load(layer)
            return

        if not layer.is_fully_loaded():
            # Nothing on screen yet: load the cheapest level first for a fast
            # preview; _on_level_loaded then chases the desired level. Only
            # worth it when the wanted level is slow enough to wait for -
            # past the backdrop budget. Below it the target itself is cheap
            # (a 1 MP read of a 16 MP pyramid is ~140 ms) and the preview is
            # a second read and a second paint for nothing: fitting one
            # image among its neighbours issued 20 reads, 8 of them a
            # preview superseded the moment it landed. With no pyramid there
            # is no cheap preview at all - a coarser read costs about what
            # the wanted one does.
            worth_a_preview = (layer.has_overviews()
                               and layer.level_pixel_count(desired)
                               > BACKDROP_MAX_PIXELS)
            preview = layer.coarsest_level() if worth_a_preview else desired
            self._dispatch_level_load(layer_id, layer, preview)
            return

        # Already showing a preview at another level: refine to the target
        # while the current tiles stay on screen (swapped in when ready).
        self._dispatch_level_load(layer_id, layer, desired)

    def _fit_units_per_pixel(self, layer: TiledLayer) -> float | None:
        """Scene units per screen pixel once ``zoom_to_layer`` frames *layer*.

        Mirrors the ``fitInView(..., KeepAspectRatio)`` there, so a layer warmed
        with this lands on the same overview level it will ask for when shown.
        """
        if layer.bounds is None:
            return None
        west, south, east, north = layer.frame_bounds()
        view_width = max(1, self.viewport().width())
        view_height = max(1, self.viewport().height())
        return max((east - west) / view_width, (north - south) / view_height)

    def warm_layers(self, layer_ids: list[str]):
        """Read hidden layers now so showing them later is instant.

        Cycle modes call this with the images either side of the current one.
        Nothing is drawn: the pixels are read on the background pool and held
        on the layer, so stepping onto one only has to build tiles from memory.

        Held images are trimmed to WARM_MAX_PIXELS afterwards, oldest first.
        That bounds a walk through a large group, which nothing did before -
        every image visited stayed in memory until the window closed - while
        still leaving several steps' worth of small images loaded, so stepping
        back through them stays as immediate as it was.
        """
        for layer_id in layer_ids:
            layer = self._layers.get(layer_id)
            # A visible layer is the user's, or the cycle's; not ours to hold.
            if layer is None or layer.visible:
                continue
            units_per_pixel = self._fit_units_per_pixel(layer)
            if units_per_pixel is None:
                continue
            if layer.level_pixel_count(
                    self._desired_level(layer, units_per_pixel)) > WARM_MAX_PIXELS:
                # One image that fills the whole budget would be evicted again
                # on the next step; leave it to load when it is reached.
                debug(f"prefetch: {layer.name} too large to hold ahead")
                continue
            self._warm_hold(layer_id, "cycle", layer)
            self._apply_layer_lod(layer_id, layer, units_per_pixel)
        self._trim_warmed(set(layer_ids))

    def _warm_hold(self, layer_id: str, kind: str, layer) -> None:
        """Enrol a layer in the warm pool as the most recently wanted.

        "offscreen" entries are not charged here: they are still visible
        and carry their own budget in _trim_offscreen.
        """
        self._warm_release(layer_id)
        self._warmed[layer_id] = kind          # most recent last
        if kind == "offscreen":
            return
        # Charge the level actually in memory. Hiding a layer whose refine
        # was cancelled mid-flight leaves _loaded_level data behind while
        # _target_level points at the refine - budgeting the target
        # under-counted a level-1 array by up to the level factor squared.
        resident = (layer._loaded_level if layer.is_fully_loaded()
                    else layer._target_level)
        charge = layer.level_pixel_count(resident or 1)
        self._warmed_charge[layer_id] = charge
        self._warmed_pixels += charge

    def _warm_release(self, layer_id: str) -> None:
        """Take a layer out of the pool, and off the budget with it."""
        self._warmed.pop(layer_id, None)
        self._warmed_pixels -= self._warmed_charge.pop(layer_id, 0)

    def _trim_offscreen(self):
        """Free off-screen pixels beyond the warm budget, oldest first.

        A layer culled from view keeps its array so a small pan back is
        free. _trim_warmed cannot do this job as it stands - it drops any
        entry whose layer is still `visible`, which every culled layer is -
        so off-screen entries are budgeted here, newest kept.
        """
        held = 0
        for layer_id in reversed(list(self._warmed)):     # newest first
            if self._warmed.get(layer_id) != "offscreen":
                continue
            layer = self._layers.get(layer_id)
            if layer is None or not layer.is_fully_loaded():
                self._warm_release(layer_id)
                continue
            resident = layer._loaded_level or 1
            held += layer.level_pixel_count(resident)
            if held <= WARM_MAX_PIXELS:
                continue
            self._cancel_layer_load(layer)
            layer.free_data(self._scene)
            self._warm_release(layer_id)

    def _trim_warmed(self, protect: set):
        """Free held images, least recently wanted first, until within budget.

        Runs once per layer hidden, so it must cost nothing when there is
        nothing to free. It used to add up what every entry held on every
        call - `continue` while under budget rather than stopping - which
        made unchecking a group of k layers quadratic: measured at 1.72 s
        and 12.5 M pool visits for 5,000 hides, inside the toggling dialog.

        The pool keeps its own total now, so the common case returns
        without looking at anything, and the rest walks only as far as it
        actually frees. Evicting from the oldest end until the total fits
        is the same set, in the same order, as the old walk from the newest
        end keeping everything that fitted.
        """
        if self._warmed_pixels <= WARM_MAX_PIXELS:
            return
        for layer_id in list(self._warmed):               # oldest first
            if self._warmed_pixels <= WARM_MAX_PIXELS:
                break
            if self._warmed.get(layer_id) == "offscreen":
                # Culled-from-view entries are still `visible` by design and
                # carry their own budget (_trim_offscreen); leave them be.
                continue
            if layer_id in protect:
                continue
            layer = self._layers.get(layer_id)
            if layer is None or layer.visible:
                # Gone, or switched on since - either way not ours any more.
                self._warm_release(layer_id)
                continue
            self._cancel_layer_load(layer)
            layer.free_data(self._scene)
            self._warm_release(layer_id)

    def clear_warmed_layers(self):
        """Release what warm_layers holds (on leaving a cycle mode).

        Only cycle-warmed entries: layers that joined the pool by being
        hidden are not the cycle's to free - reaching for the ruler mid-
        session must not dump every hidden image's pixels.
        """
        for layer_id in list(self._warmed):
            if self._warmed.get(layer_id) != "cycle":
                continue
            layer = self._layers.get(layer_id)
            if layer is not None and not layer.visible:
                self._cancel_layer_load(layer)
                layer.free_data(self._scene)
            self._warm_release(layer_id)

    def free_layer_data(self, layer_id: str):
        """Release a layer's pixel data, cancelling any in-flight load first.

        Freeing without cancelling let a refine that was already reading
        land seconds later and silently reallocate everything the user had
        just released - on exactly the large-mosaic sessions the Free Group
        action exists for.
        """
        layer = self._layers.get(layer_id)
        if layer is None:
            return
        self._cancel_layer_load(layer)
        self._clear_detail_tiles(layer_id, layer)
        layer.free_data(self._scene)
        # A freed layer holds nothing; leaving it enrolled charged phantom
        # pixels against the warm budget and evicted images that were
        # genuinely held.
        self._warm_release(layer_id)

    def _dispatch_level_load(self, layer_id: str, layer: TiledLayer, level: int):
        """Start a background load of *layer* at *level*.

        Supersedes any pending load for the same layer at a different level
        (rapid zoom cancels the intermediate loads), so at most one load per
        layer is ever active.
        """
        if layer._loading_level == level:
            return  # already loading exactly this level

        # Cancel the previous in-flight load for this layer (different level).
        if layer._pending_runnable is not None:
            debug(f"supersede: {layer.name} level {layer._loading_level} -> {level}")
            layer._pending_runnable.cancel()
            layer._pending_runnable = None

        debug(f"dispatch load: {layer.name} level={level}")
        layer._loading_level = level

        # Count this in-flight load and show the spinner. Each started runnable
        # emits exactly one finished / error / cancelled, which decrements it.
        self._active_loads += 1
        self._update_throbber()

        signals = _LevelLoadSignals()
        self._level_load_signals.add(signals)
        signals.finished.connect(self._on_level_loaded)
        signals.error.connect(self._on_level_load_error)
        signals.cancelled.connect(self._on_level_load_cancelled)
        # Keep the signals object alive until it has delivered, then release it.
        for sig in (signals.finished, signals.error, signals.cancelled):
            sig.connect(lambda *_a, s=signals: self._level_load_signals.discard(s))

        runnable = _LevelLoadRunnable(
            layer_id, layer.file_path, layer.geo, level, signals,
            metadata=layer.header_metadata())
        layer._pending_runnable = runnable
        self._level_load_pool.start(runnable)

    def _cancel_layer_load(self, layer: TiledLayer):
        """Cancel a layer's in-flight background load, if any.

        The runnable's cancelled signal still fires (decrementing the load
        counter), so the spinner clears once the cancelled loads drain.
        """
        if layer._pending_runnable is not None:
            debug(f"cancel load (out of view/hidden): {layer.name} "
                  f"level={layer._loading_level}")
            layer._pending_runnable.cancel()
            layer._pending_runnable = None
            layer._loading_level = None

    def _on_level_loaded(self, layer_id: str, level: int, result: dict,
                         runnable=None):
        """Apply a background-loaded overview level on the UI thread."""
        # Balance the in-flight counter first (one per started runnable), even
        # if the layer was removed while loading.
        self._active_loads = max(0, self._active_loads - 1)
        self._update_throbber()

        layer = self._layers.get(layer_id)
        if layer is None:
            return  # Layer was removed while loading.

        # Only the tracked runnable's result is welcome. A mismatch means the
        # load was cancelled or superseded while this event sat in the queue -
        # applying it anyway is how freed data came back from the dead and how
        # a waterfall relayout got geo pixels pinned onto a stacked layer.
        if layer._pending_runnable is not runnable:
            debug(f"stale level result discarded: {layer.name} level={level}")
            return
        layer._loading_level = None
        layer._pending_runnable = None

        # A newer zoom may have superseded this level; if so, chase the new one.
        if level != layer._target_level:
            # Show it anyway when the layer has nothing on screen. This is the
            # normal first-load path: _apply_layer_lod deliberately asks for the
            # coarsest level as a quick preview while the target level loads, so
            # discarding it here would bin the very preview it just paid for and
            # leave the canvas blank until the (slow) full-resolution read lands.
            # Once something is displayed, a stale level is genuinely obsolete.
            if not layer.is_fully_loaded():
                layer.apply_level_result(result)
                self._frame_data_when_read(layer_id)
                self.layer_read.emit(layer.file_path)
                debug(f"preview level {level}: {layer.name} "
                      f"{layer._width}x{layer._height} "
                      f"(target {layer._target_level})")
                self._clear_layer_tiles(layer)
                # Same guard as the final branch below: a warmed neighbour
                # loading ahead of its turn has nothing to draw yet.
                if layer.visible:
                    self._rebuild_layer_tiles(layer)
            # Re-decide rather than chasing the stored target: the level
            # this result arrived at may well be good enough now, and
            # _apply_layer_lod is where that judgement lives.
            self._apply_layer_lod(layer_id, layer,
                                  self._scene_units_per_pixel())
            return

        first_answer = not layer._overviews_known
        layer.apply_level_result(result)
        self._frame_data_when_read(layer_id)
        self.layer_read.emit(layer.file_path)
        debug(f"applied level {level}: {layer.name} "
              f"{layer._width}x{layer._height}")
        self._clear_layer_tiles(layer)
        # A layer warmed ahead of its turn has no tiles to build yet; they are
        # built from this data the moment it is shown.
        if layer.visible:
            self._rebuild_layer_tiles(layer)
        if first_answer and layer.visible:
            # The pyramid factors have just arrived with this result, so the
            # level chosen without them may be wrong for the current zoom -
            # ask again now rather than waiting for the view to move.
            self._apply_layer_lod(layer_id, layer,
                                  self._scene_units_per_pixel())

    def _frame_data_when_read(self, layer_id: str):
        """A picture of ``layer_id`` has come. If zoom_to_layer framed the
        layer before it had one and its data is not the whole raster, frame
        the data - after this event, so the level's own tile work is done
        first, and only if the view is still where that zoom left it: a
        pan or a zoom in the meantime is the user's, and is kept."""
        waiting = self._frame_waiting
        if waiting is None or waiting[0] != layer_id:
            return
        layer = self._layers.get(layer_id)
        if layer is None or layer._data_fraction is None:
            self._frame_waiting = None      # the raster frame is the data's
            return
        QTimer.singleShot(0, lambda: self._frame_if_still(waiting))

    def _frame_if_still(self, waiting: tuple):
        if self._frame_waiting is not waiting:
            return                          # another zoom since
        self._frame_waiting = None
        layer_id, view = waiting
        now = self._get_view_bounds()
        span = max(abs(view[2] - view[0]), abs(view[3] - view[1]), 1e-9)
        if any(abs(a - b) > span * 1e-6 for a, b in zip(now, view)):
            return                          # the view was moved meanwhile
        self.zoom_to_layer(layer_id)

    def _on_level_load_error(self, layer_id: str, level: int, message: str,
                             runnable=None):
        """Handle a failed background level load."""
        self._active_loads = max(0, self._active_loads - 1)
        self._update_throbber()

        layer = self._layers.get(layer_id)
        # Identity, not (layer_id, level): a stale event matching on level
        # would clear a newer runnable's tracking, leaving it uncancellable
        # and spawning a duplicate load on the next LOD pass.
        if layer is not None and layer._pending_runnable is runnable:
            layer._loading_level = None
            layer._pending_runnable = None
        debug(f"load FAILED: {layer_id} level={level}: {message}")
        if layer is None:
            return
        # Remember it. Nothing consumed this before, so the next tile pass
        # (up to 20 a second while panning) re-dispatched the same failing
        # load: on an unreachable share each open blocks for seconds, the
        # four pool threads fill with dead opens, and every healthy layer
        # queues behind them - the canvas stops loading anything at all,
        # with no message shown.
        first = layer._load_failed is None
        layer._load_failed = message
        if first:
            self.layer_load_failed.emit(layer.file_path, message)

    def _on_level_load_cancelled(self, layer_id: str, level: int,
                                 runnable=None):
        """Handle a cancelled background level load (superseded or culled)."""
        self._active_loads = max(0, self._active_loads - 1)
        self._update_throbber()

        layer = self._layers.get(layer_id)
        if layer is not None and layer._pending_runnable is runnable:
            layer._loading_level = None
            layer._pending_runnable = None

    def _update_throbber(self):
        """Show/hide the loading spinner based on the in-flight load count."""
        active = self._active_loads > 0
        if active:
            self._throbber.start()
        else:
            self._throbber.stop()
        if active != self._loading_active:
            self._loading_active = active
            self.loading_changed.emit(active)


    def _schedule_tile_update(self):
        """Schedule a tile update, coalescing bursts without starving motion.

        Restarting the timer on every call - the previous behaviour - meant a
        source of events faster than 50ms kept it from EVER firing: the
        waterfall glide (removed 2026-12-05) ticked the scrollbar every 16ms,
        so a held Space key dispatched no loads at all and the user glided
        into blank rows while both pools sat idle; a drag or a held key can
        do the same. Arming only when idle turns the trailing debounce
        into a throttle: bursts still coalesce, but sustained motion gets an
        update every 50ms.
        """
        if not self._tile_update_timer.isActive():
            self._tile_update_timer.start(50)

    def set_layer_visibility(self, layer_id: str, visible: bool):
        """Show or hide a layer."""
        if layer_id in self._layers:
            layer = self._layers[layer_id]
            layer.set_visibility(visible)
            if visible:
                self._visible_layer_ids.add(layer_id)
            else:
                self._visible_layer_ids.discard(layer_id)
            for item in layer.detail_tiles.values():
                item.setVisible(visible)
            if self._waypoint_items and layer._wraps:
                self._place_waypoints_again()       # retest map R2, 2.10.3
            if visible:
                # Switched on, so it is the user's again and not the
                # pool's. The trim used to notice this only when it next
                # walked the whole pool; now that it stops early, an
                # entry nobody drops would charge the budget for a layer
                # on screen. "offscreen" entries are visible BY DESIGN -
                # culled from view, not switched off - so they stay.
                if self._warmed.get(layer_id) != "offscreen":
                    self._warm_release(layer_id)
                # Deferred: a cycle step toggles visibility BEFORE it
                # zooms, and updating synchronously here evaluated the
                # LOD at the previous image's zoom - loading a level the
                # step was about to discard. One throttled update after
                # the zoom serves both.
                self._schedule_tile_update()
            else:
                # Hidden layers shouldn't keep loading in the background.
                self._cancel_layer_load(layer)
                self._clear_detail_tiles(layer_id, layer)
                # A hidden layer's pixels used to be kept forever, outside
                # every budget - hide fifty large images and they all stayed
                # in memory until the window closed. It joins the warm pool
                # instead: re-showing it stays instant while the budget
                # allows, and the least recently hidden are released once it
                # does not. (Free Group remains the explicit release.)
                if layer.is_fully_loaded():
                    self._warm_hold(layer_id, "hidden", layer)
                    self._trim_warmed(set())
            # For non-geo layers, toggle associated label markers
            if not layer.geo:
                self._set_label_visibility_for_image(layer.file_path, visible)
            # ...and in Waterfall, the labels projected onto it too.
            self._show_projections_on(layer_id, visible)
            # Which of an object's labels is drawn may follow (2.9.2).
            self._schedule_marker_pass()
            # Force viewport update to ensure cursor appears on top of tiles
            self.viewport().update()

    def refresh_layer_from_file(self, layer_id: str) -> bool:
        """The layer's file changed - cropped since the project recorded
        it (2.8.6): its geometry read from the file again, its pixels
        dropped, and loaded again if it is showing."""
        layer = self._layers.get(layer_id)
        if layer is None or not layer.geo:
            return False
        self._cancel_layer_load(layer)
        self._clear_detail_tiles(layer_id, layer)
        layer.free_data(self._scene)
        self._warm_release(layer_id)
        try:
            layer._load_bounds_only()
        except Exception as exc:  # noqa: BLE001 - the file as it is
            debug(f"refresh layer: cannot read {layer.file_path}: "
                  f"{type(exc).__name__}: {exc}")
            return False
        self._invalidate_world_rect()
        if layer.visible:
            self._schedule_tile_update()
        self.viewport().update()
        return True

    def update_layer_order(self, layer_order: list[str]):
        """Update the rendering order of layers."""
        self._layer_order = layer_order
        self._layer_order_stale = 0      # the caller's list is authoritative
        self._update_z_order()

    def _update_z_order(self):
        """Update z-values based on layer order."""
        for i, layer_id in enumerate(self._layer_order):
            if layer_id in self._layers:
                self._layers[layer_id].set_z_value(i)
        self._next_z = len(self._layer_order)

    def _get_label_z_base(self) -> float:
        """Base z-value for overlay items, as an offset within the overlays.

        Overlays used to be stacked against the layers by counting them, which
        meant re-stamping every marker whenever the count changed. They are in
        _overlay_group now, so the only thing left to order is overlays among
        themselves and this is a fixed base. Kept as a method because the
        ruler and measurement lines are top-level scene items rather than
        group members, and still need a value above the origin group's zero.
        """
        return 1.0

    def remove_layer(self, layer_id: str):
        """Remove a layer from the canvas."""
        if layer_id in self._layers:
            file_path = self._layers[layer_id].file_path
            wraps = (bool(self._waypoint_items)
                     and self._layers[layer_id]._wraps)
            self._cancel_layer_load(self._layers[layer_id])
            self._clear_detail_tiles(layer_id, self._layers[layer_id])
            self._layers[layer_id].remove_from_scene(self._scene)
            del self._layers[layer_id]
            self._layers_by_name_group = None
            if file_path in self._path_to_layer:
                del self._path_to_layer[file_path]
            if wraps:
                self._place_waypoints_again()       # retest map R2, 2.10.3
            self._visible_layer_ids.discard(layer_id)
            # No loaded image is hiding its labels any more.
            self._hidden_image_keys.discard(self._image_key(file_path))
            self._warm_release(layer_id)
            self._invalidate_world_rect()
            # Not removed from _layer_order here: that is a linear scan, and
            # the panel emits one of these per layer in a removed subtree.
            # Both readers of the order skip ids that are not in _layers, so
            # the id can wait for a rebuild that costs one pass for all of
            # them rather than one pass each.
            self._layer_order_stale += 1
            if self._layer_order_stale > max(64, len(self._layer_order) // 4):
                self._compact_layer_order()

    def _compact_layer_order(self):
        """Drop the ids of removed layers from the render order, in one pass."""
        self._layer_order = [layer_id for layer_id in self._layer_order
                             if layer_id in self._layers]
        self._layer_order_stale = 0

    def shutdown(self, wait_ms: int = 2000):
        """Stop the background pools, for a window that is going away.

        Both pools are parented to this canvas, so ~QThreadPool runs when
        it is destroyed - and that blocks until every RUNNING and every
        QUEUED runnable has finished. The runnables bail out early only
        when they are cancelled, and nothing cancelled them at close, so
        closing during a cycle prefetch of large mosaics left the process
        alive with no window for the sum of everything queued: a hang, as
        far as Task Manager and the user are concerned, and long enough
        for a relaunch to race it over the recovery file.

        So: cancel what is in flight, drop what is merely queued, and
        wait only briefly for the threads to notice. The wait is bounded
        for the same reason the group-preload wait is - a read stalled on
        a dead share answers nothing, and the process is going away
        regardless.
        """
        for layer in self._layers.values():
            self._cancel_layer_load(layer)
        for key in list(self._pending_tiles):
            runnable = self._pending_tiles.pop(key)
            if runnable is not None:
                runnable.cancel()
        self._tile_build_queue.clear()
        self._tile_build_queued.clear()
        for pool in (self._level_load_pool, self._tile_pool):
            pool.clear()               # queued but not yet started: dropped
            pool.waitForDone(wait_ms)

    def clear_layers(self):
        """Remove all layers from the canvas, and stop their work.

        Cancelling the in-flight loads matters as much as dropping the
        layers: the runnables do not check whether their layer still
        exists until they have finished reprojecting it, so a project
        closed mid-load used to keep four worker threads busy on imagery
        nobody would ever see - and the next project's first loads queued
        behind them.
        """
        # The project is going away (New, Open, Open Recovery): what was
        # waiting on one of its labels ends with it, and its measurement
        # goes (hunt M13, 2.10.2).
        self.end_gestures()
        self._clear_ruler()
        if self._waterfall_active:
            # Nothing to restore the saved bounds onto once the layers are
            # gone; leaving the flag set hides waypoints and suppresses
            # detail tiles for whatever loads next.
            self.clear_waterfall()
        for layer_id in list(self._layers.keys()):
            layer = self._layers[layer_id]
            self._cancel_layer_load(layer)
            self._clear_detail_tiles(layer_id, layer)
            layer.remove_from_scene(self._scene)
        self._tile_build_queue.clear()
        self._tile_build_queued.clear()
        self._tile_build_timer.stop()
        self._layers.clear()
        self._layers_by_name_group = None
        self._active_image_key = None
        self._hidden_image_keys.clear()
        self._visible_layer_ids.clear()
        self._empty_tiles.clear()
        self._detailed.clear()
        self._world_rect_cache = None
        self._layer_order_stale = 0
        self._next_z = 0
        self._warmed.clear()
        self._warmed_charge.clear()
        self._warmed_pixels = 0
        self._layer_order.clear()
        self._path_to_layer.clear()
        self._pixel_zone_groups.clear()
        self._pixel_zone_next_x = PIXEL_ZONE_ORIGIN_X
        self._hard_negative_paths.clear()

    def set_layer_group(self, layer_id: str, group_path: str):
        """Set the group path for a layer."""
        if layer_id in self._layers:
            self._layers[layer_id].group_path = group_path
            self._layers_by_name_group = None
            # Another group may draw it differently.
            self.set_layer_display(
                layer_id, self._resolve_display(self._layers[layer_id]))

    # ------------------------------------------------------------------
    # Display Settings: which bands a layer draws, and how
    # ------------------------------------------------------------------

    def set_display_resolver(self, resolver):
        """Install ``resolver(file_path, group_path) -> DisplaySettings``.

        The main window answers from the project's per-group settings.
        Without one every layer draws the default way.
        """
        self._display_resolver = resolver

    def _resolve_display(self, layer) -> "display_settings.DisplaySettings":
        resolver = getattr(self, "_display_resolver", None)
        if resolver is None:
            return display_settings.DEFAULT
        try:
            found = resolver(layer.file_path, layer.group_path)
        except Exception as exc:  # noqa: BLE001 - never fail a draw on it
            debug(f"display resolve failed: {type(exc).__name__}: {exc}")
            return display_settings.DEFAULT
        return found or display_settings.DEFAULT

    def refresh_display(self):
        """Re-ask every layer's settings, after they changed somewhere."""
        for layer_id, layer in list(self._layers.items()):
            self.set_layer_display(layer_id, self._resolve_display(layer))

    def set_layer_display(self, layer_id: str, settings) -> None:
        """Draw one layer through ``settings``.

        Other bands mean the pixels held are the wrong ones: they are
        dropped and read again the next time the view wants them. Only the
        adjustments changing is a redraw of the tiles already on screen,
        from what is in memory - no file access, so a slider can drive it.
        """
        layer = self._layers.get(layer_id)
        if layer is None or settings is None or layer.display == settings:
            return
        old, layer.display = layer.display, settings
        if old.band_choice() != settings.band_choice():
            self.free_layer_data(layer_id)
            self._schedule_tile_update()
            return
        self._redraw_layer_pixels(layer)

    def _redraw_layer_pixels(self, layer) -> None:
        for idx, item in layer.tiles.items():
            pixmap = layer.create_tile_pixmap(*idx)
            if pixmap is not None:
                item.setPixmap(pixmap)
        lut = layer.display.lut()
        for item in layer.detail_tiles.values():
            raw = getattr(item, "raw_rgba", None)
            if raw is not None:
                item.setPixmap(_rgba_pixmap(apply_lut(raw, lut)))

    def is_path_loaded(self, file_path: str) -> bool:
        """Check if a file path is already loaded as a layer."""
        return canonical_path(file_path) in self._path_to_layer

    def get_layer_file_path(self, layer_id: str) -> str | None:
        """Get the file path for a layer."""
        if layer_id in self._layers:
            return self._layers[layer_id].file_path
        return None

    def get_layer_group(self, layer_id: str) -> str | None:
        """Get the group path a layer sits in ("" when ungrouped)."""
        if layer_id in self._layers:
            return self._layers[layer_id].group_path
        return None

    def get_layer_infos(self) -> list[dict]:
        """Return per-layer info for all loaded layers, in display order.

        Each dict has keys ``layer_id``, ``file_path``, ``group_path``,
        ``name`` and ``geo``. Used by the optimized-export feature to mirror the
        layer tree structure and locate the source rasters.
        """
        infos = []
        for layer_id in self._layer_order:
            layer = self._layers.get(layer_id)
            if layer is None:
                continue
            infos.append({
                "layer_id": layer_id,
                "file_path": layer.file_path,
                "group_path": layer.group_path,
                "name": layer.name,
                "geo": layer.geo,
                "visible": layer.visible,
            })
        return infos

    def get_layer(self, layer_id: str) -> TiledLayer | None:
        """Get the TiledLayer object for a given layer ID."""
        return self._layers.get(layer_id)

    def get_layer_source_dimensions(self, layer_id: str) -> tuple[int, int]:
        """Get the original source dimensions (width, height) for a layer."""
        if layer_id in self._layers:
            layer = self._layers[layer_id]
            return layer._src_width, layer._src_height
        return 0, 0

    def get_layer_transform(self, layer_id: str) -> tuple:
        """Get the affine transform and CRS for a layer.

        Returns:
            Tuple of (affine, crs) where affine is an Affine transform and
            crs is a rasterio CRS, or (None, None) if layer not found.
        """
        if layer_id in self._layers:
            layer = self._layers[layer_id]
            return layer._src_transform, layer._src_crs
        return None, None

    def zoom_to_layer(self, layer_id: str, immediate: bool = False):
        """Zoom the view to fit a specific layer's bounds.

        ``immediate`` runs the tile update now rather than on the throttle
        (see _schedule_tile_update). The throttle exists to coalesce motion
        - a wheel, a pan, a glide - and a cycle step is not motion: it is
        one event whose image is usually already in memory, and the 50 ms
        wait was most of what a step cost (measured ~65 ms from key to
        picture, ~15 without it).
        """
        if layer_id not in self._layers:
            return

        # The data, not the raster: empty rows and columns round an image
        # left it off to one side of the view (2026-11-20; frame_bounds).
        layer = self._layers[layer_id]
        self._fit_world(layer.frame_bounds())
        # Never read yet - the first image of a cycle, one not read ahead:
        # the raster is framed now, and its data once the picture shows
        # where that is, if nothing has moved the view meanwhile
        # (_frame_data_when_read). A picture let go left its fraction.
        self._frame_waiting = (
            (layer_id, self._get_view_bounds())
            if layer._rgba_data is None and layer._data_fraction is None
            else None)
        self._tiles_after_zoom(immediate)

    def zoom_to_world(self, bounds: tuple, immediate: bool = False):
        """Fit the view to ``bounds`` (west, south, east, north, Web
        Mercator) - a cycle's stop at an object (2.10.8). As
        zoom_to_layer, ``immediate`` updates the tiles now."""
        self._fit_world(bounds)
        self._frame_waiting = None
        self._tiles_after_zoom(immediate)

    def _fit_world(self, bounds: tuple):
        west, south, east, north = bounds
        # The floating origin stays where it is: the fit below rebases it
        # (_maybe_rebase_origin) only when the layer lies far enough off
        # for device coordinates to overflow. It used to move on every
        # call: a cycle step onto the next image of a survey shifted the
        # group under every marker and tile, and Qt re-indexed all of
        # them - 46 ms a step at 20,000 labels (audit 2026-10-28 P8).
        rect = self._world_rect_to_scene(
            QRectF(west, -north, east - west, north - south))
        self._fit_view(rect)
        # Markers are sized in scene units against the view scale, so a
        # zoom that skips this leaves them sub-pixel (after stepping out
        # from a metre-scale wheel zoom) or covering the image (after a
        # whole-project view). Cycle mode reaches here on every step.
        self.update_label_markers_scale()

    def _tiles_after_zoom(self, immediate: bool):
        if immediate:
            # After the fit above, never before it: a cycle step switches
            # its image on BEFORE zooming, and an update judged at the
            # previous image's zoom loads a level the step then discards
            # (which is why set_layer_visibility defers).
            self._tile_update_timer.stop()
            self._update_visible_tiles()
        else:
            # On the next turn of the event loop, not behind the motion
            # throttle: a zoom to a layer is one event, and the 50 ms the
            # throttle keeps a pan's passes apart was dead time here - the
            # image asked for started reading 50 ms late. The loop turn
            # still folds whatever else the caller changes (a layer
            # switched on just before, say) into the one pass.
            self._tile_update_timer.start(0)

    def zoom_to_point(self, lon: float, lat: float, size_meters: float = 10.0,
                      layer_id: "str | None" = None):
        """Zoom the view to center on a point with a given GROUND extent.

        Args:
            lon: Longitude (WGS84)
            lat: Latitude (WGS84)
            size_meters: The width/height of the view in metres ON THE
                GROUND (default 10m)
            layer_id: The layer the point is on, when it is on one (a
                label's): on a layer across the 180 degree meridian a
                point on the far side is shown past the scene's east
                edge, where its marker is (hunt M5, 2.10.2).

        Web Mercator metres are stretched by 1/cos(latitude), so asking for
        a 10 m view in scene units gives 7.7 m of ground at 40 degrees and
        5 m at 60. Two of the three callers divided that out themselves and
        the third did not, so "Zoom to Label" framed a tighter view than
        the other two the further north you worked. The correction belongs
        here, once, where a fourth caller cannot forget it.
        """
        # Convert point to Web Mercator
        center_x, center_y = self._wgs84_to_web_mercator(lon, lat)
        if center_x < 0.0 and layer_id is not None:
            layer = self._layers.get(layer_id)
            if layer is not None and layer._wraps:
                center_x += WORLD_WIDTH
        elif layer_id is None:
            # Go to coordinates, Go to waypoint (retest map R2, 2.10.3).
            center_x = self._ground_x(center_x, center_y)

        mercator_size = size_meters / max(math.cos(math.radians(lat)), 1e-6)
        half_size = mercator_size / 2

        west = center_x - half_size
        east = center_x + half_size
        south = center_y - half_size
        north = center_y + half_size

        # Rebase the floating origin onto the point so scene coords stay small.
        self._reset_origin_group(QPointF(center_x, -center_y))
        # Create rect in world coords (Y flipped), then shift to scene coords.
        rect = self._world_rect_to_scene(
            QRectF(west, -north, east - west, north - south))
        self._fit_view(rect)
        self._schedule_tile_update()
        self.update_label_markers_scale()

    # How far around a fit's target the scene rect reaches, in multiples of
    # the target's larger side: enough for the view to hold the target at
    # any window shape (the fit pads the short side by the aspect ratio).
    _FIT_REACH = 8.0

    def _fit_view(self, rect: QRectF):
        """Fit the view to ``rect`` (scene coords) - and always arrive.

        QGraphicsView.fitInView resets the zoom to 1:1 and then scales to
        the fit, and each step moves the scrollbars, which calls
        scrollContentsBy and through it _refresh_scene_rect - mid-fit. At
        a small final scale the second step clamps the scrollbar to the
        edge of the current scene rect; the refresh saw a view at the
        edge and rolled the rect THERE, and the closing centerOn was then
        trapped inside that window, far from the target. Nothing ever
        rolled it back: every later zoom was clamped the same way, so an
        image switched on and zoomed to showed nothing until the app was
        restarted. Reported 2026-10-01 from waterfall mode, whose
        pixel-zone scale is small enough to hit it after scrolling less
        than one large image and then zooming to a layer.

        So nothing rolls while fitting (the wheel zoom has always done
        the same), and before the fit the scene rect becomes a window
        around the target - which makes the target reachable whatever the
        rect was, one already stranded included.
        """
        reach = max(rect.width(), rect.height(), 1e-6) * self._FIT_REACH
        suppressed = self._suppress_scene_rect
        self._suppress_scene_rect = True
        try:
            self.setSceneRect(rect.adjusted(-reach, -reach, reach, reach))
            self.fitInView(rect, Qt.KeepAspectRatio)
        finally:
            self._suppress_scene_rect = suppressed
        self._refresh_scene_rect()

    def centre_view_on(self, scene_point: QPointF):
        """Centre the view on a scene point, at the current zoom - and
        always arrive.

        centerOn alone is clamped by the scene rect, and that is only a
        window rolled around wherever the view last was: a point further
        off than the window reaches was approached, not reached. Same
        cure as _fit_view - a window around the target first.
        """
        view = self.mapToScene(self.viewport().rect()).boundingRect()
        reach_x = view.width() * (0.5 + self._SCENE_RECT_MARGIN)
        reach_y = view.height() * (0.5 + self._SCENE_RECT_MARGIN)
        suppressed = self._suppress_scene_rect
        self._suppress_scene_rect = True
        try:
            self.setSceneRect(QRectF(scene_point.x() - reach_x,
                                     scene_point.y() - reach_y,
                                     2 * reach_x, 2 * reach_y))
            self.centerOn(scene_point)
        finally:
            self._suppress_scene_rect = suppressed
        self._refresh_scene_rect()
        self._schedule_tile_update()

    def wheelEvent(self, event: QWheelEvent):
        """Zoom in/out with the mouse wheel, centred on the cursor.

        Zoom depth is only limited by a tiny minimum view size (metre-scale is
        fine); overflow is avoided by the rolling scene rect below rather than a
        zoom cap.

        The point under the cursor is kept fixed by manual anchoring based on
        event.pos() (NOT Qt's AnchorUnderMouse, which reads the OS cursor and
        misbehaves with our rolling scene rect): record the scene point under
        the cursor, scale about nothing, then re-centre so that same point lands
        back under the cursor. The floating origin keeps scene coordinates small,
        so centerOn never clamps and this stays accurate at any zoom. Done in
        scene coordinates, so it is unaffected by view rotation.
        """
        self._hover_end()
        dy = event.angleDelta().y()
        if dy == 0:
            # A horizontal wheel, a tilt-wheel, or a two-finger sideways
            # swipe: every one of those used to fall into the else branch
            # below and zoom OUT, so a stray gesture threw the view out by
            # an order of magnitude.
            event.ignore()
            return
        # One notch of a classic wheel (120 units) zooms 1.15x. A fine
        # wheel or a touchpad reports a fraction of a notch per event, and
        # used to zoom the full 1.15x on each of them.
        factor = 1.15 ** (abs(dy) / 120.0)
        if dy > 0:
            view_rect = self.mapToScene(self.viewport().rect()).boundingRect()
            if (view_rect.width() / factor < self._MIN_VIEW_SIZE
                    or view_rect.height() / factor < self._MIN_VIEW_SIZE):
                return  # at the minimum view size
            zoom = factor
        else:
            zoom = 1 / factor

        # Scene point under the cursor before zooming.
        anchor_scene = self.mapToScene(event.pos())
        # Scale + anchor correction with the scene-rect roll suppressed so it
        # can't re-enter (via scrollContentsBy) mid-correction.
        self._suppress_scene_rect = True
        try:
            prev_anchor = self.transformationAnchor()
            self.setTransformationAnchor(QGraphicsView.NoAnchor)
            self.scale(zoom, zoom)
            self.setTransformationAnchor(prev_anchor)
            # Shift the view so the same scene point sits back under the cursor.
            # centerOn(P) maps the cursor to P + K (K constant at this scale);
            # currently it maps to anchor + drift, so target P = center - drift.
            drift = self.mapToScene(event.pos()) - anchor_scene
            if not drift.isNull():
                center = self.mapToScene(self.viewport().rect().center())
                self.centerOn(center - drift)
        finally:
            self._suppress_scene_rect = False

        # Now roll the scene rect once (view-preserving) so deep zoom never
        # overflows Qt's int coordinates without disturbing the anchor.
        self._refresh_scene_rect()
        self._schedule_tile_update()
        self.update_label_markers_scale()

    def _world_scene_rect(self) -> QRectF:
        """Outer bound the pannable area is clamped to.

        The full Web Mercator + pixel-zone extent (so you can pan freely
        into empty space well beyond the loaded imagery), expanded to
        include any loaded layers - in Waterfall too. It was clamped to the
        stack of images there while the mode glided along it; one image at
        a time (2026-12-05), that clamp no taller than the view of a short
        group took the vertical scrollbar away just after a step's fit,
        widening the view - the image framed loosely and off-centre, and
        the refit to its data taken for a move of the user's.
        """
        cached = self._world_rect_cache
        if cached is not None and cached[0] == len(self._layers):
            # The count is belt and braces: an explicit invalidation covers
            # a layer that MOVED, and this covers one that appeared or went
            # without telling us.
            rect = cached[1]
        else:
            rect = QRectF(self._world_rect_base)
            for layer in self._layers.values():
                if layer.bounds is None:
                    continue
                west, south, east, north = layer.bounds
                # With the layer's own size of room round it: one at the
                # edge of the area is still centred when framed whole -
                # a Waterfall group laid out deeper than the base area
                # (2026-12-05) was framed with its last image pushed to
                # the bottom of the view. Inside the base it changes
                # nothing.
                room = max(east - west, north - south)
                rect = rect.united(
                    QRectF(west - room, -north - room,
                           east - west + 2 * room, north - south + 2 * room))
            self._world_rect_cache = (len(self._layers), QRectF(rect))
        # _world_rect_base and layer bounds are in world coords; the clamp is
        # used in scene coords, so shift by the floating origin.
        return self._world_rect_to_scene(rect)

    def _invalidate_world_rect(self):
        """Forget the cached world clamp: some layer's bounds have moved."""
        self._world_rect_cache = None

    def _shift_raw_scene_overlays(self, dx: float, dy: float):
        """Carry the raw-scene overlays across a floating-origin move.

        The ruler's items are deliberately NOT parented to _origin_group -
        they want cosmetic pens and they outlive the gesture that drew
        them - so everything in raw scene coordinates has to be shifted by
        hand when the origin moves, or it ends up drawn over unrelated
        ground. The stored START POINT goes with the items: a line
        measured against a start left behind in the old frame is wrong by
        the whole origin delta.
        """
        for item in (self._ruler_line, self._ruler_text):
            if item is not None:
                item.moveBy(-dx, -dy)
        if self._ruler_start is not None:
            self._ruler_start = QPointF(self._ruler_start.x() - dx,
                                        self._ruler_start.y() - dy)

    def _reset_origin_group(self, world_pt: QPointF):
        """Set the floating origin to `world_pt` without preserving the view.

        Used before an explicit fitInView (zoom-to-layer/point), which sets the
        view itself. `world_pt` is in world coords (x=easting, y=-northing).
        """
        dx = world_pt.x() - self._origin.x()
        dy = world_pt.y() - self._origin.y()
        self._origin = QPointF(world_pt)
        self._origin_group.setPos(-world_pt.x(), -world_pt.y())
        self._shift_raw_scene_overlays(dx, dy)

    def _rebase_origin(self, world_pt: QPointF):
        """Move the floating origin to `world_pt`, keeping the view on the same
        world location. Keeps scene coordinates near zero so `coord * scale`
        never overflows Qt's int device coordinates at deep zoom."""
        vc_scene = self.mapToScene(self.viewport().rect().center())
        vc_world = QPointF(vc_scene.x() + self._origin.x(),
                           vc_scene.y() + self._origin.y())
        view = self.mapToScene(self.viewport().rect()).boundingRect()
        # How far the scene shifts under everything (the origin group moves
        # by -delta; the raw-scene overlays follow in the helper below).
        dx = world_pt.x() - self._origin.x()
        dy = world_pt.y() - self._origin.y()
        self._origin = QPointF(world_pt)
        self._origin_group.setPos(-world_pt.x(), -world_pt.y())
        self._shift_raw_scene_overlays(dx, dy)
        new_center = QPointF(vc_world.x() - world_pt.x(),
                             vc_world.y() - world_pt.y())
        w = max(view.width(), 1e-9)
        h = max(view.height(), 1e-9)
        window = QRectF(new_center.x() - 3 * w, new_center.y() - 3 * h,
                        6 * w, 6 * h)
        self._suppress_scene_rect = True
        try:
            self.setSceneRect(window)
            self.centerOn(new_center)
        finally:
            self._suppress_scene_rect = False

    def _maybe_rebase_origin(self, scale: float):
        """Rebase the floating origin onto the view if the view centre's scene
        coordinate has wandered far enough that `coord * scale` risks overflow.
        Skipped mid ruler drag (its items live in raw scene coords)."""
        if self._ruler_dragging:
            return
        vc = self.mapToScene(self.viewport().rect().center())
        if max(abs(vc.x()), abs(vc.y())) * scale > self._REBASE_DEVICE_THRESHOLD:
            self._rebase_origin(QPointF(vc.x() + self._origin.x(),
                                        vc.y() + self._origin.y()))

    @staticmethod
    def _scene_rect_is_comfortable(cur: QRectF, view: QRectF,
                                   world: "QRectF | None") -> bool:
        """Whether the scene rect ``cur`` can stay as it is for ``view``.

        Each edge wants a viewport of slack beyond the view - or to be
        sitting on the clamp (``world``) already, where there is no more to
        give. And the rect must lie inside the clamp.

        Both halves matter. Without "inside the clamp" a clamp that
        TIGHTENS was never applied: a rect rolled before waterfall mode
        stayed comfortable at the size of the whole world, the stack's
        clamp was never reached, and a held Space glided off the end of
        the stack into empty canvas for as long as it was held (found
        2026-10-01). Without "or on the clamp" a rect clipped to something
        narrower than three viewports - the stack, always - was never
        comfortable, re-rolled on every scroll, and each re-roll re-centres
        to a whole pixel: the glide ran a pixel a tick fast.

        A rect that does not touch the clamp at all (the view is somewhere
        the clamp does not cover) is judged on slack alone.
        """
        slack_x, slack_y = view.width(), view.height()
        if world is None or not world.intersects(cur):
            return (view.left() - cur.left() >= slack_x
                    and cur.right() - view.right() >= slack_x
                    and view.top() - cur.top() >= slack_y
                    and cur.bottom() - view.bottom() >= slack_y)
        eps = 1e-9 * max(world.width(), world.height(), 1.0)
        if not world.adjusted(-eps, -eps, eps, eps).contains(cur):
            return False
        return ((view.left() - cur.left() >= slack_x
                 or cur.left() <= world.left() + eps)
                and (cur.right() - view.right() >= slack_x
                     or cur.right() >= world.right() - eps)
                and (view.top() - cur.top() >= slack_y
                     or cur.top() <= world.top() + eps)
                and (cur.bottom() - view.bottom() >= slack_y
                     or cur.bottom() >= world.bottom() - eps))

    def _refresh_scene_rect(self):
        """Roll the scene rect to a bounded window around the current view.

        Only re-rolls when the view nears the current rect's edge or the rect
        maps to too many device pixels (i.e. after zooming in), so ordinary
        panning within the window is a no-op. Clamped to the full world extent
        (Web Mercator + pixel zone) so you can still pan freely into empty
        space around the imagery.
        """
        if self._suppress_scene_rect:
            return
        scale = self._view_scale()
        if scale <= 0:
            return
        # Keep the view near the scene origin so scene_coord * scale stays within
        # int range (prevents the deep-zoom overflow for far-from-origin data).
        self._maybe_rebase_origin(scale)
        view = self.mapToScene(self.viewport().rect()).boundingRect()
        if view.width() <= 0 or view.height() <= 0:
            return

        cur = self.sceneRect()
        world = self._world_scene_rect()
        device_extent = max(cur.width(), cur.height()) * scale
        if (device_extent <= self._SCENE_RECT_DEVICE_TARGET
                and self._scene_rect_is_comfortable(cur, view, world)):
            return

        margin = self._SCENE_RECT_MARGIN
        window = QRectF(
            view.left() - margin * view.width(),
            view.top() - margin * view.height(),
            view.width() * (1 + 2 * margin),
            view.height() * (1 + 2 * margin))
        target = window
        if world is not None:
            if world.width() <= window.width() and world.height() <= window.height():
                target = world  # whole world fits: no rolling needed
            else:
                clipped = window.intersected(world)
                if not clipped.isEmpty():
                    target = clipped

        # Changing the scene rect changes the scrollbar ranges, which otherwise
        # shifts the view (the same scrollbar value maps to a new scene point).
        # Re-centre on the current scene centre afterwards so rolling the rect
        # never moves the view - callers rely on this to keep the cursor anchor.
        view_center = self.mapToScene(self.viewport().rect().center())
        self._suppress_scene_rect = True
        try:
            self.setSceneRect(target)
            self.centerOn(view_center)
        finally:
            self._suppress_scene_rect = False

    def scrollContentsBy(self, dx: int, dy: int):
        """Called when view is scrolled (panned)."""
        super().scrollContentsBy(dx, dy)
        self._refresh_scene_rect()
        self._schedule_tile_update()

    def show_notice(self, text: str):
        """A short, non-blocking message over the view (see CanvasNotice)."""
        if self._notice is None:
            self._notice = CanvasNotice(self)
        self._notice.flash(text)

    def notice(self) -> "CanvasNotice | None":
        return self._notice

    def resizeEvent(self, event):
        """Called when view is resized."""
        super().resizeEvent(event)
        if self._notice is not None and self._notice.is_showing():
            self._notice.reposition()
        self._refresh_scene_rect()
        self._schedule_tile_update()

    def set_mode(self, mode: CanvasMode):
        """Set the canvas interaction mode."""
        # Switching modes ends any in-progress ruler measurement.
        self._clear_ruler()
        # Chain linking only makes sense while labels are clickable.
        if mode not in LABELING_MODES and self._chain_link_active:
            self.set_chain_link_mode(False)
        # A move waits for a click in the mode it was asked in.
        self.cancel_move_mode()
        # So does a box link: it takes every press whatever the mode,
        # and left armed its drag linked what it boxed in Pan mode and
        # panned nothing (hunt M13, 2.10.2). A pending "Link with" is
        # kept: it acts on a click in a labelling mode only, and Pan is
        # the one way to drag the map to a partner out of view with it
        # pending (a right press in a labelling mode cancels it).
        if self._box_link_anchor is not None:
            self._exit_box_link_mode()
        self._mode = mode
        if mode == CanvasMode.PAN:
            # We handle panning manually
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.OpenHandCursor)
            self._pan_active = False
        elif mode == CanvasMode.LABEL:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(_crosshair_cursor())
        elif mode == CanvasMode.RULER:
            # Ruler mode: left-drag to measure distance; wheel still zooms.
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(_crosshair_cursor())
            self._ruler_dragging = False
        elif mode in CYCLE_MODES:
            # Cycle mode: left click labels, right drag pans, wheel zooms
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(_crosshair_cursor())
            self._cycle_panning = False

    def set_current_class(self, class_name: str):
        """Set the current class for labeling."""
        self._current_class = class_name

    def get_current_class(self) -> str:
        """Get the current class for labeling."""
        return self._current_class

    def mousePressEvent(self, event):
        """Handle mouse press for labeling."""
        self._hover_end()
        # Box-link mode intercepts clicks the same way: left press starts
        # (or restarts) the box, right click cancels the mode.
        if self._box_link_anchor is not None:
            if event.button() == Qt.LeftButton:
                self._box_link_origin = event.pos()
                if self._box_link_band is None:
                    self._box_link_band = QRubberBand(
                        QRubberBand.Rectangle, self.viewport())
                self._box_link_band.setGeometry(
                    QRect(self._box_link_origin, QSize()))
                self._box_link_band.show()
            elif event.button() == Qt.RightButton:
                self._exit_box_link_mode("Box link cancelled")
            return

        # Moving a label: the next left click is where it goes; a right
        # click gives up.
        if self._move_label_id is not None:
            if event.button() == Qt.LeftButton:
                self._move_click(event.pos())
            elif event.button() == Qt.RightButton:
                self.cancel_move_mode()
            return

        # Shift+left-drag measures from whatever mode is active, so reaching for
        # the ruler never costs a mode switch - and in cycle modes, never costs
        # the cycle queue.
        if (event.button() == Qt.LeftButton
                and event.modifiers() & Qt.ShiftModifier
                and self._mode != CanvasMode.RULER):
            self._ruler_begin(event.pos())
            return

        # Ruler mode: left-drag measures distance; right-drag pans the view.
        if self._mode == CanvasMode.RULER:
            if event.button() == Qt.LeftButton:
                self._ruler_begin(event.pos())
            elif event.button() == Qt.RightButton:
                self._ruler_panning = True
                self._ruler_pan_start = event.pos()
                self.setCursor(Qt.ClosedHandCursor)
            return

        # PAN mode: manual left-click drag panning
        if self._mode == CanvasMode.PAN:
            if event.button() == Qt.LeftButton:
                self._pan_active = True
                self._pan_start = event.pos()
                self.setCursor(Qt.ClosedHandCursor)
            elif event.button() == Qt.RightButton:
                self._show_pan_context_menu(event.pos())
            return

        # Handle labeling in LABEL or CYCLE/VIEW_CYCLE mode
        if self._mode in LABELING_MODES and event.button() == Qt.LeftButton:
            # Check if we're in link mode
            if self._link_mode_active:
                label_id, image_path = self._get_label_at_position(event.pos())
                if label_id is not None and label_id != self._link_source_label_id:
                    # Link the two labels
                    self.labels_linked.emit(
                        self._link_source_label_id, label_id)
                # Exit link mode regardless
                self._exit_link_mode()
                return

            # Chain-link overlay: clicks select labels to link instead of
            # placing new labels (a miss on empty canvas does nothing).
            if self._chain_link_active:
                label_id, _ = self._get_label_at_position(event.pos())
                if label_id is not None:
                    self._chain_link_click(label_id)
                return

            # Ctrl+Left-click in CYCLE/VIEW_CYCLE mode shows label context menu (for
            # linking)
            if self._mode in CYCLE_MODES and event.modifiers() & Qt.ControlModifier:
                self._show_label_context_menu(event.pos())
                return

            if not self._current_class:
                return  # No class selected

            scene_pos = self.mapToScene(event.pos())
            easting, northing = self._scene_to_web(scene_pos)

            # Get image at this position and the layer object
            layer, layer_name, group_path = self._get_layer_and_info_at_position(
                easting, northing)

            # Only allow labeling on actual images (not "nearest" ones)
            if layer and layer_name and not layer_name.startswith("~"):
                pixel_x, pixel_y, lon, lat, inside = self._point_on_layer(
                    layer, easting, northing)
                if not inside:
                    self.label_rejected.emit(
                        f"No image data there - the click landed in "
                        f"{layer_name}'s transparent margin")
                else:
                    self.label_placed.emit(
                        pixel_x,
                        pixel_y,
                        lon,
                        lat,
                        layer_name,
                        group_path,
                        layer.file_path)
        elif self._mode in LABELING_MODES and event.button() == Qt.RightButton:
            # Right button in any labeling mode (Label + Cycle): a right-click
            # without dragging opens the label context menu; a right-drag pans.
            # We can't tell which yet, so begin a potential pan and decide on
            # release based on whether the cursor moved (see mouseReleaseEvent).
            if self._link_mode_active:
                self._exit_link_mode()
            else:
                self._cycle_panning = True
                self._cycle_pan_start = event.pos()
                self._cycle_pan_moved = False
                self.setCursor(Qt.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """Handle mouse release."""
        # Box-link mode: link everything inside the released box to the
        # anchor label, then leave the mode.
        if (self._box_link_origin is not None
                and event.button() == Qt.LeftButton):
            band_rect = QRect(self._box_link_origin,
                              event.pos()).normalized()
            self._box_link_origin = None
            if self._box_link_band is not None:
                self._box_link_band.hide()
            # A tiny box is a stray click; stay in the mode and let the
            # user drag again.
            if band_rect.width() >= 5 and band_rect.height() >= 5:
                self._apply_box_link(band_rect)
            return
        # Finish a Shift+drag measurement started from another mode, before that
        # mode's own release handling can act on the same click.
        if self._ruler_dragging and event.button() == Qt.LeftButton:
            self._ruler_dragging = False
            if self._mode != CanvasMode.RULER:
                return
        # Ruler mode: end left-drag measurement or right-drag panning.
        if self._mode == CanvasMode.RULER:
            if event.button() == Qt.LeftButton:
                self._ruler_dragging = False
            elif event.button() == Qt.RightButton and self._ruler_panning:
                self._ruler_panning = False
                self.setCursor(_crosshair_cursor())
            return
        if self._mode == CanvasMode.PAN and event.button() == Qt.LeftButton:
            if hasattr(self, '_pan_active') and self._pan_active:
                self._pan_active = False
                self.setCursor(Qt.OpenHandCursor)
        elif self._mode in LABELING_MODES and event.button() == Qt.RightButton:
            if getattr(self, '_cycle_panning', False):
                self._cycle_panning = False
                self.setCursor(_crosshair_cursor())
                if not getattr(self, '_cycle_pan_moved', False):
                    # A right-click without dragging: open the label context menu
                    # (consistent across Label and Cycle modes).
                    self._show_label_context_menu(event.pos())
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        """Track mouse position and emit lat/lon coordinates."""

        # Box-link selection: stretch the box to the cursor.
        if (self._box_link_origin is not None
                and self._box_link_band is not None):
            self._box_link_band.setGeometry(
                QRect(self._box_link_origin, event.pos()).normalized())

        # Update the measurement line + readout while dragging, whether the
        # ruler was reached by its mode or by Shift+drag.
        if self._ruler_dragging:
            self._ruler_update(event.pos())

        # Ruler mode: right-drag pans the view (like cycle mode).
        if self._mode == CanvasMode.RULER and self._ruler_panning:
            delta = event.pos() - self._ruler_pan_start
            self._ruler_pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())

        # Handle PAN mode left-click panning
        if self._mode == CanvasMode.PAN and hasattr(
                self, '_pan_active') and self._pan_active:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            # Still update coordinates below

        # Handle right-click panning in labeling modes (Label + Cycle). Only
        # starts panning once the cursor has moved past a small threshold, so a
        # stationary right-click stays a click (opens the context menu on
        # release) instead of nudging the view.
        if self._mode in LABELING_MODES and getattr(
                self, '_cycle_panning', False):
            if not self._cycle_pan_moved:
                d = event.pos() - self._cycle_pan_start
                if abs(d.x()) + abs(d.y()) >= self._RIGHT_DRAG_PIXELS:
                    # Crossed the drag threshold: reset the origin here so the
                    # pan doesn't jump by the threshold distance.
                    self._cycle_pan_moved = True
                    self._cycle_pan_start = event.pos()
            if self._cycle_pan_moved:
                delta = event.pos() - self._cycle_pan_start
                self._cycle_pan_start = event.pos()
                self.horizontalScrollBar().setValue(
                    self.horizontalScrollBar().value() - delta.x())
                self.verticalScrollBar().setValue(
                    self.verticalScrollBar().value() - delta.y())
            # Still update coordinates below

        scene_pos = self.mapToScene(event.pos())
        easting, northing = self._scene_to_web(scene_pos)

        # One lookup, not two: this runs on every mouse move, and each of the
        # old calls scanned every layer independently.
        layer, layer_name, group_path = self._layer_and_name_at(
            easting, northing)

        if self.is_in_pixel_zone(easting):
            if layer is not None and not layer.geo:
                px, py = layer.scene_to_pixel(easting, northing)
                self._queue_coords_emit(px, py, layer_name, group_path, True,
                                        layer.file_path)
            else:
                self._queue_coords_emit(0.0, 0.0, layer_name, group_path, True)
        else:
            lon, lat = self._web_mercator_to_wgs84(easting, northing)
            if lon > 180.0 and layer is not None and layer._wraps:
                lon -= 360.0    # past the east edge, on a layer laid there
            self._queue_coords_emit(
                lon, lat, layer_name, group_path, False,
                layer.file_path if layer is not None and layer.geo else "")
        self._hover_track(event)

    def _queue_coords_emit(self, x: float, y: float, layer_name: str,
                           group_path: str, is_pixel: bool,
                           image_path: str = ""):
        """Coalesce coordinates_changed emissions from rapid mouse movement.

        ``image_path`` is the image under the cursor, for cursor_probe.

        Stores the latest payload and starts a short timer; only the most
        recent payload is emitted, and only if it differs from the previously
        emitted one (rounded to display precision).
        """
        # Round numeric coords to the precision the status bar actually shows
        # so micro-movements don't trigger redundant UI updates.
        if is_pixel:
            rounded = (round(x, 1), round(y, 1))
        else:
            rounded = (round(x, 6), round(y, 6))
        payload = (rounded[0], rounded[1], layer_name, group_path, is_pixel,
                   image_path)
        self._pending_coords = payload
        if not self._coords_emit_timer.isActive():
            self._coords_emit_timer.start()

    def _flush_pending_coords(self):
        """Emit the pending coordinates payload if it changed since last emit."""
        payload = self._pending_coords
        if payload is None or payload == self._last_emitted_coords:
            return
        self._last_emitted_coords = payload
        self.coordinates_changed.emit(*payload[:5])
        self.cursor_probe.emit(payload[5], payload[0], payload[1], payload[4])

    def keyPressEvent(self, event):
        """Handle key press events."""
        if (event.key() == Qt.Key_Escape
                and self._box_link_anchor is not None):
            self._exit_box_link_mode("Box link cancelled")
        elif event.key() == Qt.Key_Escape and self._move_label_id is not None:
            self.cancel_move_mode("Move cancelled")
        elif event.key() == Qt.Key_Escape and self._link_mode_active:
            self._exit_link_mode()
        elif event.key() == Qt.Key_N and self._chain_link_active:
            # Close the current chain; next click anchors a new one.
            self.chain_link_new_chain()
        elif event.key() == Qt.Key_Escape and self._chain_link_active:
            self.set_chain_link_mode(False)
        elif event.key() == Qt.Key_Escape and (
                self._ruler_line is not None
                or self._location_marker is not None):
            # One press clears the transient overlays: a measurement (from
            # ruler mode or Shift+drag) and the go-to crosshair.
            self._clear_ruler()
            self.clear_location_marker()
        elif event.key() == Qt.Key_Space and self._mode in STEP_CYCLE_MODES:
            if event.modifiers() & Qt.ControlModifier:
                # Ctrl+Space: go backwards
                self.cycle_prev_requested.emit()
            else:
                # Space: go forwards
                self.cycle_next_requested.emit()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        """Ctrl let go ends the hover snippet."""
        if event.key() == Qt.Key_Control:
            self._hover_end()           # the hover snippet needs Ctrl held
        super().keyReleaseEvent(event)

    def _web_mercator_to_wgs84(
            self, x: float, y: float) -> tuple[float, float]:
        """Convert Web Mercator (EPSG:3857) to WGS84 (EPSG:4326)."""
        R = 6378137.0
        lon = math.degrees(x / R)
        lat = math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)
        return lon, lat

    def _wgs84_to_web_mercator(
            self, lon: float, lat: float) -> tuple[float, float]:
        """Convert WGS84 (EPSG:4326) to Web Mercator (EPSG:3857)."""
        R = 6378137.0
        x = math.radians(lon) * R
        y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
        return x, y

    def _layer_and_name_at(self, easting: float, northing: float):
        """``(layer, name, group)`` under a position, in a single pass.

        The layer is the topmost visible one actually containing the point, or
        None. The name falls back to the nearest layer's, prefixed with '~',
        so the readout still says roughly where the cursor is over blank space.

        Combining the two lookups matters because this runs on every mouse
        move: asking for the layer and the name separately scanned every layer
        twice, and three times over empty ground.
        """
        layer, name, group = self._get_layer_and_info_at_position(
            easting, northing)
        if layer is not None:
            return layer, name, group
        # Nothing contains the point - fall back to the nearest layer's name.
        closest, min_distance = None, float("inf")
        for candidate in self._layers.values():
            if not candidate.visible:
                continue
            distance = candidate.distance_to_center(easting, northing)
            if distance < min_distance:
                min_distance, closest = distance, candidate
        if closest is not None:
            return None, f"~{closest.name}", closest.group_path
        return None, "", ""

    def set_hard_negative_flag(self, file_path: str, flagged: bool):
        """Mirror an image's hard-negative-source flag for the context menu."""
        if flagged:
            self._hard_negative_paths.add(file_path)
        else:
            self._hard_negative_paths.discard(file_path)

    def _layer_id_at(self, easting: float, northing: float) -> str | None:
        """The topmost visible layer under a position, or None.

        Unlike _get_layer_and_info_at_position this never falls back to the
        nearest layer: a context-menu toggle must apply to the image actually
        under the cursor, not to whichever happens to be closest.
        """
        return self._topmost_visible_at(easting, northing)

    def _topmost_visible_at(self, easting: float,
                            northing: float) -> "str | None":
        """The shown layer this point belongs to: the highest that has
        data drawn there.

        A layer whose picture is transparent at the point - a nodata
        collar, the wedge a turned footprint leaves inside its bounding
        box, pixels not loaded yet - does not take it from a lower layer
        whose pixels are what the user sees there. By the box alone, a
        click on the lower image put the label on the upper one, at a
        pixel holding nothing, or was refused as off the upper one's
        raster (hunt H1 and M1, 2.10.2). Where no shown layer has data
        the answer is what it was: the highest whose box holds the
        point.

        z_value is the layer's index in the z-order, maintained by
        add_layer and update_layer_order, so the highest is what a
        reverse walk of _layer_order found - without touching the layers
        that are not shown. This runs on every mouse move: a picture is
        looked at only where more than one box holds the point.
        """
        under = []
        for layer_id in self._visible_layer_ids:
            layer = self._layers.get(layer_id)
            if layer is None or not layer.contains_point(easting, northing):
                continue
            under.append((layer.z_value, layer_id, layer))
        if not under:
            return None
        if len(under) > 1:
            under.sort(key=lambda hit: hit[0], reverse=True)
            for _z, layer_id, layer in under:
                if self._draws_data_at(layer_id, layer, easting, northing):
                    return layer_id
        return under[0][1]

    def _draws_data_at(self, layer_id: str, layer: TiledLayer,
                       easting: float, northing: float) -> bool:
        """Whether ``layer`` has a pixel of data drawn at a point of its
        box: the alpha of what it holds in memory, never a read of the
        file (this is asked on mouse moves).

        The detail tile over the point answers when it has been read -
        it is the sharper picture, and one read and found empty answers
        no; otherwise the whole-image picture does. A layer holding no
        pixels yet draws nothing.
        """
        level = layer._detail_level
        grid = layer.detail_grid(level) if level is not None else None
        if grid is not None:
            col, row = ~grid[0] * (easting, northing)
            tx = int(col // DETAIL_TILE_SIZE)
            ty = int(row // DETAIL_TILE_SIZE)
            item = layer.detail_tiles.get((level, tx, ty))
            if item is not None:
                tile = item.raw_rgba
                height, width = tile.shape[:2]
                return bool(tile[
                    min(max(int(row) - ty * DETAIL_TILE_SIZE, 0), height - 1),
                    min(max(int(col) - tx * DETAIL_TILE_SIZE, 0), width - 1),
                    3])
            if self._tile_known_empty(layer_id, level, tx, ty):
                return False
        rgba = layer._rgba_data
        if rgba is None:
            return False
        west, south, east, north = layer.bounds
        if east <= west or north <= south:
            return False
        height, width = rgba.shape[:2]
        col = int((easting - west) / (east - west) * width)
        row = int((north - northing) / (north - south) * height)
        return bool(rgba[min(max(row, 0), height - 1),
                         min(max(col, 0), width - 1), 3])

    def _get_layer_and_info_at_position(
            self, easting: float, northing: float) -> tuple:
        """Get the layer object and its info at the given position.

        Returns:
            Tuple of (layer, layer_name, group_path). Layer is None if not found.
            Layer name prefixed with ~ if showing nearest.
        """
        # Topmost shown layer containing the point. Iterating the shown
        # set and taking the highest z is O(shown); walking the whole
        # z-order was O(all layers) - 2.7 ms per mouse move at 20k, on
        # every motion event.
        hit = self._topmost_visible_at(easting, northing)
        if hit is not None:
            layer = self._layers[hit]
            return (layer, layer.name, layer.group_path)

        # Not within any layer bounds
        return (None, "", "")

    def _point_on_layer(self, layer: TiledLayer, easting: float,
                        northing: float) -> tuple:
        """Where a scene point falls on ``layer``:
        (pixel_x, pixel_y, lon, lat, inside its source pixels)."""
        if layer.geo:
            lon, lat = self._web_mercator_to_wgs84(easting, northing)
            if lon > 180.0 and layer._wraps:
                # Past the scene's east edge, on a layer across the 180
                # degree meridian: the same meridian, within -180..180
                # (hunt M5, 2.10.2).
                lon -= 360.0
            pixel_x, pixel_y = layer.latlon_to_pixel(lon, lat)
        else:
            # Raw/non-geo display (incl. waterfall): scene coords map
            # directly to pixels. If the file carries georeferencing,
            # derive the true lat/lon from the clicked pixel; plain
            # images have no meaningful lat/lon.
            pixel_x, pixel_y = layer.scene_to_pixel(easting, northing)
            latlon = layer.pixel_to_latlon(pixel_x, pixel_y)
            lon, lat = latlon if latlon is not None else (0.0, 0.0)
        # A reprojected raster's bounding box contains transparent
        # margin - a rotated UTM image leaves wedges at the corners
        # - and layers are resolved by box, so a click there maps
        # outside the source pixels. Placing it anyway created a
        # label on the wrong image with negative or past-the-edge
        # coordinates: a marker floating over empty ground, and a
        # label the HDF5 export silently skips as "pixel coords
        # outside image bounds".
        src_w, src_h = layer._src_width, layer._src_height
        inside = (not src_w or not src_h
                  or (0 <= pixel_x < src_w and 0 <= pixel_y < src_h))
        return pixel_x, pixel_y, lon, lat, inside

    def _get_layer_by_name_and_group(self, name: str, group_path: str):
        """Find a layer by its name and group path.

        Through an index built on the first ask after the layers changed
        (the first of a kind wins, as the walk it replaces did), so a
        rebuild with many missing images pays one pass over the layers
        rather than one per label: 4.7 s against 1.85 s at 20,000 labels
        with a quarter of the images missing.
        """
        index = self._layers_by_name_group
        if index is None:
            index = {}
            for layer in self._layers.values():
                index.setdefault((layer.name, layer.group_path), layer)
            self._layers_by_name_group = index
        return index.get((name, group_path))

    def add_label_marker(self, label_id: int, lon: float, lat: float,
                         image_name: str, image_group: str, image_path: str,
                         class_name: str, color: QColor = None,
                         pixel_x: float = None, pixel_y: float = None,
                         ring_color: QColor = None, object_id: str = ""):
        """Add a visual marker for a label on the canvas.

        Args:
            label_id: Unique ID of the label
            lon: Longitude (WGS84) — used for geo layers
            lat: Latitude (WGS84) — used for geo layers
            image_name: Name of the image the label belongs to
            image_group: Group path of the image
            image_path: Full file path of the image
            class_name: Class name to display
            color: Optional color for the marker
            pixel_x: Pixel X coord — for non-geo layers, used to position marker
            pixel_y: Pixel Y coord — for non-geo layers, used to position marker
            object_id: The label's object, for View > Label Markers
        """
        if color is None:
            color = QColor(255, 50, 50)  # Default red

        # The marker carries this path for the rest of its life - the
        # context menu, measuring and removal all read it back - so it is
        # stored in the one spelling every path-keyed index uses.
        image_path = canonical_path(image_path)

        x, y = self._marker_world_xy(image_path, image_name, image_group,
                                     lon, lat, pixel_x, pixel_y)

        ellipse, text = self._make_label_marker_items(
            x, y, class_name, color, image_path, ring_color=ring_color)
        self._label_items[label_id] = (ellipse, text)
        self._captions_pending.add(label_id)
        self._marker_index = None
        key = self._image_key(image_path)
        self._labels_by_image.setdefault(key, set()).add(label_id)
        if key in self._hidden_image_keys:
            # Its image is a hidden non-georeferenced one, stacked at the
            # same spot as the one shown in its place: drawn, this marker
            # covered the shown image's and took its right-clicks, so
            # Remove Label deleted a label the user could not see. Every
            # marker rebuild (a class edit, a mode change) brought it back.
            ellipse.setVisible(False)
            text.setVisible(False)
        if key == self._active_image_key:
            self._set_brackets(ellipse, True)
        self._register_object(label_id, object_id)
        self._schedule_marker_pass()

    def _marker_world_xy(self, image_path: str, image_name: str,
                         image_group: str, lon: float, lat: float,
                         pixel_x: "float | None",
                         pixel_y: "float | None") -> tuple[float, float]:
        """Where a marker for a place on an image goes, in world (x, y):
        a label's (add_label_marker), or a proposal's."""
        # Determine scene position based on whether layer is georeferenced.
        # By path first: the label already knows which file it belongs to,
        # and _path_to_layer answers in O(1). Resolving it by scanning every
        # loaded layer for a matching name and group made a marker rebuild
        # O(labels x layers) - about 7.5 s of pure scanning at 20k/20k, paid
        # on every project open and every mode change. The scan remains as
        # the fallback for a label whose image is not loaded under that path.
        layer = None
        layer_id = self._path_to_layer.get(image_path)
        if layer_id is not None:
            layer = self._layers.get(layer_id)
        if layer is None:
            layer = self._get_layer_by_name_and_group(image_name, image_group)
        if layer and not layer.geo and pixel_x is not None and pixel_y is not None:
            # Non-geo layer: compute scene position from pixel coords
            # pixel_y=0 is top of image (north), increasing downward
            west, _, _, north = layer.bounds
            return (west + pixel_x * PIXEL_ZONE_SCALE,
                    north - pixel_y * PIXEL_ZONE_SCALE)
        # Geo layer: convert lat/lon to Web Mercator
        x, y = self._wgs84_to_web_mercator(lon, lat)
        if x < 0.0 and layer is not None and layer._wraps:
            # On a layer across the 180 degree meridian, ground on
            # the far side is drawn one world width east, past the
            # scene's edge: the marker goes where the picture is
            # (hunt M5, 2.10.2).
            x += WORLD_WIDTH
        return x, y

    # ------------------------------------------------------------------
    # Find Objects (app/detection, 2026-12-09): the proposals for the
    # image a cycle shows, as dashed rings. They are not labels: they
    # take no clicks, and labelling one is labelling as usual.
    # ------------------------------------------------------------------

    _PROPOSAL_COLOR = QColor(255, 255, 255)
    _PROPOSAL_RADIUS = 13.0             # screen pixels

    def set_proposal_markers(self, entries: list):
        """Draw ``entries`` - dicts with image_path, image_name,
        image_group, lon, lat, x, y (its image's pixels) and text -
        replacing any drawn."""
        self.clear_proposal_markers()
        z = self._get_label_z_base() + 5
        r = self._PROPOSAL_RADIUS
        pen = QPen(self._PROPOSAL_COLOR, 2, Qt.DashLine)
        pen.setCosmetic(True)
        shadow = QPen(QColor(0, 0, 0), 4)
        shadow.setCosmetic(True)
        for entry in entries:
            x, y = self._marker_world_xy(
                canonical_path(entry["image_path"]), entry.get("image_name", ""),
                entry.get("image_group", ""), entry["lon"], entry["lat"],
                entry.get("x"), entry.get("y"))
            for outline in (shadow, pen):
                ring = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r,
                                            self._overlay_group)
                ring.setPen(outline)
                ring.setBrush(QBrush(Qt.NoBrush))
                ring.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
                ring.setAcceptedMouseButtons(Qt.NoButton)
                ring.setZValue(z)
                ring.setPos(x, -y)
                self._proposal_items.append(ring)
            # The caption as a label's (white, the caption font), over a
            # black copy a pixel down and right to read on light ground.
            # An outlined glyph at this size filled in: black smudges.
            for colour, offset in ((QColor(0, 0, 0), 1.0),
                                   (self._PROPOSAL_COLOR, 0.0)):
                text = QGraphicsSimpleTextItem(str(entry.get("text", "")),
                                               self._overlay_group)
                text.setFont(self._caption_font)
                text.setBrush(QBrush(colour))
                text.setPen(QPen(Qt.NoPen))
                text.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
                text.setAcceptedMouseButtons(Qt.NoButton)
                text.setZValue(z)
                text.setPos(x, -y)
                text.setTransform(QTransform.fromTranslate(
                    r + 3 + offset, -r + offset), True)
                self._proposal_items.append(text)

    def clear_proposal_markers(self):
        items, self._proposal_items = self._proposal_items, []
        for item in items:
            if item.scene() is not None:
                self._scene.removeItem(item)

    _PROPOSAL_PARTS = 4                 # two rings, a caption and its shadow

    def proposal_marker_count(self) -> int:
        """Proposals drawn."""
        return len(self._proposal_items) // self._PROPOSAL_PARTS

    # ------------------------------------------------------------------
    # View > Label Markers (2.9.2): one marker per linked object
    # ------------------------------------------------------------------

    def marker_mode(self) -> str:
        return self._marker_mode

    def set_marker_mode(self, mode: str):
        """MARKERS_EVERY, MARKERS_DOTS or MARKERS_ONE; applied at once."""
        if mode not in MARKER_MODES:
            mode = MARKERS_EVERY
        if mode == self._marker_mode:
            return
        self._marker_mode = mode
        self._apply_marker_mode()

    def set_label_object(self, label_id: int, object_id: str):
        """The label's object changed (a link, an unlink)."""
        if label_id in self._label_items \
                and self._object_of.get(label_id, "") != (object_id or ""):
            self._register_object(label_id, object_id)
            self._schedule_marker_pass()

    def prefer_label(self, label_id: int):
        """The user asked to see this label (a reveal): it is the one of
        its object drawn, unless the image being shown has one."""
        object_id = self._object_of.get(label_id)
        if object_id is not None:
            self._preferred[object_id] = label_id
            self._schedule_marker_pass()

    def marker_role(self, label_id: int) -> str:
        """ROLE_FULL, ROLE_DOT or ROLE_HIDDEN, as drawn."""
        return self._marker_role.get(label_id, (ROLE_FULL, 0))[0]

    def _register_object(self, label_id: int, object_id: str):
        old = self._object_of.pop(label_id, None)
        if old is not None:
            group = self._labels_of_object.get(old)
            if group is not None:
                group.discard(label_id)
                if not group:
                    del self._labels_of_object[old]
                    self._preferred.pop(old, None)
        if object_id:
            self._object_of[label_id] = object_id
            self._labels_of_object.setdefault(object_id, set()).add(label_id)

    def _schedule_marker_pass(self):
        if self._marker_mode != MARKERS_EVERY \
                and not self._marker_pass_timer.isActive():
            self._marker_pass_timer.start()

    def _primary_of(self, object_id: str, ids: set) -> int:
        """Which of an object's labels is drawn in full: the one on the
        image being shown; else the one the user asked to see; else the
        one on the topmost shown layer (an image not loaded counts
        between a shown layer and a hidden one); else the lowest id."""
        if self._active_image_key is not None:
            on_active = self._labels_by_image.get(self._active_image_key, ())
            for label_id in sorted(ids):
                if label_id in on_active:
                    return label_id
        preferred = self._preferred.get(object_id)
        if preferred in ids:
            return preferred
        best, best_rank = None, None
        for label_id in sorted(ids):
            item = self._label_items.get(label_id)
            if item is None:
                continue
            layer_id = self._path_to_layer.get(item[0].data(0))
            layer = self._layers.get(layer_id) if layer_id else None
            if layer is None:
                rank = (1, 0)
            elif layer_id in self._visible_layer_ids:
                rank = (2, layer.z_value)
            else:
                rank = (0, 0)
            if best_rank is None or rank > best_rank:
                best, best_rank = label_id, rank
        return best if best is not None else min(ids)

    def _apply_marker_mode(self):
        """Give every marker the role the mode says, changing only those
        whose role or count differs from what was last applied."""
        self._marker_pass_timer.stop()
        wanted: dict = {}
        if self._marker_mode != MARKERS_EVERY:
            other = ROLE_DOT if self._marker_mode == MARKERS_DOTS \
                else ROLE_HIDDEN
            for object_id, ids in self._labels_of_object.items():
                if len(ids) < 2:
                    continue
                primary = self._primary_of(object_id, ids)
                for label_id in ids:
                    wanted[label_id] = ((ROLE_FULL, len(ids))
                                        if label_id == primary
                                        else (other, 0))
        changed = False
        for label_id in set(self._marker_role) | set(wanted):
            state = wanted.get(label_id, (ROLE_FULL, 0))
            if self._marker_role.get(label_id, (ROLE_FULL, 0)) == state:
                continue
            changed = True
            if label_id in self._label_items:
                self._apply_role(label_id, *state)
            if state == (ROLE_FULL, 0):
                self._marker_role.pop(label_id, None)
            else:
                self._marker_role[label_id] = state
        if changed and self._waterfall_active and self._waterfall_infos:
            # The projections follow the roles (2.9.3).
            self.set_waterfall_projections(self._waterfall_infos)

    def _apply_role(self, label_id: int, role: str, count: int):
        ellipse, text = self._label_items[label_id]
        shown = self._image_key(ellipse.data(0)) not in self._hidden_image_keys
        full = role == ROLE_FULL
        ellipse.setVisible(shown and role != ROLE_HIDDEN)
        text.setVisible(shown and full)
        ring = self._ring_of(ellipse)
        if ring is not None:
            ring.setVisible(full)
        ellipse.setData(8, DOT_FACTOR if role == ROLE_DOT else 1.0)
        self._size_marker(ellipse, text, self._marker_px())
        text.setData(2, f" \u00d7{count}" if count > 1 else "")
        self._set_caption(text)
        if role == ROLE_HIDDEN and label_id == self._hover_shown:
            self._hover_end()

    def _marker_px(self) -> float:
        """A marker's size in scene units: about ten pixels on screen."""
        view_scale = self._view_scale()
        return 10 / view_scale if view_scale > 0 else 10

    def _size_marker(self, ellipse, text, marker_size: float):
        """Size one marker's parts for ``marker_size`` (a full marker's);
        a dot takes its fraction of it."""
        size = marker_size * (ellipse.data(8) or 1.0)
        ellipse.setRect(-size / 2, -size / 2, size, size)
        pen = ellipse.pen()
        pen.setWidthF(size / 5)
        ellipse.setPen(pen)
        # The linked-group halo scales with its marker.
        ring = self._ring_of(ellipse)
        if ring is not None:
            ring_size = marker_size * self._RING_FACTOR
            ring.setRect(-ring_size / 2, -ring_size / 2,
                         ring_size, ring_size)
            ring_pen = ring.pen()
            ring_pen.setWidthF(marker_size / 4)
            ring.setPen(ring_pen)
        brackets = self._brackets_of(ellipse)
        if brackets is not None:
            brackets.resize(marker_size)
        # Text ignores the view transform (constant size / upright), so it
        # only needs repositioning as the marker size changes.
        pos = ellipse.pos()
        text.setPos(pos.x() + size / 2, pos.y() - size / 2)

    @staticmethod
    def _set_caption(text):
        """The caption from its parts: the class, the size measured, and
        in View > Label Markers how many views the marker stands for."""
        text.setPlainText((text.data(0) or "") + (text.data(1) or "")
                          + (text.data(2) or ""))

    # ------------------------------------------------------------------
    # View > Hover Snippet (2.9.2): Ctrl held, the mouse at rest on a
    # marker, asks the main window for that label's snippet
    # ------------------------------------------------------------------

    def set_hover_enabled(self, on: bool):
        self._hover_enabled = bool(on)
        if not on:
            self._hover_end()

    def end_hover(self):
        """Take the hover snippet down, whatever the mouse is doing."""
        self._hover_end()

    def _hover_track(self, event):
        if not self._hover_enabled:
            return
        if event.buttons() or not (event.modifiers() & Qt.ControlModifier):
            self._hover_end()
            return
        pos = event.pos()
        if self._hover_shown is not None:
            if self._on_marker(self._hover_shown, pos):
                return                  # still on it
            self._hover_end()           # off it: the snippet goes
        # A rest is HOVER_REST_MS without motion: every move restarts the
        # clock, and the markers are searched once, when it fires - not
        # on every move, which over twenty thousand markers was a scan
        # per pixel of motion with Ctrl held (2.9.3).
        self._hover_at = pos
        self._hover_timer.start()

    def _on_marker(self, label_id: int, view_pos) -> bool:
        """Is this view position on the label's marker (its hit area)?"""
        item = self._label_items.get(label_id)
        if item is None or not item[0].isVisible():
            return False
        return self._hit_rect(item[0]).contains(self.mapToScene(view_pos))

    def _hover_fire(self):
        if self._hover_at is None:
            return
        label_id, image_path = self._get_label_at_position(self._hover_at)
        if label_id is None:
            return
        self._hover_shown = label_id
        self.label_hover_requested.emit(label_id, image_path)

    def _hover_end(self):
        self._hover_timer.stop()
        self._hover_at = None
        if self._hover_shown is not None:
            self._hover_shown = None
            self.label_hover_ended.emit()

    def leaveEvent(self, event):
        self._hover_end()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # The labels of the image being shown. Asked for 2026-10-02: stepping
    # through images that overlap, the labels of the neighbours lie over
    # the one on screen, and nothing said which belonged to it.
    # ------------------------------------------------------------------

    @staticmethod
    def _image_key(image_path) -> str:
        """One spelling of an image path, for telling images apart."""
        return os.path.normcase(canonical_path(image_path or ""))

    @staticmethod
    def _brackets_of(ellipse) -> "_ActiveBrackets | None":
        for child in ellipse.childItems():
            if isinstance(child, _ActiveBrackets):
                return child
        return None

    def _set_brackets(self, ellipse, on: bool):
        brackets = self._brackets_of(ellipse)
        if on and brackets is None:
            _ActiveBrackets(ellipse.rect().width(), ellipse)
        elif not on and brackets is not None:
            brackets.setParentItem(None)
            self._scene.removeItem(brackets)

    def set_active_image(self, image_path: "str | None"):
        """Mark every label on ``image_path`` as being on the image shown
        - all alike, with corner brackets - and no others. None marks
        none."""
        key = self._image_key(image_path) if image_path else None
        if key == self._active_image_key:
            return
        for old_id in self._labels_by_image.get(self._active_image_key, ()):
            item = self._label_items.get(old_id)
            if item is not None:
                self._set_brackets(item[0], False)
        self._active_image_key = key
        for new_id in self._labels_by_image.get(key, ()):
            item = self._label_items.get(new_id)
            if item is not None:
                self._set_brackets(item[0], True)
        self._schedule_marker_pass()

    def active_image_labels(self) -> set:
        """The ids of the labels now wearing the brackets."""
        return {label_id for label_id, (ellipse, _t)
                in self._label_items.items()
                if self._brackets_of(ellipse) is not None}

    # Outer ring diameter as a multiple of the marker: a halo around the
    # marker rather than an outline on it, so it reads at a glance and never
    # fights the measured-label (cyan) outline on the marker itself.
    _RING_FACTOR = 1.9

    def _make_label_marker_items(self, x: float, y: float, class_name: str,
                                 color: QColor, image_path: str,
                                 ring_color: QColor | None = None):
        """Create the (ellipse, caption) of a label marker at world (x, y).

        Shared by real label markers and waterfall projections so both render
        identically. The ellipse is parented to the floating-origin group;
        the caption is a _Caption, whose scene item is made when the
        marker is first drawn (P6, 2.10.1). ``ring_color`` adds the
        linked-group halo: an outer circle in the group's colour (see
        set_label_ring).
        """
        # Marker size in scene coordinates (appears ~10 pixels on screen)
        marker_size = self._marker_px()
        if marker_size != self._markers_sized_for:
            # Made at another size than the rest were sized for: the next
            # pass must size every marker, whatever the zoom is then.
            self._markers_sized_for = None

        look = self._marker_looks.get(color.rgba())
        if look is None:
            look = (color.darker(150), QBrush(color))
            self._marker_looks[color.rgba()] = look
        outline, brush = look
        # Create ellipse marker
        ellipse = QGraphicsEllipseItem(
            -marker_size / 2, -marker_size / 2,
            marker_size, marker_size
        )
        ellipse.setPos(x, -y)  # Y is flipped in scene coords
        ellipse.setPen(QPen(outline, marker_size / 5))
        ellipse.setBrush(brush)
        z = self._get_label_z_base()
        ellipse.setZValue(z)
        ellipse.setData(0, image_path)  # Store image_path for later retrieval
        if ring_color is not None:
            self._add_ring_item(ellipse, ring_color, marker_size)

        # Parent to the floating-origin group so scene coords stay small at
        # deep zoom (positions above are in world coords).
        ellipse.setParentItem(self._overlay_group)
        # The caption's slot 0 is the base text, for measurement relabeling.
        text = _Caption(class_name, x + marker_size / 2, -y - marker_size / 2,
                        z + 1, self._overlay_group)
        return ellipse, text

    @staticmethod
    def _ring_of(ellipse) -> "QGraphicsEllipseItem | None":
        """The linked-group ring child of a marker ellipse, if it has one."""
        for child in ellipse.childItems():
            if isinstance(child, QGraphicsEllipseItem):
                return child
        return None

    def _add_ring_item(self, ellipse, ring_color: QColor,
                       marker_size: float):
        """Attach the linked-group halo as a child of the marker ellipse.

        A child follows the marker's position, visibility and removal for
        free; it stacks behind the parent so the marker stays crisp on top.
        """
        ring_size = marker_size * self._RING_FACTOR
        ring = QGraphicsEllipseItem(
            -ring_size / 2, -ring_size / 2, ring_size, ring_size, ellipse)
        ring.setPen(QPen(ring_color, marker_size / 4))
        ring.setBrush(QBrush(Qt.NoBrush))
        ring.setFlag(QGraphicsItem.ItemStacksBehindParent, True)
        return ring

    def set_label_ring(self, label_id: int, ring_color: QColor | None):
        """Set, recolour or remove a label's linked-group halo.

        Every label sharing an object gets the same ring colour; distinct
        linked groups get distinct colours (main_window assigns them), and an
        unlinked label has no ring. Called whenever links change, so the halo
        is always current without any "show linked" step.
        """
        if label_id not in self._label_items:
            return
        ellipse, _text = self._label_items[label_id]
        ring = self._ring_of(ellipse)
        if ring_color is None:
            if ring is not None:
                ring.setParentItem(None)
                self._scene.removeItem(ring)
            return
        if ring is None:
            self._add_ring_item(ellipse, ring_color,
                                ellipse.rect().width())
        else:
            pen = ring.pen()
            pen.setColor(ring_color)
            ring.setPen(pen)

    def set_waterfall_projections(self, label_infos: list):
        """Display labels on every stacked image whose bounds contain them.

        In the normal (geographic) canvas a label sits at one lat/lon, so it
        naturally appears "on" every overlapping image. The waterfall pulls
        those images apart, so this restores the effect: each label with a
        real lat/lon is drawn on every OTHER stacked, georeferenced image
        whose pixel bounds contain that position - rendered exactly like a
        normal label and hit-testable as its source label (so the standard
        context menu / link flow applies). They are shown only while the
        image they are drawn on is (set_layer_visibility): one at a time
        since 2026-12-05, as the images are.

        label_infos: list of (label_id, lon, lat, class_name, color,
        source_image_path, ring_color) tuples.

        A label View > Label Markers does not draw (another view of an
        object stands for it) is not projected either (2.9.3): the
        projections of a dozen views piled up on each stacked image just
        as their markers had. The infos are kept, so a change of role
        redraws the projections from them.
        """
        self.clear_waterfall_projections()
        self._waterfall_infos = list(label_infos)
        if not self._waterfall_active:
            return
        # One lat/lon bounding box per stacked layer, computed once from its
        # corners, so a label outside an image is rejected by four float
        # comparisons instead of a pyproj transform. Every (label, layer)
        # pair used to cost a transform: about 5 us each, which is ten
        # seconds per label placed over a 100-image stack in a 20k-label
        # project - and this runs on every label added, removed or linked.
        # The box is a superset of the footprint (a rotated raster's corners
        # bound more ground than it covers), so a pair that passes still
        # goes through the exact test below; only certain misses are
        # skipped.
        candidates = []
        for layer_id in self._waterfall_layer_order:
            layer = self._layers.get(layer_id)
            if (layer is None or layer.bounds is None
                    or layer._src_crs is None):
                continue
            box = None
            try:
                corners = [layer.pixel_to_latlon(px, py) for px, py in
                           ((0, 0), (layer._src_width, 0),
                            (layer._src_width, layer._src_height),
                            (0, layer._src_height))]
                if all(c is not None for c in corners):
                    lons = [c[0] for c in corners]
                    lats = [c[1] for c in corners]
                    pad = 1e-6
                    box = (min(lons) - pad, min(lats) - pad,
                           max(lons) + pad, max(lats) + pad)
            except Exception:
                box = None      # no box: fall back to testing every label
            candidates.append((layer_id, layer, box))

        for (label_id, lon, lat, class_name, color, source_path,
             ring_color) in label_infos:
            if self.marker_role(label_id) != ROLE_FULL:
                continue
            for layer_id, layer, box in candidates:
                if layer.file_path == source_path:
                    continue
                if box is not None and not (box[0] <= lon <= box[2]
                                            and box[1] <= lat <= box[3]):
                    continue
                try:
                    px, py = layer.latlon_to_pixel(lon, lat)
                except Exception:
                    continue
                if not (0 <= px < layer._src_width
                        and 0 <= py < layer._src_height):
                    continue  # position not within this image
                west, _south, _east, north = layer.bounds
                x = west + px * PIXEL_ZONE_SCALE
                y = north - py * PIXEL_ZONE_SCALE
                # data(0) carries the SOURCE image path so context-menu actions
                # (remove, link, measure) operate on the real label.
                ellipse, text = self._make_label_marker_items(
                    x, y, class_name,
                    color if color is not None else QColor(255, 50, 50),
                    source_path, ring_color=ring_color)
                # A projection is drawn where it is made: its caption
                # is built at once, not on the first paint.
                text.build(self._caption_font)
                self._waterfall_projection_items.append(
                    (label_id, ellipse, text))
                self._waterfall_projections_on.setdefault(
                    layer_id, []).append((ellipse, text))
        for layer_id in self._waterfall_projections_on:
            layer = self._layers.get(layer_id)
            self._show_projections_on(layer_id,
                                      layer is not None and layer.visible)

    def _show_projections_on(self, layer_id: str, visible: bool):
        """Show or hide the labels projected onto one stacked image."""
        for ellipse, text in self._waterfall_projections_on.get(layer_id, ()):
            ellipse.setVisible(visible)
            text.setVisible(visible)

    def clear_waterfall_projections(self):
        """Remove all projected label markers."""
        for _label_id, ellipse, text in self._waterfall_projection_items:
            self._scene.removeItem(ellipse)
            text.drop(self._scene)
        self._waterfall_projection_items = []
        self._waterfall_projections_on = {}
        self._waterfall_infos = []

    def remove_label_marker(self, label_id: int):
        """Remove a label marker from the canvas."""
        if label_id in self._label_items:
            ellipse, text = self._label_items[label_id]
            on_image = self._labels_by_image.get(
                self._image_key(ellipse.data(0)))
            if on_image is not None:
                on_image.discard(label_id)
            self._scene.removeItem(ellipse)
            text.drop(self._scene)
            self._captions_pending.discard(label_id)
            del self._label_items[label_id]
            self._marker_index = None
            self._register_object(label_id, "")
            self._marker_role.pop(label_id, None)
            self._schedule_marker_pass()
        if label_id == self._hover_shown:
            self._hover_end()
        if label_id == self._move_label_id:
            # Its marker is being rebuilt under a pending move: the pen
            # kept for it belongs to the one just removed.
            self._move_original_pen = None
        # ...or the label itself is going, which ends what was waiting
        # on it: looked at once the caller is done (_gesture_check_timer).
        if label_id in (self._move_label_id, self._box_link_anchor,
                        self._link_source_label_id):
            self._gesture_check_timer.start()
        # A removed chain anchor can't take more links; the next chain-link
        # click anchors a fresh chain.
        if self._chain_link_active and label_id == self._chain_link_anchor:
            self._chain_link_anchor = None

    def clear_label_markers(self):
        """Remove all label markers from the canvas."""
        for label_id in list(self._label_items.keys()):
            self.remove_label_marker(label_id)

    def _set_label_visibility_for_image(self, image_path: str, visible: bool):
        """Show or hide all label markers belonging to a specific image."""
        key = self._image_key(image_path)
        if visible:
            self._hidden_image_keys.discard(key)
        else:
            self._hidden_image_keys.add(key)
        # Through the per-image index, not a scan of every marker for the
        # path (15 ms per toggle at 20,000 labels) - which also missed a
        # label whose path was spelled in another case than the layer's.
        for label_id in self._labels_by_image.get(key, ()):
            item = self._label_items.get(label_id)
            if item is None:
                continue
            ellipse, text = item
            role = self.marker_role(label_id)
            ellipse.setVisible(visible and role != ROLE_HIDDEN)
            text.setVisible(visible and role == ROLE_FULL)

    def update_label_markers_scale(self):
        """Update label marker sizes based on current zoom level."""
        view_scale = self._view_scale()
        if view_scale <= 0:
            return

        marker_size = 10 / view_scale
        if (self._markers_sized_for is not None
                and math.isclose(marker_size, self._markers_sized_for,
                                 rel_tol=0.01)):
            # Every marker is already this size, to a tenth of a pixel:
            # nothing to do. The tolerance is for a cycle step, whose
            # images fit at scales a hair apart (Mercator stretches
            # neighbouring images by the latitude between them). Sizes
            # cannot drift: the record is what the markers were last
            # sized to, so they are never further than this from right.
            return
        self._markers_sized_for = marker_size

        markers = list(self._label_items.values())
        # Waterfall projections rescale exactly like real label markers.
        markers.extend((ellipse, text) for _lid, ellipse, text
                       in self._waterfall_projection_items)
        for ellipse, text in markers:
            self._size_marker(ellipse, text, marker_size)

        # Keep the ruler readout a constant on-screen size across zoom changes.
        self._rescale_ruler_text()

    # A caption hangs right of and below its marker by its own size in
    # pixels, whatever the zoom: a marker this far outside the viewport
    # can still show one. Comfortably past the longest caption.
    _CAPTION_REACH_PX = 200

    def paintEvent(self, event):
        # A marker's caption is made when the marker is first drawn,
        # not when it is added (P6, 2.10.1): the items go in before the
        # scene paints, so this paint shows them.
        if self._captions_pending:
            self._build_captions_in(event.rect())
        super().paintEvent(event)

    def _build_captions_in(self, view_rect: QRect):
        """Make the caption items of the pending markers within this part
        of the viewport, found through the marker index by position."""
        scene_rect = self.mapToScene(view_rect).boundingRect()
        local = self._overlay_group.mapFromScene(scene_rect).boundingRect()
        view_scale = self._view_scale()
        reach = self._CAPTION_REACH_PX / view_scale if view_scale > 0 else 0.0
        top, bottom = local.top() - reach, local.bottom() + reach
        xs, rows = self._marker_rows()
        pending = self._captions_pending
        for i in range(bisect_left(xs, local.left() - reach),
                       bisect_right(xs, local.right() + reach)):
            _x, y, label_id, _order = rows[i]
            if label_id in pending and top <= y <= bottom:
                caption = self._label_items[label_id][1]
                if caption.visible:
                    caption.build(self._caption_font)
                    pending.discard(label_id)

    def _marker_rows(self) -> tuple[list, list]:
        """The marker index (see __init__), built if a marker came or went."""
        index = self._marker_index
        if index is None:
            rows = []
            for order, (label_id, (ellipse, _text)) in enumerate(
                    self._label_items.items()):
                pos = ellipse.pos()
                rows.append((pos.x(), pos.y(), label_id, order))
            rows.sort()
            index = self._marker_index = ([row[0] for row in rows], rows)
        return index

    def label_under_cursor(self) -> "int | None":
        """The label whose marker is under the mouse pointer, if the
        pointer is over the map - for a key that acts on the label
        pointed at (Shift+O, Object Cycle)."""
        pos = self.viewport().mapFromGlobal(QCursor.pos())
        if not self.viewport().rect().contains(pos):
            return None
        return self._get_label_at_position(pos)[0]

    def _get_label_at_position(
            self, view_pos) -> tuple[int | None, str | None]:
        """Find the label at the given view position.

        Of the markers whose hit area holds the point, the one drawn on
        top: the highest z, then the nearest, then the latest drawn (Qt
        paints equal z in that order). Only the markers within reach of
        the point are tested, found through the index by position.

        Returns:
            Tuple of (label_id, image_path) or (None, None) if no label found.
        """
        scene_pos = self.mapToScene(view_pos)

        if self._label_items:
            # Marker positions are in the overlay group's frame; a hit
            # area is at most twice a marker across, and no marker is
            # larger than the size they were last sized for (or the
            # current size, for one made since).
            local = self._overlay_group.mapFromScene(scene_pos)
            reach = 2.0 * max(self._marker_px(),
                              self._markers_sized_for or 0.0)
            xs, rows = self._marker_rows()
            best, best_rank = None, None
            for i in range(bisect_left(xs, local.x() - reach),
                           bisect_right(xs, local.x() + reach)):
                _x, y, label_id, order = rows[i]
                if abs(y - local.y()) > reach:
                    continue
                ellipse = self._label_items[label_id][0]
                if not ellipse.isVisible():
                    # A hidden pixel-zone image stacks at the same scene
                    # position as the visible one above it, so hit-testing
                    # its markers meant Remove Label deleting a label the
                    # user could not see.
                    continue
                hit = self._hit_rect(ellipse)
                if not hit.contains(scene_pos):
                    continue
                centre = hit.center()
                rank = (-ellipse.zValue(),
                        (centre.x() - scene_pos.x()) ** 2
                        + (centre.y() - scene_pos.y()) ** 2,
                        -order)
                if best_rank is None or rank < best_rank:
                    best, best_rank = label_id, rank
            if best is not None:
                # The marker carries its image path (data slot 0).
                return best, self._label_items[best][0].data(0)

        # Waterfall projections hit-test as their source label, so the normal
        # context menu / link flow works on them transparently.
        for label_id, ellipse, _text in self._waterfall_projection_items:
            if not ellipse.isVisible():
                continue
            scene_rect = ellipse.sceneBoundingRect()
            hit_margin = scene_rect.width() * 0.5
            scene_rect.adjust(-hit_margin, -hit_margin, hit_margin, hit_margin)
            if scene_rect.contains(scene_pos):
                return label_id, ellipse.data(0)

        return None, None

    def _hit_rect(self, ellipse) -> QRectF:
        """A marker's hit area, in scene coordinates: twice the marker,
        so it is easy to click - and no smaller for a dot (View > Label
        Markers), which is as easy to hit as a full marker (2.9.3)."""
        # sceneBoundingRect accounts for the floating-origin parent.
        rect = ellipse.sceneBoundingRect()
        half = max(rect.width(), self._marker_px())
        centre = rect.center()
        return QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half)

    def _show_label_context_menu(self, view_pos):
        """Show context menu for label under cursor.

        With no label under the cursor this falls through to the general
        menu, so the waypoint and hard-negative actions are reachable in the
        labelling modes too - a right click that used to do nothing.
        """
        label_id, image_path = self._get_label_at_position(view_pos)
        if label_id is None:
            self._show_pan_context_menu(view_pos)
            return

        if label_id is not None:
            menu = QMenu(self)

            # Link option - always available
            link_action = menu.addAction("Link with...")
            box_link_action = menu.addAction("Link by Box...")

            # Check if label is linked (data slot 1 stores True if linked to
            # others)
            ellipse, _ = self._label_items.get(label_id, (None, None))
            is_linked = ellipse and ellipse.data(1)

            # Unlink option (only if label is linked to others). The old
            # "Show Linked" action is gone: linked groups now carry an
            # always-on coloured halo, so there is nothing to reveal.
            unlink_action = None
            object_cycle_action = None
            if is_linked:
                unlink_action = menu.addAction("Unlink")
                # The images this object is on, one at a time, from this
                # one (2026-11-19).
                object_cycle_action = menu.addAction(
                    "Cycle This Object's Images (Shift+O)")

            menu.addSeparator()

            export_object_action = menu.addAction(
                "Export Object Snippets...")
            export_object_action.setToolTip(
                "Export the true-positive snippets for this object - every "
                "image it was labelled in, or just the ones toggled on.")
            find_near_action = menu.addAction("Find Objects on Images Here")
            find_near_action.setToolTip(
                "Run the trained detector (Labels > Find Objects...) on the "
                "other images covering this place, and check what it finds "
                "in Model Review.")

            move_action = menu.addAction("Move")
            move_action.setToolTip(
                "Then click where the label should be. Right-click or "
                "Escape cancels.")
            describe_action = menu.addAction("Description...")
            group_id_action = menu.addAction("Group ID...")
            # The class, for the label and its whole linked object.
            class_menu = menu.addMenu("Change Class")
            class_actions = {}
            for name in getattr(self, "class_names", []):
                class_actions[class_menu.addAction(name)] = name
            class_menu.setEnabled(bool(class_actions))

            # Toggle layer visibility option
            toggle_layer_action = menu.addAction("Toggle Image Visibility")

            menu.addSeparator()
            remove_action = menu.addAction("Remove Label")

            action = menu.exec_(self.mapToGlobal(view_pos))

            if action == remove_action:
                self.label_removed.emit(label_id, image_path)
            elif action == link_action:
                self._enter_link_mode(label_id)
            elif action == box_link_action:
                self.enter_box_link_mode(label_id)
            elif action == move_action:
                self.enter_move_mode(label_id)
            elif action == export_object_action:
                self.export_object_requested.emit(label_id)
            elif action == find_near_action:
                self.find_objects_near_requested.emit(label_id)
            elif action == describe_action:
                self.label_describe_requested.emit(label_id)
            elif action == group_id_action:
                self.label_group_id_requested.emit(label_id)
            elif action in class_actions:
                self.label_class_change_requested.emit(
                    label_id, class_actions[action])
            elif action == unlink_action:
                self.label_unlinked.emit(label_id)
            elif action is not None and action == object_cycle_action:
                self.object_cycle_requested.emit(label_id)
            elif action == toggle_layer_action:
                # Get the layer_id from the image_path and emit toggle signal
                if image_path in self._path_to_layer:
                    layer_id = self._path_to_layer[image_path]
                    self.toggle_layer_visibility_requested.emit(layer_id)

    def _show_waypoint_context_menu(self, view_pos, waypoint_id: int):
        """Context menu for a waypoint marker under the cursor."""
        menu = QMenu(self)
        goto_action = menu.addAction("Go to Waypoint")
        rename_action = menu.addAction("Rename Waypoint...")
        menu.addSeparator()
        remove_action = menu.addAction("Remove Waypoint")

        action = menu.exec_(self.mapToGlobal(view_pos))
        if action == goto_action:
            self.waypoint_goto_requested.emit(waypoint_id)
        elif action == rename_action:
            self.waypoint_rename_requested.emit(waypoint_id)
        elif action == remove_action:
            self.waypoint_remove_requested.emit(waypoint_id)

    def _show_pan_context_menu(self, view_pos):
        """Show context menu for pan mode.

        A waypoint under the cursor takes precedence and gets its own menu,
        mirroring how a label marker claims the right click in labeling modes.
        """
        waypoint_id = self._waypoint_at_position(view_pos)
        if waypoint_id is not None:
            self._show_waypoint_context_menu(view_pos, waypoint_id)
            return

        menu = QMenu(self)

        # Waypoints are geographic, so the pixel zone (non-georeferenced
        # images) has no coordinate to record - offer the action greyed out
        # with the reason rather than silently storing a meaningless position.
        easting, northing = self._scene_to_web(self.mapToScene(view_pos))
        in_pixel_zone = self.is_in_pixel_zone(easting)
        if in_pixel_zone:
            add_waypoint_action = menu.addAction(
                "Add waypoint here (needs a georeferenced location)")
            add_waypoint_action.setEnabled(False)
        else:
            add_waypoint_action = menu.addAction("Add waypoint here")
        menu.addSeparator()

        show_in_view_action = menu.addAction("Select layers in view")
        hide_outside_action = menu.addAction("Unselect layers outside view")

        # Actions on the topmost image under the cursor: hide it (so the
        # ones stacked behind it become visible), or flip its hard-negative
        # -source flag ("this image holds confusers but no true positives" -
        # the H5 export can then slide it into gt=False negatives on request).
        unselect_action = None
        hn_action = None
        hit_layer_id = self._layer_id_at(easting, northing)
        if hit_layer_id is not None:
            layer = self._layers[hit_layer_id]
            menu.addSeparator()
            unselect_action = menu.addAction(
                f"Unselect layer  ({layer.name})")
            hn_action = menu.addAction(
                f"Hard negative source  ({layer.name})")
            hn_action.setCheckable(True)
            hn_action.setChecked(layer.file_path in self._hard_negative_paths)

        action = menu.exec_(self.mapToGlobal(view_pos))

        if action == add_waypoint_action and not in_pixel_zone:
            lon, lat = self._web_mercator_to_wgs84(easting, northing)
            if lon > 180.0:
                # Past the scene's east edge, where a layer across 180
                # degrees is laid: the same meridian within -180..180, as
                # a click there gives. 180.09 was stored, written to GPX,
                # and skipped by Import Waypoints (retest map R2, 2.10.3).
                lon -= 360.0
            self.waypoint_add_requested.emit(lon, lat)
        elif unselect_action is not None and action == unselect_action:
            self.layer_unselect_requested.emit(hit_layer_id)
        elif hn_action is not None and action == hn_action:
            self.hard_negative_toggle_requested.emit(hit_layer_id)
        elif action == show_in_view_action:
            self._show_layers_in_view()
        elif action == hide_outside_action:
            self._hide_layers_outside_view()

    def _hide_layers_outside_view(self):
        """Find layers that don't intersect the current view and emit signal to hide them."""
        view_bounds = self._get_view_bounds()
        view_west, view_south, view_east, view_north = view_bounds

        layers_to_hide = []

        for layer_id, layer in self._layers.items():
            if layer.bounds is None:
                continue

            layer_west, layer_south, layer_east, layer_north = layer.bounds

            # Check if layer bounds intersect with view bounds
            intersects = not (
                layer_east < view_west or   # layer is entirely to the left
                layer_west > view_east or   # layer is entirely to the right
                layer_north < view_south or  # layer is entirely below
                layer_south > view_north    # layer is entirely above
            )

            if not intersects:
                layers_to_hide.append(layer_id)

        if layers_to_hide:
            self.hide_layers_outside_view.emit(layers_to_hide)

    def _show_layers_in_view(self):
        """Find layers that intersect the current view and emit signal to show them."""
        view_bounds = self._get_view_bounds()
        view_west, view_south, view_east, view_north = view_bounds

        layers_to_show = []

        for layer_id, layer in self._layers.items():
            if layer.bounds is None:
                continue

            layer_west, layer_south, layer_east, layer_north = layer.bounds

            # Check if layer bounds intersect with view bounds
            intersects = not (
                layer_east < view_west or   # layer is entirely to the left
                layer_west > view_east or   # layer is entirely to the right
                layer_north < view_south or  # layer is entirely below
                layer_south > view_north    # layer is entirely above
            )

            if intersects:
                layers_to_show.append(layer_id)

        if layers_to_show:
            self.show_layers_in_view.emit(layers_to_show)

    def get_layers_in_view(self) -> list[str]:
        """Get layer IDs whose bounds intersect the current view.

        Returns:
            List of layer_ids that overlap with the visible viewport.
        """
        view_bounds = self._get_view_bounds()
        view_west, view_south, view_east, view_north = view_bounds

        result = []
        for layer_id, layer in self._layers.items():
            if layer.bounds is None:
                continue
            layer_west, layer_south, layer_east, layer_north = layer.bounds
            intersects = not (
                layer_east < view_west or
                layer_west > view_east or
                layer_north < view_south or
                layer_south > view_north
            )
            if intersects:
                result.append(layer_id)
        return result

    # ------------------------------------------------------------------
    # The gestures waiting for a click or a drag on a label: a Move, a
    # Link with, a Link by Box, the link chain. Each holds a bare label
    # id, and label ids start again at 1 in every project.
    # ------------------------------------------------------------------

    def end_gestures(self):
        """End every pending gesture, for a project that is going away.

        New, Open and Open Recovery come through clear_layers. Left
        armed, a Move begun in one project moved the label of the same
        number in the next at the first click, and a box link linked it
        (hunt M13, 2.10.2).
        """
        self.cancel_move_mode()
        if self._box_link_anchor is not None:
            self._exit_box_link_mode()
        if self._link_mode_active:
            self._exit_link_mode()
        self.set_chain_link_mode(False)

    def _end_gestures_without_a_label(self):
        """End the pending gestures whose label has no marker any more:
        the label was removed, not redrawn (see _gesture_check_timer)."""
        if (self._move_label_id is not None
                and self._move_label_id not in self._label_items):
            self.cancel_move_mode()
        if (self._box_link_anchor is not None
                and self._box_link_anchor not in self._label_items):
            self._exit_box_link_mode()
        if (self._link_mode_active
                and self._link_source_label_id not in self._label_items):
            self._exit_link_mode()

    def _enter_link_mode(self, source_label_id: int):
        """Enter link mode with the given label as the source."""
        self._link_mode_active = True
        self._link_source_label_id = source_label_id
        self.setCursor(_crosshair_cursor())

        # Highlight the source label
        if source_label_id in self._label_items:
            ellipse, _ = self._label_items[source_label_id]
            # Store original pen in data slot 2
            ellipse.setData(2, ellipse.pen())
            highlight_pen = QPen(
                QColor(
                    255,
                    255,
                    0),
                ellipse.pen().widthF() *
                2)
            ellipse.setPen(highlight_pen)

        self.link_mode_changed.emit(
            True, "Link mode: Click another label to link, or right-click/Escape to cancel")

    def _exit_link_mode(self):
        """Exit link mode and restore normal state."""
        # Restore source label appearance
        if self._link_source_label_id and self._link_source_label_id in self._label_items:
            ellipse, _ = self._label_items[self._link_source_label_id]
            original_pen = ellipse.data(2)
            if original_pen:
                ellipse.setPen(original_pen)

        self._link_mode_active = False
        self._link_source_label_id = None

        # Restore cursor based on mode. A link can end in Pan or Ruler
        # mode too: it is kept through a mode switch, and a project
        # switch or its label's removal ends it there (2.10.2).
        if self._mode == CanvasMode.PAN:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(_crosshair_cursor())

        self.link_mode_changed.emit(False, "")

    # ------------------------------------------------------------------
    # Moving a label: right-click > Move, then click where it should be.
    # Asked for 2026-10-02 - a label placed a little off used to mean
    # removing it and placing another, losing everything recorded on it.
    # ------------------------------------------------------------------

    def enter_move_mode(self, label_id: int):
        """Wait for the click that says where ``label_id`` goes."""
        if label_id not in self._label_items:
            return
        if self._link_mode_active:
            self._exit_link_mode()
        self.cancel_move_mode()
        self._move_label_id = label_id
        ellipse, _ = self._label_items[label_id]
        self._move_original_pen = ellipse.pen()
        ellipse.setPen(QPen(QColor(255, 255, 0),
                            ellipse.pen().widthF() * 2))
        self.setCursor(_crosshair_cursor())
        self.move_mode_changed.emit(
            True, "Move label: click its new position - right-click or "
                  "Escape cancels")

    def move_mode_active(self) -> bool:
        return self._move_label_id is not None

    def cancel_move_mode(self, message: str = ""):
        """Leave move mode without moving anything (no-op when not in it)."""
        if self._move_label_id is None:
            return
        self._end_move_mode()
        self.move_mode_changed.emit(False, message)

    def _end_move_mode(self):
        """Put the marker and the cursor back as they were."""
        item = self._label_items.get(self._move_label_id)
        if item is not None and self._move_original_pen is not None:
            item[0].setPen(self._move_original_pen)
        self._move_label_id = None
        self._move_original_pen = None
        if self._mode in LABELING_MODES:
            self.setCursor(_crosshair_cursor())
        elif self._mode == CanvasMode.PAN:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def _move_target_layer(self, label_id: int, easting: float,
                           northing: float) -> "TiledLayer | None":
        """The image a move's click is on.

        The label's own image whenever the click is on it and it is
        showing, even with another image drawn over the top: overlapping
        images are the normal case, and a small correction must not land
        the label on a neighbour. Otherwise the topmost image there.

        Not its own image where that one's picture is transparent and
        another image's pixels are what is drawn (hunt H1, 2.10.2): the
        label would sit on a pixel of its own image that holds nothing.
        Where no image draws anything there, its own, as before.
        """
        item = self._label_items.get(label_id)
        own_id = self._path_to_layer.get(item[0].data(0)) if item else None
        own = self._layers.get(own_id) if own_id is not None else None
        if (own is not None and own.visible
                and own.contains_point(easting, northing)
                and self._point_on_layer(own, easting, northing)[4]):
            if self._draws_data_at(own_id, own, easting, northing):
                return own
            hit = self._topmost_visible_at(easting, northing)
            other = self._layers.get(hit)
            if other is None or not self._draws_data_at(
                    hit, other, easting, northing):
                return own
            return other
        layer, _name, _group = self._get_layer_and_info_at_position(
            easting, northing)
        return layer

    def _move_click(self, view_pos):
        """A left click in move mode: ask for the move, or say why not.
        A click that cannot be a destination leaves the mode on, so a
        miss is not the end of the move."""
        label_id = self._move_label_id
        easting, northing = self._scene_to_web(self.mapToScene(view_pos))
        layer = self._move_target_layer(label_id, easting, northing)
        if layer is None:
            self.label_rejected.emit(
                "No image there - click on an image to move the label, or "
                "Escape to cancel")
            return
        pixel_x, pixel_y, lon, lat, inside = self._point_on_layer(
            layer, easting, northing)
        if not inside:
            self.label_rejected.emit(
                f"No image data there - the click landed in {layer.name}'s "
                "transparent margin")
            return
        # Out of the mode first: the move rebuilds the marker.
        self._end_move_mode()
        self.move_mode_changed.emit(False, "")
        self.label_move_requested.emit(
            label_id, pixel_x, pixel_y, lon, lat, layer.name,
            layer.group_path, layer.file_path)

    def set_chain_link_mode(self, active: bool):
        """Enter or leave chain-link mode.

        While active, left-clicking labels links them all into one object
        (links are created immediately, click by click, so there is nothing to
        commit or lose). Works in any labeling mode, including on waterfall
        projections. Pressing N starts a new chain.
        """
        if active == self._chain_link_active:
            return
        if active:
            # Chain mode takes over the mouse: end the single-pair link mode
            # first.
            if self._link_mode_active:
                self._exit_link_mode()
            self._chain_link_active = True
            self._chain_link_anchor = None
            self._chain_members = set()
            self.setCursor(_crosshair_cursor())
            self.chain_link_changed.emit(
                True, "Chain link: click a label to anchor a chain - "
                      "N = new chain, Esc = done")
        else:
            self._chain_link_active = False
            self._chain_link_anchor = None
            self._chain_members = set()
            self._chain_restore_highlights()
            if self._mode in LABELING_MODES:
                self.setCursor(_crosshair_cursor())
            elif self._mode == CanvasMode.PAN:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            self.chain_link_changed.emit(False, "")

    def chain_link_new_chain(self):
        """Close the current chain; the next label clicked anchors a new one."""
        if not self._chain_link_active:
            return
        self._chain_restore_highlights()
        self._chain_link_anchor = None
        self._chain_members = set()
        self.chain_link_changed.emit(
            True, "Chain link: new chain - click a label to anchor it")

    def _chain_link_click(self, label_id: int):
        """Handle a click on a label while chain-link mode is active."""
        # First click (or the anchor was removed): anchor a new chain.
        if (self._chain_link_anchor is None
                or self._chain_link_anchor not in self._label_items):
            self._chain_link_anchor = label_id
            self._chain_members = {label_id}
            self._chain_highlight_label(label_id)
            self.chain_link_changed.emit(
                True, "Chain link: anchored - click labels to link them, "
                      "N = new chain, Esc = done")
            return
        if label_id in self._chain_members:
            return  # already part of this chain
        self._chain_members.add(label_id)
        self._chain_highlight_label(label_id)
        # Link immediately; project-side handling merges object groups and
        # updates linked indicators (and measurement wiring) right away.
        self.labels_linked.emit(self._chain_link_anchor, label_id)
        self.chain_link_changed.emit(
            True, f"Chain link: {len(self._chain_members)} labels in this "
                  "chain - N = new chain, Esc = done")

    def enter_box_link_mode(self, label_id: int):
        """Arm box linking with ``label_id`` as the anchor.

        Entered from the label's context menu. The next dragged box links
        every label inside it to this anchor's object (one shot); right
        click or Esc cancels.
        """
        # Take the mouse over from the other linking overlays.
        if self._link_mode_active:
            self._exit_link_mode()
        if self._chain_link_active:
            self.set_chain_link_mode(False)
        self._box_link_anchor = label_id
        self.setCursor(_crosshair_cursor())
        self.link_mode_changed.emit(
            True, f"Box link: drag a box around labels to link them to "
                  f"label #{label_id} - right-click or Esc cancels")

    def _exit_box_link_mode(self, message: str = ""):
        self._box_link_anchor = None
        self._box_link_origin = None
        if self._box_link_band is not None:
            self._box_link_band.hide()
        if self._mode in LABELING_MODES:
            self.setCursor(_crosshair_cursor())
        elif self._mode == CanvasMode.PAN:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.link_mode_changed.emit(False, message)

    def _labels_in_band(self, band_rect: QRect) -> list:
        """Label ids whose markers sit inside a dragged viewport box.

        Waterfall projections count as their source labels, just as clicks
        on them do.
        """
        scene_rect = self.mapToScene(band_rect).boundingRect()
        hits = []
        for label_id, (ellipse, _text) in self._label_items.items():
            if (ellipse.isVisible()
                    and scene_rect.contains(
                        ellipse.sceneBoundingRect().center())):
                hits.append(label_id)
        for label_id, ellipse, _text in self._waterfall_projection_items:
            if (label_id not in hits and ellipse.isVisible()
                    and scene_rect.contains(
                        ellipse.sceneBoundingRect().center())):
                hits.append(label_id)
        return sorted(hits)

    def _apply_box_link(self, band_rect: QRect):
        """Link every label in the box to the anchor, then end the mode."""
        anchor = self._box_link_anchor
        hits = [lid for lid in self._labels_in_band(band_rect)
                if lid != anchor]
        if not hits:
            # Nothing caught: keep the mode armed so the user can re-drag.
            self.link_mode_changed.emit(
                True, f"Box link: no labels in the box - drag around "
                      f"label markers to link them to label #{anchor}")
            return
        for label_id in hits:
            self.labels_linked.emit(anchor, label_id)
        self._exit_box_link_mode(
            f"Box link: {len(hits)} labels linked to label #{anchor}")

    _CHAIN_HIGHLIGHT_COLOR = QColor(255, 255, 0)

    def _chain_highlight_label(self, label_id: int):
        """Yellow-highlight a chained label (and any waterfall projections)."""
        items = []
        if label_id in self._label_items:
            items.append(self._label_items[label_id][0])
        for lid, ellipse, _text in self._waterfall_projection_items:
            if lid == label_id:
                items.append(ellipse)
        for ellipse in items:
            pen = ellipse.pen()
            if pen.color() == self._CHAIN_HIGHLIGHT_COLOR:
                continue  # already highlighted
            self._chain_highlighted.append((ellipse, QPen(pen)))
            ellipse.setPen(QPen(self._CHAIN_HIGHLIGHT_COLOR,
                                pen.widthF() * 2))

    def _chain_restore_highlights(self):
        """Undo the chain highlights, preserving pens changed in the meantime
        (e.g. a measured label's cyan outline set while the chain was open)."""
        for ellipse, pen in self._chain_highlighted:
            try:
                if ellipse.pen().color() == self._CHAIN_HIGHLIGHT_COLOR:
                    ellipse.setPen(pen)
            except RuntimeError:
                pass  # item was deleted with its label
        self._chain_highlighted = []

    # ------------------------------------------------------------------
    # Ruler: drag a line, read a ground distance. It touches no label - a
    # label's length and width are measured on its snippet, in the Snippet
    # Editor's Size section.
    # ------------------------------------------------------------------

    def _line_distance_m(self, start_scene, end_scene) -> float | None:
        """Geodesic length in metres of a line between two scene points.

        Scene coordinates are the scene projection's metres (scene Y =
        -northing); both endpoints go to WGS84 and are measured on the
        WGS84 ellipsoid, so the result is true ground distance rather than
        the latitude-inflated planar distance. (The pixel zone has no
        ground scale; _ruler_measure reports pixels there instead.)
        """
        e1, n1 = self._scene_to_web(start_scene)
        e2, n2 = self._scene_to_web(end_scene)
        lon1, lat1 = self._web_mercator_to_wgs84(e1, n1)
        lon2, lat2 = self._web_mercator_to_wgs84(e2, n2)
        return geodesic_distance(lat1, lon1, lat2, lon2)

    def _ruler_begin(self, view_pos):
        """Start a ruler measurement at the given view position."""
        self._clear_ruler()
        self._ruler_start = self.mapToScene(view_pos)
        self._ruler_dragging = True

        pen = QPen(QColor(255, 140, 0), 0)  # orange, cosmetic (constant width)
        pen.setCosmetic(True)
        self._ruler_line = QGraphicsLineItem(
            QLineF(self._ruler_start, self._ruler_start))
        self._ruler_line.setPen(pen)
        self._ruler_line.setZValue(self._get_label_z_base() + 5)
        self._scene.addItem(self._ruler_line)

        self._ruler_text = QGraphicsTextItem()
        self._ruler_text.setDefaultTextColor(QColor(255, 140, 0))
        font = QFont("Arial", 9)
        font.setBold(True)
        self._ruler_text.setFont(font)
        self._ruler_text.setZValue(self._get_label_z_base() + 6)
        self._scene.addItem(self._ruler_text)

        self._ruler_update(view_pos)

    def _ruler_update(self, view_pos):
        """Update the ruler line, on-canvas readout and status message."""
        if self._ruler_line is None or self._ruler_start is None:
            return
        end = self.mapToScene(view_pos)
        self._ruler_line.setLine(QLineF(self._ruler_start, end))

        value, unit = self._ruler_measure(self._ruler_start, end)
        text = self._format_ruler_distance(value, unit)
        self._position_ruler_text(end, text)
        self.ruler_changed.emit(True, f"Distance: {text}")

    def _ruler_measure(self, start, end) -> tuple[float, str]:
        """Return (distance, unit) for a ruler line.

        Geo layers give geodesic metres (scene coords are Web Mercator, so both
        endpoints are converted to WGS84 and measured with Haversine). In the
        pixel zone an image with georeferencing (shown as stored, Waterfall)
        is measured on the ground by it; one without has no real-world
        scale, so distance is reported in source pixels instead.
        """
        start_easting, start_northing = self._scene_to_web(start)
        if self.is_in_pixel_zone(start_easting):
            layer_id = self._layer_id_at(start_easting, start_northing)
            layer = self._layers.get(layer_id) if layer_id else None
            if layer is not None:
                # A georeferenced image shown as stored (Waterfall): the
                # ground length by its own georeferencing, metres as the
                # scale bar reads there - not its pixels (bug hunt
                # 2026-12-05).
                ends = [layer.pixel_to_latlon(*layer.scene_to_pixel(
                            *self._scene_to_web(point)))
                        for point in (start, end)]
                if None not in ends:
                    (lon1, lat1), (lon2, lat2) = ends
                    return geodesic_distance(lat1, lon1, lat2, lon2), "m"
            # Coordinate differences are origin-invariant, so raw scene deltas
            # give the correct pixel distance.
            d_scene = math.hypot(end.x() - start.x(), end.y() - start.y())
            return d_scene / PIXEL_ZONE_SCALE, "px"
        return self._line_distance_m(start, end), "m"

    @staticmethod
    def _format_ruler_distance(value: float, unit: str) -> str:
        """Human-readable distance string (m / km, or px in the pixel zone)."""
        if unit == "px":
            return f"{value:,.1f} px"
        if value >= 1000.0:
            return f"{value / 1000.0:.3f} km"
        return f"{value:.2f} m"

    def _position_ruler_text(self, end_scene, text: str):
        """Place the readout just off the ruler's end point, at constant size."""
        if self._ruler_text is None:
            return
        self._ruler_text.setPlainText(text)
        view_scale = self._view_scale()
        if view_scale > 0:
            self._ruler_text.setScale(1.0 / view_scale)
            offset = 12.0 / view_scale
        else:
            offset = 12.0
        self._ruler_text.setPos(end_scene.x() + offset, end_scene.y() - offset)

    def _rescale_ruler_text(self):
        """Keep the ruler readout a constant on-screen size after a zoom."""
        if self._ruler_text is None:
            return
        view_scale = self._view_scale()
        if view_scale > 0:
            self._ruler_text.setScale(1.0 / view_scale)

    def _clear_ruler(self):
        """Remove the ruler line + readout and reset ruler state."""
        had_ruler = self._ruler_line is not None
        for item in (self._ruler_line, self._ruler_text):
            if item is not None:
                self._scene.removeItem(item)
        self._ruler_line = None
        self._ruler_text = None
        self._ruler_start = None
        self._ruler_dragging = False
        if had_ruler:
            self.ruler_changed.emit(False, "")

    def clear_ruler(self):
        """Remove any ruler measurement currently on the canvas."""
        self._clear_ruler()

    def mark_location(self, lon: float, lat: float):
        """Drop a crosshair on a WGS84 coordinate, replacing any previous one.

        Parented to the origin group, so it is positioned in world coordinates
        and rides along with every floating-origin rebase for free. It ignores
        the view transform, so it stays the same size on screen at any zoom and
        upright when the view is rotated in image-up mode.
        """
        self.clear_location_marker()
        easting, northing = self._wgs84_to_web_mercator(lon, lat)
        easting = self._ground_x(easting, northing)
        marker = self._make_crosshair_marker(
            easting, northing, QColor(0, 200, 255),
            self._get_label_z_base() + 7)
        self._location_marker = marker

    def _ground_x(self, easting: float, northing: float) -> float:
        """The scene x of a point given by latitude and longitude alone
        (a waypoint, Go to): one world width east, past the scene's edge,
        where a shown layer across the 180 degree meridian holds that
        ground - the rule add_label_marker follows for a label's own
        layer - else ``easting``. A waypoint on such a picture stood a
        world away from it, and Go to its coordinates showed the empty
        west edge (retest map R2, 2.10.3).

        The layers across 180 are found once per layer added or removed,
        not per waypoint: a project's waypoints are drawn in one loop.
        """
        if easting >= 0.0:
            return easting
        key = (len(self._layers), self._next_id)
        if key != self._wrapping_key:
            self._wrapping_ids = tuple(
                layer_id for layer_id, layer in self._layers.items()
                if layer._wraps)
            self._wrapping_key = key
        east = easting + WORLD_WIDTH
        for layer_id in self._wrapping_ids:
            layer = self._layers.get(layer_id)
            if (layer is not None and layer_id in self._visible_layer_ids
                    and layer.contains_point(east, northing)):
                return east
        return easting

    def _place_waypoints_again(self):
        """A layer across 180 degrees was shown, hidden, added or
        removed: each waypoint marker goes where _ground_x now puts it -
        a project opens with its layers unticked, and a waypoint drawn
        then stayed at the west edge when the picture was ticked."""
        for marker, text in self._waypoint_items.values():
            x = marker.pos().x()
            plain = x - WORLD_WIDTH if x > WORLD_WIDTH / 2.0 else x
            placed = self._ground_x(plain, -marker.pos().y())
            if placed != x:
                marker.setPos(placed, marker.pos().y())
                text.setPos(placed, text.pos().y())

    @staticmethod
    def _crosshair_path(arm: float = 14.0, radius: float = 6.0) -> QPainterPath:
        """A circle with four gapped arms, sized in screen pixels.

        Shared by the go-to marker and waypoints so the two can never drift
        apart visually; the colour is what tells them apart.
        """
        path = QPainterPath()
        path.moveTo(-arm, 0.0)
        path.lineTo(-radius, 0.0)
        path.moveTo(radius, 0.0)
        path.lineTo(arm, 0.0)
        path.moveTo(0.0, -arm)
        path.lineTo(0.0, -radius)
        path.moveTo(0.0, radius)
        path.lineTo(0.0, arm)
        path.addEllipse(QPointF(0.0, 0.0), radius, radius)
        return path

    def _make_crosshair_marker(self, easting: float, northing: float,
                               color: QColor, z: float) -> QGraphicsPathItem:
        """Place a crosshair at a Web Mercator position.

        Parented to the origin group, so it is positioned in world coordinates
        and rides along with every floating-origin rebase for free. It ignores
        the view transform, so it stays the same size on screen at any zoom and
        upright when the view is rotated.
        """
        marker = QGraphicsPathItem(self._crosshair_path(), self._overlay_group)
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        marker.setPen(pen)
        marker.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        marker.setZValue(z)
        marker.setPos(easting, -northing)
        return marker

    def clear_location_marker(self):
        """Remove the go-to crosshair, if one is showing."""
        if self._location_marker is not None:
            self._scene.removeItem(self._location_marker)
            self._location_marker = None

    # ------------------------------------------------------------------
    # Waypoints: named geographic bookmarks drawn on the map
    # ------------------------------------------------------------------

    _WAYPOINT_COLOR = QColor(255, 170, 0)   # amber, vs the go-to marker's cyan

    def add_waypoint_marker(self, waypoint_id: int, name: str,
                            lon: float, lat: float):
        """Draw (or redraw) the marker and name for one waypoint."""
        self.remove_waypoint_marker(waypoint_id)
        easting, northing = self._wgs84_to_web_mercator(lon, lat)
        easting = self._ground_x(easting, northing)
        z = self._get_label_z_base() + 6
        marker = self._make_crosshair_marker(
            easting, northing, self._WAYPOINT_COLOR, z)

        text = QGraphicsTextItem(name)
        text.setDefaultTextColor(self._WAYPOINT_COLOR)
        font = QFont("Arial", 8)
        font.setBold(True)
        text.setFont(font)
        # Constant on-screen size and upright, like the label text.
        text.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        text.setZValue(z)
        text.setParentItem(self._overlay_group)
        text.setPos(easting, -northing)
        # Nudge clear of the crosshair arms (screen pixels, transform-ignored).
        text.setTransform(QTransform.fromTranslate(10.0, -22.0), True)

        visible = self._waypoints_visible and not self._waypoints_suppressed
        marker.setVisible(visible)
        text.setVisible(visible)
        self._waypoint_items[waypoint_id] = (marker, text)

    def remove_waypoint_marker(self, waypoint_id: int):
        """Remove one waypoint's marker, if present."""
        items = self._waypoint_items.pop(waypoint_id, None)
        if items is not None:
            for item in items:
                self._scene.removeItem(item)

    def clear_waypoint_markers(self):
        """Remove every waypoint marker from the canvas."""
        for waypoint_id in list(self._waypoint_items):
            self.remove_waypoint_marker(waypoint_id)

    def set_waypoints_visible(self, visible: bool):
        """Show or hide all waypoint markers (the panel's "Show on map")."""
        self._waypoints_visible = bool(visible)
        self._apply_waypoint_visibility()

    def _suppress_waypoints(self, suppressed: bool):
        """Hide waypoints for a mode where geography doesn't apply."""
        self._waypoints_suppressed = bool(suppressed)
        self._apply_waypoint_visibility()

    def _apply_waypoint_visibility(self):
        """Apply the combined user toggle and mode suppression to the items."""
        visible = self._waypoints_visible and not self._waypoints_suppressed
        for marker, text in self._waypoint_items.values():
            marker.setVisible(visible)
            text.setVisible(visible)

    def _waypoint_at_position(self, view_pos) -> "int | None":
        """Return the id of the waypoint under a view position, or None."""
        if not self._waypoint_items or self._waypoints_suppressed:
            return None
        if not self._waypoints_visible:
            return None
        scene_pos = self.mapToScene(view_pos)
        for waypoint_id, (marker, _text) in self._waypoint_items.items():
            rect = marker.sceneBoundingRect()
            if rect.contains(scene_pos):
                return waypoint_id
        return None

    def set_label_linked(self, label_id: int, is_linked: bool):
        """Update whether a label is linked to other labels."""
        if label_id in self._label_items:
            ellipse, _ = self._label_items[label_id]
            ellipse.setData(1, is_linked)  # Store linked status in data slot 1

    def set_label_measured(self, label_id: int, measured: bool,
                           length_m: float | None = None,
                           width_m: float | None = None):
        """Adorn a label marker to reflect whether it has length/width set.

        Measured labels get a cyan outline (the Snippet Editor's measure
        lines wear the same) and the dimensions appended to their text;
        clearing restores the class colour and base text. The size itself
        is measured in the Snippet Editor's Size section.
        """
        if label_id not in self._label_items:
            return
        ellipse, text = self._label_items[label_id]
        ellipse.setData(4, bool(measured))

        pen = ellipse.pen()
        if measured:
            pen.setColor(QColor(0, 200, 255))
        else:
            # Restore the default outline (derived from the class fill colour).
            pen.setColor(ellipse.brush().color().darker(150))
        ellipse.setPen(pen)

        if measured and (length_m is not None or width_m is not None):
            length_s = f"{length_m:.1f}" if length_m is not None else "?"
            width_s = f"{width_m:.1f}" if width_m is not None else "?"
            text.setData(1, f" ({length_s}×{width_s} m)")
        else:
            text.setData(1, "")
        self._set_caption(text)

    def set_label_rejected(self, label_id: int, rejected: bool):
        """Draw a label rejected in review dimmed, so it stays visible
        without being mistaken for a good one."""
        if label_id not in self._label_items:
            return
        for item in self._label_items[label_id]:
            item.setOpacity(REJECTED_OPACITY if rejected else 1.0)

    def set_label_made_by(self, label_id: int, text: str):
        """A "Labelled by ..." line for the marker's tooltip."""
        if label_id not in self._label_items:
            return
        self._label_items[label_id][0].setData(7, text or "")
        self._refresh_label_tooltip(label_id)

    def set_label_description(self, label_id: int, description: str):
        """Record a label's description and refresh the marker's tooltip.

        A tooltip rather than more text on the map: descriptions are sentences,
        and drawing them beside every marker would bury the imagery they are
        describing. Hovering is also how a user asks "which one is this?",
        which is the question a description answers.
        """
        if label_id not in self._label_items:
            return
        ellipse, _text = self._label_items[label_id]
        ellipse.setData(5, description or "")
        self._refresh_label_tooltip(label_id)

    def set_label_group_id(self, label_id: int, group_id: str):
        """Record a label's shared group name and refresh the tooltip."""
        if label_id not in self._label_items:
            return
        ellipse, _text = self._label_items[label_id]
        ellipse.setData(6, group_id or "")
        self._refresh_label_tooltip(label_id)

    def _refresh_label_tooltip(self, label_id: int):
        """Tooltip = group name line (if any) plus the description."""
        ellipse, text = self._label_items[label_id]
        parts = []
        if ellipse.data(6):
            parts.append(f"Group: {ellipse.data(6)}")
        if ellipse.data(5):
            parts.append(ellipse.data(5))
        if ellipse.data(7):
            parts.append(ellipse.data(7))
        tooltip = "\n".join(parts)
        for item in (ellipse, text):
            item.setToolTip(tooltip)

    def highlight_labels(self, label_ids: list[int], highlight: bool = True):
        """Highlight or unhighlight a set of label markers."""
        for label_id in label_ids:
            if label_id in self._label_items:
                ellipse, text = self._label_items[label_id]
                if highlight:
                    # Store original pen and apply highlight
                    if ellipse.data(
                            3) is None:  # data slot 3 for highlight state
                        ellipse.setData(3, ellipse.pen())
                    highlight_pen = QPen(
                        QColor(
                            0,
                            255,
                            255),
                        ellipse.pen().widthF() *
                        1.5)
                    ellipse.setPen(highlight_pen)
                else:
                    # Restore original pen
                    original_pen = ellipse.data(3)
                    if original_pen:
                        ellipse.setPen(original_pen)
                        ellipse.setData(3, None)
