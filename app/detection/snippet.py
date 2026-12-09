"""The square of ground the detector looks at, and reading it.

Ryan, 2026-12-09: the user gives the square's side in metres, which is cut
from the original pixels of the GeoTIFF and resampled to a fixed snippet
size in pixels (say 100 x 100). Images of different resolutions then show
the network an object of a given size on the ground at one size.

Each image is resampled by one factor (``scale_of``) rather than each
snippet on its own: a snippet of the resampled image is the same square of
ground at the same size, and the network can run over it in one piece.
The resampled image is never made whole - a 20,000 px image enlarged would
be gigabytes - but read a rectangle at a time (``Resampled.read``): the
original pixels under it are read, drawn the way the group's Display
Settings draw them (as Model Review's chips are), and resampled, averaged
along an axis that shrinks and bicubic along one that enlarges. A
rectangle comes out as it would have been cut from the whole resampled
image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RESAMPLE_MARGIN = 3             # original pixels read round a rectangle


@dataclass(frozen=True)
class SnippetSpec:
    metres: float       # the square's side on the ground
    pixels: int         # the snippet's side as the network is given it

    def __post_init__(self):
        if not self.metres > 0 or not self.pixels > 0:
            raise ValueError("a snippet needs a positive size in metres "
                             "and in pixels")


def metres_per_pixel(image) -> tuple[float, float] | None:
    """Ground metres across one pixel of ``image`` (an ImageData), along
    its rows and down its columns; None without georeferencing."""
    if not image.original_width or not image.original_height:
        return None
    block = image._derived_geometry()
    width, height = block.get("geodesic_width_m"), block.get("geodesic_height_m")
    if not width or not height:
        return None
    return width / image.original_width, height / image.original_height


def scale_of(image, spec: SnippetSpec) -> tuple[float, float] | None:
    """Resampled pixels for one original pixel, across and down."""
    per_pixel = metres_per_pixel(image)
    if per_pixel is None:
        return None
    return (spec.pixels * per_pixel[0] / spec.metres,
            spec.pixels * per_pixel[1] / spec.metres)


def _filter(factor: float):
    """Averaged along an axis that shrinks, bicubic along one that
    enlarges (or stays). Pillow's box takes the original pixels whose
    centres fall in a resampled pixel: a centre exactly on the line
    between two goes to either by rounding, so there a rectangle can
    differ from the whole image by one original row or column."""
    from PIL import Image
    return Image.BOX if factor < 1.0 else Image.BICUBIC


def resampled_size(width: int, height: int, scale) -> tuple[int, int]:
    """The whole resampled image's size."""
    return (max(1, int(round(width * scale[0]))),
            max(1, int(round(height * scale[1]))))


class Resampled:
    """One image, resampled by ``scale``, read a rectangle at a time.

    Use as a context manager: the file is opened once for every read.
    ``display`` is the group's DisplaySettings (snapshot it on the GUI
    thread; app.display_settings.for_image). ``fx``, ``fy`` are the exact
    factors from original pixels to resampled ones (the rounded size over
    the original size).
    """

    def __init__(self, path: str, scale, display=None):
        self.path = str(path)
        self.scale = (float(scale[0]), float(scale[1]))
        self.display = display
        self._src = None
        self._context = None
        self._scaling = None
        self.width = self.height = 0            # original
        self.out_width = self.out_height = 0    # resampled
        self.fx = self.fy = 1.0

    def __enter__(self):
        from .. import display_settings, gdal_config
        from ..snippets import cached_band_scaling
        if self.display is None:
            self.display = display_settings.for_image(self.path)
        self._context = gdal_config.opened(self.path)
        self._src = self._context.__enter__()
        try:
            self._scaling = cached_band_scaling(self._src,
                                                self.display.stretch)
            self.width, self.height = int(self._src.width), int(self._src.height)
            self.out_width, self.out_height = resampled_size(
                self.width, self.height, self.scale)
            self.fx = self.out_width / self.width
            self.fy = self.out_height / self.height
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        context, self._context, self._src = self._context, None, None
        if context is not None:
            context.__exit__(None, None, None)
        return False

    def to_resampled(self, x, y):
        return (np.asarray(x, np.float64) * self.fx,
                np.asarray(y, np.float64) * self.fy)

    def original(self, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        """(h, w, 3) uint8 of original pixels, drawn the group's way;
        black where there is no data (or the file fails a read)."""
        from rasterio.windows import Window
        from ..snippets import _display_window
        try:
            rgb = _display_window(self._src, Window(x0, y0, w, h),
                                  self._scaling, self.display)
        except Exception:  # noqa: BLE001 - a bad block reads as nothing
            rgb = None
        if rgb is None or rgb.shape[:2] != (h, w):
            out = np.zeros((h, w, 3), np.uint8)
            if rgb is not None:
                hh, ww = min(h, rgb.shape[0]), min(w, rgb.shape[1])
                out[:hh, :ww] = rgb[:hh, :ww, :3]
            return out
        return np.ascontiguousarray(rgb[:, :, :3])

    def read(self, ox0: int, oy0: int, ow: int, oh: int) -> np.ndarray:
        """(oh, ow, 3) uint8: the rectangle of the resampled image at
        (ox0, oy0), as cut from the whole one. Beyond the image's edge it
        is the picture mirrored (as the network's own padding of a whole
        image would be)."""
        from PIL import Image
        cx0, cy0 = max(0, ox0), max(0, oy0)
        cx1 = min(self.out_width, ox0 + ow)
        cy1 = min(self.out_height, oy0 + oh)
        if cx1 <= cx0 or cy1 <= cy0:
            # Wholly outside: mirror what is nearest (a sliver of edge).
            near_x = min(max(ox0, 0), self.out_width - 1)
            near_y = min(max(oy0, 0), self.out_height - 1)
            edge = self.read(near_x, near_y, 1, 1)
            return np.broadcast_to(edge, (oh, ow, 3)).copy()
        # The original pixels under it, with a margin for the filter.
        bx0, bx1 = cx0 / self.fx, cx1 / self.fx
        by0, by1 = cy0 / self.fy, cy1 / self.fy
        rx0 = max(0, int(math.floor(bx0)) - RESAMPLE_MARGIN)
        ry0 = max(0, int(math.floor(by0)) - RESAMPLE_MARGIN)
        rx1 = min(self.width, int(math.ceil(bx1)) + RESAMPLE_MARGIN)
        ry1 = min(self.height, int(math.ceil(by1)) + RESAMPLE_MARGIN)
        crop = self.original(rx0, ry0, rx1 - rx0, ry1 - ry0)
        size = (cx1 - cx0, cy1 - cy0)
        if (self.out_width, self.out_height) == (self.width, self.height):
            part = crop[cy0 - ry0:cy1 - ry0, cx0 - rx0:cx1 - rx0]
        else:
            # A pass across, then one down. Pillow's one call with a box
            # comes out otherwise for some shapes (2026-12-09, Pillow 13: a
            # 32 px square enlarged 1.25 times was up to 17 levels off the
            # whole image's on a third of its pixels); a pass at a time
            # matches the whole image's within 1. Each pass has its own
            # filter: one chosen by fx * fy put bicubic on an axis that
            # shrinks when the other enlarged more (degree pixels away from
            # the equator), reaching past the margin (2026-12-09).
            rows = crop.shape[0]
            across = Image.fromarray(crop).resize(
                (size[0], rows), _filter(self.fx),
                box=(bx0 - rx0, 0, bx1 - rx0, rows))
            part = np.asarray(across.resize(
                size, _filter(self.fy),
                box=(0, by0 - ry0, size[0], by1 - ry0)))
        pad = ((cy0 - oy0, oy0 + oh - cy1), (cx0 - ox0, ox0 + ow - cx1),
               (0, 0))
        if any(p for axis in pad for p in axis):
            part = np.pad(part, pad, mode="symmetric")
        return np.ascontiguousarray(part)

    def chips(self, xs, ys, size: int) -> np.ndarray:
        """(n, size, size, 3) uint8 squares of the resampled image
        centred at (xs[i], ys[i]) in ORIGINAL pixels."""
        rx, ry = self.to_resampled(xs, ys)
        out = np.empty((len(rx), size, size, 3), np.uint8)
        order = sorted(range(len(rx)), key=lambda i: (ry[i], rx[i]))
        for i in order:
            left = int(round(rx[i] - size / 2.0))
            top = int(round(ry[i] - size / 2.0))
            out[i] = self.read(left, top, size, size)
        return out
