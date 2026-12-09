"""The square of ground the detector looks at.

Ryan, 2026-12-09: the user gives the square's side in metres, which is cut
from the original pixels of the GeoTIFF and resampled to a fixed snippet
size in pixels (say 100 x 100). Images of different resolutions then show
the network an object of a given size on the ground at one size.

A whole image is resampled by the same factor rather than each snippet on
its own: a snippet of the resampled image is the same square of ground at
the same size, and the network can run over the whole picture once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


def _stretch(data: np.ndarray) -> np.ndarray:
    """Bands of any type to 0..255, each from its 2nd to 98th percentile."""
    out = np.empty(data.shape, np.uint8)
    for band in range(data.shape[0]):
        values = data[band].astype(np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            out[band] = 0
            continue
        low, high = np.percentile(finite, (2, 98))
        scaled = (values - low) / (high - low if high > low else 1.0)
        out[band] = np.clip(np.nan_to_num(scaled) * 255.0, 0, 255)
    return out


def read_scaled(path: str, scale: tuple[float, float]):
    """The image's original pixels resampled by ``scale``.

    Returns (rgb, fx, fy): rgb is H x W x 3 uint8, and fx, fy are the exact
    factors that a coordinate in original pixels (0 at the image's left
    and top edges) is multiplied by to land in it. Shrinking averages the
    pixels; enlarging interpolates them (bicubic).

    Proof-of-concept reading: the first three bands, or the first band
    three times, stretched if not 8-bit. The app's Display Settings are
    not applied yet.
    """
    import rasterio
    from PIL import Image

    with rasterio.open(path) as src:
        indexes = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        data = src.read(indexes)            # full resolution, no overviews
    if data.dtype != np.uint8:
        data = _stretch(data)
    rgb = np.ascontiguousarray(data.transpose(1, 2, 0))
    height, width = rgb.shape[:2]
    out_w = max(1, int(round(width * scale[0])))
    out_h = max(1, int(round(height * scale[1])))
    if (out_w, out_h) != (width, height):
        shrinking = out_w * out_h < width * height
        rgb = np.asarray(Image.fromarray(rgb).resize(
            (out_w, out_h), Image.BOX if shrinking else Image.BICUBIC))
    return rgb, out_w / width, out_h / height
