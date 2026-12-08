"""Turning a drawn line into a label's two orientations.

The user drags start -> end across a snippet; that vector yields:

- principal_angle_rad: the standard unit-circle angle of the vector in
  UN-WARPED source-pixel space, radians in (-pi, pi]. Axes: x is +column
  (rightward along a row), y is UP the columns (-row). So a drag from top
  right to bottom left is about -3*pi/4 (-135 degrees), rightward along a
  row is 0, straight up the image is +pi/2. atan2 with the row axis negated
  gives exactly this; the one edge case is the negative-zero row delta that
  would return -pi, normalised to +pi so the range stays (-pi, pi].

- true_heading_deg: the geographic heading of the same vector, degrees
  clockwise from TRUE north in [0, 360). Both endpoints are pushed through
  the image's affine transform into its CRS, then to WGS84, and the forward
  azimuth between them comes from a geodesic solve - which is what makes the
  heading TRUE north rather than grid north, projection convergence and all.
  None when the image has no georeferencing.

- ground_length_m: how long the same line is on the ground, in metres on
  the WGS84 ellipsoid - the Snippet Editor's Size section measures a
  label's length and width with it. The same two steps as the heading,
  and the same geodesic solve, so it agrees with the canvas's Ruler.

Snippet coordinates are source-pixel coordinates (snippets are un-warped and
axis-aligned crops), so callers only add the crop's top-left offset.
"""
import math

from pyproj import Transformer

from .labels import GEOD as _GEOD, WGS84

# The ellipsoid lives in labels now, so the headings measured here and the
# distances stored on a label cannot drift onto different earth models.

# The WKT of a CRS -> has it a way to latitude and longitude?
_has_ground: dict = {}


def crs_has_ground(crs) -> bool:
    """Can a position in ``crs`` be taken to latitude and longitude, as
    every function below needs? A LOCAL_CS site grid cannot: since
    2.10.2 the project holds such a file as a plain picture (hunt M4),
    and handed one, every measured line raised in pyproj (retest map R1,
    2.10.3). canvas.crs_placeable's question, asked of WGS84: the
    Snippet Editor does not import the canvas. Answered once per CRS;
    for the UI thread (pyproj).
    """
    if crs is None:
        return False
    wkt = crs.to_wkt()
    known = _has_ground.get(wkt)
    if known is None:
        try:
            Transformer.from_crs(crs, WGS84, always_xy=True)
            known = True
        except Exception:      # noqa: BLE001 - pyproj's ProjError, CRSError
            known = False
        _has_ground[wkt] = known
    return known


def principal_angle_rad(col_start: float, row_start: float,
                        col_end: float, row_end: float) -> float | None:
    """Unit-circle angle of the start->end vector in image-pixel space.

    Returns radians in (-pi, pi], or None for a zero-length vector - a click
    without a drag carries no direction and must not be stored as one.
    """
    dcol = col_end - col_start
    drow = row_end - row_start
    if dcol == 0.0 and drow == 0.0:
        return None
    angle = math.atan2(-drow, dcol)
    if angle <= -math.pi:      # atan2(-0.0, negative) -> -pi; keep (-pi, pi]
        angle = math.pi
    return angle


def pixel_angle_from_heading(heading_deg: float, lon: float, lat: float,
                             affine, crs) -> float | None:
    """The pixel-space principal angle matching a true-north heading.

    The inverse of :func:`true_heading_deg`, used when a heading measured on
    one linked label is propagated to another label of the same object on a
    DIFFERENT image: the shared truth is the ground heading, and this turns
    it back into that image's own unit-circle pixel angle through its
    georeferencing (rotation, convergence and all). Walks a short geodesic
    from (lon, lat) along the heading, maps both ends into pixel space, and
    takes the principal angle. None when the image has no georeferencing,
    or the label no place on the ground to walk from (hunt M9, 2.10.2).
    """
    if heading_deg is None or affine is None or crs is None \
            or lon is None or lat is None:
        return None
    transformer = Transformer.from_crs(WGS84, crs, always_xy=True)
    x1, y1 = transformer.transform(lon, lat)
    lon2, lat2, _back = _GEOD.fwd(lon, lat, heading_deg, 10.0)
    x2, y2 = transformer.transform(lon2, lat2)
    # A walk across the 180 degree meridian ends on the far side of the
    # world wherever the CRS's x wraps there: Geod.fwd gives -179.99...,
    # which a CRS in degrees keeps as it is and Web Mercator puts at
    # -20,037,5xx m. The angle came out half a turn out (2.11.7). The
    # same walk backwards cannot cross the meridian as well, so when the
    # step forward is out of all proportion to the step back, the step
    # back is the one to go by; anywhere else the two agree and the step
    # forward is kept, as before.
    lon0, lat0, _back = _GEOD.fwd(lon, lat, heading_deg + 180.0, 10.0)
    x0, y0 = transformer.transform(lon0, lat0)
    back = math.hypot(x1 - x0, y1 - y0)
    if back > 0.0 and not math.hypot(x2 - x1, y2 - y1) <= 100.0 * back:
        x1, y1, x2, y2 = x0, y0, x1, y1
    col1, row1 = ~affine * (x1, y1)
    col2, row2 = ~affine * (x2, y2)
    return principal_angle_rad(col1, row1, col2, row2)


def true_heading_deg(col_start: float, row_start: float,
                     col_end: float, row_end: float,
                     affine, crs) -> float | None:
    """True-north heading of the start->end vector, degrees CW in [0, 360).

    ``affine`` maps (col, row) -> CRS coordinates; ``crs`` is the image's
    native CRS. Returns None when either is missing (non-georeferenced
    imagery) or the vector has no length on the ground.
    """
    if affine is None or crs is None:
        return None
    if col_start == col_end and row_start == row_end:
        return None
    # Affine * (col, row): pixel centres, matching how labels store pixels.
    x1, y1 = affine * (col_start, row_start)
    x2, y2 = affine * (col_end, row_end)
    transformer = Transformer.from_crs(crs, WGS84, always_xy=True)
    lon1, lat1 = transformer.transform(x1, y1)
    lon2, lat2 = transformer.transform(x2, y2)
    azimuth, _back, dist = _GEOD.inv(lon1, lat1, lon2, lat2)
    if dist == 0.0:
        return None      # sub-pixel vector collapsed to one ground point
    return azimuth % 360.0


def ground_length_m(col_start: float, row_start: float,
                    col_end: float, row_end: float,
                    affine, crs) -> float | None:
    """Ground length of the start->end line, metres on the ellipsoid.

    None when the image has no georeferencing - pixels alone have no
    metres to give - or the line has no length.
    """
    if affine is None or crs is None:
        return None
    if col_start == col_end and row_start == row_end:
        return None
    x1, y1 = affine * (col_start, row_start)
    x2, y2 = affine * (col_end, row_end)
    transformer = Transformer.from_crs(crs, WGS84, always_xy=True)
    lon1, lat1 = transformer.transform(x1, y1)
    lon2, lat2 = transformer.transform(x2, y2)
    _azimuth, _back, dist = _GEOD.inv(lon1, lat1, lon2, lat2)
    dist = abs(dist)
    return dist if dist > 0.0 else None
