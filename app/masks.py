"""Named binary snippet masks: encoding, anchoring and statistics.

A mask is painted on a label's snippet and stored ON the label as a named
binary layer:

    {"name": "hull", "x0": 0, "y0": 0, "width": 30000, "height": 24000,
     "rle": "361200128,14,29986,..."}

As of project format 4.0 the window IS the full source image: x0/y0 are 0
and width/height equal the image dimensions, so the rle decodes directly
against the image with no anchoring step - the mask is co-registered with
its imagery. (Format 3.9 wrote the paint-time snippet crop instead;
readers honor whatever window an entry records, and 3.9 entries are
migrated to full-image on load.) The run COUNT barely changes between the
two anchorings - only the runs bordering empty ground grow large.

The compression, precisely: "rle" is a run-length encoding of the binary
window read row-major (row 0 left to right, then row 1, ...). Runs
alternate between 0s and 1s and ALWAYS start with a run of 0s - a mask
whose first pixel is set therefore begins "0,n,...". The runs must sum to
width*height exactly; decoders reject anything else rather than render a
shifted mask.

The runs are serialized as ONE comma-separated string, not a JSON array:
the project file is pretty-printed, and an array of integers costs a full
indented line (~20 bytes) per run - a few thousand runs ballooned into
tens of kilobytes of whitespace. As a string, the same mask is one line at
a few bytes per run. Readers accept the pre-release array form too, so
projects written before the change still load.

A full-image window over survey imagery can cover BILLIONS of pixels, so
nothing in this module ever materializes an entry-sized array: encoding,
windowed decoding, merging and migration all work on the runs themselves
(streams of per-row spans), costing O(number of runs) time and
O(requested window) memory.

Masks are independent binary layers: several can overlap on one snippet,
which a single labelled-component array could never represent.
"""
import numpy as np


def encode_rle(mask: np.ndarray) -> list:
    """Run-length encode a binary mask (row-major, zeros first)."""
    flat = np.asarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return []
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(boundaries).tolist()
    if flat[0]:
        runs.insert(0, 0)   # the encoding always starts with a zero-run
    return [int(r) for r in runs]


def decode_rle(runs: list, width: int, height: int) -> np.ndarray:
    """Decode :func:`encode_rle` output back to a (height, width) bool array.

    Raises ValueError when the runs do not cover exactly width*height
    pixels - a corrupt mask must fail loudly, not render shifted.
    """
    total = width * height
    if any(run < 0 for run in runs):
        # A negative run can make the sum come out right while the decode
        # walks backwards over pixels it already wrote - exactly the
        # silently shifted mask the exact-cover check exists to prevent.
        raise ValueError("mask RLE contains a negative run")
    if sum(runs) != total:
        raise ValueError(
            f"mask RLE covers {sum(runs)} pixels, window has {total}")
    flat = np.zeros(total, dtype=bool)
    pos = 0
    value = False
    for run in runs:
        if run:
            flat[pos:pos + run] = value
            pos += run
        value = not value
    return flat.reshape(height, width)


def mask_entry(name: str, x0: int, y0: int, mask: np.ndarray) -> dict:
    """Build the serialized form of one named mask (windowed anchoring).

    Format 3.9 wrote entries like this; 4.0 writers use
    :func:`full_image_entry` instead. Kept because readers must accept the
    windowed form, and tests exercise it.
    """
    h, w = mask.shape
    return {"name": name, "x0": int(x0), "y0": int(y0),
            "width": int(w), "height": int(h),
            "rle": ",".join(str(r) for r in encode_rle(mask))}


# ---------------------------------------------------------------------------
# Run/span arithmetic: everything below works on ordered per-row spans of
# 1-pixels, (row, col_start, col_end) with col_end exclusive, in absolute
# SOURCE-image coordinates - never on entry-sized arrays.
# ---------------------------------------------------------------------------

def prepare_entry(entry: dict) -> dict:
    """An entry with its RLE already parsed, for repeated window reads.

    Reading a mask into a window costs one pass over its runs, but the
    PARSE in front of that - splitting the string, int()-ing every token,
    summing the lot to check the cover - was paid again on every call. The
    H5 export asks each mask about each of the nine crops of every label,
    so a densely masked image spent tens of seconds re-reading the same
    strings (measured: 6.95 s for 7,200 crop/mask pairs).

    The result is the entry plus the parsed runs and the bounding box of
    the painted pixels, so a window that cannot touch the mask is rejected
    on four comparisons instead of a walk. It is still an entry - the
    name, anchor and size are all there - and passing it anywhere an entry
    goes works, including straight back into this function.

    The streaming invariant is untouched: runs, not pixels. Nothing here
    is entry-sized.
    """
    if "_runs" in entry:
        return entry
    prepared = dict(entry)
    runs = _validated_runs(entry)
    prepared["_runs"] = runs
    row0 = col0 = col1 = None
    row1 = 0
    for row, c0, c1 in _entry_row_spans(prepared):
        if row0 is None:
            # Spans arrive in raster order. The box starts at the first
            # span, columns too: begun at 0, it reached column 0 for a
            # mask lying wholly left of the image (3.0.0).
            row0, col0, col1 = row, c0, c1
        row1 = row + 1
        col0 = min(col0, c0)
        col1 = max(col1, c1)
    prepared["_bbox"] = (None if row0 is None
                         else (row0, row1, col0, col1))
    return prepared


def _validated_runs(entry: dict) -> list:
    """The entry's runs, checked for the two ways an RLE can lie."""
    runs = entry.get("_runs")
    if runs is not None:
        return runs
    ew, eh = int(entry["width"]), int(entry["height"])
    runs = entry_runs(entry)
    if any(run < 0 for run in runs):
        raise ValueError("mask RLE contains a negative run")
    if sum(runs) != ew * eh:
        raise ValueError(
            f"mask RLE covers {sum(runs)} pixels, window has {ew * eh}")
    return runs


def _entry_row_spans(entry: dict):
    """Yield the 1-runs of a serialized mask as absolute per-row spans."""
    ew = int(entry["width"])
    ex0, ey0 = int(entry["x0"]), int(entry["y0"])
    runs = _validated_runs(entry)
    pos = 0
    value = False
    for run in runs:
        if value and run:
            start, end = pos, pos + run
            r0, r1 = start // ew, (end - 1) // ew
            for r in range(r0, r1 + 1):
                c0 = start - r * ew if r == r0 else 0
                c1 = end - r * ew if r == r1 else ew
                yield (ey0 + r, ex0 + c0, ex0 + c1)
        pos += run
        value = not value


def _mask_row_spans(mask: np.ndarray, x0: int, y0: int):
    """Yield a window array's 1-runs as absolute per-row spans."""
    mask = np.asarray(mask, dtype=bool)
    for r in range(mask.shape[0]):
        row = mask[r]
        if not row.any():
            continue
        idx = np.flatnonzero(row[1:] != row[:-1]) + 1
        bounds = np.concatenate(([0], idx, [row.size]))
        value = bool(row[0])
        for i in range(len(bounds) - 1):
            if value:
                yield (y0 + r, x0 + int(bounds[i]), x0 + int(bounds[i + 1]))
            value = not value


def _spans_to_entry(name: str, spans, image_width: int,
                    image_height: int) -> dict:
    """Serialize ordered absolute spans as a FULL-IMAGE entry.

    Spans must be in raster order; parts outside the image are clipped.
    Touching spans merge, so the runs come out canonical.
    """
    runs = []
    pos = 0
    for row, c0, c1 in spans:
        if row < 0 or row >= image_height:
            continue
        c0, c1 = max(0, c0), min(image_width, c1)
        if c1 <= c0:
            continue
        start = row * image_width + c0
        length = c1 - c0
        gap = start - pos
        if gap < 0:
            raise ValueError("mask spans out of order")
        if gap == 0 and runs:
            runs[-1] += length      # abuts the previous 1-run: extend it
        else:
            runs.append(gap)
            runs.append(length)
        pos = start + length
    tail = image_width * image_height - pos
    if tail:
        runs.append(tail)
    if not runs:
        runs = [image_width * image_height]
    return {"name": name, "x0": 0, "y0": 0,
            "width": int(image_width), "height": int(image_height),
            "rle": ",".join(str(r) for r in runs)}


def full_image_entry(name: str, x0: int, y0: int, mask: np.ndarray,
                     image_width: int, image_height: int) -> dict:
    """Serialize a painted window as a full-image mask entry.

    The runs are composed arithmetically from the window's row spans - the
    image-sized canvas is never built (it can be billions of pixels).
    """
    return _spans_to_entry(name, _mask_row_spans(mask, x0, y0),
                           image_width, image_height)


def entry_to_full_image(entry: dict, image_width: int,
                        image_height: int) -> dict:
    """Re-anchor a (possibly windowed) entry to the full image.

    Already-full entries pass through unchanged; this is the 3.9 -> 4.0
    load-time migration.
    """
    if (int(entry["x0"]) == 0 and int(entry["y0"]) == 0
            and int(entry["width"]) == int(image_width)
            and int(entry["height"]) == int(image_height)):
        return dict(entry)
    return _spans_to_entry(entry["name"], _entry_row_spans(entry),
                           image_width, image_height)


def shift_entry(entry: dict, dx: int, dy: int, new_width: int,
                new_height: int) -> dict:
    """The entry on an image cropped by ``dx`` columns on the left and
    ``dy`` rows on the top (negative: added), ``new_width`` by
    ``new_height`` afterwards, as a full-image entry; what leaves the
    image is clipped (2.8.6). Span arithmetic, as the migration does."""
    spans = ((row - dy, c0 - dx, c1 - dx)
             for row, c0, c1 in _entry_row_spans(entry))
    return _spans_to_entry(entry["name"], spans, int(new_width),
                           int(new_height))


def entry_runs(entry: dict) -> list:
    """The run list of a serialized mask (string form or legacy array)."""
    runs = entry["rle"]
    if isinstance(runs, str):
        return [int(token) for token in runs.split(",") if token]
    return [int(r) for r in runs]


def entry_array(entry: dict) -> np.ndarray:
    """The (height, width) bool array of a serialized mask.

    The width and height are read as every reader here reads an entry's
    window, with int(): a whole number written as text, a fraction cut
    towards zero, true and false as 1 and 0. (Read as they were, text gave
    a meaningless error and true or false was refused, 3.0.0.)
    """
    return decode_rle(entry_runs(entry), int(entry["width"]),
                      int(entry["height"]))


def entry_in_window(entry: dict, x0: int, y0: int,
                    width: int, height: int) -> np.ndarray:
    """A stored mask re-anchored into another source-pixel window.

    Both the mask and the requested window are source-pixel rectangles, so
    this is a pure translate-and-intersect: pixels of the mask that fall
    inside the window land at their true source position, everything else is
    False. This is what keeps a mask painted at one snippet size correct
    under any other - and what aligns it with the H5 export's window.

    Streams the entry's runs rather than decoding its window (which, for a
    full-image entry over survey imagery, would be a multi-gigabyte array):
    memory is the REQUESTED window only.

    An entry through prepare_entry knows where its painted pixels are, so
    a window that cannot touch them returns here without a walk - which is
    most (crop, mask) pairs of an export, since a mask belongs to one
    object and the crops are spread over the whole raster.
    """
    out = np.zeros((height, width), dtype=bool)
    wy1, wx1 = y0 + height, x0 + width
    if "_bbox" in entry:
        box = entry["_bbox"]
        if box is None:
            return out
        row0, row1, col0, col1 = box
        if row1 <= y0 or row0 >= wy1 or col1 <= x0 or col0 >= wx1:
            return out
    for row, c0, c1 in _entry_row_spans(entry):
        if row >= wy1:
            break               # spans arrive in raster order
        if row < y0:
            continue
        cc0, cc1 = max(c0, x0), min(c1, wx1)
        if cc1 > cc0:
            out[row - y0, cc0 - x0:cc1 - x0] = True
    return out


def _run_ids(ground: np.ndarray, axis: int) -> np.ndarray:
    """Number every unbroken run of ground along ``axis``: pixels of one
    run share a number that no other run has. (A pixel that is not ground
    carries the number of the run after it; callers mask those out.)"""
    lines, length = ground.shape[1 - axis], ground.shape[axis]
    ids = np.cumsum(~ground, axis=axis, dtype=np.int32)
    offsets = np.arange(lines, dtype=np.int32) * (length + 1)
    return ids + (offsets[:, None] if axis == 1 else offsets[None, :])


def flood(seed: np.ndarray, ground: np.ndarray,
          diagonal: bool = False) -> np.ndarray:
    """Every ground pixel that can be reached from ``seed`` through
    ground: stepping up, down, left and right, or - with ``diagonal`` -
    corner to corner as well.

    Growing a pixel at a time takes as many passes as the region is long
    (hundreds, for a shadow across a large snippet). Here a pass takes
    whole runs: anything reached in a row claims the rest of its run in
    that row, then the same down the columns, so a pass crosses the
    region and a handful of them finish it - quick enough to follow a
    drag.
    """
    ground = np.asarray(ground, dtype=bool)
    region = np.asarray(seed, dtype=bool) & ground
    if not region.any():
        return region
    runs = [_run_ids(ground, 1), _run_ids(ground, 0)]
    sizes = [int(ids.max()) + 1 for ids in runs]
    count = -1
    while True:
        for ids, size in zip(runs, sizes):
            reached = np.zeros(size, dtype=bool)
            reached[ids[region]] = True
            region = reached[ids] & ground
        if diagonal:
            grown = region.copy()
            grown[1:, 1:] |= region[:-1, :-1]
            grown[1:, :-1] |= region[:-1, 1:]
            grown[:-1, 1:] |= region[1:, :-1]
            grown[:-1, :-1] |= region[1:, 1:]
            region = grown & ground
        now = int(region.sum())
        if now == count:
            return region
        count = now


def _flood(seed: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Grow ``seed`` 4-connected through ``ground`` until it stops."""
    return flood(seed, ground)


def pixel_difference(pixels: np.ndarray, x: int, y: int) -> np.ndarray:
    """How unlike pixel (x, y) every pixel of ``pixels`` is: the most any
    channel differs, in levels - the wand's ground at every tolerance.
    Found once per press: a drag changes the tolerance, not the pixel.
    Bytes do not wrap (the larger less the smaller, channel by channel).

    IndexError when (x, y) is not a pixel of ``pixels`` - a negative x or y
    included, which numpy would have counted from the far side (3.0.0).
    """
    pixels = np.asarray(pixels)
    height, width = pixels.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise IndexError(f"pixel ({x}, {y}) is not on a {width} x {height} "
                         "snippet")
    value = pixels[y, x]
    difference = np.maximum(pixels, value) - np.minimum(pixels, value)
    if difference.ndim == 3:
        difference = difference.max(axis=2)
    return difference


def _flood_from(ground: np.ndarray, x: int, y: int) -> np.ndarray:
    """The ground reachable from pixel (x, y), flooded in a window round
    it that is widened while the patch reaches the window's edge. A patch
    a few pixels wide on a large snippet costs its own neighbourhood on
    every tolerance step of a drag, not the whole snippet; one that spans
    the snippet costs about a third more than a single flood of it all.
    """
    height, width = ground.shape
    region = np.zeros((height, width), dtype=bool)
    if not ground[y, x]:
        return region
    half = 64
    while True:
        r0, r1 = max(0, y - half), min(height, y + half + 1)
        c0, c1 = max(0, x - half), min(width, x + half + 1)
        window = ground[r0:r1, c0:c1]
        seed = np.zeros(window.shape, dtype=bool)
        seed[y - r0, x - c0] = True
        patch = flood(seed, window)
        # At an edge of the window that is not the snippet's, the patch
        # may go on beyond it.
        if not ((r0 > 0 and patch[0].any())
                or (r1 < height and patch[-1].any())
                or (c0 > 0 and patch[:, 0].any())
                or (c1 < width and patch[:, -1].any())):
            region[r0:r1, c0:c1] = patch
            return region
        half *= 2


def similar_region(pixels: np.ndarray, x: int, y: int, tolerance: int,
                   barrier: "np.ndarray | None" = None,
                   difference: "np.ndarray | None" = None) -> np.ndarray:
    """The patch around pixel (x, y) that looks like it: the wand.

    ``pixels`` is the snippet AS DISPLAYED - (height, width) or (height,
    width, channels), bytes - because "looks like" is a judgement made on
    what is on the screen. A pixel is like the one clicked when every
    channel is within ``tolerance`` levels of it, and it belongs to the
    patch when it can be reached from the click through pixels that are
    (up, down, left, right). ``barrier`` pixels are never taken and never
    crossed - other masks, when masks may not overlap. ``difference`` is
    ``pixel_difference(pixels, x, y)`` found already, by a host asked for
    the patch at tolerance after tolerance of one drag.

    Empty when the click is outside the snippet or on the barrier.
    """
    pixels = np.asarray(pixels)
    height, width = pixels.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        return np.zeros((height, width), dtype=bool)
    if difference is None:
        difference = pixel_difference(pixels, x, y)
    ground = difference <= tolerance
    if barrier is not None:
        ground &= ~np.asarray(barrier, dtype=bool)
    return _flood_from(ground, x, y)


def grow(mask: np.ndarray,
         barrier: "np.ndarray | None" = None) -> np.ndarray:
    """``mask`` a pixel wider all round: every pixel beside one of its own
    (above, below, left or right) joins it - except ``barrier`` pixels,
    other masks' when masks may not overlap."""
    mask = np.asarray(mask, dtype=bool)
    grown = mask.copy()
    grown[1:, :] |= mask[:-1, :]
    grown[:-1, :] |= mask[1:, :]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    if barrier is not None:
        grown &= ~np.asarray(barrier, dtype=bool) | mask
    return grown


def shrink(mask: np.ndarray) -> np.ndarray:
    """``mask`` a pixel narrower all round: a pixel stays only if the four
    beside it are in the mask too.

    The window's edge is not an edge of the mask. A mask painted at a
    larger snippet size runs on beyond the window being edited, so beyond
    the window counts as mask: nothing is eaten inward from a border the
    mask merely happens to be cut off by.
    """
    mask = np.asarray(mask, dtype=bool)
    kept = mask.copy()
    kept[1:, :] &= mask[:-1, :]
    kept[:-1, :] &= mask[1:, :]
    kept[:, 1:] &= mask[:, :-1]
    kept[:, :-1] &= mask[:, 1:]
    return kept


def pieces(mask: np.ndarray) -> "tuple[np.ndarray, int]":
    """Number the separate pieces of a mask: (labels, how many).

    ``labels`` is 0 off the mask and 1..n on it, one number a piece.
    Pixels that touch only corner to corner are the same piece: a thin
    line drawn on the slant is one stroke, not a row of specks.

    Each row is cut into its unbroken runs, runs in neighbouring rows
    that touch are joined, and every run takes the number of the group
    it ends up in - so the work that is not numpy's is a loop over the
    places runs touch, not over pixels.
    """
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    if not mask.any():
        return labels, 0
    runs = _run_ids(mask, 1)
    span = int(runs.max()) + 1
    touching = []
    for upper, lower in (
            (np.s_[:-1, :], np.s_[1:, :]),          # straight below
            (np.s_[:-1, :-1], np.s_[1:, 1:]),       # below and right
            (np.s_[:-1, 1:], np.s_[1:, :-1])):      # below and left
        both = mask[upper] & mask[lower]
        touching.append(runs[upper][both].astype(np.int64) * span
                        + runs[lower][both])
    parent = {}

    def root(run):
        while parent.get(run, run) != run:
            parent[run] = parent.get(parent[run], parent[run])
            run = parent[run]
        return run

    for pair in np.unique(np.concatenate(touching)).tolist():
        a, b = root(pair // span), root(pair % span)
        if a != b:
            parent[max(a, b)] = min(a, b)
    present = np.unique(runs[mask])
    roots = np.array([root(run) for run in present.tolist()])
    numbers = np.unique(roots, return_inverse=True)[1] + 1
    table = np.zeros(span, dtype=np.int32)
    table[present] = numbers
    labels[mask] = table[runs[mask]]
    return labels, int(numbers.max())


def remove_specks(mask: np.ndarray,
                  smaller_than: int) -> "tuple[np.ndarray, int]":
    """Drop the separate pieces of ``mask`` with fewer than
    ``smaller_than`` pixels: (cleaned, pieces removed).

    The largest piece always stays, however small: specks are what is
    left lying about a mask, and a mask that is one small piece is not
    a speck of itself.
    """
    mask = np.asarray(mask, dtype=bool)
    labels, count = pieces(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    specks = sizes < smaller_than
    specks[0] = False
    specks[int(np.argmax(sizes))] = False
    removed = int(specks.sum())
    if removed == 0:
        return mask, 0
    return mask & ~specks[labels], removed


def fill_enclosed(mask: np.ndarray,
                  barrier: "np.ndarray | None" = None
                  ) -> "tuple[np.ndarray, int]":
    """Fill every region the mask fully encloses; returns (filled, added).

    The complement is flooded inward from the window border; whatever open
    ground the flood cannot reach is enclosed by the mask and gets filled.
    An outline with a gap encloses nothing - its inside leaks to the border
    through the gap - so ``added`` comes back 0 and the mask is returned
    unchanged, which is exactly the "refuse to fill an unclosed hull"
    behaviour the editor wants.

    ``barrier`` is other masks' pixels acting as walls (the editor passes
    them when overlap is not allowed): the flood cannot cross them, so a
    shadow drawn up to the hull is closed by the hull's edge, and the
    fill never writes into them - the hull keeps its pixels. With walls in
    play a hole is filled only if it touches THIS mask: a hull drawn as an
    outline and never filled has an interior just as enclosed by the
    combined walls, and that interior is the hull's, not the shadow's.
    With no barrier every enclosed hole touches the mask by definition,
    so the rule changes nothing.

    The flood is 4-connected, which makes the OUTLINE effectively
    8-connected: a hand-drawn one-pixel stroke whose pixels only touch
    diagonally still counts as closed.

    A window of no rows or no columns encloses nothing: the mask comes
    back unchanged, as from the other tidy tools (it raised IndexError
    until 3.0.0).
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return mask, 0
    solid = mask
    if barrier is not None:
        solid = mask | np.asarray(barrier, dtype=bool)
    open_ground = ~solid
    edge = np.zeros_like(mask)
    edge[0, :] = edge[-1, :] = True
    edge[:, 0] = edge[:, -1] = True
    outside = _flood(edge, open_ground)
    holes = open_ground & ~outside
    if barrier is not None and holes.any():
        # Keep only the holes that border this mask's own pixels.
        touching = np.zeros_like(mask)
        touching[1:, :] |= mask[:-1, :]
        touching[:-1, :] |= mask[1:, :]
        touching[:, 1:] |= mask[:, :-1]
        touching[:, :-1] |= mask[:, 1:]
        holes = _flood(touching & holes, holes)
    added = int(holes.sum())
    if added == 0:
        return mask, 0
    return mask | holes, added


def polygon_mask(points, width: int, height: int) -> np.ndarray:
    """The pixels inside a polygon, as a (height, width) boolean array.

    ``points`` are its corners in order, (x, y) in pixel coordinates where
    pixel (c, r) covers the unit square from (c, r) to (c + 1, r + 1) - a
    click on the screen, divided by the zoom. A pixel is inside when its
    CENTRE is: the rule every image editor uses, and the one that makes
    two polygons sharing an edge share no pixel. The polygon is closed
    from its last point to its first, and may run off the window, where
    it is clipped. Fewer than three points enclose nothing.

    Even-odd filling, so a shape drawn crossing itself (a figure of eight)
    fills both its lobes rather than whichever winding happens to count.

    Each edge is walked once: for every row whose centre line it crosses,
    the column where "inside" flips is found, and a running count along
    the row turns the flips into the filled spans.

    A window of no size - or of a negative one - holds nothing, and a
    corner that is not a finite number (NaN or an infinity) makes a shape
    that encloses nothing: the result is empty either way. So does a
    corner so far out that working out where an edge crosses a row
    overflows. (Until 3.0.0 a negative size raised, and such corners
    mostly raised but at times filled.)
    """
    if width <= 0 or height <= 0:
        return np.zeros((max(0, height), max(0, width)), dtype=bool)
    inside = np.zeros((height, width), dtype=bool)
    if len(points) < 3:
        return inside
    if not np.isfinite(np.asarray(points, dtype=np.float64)).all():
        return inside
    flips = np.zeros((height, width + 1), dtype=np.int32)
    closed = list(points) + [points[0]]
    for (x1, y1), (x2, y2) in zip(closed, closed[1:]):
        if y1 == y2:
            continue                    # level with the rows: crosses none
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        # Rows whose centre (r + 0.5) lies in [y1, y2): half-open, so a
        # corner sitting exactly on a centre line is counted once.
        first = max(0, int(np.ceil(y1 - 0.5)))
        last = min(height - 1, int(np.ceil(y2 - 0.5)) - 1)
        if last < first:
            continue
        rows = np.arange(first, last + 1)
        with np.errstate(over="ignore", invalid="ignore"):
            crossing = x1 + (rows + 0.5 - y1) * (x2 - x1) / (y2 - y1)
        if not np.isfinite(crossing).all():
            return inside               # overflowed: as a corner at infinity
        # The first column whose centre is at or right of the crossing.
        columns = np.clip(np.ceil(crossing - 0.5), 0, width).astype(np.intp)
        np.add.at(flips, (rows, columns), 1)
    return (np.cumsum(flips, axis=1)[:, :width] % 2).astype(bool)


def merged_entry(name: str, x0: int, y0: int, layer: np.ndarray,
                 previous: "dict | None" = None,
                 image_size: "tuple[int, int] | None" = None) -> dict:
    """Serialize an edited window WITHOUT losing pixels outside it.

    The editor paints inside one window, but a previously stored mask may
    extend beyond it (painted earlier at a larger snippet size). Committing
    only the visible window would silently crop that content - so the
    edited window replaces its region wholesale (erasures included) while
    everything outside it survives untouched.

    With ``image_size`` (width, height) the result is a full-image entry,
    spliced run-by-run: the previous entry's spans are clipped AGAINST the
    edited rectangle, the window's own spans dropped in, and the whole lot
    re-serialized - no array larger than the edited window is ever built.
    Without it (legacy callers, old tests) the result covers the union of
    the two windows, as format 3.9 did. The previous window's numbers are
    then read with int(), as every reader here reads them (until 3.0.0
    they were taken as they were: text raised, and fractions raised or
    not as their order happened to fall).
    """
    if image_size is not None:
        iw, ih = image_size
        h, w = layer.shape
        rx0, ry0, rx1, ry1 = x0, y0, x0 + w, y0 + h
        pieces = []
        if previous is not None:
            for row, c0, c1 in _entry_row_spans(previous):
                if ry0 <= row < ry1:
                    # Keep only the parts outside the edited rectangle.
                    if c0 < rx0:
                        pieces.append((row, c0, min(c1, rx0)))
                    if c1 > rx1:
                        pieces.append((row, max(c0, rx1), c1))
                else:
                    pieces.append((row, c0, c1))
        pieces.extend(_mask_row_spans(layer, x0, y0))
        pieces.sort()
        return _spans_to_entry(name, pieces, iw, ih)
    if previous is None:
        return mask_entry(name, x0, y0, layer)
    h, w = layer.shape
    px0, py0 = int(previous["x0"]), int(previous["y0"])
    pw, ph = int(previous["width"]), int(previous["height"])
    ux0 = min(x0, px0)
    uy0 = min(y0, py0)
    ux1 = max(x0 + w, px0 + pw)
    uy1 = max(y0 + h, py0 + ph)
    union = entry_in_window(previous, ux0, uy0, ux1 - ux0, uy1 - uy0)
    union[y0 - uy0:y0 - uy0 + h, x0 - ux0:x0 - ux0 + w] = layer
    return mask_entry(name, ux0, uy0, union)


# How many columns of a row one group of the window's totals holds.
STATISTICS_STRIP = 64


def _valid_values(data: np.ndarray, nodata) -> np.ndarray:
    """Which of ``data`` (float64) count: finite, and not the declared
    ``nodata``."""
    from .snippets import nodata_mask

    valid = np.isfinite(data)
    invalid = nodata_mask(data, nodata)
    if invalid is not None:
        valid &= ~invalid
    return valid


def _moments(values: np.ndarray) -> tuple:
    """(count, sum, spread) of a 1-D float64 array, the spread being the
    sum of squared deviations from the values' own mean: two passes, so a
    near-constant run of values has a spread of about nothing however far
    it lies from zero."""
    count = int(values.size)
    if count == 0:
        return 0, 0.0, 0.0
    total = values.sum()
    deviations = values - total / count
    return count, total, (deviations * deviations).sum()


def window_totals(pixels: np.ndarray, nodata=None) -> list:
    """Sums of a raw (bands, height, width) window, for
    ``mask_statistics`` - taken once per snippet, so a stroke's readout
    costs the stroke's own pixels rather than the whole window.

    Each row is cut into strips of ``STATISTICS_STRIP`` columns (the last
    one short), and for every band a strip has its count of valid pixels,
    their sum, and their spread - the sum of squared deviations from the
    strip's OWN mean. One ``(count, total, spread)`` a band, each a
    (height, strips) array. Nodata - NaN, the infinities and the declared
    ``nodata`` - counts for nothing.

    Until 3.0.0 this was the window's sums about the window's mean, and the
    background was the window less the object: where the background was
    nearly constant and far from that mean, the two cancelled to rounding
    noise (a spread of 7.8e-05 where there was none). Strips about their
    own means are put together with no subtraction at all.
    """
    pixels = np.asarray(pixels)
    bands, height, width = pixels.shape
    strips = -(-width // STATISTICS_STRIP)
    padded = strips * STATISTICS_STRIP
    out = []
    for band in range(bands):           # a band at a time: less memory
        values = pixels[band].astype(np.float64, order="C")     # a copy
        kept = _valid_values(values, nodata)
        if padded != width:             # the last strip made up with nothing
            values = np.pad(values, ((0, 0), (0, padded - width)))
            kept = np.pad(kept, ((0, 0), (0, padded - width)))
        gone = ~kept
        np.copyto(values, 0.0, where=gone)
        # Every strip's values in a row of their own, summed pairwise in
        # order - as a one-dimensional run of them would be. Nodata is
        # there as 0.0, and adds nothing.
        values = values.reshape(height, strips, STATISTICS_STRIP)
        count = kept.reshape(values.shape).sum(axis=2, dtype=np.int64)
        total = values.sum(axis=2)
        mean = np.divide(total, count, out=np.zeros_like(total),
                         where=count > 0)
        values -= mean[..., None]
        np.copyto(values, 0.0, where=gone.reshape(values.shape))
        np.multiply(values, values, out=values)
        out.append((count, total, values.sum(axis=2)))
    return out


def mask_statistics(pixels: np.ndarray, mask: np.ndarray, nodata=None,
                    totals: "list | None" = None) -> "dict | None":
    """Per-band mean/std of the masked object versus the background.

    ``pixels`` is a (bands, height, width) array of RAW source values (not
    the display stretch - distributions of stretched bytes would be
    meaningless), ``mask`` the (height, width) binary layer. None when the
    mask selects nothing or everything (no comparison to make), when
    either side of a band is entirely nodata, or when there are no bands.

    Nodata is excluded from both distributions: a single NaN makes a mean
    NaN, so one row of swath exterior used to turn the whole readout into
    "nan", and a sentinel like -9999 drags the average somewhere
    meaningless. NaN and the infinities are always excluded; ``nodata``
    additionally excludes a declared sentinel value.

    ``totals`` is ``window_totals(pixels, nodata)`` taken already. The
    strips the mask's bounding box touches are read pixel by pixel - the
    object, and the background beside it - and every other strip is the
    background, its count, sum and spread from the totals. The readout
    after a stroke costs the stroke, where it used to cost the window (a
    third of a second at 2048 px).

    Every spread is about a mean of its own, and the background's strips
    are put together as within-strip spread plus between-strip spread,
    which adds and never subtracts: a background of one value reads 0,
    however far the object lies from it. Every sum is numpy's pairwise sum
    of one band's values in reading order, so the bits do not depend on
    how many bands there are. (Until 3.0.0 the background was the window
    less the object, which cancelled, and the object's sums ran across
    the bands when there were several.)
    """
    pixels = np.asarray(pixels)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != pixels.shape[1:]:
        raise ValueError(f"a {mask.shape} mask on a {pixels.shape} window")
    n_object = int(mask.sum())
    if n_object == 0 or n_object == mask.size or pixels.shape[0] == 0:
        return None
    if totals is None:
        totals = window_totals(pixels, nodata)
    if len(totals) != pixels.shape[0]:
        raise ValueError(f"totals of {len(totals)} bands for a window of "
                         f"{pixels.shape[0]}")
    width = pixels.shape[2]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    s0 = int(cols[0]) // STATISTICS_STRIP
    s1 = -(-(int(cols[-1]) + 1) // STATISTICS_STRIP)
    c0, c1 = s0 * STATISTICS_STRIP, min(width, s1 * STATISTICS_STRIP)
    box = mask[r0:r1, c0:c1]
    elsewhere = None
    sides = []
    for band, (count, total, spread) in enumerate(totals):
        data = pixels[band, r0:r1, c0:c1].astype(np.float64)
        valid = _valid_values(data, nodata)
        n_in, total_in, spread_in = _moments(data[box & valid])
        n_out, total_out, spread_out = _moments(data[~box & valid])
        if elsewhere is None:
            elsewhere = np.ones(count.shape, dtype=bool)
            elsewhere[r0:r1, s0:s1] = False
        # The background: the strips away from the box, and the box's own
        # background after them, the strips with nothing valid left out.
        counts = np.append(count[elsewhere], n_out)
        sums = np.append(total[elsewhere], total_out)
        spreads = np.append(spread[elsewhere], spread_out)
        some = counts > 0
        counts, sums, spreads = counts[some], sums[some], spreads[some]
        n_background = int(counts.sum())
        # A band with nothing valid on one side has no comparison to report.
        if n_in == 0 or n_background == 0:
            return None
        mean = sums.sum() / n_background
        apart = sums / counts - mean
        spread_background = spreads.sum() + (counts * (apart * apart)).sum()
        sides.append((total_in / n_in, np.sqrt(spread_in / n_in),
                      mean, np.sqrt(spread_background / n_background)))
    return {
        "pixels_object": n_object,
        "pixels_background": int(mask.size - n_object),
        "object_mean": [float(side[0]) for side in sides],
        "object_std": [float(side[1]) for side in sides],
        "background_mean": [float(side[2]) for side in sides],
        "background_std": [float(side[3]) for side in sides],
    }
