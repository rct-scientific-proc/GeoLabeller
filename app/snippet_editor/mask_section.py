"""The mask section: paint named binary masks onto label snippets.

Part of the Snippet Editor package (see app/snippet_editor/__init__.py):
MaskEditor is the window's Single view, and MaskSection the Masks section
of its column. Pick a snippet from the strip, add a named mask, and paint:
left-drag paints, right-drag erases, the brush size is adjustable, and
several masks can coexist on one snippet - each an independent binary
layer with its own overlay colour, kept from overlapping one another
unless Allow Overlap is on. The Polygon tool fills a shape clicked out
corner by corner (or cuts it out, begun with a right-click). The Wand
takes the connected patch of pixels that look like the one clicked - as
the snippet is displayed - within a tolerance a drag adjusts. Grow, Shrink
and Remove Specks tidy a mask a tool left nearly right. [ and ] make the
brush smaller and larger, and H, held, shows the imagery under the masks.

The paint surface itself is single_view.MaskPaintCanvas; the snippet list
is strip.SnippetStrip, which the window owns and places. This module is
what makes them a mask editor: the mask list, add/delete/fill, the overlap
toggle, the statistics, and committing every stroke to the label.
(Through 1.x this was a window of its own, Labels > Mask Editor.)

Masks are stored on the label as FULL-IMAGE run-length encodings (format
4.0): the painted window is spliced into the stored runs arithmetically,
so the entry is co-registered with its imagery and no image-sized array
is ever built - see app/masks.py for the exact format. Every stroke
re-encodes and emits immediately, so the project (and its autosave) is
never behind the screen. If an image's dimensions cannot be read, the
editor falls back to the 3.9 windowed anchoring, which readers still
honor.

The stats line is the point of the exercise: per-band mean +/- std of the
active mask's pixels versus the background, computed from RAW source
values, never from the display stretch.
"""
import numpy as np

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSlider,
    QSpinBox, QVBoxLayout, QWidget)

from ..settings_scope import settings
from ..debug_log import debug
from ..masks import (entry_in_window, fill_enclosed, grow, mask_statistics,
                     merged_entry, pixel_difference, polygon_mask,
                     remove_specks, shrink, similar_region, window_totals)
from ..snippets import (read_label_snippet, read_label_window_raw,
                        snippet_frame)
from .section import Section
from .single_view import (DEFAULT_BRUSH_PX, DEFAULT_TOLERANCE, MASK_COLORS,
                          MASK_SNIPPET_SIZE, TOOL_PAINT, TOOL_POLYGON,
                          TOOL_WAND, MaskPaintCanvas, apply_display_adjust)
from .strip import SnippetStrip, Worklist


# The context window (2.9.16): the Single view can show a larger window
# of the image around the snippet - 2, 3 or 4 times its size, capped -
# with the snippet's own frame outlined and the surround dimmed, for
# looking only. On or off and the factor are remembered.
_CONTEXT_KEY = "snippet_editor/context_on"
_CONTEXT_FACTOR_KEY = "snippet_editor/context_factor"
CONTEXT_FACTORS = (2, 3, 4)
DEFAULT_CONTEXT_FACTOR = 3
_CONTEXT_MAX_PX = 2048


def _mask_badge(entry: dict) -> str:
    n = len(entry.get("masks") or [])
    return f"  [{n} mask{'s' if n > 1 else ''}]" if n else ""


# The mask editor's worklist for the shared snippet strip: a snippet is done
# once it carries at least one mask.
MASK_WORKLIST = Worklist(
    needs="Needs masks", done="Masked",
    is_done=lambda entry: bool(entry.get("masks")),
    badge=_mask_badge,
    nothing_left="All of these snippets have a mask. Nothing left to do.",
    none_done="No snippet here has a mask yet.")

# Add Mask's and Delete's tooltips: their own (Delete has none), or why
# they cannot be used.
_ADD_TIP = "Add a mask with the name above and start painting it."
_READ_ONLY_TIP = "The image could not be read, so its masks are read-only."

# Where Allow Overlap is remembered. The key keeps the name it had when
# this was the Mask Editor window, so the choice carried over to 2.0.0.
_OVERLAP_KEY = "mask_editor/allow_overlap"
_POINT_KEY = "snippet_editor/label_point"
_TOLERANCE_KEY = "snippet_editor/wand_tolerance"


class MaskEditor(QWidget):
    """The Single view: paint named binary masks on the strip's snippets.

    A panel around the host's strip. Its mask panel (``mask_panel``) is
    not laid out here: it is the Masks section in the host's column.
    """

    # (label_id, [mask entries]) - the label's full replacement mask list.
    masks_changed = pyqtSignal(int, list)
    # The project's mask-name presets, after a typed name joined them.
    mask_names_changed = pyqtSignal(list)
    # A snippet was put on the canvas (or None) - after its frame is known,
    # so a host drawing on the canvas can place things in it.
    snippet_shown = pyqtSignal(object)
    # (label_id, pixel_x, pixel_y) in IMAGE pixels: the Move tool's click,
    # where on its own image the label belongs.
    label_moved = pyqtSignal(int, float, float)

    def __init__(self, strip: SnippetStrip, parent=None):
        super().__init__(parent)
        # The snippet's own frame within a context window, (x, y, w, h)
        # in the pixels shown; None with the snippet itself shown (2.9.16).
        self._context_frame: "tuple | None" = None
        # The snippet list, its filters and their counts (strip.py) - the
        # host's: it places them, and owns the save bar and Ctrl+S. This is
        # the paint canvas and the mask panel for the host's column.
        self.strip = strip
        self._mask_names: list = []              # the project's presets
        self._current: "dict | None" = None      # selected entry
        self._frame = (0, 0, MASK_SNIPPET_SIZE, MASK_SNIPPET_SIZE)
        # The as-stored entries, by name: committing a stroke merges the
        # edited window into these, so mask content lying OUTSIDE the
        # current window (painted earlier at a larger size) survives.
        self._stored_by_name: dict = {}
        self._layers: "dict[str, np.ndarray]" = {}
        self._order: list = []
        self._raw = None                          # (bands, h, w) source data
        # The snippet's display pixels as read, before brightness and
        # contrast. Kept so moving a slider is a redraw rather than a
        # re-read of the file.
        self._display_source = None
        # ... and after them: what is on the screen, which is what the
        # wand judges "looks like" by.
        self._shown = None
        # What the wand would do if let go now: (mask name, region,
        # take away?), or None.
        self._wand_pending = None
        # The wand's ground for the pixel pressed - ((x, y), how unlike
        # it every pixel is) - found once per press, not per tolerance
        # step of the drag.
        self._wand_difference = None
        # The raw window's sums (window_totals), once per snippet: the
        # readout after a stroke then costs the stroke's pixels only.
        self._raw_totals = None
        self._raw_nodata = None                   # its declared nodata
        # The snippet's image would not open (nothing is editable), and
        # its masks whose runs will not decode (kept as stored).
        self._unreadable = False
        self._undecodable: set = set()
        # Image (width, height) by path - one header read each, so every
        # stroke can serialize against the full image without touching disk.
        self._image_dims: "dict[str, tuple | None]" = {}
        self._setup_ui()
        self.strip.entry_picked.connect(self._show_entry)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        # Two rows. The first is the tools (the host puts their buttons
        # at its front) and what they work with: the brush's size, the
        # wand's tolerance. The second is the view: how much of the image
        # the snippet takes in, its brightness, its zoom.
        controls = self.tool_row = QHBoxLayout()
        self.size_spin = QSpinBox()
        self.size_spin.setRange(16, 2048)
        self.size_spin.setSingleStep(32)
        self.size_spin.setValue(MASK_SNIPPET_SIZE)
        self.size_spin.setSuffix(" px")
        # Any typed value is accepted; committing on Enter/focus-out (not
        # per keystroke) stops "3" and "30" reloading on the way to "300".
        self.size_spin.setKeyboardTracking(False)
        self.size_spin.setToolTip(
            "Snippet size in SOURCE pixels around the label. Masks are\n"
            "anchored to the imagery, so changing size only changes the\n"
            "window you paint in - existing masks stay where they are,\n"
            "including any part outside the current view.")
        self.size_spin.valueChanged.connect(self._on_size_changed)
        controls.addWidget(QLabel("Brush:"))
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 64)
        self.brush_spin.setValue(DEFAULT_BRUSH_PX)
        self.brush_spin.setSuffix(" px")
        self.brush_spin.setToolTip("Brush diameter in source pixels "
                                   "([ smaller, ] larger).")
        controls.addWidget(self.brush_spin)
        controls.addWidget(QLabel("Tolerance:"))
        self.tolerance_spin = QSpinBox()
        self.tolerance_spin.setRange(0, 255)
        self.tolerance_spin.setValue(self._remembered_tolerance())
        self.tolerance_spin.setToolTip(
            "The Wand's: how far a pixel may differ from the one clicked\n"
            "and still be taken - in display levels (0-255), on the\n"
            "snippet as it is shown, brightness and contrast included.\n"
            "Dragging the wand right or left changes it.")
        controls.addWidget(self.tolerance_spin)
        # Nothing on this row wants the spare width (the class picker is on
        # the window's toolbar); without this the number boxes take it.
        controls.addStretch(1)
        layout.addLayout(controls)

        # Display-only brightness and contrast: sonar and low-light aerial
        # snippets can be nearly flat on screen, and an edge you cannot see
        # is an edge you cannot paint.
        #
        # On a row of their own. Qt will not shrink a window below the
        # widest row's minimum, and hanging these off the toolbar took
        # that to 1404 px - off the edge of a 1366-wide laptop screen,
        # with no way to drag it back. A strip of height is affordable
        # where width is not. (The snippet size came down to this row
        # when the tool row gained the polygon and the wand, for the same
        # reason.)
        controls = self.view_row = QHBoxLayout()
        controls.addWidget(QLabel("Snippet:"))
        controls.addWidget(self.size_spin)
        # The context window: the snippet inside a larger window of the
        # image, as Model Review's Details shows a chip (2.9.16).
        self.context_button = QPushButton("Context (C)")
        self.context_button.setCheckable(True)
        self.context_button.setToolTip(
            "Show a larger window of the image around the snippet - the\n"
            "snippet's own frame outlined, the surround dimmed. For\n"
            "looking: the tools, the label point and the readout stay on\n"
            "the snippet. Single view only. (key C)\n"
            f"The window is at most {_CONTEXT_MAX_PX} px: a 1024 px snippet "
            "gets 2x, and above that there is no room, so this is off.")
        self.context_button.setChecked(self._remembered(_CONTEXT_KEY, False))
        controls.addWidget(self.context_button)
        self.context_combo = QComboBox()
        for factor in CONTEXT_FACTORS:
            self.context_combo.addItem(f"{factor}x", factor)
        self.context_combo.setCurrentIndex(max(0, self.context_combo.findData(
            self._remembered_context_factor())))
        self.context_combo.setToolTip(
            "How much of the image the context window takes in, as a\n"
            f"multiple of the snippet size (at most {_CONTEXT_MAX_PX} px "
            "in all).")
        controls.addWidget(self.context_combo)
        self.context_button.toggled.connect(self._on_context_changed)
        # The factor alone changes nothing while the context is off: it
        # used to reset a kept zoom and read the snippet again (2.9.17).
        self.context_combo.currentIndexChanged.connect(
            self._on_context_factor_changed)
        self._enable_context(self.size_spin.value())
        controls.addSpacing(16)
        controls.addWidget(QLabel("Bright:"))
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(0)
        self.brightness_slider.setFixedWidth(90)
        self.brightness_slider.setToolTip(
            "Brightens the VIEW only. Masks and the object/background\n"
            "statistics come from the raw imagery and do not change.")
        self.brightness_slider.valueChanged.connect(
            self._apply_display_to_canvas)
        controls.addWidget(self.brightness_slider)
        controls.addWidget(QLabel("Contrast:"))
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        self.contrast_slider.setValue(0)
        self.contrast_slider.setFixedWidth(90)
        self.contrast_slider.setToolTip(
            "Stretches the VIEW around mid-grey. Masks and the\n"
            "object/background statistics do not change.")
        self.contrast_slider.valueChanged.connect(
            self._apply_display_to_canvas)
        controls.addWidget(self.contrast_slider)
        self.reset_adjust_button = QPushButton("Reset")
        self.reset_adjust_button.setToolTip(
            "Back to the imagery as it is.")
        self.reset_adjust_button.clicked.connect(self.reset_display_adjust)
        controls.addWidget(self.reset_adjust_button)
        # The zoom, which stays as set from one snippet to the next, and
        # the way back to the whole snippet.
        controls.addSpacing(16)
        self.zoom_label = QLabel("")
        controls.addWidget(self.zoom_label)
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip(
            "A zoom you set with the wheel is kept from snippet to\n"
            "snippet. Fit goes back to the whole snippet, here and on\n"
            "the ones that follow.")
        controls.addWidget(self.fit_button)
        self.point_check = QCheckBox("Label point")
        self.point_check.setToolTip(
            "Mark where the label itself is on the snippet, whatever\n"
            "tool is in hand. Untick it to see the snippet bare - for\n"
            "rating a run of them, say. The Move label tool puts the\n"
            "point somewhere else, shown or not.")
        self.point_check.setChecked(self._remembered(_POINT_KEY, True))
        controls.addWidget(self.point_check)
        controls.addStretch(1)
        layout.addLayout(controls)

        # What the tool in hand does, then what every tool shares. Three
        # lines' room kept, so a longer hint does not shift the snippet.
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(3 * self.hint.fontMetrics().lineSpacing())
        self.hint.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        layout.addWidget(self.hint)
        self.set_tool_hint("Left-drag paints the active mask, right-drag "
                           "erases.")

        # The paint surface, scrollable so any zoom level fits on screen.
        self.canvas = MaskPaintCanvas()
        self.canvas.stroke_finished.connect(self._on_stroke_finished)
        self.brush_spin.valueChanged.connect(self.canvas.set_brush)
        self.canvas.zoom_changed.connect(self._show_zoom)
        self.canvas.label_point_picked.connect(self._on_label_point_picked)
        self.canvas.polygon_drawn.connect(self._on_polygon_drawn)
        self.canvas.wand_changed.connect(self._on_wand_changed)
        self.canvas.wand_finished.connect(self._on_wand_finished)
        self.canvas.tool_changed.connect(self._on_tool_changed)
        self.canvas.set_tolerance(self.tolerance_spin.value())
        self.tolerance_spin.valueChanged.connect(self.canvas.set_tolerance)
        self.canvas.tolerance_changed.connect(self.tolerance_spin.setValue)
        self.point_check.toggled.connect(self.canvas.set_point_shown)
        self.canvas.set_point_shown(self.point_check.isChecked())
        self.fit_button.clicked.connect(self.canvas.reset_zoom)
        self._show_zoom(self.canvas.zoom, False)
        self.canvas_scroll = QScrollArea()
        self.canvas_scroll.setWidget(self.canvas)
        self.canvas_scroll.setWidgetResizable(False)
        self.canvas_scroll.setAlignment(Qt.AlignCenter)
        self.canvas_scroll.setMinimumSize(360, 360)
        # A scroll bar worked by hand is the user placing the view.
        for bar in (self.canvas_scroll.horizontalScrollBar(),
                    self.canvas_scroll.verticalScrollBar()):
            bar.actionTriggered.connect(
                lambda _action: self.canvas.view_moved())
        layout.addWidget(self.canvas_scroll, 1)

        # Mask management + statistics: the host's Masks section.
        self.mask_panel = QWidget()
        self.mask_panel.setMinimumWidth(150)
        side = QVBoxLayout(self.mask_panel)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(QLabel("Masks on this snippet:"))
        self.mask_list = QListWidget()
        self.mask_list.currentItemChanged.connect(self._on_mask_picked)
        self.mask_list.installEventFilter(self)
        side.addWidget(self.mask_list)

        # The ACTIVE mask name, the way the main window holds an active
        # class: set once, then worked down the strip. The list never
        # shrinks as masks are added - an earlier cut offered only names
        # the snippet lacked, so the presets appeared to be used up.
        # Editable, so a name that is not in the list yet is typed here
        # rather than in a prompt, and joins the presets on use.
        side.addWidget(QLabel("Mask name to add:"))
        self.mask_name_combo = QComboBox()
        self.mask_name_combo.setEditable(True)
        self.mask_name_combo.setInsertPolicy(QComboBox.NoInsert)
        self.mask_name_combo.setToolTip(
            "The name Add Mask gives the next mask. Type a new one, or\n"
            "pick a name already used in this project; choosing a name\n"
            "this snippet already has selects that mask to paint.")
        self.mask_name_combo.currentIndexChanged.connect(
            self._on_active_mask_name_picked)
        # A name picked from the list is a choice made, not text being
        # typed: the keys go back to the window (Space steps again).
        self.mask_name_combo.activated.connect(
            lambda _index: self.mask_name_combo.clearFocus())
        side.addWidget(self.mask_name_combo)
        # Why Add Mask did nothing, when it did nothing - under the name it
        # is about, not in a box that stops the run of snippets. It goes as
        # soon as the name is touched.
        self.name_note = QLabel("")
        self.name_note.setWordWrap(True)
        self.name_note.setStyleSheet("color: #b26a00;")
        self.name_note.hide()
        self.mask_name_combo.editTextChanged.connect(
            lambda _text: self._set_name_note(""))
        side.addWidget(self.name_note)

        buttons = QHBoxLayout()
        self.add_button = QPushButton("Add Mask")
        self.add_button.setToolTip(_ADD_TIP)
        self.add_button.clicked.connect(self._on_add_mask)
        buttons.addWidget(self.add_button)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._on_delete_mask)
        buttons.addWidget(self.delete_button)
        side.addLayout(buttons)
        self.fill_button = QPushButton("Fill Enclosed")
        self.fill_button.setToolTip(
            "Draw a closed outline with a thin brush, then fill its\n"
            "inside in one click. Refused when the outline has a gap\n"
            "(nothing is actually enclosed).")
        self.fill_button.clicked.connect(self._on_fill_enclosed)
        tools = QHBoxLayout()
        tools.addWidget(self.fill_button)

        # Whether masks may share pixels. Off by default, by request:
        # a hull and its shadow are exclusive regions, and with it off
        # the other masks are walls - a stroke stops at them, and Fill
        # Enclosed treats them as edges, so a shadow drawn up to the
        # hull is closed by the hull. Remembered per user, not stored in
        # the project: it is a way of working, not data.
        self.overlap_button = QPushButton("Allow Overlap")
        self.overlap_button.setCheckable(True)
        self.overlap_button.setChecked(self._remembered(_OVERLAP_KEY, False))
        self.overlap_button.setToolTip(
            "On: masks may be painted over each other.\n"
            "Off: a stroke stops at other masks' pixels, and Fill\n"
            "Enclosed treats them as edges - draw the shadow up to the\n"
            "hull and the hull closes it.")
        self.overlap_button.toggled.connect(self.canvas.set_allow_overlap)
        self.canvas.set_allow_overlap(self.overlap_button.isChecked())
        tools.addWidget(self.overlap_button)
        side.addLayout(tools)

        # Tidying a mask a tool left nearly right - the wand, mostly: a
        # pixel proud or shy of the edge all round, specks left lying
        # about it. (Holes are Fill Enclosed's, above.)
        tidy = QHBoxLayout()
        self.grow_button = QPushButton("Grow")
        self.grow_button.setToolTip(
            "Make the active mask one pixel wider all round. It stops at\n"
            "other masks unless Allow Overlap is on.")
        self.grow_button.clicked.connect(self._on_grow)
        tidy.addWidget(self.grow_button)
        self.shrink_button = QPushButton("Shrink")
        self.shrink_button.setToolTip(
            "Make the active mask one pixel narrower all round.")
        self.shrink_button.clicked.connect(self._on_shrink)
        tidy.addWidget(self.shrink_button)
        side.addLayout(tidy)
        self.specks_button = QPushButton("Remove Specks")
        self.specks_button.setToolTip(
            "Remove the separate pieces of the active mask that are\n"
            "smaller than the brush - specks a wand click or a stroke left\n"
            "behind. The brush size says how small; the largest piece\n"
            "always stays.")
        self.specks_button.clicked.connect(self._on_remove_specks)
        side.addWidget(self.specks_button)
        # What Remove Specks found - said here, not in a box to dismiss.
        self.tidy_note = QLabel("")
        self.tidy_note.setWordWrap(True)
        self.tidy_note.setStyleSheet("color: palette(mid);")
        self.tidy_note.hide()
        side.addWidget(self.tidy_note)
        side.addWidget(QLabel("Object vs background (raw values):"))
        self.stats_label = QLabel("-")
        self.stats_label.setWordWrap(True)
        side.addWidget(self.stats_label)
        side.addStretch(1)

    @staticmethod
    def _remembered_tolerance() -> int:
        try:
            value = int(settings().value(_TOLERANCE_KEY, DEFAULT_TOLERANCE))
        except (TypeError, ValueError):
            return DEFAULT_TOLERANCE
        return max(0, min(255, value))

    @staticmethod
    def _remembered_context_factor() -> int:
        try:
            value = int(settings().value(_CONTEXT_FACTOR_KEY,
                                         DEFAULT_CONTEXT_FACTOR))
        except (TypeError, ValueError):
            return DEFAULT_CONTEXT_FACTOR
        return value if value in CONTEXT_FACTORS else DEFAULT_CONTEXT_FACTOR

    def context_on(self) -> bool:
        """Is a context window asked for, with room for one?"""
        return (self.context_button.isChecked()
                and self.context_button.isEnabled())

    def _enable_context(self, size: int):
        """Room for a context, or not: the window is capped, so a snippet
        above half the cap can show no larger window - the button is off
        rather than lit with nothing framed (2.9.17). Its tick is kept
        for a size that has room again."""
        room = size * 2 <= _CONTEXT_MAX_PX
        self.context_button.setEnabled(room)
        self.context_combo.setEnabled(room)

    def context_factor(self) -> int:
        """How many times the snippet's size the window shown is: 1
        with the context off."""
        if not self.context_on():
            return 1
        factor = self.context_combo.currentData()
        return int(factor) if factor in CONTEXT_FACTORS else \
            DEFAULT_CONTEXT_FACTOR

    def toggle_context(self):
        """The C key."""
        self.context_button.setChecked(not self.context_on())

    def _on_context_changed(self, *_args):
        # Another window to look at, like another snippet size: it
        # starts fitted, whatever zoom the last one was given.
        self.canvas.reset_zoom()
        self._show_entry(self._current)

    def _on_context_factor_changed(self, _index):
        if self.context_on():
            self._on_context_changed()

    @staticmethod
    def _remembered(key: str, default: bool) -> bool:
        """Last session's choice for ``key``; ``default`` when never set."""
        value = settings().value(key)
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        # QSettings hands back a string on some backends.
        return str(value).strip().lower() in ("true", "1")

    def allow_overlap(self) -> bool:
        return self.overlap_button.isChecked()

    def step_brush(self, direction: int):
        """Make the brush a step larger (+1) or smaller (-1): about a
        fifth of its size, and never less than a pixel, so the step is
        fine on a small brush and worth pressing on a large one."""
        size = self.brush_spin.value()
        step = max(1, round(size * 0.2))
        self.brush_spin.setValue(size + step * (1 if direction > 0 else -1))

    def set_tool_hint(self, text: str):
        """Say what the tool in hand does, above the snippet."""
        self.hint.setText(
            text.replace("\n", " ")
            + "  Wheel zooms to the cursor (kept for the next snippet), "
              "Shift+drag pans; Space / Ctrl+Space step.")

    def save_settings(self):
        """Remember Allow Overlap for next time. A panel gets no close
        event of its own, so the window holding it calls this."""
        try:
            settings().setValue(_OVERLAP_KEY, self.allow_overlap())
            settings().setValue(_POINT_KEY, self.point_check.isChecked())
            settings().setValue(_TOLERANCE_KEY, self.tolerance_spin.value())
            settings().setValue(_CONTEXT_KEY, self.context_button.isChecked())
            settings().setValue(_CONTEXT_FACTOR_KEY,
                                int(self.context_combo.currentData()
                                    or DEFAULT_CONTEXT_FACTOR))
        except Exception as exc:                  # noqa: BLE001
            debug(f"mask editor settings not saved: "
                  f"{type(exc).__name__}: {exc}")

    # -- data in ------------------------------------------------------------

    def set_labels(self, entries: list):
        """Same entry dicts as the other snippet views (masks included)."""
        self.strip.set_labels(entries)

    # -- snippet cycling ----------------------------------------------------

    def keyPressEvent(self, event):
        # Space / Ctrl+Space step through the strip - the same convention
        # as the canvas's cycle modes, so the habit transfers.
        if event.key() == Qt.Key_Space:
            self.strip.cycle(
                -1 if event.modifiers() & Qt.ControlModifier else 1)
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj, event):
        """Steal Space from the mask list so stepping works from there
        too (a list widget would take it as a click)."""
        if (event.type() == QEvent.KeyPress
                and event.key() == Qt.Key_Space):
            self.strip.cycle(
                -1 if event.modifiers() & Qt.ControlModifier else 1)
            return True
        return super().eventFilter(obj, event)

    # -- showing a snippet ------------------------------------------------

    def _show_entry(self, entry: "dict | None"):
        # A stroke still in progress (Space pressed mid-drag) ends here:
        # what it has painted is kept, on the snippet it was painted on.
        if self.canvas.painting() and self._current is not None:
            self.canvas.abandon_stroke()
            self._emit_masks()
        self._current = entry
        self._layers = {}
        self._order = []
        self._raw = None
        self._raw_nodata = None
        self._stored_by_name = {}
        self._unreadable = False
        self._undecodable = set()
        size = self.size_spin.value()
        # The window read and shown: the snippet, or the context window
        # around it (2.9.16) - a larger crop, every coordinate below in
        # it, with the snippet's own frame marked on the canvas.
        factor = self.context_factor()
        shown = min(size * factor, _CONTEXT_MAX_PX) if factor > 1 else size
        self._context_frame = None
        self._display_source = None
        self._shown = None
        self._wand_pending = None
        self._wand_difference = None
        self._raw_totals = None
        self._set_tidy_note("")
        if entry is None:
            self.canvas.set_snippet(None, size, size, None)
            self.canvas.set_layers({}, [], None)
            self._refresh_mask_list()
            self._refresh_stats()
            self.snippet_shown.emit(None)
            return
        raw = read_label_window_raw(entry["image_path"], entry["pixel_x"],
                                    entry["pixel_y"], shown)
        if raw is not None:
            self._raw, self._frame, self._raw_nodata = raw
        else:
            # The file would not open. Anchoring the window at (0, 0) - the
            # old fallback - showed the masks in the wrong place and, worse,
            # committed edits into the image's top-left corner. Take the
            # frame from the dimensions the project already recorded, and
            # in either case let nothing be edited: a user looking at a
            # grey canvas and an empty-looking mask has no way to tell a
            # missing image from an empty one, and Delete is one click away.
            self._unreadable = True
            dims = self._dims_for(entry)
            if dims:
                self._frame = snippet_frame(entry["pixel_x"],
                                            entry["pixel_y"], shown,
                                            dims[0], dims[1])
            else:
                self._frame = (0, 0, shown, shown)
        x0, y0, w, h = self._frame
        # Stored masks re-anchor into the current crop (paint-time snippet
        # size may differ from today's).
        for stored in entry.get("masks") or []:
            name = stored["name"]
            try:
                self._layers[name] = entry_in_window(stored, x0, y0, w, h)
            except (ValueError, KeyError, TypeError) as exc:
                # A mask whose run-length encoding will not decode: the
                # project deliberately keeps it rather than dropping it on
                # load, so the editor must too. Raising here left the
                # editor half-populated - showing the PREVIOUS snippet -
                # and the next stroke committed a mask list missing this
                # entry and everything after it, deleting them for good.
                debug(f"mask {name!r} will not decode: "
                      f"{type(exc).__name__}: {exc}")
                self._undecodable.add(name)
                self._stored_by_name[name] = stored
                self._order.append(name)
                continue
            self._order.append(name)
            self._stored_by_name[name] = stored
        self._display_source = read_label_snippet(
            entry["image_path"], entry["pixel_x"], entry["pixel_y"], shown)
        self._shown = self._adjusted_display()
        self.canvas.set_snippet(self._shown, w, h,
                                (entry["pixel_x"] - x0,
                                 entry["pixel_y"] - y0))
        if shown != size:
            self._context_frame = self._snippet_frame_in_crop(entry, size)
        self.canvas.set_frame(self._context_frame)
        if self._context_frame is not None and not self.canvas.zoom_kept():
            # Fitted at zoom 1, a window larger than the view opened on
            # its top-left corner with the snippet off the screen: the
            # frame goes to the middle of the view (2.9.17). A kept zoom
            # holds the label's point where the last one's was instead.
            fx, fy, fw, fh = self._context_frame
            self.canvas.centre_on(fx + fw / 2.0, fy + fh / 2.0)
        # In hand: the mask the picker names, when this snippet carries
        # it - the name chosen on the last snippet is the one meant for
        # this one - else its first.
        wanted = self.active_mask_name()
        active = (wanted if wanted in self._layers
                  else self._order[0] if self._order else None)
        self.canvas.set_layers(self._layers, self._order, active)
        self._set_editable(not self._unreadable)
        self._refresh_mask_list(select=active)
        self._refresh_stats()
        self.snippet_shown.emit(entry)

    def _snippet_frame_in_crop(self, entry: dict, size: int) -> "tuple | None":
        """The snippet's own frame - the export's crop at ``size`` -
        placed in the window shown, (x, y, w, h); None when the image's
        size is unknown, and the whole window is the snippet then."""
        dims = self._dims_for(entry)
        if not dims:
            return None
        ex0, ey0, ew, eh = snippet_frame(entry["pixel_x"], entry["pixel_y"],
                                         size, dims[0], dims[1])
        x0, y0, w, h = self._frame
        # Inside the window shown: the record's size places the frame
        # and the file's gives the window, and a cropped copy whose
        # check was declined put the frame past the window (2.9.17).
        ew, eh = min(ew, w), min(eh, h)
        return (max(0, min(ex0 - x0, w - ew)), max(0, min(ey0 - y0, h - eh)),
                ew, eh)

    def _clip_to_frame(self, region: np.ndarray) -> np.ndarray:
        """What a tool would take, kept to the snippet's own frame when a
        context window is shown: the surround is for looking."""
        frame = self._context_frame
        if frame is None:
            return region
        fx, fy, fw, fh = frame
        kept = np.zeros_like(region)
        kept[fy:fy + fh, fx:fx + fw] = region[fy:fy + fh, fx:fx + fw]
        return kept

    def _frame_window(self) -> tuple:
        """The snippet's own frame as (rows, cols) slices of the window
        shown - the whole window with no context. The wand and the
        tidy tools work on this sub-window and nothing else: judged on
        the whole window and cut to the frame after, the wand flooded
        out through the surround and back in, Remove Specks kept a
        blob in the surround as the largest piece, Fill Enclosed found
        a hole out there, and Grow reached in from it (2.9.17)."""
        frame = self._context_frame
        if frame is None:
            return slice(None), slice(None)
        fx, fy, fw, fh = frame
        return slice(fy, fy + fh), slice(fx, fx + fw)

    def _tidied_in_frame(self, name: str, op) -> np.ndarray:
        """``op(part, walls)`` run on the frame's sub-window of the mask
        ``name`` (and of its walls, or None), the result put back in a
        copy of the whole layer."""
        layer = self._layers[name]
        rows, cols = self._frame_window()
        walls = self._walls(name)
        part = op(layer[rows, cols], None if walls is None
                  else walls[rows, cols])
        tidied = layer.copy()
        tidied[rows, cols] = part
        return tidied

    def _adjusted_display(self) -> "np.ndarray | None":
        """The current snippet's pixels with the view settings applied."""
        if self._display_source is None:
            return None
        return apply_display_adjust(self._display_source,
                                    self.brightness_slider.value(),
                                    self.contrast_slider.value())

    def _apply_display_to_canvas(self):
        """Redraw at the current brightness/contrast, without re-reading."""
        adjusted = self._adjusted_display()
        if adjusted is None:
            return
        self._shown = adjusted
        self._wand_difference = None
        self.canvas.set_pixels(adjusted)

    def reset_display_adjust(self):
        """Back to the imagery as it is."""
        for slider in (self.brightness_slider, self.contrast_slider):
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        self._apply_display_to_canvas()

    def canvas_display_pixels(self) -> "np.ndarray | None":
        """What the canvas is currently showing (for tests)."""
        return self._adjusted_display()

    def _set_editable(self, editable: bool):
        """Paint, Add, Delete and Fill all follow the snippet's readability."""
        self.canvas.set_read_only(not editable)
        for button in (self.add_button, self.delete_button, self.fill_button,
                       self.grow_button, self.shrink_button,
                       self.specks_button):
            button.setEnabled(editable)
        # Readable again, the buttons' own tooltips come back: they were
        # cleared, and Add Mask's was lost after the first readable
        # snippet (3.0.0).
        self.add_button.setToolTip(_ADD_TIP if editable else _READ_ONLY_TIP)
        self.delete_button.setToolTip("" if editable else _READ_ONLY_TIP)

    def _on_label_point_picked(self, x: float, y: float):
        """The Move tool clicked the snippet: say where on the IMAGE."""
        if self._current is None:
            return
        x0, y0, _w, _h = self._frame
        self.label_moved.emit(self._current["label_id"], x0 + x, y0 + y)

    def _show_zoom(self, scale: float, kept: bool):
        """The zoom beside Fit, which is live while a zoom is being kept."""
        self.zoom_label.setText(f"Zoom: {scale:.3g}x")
        self.fit_button.setEnabled(kept)

    def _on_size_changed(self):
        # Strokes commit as they happen, so the entry dicts already hold the
        # latest masks; re-showing re-anchors them into the new window. A
        # window of another size is another thing to look at: it starts
        # fitted, whatever zoom the last one was given.
        self._enable_context(self.size_spin.value())
        self.canvas.reset_zoom()
        self._show_entry(self._current)

    # -- mask management ----------------------------------------------------

    def _active_name(self) -> "str | None":
        item = self.mask_list.currentItem()
        return item.text() if item is not None else None

    def _refresh_mask_list(self, select: "str | None" = None):
        self.mask_list.blockSignals(True)
        self.mask_list.clear()
        for i, name in enumerate(self._order):
            # The row text stays the mask name - every lookup here is by
            # item.text() - so an unreadable mask is marked by style.
            item = QListWidgetItem(name)
            if name in getattr(self, "_undecodable", ()):
                font = item.font()
                font.setItalic(True)
                item.setFont(font)
                item.setForeground(QColor(150, 150, 150))
                item.setToolTip("This mask's encoding could not be read. It "
                                "is kept exactly as stored and cannot be "
                                "edited.")
            color = MASK_COLORS[i % len(MASK_COLORS)]
            pix = QPixmap(12, 12)
            pix.fill(color)
            item.setIcon(QIcon(pix))
            self.mask_list.addItem(item)
            if name == select:
                self.mask_list.setCurrentItem(item)
        if select is None and self.mask_list.count():
            self.mask_list.setCurrentRow(0)
        self.mask_list.blockSignals(False)
        self.canvas.set_active(self._active_name())

    def _on_mask_picked(self, item, _previous=None):
        self.canvas.set_active(item.text() if item is not None else None)
        self._refresh_stats()

    # -- mask-name presets --------------------------------------------------

    def set_mask_names(self, names: list):
        """The project's preset mask names, for the active-name picker."""
        self._mask_names = [str(n) for n in names]
        self._reload_mask_name_combo()

    def mask_names(self) -> list:
        """Every preset held, whatever this snippet already carries."""
        return list(self._mask_names)

    def active_mask_name(self) -> str:
        """The name Add Mask will use: picked, or typed into the combo."""
        return self.mask_name_combo.currentText().strip()

    def set_active_mask_name(self, name: str):
        """Make ``name`` the one Add Mask uses (and paint it if present)."""
        self.mask_name_combo.setCurrentText(name)
        self._on_active_mask_name_picked()

    def _reload_mask_name_combo(self):
        """Refill the picker, keeping whatever name was active.

        Every preset stays listed however many masks are painted: the
        list is what this project calls things, not a tray of names to
        be used up.
        """
        keep = self.mask_name_combo.currentText()
        self.mask_name_combo.blockSignals(True)
        self.mask_name_combo.clear()
        self.mask_name_combo.addItems(self._mask_names)
        self.mask_name_combo.setCurrentText(keep or (self._mask_names[0]
                                                     if self._mask_names
                                                     else ""))
        self.mask_name_combo.blockSignals(False)

    def _on_active_mask_name_picked(self, *_args):
        """Picking a name the snippet already carries selects that mask.

        Choosing "hull" when there is a hull means paint the hull - the
        same move as switching the active class and carrying on.
        """
        name = self.active_mask_name()
        if name and name in self._layers and name != self._active_name():
            self.canvas.set_active(name)
            self._refresh_mask_list(select=name)
            self._refresh_stats()

    def _remember_mask_name(self, name: str):
        """Keep a typed name, so the next snippet can be given it.

        The name used on this snippet is nearly always the name wanted on
        the next one; making the user retype it is what produced the
        near-miss names in the first place.
        """
        name = name.strip()
        if not name or name in self._mask_names:
            return
        self._mask_names.append(name)
        self._reload_mask_name_combo()
        self.mask_names_changed.emit(list(self._mask_names))

    def _on_add_mask(self):
        """Add a mask with the active name and hand the brush to it.

        No prompt. The name is already chosen - in the picker above the
        button - so this is one click between deciding to mask something
        and painting it, on every snippet in the strip.
        """
        if self._current is None:
            return
        name = self.active_mask_name()
        if not name:
            self._set_name_note("Type or pick a mask name first.")
            return
        self._set_name_note("")
        if name in self._layers or name in self._undecodable:
            # Already here: select it rather than refusing. The button
            # means "paint this mask", and an error box in the middle of
            # a run of snippets is worse than doing the obvious thing.
            # A mask whose runs will not decode is here too, and is put
            # in hand the same way (it cannot be painted): it used to be
            # added a second time, stored twice, and the next Delete
            # raised KeyError (3.0.0).
            self.canvas.set_active(name)
            self._refresh_mask_list(select=name)
            self._refresh_stats()
            return
        _x0, _y0, w, h = self._frame
        self._layers[name] = np.zeros((h, w), dtype=bool)
        self._order.append(name)
        self._remember_mask_name(name)
        self.canvas.set_layers(self._layers, self._order, name)
        self._refresh_mask_list(select=name)
        self._emit_masks()
        # The readout is the new mask's now, not the last one's (3.0.0).
        self._refresh_stats()

    def _set_name_note(self, text: str):
        self.name_note.setText(text)
        self.name_note.setVisible(bool(text))

    def _on_delete_mask(self):
        name = self._active_name()
        if name is None or self._current is None:
            return
        self._layers.pop(name, None)
        self._stored_by_name.pop(name, None)
        self._undecodable.discard(name)
        if name in self._order:
            self._order.remove(name)
        nxt = self._order[0] if self._order else None
        self.canvas.set_layers(self._layers, self._order, nxt)
        self._refresh_mask_list(select=nxt)
        self._emit_masks()
        self._refresh_stats()

    # -- persistence + stats ------------------------------------------------

    def _walls(self, name: str) -> "np.ndarray | None":
        """The pixels ``name`` may not take: every other mask's, unless
        Allow Overlap is on. None when there is nothing in the way."""
        if self.allow_overlap():
            return None
        others = [layer for other, layer in self._layers.items()
                  if other != name and layer is not None]
        if not others:
            return None
        walls = np.zeros_like(self._layers[name])
        for layer in others:
            walls |= layer
        return walls

    def _on_polygon_drawn(self, points: list, erase: bool):
        """The Polygon tool closed a shape: fill it into the active mask,
        or cut it out. Like a stroke - one commit, one undo step - and
        like a stroke it stops at the other masks, and may only remove
        from this one."""
        name = self._active_name()
        if (name is None or name not in self._layers
                or getattr(self, "_unreadable", False)):
            return
        layer = self._layers[name]
        shape = self._clip_to_frame(
            polygon_mask(points, layer.shape[1], layer.shape[0]))
        if erase:
            layer &= ~shape
        else:
            walls = self._walls(name)
            if walls is not None:
                shape &= ~walls
            layer |= shape
        self.canvas.invalidate_layer(name)
        self._emit_masks()
        self._refresh_stats()

    def _on_wand_changed(self, x: int, y: int, tolerance: int, erase: bool):
        """The wand is down on a pixel: find the patch that looks like it
        and show it, to be taken (or taken away) when the button is let
        go. Judged on the snippet as it is on the screen, so what is
        taken is what looked alike - and raising the contrast is a way of
        telling apart what the wand otherwise would not."""
        self._wand_pending = None
        name = self._active_name()
        if (name is None or name not in self._layers
                or self._shown is None
                or self._shown.shape[:2] != self._layers[name].shape):
            self.canvas.set_preview(None)
            return
        layer = self._layers[name]
        # On the snippet's own frame, whole window or not.
        rows, cols = self._frame_window()
        xs, ys = x - (cols.start or 0), y - (rows.start or 0)
        shown = np.ascontiguousarray(self._shown[rows, cols])
        if not (0 <= xs < shown.shape[1] and 0 <= ys < shown.shape[0]):
            self.canvas.set_preview(None)       # the surround: nothing
            return
        # A drag changes the tolerance, not the pixel: how unlike it the
        # rest of the snippet is was settled at the press.
        if (self._wand_difference is None
                or self._wand_difference[0] != (x, y)):
            self._wand_difference = ((x, y),
                                     pixel_difference(shown, xs, ys))
        difference = self._wand_difference[1]
        walls = self._walls(name)
        if erase:
            # Only ever from this mask - and what is not in it is not
            # shown as about to go.
            part = similar_region(shown, xs, ys, tolerance,
                                  difference=difference) & layer[rows, cols]
        else:
            part = similar_region(shown, xs, ys, tolerance,
                                  barrier=None if walls is None
                                  else walls[rows, cols],
                                  difference=difference)
        region = np.zeros_like(layer)
        region[rows, cols] = part
        self._wand_pending = (name, region, erase)
        self.canvas.set_preview(region, erase)

    def _on_tool_changed(self, _tool: str):
        """Another tool (or the same again): a wand press under way is
        given up, and what it would have done with it. Kept until the
        next press, it did nothing - the canvas had dropped the press -
        but held a region the size of the window (3.0.0)."""
        self._wand_pending = None

    def _on_wand_finished(self):
        """The wand was let go: what was shown is done. Like a stroke -
        one commit, one undo step."""
        pending, self._wand_pending = self._wand_pending, None
        self.canvas.set_preview(None)
        if pending is None:
            return
        name, region, erase = pending
        layer = self._layers.get(name)
        if layer is None or layer.shape != region.shape:
            return
        changed = (layer & region) if erase else (region & ~layer)
        if not changed.any():
            return                      # nothing to commit, nothing to undo
        if erase:
            layer &= ~region
        else:
            layer |= region
        self.canvas.invalidate_layer(name)
        self._emit_masks()
        self._refresh_stats()

    # -- tidying ------------------------------------------------------------

    def _set_tidy_note(self, text: str):
        self.tidy_note.setText(text)
        self.tidy_note.setVisible(bool(text))

    def _tidied(self, name: str, tidied: np.ndarray) -> bool:
        """Make ``name``'s layer ``tidied`` and commit it - one undo step,
        or none at all when nothing changed."""
        layer = self._layers[name]
        if np.array_equal(tidied, layer):
            return False
        layer[:] = tidied
        self.canvas.invalidate_layer(name)
        self._emit_masks()
        self._refresh_stats()
        return True

    def _tidy_target(self) -> "str | None":
        """The mask in hand, if it can be edited."""
        name = self._active_name()
        if (name is None or name not in self._layers
                or getattr(self, "_unreadable", False)):
            return None
        self._set_tidy_note("")
        return name

    def _on_grow(self):
        name = self._tidy_target()
        if name is not None:
            self._tidied(name, self._tidied_in_frame(
                name, lambda part, walls: grow(part, barrier=walls)))

    def _on_shrink(self):
        name = self._tidy_target()
        if name is not None:
            self._tidied(name, self._tidied_in_frame(
                name, lambda part, _walls: shrink(part)))

    def speck_limit(self) -> int:
        """How small a speck is: fewer pixels than one stamp of the
        brush, at the size it is set to."""
        return int(MaskPaintCanvas._footprint_cells(
            self.brush_spin.value()).sum())

    def _on_remove_specks(self):
        name = self._tidy_target()
        if name is None:
            return
        limit = self.speck_limit()
        counts = []

        def specks(part, _walls):
            cleaned, removed = remove_specks(part, limit)
            counts.append(removed)
            return cleaned

        self._tidied(name, self._tidied_in_frame(name, specks))
        removed = counts[0]
        self._set_tidy_note(
            f"Removed {removed} speck{'s' if removed != 1 else ''} - "
            f"pieces smaller than the brush ({limit} px)." if removed else
            f"No specks: no separate piece of '{name}' is smaller than "
            f"the brush ({limit} px).")

    def _on_fill_enclosed(self):
        """Fill the active mask's enclosed interior (a drawn hull)."""
        name = self._active_name()
        if name is None or name not in self._layers:
            return
        # The other masks are walls: the shadow drawn up to the hull is
        # closed by the hull's edge, and the fill stops there.
        counts = []

        def fill(part, walls):
            filled, added = fill_enclosed(part, barrier=walls)
            counts.append(added)
            return filled

        filled = self._tidied_in_frame(name, fill)
        if counts[0] == 0:
            QMessageBox.information(
                self, "Nothing enclosed",
                f"'{name}' does not fully enclose any area - the outline "
                "probably has a gap. Close the hull and try again.")
            return
        self._layers[name][:] = filled
        self.canvas.invalidate_layer(name)
        self._emit_masks()
        self._refresh_stats()

    def _on_stroke_finished(self):
        self._emit_masks()
        self._refresh_stats()

    def _dims_for(self, entry: dict) -> "tuple | None":
        """The image's (width, height): from the project when it knows them,
        else header-read once and cached. None only when the file itself is
        unreadable - the caller then falls back to windowed anchoring.
        """
        size = entry.get("image_size")
        if size:
            return size
        path = entry["image_path"]
        if path not in self._image_dims:
            try:
                import rasterio
                with rasterio.open(path) as src:
                    self._image_dims[path] = (src.width, src.height)
            except Exception:
                self._image_dims[path] = None
        return self._image_dims[path]

    def _emit_masks(self):
        if self._current is None:
            return
        x0, y0, _w, _h = self._frame
        image_size = self._dims_for(self._current)
        undecodable = getattr(self, "_undecodable", ())
        entries = [self._stored_by_name[name] if name in undecodable
                   else merged_entry(name, x0, y0, self._layers[name],
                                     self._stored_by_name.get(name),
                                     image_size=image_size)
                   for name in self._order]
        self._stored_by_name = {e["name"]: e for e in entries}
        self._current["masks"] = entries
        self.strip.refresh_current()
        self.masks_changed.emit(self._current["label_id"], entries)

    def _refresh_stats(self):
        if getattr(self, "_unreadable", False):
            self.stats_label.setText(
                "Image unreadable - masks shown read-only.\n"
                f"{self._current['image_path'] if self._current else ''}")
            return
        name = self._active_name()
        if (name is None or self._raw is None
                or name not in self._layers):
            self.stats_label.setText("-")
            return
        layer = self._layers[name]
        raw = self._raw
        if self._context_frame is not None:
            # The readout is the snippet's: object against the background
            # of its own frame, not of the window around it.
            fx, fy, fw, fh = self._context_frame
            raw = raw[:, fy:fy + fh, fx:fx + fw]
            layer = layer[fy:fy + fh, fx:fx + fw]
        if self._raw_totals is None and layer.any():
            self._raw_totals = window_totals(raw, nodata=self._raw_nodata)
        stats = mask_statistics(raw, layer, nodata=self._raw_nodata,
                                totals=self._raw_totals)
        if stats is None:
            self.stats_label.setText(
                "Paint some pixels to compare the object's raw values "
                "with the background.")
            return
        lines = [f"'{name}': {stats['pixels_object']} px object, "
                 f"{stats['pixels_background']} px background"]
        for band, (om, os_, bm, bs) in enumerate(zip(
                stats["object_mean"], stats["object_std"],
                stats["background_mean"], stats["background_std"]), 1):
            lines.append(f"B{band}: obj {om:.1f}\N{PLUS-MINUS SIGN}{os_:.1f}"
                         f"  bg {bm:.1f}\N{PLUS-MINUS SIGN}{bs:.1f}")
        self.stats_label.setText("\n".join(lines))


class MaskSection(Section):
    """The Snippet Editor's Masks section (see section.py).

    Its panel is the mask editor's own - list, name, add, delete, fill,
    overlap, statistics - and it owns the tools that make masks: the brush,
    the polygon and the wand. Switched off, the canvas shows no layers and
    takes no strokes. In the Grid view it waits: masks are painted on the
    snippet in hand, which the grid does not show.
    """

    key = "masks"
    title = "Masks"
    tool = (TOOL_PAINT, "Paint masks",
            "Left-drag paints the active mask, right-drag erases; [ and ] "
            "make the brush smaller and larger.\nHold H to look under the "
            "masks.", Qt.Key_P)
    tools = [
        tool,
        (TOOL_POLYGON, "Polygon",
         "Click round the object, then double-click or press Enter to fill "
         "the shape into the active mask.\nBegin with a right-click to cut "
         "the shape out instead. Right-click or Backspace takes back the "
         "last corner; Escape gives the shape up.", Qt.Key_G),
        (TOOL_WAND, "Wand",
         "Click the object: the connected pixels that look like the one "
         "clicked join the active mask; a right-click takes them out of "
         "it.\nKeep the button down and drag right or left to take in "
         "more or less (Tolerance), then let go.", Qt.Key_D),
    ]

    def __init__(self, editor: MaskEditor, parent=None):
        super().__init__(MASK_WORKLIST, editor.mask_panel, parent)
        self._editor = editor
        editor.masks_changed.connect(
            lambda label_id, _masks: self.entry_changed.emit(label_id))

    def set_shown(self, shown):
        super().set_shown(shown)
        self._editor.canvas.set_layers_shown(shown)

    def view_changed(self, single):
        self.panel.setEnabled(single)
        return ("" if single else "Masks are painted in the Single view - "
                                  "double-click a snippet to open it there.")

    def key_pressed(self, key):
        # Enter, Backspace and Escape, while a polygon is being clicked
        # out - and only then.
        if self._editor.canvas.polygon_key(key):
            return True
        if key in (Qt.Key_BracketLeft, Qt.Key_BracketRight):
            self._editor.step_brush(1 if key == Qt.Key_BracketRight else -1)
            return True
        if key == Qt.Key_H:
            # Held: the masks are not drawn until it is let go.
            self._editor.canvas.set_peek(True)
            return True
        return False

    def key_released(self, key):
        if key == Qt.Key_H:
            self._editor.canvas.set_peek(False)
