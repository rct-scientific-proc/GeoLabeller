"""The keyboard-shortcut reference (F1), laid out to fit on the screen.

The reference has grown a section per feature, and as a single stacked column
it ran taller than a laptop screen - with the last few sections simply
unreachable, since a QMessageBox neither scrolls nor resizes.

Here the sections are data rather than one HTML blob, so they can be dealt
into as many columns as the screen is wide enough for, balanced by height. The
result is wide and short instead of narrow and tall, and it sits in a scroll
area besides, so it stays usable on a small screen or at a large font size.
"""
from html import escape

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QScrollArea, QVBoxLayout, QWidget,
)

# With Shift held, the number row reports the SHIFTED symbol as the key
# on most layouts (Shift+1 arrives as Key_Exclam on US keyboards), so
# both spellings map to their digit. Layout-specific beyond US symbols
# is not attempted; the dropdowns always work. Shared by the main window
# (description presets) and Model Review (the tenth class on, 2.9.8).
SHIFTED_DIGITS = {
    Qt.Key_0: 0, Qt.Key_1: 1, Qt.Key_2: 2, Qt.Key_3: 3, Qt.Key_4: 4,
    Qt.Key_5: 5, Qt.Key_6: 6, Qt.Key_7: 7, Qt.Key_8: 8, Qt.Key_9: 9,
    Qt.Key_ParenRight: 0, Qt.Key_Exclam: 1, Qt.Key_At: 2,
    Qt.Key_NumberSign: 3, Qt.Key_Dollar: 4, Qt.Key_Percent: 5,
    Qt.Key_AsciiCircum: 6, Qt.Key_Ampersand: 7, Qt.Key_Asterisk: 8,
    Qt.Key_ParenLeft: 9,
}

# (heading, [(keys, what it does), ...]) - rendered as a small table each.
SHORTCUT_SECTIONS = [
    ("File Operations", [
        ("Ctrl+N", "New Project"),
        ("Ctrl+Shift+P", "Open Project"),
        ("Ctrl+S", "Save Project"),
        ("Ctrl+Shift+S", "Save Project As"),
        ("Ctrl+O", "Add Image (GeoTIFF + custom)"),
        ("Ctrl+Shift+O", "Add Directory"),
        ("Ctrl+Q", "Exit"),
    ]),
    ("Edit", [
        ("Ctrl+Z", "Undo the last edit (labels, flags, presets, waypoints)"),
        ("Ctrl+Y", "Redo"),
        ("Ctrl+Shift+Z", "Redo"),
    ]),
    ("Navigation", [
        ("Mouse Wheel", "Zoom in/out"),
        ("Click + Drag", "Pan (in Pan mode)"),
        ("Right-click", "Context menu"),
        ("Ctrl+G", "Go to a latitude/longitude"),
        ("Ctrl+Shift+W", "Add waypoint by coordinates"),
        ("Ctrl+D", "Display Settings for the selected group"),
        ("Ctrl+B", "Show/hide the snippet sidebar"),
    ]),
    ("Mode Switching", [
        ("P", "Pan mode"),
        ("L", "Label mode"),
        ("C", "Cycle mode (group-based)"),
        ("V", "View Cycle (the selected group's images on screen)"),
        ("Shift+C", "Labeled Cycle (the selected group's images that "
                    "have labels)"),
        ("Shift+O", "Object Cycle (the images the linked label under the "
                    "pointer is on, from its own)"),
        ("W", "Waterfall (the group one image at a time, as stored on "
              "disk)"),
        ("R", "Ruler mode"),
    ]),
    ("Labeling (Label & Cycle modes)", [
        ("Left-click", "Place label"),
        ("Right-click label", "Label options (remove, link, describe)"),
        ("Right-click + drag", "Pan the view"),
        ("Ctrl+Left-click label", "Label options (Cycle modes)"),
        ("1-9", "Quick-switch to class 1-9"),
        ("Shift+1-9", "Description preset 1-9; again for none"),
        ("Shift+0", "No description (new labels get none)"),
        ("Right-click label > Move", "Then click its new position"),
        ("Escape", "Cancel link mode, or a move"),
    ]),
    ("Chain Linking", [
        ("K", "Toggle chain-link (any labeling mode)"),
        ("Left-click label", "Add to chain (first click anchors)"),
        ("N", "Finish this chain, start a new one"),
        ("Escape", "Exit chain-link (links are kept)"),
    ]),
    ("Cycle Modes (Cycle / View Cycle / Labeled Cycle / Waterfall)", [
        ("Space", "Next image (hides the one the cycle showed)"),
        ("Ctrl+Space", "Go back to previous layer"),
        ("Left-click", "Place label"),
        ("Right-click label", "Label options (remove, link, describe)"),
        ("Right-click + drag", "Pan around"),
        ("Mouse wheel", "Zoom in/out"),
    ]),
    ("Waterfall Mode", [
        ("W", "Start on the selected group (from its bottom image)"),
        ("Space", "Next image, the whole of it framed"),
        ("Ctrl+Space", "Previous image"),
        ("Each image", "As its pixels are stored on disk: row 0 at the "
                       "top, not turned to north-up"),
        ("Left-click", "Place label (lat/lon from the file's "
                       "georeferencing)"),
    ]),
    ("Measuring", [
        ("Shift + Drag", "Measure distance, without changing mode"),
        ("Labels > Snippet Editor", "A label's length and width (Size)"),
        ("Escape", "Clear the measurement or the go-to marker"),
    ]),
    ("Waypoints", [
        ("Right-click map", "Add waypoint here (Pan mode, geo)"),
        ("Ctrl+Shift+W", "Add waypoint by coordinate"),
        ("Right-click marker", "Go to / Rename / Remove"),
        ("Double-click in panel", "Fly to that waypoint"),
        ("Show on map", "Hide or show every waypoint marker"),
        ("Export > Waypoints (GPX)...", "Write every waypoint to a GPX file"),
        ("Export > Labels (KML)...",
         "Write every label with ground to a KML file"),
        ("File > Import Waypoints...",
         "Add the waypoints in a GPX file or another project"),
    ]),
    ("Layer Panel", [
        ("Checkbox", "Toggle layer/group visibility"),
        ("Right-click group", "Select/Unselect, Expand/Collapse all"),
        ("Right-click layer", "Zoom to layer, Remove (deletes from project)"),
        ("Drag & Drop", "Reorder layers/groups"),
    ]),
    ("Labeled Images Panel", [
        ("Checkbox", "Toggle image visibility (synced)"),
        ("Right-click label", "Zoom to label or layer"),
        ("Right-click group", "Select/Unselect all in group"),
    ]),
    ("Snippet Editor", [
        ("Space", "Next snippet (Single view)"),
        ("Ctrl+Space", "Previous snippet (Single view)"),
        ("1-5", "Rate confidence, 1 lowest; then next, if Advance is ticked"),
        ("0", "Clear the confidence rating"),
        ("A", "Review: accept, then next (Single view)"),
        ("X", "Review: reject, then next"),
        ("F", "Review: look at again, then next"),
        ("Ctrl+1-9", "Label class by its place in the list (whole object)"),
        ("J", "Show on Map: the snippet in hand on the main window's map"),
        ("Right-click (list, linked row)", "Show that snippet on the map"),
        ("O / P / G / D / M / V",
         "Tool: Orient / Paint masks / Polygon / Wand / Measure / Move label"),
        ("Click (Wand)", "Take the connected pixels that look like this one"),
        ("Right-click (Wand)", "Take them out of the mask"),
        ("Drag (Wand)", "Right for more, left for less, before letting go"),
        ("Click (Polygon)", "Add a corner; double-click or Enter fills it"),
        ("Right-click (Polygon)",
         "First click: cut the shape out. After: take back a corner"),
        ("Backspace / Escape", "Polygon: take back a corner / give it up"),
        ("Left-drag", "Paint a mask, draw a heading, or measure"),
        ("[ / ]", "Brush smaller / larger"),
        ("H (hold)", "Look under the masks"),
        ("Click (Move label)", "Put the label there, on its own image"),
        ("Right-drag", "Erase the mask (Paint)"),
        ("Right-click", "Clear the heading (Orient) or the size (Measure)"),
        ("L / W", "Measure: the next line is the length / the width"),
        ("Ctrl+Enter", "Notes: store the description being typed"),
        ("Enter", "Notes: store the Group ID being typed"),
        ("Escape", "Notes: put back what was stored"),
        ("Shift+drag", "Pan the zoomed snippet"),
        ("Mouse wheel", "Zoom to the cursor; kept until Fit"),
        ("Double-click", "Open a grid cell in the Single view"),
        ("Click (Grid, Review)", "Reject the snippet; again takes it back"),
        ("Right-click (Grid, Review)", "Flag the snippet to look at again"),
        ("A (Grid, Review)", "Accept the rest of the page, then the next"),
        ("Ctrl+Z", "Undo - one history with the main window"),
        ("Ctrl+Y", "Redo"),
        ("Ctrl+S", "Save Project"),
    ]),
    ("Keeping Labels Tidy", [
        ("Labels > Rename Class...",
         "A new name for a class on every label that has it; a name "
         "already there merges the two"),
        ("Labels > Clean Close Labels...",
         "Every two labels within a distance on one image, side by side: "
         "keep both, remove one, or both"),
        ("Left / Right", "Clean Close Labels: the previous / next pair"),
        ("K", "Clean Close Labels: keep both, then the next pair"),
        ("1 / 2 / 3", "Clean Close Labels: remove the left / the right / "
                      "both (one undo step each)"),
        ("View > Label Markers",
         "A linked object as one marker (counting its views), the other "
         "views as dots or not drawn; or every label"),
        ("Ctrl + rest on a label",
         "Its snippet beside the cursor (View > Hover Snippet sets the "
         "size, or Off)"),
    ]),
    ("Model Review (Labels > Model Review...)", [
        ("Ctrl+O", "Open a file of the model's mistakes"),
        ("Left-click chip", "Give it the active label"),
        ("Labels panel (left)", "Click a class: the active label, onto "
                                "the picked chips or the cursor's; type "
                                "in its box to shorten the list, Enter "
                                "takes the first"),
        ("Drag a class (Labels panel)", "Put it under the key you want; "
                                        "Ignore stays on top, and the "
                                        "order is yours from then on"),
        ("Shift+Left-click", "Label every chip from the last click to this"),
        ("Ctrl+Left-click", "Pick a chip without labelling; a key then "
                            "labels the picked"),
        ("1-9", "The class at that place in the list: onto the picked "
                "chips, or the chip under the cursor (then the next)"),
        ("Shift+1-9", "The tenth to the eighteenth class, the same way"),
        ("Show: list", "All, To look at, Labelled, Ignored; Reviewed "
                       "before, Changed, Already in project - those three "
                       "whatever the Show boxes say; one entry per "
                       "labelled class"),
        ("0", "Ignore: looked at, nothing to label"),
        ("Arrows / Home / End", "Move the cursor from chip to chip; past the "
                                "page's end it turns the page"),
        ("Enter", "The active label onto the chip under the cursor, then "
                  "the next"),
        ("Space", "The next chip, this one left as it is"),
        ("I", "Ignore the rest of the page, then the next page"),
        ("R", "Measure: two clicks on the Details picture give the length "
              "between them, in metres by the image's georeferencing and "
              "in pixels (pixels alone without); a right-click clears"),
        ("M", "Show the chip in hand on its whole image, in a window: "
              "the wheel zooms, a drag pans, F fits, Escape closes"),
        ("Train on verdicts button", "A model learned from the verdicts "
                                     "suggests a class for the chips "
                                     "left; Suggest runs it again; Save "
                                     "snippets reads the chips ahead "
                                     "(source runs with PyTorch, "
                                     "requirements-ml.txt)"),
        ("S", "Accept the suggested class: onto the picked chips, or the "
              "chip under the cursor (then the next)"),
        ("Double-click chip", "Put the label's centre there, on the object "
                              "(it does not label)"),
        ("Auto-center button", "Move the picked chips' centres (or the "
                               "page's) onto what stands out"),
        ("Right-click / Delete", "Take a verdict back, and the centre with "
                                 "it"),
        ("Escape / Ctrl+A", "Pick none / every chip on the page"),
        ("PageDown / PageUp", "Next / previous page of chips"),
        ("Show already in project", "Chips with a label on their image "
                                  "within Labelled within (blue frame); "
                                  "Details marks the labels, and ticks a "
                                  "new label beside them"),
        ("Show reviewed", "Chips the file notes as imported or ignored, "
                          "shaded"),
        ("Ctrl+Enter", "Import to project: the labels, and each chip's "
                       "note into the file"),
        ("Ctrl+Z", "Take back the last thing done here - a verdict, a run, "
                   "a centre move; then undo in the main window's history"),
        ("Ctrl+Y", "Redo, likewise"),
        ("Ctrl+S", "Save Project"),
    ]),
    ("Finding Objects (Labels > Find Objects...)", [
        ("Train", "Learn the classes from the labels: an image with any "
                  "label counts as fully labelled, the rest of it as "
                  "background (source runs with PyTorch)"),
        ("In the Selected Group", "Look at its images nobody has labelled; "
                                  "the proposals open in Model Review"),
        ("Right-click a label > Find Objects on Images Here",
         "Look at the other images covering its place"),
        ("While cycling", "Look at each image the cycle shows; its "
                          "proposals are dashed rings, not labels"),
        ("Ignore (Model Review)", "Learnt as background the next time it "
                                  "trains"),
    ]),
    ("Help", [
        ("F1", "Show this help"),
    ]),
]

TIPS = [
    "Layers default to hidden when loading - expand groups and check to display",
    "Turning on a layer automatically checks its parent groups",
    "Add Directory creates a root group named after the selected folder",
    "Visibility syncs between Layer Panel and Labeled Images Panel",
    "Custom file readers are auto-detected - registered formats appear in "
    "file dialogs",
]

# Roughly how wide one column of shortcuts wants to be, in pixels.
_COLUMN_WIDTH = 460
# A heading costs about this many rows of height, for balancing purposes.
_HEADING_WEIGHT = 2
_MAX_COLUMNS = 3
# Header, tips spacing and the button row, outside the scrolling content.
_CHROME_HEIGHT = 120


def _section_html(title: str, rows) -> str:
    """One section as a heading plus a two-column table."""
    cells = "".join(
        f"<tr><td valign='top'><b>{escape(keys)}</b>&nbsp;&nbsp;</td>"
        f"<td valign='top'>{escape(text)}</td></tr>"
        for keys, text in rows)
    return (f"<h3 style='margin-bottom:2px'>{escape(title)}</h3>"
            f"<table cellspacing='0' cellpadding='1'>{cells}</table>")


def _balance(sections, columns: int):
    """Deal sections into ``columns`` lists of roughly equal height.

    Keeps the original order within each column - the reference reads top to
    bottom, then across - and starts a new column once the current one has had
    its share, so no column ends up wildly longer than the rest.
    """
    if columns <= 1:
        return [list(sections)]
    weights = [len(rows) + _HEADING_WEIGHT for _title, rows in sections]
    target = sum(weights) / columns

    result, current, used = [], [], 0
    for section, weight in zip(sections, weights):
        # Start a new column when this one has met its share, unless doing so
        # would leave too few sections for the columns still to come.
        remaining_columns = columns - len(result)
        if (current and used + weight / 2 > target
                and len(sections) - len(result) > remaining_columns
                and remaining_columns > 1):
            result.append(current)
            current, used = [], 0
        current.append(section)
        used += weight
    if current:
        result.append(current)
    return result


class ShortcutsDialog(QDialog):
    """The F1 reference: multi-column, scrollable, and capped to the screen."""

    def __init__(self, parent=None):
        """Build the dialog, choosing a column count that suits the screen."""
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts & Tips")
        available = self._available_size()
        columns = max(1, min(_MAX_COLUMNS,
                             int(available.width() * 0.9) // _COLUMN_WIDTH))
        self._build_ui(columns)
        self._fit_to_screen(available, columns)

    def _available_size(self):
        """Usable area of the screen this dialog is opening on."""
        screen = None
        if self.parent() is not None and hasattr(self.parent(), "screen"):
            screen = self.parent().screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        return screen.availableGeometry()

    def _build_ui(self, columns: int):
        """Assemble the header, the columns of sections, and the tips."""
        layout = QVBoxLayout(self)

        heading = QLabel("<h2 style='margin:0'>Keyboard Shortcuts</h2>")
        heading.setTextFormat(Qt.RichText)
        layout.addWidget(heading)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(24)
        for column in _balance(SHORTCUT_SECTIONS, columns):
            label = QLabel("".join(_section_html(title, rows)
                                   for title, rows in column))
            label.setTextFormat(Qt.RichText)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            body_layout.addWidget(label, 1)
        body_layout.addStretch(0)

        tips = QLabel("<h3 style='margin-bottom:2px'>Tips</h3><ul>"
                      + "".join(f"<li>{escape(tip)}</li>" for tip in TIPS)
                      + "</ul>")
        tips.setTextFormat(Qt.RichText)
        tips.setWordWrap(True)
        body_layout_wrapper = QVBoxLayout()
        body_layout_wrapper.setContentsMargins(0, 0, 0, 0)
        body_layout_wrapper.addWidget(body)
        body_layout_wrapper.addWidget(tips)
        body_layout_wrapper.addStretch(1)
        holder = QWidget()
        holder.setLayout(body_layout_wrapper)

        # A scroll area as well as the columns: the columns make it fit on a
        # normal screen, this guarantees every row is reachable on a small one
        # or at a large font size.
        scroll = QScrollArea()
        self._scroll = scroll
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        layout.addWidget(scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    def _fit_to_screen(self, available, columns: int):
        """Size to the laid-out content, never beyond what the screen shows.

        Measured from the scroll area's contents rather than the dialog's own
        size hint, which over-estimates badly for stacked rich text - the
        window would open far taller than it needed to be.
        """
        width = min(int(available.width() * 0.92),
                    columns * _COLUMN_WIDTH + 60)
        content = self._scroll.widget().sizeHint().height()
        height = min(int(available.height() * 0.9), content + _CHROME_HEIGHT)
        self.resize(width, max(420, height))
