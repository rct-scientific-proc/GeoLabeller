"""Labels > Find Objects...: train a detector on the project's labels and
run it on the images nobody has labelled (2026-12-09).

The window goes in three steps, top to bottom (laid out so, 2026-12-10),
each a row of drop-downs (2026-12-11, Ryan: "more towards a modern drop
down menu based UI" - the window had grown taller than some screens). A
drop-down shows what it is set to and opens the boxes that set it:

1. **What to look for**: Square - the square of ground the detector looks
   at, in metres, and the snippet size it is resampled to, in pixels;
   Classes - those it learns (any class with MIN_LABELS labels, each of
   which can be left out); Second look - at each proposal's class: off,
   or the views it learns from and looks at.
2. **Train the detector**: a card saying where the detector stands
   (trained, out of date since the labels or settings changed, or not
   trained), on what it was trained, and how it scored on the test split,
   figure by figure (By class opens the same for each class); Train;
   Weights - Load / Save Weights; Training set - the HDF5 file of
   snippets it learns from (Ryan, 2026-12-09: beside the project unless
   another is chosen), with Choose, Use the Default and Update Now;
   Options - the split shares, the most hard negatives a label, the batch
   size, the epochs at most and the mining rounds. A line under them says
   the file and the options in use, or what is wrong with the file. The
   trained detector is kept beside the project and read back when the
   window opens.
3. **Find objects**: the threshold; Group - the group of the Layers
   tree to look in, chosen from a list of the tree's groups (2026-12-11,
   Ryan: "a drop down that shows the tree level groups and the user
   selects one there"; until then it was whichever group the Layers panel
   had selected, which is still what the list starts at); and Find
   Objects, the run over that group's images nobody has labelled. (A run
   near a picked object and a look at each image a cycle shows were taken
   out on 2026-12-09, Ryan: looking while cycling slowed the labelling.)
   Proposals go into the file beside the project, which Model Review
   opens; nothing goes into the project until a person accepts it there.

The work runs on a thread of its own, its progress in the bar at the foot
with Stop beside it; the main window supplies the project, its path and
the Layers tree's groups with their images, and opens Model Review.

The three steps scroll when the window is shorter than they are; the bar,
what the work said and Close stay at the foot (asked for 2026-12-10: on
a small screen the window ran off its foot, and could not be made
shorter). It opens as tall as the steps, no taller than the screen.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple

from PyQt5.QtCore import (QEvent, QPointF, QRectF, QSize, Qt, QThread, QTimer,
                          pyqtSignal)
from PyQt5.QtGui import QColor, QFont, QPainter, QPalette, QPen, QPixmap
from PyQt5.QtWidgets import (QActionGroup, QDoubleSpinBox,
                             QFileDialog, QFormLayout, QFrame, QGridLayout,
                             QHBoxLayout, QHeaderView, QLabel, QListWidget,
                             QListWidgetItem, QMenu, QProgressBar,
                             QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                             QStyle, QToolButton, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget,
                             QWidgetAction)

from ..model_review.ledger import DEFAULT_TOLERANCE_PX
from ..settings_scope import settings as app_settings
from . import detections, session, trainingset, update
from .snippet import metres_per_pixel
from .train import PATIENCE, Stopped

_SETTINGS_KEY = "detection/settings"
_SETS_KEY = "detection/training_sets"      # project path -> chosen file
CLOSE_WAIT_MS = 5000            # closing waits this long for the work
FIT_STEP = 8                    # the least the window grows by at a time
TRAIN, SCAN, LOAD, UPDATE, WEIGHTS = ("train", "scan", "load", "update",
                                      "weights")
# The second look's views, and what each suits.
VIEW_CHOICES = ((8, "any angle (overhead imagery)"),
                (2, "upright, and mirrored"),
                (1, "as it is"))
CLASSES_FIT = 24                # the Classes drop-down names this much
CARD_CLASSES_FIT = 40           # and the detector's card this much
CLASS_ROWS = 8                  # its list shows this many rows; more scroll
GROUP_FIT = 28                  # the Group drop-down names this much
GROUP_ROWS = 10                 # its list shows this many rows; more scroll
NO_GROUP = "Choose a group"     # what it shows until one is chosen

# Where the detector stands (DetectorCard.state).
UNSAVED, UNTRAINED, TRAINED, OUT_OF_DATE = ("unsaved", "untrained",
                                            "trained", "out of date")
DOT = " · "                # between the parts of a line of facts
GREEN, AMBER = "#2e7d32", "#b26a00"

FIGURE_TIPS = {
    "Average precision": "How well its sureness puts the objects before the "
                         "empty ground, from 0 to 1:\nthe one figure to "
                         "compare detectors by.",
    "Found": "Of the labels in the test split, the share it proposes\n"
             "(recall).",
    "Precision": "Of what it proposes in the test split, the share that is\n"
                 "a labelled object.",
    "False alarms": "Of the hard negatives in the test split - ground with\n"
                    "nothing on it - the share it takes for an object.",
    "Class right": "Of the labels it finds, the share it gives the right "
                   "class.",
    "Second look": "Of the labels, the share the second look gives the\n"
                   "right class.",
}


def review_tolerance() -> float:
    """Model Review's Same chip within, as it stands."""
    try:
        return float(app_settings().value("model_review/tolerance",
                                          DEFAULT_TOLERANCE_PX))
    except (TypeError, ValueError):
        return float(DEFAULT_TOLERANCE_PX)


# -- the detector's card ------------------------------------------------------

@dataclass
class DetectorCard:
    """What the window's detector card shows (detector_card)."""
    state: str = UNTRAINED
    headline: str = ""          # "Trained", "Out of date", "Not trained yet"
    when: str = ""              # "2026-12-09 10:00 UTC"
    details: str = ""           # "12 labels from 1 image · boat · ..."
    class_names: str = ""       # its classes, where details only counts them
    note: str = ""              # what to do next, or ""
    scored_on: str = ""         # "Test split: 90 labels and 900 ..."
    figures: list = field(default_factory=list)     # (name, value)
    classes: list = field(default_factory=list)     # (name, labels, found,
    #                                                  precision)


def _plural(n, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _number(values, key) -> "float | None":
    """values[key] where it is a finite number (not a bool), else None."""
    if not isinstance(values, dict):
        return None
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _percent(values, key) -> str:
    value = _number(values, key)
    return "-" if value is None else f"{value:.0%}"


def _count(values, key) -> str:
    value = _number(values, key)
    return "-" if value is None else f"{value:g}"


def _trained_when(stamp: str) -> str:
    """"2026-12-09T10:00:00Z" -> "2026-12-09 10:00 UTC"; what is not
    such a time is shown as it is."""
    if len(stamp) >= 16 and stamp[10] == "T":
        return f"{stamp[:10]} {stamp[11:16]} UTC"
    return stamp


def detector_card(model, saved: bool, changed: bool) -> DetectorCard:
    """The card for ``model`` (model.Model, or None). A file's scores are
    read as they are: a figure it lacks is "-", never an error."""
    if model is None:
        if not saved:
            return DetectorCard(UNSAVED, "Not saved", note=(
                "Save the project first: the detector and its proposals are "
                "kept beside it."))
        return DetectorCard(UNTRAINED, "Not trained yet",
                            note="Tick the classes to learn, then Train.")
    card = DetectorCard(OUT_OF_DATE if changed else TRAINED,
                        "Out of date" if changed else "Trained",
                        _trained_when(model.trained_at or ""))
    if changed:
        card.note = ("The labels or settings have changed since: train "
                     "again to learn from them.")
    counts = model.counts if isinstance(model.counts, dict) else {}

    def count(key, word):
        n = _number(counts, key)
        if n is None:
            return _plural(0, word)
        return _plural(int(n), word) if n == int(n) else f"{n:g} {word}s"
    # Its classes by name while the names fit a line; else how many, the
    # names in the line's tooltip (and one by one behind By class).
    names = ", ".join(model.classes)
    if len(names) > CARD_CLASSES_FIT:
        card.class_names = names
        names = f"{len(model.classes)} classes"
    card.details = (
        f"{count('labels', 'label')} from {count('images', 'image')}{DOT}"
        f"{names}{DOT}{model.spec.metres:g} m square at "
        f"{model.spec.pixels} px"
        + (f"{DOT}second look" if model.namer is not None else ""))
    scores = model.scores if isinstance(model.scores, dict) else {}
    d = scores.get("detector")
    if not isinstance(d, dict) or not d:
        return card
    threshold = _number(d, "threshold")
    card.scored_on = (
        f"Test split: {_plural(int(_number(d, 'labels') or 0), 'label')} and "
        f"{_plural(int(_number(d, 'hard_negatives') or 0), 'hard negative')}"
        + (f", proposing at {threshold:.2f}" if threshold is not None
           else ""))
    ap = _number(d, "average_precision")
    card.figures = [("Average precision", "-" if ap is None else f"{ap:.2f}"),
                    ("Found", _percent(d, "recall")),
                    ("Precision", _percent(d, "precision")),
                    ("False alarms", _percent(d, "false_alarms")),
                    ("Class right", _percent(d, "class_right"))]
    namer = scores.get("namer")
    if isinstance(namer, dict) and (_number(namer, "labels") or 0) > 0:
        card.figures.append(("Second look", _percent(namer, "right")))
    per_class = d.get("classes")
    if isinstance(per_class, dict) and len(per_class) > 1:
        order = {name: k for k, name in enumerate(model.classes)}
        rows = sorted(per_class.items(),
                      key=lambda item: order.get(item[0], len(order)))
        card.classes = [(name, _count(entry, "labels"),
                         _percent(entry, "recall"),
                         _percent(entry, "precision"))
                        for name, entry in rows]
    return card


def options_text(settings: session.Settings) -> str:
    """The training options in a line, under the buttons that set them:
    "split 70 / 15 / 15 · 10x negatives · batch 64 · 100 epochs · mining
    1"."""
    train, validate, test = settings.split
    return (f"split {train} / {validate} / {test}{DOT}"
            f"{settings.ratio:.0f}x negatives{DOT}batch {settings.batch}"
            f"{DOT}{_plural(settings.epochs, 'epoch')}{DOT}"
            f"mining {settings.mining}")


# -- what the drop-downs show ----------------------------------------------------

def square_text(metres: float, pixels: int) -> str:
    """The Square drop-down: "30 m at 100 px"."""
    return f"{metres:g} m at {pixels} px"


def classes_text(ticked: list, teachable: int) -> str:
    """The Classes drop-down: the classes it learns by name while the
    names fit, else how many of those that can be learnt; "None yet" while
    no class has the labels to be learnt."""
    if not teachable:
        return "None yet"
    if not ticked:
        return "None"
    names = ", ".join(ticked)
    if len(names) <= CLASSES_FIT:
        return names
    return f"{len(ticked)} of {teachable}"


def look_text(second_look: bool, views: int) -> str:
    """The Second look drop-down: "Off", or its views - "8 views"."""
    return _plural(views, "view") if second_look else "Off"


@dataclass(frozen=True)
class GroupRow:
    """A group of the Layers tree, as the Group drop-down lists it."""
    path: str                   # in the tree: "survey/pass 1"
    name: str
    depth: int                  # 0 at the top of the tree
    images: int                 # under it, its groups' included


class Groups(NamedTuple):
    """The Layers tree's groups, as the main window gives them: ``rows()``
    every group, top to bottom (GroupRow); ``images(path)`` the project
    images of the group at a tree path, each once - None when the tree has
    no such group; ``selected()`` the tree path of the group selected in
    the Layers panel, or ""."""
    rows: Callable
    images: Callable
    selected: Callable


def group_text(row: "GroupRow | None") -> str:
    """The Group drop-down: the group by its path in the tree while that
    fits; else by its name - after dots where it is inside another - cut
    in the middle where the name alone is too long (a folder's name often
    ends in what tells it from the next)."""
    if row is None:
        return NO_GROUP
    if len(row.path) <= GROUP_FIT:
        return row.path
    text = ("…/" if row.depth else "") + row.name
    if len(text) > GROUP_FIT:
        tail = (GROUP_FIT - 1) // 2
        text = text[:GROUP_FIT - 1 - tail] + "…" + text[len(text) - tail:]
    return text


def images_text(count: int) -> str:
    """A group's images, in its row of the list: "12 images"."""
    return _plural(count, "image") if count else "no images"


def train_line(set_name: str, fault: str, settings: session.Settings) -> str:
    """The line under Train: the training set's file and the options in
    use, or what is wrong with the file."""
    parts = [set_name] if set_name else []
    parts.append(fault or options_text(settings))
    return DOT.join(parts)


# -- the look -------------------------------------------------------------------

def muted_colour(widget: QWidget) -> str:
    """Text a step quieter than the window's: what explains, not what is
    set. Mixed from the palette, so it reads on a light or dark one."""
    palette = widget.palette()
    text, back = (palette.color(QPalette.WindowText),
                  palette.color(QPalette.Window))

    def mix(a, b):
        return round(a + (b - a) * 0.45)
    return QColor(mix(text.red(), back.red()), mix(text.green(), back.green()),
                  mix(text.blue(), back.blue())).name()


def dot_pixmap(colour: str, size: int = 10) -> QPixmap:
    """A filled circle in ``colour``: the card's state at a glance."""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(QPointF(size / 2, size / 2), size / 2 - 0.5,
                        size / 2 - 0.5)
    painter.end()
    return pixmap


def make_primary(button: QPushButton):
    """The button of a step that moves the work on (Train, Find): in the
    palette's highlight while it can be pressed, plain when not."""
    palette = button.palette()
    high = palette.color(QPalette.Highlight)
    text = palette.color(QPalette.HighlightedText)
    button.setObjectName("primary")
    button.setStyleSheet(
        f"QPushButton#primary {{ background: {high.name()}; "
        f"color: {text.name()}; border: 1px solid {high.darker(115).name()};"
        f" border-radius: 4px; padding: 5px 18px; font-weight: bold; }}"
        f"QPushButton#primary:hover {{ background: "
        f"{high.lighter(112).name()}; }}"
        f"QPushButton#primary:pressed {{ background: "
        f"{high.darker(112).name()}; }}"
        f"QPushButton#primary:disabled {{ background: palette(button); "
        f"color: palette(mid); border: 1px solid palette(mid); }}")


class WrappedLabel(QLabel):
    """Wrapped text that asks for the height its text takes at the width
    it has. A plain wrapped QLabel asks for its text wrapped at a narrow
    width - lines more than it needs beside the boxes - and a layout hands
    it that room before its stretch gets any, leaving gaps under it."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)

    def sizeHint(self):
        hint = super().sizeHint()
        if self.width() > 0:
            hint.setHeight(max(self.heightForWidth(self.width()),
                               self.minimumHeight()))
        return hint

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()


def _mixed(a: QColor, b: QColor, share: float) -> QColor:
    """``a`` with ``share`` of ``b`` in it."""
    return QColor(round(a.red() + (b.red() - a.red()) * share),
                  round(a.green() + (b.green() - a.green()) * share),
                  round(a.blue() + (b.blue() - a.blue()) * share))


class DropButton(QToolButton):
    """A drop-down: what it is set to - or its name, where it holds things
    to do - and an arrow at its end; pressed, what it holds opens under it
    (a QMenu, or a Panel of boxes).

    Drawn here, from the palette, so that it looks one way on every
    platform, light or dark: a rounded box, on the palette's base when it
    shows a value (``field``), near its button colour when it names a
    menu."""

    ARROW = 8                   # the arrow's width
    PAD = 9                     # either side of the text

    def __init__(self, text: str = "", field: bool = False, parent=None,
                 elide=Qt.ElideRight):
        super().__init__(parent)
        self._field = field
        self._elide = elide             # where its text is cut, too long
        self._keyed = False             # the focus came by the keyboard
        self.setText(text)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_Hover)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def _sized(self, text_width: int) -> QSize:
        return QSize(text_width + 3 * self.PAD + self.ARROW,
                     self.fontMetrics().height() + 10)

    def sizeHint(self):
        return self._sized(self.fontMetrics().horizontalAdvance(self.text()))

    def minimumSizeHint(self):
        """Narrower than its text when the window is: the text is cut
        with dots, down to half a dozen letters."""
        metrics = self.fontMetrics()
        return self._sized(min(metrics.horizontalAdvance(self.text()),
                               metrics.horizontalAdvance("0") * 6))

    def focusInEvent(self, event):
        self._keyed = event.reason() in (Qt.TabFocusReason,
                                         Qt.BacktabFocusReason,
                                         Qt.ShortcutFocusReason)
        super().focusInEvent(event)

    def is_open(self) -> bool:
        menu = self.menu()
        return self.isDown() or (menu is not None and menu.isVisible())

    def paintEvent(self, _event):
        palette = self.palette()
        group = QPalette.Active if self.isEnabled() else QPalette.Disabled
        open_ = self.is_open()
        over = self.isEnabled() and self.underMouse()
        # The active highlight: a window is not active while its menu is.
        high = palette.color(QPalette.Active, QPalette.Highlight)
        mid = palette.color(group, QPalette.Mid)
        if self._field:
            back = palette.color(group, QPalette.Base)
        else:
            back = _mixed(palette.color(group, QPalette.Button),
                          palette.color(group, QPalette.Base), 0.55)
            if over or open_:
                back = _mixed(back, high, 0.16 if open_ else 0.08)
        if open_ or (self.hasFocus() and self._keyed):
            border = high
        elif over:
            border = _mixed(mid, palette.color(QPalette.WindowText), 0.4)
        else:
            border = mid
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(border, 1))
        painter.setBrush(back)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5,
                                                             -0.5), 4, 4)
        ink = palette.color(group, QPalette.ButtonText)
        painter.setPen(ink)
        room = self.rect().adjusted(self.PAD, 0,
                                    -(2 * self.PAD + self.ARROW), 0)
        painter.drawText(room, Qt.AlignVCenter | Qt.AlignLeft,
                         self.fontMetrics().elidedText(
                             self.text(), self._elide, room.width()))
        pen = QPen(_mixed(ink, back, 0.25), 1.4)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        x = self.width() - self.PAD - self.ARROW / 2
        y = self.height() / 2
        half = self.ARROW / 2
        painter.drawPolyline(QPointF(x - half, y - half / 2),
                             QPointF(x, y + half / 2),
                             QPointF(x + half, y - half / 2))
        painter.end()


class Panel(QMenu):
    """What a drop-down opens when it holds more than things to do: a
    widget - boxes to set, or text - at the head of a menu, which may go on
    with actions under it.

    A menu measures what it holds once, and wrapped text has no height
    until it has a width: the widget is given its width, and the height
    its text takes at it, each time the panel opens (fit). Inside it Tab
    goes from box to box and Enter, a value typed, closes it - a menu's
    own keys are for its actions - and a press between the boxes does
    nothing: a menu would take it for a choice of its entry, and close."""

    def __init__(self, content: QWidget, parent=None, width: int = 0,
                 boxes: bool = True, first: "QWidget | None" = None,
                 fill: "Callable | None" = None):
        super().__init__(parent)
        self.content = content
        self._width = width             # 0: as wide as it asks to be
        self._boxes = boxes
        self._first = first             # the box the keys go to on opening
        self._fill = fill               # what it holds, read as it opens
        self._holder = QWidgetAction(self)
        self._holder.setDefaultWidget(content)
        self.addAction(self._holder)
        content.installEventFilter(self)
        self.setToolTipsVisible(True)
        self.aboutToShow.connect(self.fit)

    def fit(self):
        if self._fill is not None:      # before it is measured
            self._fill()
        content = self.content
        content.setMinimumSize(0, 0)
        content.setMaximumSize(16777215, 16777215)
        if content.layout() is not None:
            content.layout().activate()
        if self._width:
            width = self._width
            height = (content.heightForWidth(width)
                      if content.hasHeightForWidth() else -1)
            if height < 0:
                height = content.sizeHint().height()
        else:
            hint = content.sizeHint()
            width, height = hint.width(), hint.height()
        content.setFixedSize(width, height)
        # The menu measures its actions again when one has changed.
        self._holder.setVisible(False)
        self._holder.setVisible(True)
        if self._first is not None:
            # As by Tab: a box's value is selected, to type over.
            QTimer.singleShot(
                0, lambda: self._first.setFocus(Qt.TabFocusReason))

    def eventFilter(self, watched, event):
        """A press on the widget that none of its boxes took stops there."""
        if watched is self.content and event.type() in (
                QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                QEvent.MouseButtonDblClick):
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _in_boxes(self) -> bool:
        """The keys are in one of its boxes (its own focus: the keys of a
        menu that is open go there, whichever window is the active one)."""
        focus = self.focusWidget()
        return (self._boxes and focus is not None
                and self.content.isAncestorOf(focus))

    def focusNextPrevChild(self, next_: bool) -> bool:
        if self._boxes:
            return QWidget.focusNextPrevChild(self, next_)
        return super().focusNextPrevChild(next_)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self._in_boxes():
            self.close()
            return
        super().keyPressEvent(event)


class GroupList(QTreeWidget):
    """The Group drop-down's list: the Layers tree's groups, a group's own
    under it and set in from it, its images at the row's end. All of it is
    always open: there are no arrows to fold a group with."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(2)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.setIndentation(self.fontMetrics().horizontalAdvance("0") * 2)
        self.setUniformRowHeights(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)

    def drawBranches(self, painter, rect, index):
        """No arrow, no lines: the setting in says whose a group is."""


class StepsArea(QScrollArea):
    """The window's three steps, scrolling up and down when the window is
    shorter than they are; never sideways - the window is kept as wide as
    they need."""

    def __init__(self, steps: QWidget, parent=None):
        super().__init__(parent)
        self.setWidget(steps)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        steps = self.widget()
        if steps is not None:
            hint.setWidth(max(hint.width(), steps.minimumSizeHint().width()
                              + self.verticalScrollBar().sizeHint().width()
                              + 2 * self.frameWidth()))
        return hint

    def lack(self) -> int:
        """How much taller the steps are than the room they are shown in -
        what the scroll bar is for; 0 or less when all of them are in
        view."""
        steps = self.widget()
        width = self.viewport().width()
        need = steps.heightForWidth(width) if steps.hasHeightForWidth() \
            else -1
        if need < 0:
            need = steps.sizeHint().height()
        need = max(need, steps.minimumSizeHint().height())
        return need - self.viewport().height()


class Worker(QThread):
    """A job - a callable taking (progress, should_stop) - on a thread of
    its own, reporting progress as (text, done, total), then the result
    or why it failed. Stop asks the job to stop at its next look."""

    progress = pyqtSignal(str, int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self._job = job
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self.done.emit(self._job(self.progress.emit, lambda: self._stop))
        except Stopped:
            self.failed.emit("Stopped.")
        except ValueError as exc:            # too little to learn from
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - said in the window
            self.failed.emit(f"Failed: {type(exc).__name__}: {exc}")


def _load_job(path):
    def job(progress, should_stop):
        from . import model as model_file
        from .features import torch_module
        progress("Reading the detector", 0, 1)
        return model_file.load(torch_module(), path)
    return job


class FindObjectsWindow(QWidget):
    """See the module. ``project_getter()`` the project; ``path_getter()``
    the project file's path, or None unsaved; ``groups`` the Layers tree's
    groups (Groups: their rows, a group's images - ImageData - and the one
    selected there)."""

    open_review = pyqtSignal(str)                  # the proposals file
    closed = pyqtSignal()

    def __init__(self, project_getter, path_getter, groups: Groups,
                 parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Find Objects")
        self._project = project_getter
        self._path = path_getter
        self._groups = groups
        self._group: "GroupRow | None" = None   # the Group drop-down's
        self._worker: Worker | None = None
        self._job_kind = ""
        self._job_target = None         # a run's: (proposals file, images)
        self._closing = False
        self._model = None              # model.Model
        self._model_for = None          # the project path it was read for
        self._torch_reason = None       # why training cannot run, or None
        self._torch_known = False
        self._probing = False
        self._second_look = True        # the Second look drop-down's
        self._views = VIEW_CHOICES[0][0]
        self._set_fault = ""            # what is wrong with the training set
        self._class_pressed = None      # a class row's tick when pressed
        self.card_state = UNTRAINED
        # The height (_fit_to_contents, _fit_height): fitted when it first
        # shows; the steps all in view, so kept as they grow, unless the
        # user made the window shorter than they are.
        self._fitted = False
        self._fitting = False
        self._in_view = True
        self._fit_pending = False
        self._least_width = 0
        self._build()
        self._restore()
        self._start_group()
        self._probe = QTimer(self)
        self._probe.setInterval(200)
        self._probe.timeout.connect(self._poll_torch)
        self._poll_torch()

    # -- layout ---------------------------------------------------------------

    def _name(self, text: str) -> QLabel:
        """A row's name, as wide as the widest, so that the three steps'
        boxes line up."""
        label = QLabel(text)
        label.setMinimumWidth(self._name_width)
        return label

    def _muted(self, label: QLabel) -> QLabel:
        label.setStyleSheet(f"color: {self._muted_colour};")
        return label

    def _wrapped(self, text: str = "", muted: bool = False) -> QLabel:
        """Text wrapped to the room there is. Its least height is a line:
        Qt's own least is the text wrapped at a narrow width, lines taller
        than it is beside the boxes, which left gaps under it (the steps'
        pane gives them the height their text takes; _fit_height grows the
        window when the foot's is cut short)."""
        label = WrappedLabel(text)
        label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setMinimumHeight(label.fontMetrics().height())
        return self._muted(label) if muted else label

    def _step(self, layout: QVBoxLayout, title: str):
        """A step's heading: "1  What to look for", bold, a rule after."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        label = QLabel(title)
        font = QFont(label.font())
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.08)
        label.setFont(font)
        row.addWidget(label)
        rule = QFrame()
        rule.setFrameShape(QFrame.HLine)
        rule.setFrameShadow(QFrame.Sunken)
        row.addWidget(rule, 1)
        layout.addLayout(row)

    def _panel_form(self) -> "tuple[QWidget, QFormLayout]":
        """A panel's boxes: names in a column, what they set beside them."""
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(10, 8, 10, 8)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return content, form

    def _boxed(self, spin, after: str) -> QHBoxLayout:
        """A box and the words that follow it; a panel's boxes one width."""
        spin.setMinimumWidth(self.fontMetrics().horizontalAdvance("0") * 12)
        row = QHBoxLayout()
        row.addWidget(spin)
        row.addWidget(QLabel(after))
        row.addStretch(1)
        return row

    @staticmethod
    def _named(row: QHBoxLayout, name: str, drop: "DropButton"):
        """A drop-down in a step's row, its name before it."""
        label = QLabel(name)
        label.setBuddy(drop)
        row.addWidget(label)
        row.addWidget(drop)

    def _build(self):
        self._muted_colour = muted_colour(self)
        self._name_width = self.fontMetrics().horizontalAdvance(
            "Hard negatives") + 12
        self._panel_width = self.fontMetrics().horizontalAdvance("0") * 58
        # The steps in a pane that scrolls, its bar at the window's edge;
        # the foot under it stays.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        margin = self.style().pixelMetric(QStyle.PM_LayoutLeftMargin)
        self.steps = QWidget()
        layout = QVBoxLayout(self.steps)
        layout.setContentsMargins(margin, margin, margin, margin // 2)
        layout.setSpacing(6)
        self.torch_label = self._wrapped("Looking for PyTorch...", muted=True)
        layout.addWidget(self.torch_label)

        # 1 -- what to look for ---------------------------------------------
        self._step(layout, "1   What to look for")
        row = QHBoxLayout()
        self.square_drop = DropButton(field=True)
        self.square_drop.setToolTip(
            "The square of ground the detector looks at, and the snippet\n"
            "size it is resampled to.")
        self.square_drop.setMenu(self._build_square())
        self._named(row, "Square", self.square_drop)
        row.addSpacing(10)
        self.classes_drop = DropButton(field=True)
        self.classes_drop.setToolTip(
            "The classes it learns. A class needs "
            f"{session.MIN_LABELS} labels; untick one to leave it out.")
        self.classes_drop.setMenu(self._build_classes())
        self._named(row, "Classes", self.classes_drop)
        row.addSpacing(10)
        self.look_drop = DropButton(field=True)
        self.look_drop.setToolTip(
            "Name each proposal's class again from its own snippet,\n"
            "enlarged - better at telling classes apart - and the turns\n"
            "of a snippet it learns from and looks at.")
        self.look_drop.setMenu(self._build_look())
        self._named(row, "Second look", self.look_drop)
        row.addStretch(1)
        layout.addLayout(row)

        # 2 -- train the detector -------------------------------------------
        self._step(layout, "2   Train the detector")
        layout.addWidget(self._build_card())
        train_row = QHBoxLayout()
        self.train_button = QPushButton("Train")
        make_primary(self.train_button)
        self.train_button.setToolTip(
            "Bring the training set up to date with the project's labels and\n"
            "learn from it. An image with any label counts as fully labelled:\n"
            "everything away from its labels is a hard negative.")
        self.train_button.clicked.connect(self.train)
        train_row.addWidget(self.train_button)
        self.weights_drop = DropButton("Weights")
        self.weights_drop.setToolTip(
            "Use a detector saved before, or keep this one in a file.")
        self.weights_drop.setMenu(self._build_weights())
        train_row.addWidget(self.weights_drop)
        self.set_drop = DropButton("Training set")
        self.set_drop.setToolTip(
            "The file the snippets it learns from are kept in.")
        self.set_drop.setMenu(self._build_set())
        train_row.addWidget(self.set_drop)
        self.options_drop = DropButton("Options")
        self.options_drop.setToolTip(
            "How it learns from the training set: the split, the hard\n"
            "negatives, the batch, the epochs and the mining rounds.")
        self.options_drop.setMenu(self._build_options())
        train_row.addWidget(self.options_drop)
        train_row.addStretch(1)
        layout.addLayout(train_row)
        self.train_line = self._wrapped(muted=True)
        layout.addWidget(self.train_line)

        # 3 -- find objects --------------------------------------------------
        self._step(layout, "3   Find objects")
        find_row = QHBoxLayout()
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.05, 0.99)
        self.threshold.setSingleStep(0.05)
        self.threshold.setDecimals(2)
        self.threshold.setKeyboardTracking(False)
        self.threshold.setToolTip(
            "Propose a place where the detector is at least this sure\n"
            "something is there. Lower finds more, with more false alarms.")
        name = QLabel("Propose at")
        name.setBuddy(self.threshold)
        find_row.addWidget(name)
        find_row.addWidget(self.threshold)
        # Said where the row has the room (_fit_find_row).
        self.sure_words = self._muted(QLabel("sure or more"))
        find_row.addWidget(self.sure_words)
        find_row.addSpacing(10)
        # A path is cut in its middle: its end says which group it is.
        self.group_drop = DropButton(NO_GROUP, field=True,
                                     elide=Qt.ElideMiddle)
        self.group_drop.setMenu(self._build_group())
        self._named(find_row, "Group", self.group_drop)
        find_row.addSpacing(4)
        self.find_button = QPushButton("Find Objects")
        make_primary(self.find_button)
        self.find_button.clicked.connect(self.run_group)
        find_row.addWidget(self.find_button)
        self.review_button = QPushButton("Open in Model Review")
        self.review_button.setToolTip(
            "The proposals file beside the project, every run's proposals\n"
            "with what was said of them.")
        self.review_button.clicked.connect(self.open_in_review)
        find_row.addWidget(self.review_button)
        find_row.addStretch(1)
        self._find_row = find_row
        layout.addLayout(find_row)
        # Spare height below, not spread between the rows above.
        layout.addStretch(1)
        self.body = StepsArea(self.steps)
        self.steps.installEventFilter(self)
        outer.addWidget(self.body, 1)

        # The work: its bar with Stop at the end, what it said, Close.
        rule = QFrame()
        rule.setFrameShape(QFrame.HLine)
        rule.setFrameShadow(QFrame.Sunken)
        outer.addWidget(rule)
        layout = QVBoxLayout()
        layout.setContentsMargins(margin, margin // 2, margin, margin)
        layout.setSpacing(6)
        outer.addLayout(layout)
        work = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m")
        self.progress.setTextVisible(False)
        work.addWidget(self.progress, 1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        work.addWidget(self.stop_button)
        layout.addLayout(work)
        self.status = self._wrapped()
        layout.addWidget(self.status)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.close_button)
        layout.addLayout(bottom)
        self.resize(620, 480)

    # -- what the drop-downs open -----------------------------------------------

    def _build_square(self) -> Panel:
        """Square: the side of the square of ground, the snippet size, and
        what the two come to on the labelled images."""
        content, form = self._panel_form()
        self.metres = QDoubleSpinBox()
        self.metres.setRange(0.5, 100000.0)
        self.metres.setDecimals(1)
        self.metres.setSuffix(" m")
        self.metres.setKeyboardTracking(False)
        self.metres.setToolTip(
            "The side of the square of ground the detector looks at. About\n"
            "one and a half times your largest object's length suits it.")
        form.addRow("Ground", self._boxed(self.metres, "a side"))
        self.pixels = QSpinBox()
        self.pixels.setRange(32, 512)
        self.pixels.setSingleStep(4)
        self.pixels.setSuffix(" px")
        self.pixels.setKeyboardTracking(False)
        self.pixels.setToolTip(
            "The square is cut from the original pixels and resampled to\n"
            "this many pixels a side. Larger finds better and takes longer:\n"
            "an object should come out at 60 px or more.")
        form.addRow("Resampled to", self._boxed(self.pixels, "a side"))
        self.hint = self._wrapped(muted=True)
        form.addRow(self.hint)
        for spin in (self.metres, self.pixels):
            spin.valueChanged.connect(lambda _v: self._on_square())
        return Panel(content, self.square_drop, self._panel_width,
                     first=self.metres)

    def _build_classes(self) -> Panel:
        """Classes: a tick box a class, those short of labels greyed."""
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(10, 8, 10, 8)
        self.classes = QListWidget()
        self.classes.itemChanged.connect(lambda _item: self._on_classes())
        # A press anywhere on a row ticks it, not only one on its box.
        self.classes.itemPressed.connect(self._class_pressed_at)
        self.classes.itemClicked.connect(self._class_clicked)
        box.addWidget(self.classes)
        box.addWidget(self._wrapped(
            f"A class is learnt once it has {session.MIN_LABELS} labels. "
            "Untick one to leave it out.", muted=True))
        return Panel(content, self.classes_drop, self._panel_width * 2 // 3)

    def _build_group(self) -> Panel:
        """Group: the Layers tree's groups, one to choose - by a press on
        its row, or the arrow keys and Enter. Filled as it opens: the tree
        may have changed since."""
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(10, 8, 10, 8)
        self.groups = GroupList()
        self.groups.itemClicked.connect(
            lambda item, _column: self._group_picked(item))
        self.groups.itemActivated.connect(
            lambda item, _column: self._group_picked(item))
        box.addWidget(self.groups)
        box.addWidget(self._wrapped(
            "The groups of the Layers panel. A run looks at every image of "
            "the group, and of the groups in it, that is not fully "
            "labelled.", muted=True))
        return Panel(content, self.group_drop, self._panel_width * 3 // 4,
                     first=self.groups, fill=self._fill_groups)

    def _build_look(self) -> Panel:
        """Second look: off, or the views it learns from and looks at."""
        note = QWidget()
        box = QVBoxLayout(note)
        box.setContentsMargins(10, 8, 10, 6)
        box.addWidget(self._wrapped(
            "Name each proposal's class again from its own snippet, "
            "enlarged: better at telling classes apart. It learns from, and "
            "looks at, these turns of a snippet.", muted=True))
        menu = Panel(note, self.look_drop, self._panel_width * 2 // 3,
                     boxes=False)
        menu.addSeparator()
        group = QActionGroup(menu)
        self.look_actions = {}          # views, 0 for off -> its action
        for views, text in ((0, "Off"),) + tuple(
                (n, f"{_plural(n, 'view')} - {what}")
                for n, what in VIEW_CHOICES):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setData(views)
            group.addAction(action)
            self.look_actions[views] = action
        group.triggered.connect(
            lambda action: self.set_second_look(bool(action.data()),
                                                action.data() or None))
        return menu

    def _build_weights(self) -> QMenu:
        menu = QMenu(self.weights_drop)
        menu.setToolTipsVisible(True)
        self.load_weights_action = menu.addAction("Load Weights...")
        self.load_weights_action.setToolTip(
            "Use a detector saved before, without training: it is kept\n"
            "beside the project in place of the one there.")
        self.load_weights_action.triggered.connect(
            lambda _on: self.load_weights())
        self.save_weights_action = menu.addAction("Save Weights...")
        self.save_weights_action.setToolTip(
            "Keep the trained detector in a file of your choosing, to load\n"
            "into this or another project later.")
        self.save_weights_action.triggered.connect(
            lambda _on: self.save_weights())
        return menu

    def _build_set(self) -> Panel:
        """Training set: the file's name and what it holds, then what can
        be done with it."""
        note = QWidget()
        box = QVBoxLayout(note)
        box.setContentsMargins(10, 8, 10, 6)
        box.setSpacing(2)
        self.set_name = QLabel("")
        bold = QFont(self.set_name.font())
        bold.setBold(True)
        self.set_name.setFont(bold)
        box.addWidget(self.set_name)
        self.set_label = self._wrapped(muted=True)
        box.addWidget(self.set_label)
        menu = Panel(note, self.set_drop, self._panel_width, boxes=False)
        menu.addSeparator()
        self.choose_set_action = menu.addAction("Choose...")
        self.choose_set_action.setToolTip(
            "Keep the training set in another file, or add to one made\n"
            "before. A file holds snippets of one square and size.")
        self.choose_set_action.triggered.connect(
            lambda _on: self.choose_training_set())
        self.default_set_action = menu.addAction("Use the Default")
        self.default_set_action.setToolTip(
            "The training set beside the project for the square set above.")
        self.default_set_action.triggered.connect(
            lambda _on: self.default_training_set())
        self.update_action = menu.addAction("Update Now")
        self.update_action.setToolTip(
            "Cut the snippets of the labels added since, and of the ground\n"
            "round them, without training (Train does this first).")
        self.update_action.triggered.connect(
            lambda _on: self.update_training_set())
        return menu

    def _build_options(self) -> Panel:
        """Options: how it learns from the training set."""
        content, form = self._panel_form()
        split = QHBoxLayout()
        self.train_share = QSpinBox()
        self.train_share.setRange(1, 100)
        self.train_share.setSuffix(" % train")
        self.validate_share = QSpinBox()
        self.validate_share.setRange(0, 99)
        self.validate_share.setSuffix(" % validate")
        for spin in (self.train_share, self.validate_share):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda _v: self._show_test_share())
        self.test_share = QLabel("")
        split.addWidget(self.train_share)
        split.addWidget(self.validate_share)
        split.addWidget(self.test_share)
        split.addStretch(1)
        tip = ("Each new snippet goes to train, validate or test at random,\n"
               "each class near these shares; a linked object's views stay\n"
               "together. It learns on train, keeps the epoch best on\n"
               "validate, and is scored on test. Rows keep their split.")
        for widget in (self.train_share, self.validate_share,
                       self.test_share):
            widget.setToolTip(tip)
        form.addRow(self._name("Split"), split)

        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(1.0, 100.0)
        self.ratio.setDecimals(0)
        self.ratio.setSuffix(" x")
        self.ratio.setToolTip(
            "Hard negatives - ground away from the labels on fully labelled\n"
            "images, ignored proposals, and its own mistakes - at most this\n"
            "many times the labels, in each split.")
        form.addRow(self._name("Hard negatives"),
                    self._boxed(self.ratio, "the labels at most"))
        self.batch = QSpinBox()
        self.batch.setRange(8, 4096)
        self.batch.setToolTip("Snippets in each step of learning.")
        form.addRow(self._name("Batch"),
                    self._boxed(self.batch, "snippets a step"))
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setToolTip(
            "Passes over the training split at most: it stops sooner when\n"
            f"the validation loss has not improved for {PATIENCE} passes,\n"
            "and keeps the best pass.")
        form.addRow(self._name("Epochs"), self._boxed(self.epochs, "at most"))
        self.mining = QSpinBox()
        self.mining.setRange(0, 5)
        self.mining.setToolTip(
            "After learning, look at fully labelled images for places it is\n"
            "sure of away from every label - its mistakes - add them to the\n"
            "training set as hard negatives and learn again; this many times.")
        form.addRow(self._name("Mining"),
                    self._boxed(self.mining, "rounds of looking for its own "
                                             "mistakes"))
        for spin in (self.train_share, self.validate_share, self.ratio,
                     self.batch, self.epochs, self.mining):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda _v: self._on_options())
        return Panel(content, self.options_drop, first=self.train_share)

    def _build_card(self) -> QFrame:
        """The detector's card: a dot and a word for where it stands, when
        and on what it was trained, what to do next, and its test-split
        figures (filled by _show_model); By class opens the same for each
        class."""
        self.card = QFrame()
        self.card.setObjectName("detectorCard")
        self.card.setStyleSheet(
            "QFrame#detectorCard { background: palette(base); "
            "border: 1px solid palette(mid); border-radius: 6px; }")
        box = QVBoxLayout(self.card)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.card_dot = QLabel()
        head.addWidget(self.card_dot)
        self.card_headline = QLabel()
        bold = QFont(self.card_headline.font())
        bold.setBold(True)
        self.card_headline.setFont(bold)
        head.addWidget(self.card_headline)
        self.card_when = self._muted(QLabel())
        head.addWidget(self.card_when)
        head.addStretch(1)
        box.addLayout(head)
        self.card_details = self._wrapped()
        box.addWidget(self.card_details)
        self.card_note = self._wrapped()
        box.addWidget(self.card_note)
        self.card_scored_on = self._wrapped(muted=True)
        box.addWidget(self.card_scored_on)
        scores = QHBoxLayout()
        scores.setSpacing(14)
        self.figures = QGridLayout()
        self.figures.setHorizontalSpacing(14)
        self.figures.setVerticalSpacing(0)
        scores.addLayout(self.figures, 1)
        self.by_class_drop = DropButton("By class")
        self.by_class_drop.setToolTip(
            "Each class's labels in the test split, the share of them it\n"
            "found, and the share of what it proposed that was right.")
        table = QWidget()
        self.per_class = QGridLayout(table)
        self.per_class.setContentsMargins(10, 8, 10, 8)
        self.per_class.setHorizontalSpacing(18)
        self.per_class.setVerticalSpacing(3)
        self.by_class_drop.setMenu(Panel(table, self.by_class_drop,
                                         boxes=False))
        scores.addWidget(self.by_class_drop, 0, Qt.AlignBottom)
        box.addLayout(scores)
        return self.card

    # -- settings ---------------------------------------------------------------

    def settings(self) -> session.Settings:
        left_out = [self.classes.item(i).data(Qt.UserRole)
                    for i in range(self.classes.count())
                    if self.classes.item(i).flags() & Qt.ItemIsEnabled
                    and self.classes.item(i).checkState() != Qt.Checked]
        stored = self._stored_settings()
        # A class not in the list now keeps the user's choice for later.
        shown = {self.classes.item(i).data(Qt.UserRole)
                 for i in range(self.classes.count())}
        left_out += [name for name in stored.left_out if name not in shown]
        train_share = self.train_share.value()
        validate_share = min(self.validate_share.value(), 100 - train_share)
        return session.Settings(
            metres=self.metres.value(), pixels=self.pixels.value(),
            left_out=sorted(set(left_out)),
            split=[train_share, validate_share,
                   100 - train_share - validate_share],
            ratio=self.ratio.value(), batch=self.batch.value(),
            epochs=self.epochs.value(), mining=self.mining.value(),
            second_look=self._second_look, views=self._views,
            threshold=self.threshold.value(), seed=stored.seed)

    def _stored_settings(self) -> session.Settings:
        text = app_settings().value(_SETTINGS_KEY, "")
        try:
            return session.Settings.from_dict(json.loads(str(text))) \
                if text else session.Settings()
        except (TypeError, ValueError):
            return session.Settings()

    def _restore(self):
        stored = self._stored_settings()
        self.metres.setValue(stored.metres)
        self.pixels.setValue(stored.pixels)
        self.set_second_look(stored.second_look, stored.views)
        self.train_share.setValue(stored.split[0])
        self.validate_share.setValue(stored.split[1])
        self._show_test_share()
        self.ratio.setValue(stored.ratio)
        self.batch.setValue(stored.batch)
        self.epochs.setValue(stored.epochs)
        self.mining.setValue(stored.mining)
        self.threshold.setValue(stored.threshold)
        self._show_square()
        self._show_train_line()

    def save_settings(self):
        app_settings().setValue(_SETTINGS_KEY,
                                json.dumps(self.settings().to_dict()))

    def second_look(self) -> bool:
        return self._second_look

    def views(self) -> int:
        return self._views

    def set_second_look(self, on: bool, views: "int | None" = None):
        """The Second look drop-down's choice: off, or on at ``views``
        (those it had, when None - off keeps them for the next time it is
        on; the first choice, when it is not one of them)."""
        if views is not None:
            self._views = views if views in dict(VIEW_CHOICES) \
                else VIEW_CHOICES[0][0]
        self._second_look = bool(on)
        self.look_actions[self._views if self._second_look else 0] \
            .setChecked(True)
        self.look_drop.setText(look_text(self._second_look, self._views))
        self._show_model()

    def _show_test_share(self):
        self.validate_share.setMaximum(100 - self.train_share.value())
        test = 100 - self.train_share.value() - self.validate_share.value()
        self.test_share.setText(f"{test} % test")

    # -- the training set ---------------------------------------------------------

    def _chosen_sets(self) -> dict:
        """project path -> the training set file the user chose for it."""
        try:
            data = json.loads(str(app_settings().value(_SETS_KEY, "") or "{}"))
        except (TypeError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _choose_set(self, project_path: str, set_path: "str | None"):
        chosen = self._chosen_sets()
        if set_path:
            chosen[project_path] = set_path
        else:
            chosen.pop(project_path, None)
        app_settings().setValue(_SETS_KEY, json.dumps(chosen))

    def training_set_path(self) -> "Path | None":
        """The file the training set is kept in: the one chosen for the
        project, else the default beside it for the square set."""
        project = self._project_path()
        if project is None:
            return None
        chosen = self._chosen_sets().get(project)
        if chosen:
            return Path(chosen)
        return trainingset.default_path(project, self.metres.value(),
                                        self.pixels.value())

    def _show_set(self):
        text, fault = self._set_text()
        self.set_label.setText(text)
        self.set_label.setStyleSheet(
            f"color: {AMBER if fault else self._muted_colour};")
        # A fault is said under the buttons, not left inside the drop-down.
        self._set_fault = text if fault else ""
        self._show_train_line()

    def _show_train_line(self):
        """The line under Train: the training set's file and the options
        in use; in amber, what is wrong with the file."""
        self.train_line.setText(train_line(self.set_name.text(),
                                           self._set_fault, self.settings()))
        self.train_line.setStyleSheet(
            f"color: {AMBER if self._set_fault else self._muted_colour};")

    def _set_text(self) -> tuple:
        """The training set's line, and whether it is a fault: the file is
        not a training set, or holds another square."""
        path = self.training_set_path()
        if path is None:
            self.set_name.setText("")
            return "", False
        chosen = bool(self._chosen_sets().get(self._project_path()))
        self.set_name.setText(path.name + ("" if chosen else " (default)"))
        self.set_name.setToolTip(str(path))
        info = trainingset.describe_file(path)
        if info is None:
            if path.exists() and path.stat().st_size:
                return "Not a training set: choose another file.", True
            return ("Not made yet: Train or Update cuts the snippets into "
                    "it.", False)
        if (abs(info["metres"] - self.metres.value()) > 1e-6
                or info["pixels"] != self.pixels.value()):
            return (f"It holds {info['metres']:g} m squares at "
                    f"{info['pixels']} px, not the square set above: set the "
                    f"square back, or choose another file.", True)
        return describe_held(info), False

    def choose_training_set(self):
        project = self._project_path()
        if project is None:
            return
        current = self.training_set_path()
        picked = self._ask_set_path(str(current) if current else "")
        if not picked:
            return
        info = trainingset.describe_file(picked)
        if info is None and Path(picked).exists() and \
                Path(picked).stat().st_size:
            self.status.setText(f"{Path(picked).name} is not a training set "
                                "(an HDF5 export is added to only by Export).")
            return
        self._choose_set(project, str(picked))
        if info is not None:
            # A file made before decides the square.
            self.metres.setValue(info["metres"])
            self.pixels.setValue(info["pixels"])
        self._show_set()
        self._show_model()
        self._enable()

    def default_training_set(self):
        project = self._project_path()
        if project is None:
            return
        self._choose_set(project, None)
        self._show_set()
        self._enable()

    def _ask_set_path(self, start: str) -> str:
        path, _ = QFileDialog.getSaveFileName(
            self, "Training Set", start, "Training sets (*.h5)",
            options=QFileDialog.DontConfirmOverwrite)
        return path

    def _ask_save_weights(self, start: str) -> str:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Weights", start, "Detector weights (*.h5)")
        return path

    def _ask_load_weights(self, start: str) -> str:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Weights", start,
            "Detector weights (*.h5 *.pt);;All files (*)")
        return path

    # -- what the project says -------------------------------------------------

    def _project_path(self) -> "str | None":
        path = self._path()
        return str(path) if path else None

    def _notes(self):
        project, path = self._project(), self._project_path()
        if path is None:
            return detections.Notes()
        return detections.read_notes(
            detections.proposals_path(path),
            [image.path for image in project.images.values()])

    def refresh(self):
        """The classes, the hint and the detector's state, from the
        project as it is now: on showing, on activation, and when the
        main window says the project changed."""
        if self._closing:
            return
        self._fill_classes()
        self._show_hint()
        self._check_group()
        path = self._project_path()
        if path != self._model_for:
            self._forget_model()
            self._model_for = path
            kept = detections.kept_detector(path) if path else None
            if kept is not None:
                self._load_model(kept)
        self._show_set()
        self._show_model()
        self._enable()

    def _on_square(self):
        self._show_square()
        self._show_hint()
        self._show_set()
        self._show_model()

    def _show_square(self):
        self.square_drop.setText(square_text(self.metres.value(),
                                             self.pixels.value()))

    def _on_options(self):
        """A training option changed: the line that says them, and the
        card (the options are part of what a detector was trained with)."""
        self._show_train_line()
        self._show_model()

    def _on_classes(self):
        """A class ticked or left out."""
        self._show_classes()
        self._show_model()

    def _show_classes(self):
        rows = [self.classes.item(i) for i in range(self.classes.count())]
        teachable = [item for item in rows
                     if item.flags() & Qt.ItemIsUserCheckable]
        self.classes_drop.setText(classes_text(
            [item.data(Qt.UserRole) for item in teachable
             if item.checkState() == Qt.Checked], len(teachable)))

    def _class_pressed_at(self, item):
        self._class_pressed = (item.data(Qt.UserRole), item.checkState())

    def _class_clicked(self, item):
        """A row pressed and let go: ticked or unticked, unless the press
        was on its box, which has done so already."""
        pressed, self._class_pressed = self._class_pressed, None
        if (pressed == (item.data(Qt.UserRole), item.checkState())
                and item.flags() & Qt.ItemIsUserCheckable):
            item.setCheckState(Qt.Unchecked
                               if item.checkState() == Qt.Checked
                               else Qt.Checked)

    def _fill_classes(self):
        project = self._project()
        settings = self._stored_settings() if not self.classes.count() \
            else self.settings()
        counts = session.class_counts(project)
        order = list(project.classes) + sorted(set(counts)
                                               - set(project.classes))
        self.classes.blockSignals(True)
        self.classes.clear()
        for name in order:
            n = counts.get(name, 0)
            item = QListWidgetItem(f"{name} ({n} label{'' if n == 1 else 's'})")
            item.setData(Qt.UserRole, name)
            if n >= session.MIN_LABELS:
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked if name in settings.left_out
                                   else Qt.Checked)
            else:
                item.setFlags(Qt.NoItemFlags)
                item.setText(f"{name} ({n} label{'' if n == 1 else 's'}; "
                             f"needs {session.MIN_LABELS})")
            self.classes.addItem(item)
        if not order:
            item = QListWidgetItem("No labels yet.")
            item.setFlags(Qt.NoItemFlags)
            self.classes.addItem(item)
        self.classes.blockSignals(False)
        # As tall as its rows, up to CLASS_ROWS of them; more scroll.
        rows = min(CLASS_ROWS, self.classes.count())
        self.classes.setFixedHeight(
            rows * self.classes.sizeHintForRow(0)
            + 2 * self.classes.frameWidth() + 2)
        self._show_classes()

    # -- the group to look in ---------------------------------------------------

    def group(self) -> str:
        """The chosen group's path in the Layers tree; "" with none."""
        return self._group.path if self._group is not None else ""

    def set_group(self, path: str, rows: "list | None" = None) -> bool:
        """Choose the group at a tree path. False - and none chosen - when
        the tree has no such group, or it holds no images."""
        if rows is None:
            rows = self._groups.rows()
        row = next((row for row in rows if row.path == path and row.images),
                   None)
        self._show_group(row)
        return row is not None

    def _start_group(self):
        """What the drop-down opens at: the group selected in the Layers
        panel - what a run looked in before there was a list - or the
        tree's only group; else none, to be chosen."""
        rows = [row for row in self._groups.rows() if row.images]
        selected = self._groups.selected()
        row = next((row for row in rows if row.path == selected), None)
        if row is None and len(rows) == 1:
            row = rows[0]
        self._show_group(row)

    def _check_group(self, rows: "list | None" = None):
        """The tree may have changed under the choice: a group renamed,
        moved or removed is not chosen any more; one still there has the
        images it has now."""
        if self._group is not None:
            self.set_group(self._group.path, rows)

    def _show_group(self, row: "GroupRow | None"):
        self._group = row
        self.group_drop.setText(group_text(row))
        if row is None:
            self.group_drop.setToolTip(
                "The group of the Layers panel to look in.")
            self.find_button.setToolTip(
                "Choose the group to look in first, in Group.")
        else:
            self.group_drop.setToolTip(
                f"{row.path}\n{images_text(row.images)}, those of the "
                "groups in it included.")
            self.find_button.setToolTip(
                f"Look at every image of {row.name} that is not fully\n"
                "labelled, then open the proposals in Model Review.")
        self._enable()

    def _fill_groups(self):
        """The list, from the tree as it is now: a group under the group
        it is in, its images beside it; one with none greyed. The chosen
        one is where the keys start."""
        rows = self._groups.rows()
        self._check_group(rows)
        muted = QColor(self._muted_colour)
        tree = self.groups
        tree.clear()
        above, chosen = [], None            # the item at each depth
        for row in rows:
            del above[row.depth:]
            item = QTreeWidgetItem([row.name, images_text(row.images)])
            item.setData(0, Qt.UserRole, row.path)
            item.setToolTip(0, row.path)
            item.setToolTip(1, row.path)
            item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
            item.setForeground(1, muted)
            if not row.images:
                item.setFlags(Qt.NoItemFlags)
            if above:
                above[-1].addChild(item)
            else:
                tree.addTopLevelItem(item)
            above.append(item)
            if self._group is not None and row.path == self._group.path:
                chosen = item
        if not rows:
            item = QTreeWidgetItem(["No groups in the Layers panel yet."])
            item.setFlags(Qt.NoItemFlags)
            tree.addTopLevelItem(item)
            item.setFirstColumnSpanned(True)    # once it is in the tree
        tree.expandAll()
        # As tall as its rows, up to GROUP_ROWS of them; more scroll.
        shown = min(GROUP_ROWS, max(len(rows), 1))
        tree.setFixedHeight(shown * tree.sizeHintForRow(0)
                            + 2 * tree.frameWidth() + 2)
        if chosen is not None:          # marked, and brought into sight
            tree.setCurrentItem(chosen)

    def _group_picked(self, item: QTreeWidgetItem):
        """A row pressed, or Enter on it: that group, and the list shut."""
        path = item.data(0, Qt.UserRole)
        if not path or not (item.flags() & Qt.ItemIsEnabled):
            return
        self.set_group(path)
        self.group_drop.menu().close()

    def _show_hint(self):
        """What the square is on these images, and what the labels'
        measured lengths suggest for it."""
        project = self._project()
        sizes, lengths = [], []
        for image in project.images.values():
            if not image.labels:
                continue
            per = metres_per_pixel(image)
            if per is not None:
                sizes.append(per[0])
            lengths += [label.length_m for label in image.labels
                        if getattr(label, "length_m", None)]
        parts = []
        metres, pixels = self.metres.value(), self.pixels.value()
        if sizes:
            mpp = statistics.median(sizes)
            original = metres / mpp
            parts.append(f"On the labelled images ({mpp:.2f} m a pixel) the "
                         f"square is about {original:.0f} original pixels, "
                         f"{'enlarged' if pixels > original else 'shrunk'} "
                         f"to {pixels}.")
        if lengths:
            length = statistics.median(lengths)
            parts.append(f"Measured labels are about {length:.1f} m long: "
                         f"a square of {1.5 * length:.0f} m suits them, and "
                         f"one comes out at {length / metres * pixels:.0f} px.")
        self.hint.setText(" ".join(parts))

    def _forget_model(self):
        self._model = None

    def _show_model(self):
        """The detector's card, from the detector read or trained and the
        project as it is now."""
        saved = self._project_path() is not None
        changed = False
        if self._model is not None:
            try:
                changed = self._labels_changed()
            except Exception:  # noqa: BLE001 - a fault reads as changed
                changed = True
        self._fill_card(detector_card(self._model, saved, changed))

    def card_figures(self) -> list:
        """(name, value) of each figure the card shows, left to right."""
        shown = []
        for column in range(self.figures.columnCount()):
            name = self.figures.itemAtPosition(0, column)
            value = self.figures.itemAtPosition(1, column)
            if name is not None and value is not None:
                shown.append((name.widget().text(), value.widget().text()))
        return shown

    def _fill_card(self, card: DetectorCard):
        self.card_state = card.state
        colour = {TRAINED: GREEN, OUT_OF_DATE: AMBER}.get(
            card.state, self._muted_colour)
        self.card_dot.setPixmap(dot_pixmap(colour))
        self.card_headline.setText(card.headline)
        self.card_when.setText(card.when)
        for label, text in ((self.card_details, card.details),
                            (self.card_note, card.note),
                            (self.card_scored_on, card.scored_on)):
            label.setText(text)
            label.setVisible(bool(text))
        self.card_details.setToolTip(card.class_names)
        self.card_note.setStyleSheet(
            f"color: {AMBER if card.state == OUT_OF_DATE else self._muted_colour};")
        _clear(self.figures)
        value_font = QFont(self.font())
        value_font.setBold(True)
        value_font.setPointSizeF(value_font.pointSizeF() * 1.35)
        for column, (name, value) in enumerate(card.figures):
            tip = FIGURE_TIPS.get(name, "")
            caption = self._muted(QLabel(name))
            caption.setToolTip(tip)
            shown = QLabel(value)
            shown.setFont(value_font)
            shown.setToolTip(tip)
            self.figures.addWidget(caption, 0, column)
            self.figures.addWidget(shown, 1, column)
        if card.figures:
            self.figures.setColumnStretch(len(card.figures), 1)
        # Each class's figures, behind By class: the card stays as tall
        # however many classes there are.
        _clear(self.per_class)
        self.by_class_drop.setVisible(bool(card.classes))
        if card.classes:
            for column, heading in enumerate(("Class", "Test labels", "Found",
                                              "Precision")):
                self.per_class.addWidget(self._muted(QLabel(heading)), 0,
                                         column)
            for row, values in enumerate(card.classes, start=1):
                for column, value in enumerate(values):
                    self.per_class.addWidget(QLabel(value), row, column)

    def _labels_changed(self) -> bool:
        if self._model is None:
            return False
        settings = self.settings()
        project = self._project()
        notes = self._notes()
        classes = session.taught_classes(project, settings, notes)
        facts = update.project_facts(project, settings.spec(), notes)
        return session.signature(facts, settings, classes) \
            != self._model.signature

    def _poll_torch(self):
        """Whether training can run: PyTorch looked for on a thread (the
        import takes seconds), the answer shown when it is in."""
        from ..model_review import learner
        found = learner.checked()
        if found is None and not self._probing:
            self._probing = True
            if learner.probe_in_background() is None:
                found = learner.available()     # frozen, or no torch at all
        if found is None:
            if not self._probe.isActive():
                self._probe.start()
            return
        self._probe.stop()
        device, text = found
        self._torch_reason = text if device is None else None
        self._torch_known = True
        self.torch_label.setText(text)
        self.torch_label.setStyleSheet(
            f"color: {self._muted_colour if device is not None else AMBER};")
        self._enable()
        # A detector beside the project waits for PyTorch to be read.
        path = self._project_path()
        kept = detections.kept_detector(path) if path else None
        if (device is not None and self._model is None and kept is not None
                and path == self._model_for and not self._closing):
            self._load_model(kept)

    def _enable(self):
        busy = self._worker is not None
        ready = (self._torch_known and self._torch_reason is None
                 and self._project_path() is not None)
        trained = self._model is not None
        self.train_button.setEnabled(ready and not busy)
        self.update_action.setEnabled(ready and not busy)
        self.save_weights_action.setEnabled(ready and trained and not busy)
        self.load_weights_action.setEnabled(ready and not busy)
        project = self._project_path() is not None
        self.choose_set_action.setEnabled(project and not busy)
        self.default_set_action.setEnabled(
            project and not busy
            and bool(self._chosen_sets().get(self._project_path())))
        self.find_button.setEnabled(ready and trained and not busy
                                    and self._group is not None)
        self.review_button.setEnabled(
            self._project_path() is not None and detections.proposals_path(
                self._project_path()).exists())
        # The drop-downs open while it works, to be read; what they hold
        # is not to be changed until it is done.
        for widget in (self.metres, self.pixels, self.classes,
                       self.train_share, self.validate_share, self.ratio,
                       self.batch, self.epochs, self.mining):
            widget.setEnabled(not busy)
        for action in self.look_actions.values():
            action.setEnabled(not busy)
        self.stop_button.setEnabled(self._worker is not None)

    # -- the work ---------------------------------------------------------------

    def busy(self) -> bool:
        return self._worker is not None

    def _start(self, kind: str, job, done):
        if self._worker is not None:
            return False
        worker = Worker(job, self)
        worker.progress.connect(self._on_progress)
        worker.done.connect(done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker, self._job_kind = worker, kind
        self.progress.setRange(0, 0)
        self._enable()
        worker.start()
        return True

    def _on_progress(self, text, done, total):
        self.status.setText(text)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(min(done, total))
            self.progress.setTextVisible(True)
        else:
            self.progress.setRange(0, 0)        # busy, no count
            self.progress.setTextVisible(False)

    def _on_failed(self, text):
        if self._closing:
            return
        what = {TRAIN: "Training", SCAN: "The run", LOAD: "Reading the "
                "detector", UPDATE: "Updating the training set",
                WEIGHTS: "Loading the weights"}.get(self._job_kind, "")
        self.status.setText(f"{what}: {text}" if what else text)

    def _on_finished(self):
        worker, self._worker = self._worker, None
        kind, self._job_kind = self._job_kind, ""
        if worker is not None:
            worker.deleteLater()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        if self._closing:
            return
        if kind in (TRAIN, UPDATE):
            self._show_set()        # a stopped update keeps what it read
        self._enable()

    def stop(self):
        if self._worker is not None:
            self._worker.stop()
            self.status.setText("Stopping...")

    def can_learn(self) -> bool:
        """PyTorch has been looked for, and found."""
        return self._torch_known and self._torch_reason is None

    def _load_model(self, path):
        if not self.can_learn():
            return

        def done(model):
            if self._closing or self._project_path() != self._model_for:
                return
            self._model = model
            self._show_model()
            self.status.setText(f"Read the detector beside the project "
                                f"({Path(path).name}).")
        self._start(LOAD, _load_job(path), done)

    def _gather(self, settings):
        """(facts, classes, set path) for a training or an update, or
        None with the reason said."""
        project = self._project()
        notes = self._notes()
        classes = session.taught_classes(project, settings, notes)
        facts = update.project_facts(project, settings.spec(), notes)
        if not facts.images:
            self.status.setText(
                "No labelled image has georeferencing: the square is measured "
                "in metres." if facts.no_ground else "Nothing is labelled.")
            return None
        set_path = self.training_set_path()
        info = trainingset.describe_file(set_path)
        if info is not None and (abs(info["metres"] - settings.metres) > 1e-6
                                 or info["pixels"] != settings.pixels):
            self.status.setText(
                f"{set_path.name} holds {info['metres']:g} m squares at "
                f"{info['pixels']} px: set the square back, or choose another "
                "training set (Default makes one for this square).")
            return None
        return facts, classes, set_path

    def train(self):
        """Bring the training set up to date, learn from it, keep the
        result beside the project."""
        path = self._project_path()
        if path is None or not self.can_learn():
            return
        self.save_settings()
        settings = self.settings()
        gathered = self._gather(settings)
        if gathered is None:
            return
        facts, classes, set_path = gathered
        if not classes:
            self.status.setText(
                f"No class has {session.MIN_LABELS} labels to learn from.")
            return
        target = detections.detector_path(path)
        order = session.class_order(self._project())
        signature = session.signature(facts, settings, classes)

        def job(progress, should_stop):
            return session.train_job(facts, order, settings, set_path,
                                     signature, progress, should_stop)

        def done(result):
            if self._closing or self._project_path() != path:
                return
            from . import model as model_file
            from .features import torch_module
            try:
                model_file.save(torch_module(), result.model, target)
            except OSError as exc:
                self.status.setText(f"Trained, but could not keep it beside "
                                    f"the project: {exc}")
            else:
                mined = sum(result.mined)
                self.status.setText(
                    f"Trained in {result.seconds:.0f} s and kept as "
                    f"{target.name}. {describe_applied(result.applied)}"
                    + (f"; {mined} of its mistakes added" if mined else "")
                    + ".")
            self._model = result.model
            self._model_for = path
            self._show_set()
            self._show_model()
        extra = (f"; {facts.no_ground} without georeferencing left out"
                 if facts.no_ground else "")
        self.status.setText(f"Training on {len(facts.images)} images{extra}...")
        self._start(TRAIN, job, done)

    def update_training_set(self):
        """Cut the snippets the training set lacks, without training."""
        path = self._project_path()
        if path is None or not self.can_learn():
            return
        self.save_settings()
        settings = self.settings()
        gathered = self._gather(settings)
        if gathered is None:
            return
        facts, _classes, set_path = gathered

        def job(progress, should_stop):
            return session.update_job(facts, settings, set_path, progress,
                                      should_stop)

        def done(result):
            if self._closing or self._project_path() != path:
                return
            self.status.setText(f"Training set updated in "
                                f"{result.seconds:.0f} s. "
                                f"{describe_applied(result.applied)}.")
            self._show_set()
        self.status.setText(f"Updating {set_path.name}...")
        self._start(UPDATE, job, done)

    def save_weights(self):
        """The trained detector, written where the user says."""
        if self._model is None or not self.can_learn():
            return
        project = self._project_path() or ""
        start = Path(project).with_name(
            f"{Path(project).stem}-{self._model.spec.metres:g}m-"
            f"{self._model.spec.pixels}px.h5") if project else ""
        picked = self._ask_save_weights(str(start))
        if not picked:
            return
        from . import model as model_file
        from .features import torch_module
        try:
            model_file.save(torch_module(), self._model, picked)
        except OSError as exc:
            self.status.setText(f"Could not save the weights: {exc}")
            return
        self.status.setText(f"Saved the weights as {Path(picked).name}.")

    def load_weights(self):
        """A detector saved before, in place of the one beside the
        project: read on the worker, then kept beside the project."""
        path = self._project_path()
        if path is None or not self.can_learn():
            return
        picked = self._ask_load_weights(str(Path(path).parent))
        if not picked:
            return
        target = detections.detector_path(path)

        def done(model):
            if self._closing or self._project_path() != path:
                return
            from . import model as model_file
            from .features import torch_module
            try:
                if Path(picked).resolve() != target.resolve():
                    model_file.save(torch_module(), model, target)
            except OSError as exc:
                self.status.setText(f"Read {Path(picked).name}, but could not "
                                    f"keep it beside the project: {exc}")
                return
            self._model = model
            self._model_for = path
            # Training goes on from the square it was trained for.
            self.metres.setValue(model.spec.metres)
            self.pixels.setValue(model.spec.pixels)
            self._show_model()
            self.status.setText(
                f"Loaded the weights in {Path(picked).name} "
                f"({', '.join(model.classes)}; {model.spec.metres:g} m at "
                f"{model.spec.pixels} px) and kept them as {target.name}.")
        self.status.setText(f"Reading {Path(picked).name}...")
        self._start(WEIGHTS, _load_job(picked), done)

    def _scan(self, images, what: str):
        """Look at those of ``images`` a run looks at (not fully
        labelled, not hard negative sources); write the file, then open it
        in Model Review."""
        path = self._project_path()
        if path is None or self._model is None:
            return
        self.save_settings()
        sources, no_ground = session.scan_sources(
            images, self._model.spec, self._notes())
        if not sources:
            self.status.setText(
                f"Nothing to look at {what}: every image is fully labelled, "
                "a hard negative source"
                + (", or without georeferencing." if no_ground else "."))
            return
        model, threshold = self._model, self.threshold.value()

        def job(progress, should_stop):
            return session.scan_job(sources, model, threshold, progress,
                                    should_stop)

        def done(result):
            if self._closing or self._project_path() != path:
                return
            written = self._write(path, result, threshold)
            if written is None:
                return
            text = f"{result.summary()} ({result.seconds:.0f} s)"
            if written.kept or written.elsewhere:
                text += (f"; the file keeps {written.kept} answered before "
                         f"and {written.elsewhere} on other images")
            if written.set_aside:
                text += (f"; the file there could not be read, so it was "
                         f"kept as {written.set_aside}")
            if no_ground:
                text += f"; {no_ground} without georeferencing left out"
            self.status.setText(text + ".")
            self._enable()
            if written.chips:
                self.open_review.emit(str(detections.proposals_path(path)))
        self.status.setText(f"Looking at {len(sources)} image"
                            f"{'' if len(sources) == 1 else 's'} {what}...")
        self._start(SCAN, job, done)

    def _write(self, path, result, threshold):
        target = detections.proposals_path(path)
        project = self._project()
        model = self._model
        meta = {"detector": {"metres": model.spec.metres,
                             "pixels": model.spec.pixels,
                             "classes": model.classes,
                             "trained_at": model.trained_at,
                             "threshold": threshold}}
        try:
            written = detections.write(
                target, result.records, result.covered,
                [image.path for image in project.images.values()], meta,
                review_tolerance())
        except OSError as exc:
            self.status.setText(f"Could not write {target.name}: {exc}")
            return None
        return written

    def run_group(self):
        """Find Objects: a run over the chosen group's images."""
        row = self._group
        if row is None:
            self.status.setText("Choose the group to look in first.")
            return
        images = self._groups.images(row.path)
        if images is None:              # gone since the window last looked
            self._show_group(None)
            self.status.setText(
                f"{row.path} is no longer in the Layers panel: choose "
                "another group.")
            return
        if not images:
            self.status.setText(f"{row.path} has no images.")
            return
        self._scan(list(images), f"in {row.path}")

    def open_in_review(self):
        path = self._project_path()
        if path is not None and detections.proposals_path(path).exists():
            self.open_review.emit(str(detections.proposals_path(path)))

    # -- closing ------------------------------------------------------------------

    def showEvent(self, event):
        self._closing = False
        super().showEvent(event)
        self.refresh()
        if not self._fitted:            # opening: as tall as its steps
            self._fitted = True
            self._fit_to_contents()

    def event(self, event):
        handled = super().event(event)
        if event.type() == QEvent.LayoutRequest and self.isVisible():
            self._fit_height()
        return handled

    def eventFilter(self, watched, event):
        """The steps' height changed (the card after a training, the
        training set's account): the window is fitted on the next pass,
        once for however many changes."""
        if watched is self.steps and event.type() == QEvent.LayoutRequest \
                and not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._steps_changed)
        if watched is self.steps and event.type() == QEvent.Resize:
            self._fit_find_row()
        return super().eventFilter(watched, event)

    def _fit_find_row(self):
        """ "sure or more" after the threshold where step 3's row has the
        room for it with the group named in full; the row goes without
        where it has not (a narrow window, a long name)."""
        row, words = self._find_row, self.sure_words
        # The steps' own width: their layout's is forgotten whenever
        # something in it changes, until it is laid out again.
        margins = self.steps.layout().contentsMargins()
        room = self.steps.width() - margins.left() - margins.right()
        need = row.sizeHint().width()
        if words.isHidden():
            need += words.sizeHint().width() + row.spacing()
        if words.isHidden() != (need > room):
            words.setVisible(need <= room)

    def _steps_changed(self):
        self._fit_pending = False
        self._fit_find_row()
        self._least_width_now()
        if self.isVisible():
            self._fit_height()

    def _least_width_now(self):
        """The window at least as wide as the steps need, now: the height
        their text takes is measured at the width the window will have."""
        least = self.body.minimumSizeHint().width()
        if least != self._least_width:
            self._least_width = least
            self.body.updateGeometry()
            self.layout().activate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted and not self._fitting \
                and event.size().height() != event.oldSize().height():
            # A height the user chose: the window follows the steps while
            # they are all in view in it; made shorter, it is left so. (Qt
            # widening it to its least width is not a choice of height.)
            self._in_view = self.body.lack() <= 0

    def _fit_height(self):
        """Grow the window to show what it holds; never shrink it, never
        past the screen.

        What the work said, at the foot, is never cut short: the window
        grows by what it lacks. The steps scroll; while all of them are in
        view they are kept so as they grow (the card after a training, the
        training set's account), but a window the user made shorter than
        them is left as it is.

        In steps, until nothing is cut: a short window's layout shares its
        height out unevenly, and growing by the whole lack at once left
        gaps once it shared again."""
        self._fitting = True
        try:
            for _ in range(12):
                lack = max(self.status.heightForWidth(self.status.width())
                           - self.status.height(), 0)
                if self._in_view:
                    lack += max(self.body.lack(), 0)
                if lack <= 0:
                    return
                need = min(self.height() + max(lack, FIT_STEP), self._room())
                if need <= self.height():
                    return
                self.resize(self.width(), need)
        finally:
            self._fitting = False

    def _fit_to_contents(self):
        """As tall as what it holds, when it opens, and no taller than the
        screen (the steps scroll in what there is); lifted where it would
        run off its foot."""
        self._fitting = True
        try:
            self._least_width_now()
            for _ in range(4):
                need = min(max(self.height() + self.body.lack(),
                               self.minimumHeight()), self._room())
                if need == self.height():
                    break
                self.resize(self.width(), need)
        finally:
            self._fitting = False
        self._in_view = True
        screen = self.screen()
        if screen is not None:
            room = screen.availableGeometry()
            frame = self.frameGeometry()
            if frame.bottom() > room.bottom():
                self.move(frame.x(), max(room.top(),
                                         room.bottom() - frame.height()))
        self._fit_height()

    def _room(self) -> int:
        """The tallest the window may grow: the screen less its frame."""
        screen = self.screen()
        if screen is None:
            return self.height()
        return screen.availableGeometry().height() - 80

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() \
                and self._worker is None:
            self.refresh()

    def closeEvent(self, event):
        self.save_settings()
        self._closing = True            # whatever ends now is not wanted
        self._probe.stop()
        if self._worker is not None:
            worker = self._worker
            worker.stop()
            if not worker.wait(CLOSE_WAIT_MS):
                # Still working: a QThread destroyed while running aborts
                # the whole process. It goes on alone, its result unheard,
                # and deletes itself when done (2.9.1).
                for signal, slot in ((worker.progress, self._on_progress),
                                     (worker.failed, self._on_failed),
                                     (worker.finished, self._on_finished)):
                    try:
                        signal.disconnect(slot)
                    except TypeError:
                        pass
                try:
                    worker.done.disconnect()
                except TypeError:
                    pass
                worker.setParent(None)
                worker.finished.connect(worker.deleteLater)
                self._worker = None
        super().closeEvent(event)
        self.closed.emit()


def _clear(layout):
    """Every widget out of ``layout``, and its stretches back to none."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
    for column in range(layout.columnCount()):
        layout.setColumnStretch(column, 0)


def describe_held(info: dict) -> str:
    """What a training set holds (trainingset.describe_file), in a line."""
    labels = info["labels"]
    total = sum(labels.values())
    negatives = info["background"] + info["ignored"] + info["mistakes"]
    parts = [f"{total} label{'' if total == 1 else 's'}"
             + (f" ({', '.join(f'{name} {n}' for name, n in labels.items() if n)})"
                if total else ""),
             f"{negatives} hard negatives ({info['background']} background, "
             f"{info['mistakes']} mistakes, {info['ignored']} ignored)",
             "split {} / {} / {}".format(*info["split"]),
             f"{info['bytes'] / 1e6:.1f} MB"]
    return "Holds " + "; ".join(parts) + "."


def describe_applied(applied) -> str:
    """What an update did (update.Applied), in a sentence."""
    added = applied.added
    if not added and not applied.removed:
        text = "The training set was up to date"
    else:
        parts = [f"{n} {name}" for name, n in (
            ("labels", added.get("label", 0)),
            ("background", added.get("background", 0)),
            ("ignored", added.get("ignored", 0)),
            ("mistakes", added.get("mistake", 0))) if n]
        text = ("Added " + ", ".join(parts) if parts else "Added nothing")
        if applied.removed:
            text += f"; {applied.removed} no longer right set aside"
    if applied.unread:
        text += f"; {applied.unread} on no data or unreadable left out"
    return text
