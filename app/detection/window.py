"""Labels > Find Objects...: train a detector on the project's labels and
run it on the images nobody has labelled (2026-12-09).

The window goes in three steps, top to bottom (laid out so, 2026-12-10):

1. **What to look for**: the square of ground the detector looks at, in
   metres, and the snippet size it is resampled to, in pixels; the classes
   it learns (any class with MIN_LABELS labels, each of which can be left
   out); the second look at each proposal's class, and its views.
2. **Train the detector**: a card saying where the detector stands
   (trained, out of date since the labels or settings changed, or not
   trained), on what it was trained, and how it scored on the test split,
   figure by figure; Train, Load / Save Weights; and the training options,
   folded away unless asked for - the training set (Ryan, 2026-12-09: the
   HDF5 file of snippets it learns from, beside the project unless another
   is chosen), its split shares, the most hard negatives a label, the batch
   size, the epochs at most and the mining rounds. The trained detector is
   kept beside the project and read back when the window opens.
3. **Find objects**: the threshold, and one way to run it - over the
   selected group's images nobody has labelled. (A run near a picked
   object and a look at each image a cycle shows were taken out on
   2026-12-09, Ryan: looking while cycling slowed the labelling.)
   Proposals go into the file beside the project, which Model Review
   opens; nothing goes into the project until a person accepts it there.

The work runs on a thread of its own, its progress in the bar at the foot
with Stop beside it; the main window supplies the project, its path and
the selected group's images, and opens Model Review.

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

from PyQt5.QtCore import QEvent, QPointF, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                             QFileDialog, QFormLayout, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QProgressBar, QPushButton,
                             QScrollArea, QSizePolicy, QSpinBox, QStyle,
                             QVBoxLayout, QWidget)

from ..collapsible import CollapsibleSection
from ..model_review.ledger import DEFAULT_TOLERANCE_PX
from ..settings_scope import settings as app_settings
from . import detections, session, trainingset, update
from .snippet import metres_per_pixel
from .train import PATIENCE, Stopped

_SETTINGS_KEY = "detection/settings"
_SETS_KEY = "detection/training_sets"      # project path -> chosen file
_OPTIONS_KEY = "detection/options_open"    # the training options shown
CLOSE_WAIT_MS = 5000            # closing waits this long for the work
FIT_STEP = 8                    # the least the window grows by at a time
TRAIN, SCAN, LOAD, UPDATE, WEIGHTS = ("train", "scan", "load", "update",
                                      "weights")
VIEW_CHOICES = ((8, "8 - any angle (overhead imagery)"),
                (2, "2 - upright, and mirrored"),
                (1, "1 - as it is"))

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
    card.details = (
        f"{count('labels', 'label')} from {count('images', 'image')}{DOT}"
        f"{', '.join(model.classes)}{DOT}{model.spec.metres:g} m square at "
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
    """The training options in a line, for their folded header: "split 70
    / 15 / 15 · 10x negatives · batch 64 · 100 epochs · mining 1"."""
    train, validate, test = settings.split
    return (f"split {train} / {validate} / {test}{DOT}"
            f"{settings.ratio:.0f}x negatives{DOT}batch {settings.batch}"
            f"{DOT}{_plural(settings.epochs, 'epoch')}{DOT}"
            f"mining {settings.mining}")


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
    the project file's path, or None unsaved; ``group_images()`` the
    selected group's images (ImageData)."""

    open_review = pyqtSignal(str)                  # the proposals file
    closed = pyqtSignal()

    def __init__(self, project_getter, path_getter, group_images,
                 parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Find Objects")
        self._project = project_getter
        self._path = path_getter
        self._group_images = group_images
        self._worker: Worker | None = None
        self._job_kind = ""
        self._job_target = None         # a run's: (proposals file, images)
        self._closing = False
        self._model = None              # model.Model
        self._model_for = None          # the project path it was read for
        self._torch_reason = None       # why training cannot run, or None
        self._torch_known = False
        self._probing = False
        self._opening_options = False   # opened for a training set's fault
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

    def _form(self, layout: QVBoxLayout) -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        return form

    def _build(self):
        self._muted_colour = muted_colour(self)
        self._name_width = self.fontMetrics().horizontalAdvance(
            "Hard negatives") + 12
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
        form = self._form(layout)
        square = QHBoxLayout()
        self.metres = QDoubleSpinBox()
        self.metres.setRange(0.5, 100000.0)
        self.metres.setDecimals(1)
        self.metres.setSuffix(" m")
        self.metres.setKeyboardTracking(False)
        self.metres.setToolTip(
            "The side of the square of ground the detector looks at. About\n"
            "one and a half times your largest object's length suits it.")
        self.pixels = QSpinBox()
        self.pixels.setRange(32, 512)
        self.pixels.setSingleStep(4)
        self.pixels.setSuffix(" px")
        self.pixels.setKeyboardTracking(False)
        self.pixels.setToolTip(
            "The square is cut from the original pixels and resampled to\n"
            "this many pixels a side. Larger finds better and takes longer:\n"
            "an object should come out at 60 px or more.")
        square.addWidget(self.metres)
        square.addWidget(QLabel("resampled to"))
        square.addWidget(self.pixels)
        square.addStretch(1)
        form.addRow(self._name("Square"), square)
        self.hint = self._wrapped(muted=True)
        form.addRow("", self.hint)
        for spin in (self.metres, self.pixels):
            spin.valueChanged.connect(lambda _v: self._on_square())

        self.classes = QListWidget()
        self.classes.setToolTip(
            "The classes it learns. A class needs "
            f"{session.MIN_LABELS} labels; untick one to leave it out.")
        self.classes.setMaximumHeight(130)
        self.classes.setMinimumHeight(4 * self.fontMetrics().height())
        self.classes.itemChanged.connect(lambda _item: self._show_model())
        form.addRow(self._name("Classes"), self.classes)

        self.second_look = QCheckBox("Name each proposal's class again")
        self.second_look.setToolTip(
            "Name each proposal's class again from its own snippet,\n"
            "enlarged - better at telling classes apart.")
        form.addRow(self._name("Second look"), self.second_look)
        self.views = QComboBox()
        for views, text in VIEW_CHOICES:
            self.views.addItem(text, views)
        self.views.setToolTip(
            "The turns of a snippet it learns from and looks at. 8 for\n"
            "objects at any angle, as on overhead imagery; 2 when objects\n"
            "are always upright.")
        self.views.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.second_look.toggled.connect(self.views.setEnabled)
        self.second_look.toggled.connect(lambda _on: self._show_model())
        self.views.currentIndexChanged.connect(lambda _i: self._show_model())
        form.addRow(self._name("Views"), self.views)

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
        self.load_weights_button = QPushButton("Load Weights...")
        self.load_weights_button.setToolTip(
            "Use a detector saved before, without training: it is kept\n"
            "beside the project in place of the one there.")
        self.load_weights_button.clicked.connect(self.load_weights)
        train_row.addWidget(self.load_weights_button)
        self.save_weights_button = QPushButton("Save Weights...")
        self.save_weights_button.setToolTip(
            "Keep the trained detector in a file of your choosing, to load\n"
            "into this or another project later.")
        self.save_weights_button.clicked.connect(self.save_weights)
        train_row.addWidget(self.save_weights_button)
        train_row.addStretch(1)
        layout.addLayout(train_row)
        layout.addWidget(self._build_options())

        # 3 -- find objects --------------------------------------------------
        self._step(layout, "3   Find objects")
        rform = self._form(layout)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.05, 0.99)
        self.threshold.setSingleStep(0.05)
        self.threshold.setDecimals(2)
        self.threshold.setKeyboardTracking(False)
        self.threshold.setToolTip(
            "Propose a place where the detector is at least this sure\n"
            "something is there. Lower finds more, with more false alarms.")
        propose = QHBoxLayout()
        propose.addWidget(self.threshold)
        propose.addWidget(self._muted(QLabel("sure or more")))
        propose.addStretch(1)
        rform.addRow(self._name("Propose at"), propose)
        buttons = QHBoxLayout()
        self.group_button = QPushButton("Find in Selected Group")
        make_primary(self.group_button)
        self.group_button.setToolTip(
            "Look at every image of the selected group that is not fully\n"
            "labelled, then open the proposals in Model Review.")
        self.group_button.clicked.connect(self.run_group)
        buttons.addWidget(self.group_button)
        self.review_button = QPushButton("Open in Model Review")
        self.review_button.setToolTip(
            "The proposals file beside the project, every run's proposals\n"
            "with what was said of them.")
        self.review_button.clicked.connect(self.open_in_review)
        buttons.addWidget(self.review_button)
        buttons.addStretch(1)
        rform.addRow("", buttons)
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
        self.resize(580, 640)

    def _build_card(self) -> QFrame:
        """The detector's card: a dot and a word for where it stands, when
        and on what it was trained, what to do next, and its test-split
        figures (filled by _show_model)."""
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
        self.figures = QGridLayout()
        self.figures.setHorizontalSpacing(14)
        self.figures.setVerticalSpacing(0)
        box.addLayout(self.figures)
        self.per_class = QGridLayout()
        self.per_class.setHorizontalSpacing(14)
        self.per_class.setVerticalSpacing(2)
        box.addLayout(self.per_class)
        return self.card

    def _build_options(self) -> CollapsibleSection:
        """The training options, folded away unless asked for; folded, the
        header says what they are set to."""
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(4, 4, 0, 4)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        set_row = QHBoxLayout()
        self.set_name = QLabel("")
        self.set_name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        set_row.addWidget(self.set_name, 1)
        self.choose_set_button = QPushButton("Choose...")
        self.choose_set_button.setToolTip(
            "Keep the training set in another file, or add to one made\n"
            "before. A file holds snippets of one square and size.")
        self.choose_set_button.clicked.connect(self.choose_training_set)
        set_row.addWidget(self.choose_set_button)
        self.default_set_button = QPushButton("Default")
        self.default_set_button.setToolTip(
            "The training set beside the project for the square set above.")
        self.default_set_button.clicked.connect(self.default_training_set)
        set_row.addWidget(self.default_set_button)
        self.update_button = QPushButton("Update")
        self.update_button.setToolTip(
            "Cut the snippets of the labels added since, and of the ground\n"
            "round them, without training (Train does this first).")
        self.update_button.clicked.connect(self.update_training_set)
        set_row.addWidget(self.update_button)
        form.addRow(self._name("Training set"), set_row)
        self.set_label = self._wrapped(muted=True)
        form.addRow("", self.set_label)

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

        def boxed(spin, after: str) -> QHBoxLayout:
            row = QHBoxLayout()
            row.addWidget(spin)
            row.addWidget(QLabel(after))
            row.addStretch(1)
            return row

        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(1.0, 100.0)
        self.ratio.setDecimals(0)
        self.ratio.setSuffix(" x")
        self.ratio.setToolTip(
            "Hard negatives - ground away from the labels on fully labelled\n"
            "images, ignored proposals, and its own mistakes - at most this\n"
            "many times the labels, in each split.")
        form.addRow(self._name("Hard negatives"),
                    boxed(self.ratio, "the labels at most"))
        self.batch = QSpinBox()
        self.batch.setRange(8, 4096)
        self.batch.setToolTip("Snippets in each step of learning.")
        form.addRow(self._name("Batch"), boxed(self.batch, "snippets a step"))
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setToolTip(
            "Passes over the training split at most: it stops sooner when\n"
            f"the validation loss has not improved for {PATIENCE} passes,\n"
            "and keeps the best pass.")
        form.addRow(self._name("Epochs"), boxed(self.epochs, "at most"))
        self.mining = QSpinBox()
        self.mining.setRange(0, 5)
        self.mining.setToolTip(
            "After learning, look at fully labelled images for places it is\n"
            "sure of away from every label - its mistakes - add them to the\n"
            "training set as hard negatives and learn again; this many times.")
        form.addRow(self._name("Mining"),
                    boxed(self.mining, "rounds of looking for its own "
                                       "mistakes"))
        for spin in (self.train_share, self.validate_share, self.ratio,
                     self.batch, self.epochs, self.mining):
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda _v: self._on_options())

        self.options = CollapsibleSection(
            "Training options", content,
            description="The file the snippets are kept in, and how it "
                        "learns from them.")
        self.options_summary = self._muted(QLabel(""))
        self.options.add_header_widget(self.options_summary)
        self.options.set_expanded(False)
        self.options.toggled.connect(self._options_toggled)
        return self.options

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
            second_look=self.second_look.isChecked(),
            views=int(self.views.currentData()),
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
        self.second_look.setChecked(stored.second_look)
        index = self.views.findData(stored.views)
        self.views.setCurrentIndex(index if index >= 0 else 0)
        self.views.setEnabled(stored.second_look)
        self.train_share.setValue(stored.split[0])
        self.validate_share.setValue(stored.split[1])
        self._show_test_share()
        self.ratio.setValue(stored.ratio)
        self.batch.setValue(stored.batch)
        self.epochs.setValue(stored.epochs)
        self.mining.setValue(stored.mining)
        self.threshold.setValue(stored.threshold)
        self._show_options_summary()
        self.options.set_expanded(_flag(app_settings().value(_OPTIONS_KEY,
                                                             False)))

    def save_settings(self):
        app_settings().setValue(_SETTINGS_KEY,
                                json.dumps(self.settings().to_dict()))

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
        if fault and not self.options.is_expanded():
            # Shown, not left folded away (for now: what was chosen is
            # kept).
            self._opening_options = True
            try:
                self.options.set_expanded(True)
            finally:
                self._opening_options = False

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
        self._show_hint()
        self._show_set()
        self._show_model()

    def _on_options(self):
        """A training option changed: its folded line, and the card (the
        options are part of what a detector was trained with)."""
        self._show_options_summary()
        self._show_model()

    def _show_options_summary(self):
        if hasattr(self, "options_summary"):
            self.options_summary.setText(options_text(self.settings()))

    def _options_toggled(self, open_: bool):
        """The options shown or folded: kept for next time (unless a
        training set's fault opened them), and the window fitted to what
        it holds now."""
        if not self._opening_options:
            app_settings().setValue(_OPTIONS_KEY, bool(open_))
        self.options_summary.setVisible(not open_)
        if self.isVisible():
            QTimer.singleShot(0, self._fit_to_contents)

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
        self.classes.blockSignals(False)
        # As tall as three to six of its rows; more scroll.
        rows = min(6, max(3, self.classes.count()))
        row = (self.classes.sizeHintForRow(0) if self.classes.count()
               else self.fontMetrics().height() + 4)
        self.classes.setMaximumHeight(max(
            self.classes.minimumHeight(),
            rows * row + 2 * self.classes.frameWidth() + 2))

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
        _clear(self.per_class)
        if card.classes:
            for column, heading in enumerate(("Class", "Test labels", "Found",
                                              "Precision")):
                self.per_class.addWidget(self._muted(QLabel(heading)), 0,
                                         column)
            for row, values in enumerate(card.classes, start=1):
                for column, value in enumerate(values):
                    self.per_class.addWidget(QLabel(value), row, column)
            for column, stretch in enumerate((2, 1, 1, 1)):
                self.per_class.setColumnStretch(column, stretch)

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
        self.update_button.setEnabled(ready and not busy)
        self.save_weights_button.setEnabled(ready and trained and not busy)
        self.load_weights_button.setEnabled(ready and not busy)
        project = self._project_path() is not None
        self.choose_set_button.setEnabled(project and not busy)
        self.default_set_button.setEnabled(
            project and not busy
            and bool(self._chosen_sets().get(self._project_path())))
        self.group_button.setEnabled(ready and trained and not busy)
        self.review_button.setEnabled(
            self._project_path() is not None and detections.proposals_path(
                self._project_path()).exists())
        for widget in (self.metres, self.pixels, self.classes,
                       self.second_look, self.train_share,
                       self.validate_share, self.ratio, self.batch,
                       self.epochs, self.mining):
            widget.setEnabled(not busy)
        self.views.setEnabled(not busy and self.second_look.isChecked())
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
        images = list(self._group_images() or [])
        if not images:
            self.status.setText("No group is selected, or it has no images.")
            return
        self._scan(images, "in the selected group")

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
        return super().eventFilter(watched, event)

    def _steps_changed(self):
        self._fit_pending = False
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
        """As tall as what it holds - when it opens, and when the options
        open or fold - and no taller than the screen (the steps scroll in
        what there is); lifted where it would run off its foot."""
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


def _flag(value) -> bool:
    """A kept switch: QSettings gives a bool back as "true"/"false"
    from some stores."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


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
