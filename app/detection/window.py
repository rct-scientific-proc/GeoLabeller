"""Labels > Find Objects...: train a detector on the project's labels and
run it on the images nobody has labelled (2026-12-09).

The window has two halves. **The detector**: the square of ground it
looks at, in metres, and the snippet size it is resampled to, in pixels;
the classes it learns (any class with MIN_LABELS labels, each of which
can be left out); the second look at each proposal's class; the check on
held-back images; Train. The trained detector is kept beside the project
and read back when the window opens, and the window says when the labels
have changed since it was trained. **Finding objects**: the threshold,
and the three ways to run it (Ryan, 2026-12-09) - the selected group,
the images near a picked object (a label's right-click), and each image
a cycle shows. Proposals go into the file beside the project, which
Model Review opens; nothing goes into the project until a person
accepts it there.

The work runs on a thread of its own with progress and Stop; the main
window supplies the project, its path and the selected group's images,
opens Model Review, and draws a cycle's proposals on the map.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from PyQt5.QtCore import QEvent, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                             QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QProgressBar,
                             QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..model_review.ledger import DEFAULT_TOLERANCE_PX
from ..model_review.outcomes import _named_among, read_records
from ..settings_scope import settings as app_settings
from . import detections, session
from .snippet import metres_per_pixel
from .train import Stopped

_SETTINGS_KEY = "detection/settings"
CLOSE_WAIT_MS = 5000            # closing waits this long for the work
TRAIN, SCAN, LOAD, CYCLE = "train", "scan", "load", "cycle"
VIEW_CHOICES = ((8, "8 - any angle (overhead imagery)"),
                (2, "2 - upright, and mirrored"),
                (1, "1 - as it is"))


def review_tolerance() -> float:
    """Model Review's Same chip within, as it stands."""
    try:
        return float(app_settings().value("model_review/tolerance",
                                          DEFAULT_TOLERANCE_PX))
    except (TypeError, ValueError):
        return float(DEFAULT_TOLERANCE_PX)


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
    proposals_shown = pyqtSignal(str, list)        # image path, records
    cycling_changed = pyqtSignal(bool)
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
        self._file_records: dict = {}   # image path -> records in the file
        self._cycle_queue: list = []    # image paths, the next first
        self._cycle_scanned: set = set()  # (path, trained_at) looked at
        self._torch_reason = None       # why training cannot run, or None
        self._torch_known = False
        self._probing = False
        self._pending = None            # (kind, job, done) after a cycle's
        self._after_load = None         # (image, label): a right-click
                                        # waiting for the detector's read
        self._build()
        self._restore()
        self._probe = QTimer(self)
        self._probe.setInterval(200)
        self._probe.timeout.connect(self._poll_torch)
        self._poll_torch()

    # -- layout ---------------------------------------------------------------

    def _build(self):
        layout = QVBoxLayout(self)
        self.torch_label = QLabel("Looking for PyTorch...")
        self.torch_label.setWordWrap(True)
        layout.addWidget(self.torch_label)

        box = QGroupBox("The detector")
        form = QFormLayout(box)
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
        form.addRow("Square", square)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        form.addRow("", self.hint)
        for spin in (self.metres, self.pixels):
            spin.valueChanged.connect(lambda _v: self._show_hint())

        self.classes = QListWidget()
        self.classes.setToolTip(
            "The classes it learns. A class needs "
            f"{session.MIN_LABELS} labels; untick one to leave it out.")
        self.classes.setMaximumHeight(130)
        form.addRow("Classes", self.classes)

        look = QHBoxLayout()
        self.second_look = QCheckBox("Second look at each proposal's class")
        self.second_look.setToolTip(
            "Name each proposal's class again from its own snippet,\n"
            "enlarged - better at telling classes apart.")
        self.views = QComboBox()
        for views, text in VIEW_CHOICES:
            self.views.addItem(text, views)
        self.views.setToolTip(
            "The turns of a snippet it learns from and looks at. 8 for\n"
            "objects at any angle, as on overhead imagery; 2 when objects\n"
            "are always upright.")
        self.second_look.toggled.connect(self.views.setEnabled)
        look.addWidget(self.second_look)
        look.addWidget(self.views)
        look.addStretch(1)
        form.addRow("", look)
        self.check = QCheckBox("Check on held-back images first")
        self.check.setToolTip(
            "Hold back a quarter of the fully labelled images, train without\n"
            "them and score it on them - what to expect on images nobody has\n"
            "labelled - then train on everything.")
        form.addRow("", self.check)
        train_row = QHBoxLayout()
        self.train_button = QPushButton("Train")
        self.train_button.setToolTip(
            "Learn from the project's labels. An image with any label counts\n"
            "as fully labelled: everything away from its labels is learnt as\n"
            "background.")
        self.train_button.clicked.connect(self.train)
        train_row.addWidget(self.train_button)
        train_row.addStretch(1)
        form.addRow("", train_row)
        self.model_label = QLabel("Not trained yet.")
        self.model_label.setWordWrap(True)
        self.model_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("", self.model_label)
        layout.addWidget(box)

        run = QGroupBox("Finding objects")
        rform = QFormLayout(run)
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
        propose.addStretch(1)
        rform.addRow("Propose at", propose)
        buttons = QHBoxLayout()
        self.group_button = QPushButton("In the Selected Group")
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
        near = QHBoxLayout()
        self.distance = QDoubleSpinBox()
        self.distance.setRange(0.0, 1000000.0)
        self.distance.setDecimals(0)
        self.distance.setSuffix(" m")
        self.distance.setSpecialValueText("covering it")
        self.distance.setToolTip(
            "Near an object: the images covering its place, or within this\n"
            "distance of it. Right-click a label on the map > Find Objects on\n"
            "Images Here.")
        near.addWidget(QLabel("Near an object: images"))
        near.addWidget(self.distance)
        near.addStretch(1)
        rform.addRow("", near)
        self.cycling = QCheckBox(
            "While cycling: look at each image the cycle shows")
        self.cycling.setToolTip(
            "Each image a cycle steps onto (and the next, read ahead) is\n"
            "looked at, and its proposals drawn on the map as dashed rings.\n"
            "They are not labels: label what you agree with as usual.")
        self.cycling.toggled.connect(self._on_cycling)
        rform.addRow("", self.cycling)
        layout.addWidget(run)
        # Spare height below, not spread between the rows above.
        layout.addStretch(1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        bottom = QHBoxLayout()
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        bottom.addWidget(self.stop_button)
        bottom.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.close_button)
        layout.addLayout(bottom)
        self.resize(560, 640)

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
        return session.Settings(
            metres=self.metres.value(), pixels=self.pixels.value(),
            left_out=sorted(set(left_out)), mining=stored.mining,
            second_look=self.second_look.isChecked(),
            views=int(self.views.currentData()),
            check=self.check.isChecked(),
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
        self.check.setChecked(stored.check)
        self.threshold.setValue(stored.threshold)

    def save_settings(self):
        app_settings().setValue(_SETTINGS_KEY,
                                json.dumps(self.settings().to_dict()))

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
            if path is not None and \
                    detections.detector_path(path).exists():
                self._load_model(detections.detector_path(path))
        self._read_file_records()
        self._show_model()
        self._enable()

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
        self._cycle_scanned.clear()
        self._file_records = {}

    def _read_file_records(self):
        """The proposals the file holds, by image: what a cycle shows of
        an image before (or without) looking at it again."""
        path = self._project_path()
        self._file_records = {}
        if path is None:
            return
        try:
            records, _notes = read_records(detections.proposals_path(path))
        except OSError:
            return
        named = _named_among([image.path
                              for image in self._project().images.values()])
        for record in records:
            if isinstance(record, dict) and isinstance(record.get("image"),
                                                       str):
                image = named(record["image"])
                if image is not None:
                    self._file_records.setdefault(image, []).append(record)

    def _show_model(self):
        model = self._model
        if model is None:
            self.model_label.setText(
                "Not trained yet." if self._project_path() is not None else
                "Save the project first: the detector and its proposals are "
                "kept beside it.")
            return
        counts = model.counts
        lines = [f"Trained {model.trained_at.replace('T', ' ').rstrip('Z')} "
                 f"(UTC) on {counts.get('labels', 0)} labels from "
                 f"{counts.get('images', 0)} images: "
                 f"{', '.join(model.classes)}; "
                 f"{model.spec.metres:g} m square at {model.spec.pixels} px"
                 f"{', second look' if model.namer is not None else ''}."]
        summary = session.check_summary(model.check)
        if summary:
            lines.append(summary + ".")
        if self._labels_changed():
            lines.append("The labels or settings have changed since: "
                         "train again to learn from them.")
        self.model_label.setText("\n".join(lines))

    def _labels_changed(self) -> bool:
        if self._model is None:
            return False
        settings = self.settings()
        project = self._project()
        notes = self._notes()
        classes = session.taught_classes(project, settings, notes)
        gathered = session.training_sources(project, settings, notes, classes)
        return gathered.signature != self._model.signature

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
        self._enable()
        if device is None and self._after_load is not None:
            self._after_load = None
            self.status.setText(text)
        # A detector beside the project waits for PyTorch to be read.
        path = self._project_path()
        if (device is not None and self._model is None and path is not None
                and path == self._model_for and not self._closing
                and detections.detector_path(path).exists()):
            self._load_model(detections.detector_path(path))

    def _enable(self):
        busy = self._worker is not None and self._job_kind != CYCLE
        ready = (self._torch_known and self._torch_reason is None
                 and self._project_path() is not None)
        trained = self._model is not None
        self.train_button.setEnabled(ready and not busy)
        self.group_button.setEnabled(ready and trained and not busy)
        self.review_button.setEnabled(
            self._project_path() is not None and detections.proposals_path(
                self._project_path()).exists())
        self.cycling.setEnabled(ready and trained)
        for widget in (self.metres, self.pixels, self.classes,
                       self.second_look, self.check):
            widget.setEnabled(not busy)
        self.views.setEnabled(not busy and self.second_look.isChecked())
        self.stop_button.setEnabled(self._worker is not None)

    # -- the work ---------------------------------------------------------------

    def busy(self) -> bool:
        return self._worker is not None

    def _start(self, kind: str, job, done):
        if self._worker is not None:
            if self._job_kind == CYCLE and kind != CYCLE:
                # A cycle's look in the background gives way: stopped,
                # and this starts when it has (its image is looked at
                # again the next time the cycle shows it).
                self._pending = (kind, job, done)
                self._worker.stop()
                return True
            return False
        worker = Worker(job, self)
        worker.progress.connect(self._on_progress)
        worker.done.connect(done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker, self._job_kind = worker, kind
        if kind != CYCLE:
            self.progress.setRange(0, 0)
        self._enable()
        worker.start()
        return True

    def _on_progress(self, text, done, total):
        if self._job_kind == CYCLE:
            self.status.setText(f"While cycling: {text}")
            return
        self.status.setText(text)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(min(done, total))
            self.progress.setTextVisible(True)

    def _on_failed(self, text):
        if self._closing:
            return
        what = {TRAIN: "Training", SCAN: "The run", LOAD: "Reading the "
                "detector", CYCLE: "Looking at the cycle's image"}.get(
                    self._job_kind, "")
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
            self._pending = None
            return
        pending, self._pending = self._pending, None
        if pending is not None:
            self._start(*pending)
            return
        after, self._after_load = self._after_load, None
        if after is not None and kind == LOAD:
            self._enable()
            if self._model is not None:
                self.run_near(*after)
            return
        self._enable()
        if kind != LOAD:
            self._next_cycle_image()

    def stop(self):
        if self._worker is not None:
            self._worker.stop()
            self._pending = None
            self._after_load = None
            self._cycle_queue.clear()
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

    def train(self):
        """Learn from the project's labels, check, keep the result."""
        path = self._project_path()
        if path is None or not self.can_learn():
            return
        self.save_settings()
        settings = self.settings()
        project = self._project()
        notes = self._notes()
        classes = session.taught_classes(project, settings, notes)
        if not classes:
            self.status.setText(
                f"No class has {session.MIN_LABELS} labels to learn from.")
            return
        gathered = session.training_sources(project, settings, notes, classes)
        if not gathered.sources:
            self.status.setText("No labelled image has georeferencing: the "
                                "square is measured in metres.")
            return
        target = detections.detector_path(path)
        sources, signature = gathered.sources, gathered.signature

        def job(progress, should_stop):
            return session.train_job(sources, classes, settings, signature,
                                     progress, should_stop)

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
                self.status.setText(
                    f"Trained in {result.seconds:.0f} s and kept as "
                    f"{target.name}."
                    + ("" if result.check else
                       f" No check: {result.check_note}."))
            self._model = result.model
            self._model_for = path
            self._cycle_scanned.clear()
            self._show_model()
        extra = (f"; {gathered.no_ground} without georeferencing left out"
                 if gathered.no_ground else "")
        self.status.setText(f"Training on {len(sources)} images{extra}...")
        self._start(TRAIN, job, done)

    def _scan(self, images, what: str, open_after: bool = True):
        """Look at those of ``images`` a run looks at; write the file."""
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
            # A cycle showing these images need not look at them again.
            self._cycle_scanned.update((image, model.trained_at)
                                       for image in result.covered)
            text = f"{result.summary()} ({result.seconds:.0f} s)"
            if written.kept or written.elsewhere:
                text += (f"; the file keeps {written.kept} answered before "
                         f"and {written.elsewhere} on other images")
            if no_ground:
                text += f"; {no_ground} without georeferencing left out"
            self.status.setText(text + ".")
            self._enable()
            if open_after and written.chips:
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
        self._read_file_records()
        return written

    def run_group(self):
        images = list(self._group_images() or [])
        if not images:
            self.status.setText("No group is selected, or it has no images.")
            return
        self._scan(images, "in the selected group")

    def run_near(self, image, label):
        """The images covering ``label``'s place (on ``image``), or
        within the distance set of it."""
        if self._model is None:
            path = self._project_path()
            if (path is not None and detections.detector_path(path).exists()
                    and (self._job_kind == LOAD or not self._torch_known)):
                # The window has just opened: the detector beside the
                # project is being read, or waits for PyTorch to be.
                self._after_load = (image, label)
                self.status.setText("Reading the detector, then looking "
                                    "near the object...")
                return
            self.status.setText("Train the detector first, then right-click "
                                "the object again.")
            return
        if self._worker is not None and self._job_kind != CYCLE:
            self.status.setText("Busy: Stop what is running first.")
            return
        ground = image.pixel_to_latlon(label.pixel_x, label.pixel_y)
        if ground is None:
            self.status.setText("That label's image has no georeferencing: "
                                "nothing is near it on the ground.")
            return
        near = images_near(self._project(), ground[0], ground[1],
                           self.distance.value(), exclude=image.path)
        if not near:
            self.status.setText("No other image covers that place.")
            return
        self._scan(near, "near the object")

    def open_in_review(self):
        path = self._project_path()
        if path is not None and detections.proposals_path(path).exists():
            self.open_review.emit(str(detections.proposals_path(path)))

    # -- while cycling ------------------------------------------------------------

    def cycling_on(self) -> bool:
        return self.cycling.isChecked() and self.cycling.isEnabled()

    def _on_cycling(self, on: bool):
        if not on:
            self._cycle_queue.clear()
        self.cycling_changed.emit(bool(on))

    def image_shown(self, path: str, ahead: "str | None" = None):
        """A cycle stepped onto ``path`` (the next is ``ahead``): show
        what the file holds for it, and look at it (then at the next)
        unless that was done with this detector."""
        if not self.cycling_on() or self._closing:
            return
        self.proposals_shown.emit(path, list(self._file_records.get(path, [])))
        self._cycle_queue = [p for p in (path, ahead) if p]
        self._next_cycle_image()

    def _next_cycle_image(self):
        if self._worker is not None or not self.cycling_on() \
                or self._model is None:
            return
        project = self._project()
        while self._cycle_queue:
            path = self._cycle_queue.pop(0)
            key = (path, self._model.trained_at)
            image = project.images.get(path)
            if key in self._cycle_scanned or image is None:
                continue
            sources, _no_ground = session.scan_sources(
                [image], self._model.spec, self._notes())
            self._cycle_scanned.add(key)
            if not sources:
                continue
            self._scan_cycle_image(path, sources)
            return

    def _scan_cycle_image(self, path, sources):
        project_path = self._project_path()
        model, threshold = self._model, self.threshold.value()

        def job(progress, should_stop):
            return session.scan_job(sources, model, threshold, progress,
                                    should_stop)

        def done(result):
            if self._closing or self._project_path() != project_path:
                return
            if result.stopped or not result.covered:
                self._cycle_scanned.discard((path, model.trained_at))
                return
            if self._write(project_path, result, threshold) is None:
                return
            name = Path(path).name
            n = len(result.records)
            self.status.setText(f"While cycling: {n} proposal"
                                f"{'' if n == 1 else 's'} on {name}.")
            self.proposals_shown.emit(path,
                                      list(self._file_records.get(path, [])))
            self._enable()
        self._start(CYCLE, job, done)

    # -- closing ------------------------------------------------------------------

    def showEvent(self, event):
        self._closing = False
        super().showEvent(event)
        self.refresh()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() \
                and self._worker is None:
            self.refresh()

    def closeEvent(self, event):
        self.save_settings()
        self._closing = True            # whatever ends now is not wanted
        self._probe.stop()
        self._cycle_queue.clear()
        self._pending = None
        self._after_load = None
        if self.cycling.isChecked():
            self.cycling_changed.emit(False)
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


def images_near(project, lat: float, lon: float, distance_m: float,
                exclude: str = "") -> list:
    """The project's images covering (lat, lon), or within ``distance_m``
    of it: its place lies on the image, or within that many metres of
    its edges (by the image's own metres a pixel)."""
    out = []
    for image in project.images.values():
        if image.path == exclude or not image.original_width:
            continue
        try:
            place = image.latlon_to_pixel(lat, lon)
        except Exception:  # noqa: BLE001 - a broken transform: not near
            place = None
        if place is None:
            continue
        margin = 0.0
        if distance_m > 0:
            per = metres_per_pixel(image)
            if per is None:
                continue
            margin = distance_m / per[0]
        x, y = place
        if (-margin <= x <= image.original_width + margin
                and -margin <= y <= image.original_height + margin):
            out.append(image)
    return out
