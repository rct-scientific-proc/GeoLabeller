"""Main application window."""
import hashlib
from collections import deque
import html
import json
import math
import os
from contextlib import contextmanager
import dataclasses
import platform
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import rasterio
from pyproj import Transformer
from PyQt5.QtCore import (Qt, Qt as QtCore_Qt, QTimer, QEvent, QThread,
                          QObject, QUrl, pyqtSignal)
from PyQt5.QtGui import QColor, QCursor, QDesktopServices, QKeyEvent
from PyQt5.QtWidgets import (
    QMainWindow,
    QSplitter,
    QAction,
    QActionGroup,
    QFileDialog,
    QStatusBar,
    QLabel,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QMessageBox,
    QProgressDialog,
    QApplication,
    QProgressBar,
    QInputDialog,
    QWidget)

from .axis_ruler import MapCanvasWithAxes
from .canvas import (MapCanvas, CanvasMode, CYCLE_MODES, STEP_CYCLE_MODES,
                     AsyncFileLoaderThread, LoadCancelled, TiledLayer,
                     MARKERS_DOTS, MARKERS_EVERY, MARKERS_ONE, MARKER_MODES,
                     PIXEL_ZONE_SCALE, _emit_safely, crs_placeable)
from .class_editor import (ClassEditorDialog, DescriptionEditorDialog,
                           MaskNameEditorDialog, RenameClassDialog)
from .close_labels import CloseLabelsWindow
from . import hover_snippet
from .goto_location import (GoToLocationDialog, WaypointDialog,
                            format_lat_lon)
from .labels import (CONFIDENCE_UNSET, REVIEW_ACCEPTED, REVIEW_RECHECK,
                     REVIEW_REJECTED, LabelProject, canonical_path,
                     combine_projects, geodesic_distance, mask_names_in_use,
                     valid_confidence, valid_review)
from .layer_panel import CombinedLayerPanel
from .optimize_export import (OptimizeExportDialog, OptimizeWorker,
                              plan_output_paths)
from .h5_export import (EXAMPLES_ALL, EXAMPLES_OBJECT,
                        EXAMPLES_OBJECT_VISIBLE, EXAMPLES_VISIBLE,
                        ExportImage, H5ExportDialog, H5ExportWorker,
                        HARD_NEGATIVE, NEGATIVES_ALL, NEGATIVES_FLAGGED,
                        NEGATIVES_SAME, NEGATIVES_VISIBLE, centered_window,
                        estimate_export, listed_problems, load_last_options,
                        save_last_options)
from .debug_log import debug, debug_log, DebugConsole
from .shortcuts import SHIFTED_DIGITS, ShortcutsDialog
from . import (display_settings, duplicates, gdal_config, identity,
               kml_export, known_objects, recent, reseat, settings_scope,
               waypoint_io)
from .about import AboutDialog
from .release_notes import ReleaseNotesDialog
from .history import EditHistory
from .orientation_math import pixel_angle_from_heading
from .display_dialog import DisplaySettingsDialog
from .gt_import import apply_import, confirm_import, plan_import
from .model_review.importer import apply_verdicts, name_kept_labels
from .model_review.window import ModelReviewWindow
from .model_review.learner import checked as learning_checked
from .confidence_review.ratings import SUGGESTED_KEY
from .confidence_review.window import SuggestWindow
from .detection.window import FindObjectsWindow
from .model_review.ledger import OUTCOME_KEY
from .relocate import (RelocateImagesDialog, RemoveMissingImagesDialog,
                       missing_images, silently_resolve)
from .snippet_editor import SnippetEditor
from .snippet_editor.size_section import shares_with_linked, size_text
from .snippet_panel import SnippetPanel
from .snippets import SnippetLoader, cached_band_scaling
from .value_probe import ValueProbe, read_values
from .resources import howto_path, icd_path
from .version import app_title, app_version


class GroupMemoryWorker(QObject):
    """Worker that reprojects layer pixel data off the UI thread for preloading.

    To avoid racing the renderer, it never mutates the live TiledLayer objects.
    Each layer is loaded into a throwaway TiledLayer on the worker thread and
    the finished RGBA buffer + metadata is emitted via ``layer_ready``; the main
    thread applies it to the real layer (see
    ``MainWindow._on_preload_layer_ready``). This mirrors the throwaway-layer
    pattern already used for background overview-level loads (_LevelLoadRunnable).
    """

    progress = pyqtSignal(int, int)         # (current, total)
    layer_ready = pyqtSignal(str, object)   # (layer_id, result dict)
    finished = pyqtSignal()
    error = pyqtSignal(str, str)            # (layer_id, error_message)

    def __init__(self, layers: list[tuple[str, str, bool, dict]]):
        """Initialize the worker.

        Args:
            layers: List of (layer_id, file_path, geo, header) tuples to
                preload. Only identifiers and load parameters are passed -
                never the live TiledLayer - so nothing shared with the
                renderer is touched off the UI thread. ``header`` is that
                layer's TiledLayer.header_metadata(), a plain dict, which
                saves the throwaway layer a second read of the file.
        """
        super().__init__()
        self._layers = layers
        self._cancelled = False

    def cancel(self):
        """Request cancellation; processing stops before the next layer."""
        self._cancelled = True

    def process(self):
        """Reproject each layer off-thread and emit its data for the UI thread.

        The whole body is guarded. An exception escaping a slot running on a
        QThread takes the process down on Windows - no traceback, no
        summary, and the progress dialog left waiting on a `finished` that
        never comes. Anything unexpected is reported as an error and the
        run still finishes, the same contract _LevelLoadRunnable.run has
        for the same reason.
        """
        try:
            self._process()
        except Exception as exc:      # noqa: BLE001 - never kill the thread
            debug(f"group preload failed: {type(exc).__name__}: {exc}")
            _emit_safely(self.error, "", f"{type(exc).__name__}: {exc}")
        _emit_safely(self.finished)

    def _process(self):
        """Load each layer in turn; see process() for the guarantees."""
        total = len(self._layers)
        for i, (layer_id, file_path, geo, metadata) in enumerate(
                self._layers):
            if self._cancelled:
                break
            try:
                # Load into a throwaway layer so the live layer (which the
                # renderer may read at any time) is never mutated here.
                tmp = TiledLayer(file_path, lazy=True, geo=geo,
                                 metadata=metadata)
                # Polled between the read and each reproject pass. Without
                # it the only cancellation point was between layers, so
                # Cancel - or closing the window - waited out a full-
                # resolution reprojection of up to 150 MP: tens of seconds
                # on a large mosaic, with the window not repainting.
                tmp.ensure_loaded(cancel_check=lambda: self._cancelled)
                result = {
                    'rgba': tmp._rgba_data,
                    'width': tmp._width,
                    'height': tmp._height,
                    'bounds': tmp.bounds,
                    'full_width': tmp._full_width,
                    'full_grid': tmp._full_grid,
                    'wraps': tmp._wraps,
                    'full_height': tmp._full_height,
                    'overviews': tmp._overviews,
                    'level_dims': tmp._src_level_dims,
                    'src_crs': tmp._src_crs,
                    'src_transform': tmp._src_transform,
                    'src_width': tmp._src_width,
                    'src_height': tmp._src_height,
                    'level': tmp._loaded_level,
                    'data_fraction': tmp._data_fraction,
                }
                self.layer_ready.emit(layer_id, result)
            except LoadCancelled:
                break
            except Exception as e:
                self.error.emit(layer_id, str(e))
            self.progress.emit(i + 1, total)


def get_recovery_dir() -> Path:
    """Get the directory for recovery files (platform-specific).

    Made here when it can be. When it cannot - a roaming profile on a
    share that is offline, ``.geolabel`` there as a file - the path is
    returned all the same: this runs at import, and the mkdir raising
    there was "GeoLabeller failed to start" (hunt M11, 2.10.2). Arming
    crash detection then fails on that folder and says, once, that crash
    recovery is not active; nothing else needs the folder to exist.
    """
    if platform.system() == "Windows":
        base = Path(os.environ.get("APPDATA", tempfile.gettempdir()))
    else:
        base = Path.home()
    recovery_dir = base / ".geolabel"
    try:
        recovery_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return recovery_dir


# Recovery file paths
RECOVERY_DIR = get_recovery_dir()
RECOVERY_FILE = RECOVERY_DIR / "recovery.geolabel"
CRASH_MARKER_FILE = RECOVERY_DIR / ".running"
# Declined recovery copies, set aside under dated names: how many stay.
KEPT_RECOVERIES = 5

# Auto-save interval in milliseconds (60 seconds)
AUTOSAVE_INTERVAL_MS = 60000
RECOVERY_SOON_MS = 5000

# Sidecar suffixes GDAL discovers by listing an image's directory: world
# files, external overviews/statistics, projection and mask files. When a
# directory scan sees NONE of these, the header-reading loader can tell
# GDAL to skip that per-open listing, which costs almost half of an open.
_SIDECAR_SUFFIXES = gdal_config.SIDECAR_SUFFIXES


def scan_directory_images(root_path: Path) -> "tuple[list, bool]":
    """One walk of a directory: (sorted image files, sidecars present?).

    A single os.walk replaces one rglob per extension pattern, and the same
    pass answers whether any GDAL sidecar file exists anywhere in the tree -
    which decides whether header opens may skip GDAL's per-open directory
    listing (see AsyncFileLoader.set_files). Unknown files (a .geolabel, a
    readme) are neither images nor sidecars and change nothing.
    """
    image_files = []
    has_sidecars = False
    for dirpath, _dirnames, filenames in os.walk(root_path):
        here = False
        for name in filenames:
            lower = name.lower()
            if lower.endswith((".tif", ".tiff")):
                image_files.append(Path(dirpath) / name)
            elif lower.endswith(_SIDECAR_SUFFIXES):
                has_sidecars = here = True
        # Every later open in this folder - level loads, detail tiles,
        # snippets - can then skip GDAL's listing without listing it again.
        gdal_config.note_directory(dirpath, here)
    return sorted(set(image_files)), has_sidecars


def local_crs_notice(count: int) -> str:
    """What an add says, once, of the images whose CRS has no path to
    the map - a site grid, a LOCAL_CS - and which it therefore added as
    plain pictures (canvas.crs_placeable; bug hunt 2026-11-16 M4)."""
    if count == 1:
        return ("1 image has a local coordinate system and was added as "
                "a plain picture")
    return (f"{count} images have a local coordinate system and were "
            "added as plain pictures")


def _recorded_plain(image) -> bool:
    """Does the project record no georeferencing for ``image`` - no
    affine and no CRS - as for a plain picture? What a group under
    Non-Georeferenced may reach of the images it has no row for (retest
    panels R1, 2.10.3)."""
    return image.affine_coeffs is None and image.crs_key() is None

# How many images either side of the current one a cycle mode reads ahead.
# What is then kept in memory is capped by the canvas (WARM_MAX_PIXELS), so
# raising this widens the read-ahead without uncapping what it costs.
CYCLE_PREFETCH_RADIUS = 1


def _write_recovery_snapshot(
        snapshot: dict, recovery_path: Path, crash_marker_path: Path,
        report=None):
    """Write a recovery snapshot to disk on a background thread.

    Uses compact JSON separators (no indentation) since the recovery file is
    machine-read, and writes via a temp file + atomic rename so a crash
    during write never leaves the recovery file half-serialized.

    ``report`` is called with the failure message when the write fails.
    This used to print() it, which the Windows build (base="gui", no
    stdout) discards entirely: a profile that had gone read-only meant
    every autosave failed in silence, and the user found out that crash
    recovery had never been running only after a crash.
    """
    try:
        tmp_path = recovery_path.with_suffix(recovery_path.suffix + ".tmp")
        # One dumps call, as save() does (2.9.11): json.dump streams in
        # small writes and holds the GIL far longer.
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(snapshot, separators=(",", ":")))
        os.replace(tmp_path, recovery_path)
        crash_marker_path.write_text(datetime.now().isoformat())
    except Exception as e:
        debug(f"autosave write failed: {type(e).__name__}: {e}")
        if report is not None:
            report(f"{type(e).__name__}: {e}")

# Colors for different classes (cycles through these)
CLASS_COLORS = [
    QColor(255, 50, 50),    # Red
    QColor(50, 255, 50),    # Green
    QColor(50, 50, 255),    # Blue
    QColor(255, 255, 50),   # Yellow
    QColor(255, 50, 255),   # Magenta
    QColor(50, 255, 255),   # Cyan
    QColor(255, 128, 0),    # Orange
    QColor(128, 0, 255),    # Purple
]


class MainWindow(QMainWindow):
    """Main window with canvas and layer panel."""

    # Autosave runs on a plain background thread, so a failure there can
    # only reach the UI as a signal. Qt delivers it on the UI thread.
    autosave_failed = pyqtSignal(str)

    def __init__(self):
        """Initialize the window, canvas, layer panel, menus, and project state."""
        super().__init__()
        self._apply_title(app_title())
        self.setMinimumSize(1024, 768)

        # Create the debug logger on the UI thread up front (before any
        # background thread logs) so cross-thread messages queue correctly.
        debug_log()
        self._debug_console: DebugConsole | None = None

        # Label project
        self.project = LabelProject()
        self._project_path: Path | None = None

        # Options (in-memory, default off): when on, measuring one label's
        # length/width propagates to all labels linked to it (same object_id).

        # Async loading state (initialized here to avoid AttributeError)
        self._async_root_path = None
        self._async_group_cache: dict[Path, any] = {}
        self._async_loaded_count = 0
        # Images of the load whose CRS has no path to the map, added as
        # plain pictures: said once, when the load ends (hunt M4).
        self._async_local_crs = 0
        self._async_total_files = 0
        self._async_loader = None
        # Queue for pending file loads
        # A deque: the consumer pops from the front, and list.pop(0) at 17k
        # queued files is its own quadratic shuffle.
        self._async_pending_files: deque = deque()
        # "directory" or "project" - controls post-load behavior
        self._async_mode: str = "directory"
        # Track files that couldn't be found
        self._async_missing_files: list[str] = []
        # Skip adding to project (for Open Project)
        self._async_skip_project_add: bool = False

        # Timer for safe UI updates during async loading (avoids reentrancy
        # issues)
        # Project-wide refreshes coalesce onto one zero-delay timer, so a
        # gesture that changes many labels at once (box link catches a
        # dozen, chain link, unlinking a group) pays for ONE rebuild of the
        # labelled tree and the snippet strip instead of one per label -
        # measured at 14.2 s for a 15-label box link on a 1,500-label
        # project, almost all of it repeated rebuilds.
        self._pending_refreshes: set[str] = set()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._run_pending_refreshes)

        self._async_ui_timer = QTimer()
        self._async_ui_timer.setInterval(50)
        self._async_ui_timer.timeout.connect(self._process_pending_async_files)

        # Undo and redo (app/history.py). A "turn" is one pass of the event
        # loop: a gesture that reports itself several times within one
        # (Box Link emits a link per label) is recorded as one step.
        self._history = EditHistory()
        self._history_turn = 0
        self._history_turn_open = False

        # Cycle mode state
        self._cycle_layers: list[str] = []  # Layer IDs to cycle through
        # Which way the last step went: -1 forward (Space), +1 back. It
        # orders the prefetch, so the likelier image is read first, and
        # says which end of an image's stops a step lands on.
        self._cycle_direction = -1
        # Stops at objects other images' labels put on the image shown
        # (2.10.8, View > Cycling; app/known_objects.py): the image's
        # stops, the one the view is at (-1: none, the image framed), the
        # zoom the user chose at a stop (map metres a screen pixel, in
        # Waterfall too) and the zoom the last stop set (the scene's
        # units), to tell a change of the user's from it.
        self._stops: list = []
        self._stop_index = -1
        self._stop_zoom: float | None = None
        self._stop_scale_set: float | None = None
        # Every object's place, rebuilt when the project has changed
        # (_known_objects); whether an object is on an image's data, and
        # the images covering an Object Cycle's object, for the project.
        self._object_index = None
        self._object_index_key = None
        self._stop_data: dict = {}
        self._covering: dict = {}
        # Current position in cycle (-1 means not started)
        self._cycle_index: int = -1
        # Per cycle mode, the (layers, index) kept while the user steps out
        # of it, so the cycle resumes instead of restarting. See
        # _suspend_cycle. One slot for both modes meant C, V, C lost the
        # C place.
        self._cycle_parked: dict[CanvasMode, tuple[list[str], int]] = {}
        # The run's mode, and the whole selected group behind it (a View
        # Cycle queue is the part of the group that was on screen), so a
        # repeat press can tell "another group" from "the view moved".
        self._cycle_mode: CanvasMode | None = None
        self._cycle_group: list[str] = []
        # The images the cycle switched on itself - the only ones it may
        # hide again. An image the user had on before the cycle reached it
        # stays on: a checked group used to lose its images one by one.
        self._cycle_turned_on: set[str] = set()
        # Where the view was when a View Cycle reached its end. V there
        # runs the queue again while the view has not moved, and takes
        # what is on screen once it has.
        self._cycle_end_view: tuple | None = None
        # An image removed mid-run: the run moves on once the panel has
        # finished removing - one settle for a whole group, not a zoom
        # per image.
        self._cycle_current_removed = False
        self._cycle_settle_timer = QTimer(self)
        self._cycle_settle_timer.setSingleShot(True)
        self._cycle_settle_timer.timeout.connect(
            self._settle_cycle_after_removal)
        # Space was pressed on the final image. The run stays - Ctrl+Space
        # must still go back - but C (or V) now means "start again".
        self._cycle_at_end = False
        # The image the cycle itself last switched on. A cycle shows one
        # image at a time, and that has to hold across the join between
        # one cycle and the next too: finishing a group now stays on its
        # final image, so without this the next cycle - another group, or
        # the same one again - started with the old image still showing.
        # Kept through a detour on purpose (the detour may be FOR that
        # image); forgotten only by being hidden. Layer ids are never
        # reused, so a stale one can only miss, never hit another layer.
        self._cycle_shown: str | None = None
        # Object Cycle (2026-11-19): the linked object being cycled, the
        # label a start asked for (the stop it opens on), and for each
        # stop - a layer - the object's label on it.
        self._object_cycle_object: str | None = None
        self._object_cycle_start: int | None = None
        self._object_cycle_views: dict[str, int] = {}
        # Waterfall mode: the group laid out raw, and the images of it the
        # user had switched on - off while it shows one at a time, back on
        # on the way out.
        self._waterfall_group: list[str] = []
        self._waterfall_hid: list[str] = []

        # Last "Go to Coordinates" entry, re-filled next time it opens.
        self._goto_defaults: dict = {}

        # Auto-save timer for crash recovery
        self._autosave_timer = QTimer()
        self._autosave_timer.setInterval(AUTOSAVE_INTERVAL_MS)
        self._autosave_timer.timeout.connect(self._autosave_recovery)
        # A recovery snapshot brought forward after an edit, so a crash in
        # the middle of painting costs seconds rather than up to a minute.
        # Single-shot and restarted by each edit, so a burst of strokes
        # writes once when it settles.
        self._recovery_soon_timer = QTimer()
        self._recovery_soon_timer.setSingleShot(True)
        self._recovery_soon_timer.setInterval(RECOVERY_SOON_MS)
        self._recovery_soon_timer.timeout.connect(self._autosave_recovery)
        # The digest of the project as last saved or opened; None for a
        # recovered session, which has never been saved anywhere.
        self._saved_digest: "str | None" = None
        # ...and where the history stood then: an undo or redo landing
        # anywhere else is a change without hashing the project (2.9.15).
        self._saved_position: "tuple | None" = None
        # The project file as this window last read or wrote it (see
        # _file_state); None until a project is opened or saved.
        self._file_seen: "tuple | None" = None

        # Background autosave plumbing: a single worker thread at a time
        # writes the recovery file. The snapshot dict is always built on
        # the UI thread (so it sees a consistent project state), then the
        # JSON serialization + atomic file write run on a daemon thread.
        self._autosave_thread: threading.Thread | None = None

        # Group preload worker state (background reproject into memory). The
        # dialog/thread/worker refs are kept so the main-thread slots can reach
        # them and so the QThread/worker aren't garbage-collected mid-run.
        self._group_mem_thread: QThread | None = None
        self._group_mem_worker: GroupMemoryWorker | None = None
        self._group_mem_dialog = None
        self._group_mem_total = 0
        self._group_mem_errors: list = []
        # Said once per session: repeating it every minute would be noise,
        # and the first one is the one that matters.
        self._autosave_warned = False
        self.autosave_failed.connect(self._on_autosave_failed)
        self._group_mem_label = ""

        # Optimized-export worker state (background tiled/pyramid conversion).
        self._optimize_thread: QThread | None = None
        self._optimize_worker: OptimizeWorker | None = None
        self._optimize_dialog = None
        self._optimize_total = 0

        # HDF5-dataset export worker state.
        self._h5_thread: QThread | None = None
        self._h5_worker: H5ExportWorker | None = None
        self._h5_dialog = None
        self._h5_total = 0
        # The one window for everything recorded per snippet - masks,
        # orientation, confidence (2.0.0; it replaced the separate Mask
        # and Orientation Editor windows). Created on first open.
        self._snippet_editor = None
        # The Model Review window (app/model_review): the model team's
        # mistakes, labelled and imported. Created on first open, closed
        # when the project is replaced.
        self._model_review = None
        # The suggested-ratings window (2.11.0), while it is open.
        self._confidence_suggest = None
        self._cleaner = None            # Labels > Clean Close Labels...
        self._find_objects = None       # Labels > Find Objects... (2026-12-09)
        # View > Hover Snippet (app/hover_snippet, 2.9.2): the window,
        # the loader that reads for it, and the label it is wanted for.
        self._hover_popup = None
        self._hover_loader = None
        self._hover_wanted = None
        # Images a group removal just deleted, so the row removal that
        # follows in the same gesture does not scan the project for each
        # (audit 2026-11-05 P3); and whether anything has changed since
        # the last recovery snapshot (P4).
        self._removed_by_group: set = set()
        self._recovery_dirty = True
        # Last-used export settings, so a re-export doesn't start from scratch.
        # An existing target file's own settings still take precedence.
        # Kept in the settings, so a restart remembers them too (3.0.0).
        self._h5_last_options: dict = load_last_options()


        self._setup_ui()
        self._setup_menu()
        self._setup_modes()

        # Read the previous session's marker BEFORE arming this one -
        # _start_crash_detection writes the file _check_for_recovery would
        # otherwise find, so the check always said "crashed" and every
        # clean-but-unsaved exit produced a false recovery prompt.
        crashed_last_time = CRASH_MARKER_FILE.exists()
        self._start_crash_detection()
        # An empty project has nothing to lose. Before the recovery check,
        # which replaces this with a "recovered" baseline if it restores.
        self._set_saved_baseline()
        self._check_for_recovery(crashed_last_time)
        # First start: ask who is working, once the window is up. Never in
        # a test run or a scripted one, which must not stop to ask.
        if not identity.current_user() and not settings_scope.is_redirected():
            QTimer.singleShot(0, self._switch_user)

    # -- unsaved changes ----------------------------------------------------

    def _apply_title(self, text: str):
        """Set the window title with room for Qt's modified marker."""
        self.setWindowTitle(f"{text}[*]")

    def _set_saved_baseline(self, recovered: bool = False,
                            data: "dict | None" = None):
        """Record the project as it is now as what is safely on disk.

        Called after a successful save, after opening a project, and for a
        new project. A recovered session has no baseline at all: it was
        never saved anywhere, so any content it has is unsaved.
        """
        self._saved_digest = (None if recovered
                              else self.project.content_digest(data))
        self._saved_position = (None if recovered
                                else self._history.position())
        self.setWindowModified(recovered)
        self._push_save_state()

    def _has_unsaved_changes(self) -> bool:
        """Would closing now lose anything?

        Decided by content: the project's digest against the one recorded
        when it was last saved or opened. Nothing here depends on an edit
        having reported itself, so no edit path - including a direct
        assignment to a label's masks - can slip past, and changing
        something back to how it was is correctly not a change.
        """
        current = self.project.content_digest()
        if self._saved_digest is None:
            return current != LabelProject().content_digest()
        return current != self._saved_digest

    def _mark_unsaved(self):
        """Show that something has changed since the last save.

        Only the live signs - the title's asterisk and the Snippet
        Editor's status line - follow this. Whether closing asks is decided by
        _has_unsaved_changes, which does not rely on being told.
        """
        self.setWindowModified(True)
        self._push_save_state(stored=True)
        self._recovery_dirty = True
        # A suggested rating stands only while its label is as it was
        # (2.11.1: rated in the editor, it stayed in the grid).
        if self._confidence_suggest is not None:
            self._confidence_suggest.sync_soon()

    def _push_save_state(self, stored: bool = False,
                         label_id: "int | None" = None):
        """Tell the Snippet Editor, if it is open, where the work stands."""
        editor = getattr(self, "_snippet_editor", None)
        if editor is None:
            return
        name = self._project_path.name if self._project_path else None
        if self.isWindowModified():
            what = (f"Masks for label #{label_id}" if label_id is not None
                    else "Your changes")
            where = (f"not yet saved to {name}" if name
                     else "not yet saved - this project has no file yet")
            text, saved = (
                f"\N{CHECK MARK} {what} stored in the project, {where}. "
                "Press Ctrl+S or Save Project to write it to disk.", False)
        elif name:
            text, saved = (f"\N{CHECK MARK} All changes saved to {name} at "
                           f"{datetime.now():%H:%M:%S}.", True)
        else:
            text, saved = "Nothing to save yet.", True
        editor.set_save_state(text, saved=saved)

    def _ask_save_changes(self, action: str) -> str:
        """Ask whether to save first: "save", "discard" or "cancel".

        Its own method so tests can answer it - a real modal box under the
        offscreen platform takes the process down.
        """
        name = self._project_path.name if self._project_path else "this project"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Unsaved Changes")
        box.setText(f"Save changes to {name} before you {action}?")
        box.setInformativeText(
            "Labels, masks and other edits made since the last save will be "
            "lost if you don't save them.")
        box.setStandardButtons(
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        choice = box.exec_()
        if choice == QMessageBox.Save:
            return "save"
        if choice == QMessageBox.Discard:
            return "discard"
        return "cancel"

    def _confirm_unsaved_changes(self, action: str) -> bool:
        """True when it is safe to go ahead and drop the current project.

        Asks only when there is something to lose. "Save" proceeds only if
        the save actually happened: a Save As the user cancels, or a save
        that fails, keeps the project open rather than losing it on the
        way out of the attempt to keep it.
        """
        # The Model Review window's verdicts first: they never dirty the
        # project, so a clean project used to take the window down with
        # them unasked (audit 2026-10-28, 2.9.11).
        review = self._model_review
        if review is not None and review.pending() \
                and not review._confirm_discard(f"{action.capitalize()} anyway?"):
            return False
        # ...and the suggested-ratings window's corrections, which are
        # not in the project either until accepted (2.11.1: a new project
        # dropped them unasked). Saved, they are in the project - before
        # it is asked about below.
        suggest = self._confidence_suggest
        if suggest is not None and not suggest.settle_corrections():
            return False
        if not self._has_unsaved_changes():
            return True
        choice = self._ask_save_changes(action)
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        self._save_project()
        return not self._has_unsaved_changes()

    def _setup_ui(self):
        """Set up the main UI layout."""
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)

        # Combined layer panel on the left (includes labeled images panel)
        self.layer_panel = CombinedLayerPanel()
        splitter.addWidget(self.layer_panel)

        # Install event filter on tree widget to intercept Space key in cycle
        # mode
        self.layer_panel.tree.installEventFilter(self)

        # Map canvas with axes on the right
        self.canvas = MapCanvas()
        self.canvas_with_axes = MapCanvasWithAxes(self.canvas)
        splitter.addWidget(self.canvas_with_axes)

        # Snippet sidebar on the far right: every label as its exported
        # pixels. Hidden until asked for (View > Snippet Panel).
        self.snippet_panel = SnippetPanel()
        self.snippet_panel.hide()
        splitter.addWidget(self.snippet_panel)

        # Set initial sizes (layer panel smaller than canvas)
        splitter.setSizes([250, 774, 0])
        self._splitter = splitter   # so opening the snippet panel can widen it

        self.setCentralWidget(splitter)

        # Set up status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        # Progress indicator for async operations
        self.progress_indicator = QProgressBar()
        self.progress_indicator.setMinimumWidth(200)
        self.progress_indicator.setMaximumWidth(300)
        self.progress_indicator.setMaximumHeight(16)
        self.progress_indicator.setTextVisible(True)
        self.progress_indicator.setFormat("%p% (%v/%m)")
        self.progress_indicator.hide()  # Hidden by default
        self.statusBar.addPermanentWidget(self.progress_indicator)

        self.coord_label = QLabel("")
        self.coord_label.setTextFormat(Qt.RichText)
        self.statusBar.addPermanentWidget(self.coord_label)
        self._coord_text = ""          # where the cursor is
        self._value_text = ""          # what is under it (2.8.1)
        self._value_probe = ValueProbe(self)
        self._value_probe.ready.connect(self._on_value_probed)
        # Labelled images whose files changed size since the project
        # recorded them, looked for after a project opens (2.8.6).
        self._size_check = reseat.SizeCheck(self)
        self._size_check.done.connect(self._on_sizes_checked)

        # Selected group label for cycle mode
        self.group_label = QLabel("")
        self.group_label.setStyleSheet("color: #0066cc; font-weight: bold;")
        self.statusBar.addPermanentWidget(self.group_label)

        # Who is working (app/identity.py): what they do carries the name.
        self.user_label = QLabel("")
        self.user_label.setToolTip(
            "Labels, masks, ratings and reviews record who made them. "
            "File > Switch User... changes it.")
        self.statusBar.addPermanentWidget(self.user_label)
        self._show_user()

        # Connect signals
        self.layer_panel.layer_visibility_changed.connect(
            self.canvas.set_layer_visibility)
        self.layer_panel.layers_reordered.connect(
            self.canvas.update_layer_order)
        self.layer_panel.layer_group_changed.connect(
            self._on_layer_group_changed)
        self.layer_panel.groups_moved.connect(self._on_groups_moved)
        self.layer_panel.hard_negative_unflag_requested.connect(
            self._on_hard_negative_toggled)
        self.layer_panel.zoom_to_layer_requested.connect(
            self._zoom_to_layer_requested)
        self.layer_panel.reveal_label_requested.connect(self._reveal_label)
        self.snippet_panel.reveal_requested.connect(self._reveal_label)
        self.layer_panel.layer_removed.connect(self.canvas.remove_layer)
        self.layer_panel.layer_removed.connect(self._forget_cycled_layer)
        # Display Settings: the canvas and every snippet read ask the
        # project which settings draw an image.
        self._display_dialog = None
        self.canvas.set_display_resolver(self._display_for_layer)
        display_settings.set_resolver(self._display_for_image)
        self.layer_panel.group_display_requested.connect(
            self._open_display_settings)
        # The batch signal carries the file paths (the canvas has already
        # dropped its layers by then): delete the images and their labels
        # from the PROJECT and refresh everything that listed them.
        self.layer_panel.layers_removed.connect(self._on_layers_removed)
        self.layer_panel.groups_removed.connect(self._on_groups_removed)
        # The panel's removal confirmation states what will actually be
        # deleted; only the project knows the counts.
        self.layer_panel.main_panel.removal_describer = \
            self._describe_layer_removal

        # Connect batch visibility progress signals for group toggle
        self.layer_panel.batch_visibility_started.connect(
            self._on_batch_visibility_started)
        self.layer_panel.batch_visibility_progress.connect(
            self._update_progress)
        self.layer_panel.batch_visibility_finished.connect(self._hide_progress)

        # Connect group memory management signals
        self.layer_panel.group_preload_requested.connect(
            self._on_group_preload_requested)
        self.layer_panel.group_free_requested.connect(
            self._on_group_free_requested)
        self.layer_panel.group_location_edit_requested.connect(
            self._on_group_location_edit)

        self.canvas.export_object_requested.connect(
            self._export_object_of_label)
        self.layer_panel.export_object_requested.connect(
            lambda object_id: self._export_object_snippets([object_id]))
        self.canvas.layer_load_failed.connect(self._on_layer_load_failed)
        self.canvas.coordinates_changed.connect(self._update_coordinates)
        self.canvas.cursor_probe.connect(self._on_cursor_probe)
        self.canvas.layer_read.connect(self._on_layer_read)
        self.canvas.label_placed.connect(self._on_label_placed)
        self.canvas.label_removed.connect(self._on_label_removed)
        self.canvas.label_hover_requested.connect(self._on_label_hover)
        self.canvas.label_hover_ended.connect(self._on_label_hover_ended)
        self.canvas.labels_linked.connect(self._on_labels_linked)
        self.canvas.label_unlinked.connect(self._on_label_unlinked)
        self.canvas.object_cycle_requested.connect(self._start_object_cycle)
        self.canvas.find_objects_near_requested.connect(
            self._find_objects_near)
        self.canvas.label_describe_requested.connect(self._describe_label)
        self.canvas.label_group_id_requested.connect(self._edit_group_id)
        self.canvas.label_class_change_requested.connect(
            self._on_label_class_changed)
        self.canvas.link_mode_changed.connect(self._on_link_mode_changed)
        self.canvas.move_mode_changed.connect(self._on_link_mode_changed)
        self.canvas.label_move_requested.connect(
            self._on_label_move_requested)
        self.canvas.label_rejected.connect(
            lambda message: self.statusBar.showMessage(message, 4000))
        self.canvas.ruler_changed.connect(self._on_ruler_changed)
        self.canvas.hide_layers_outside_view.connect(
            self.layer_panel.uncheck_layers)
        self.canvas.show_layers_in_view.connect(self.layer_panel.check_layers)
        # "Unselect layer" on a right-clicked image: same uncheck path, so
        # the panel checkboxes and the canvas stay in sync.
        self.canvas.layer_unselect_requested.connect(
            lambda layer_id: self.layer_panel.uncheck_layers([layer_id]))
        self.canvas.toggle_layer_visibility_requested.connect(
            self.layer_panel.toggle_layer_visibility)
        self.canvas.cycle_next_requested.connect(self._cycle_to_next_layer)
        self.canvas.cycle_prev_requested.connect(self._cycle_to_prev_layer)
        self.canvas.chain_link_changed.connect(self._on_chain_link_changed)

        # Waypoints: raised either from the map (right-click) or the panel.
        self.canvas.waypoint_add_requested.connect(self._add_waypoint_at)
        self.canvas.hard_negative_toggle_requested.connect(
            self._on_hard_negative_toggled)
        self.canvas.waypoint_goto_requested.connect(self._goto_waypoint)
        self.canvas.waypoint_rename_requested.connect(self._rename_waypoint)
        self.canvas.waypoint_remove_requested.connect(self._remove_waypoint)
        self.layer_panel.waypoint_add_requested.connect(
            self._add_waypoint_by_coordinates)
        self.layer_panel.waypoint_goto_requested.connect(self._goto_waypoint)
        self.layer_panel.waypoint_rename_requested.connect(
            self._rename_waypoint)
        self.layer_panel.waypoint_remove_requested.connect(
            self._remove_waypoint)
        self.layer_panel.waypoints_visibility_changed.connect(
            self.canvas.set_waypoints_visible)

    def _on_chain_link_changed(self, active: bool, message: str):
        """Sync the Chain Link switch and status bar with the canvas."""
        self.chain_link_action.setChecked(active)
        self._show_mode(self.canvas._mode)
        if message:
            self.statusBar.showMessage(message, 0)
        elif not active:
            self.statusBar.clearMessage()

    def _setup_menu(self):
        """Set up the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        # New Project
        new_project_action = QAction("&New Project", self)
        new_project_action.setShortcut("Ctrl+N")
        new_project_action.triggered.connect(self._new_project)
        file_menu.addAction(new_project_action)

        # Open Project
        open_project_action = QAction("&Open Project...", self)
        open_project_action.setShortcut("Ctrl+Shift+P")
        open_project_action.triggered.connect(self._open_project)
        file_menu.addAction(open_project_action)

        # Open Recent - filled in as it drops down, so it is right
        # whatever has been opened or saved since the window was built.
        self.recent_menu = file_menu.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)

        # Save Project
        save_project_action = QAction("&Save Project", self)
        save_project_action.setShortcut("Ctrl+S")
        save_project_action.triggered.connect(self._save_project)
        file_menu.addAction(save_project_action)

        # Save Project As
        save_as_action = QAction("Save Project &As...", self)
        save_as_action.setShortcut("Ctrl+Shift+S")
        save_as_action.triggered.connect(self._save_project_as)
        file_menu.addAction(save_as_action)

        locate_action = QAction("&Locate Missing Images...", self)
        locate_action.setStatusTip(
            "Find this project's images on this machine when the recorded "
            "paths came from another one")
        # Through a lambda: triggered carries "checked", and connected
        # straight to the method it arrived as known_paths - False, which
        # is not a list of paths. From the menu this never opened.
        locate_action.triggered.connect(lambda: self._offer_relocation())
        file_menu.addAction(locate_action)

        # ...and for the ones that are not coming back.
        remove_missing_action = QAction("Remove &Missing Images...", self)
        remove_missing_action.setStatusTip(
            "Take images that cannot be found out of the project, with "
            "their labels")
        remove_missing_action.triggered.connect(
            lambda: self._offer_missing_removal())
        file_menu.addAction(remove_missing_action)

        # ...and for imagery cropped since it was labelled (2.8.6).
        reseat_action = QAction("Re-seat Labels to &Imagery...", self)
        reseat_action.setStatusTip(
            "Put the labels right on imagery whose files were cropped "
            "since they were labelled - by the georeferencing, one undo "
            "step")
        reseat_action.triggered.connect(lambda: self._reseat_labels())
        file_menu.addAction(reseat_action)

        # ...and for a session that ended unexpectedly (2.9.15).
        recovery_action = QAction("Open &Recovery...", self)
        recovery_action.setStatusTip(
            "Open a recovery copy as an unsaved session: the one from a "
            "session that ended unexpectedly, or one set aside when its "
            "offer was declined")
        recovery_action.triggered.connect(lambda: self._open_recovery())
        file_menu.addAction(recovery_action)

        file_menu.addSeparator()

        # Add GeoTIFF action
        add_action = QAction("&Add GeoTIFF...", self)
        add_action.setShortcut("Ctrl+O")
        add_action.triggered.connect(self._add_geotiff)
        file_menu.addAction(add_action)

        # Add Directory action
        add_dir_action = QAction("Add &Directory...", self)
        add_dir_action.setShortcut("Ctrl+Shift+O")
        add_dir_action.triggered.connect(self._add_directory)
        file_menu.addAction(add_dir_action)

        file_menu.addSeparator()

        # Combine Projects
        combine_action = QAction("&Combine Projects...", self)
        combine_action.triggered.connect(self._combine_projects)
        file_menu.addAction(combine_action)

        # Import Ground Truth - another machine's labels, matched onto the
        # images loaded here by filename
        import_gt_action = QAction("&Import Ground Truth...", self)
        import_gt_action.setStatusTip(
            "Add the labels from a GT file made on another computer, "
            "matched to the images loaded here by filename")
        import_gt_action.triggered.connect(self._import_ground_truth)
        file_menu.addAction(import_gt_action)

        # Import Waypoints - a GPX file, or another project's waypoints
        # (Import Ground Truth leaves those alone on purpose)
        import_waypoints_action = QAction("Import &Waypoints...", self)
        import_waypoints_action.setStatusTip(
            "Add the waypoints in a GPX file or another GeoLabeller project")
        import_waypoints_action.triggered.connect(self._import_waypoints)
        file_menu.addAction(import_waypoints_action)

        # What becomes of an imported label that lands on one already
        # here (2.8.11): a setting, for every import.
        import_options_action = QAction("Import &Options...", self)
        import_options_action.setStatusTip(
            "What becomes of an imported label that lands on a label "
            "already here: keep the old, the new, both, or ask")
        import_options_action.triggered.connect(self._import_options)
        file_menu.addAction(import_options_action)

        file_menu.addSeparator()
        # Who is working - on a shared machine, each person switches in.
        switch_user_action = QAction("Switch &User...", self)
        switch_user_action.setStatusTip(
            "Set the user name your labels, masks, ratings and reviews "
            "record")
        switch_user_action.triggered.connect(self._switch_user)
        file_menu.addAction(switch_user_action)

        file_menu.addSeparator()

        # Exit action
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Labels menu
        # Edit menu: undo and redo of every edit to labels, flags, presets
        # and waypoints. The items name the step they would take.
        edit_menu = menubar.addMenu("&Edit")
        self.undo_action = QAction("&Undo", self)
        self.undo_action.setShortcuts(["Ctrl+Z"])
        self.undo_action.triggered.connect(self._undo)
        edit_menu.addAction(self.undo_action)
        self.redo_action = QAction("&Redo", self)
        self.redo_action.setShortcuts(["Ctrl+Y", "Ctrl+Shift+Z"])
        self.redo_action.triggered.connect(self._redo)
        edit_menu.addAction(self.redo_action)
        self._history.on_change(self._update_undo_actions)
        self._update_undo_actions()

        labels_menu = menubar.addMenu("&Labels")

        # Edit Classes
        edit_classes_action = QAction("Edit &Classes...", self)
        edit_classes_action.triggered.connect(self._edit_classes)
        labels_menu.addAction(edit_classes_action)

        # A class's name changed everywhere, its labels kept (2.9.2).
        rename_class_action = QAction("&Rename Class...", self)
        rename_class_action.setStatusTip(
            "Give a class a new name on every label that has it, keeping "
            "the labels")
        rename_class_action.triggered.connect(self._rename_class)
        labels_menu.addAction(rename_class_action)

        edit_descriptions_action = QAction("Edit &Descriptions...", self)
        edit_descriptions_action.setStatusTip(
            "Preset descriptions applied to newly placed labels "
            "(Shift+1-9 to switch, Shift+0 for none)")
        edit_descriptions_action.triggered.connect(self._edit_descriptions)
        labels_menu.addAction(edit_descriptions_action)

        edit_mask_names_action = QAction("Edit &Mask Names...", self)
        edit_mask_names_action.setStatusTip(
            "Preset mask names offered by the Snippet Editor when a mask "
            "is added")
        edit_mask_names_action.triggered.connect(self._edit_mask_names)
        labels_menu.addAction(edit_mask_names_action)

        snippet_action = QAction("&Snippet Editor...", self)
        snippet_action.setStatusTip(
            "Orient snippets and paint their masks - one window for "
            "everything recorded per snippet")
        snippet_action.triggered.connect(self._open_snippet_editor)
        labels_menu.addAction(snippet_action)

        review_action = QAction("&Model Review...", self)
        review_action.setStatusTip(
            "The model team's mistakes, looked at and labelled: chips from "
            "a JSON file, imported as labels")
        review_action.triggered.connect(self._open_model_review)
        labels_menu.addAction(review_action)

        # Find Objects: a detector trained on the project's labels proposes
        # objects on the images nobody has labelled, checked in Model
        # Review (app/detection, 2026-12-09)
        find_action = QAction("Find &Objects...", self)
        find_action.setStatusTip(
            "Train a detector on your labels and let it propose objects on "
            "the images not yet labelled, to check in Model Review")
        find_action.triggered.connect(self._open_find_objects)
        labels_menu.addAction(find_action)

        # Two labels within a few pixels on one image, looked at side by
        # side and thinned (app/close_labels, 2.9.2)
        clean_action = QAction("Clean C&lose Labels...", self)
        clean_action.setStatusTip(
            "Look at every two labels within a distance of each other on "
            "one image, side by side, and remove one, both or neither")
        clean_action.triggered.connect(self._open_cleaner)
        labels_menu.addAction(clean_action)

        # A model per class learned from the ratings people gave, to
        # suggest one for the labels nobody rated (2.11.0).
        suggest_action = QAction("Suggest &Confidence Ratings...", self)
        suggest_action.setStatusTip(
            "Train on the confidence ratings given so far and suggest a "
            "rating for every label without one - to correct, then accept "
            "(needs PyTorch)")
        suggest_action.triggered.connect(self._open_confidence_suggest)
        labels_menu.addAction(suggest_action)

        labels_menu.addSeparator()

        # Moving a label (right-click > Move) onto another image asks
        # first; this is where that is switched off, and back on.
        self.warn_move_action = QAction(
            "&Warn Before Moving a Label to Another Image", self)
        self.warn_move_action.setCheckable(True)
        self.warn_move_action.setChecked(self._warns_before_cross_image_move())
        self.warn_move_action.setStatusTip(
            "Ask before a moved label lands on a different image from the "
            "one it was on")
        self.warn_move_action.toggled.connect(self._set_warn_before_move)
        labels_menu.addAction(self.warn_move_action)

        labels_menu.addSeparator()

        # Clear all labels
        clear_labels_action = QAction("Clear All Labels", self)
        clear_labels_action.triggered.connect(self._clear_all_labels)
        labels_menu.addAction(clear_labels_action)

        # Mode menu: filled by _setup_modes, here for its place in the bar.
        self.mode_menu = menubar.addMenu("&Mode")

        # View menu
        view_menu = menubar.addMenu("&View")

        # Go to a typed latitude/longitude
        goto_action = QAction("&Go to Coordinates...", self)
        goto_action.setShortcut("Ctrl+G")
        goto_action.triggered.connect(self._go_to_coordinates)
        view_menu.addAction(goto_action)

        # Waypoints: named bookmarks, also addable by right-clicking the map
        add_waypoint_action = QAction("Add &Waypoint...", self)
        add_waypoint_action.setShortcut("Ctrl+Shift+W")
        add_waypoint_action.setStatusTip(
            "Save a named latitude/longitude to return to later")
        add_waypoint_action.triggered.connect(self._add_waypoint_by_coordinates)
        view_menu.addAction(add_waypoint_action)

        # How the selected group's imagery is drawn: bands, and brightness,
        # contrast and gamma per channel. Also on a group's right-click.
        display_action = QAction("&Display Settings...", self)
        display_action.setShortcut("Ctrl+D")
        display_action.setStatusTip(
            "Choose the bands the selected group is drawn with, and their "
            "brightness, contrast and gamma")
        display_action.triggered.connect(
            lambda: self._open_display_settings())
        view_menu.addAction(display_action)

        snippet_action = QAction("&Snippet Panel", self)
        snippet_action.setCheckable(True)
        # NOT Ctrl+Shift+S: that is Save Project As, and two actions
        # claiming one chord makes Qt fire neither.
        snippet_action.setShortcut("Ctrl+B")
        snippet_action.setStatusTip(
            "A column of every label's snippet, framed exactly as the "
            "exports write them")
        snippet_action.toggled.connect(self._toggle_snippet_panel)
        view_menu.addAction(snippet_action)

        # The pixel values under the cursor, on the status bar (2.8.1).
        self.value_action = QAction("Pixel &Values in Status Bar", self)
        self.value_action.setCheckable(True)
        self.value_action.setStatusTip(
            "Show every band's value under the cursor on the status bar "
            "- and, through a colour table, the value's colour")
        self.value_action.setChecked(self._pixel_values_wanted())
        self.value_action.toggled.connect(self._on_pixel_values_toggled)
        view_menu.addAction(self.value_action)

        # How a linked object's labels are drawn (2.9.2): a dozen views
        # of one wreck were a dozen circles hiding it.
        markers_menu = view_menu.addMenu("Label &Markers")
        self.marker_actions = QActionGroup(self)
        wanted = self._marker_mode_wanted()
        for mode, text, tip in (
                (MARKERS_EVERY, "&Every Label",
                 "Every label as its own marker, linked or not"),
                (MARKERS_DOTS, "One per Object, the Rest as &Dots",
                 "A linked object is one marker, counting its views; its "
                 "other labels are small dots, still there to click"),
                (MARKERS_ONE, "&One per Object",
                 "A linked object is one marker, counting its views; its "
                 "other labels are not drawn until their image is the "
                 "one shown, or one is picked from a panel")):
            action = QAction(text, self)
            action.setCheckable(True)
            action.setData(mode)
            action.setStatusTip(tip)
            action.setChecked(mode == wanted)
            self.marker_actions.addAction(action)
            markers_menu.addAction(action)
        self.marker_actions.triggered.connect(
            lambda action: self._set_marker_mode(action.data()))
        self.canvas.set_marker_mode(wanted)

        # A label's snippet beside the cursor, Ctrl held (2.9.2).
        hover_menu = view_menu.addMenu("Hover &Snippet (hold Ctrl)")
        self.hover_actions = QActionGroup(self)
        chosen = hover_snippet.hover_px()
        for size in hover_snippet.HOVER_SIZES:
            action = QAction("&Off" if size == 0 else f"{size} px", self)
            action.setCheckable(True)
            action.setData(size)
            action.setStatusTip(
                "No snippet on hovering" if size == 0 else
                f"Hold Ctrl and rest the mouse on a label: its snippet, "
                f"{size} pixels across, beside the cursor")
            action.setChecked(size == chosen)
            self.hover_actions.addAction(action)
            hover_menu.addAction(action)
        self.hover_actions.triggered.connect(
            lambda action: self._set_hover_px(action.data()))
        hover_menu.addSeparator()
        # Turned the way the map shows the image (2.9.16), or as the
        # file's pixels lie - the framing the exports and the editor use.
        self.hover_north_up_action = QAction("Oriented as on the &map", self)
        self.hover_north_up_action.setCheckable(True)
        self.hover_north_up_action.setChecked(hover_snippet.north_up())
        self.hover_north_up_action.setStatusTip(
            "Turn the hover snippet the way the map shows the image - north "
            "up - rather than as its pixels lie in the file, which is how "
            "the exports and the Snippet Editor frame it")
        self.hover_north_up_action.toggled.connect(self._set_hover_north_up)
        hover_menu.addAction(self.hover_north_up_action)
        self.canvas.set_hover_enabled(chosen > 0)

        # Cycle steps that stop at the objects other images' labels put on
        # the image shown, and link a label placed there (2.10.8).
        cycling_menu = view_menu.addMenu("C&ycling")
        self.stop_at_objects_action = QAction(
            "Stop at &Objects Labelled on Other Images", self)
        self.stop_at_objects_action.setCheckable(True)
        self.stop_at_objects_action.setChecked(
            self._cycle_flag(self._STOPS_KEY, False))
        self.stop_at_objects_action.setStatusTip(
            "Cycle, View Cycle, Labeled Cycle and Waterfall stop at each "
            "object other images' labels put on the image and not labelled "
            "on it yet, "
            "zoomed to it with the Class box on its class, then show the "
            "whole image before the next; Object Cycle also visits the "
            "images that cover its object")
        self.stop_at_objects_action.toggled.connect(self._set_stops_wanted)
        cycling_menu.addAction(self.stop_at_objects_action)
        self.link_to_stop_action = QAction(
            "&Link a New Label to the Stop's Object", self)
        self.link_to_stop_action.setCheckable(True)
        self.link_to_stop_action.setChecked(
            self._cycle_flag(self._LINK_STOP_KEY, True))
        self.link_to_stop_action.setEnabled(
            self.stop_at_objects_action.isChecked())
        self.link_to_stop_action.setStatusTip(
            "A label placed at a stop, of the object's class, is linked to "
            "that object - Ctrl+Z undoes the link and keeps the label")
        self.link_to_stop_action.toggled.connect(
            lambda on: settings_scope.settings().setValue(
                self._LINK_STOP_KEY, "true" if on else "false"))
        cycling_menu.addAction(self.link_to_stop_action)

        # Remove the crosshair that Go to Coordinates leaves behind
        clear_marker_action = QAction("Clear Coordinate &Marker", self)
        clear_marker_action.triggered.connect(self._clear_coordinate_marker)
        view_menu.addAction(clear_marker_action)

        # Export menu
        export_menu = menubar.addMenu("&Export")

        # Export Ground Truth
        export_gt_action = QAction("&Ground Truth...", self)
        export_gt_action.triggered.connect(self._export_ground_truth)
        export_menu.addAction(export_gt_action)

        # Export Ground Truth (Labeled Only)
        export_gt_labeled_action = QAction(
            "Ground Truth (Labeled Only)...", self)
        export_gt_labeled_action.triggered.connect(
            self._export_ground_truth_labeled_only)
        export_menu.addAction(export_gt_labeled_action)

        # Export Labels as KML - Google Earth, QGIS, ArcGIS and GDAL all
        # read it (2.8.15)
        export_kml_action = QAction("&Labels (KML)...", self)
        export_kml_action.setStatusTip(
            "Write every label with ground to a KML file for Google Earth "
            "or a GIS")
        export_kml_action.triggered.connect(self._export_kml)
        export_menu.addAction(export_kml_action)

        # Export Sub-images
        export_subimages_action = QAction("&Sub-images...", self)
        export_subimages_action.triggered.connect(self._export_subimages)
        export_menu.addAction(export_subimages_action)

        # Export Waypoints as GPX - what GPS units, Google Earth, QGIS and
        # another GeoLabeller all read
        export_waypoints_action = QAction("&Waypoints (GPX)...", self)
        export_waypoints_action.setStatusTip(
            "Write every waypoint to a GPX file for another user or tool")
        export_waypoints_action.triggered.connect(self._export_waypoints)
        export_menu.addAction(export_waypoints_action)

        export_menu.addSeparator()

        # Export Optimized GeoTIFFs (tiled + pyramided copies)
        export_optimized_action = QAction("&Optimized GeoTIFFs...", self)
        export_optimized_action.triggered.connect(self._export_optimized)
        export_menu.addAction(export_optimized_action)

        # Export HDF5 Dataset (CNN training snippets)
        export_h5_action = QAction("&HDF5 Dataset...", self)
        export_h5_action.triggered.connect(self._export_h5)
        export_menu.addAction(export_h5_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        # Keyboard Shortcuts
        shortcuts_action = QAction("&Keyboard Shortcuts...", self)
        shortcuts_action.setShortcut("F1")
        shortcuts_action.triggered.connect(self._show_shortcuts)
        help_menu.addAction(shortcuts_action)

        # The guides ship next to the executable: the How-To (every
        # picture in it taken from the running software when it was
        # built) and the Interface Control Document.
        howto_action = QAction("&How-To", self)
        howto_action.setStatusTip(
            "Open the How-To guide (PDF): labelling on the map, and the "
            "Snippet Editor")
        howto_action.triggered.connect(self._show_howto)
        help_menu.addAction(howto_action)
        icd_action = QAction("&ICD", self)
        icd_action.setStatusTip(
            "Open the Interface Control Document (PDF)")
        icd_action.triggered.connect(self._show_icd)
        help_menu.addAction(icd_action)
        # What changed in each release (2026-11-20), shipped with the
        # application like the guides (app/release_notes.py).
        release_notes_action = QAction("&Release Notes", self)
        release_notes_action.setStatusTip(
            "What changed in each release of GeoLabeller, newest first")
        release_notes_action.triggered.connect(self._show_release_notes)
        help_menu.addAction(release_notes_action)
        self.release_notes_action = release_notes_action

        # About: what this build is made of, with a Copy button for a
        # bug report
        about_action = QAction("&About", self)
        about_action.setStatusTip(
            "The version of GeoLabeller, Python and every library it runs "
            "on, ready to copy into a bug report")
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

        help_menu.addSeparator()

        # Debug Console (live timestamped debug messages)
        debug_action = QAction("&Debug Console", self)
        debug_action.setShortcut("F12")
        debug_action.triggered.connect(self._show_debug_console)
        help_menu.addAction(debug_action)

    # The modes by name, for the indicator beside the Class box.
    _MODE_NAMES = {
        CanvasMode.PAN: "Pan", CanvasMode.LABEL: "Label",
        CanvasMode.CYCLE: "Cycle", CanvasMode.VIEW_CYCLE: "View Cycle",
        CanvasMode.LABELED_CYCLE: "Labeled Cycle",
        CanvasMode.OBJECT_CYCLE: "Object Cycle",
        CanvasMode.WATERFALL: "Waterfall", CanvasMode.RULER: "Ruler"}

    def _setup_modes(self):
        """The Mode menu, and - at the right end of the menu bar - which
        mode the map is in, the Class box and the Description box.

        These were a toolbar row of their own until 2.10.10: users asked
        for the modes as a menu and the row given back to the map and the
        panels (Ryan chose the menu bar's free end for the boxes, and a
        mode indicator, the buttons that showed the mode being gone). The
        shortcuts are the actions', so they work as before."""
        menu = self.mode_menu
        # Their tooltips, not status tips: a status tip would wipe a
        # cycle's "Layer 3/120" off the status bar on the way to Ruler.
        menu.setToolTipsVisible(True)

        self.pan_action = QAction("Pan", self)
        self.pan_action.setCheckable(True)
        self.pan_action.setChecked(True)
        self.pan_action.setShortcut("P")
        self.pan_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.PAN))
        menu.addAction(self.pan_action)

        self.label_action = QAction("Label", self)
        self.label_action.setCheckable(True)
        self.label_action.setShortcut("L")
        self.label_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.LABEL))
        menu.addAction(self.label_action)

        self.cycle_action = QAction("Cycle", self)
        self.cycle_action.setCheckable(True)
        self.cycle_action.setShortcut("C")
        self.cycle_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.CYCLE))
        menu.addAction(self.cycle_action)

        self.view_cycle_action = QAction("View Cycle", self)
        self.view_cycle_action.setCheckable(True)
        self.view_cycle_action.setShortcut("V")
        self.view_cycle_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.VIEW_CYCLE))
        menu.addAction(self.view_cycle_action)

        self.labeled_cycle_action = QAction("Labeled Cycle", self)
        self.labeled_cycle_action.setCheckable(True)
        self.labeled_cycle_action.setShortcut("Shift+C")
        self.labeled_cycle_action.setToolTip(
            "Labeled Cycle (Shift+C): step through the selected group's "
            "images that have labels.\nSpace = next, Ctrl+Space = previous.")
        self.labeled_cycle_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.LABELED_CYCLE))
        menu.addAction(self.labeled_cycle_action)

        self.object_cycle_action = QAction("Object Cycle", self)
        self.object_cycle_action.setCheckable(True)
        self.object_cycle_action.setShortcut("Shift+O")
        self.object_cycle_action.setToolTip(
            "Object Cycle (Shift+O): step through the images one linked "
            "object is on, starting at the label you pick - the one under "
            "the mouse pointer, or the Snippet Editor's snippet in hand; or "
            "right-click a linked label > Cycle This Object's Images.\n"
            "Space = next, Ctrl+Space = previous.")
        self.object_cycle_action.triggered.connect(self._object_cycle_key)
        menu.addAction(self.object_cycle_action)

        self.waterfall_action = QAction("Waterfall", self)
        self.waterfall_action.setCheckable(True)
        self.waterfall_action.setShortcut("W")
        self.waterfall_action.setToolTip(
            "Waterfall (W): step through a bottom-level group's images one "
            "at a time, each as its pixels are stored on disk (not turned "
            "to north-up), the whole image framed.\n"
            "Space = next, Ctrl+Space = previous.")
        self.waterfall_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.WATERFALL))
        menu.addAction(self.waterfall_action)

        self.ruler_action = QAction("Ruler", self)
        self.ruler_action.setCheckable(True)
        self.ruler_action.setShortcut("R")
        self.ruler_action.setToolTip(
            "Ruler mode: left-drag measures, right-drag pans (R).\n"
            "Shift+drag measures from any mode without leaving it.")
        self.ruler_action.triggered.connect(
            lambda: self._set_mode(CanvasMode.RULER))
        menu.addAction(self.ruler_action)

        # Not a mode but a switch that works in several: below the line.
        menu.addSeparator()
        self.chain_link_action = QAction("Chain Link", self)
        self.chain_link_action.setCheckable(True)
        self.chain_link_action.setShortcut("K")
        self.chain_link_action.setToolTip(
            "Chain link (K): click labels to link them all into one object.\n"
            "N starts a new chain, Esc finishes. Works in any labeling mode.")
        # Looked up when triggered, not now.
        self.chain_link_action.triggered.connect(
            lambda checked: self.canvas.set_chain_link_mode(checked))
        menu.addAction(self.chain_link_action)

        # The menu bar's right end. In the window, never the desktop's
        # own menu bar (macOS, some Linux desktops): that has no corner.
        self.menuBar().setNativeMenuBar(False)
        fields = QWidget()
        row = QHBoxLayout(fields)
        row.setContentsMargins(6, 1, 6, 1)
        row.setSpacing(4)

        # Which mode the map is in: nothing else shows it for Pan, Label
        # and Ruler now the buttons are gone.
        self.mode_label = QLabel()
        self.mode_label.setToolTip("The map's mode - change it in the Mode "
                                   "menu, or by its key")
        row.addWidget(self.mode_label)
        row.addSpacing(10)

        # Class selector
        row.addWidget(QLabel("Class:"))
        self.class_combo = QComboBox()
        self.class_combo.setMinimumWidth(150)
        self.class_combo.currentTextChanged.connect(self._on_class_changed)
        # Picked from the list even when it is the class shown already (a
        # cycle's stop chose it): the user's from then on.
        self.class_combo.activated.connect(
            lambda index: self._class_chosen(self.class_combo.itemText(index)))
        row.addWidget(self.class_combo)
        row.addSpacing(6)

        # Active description preset: applied to every newly placed label.
        # Index 0 is always the "apply nothing" entry (Shift+0).
        row.addWidget(QLabel("Description:"))
        self.description_combo = QComboBox()
        self.description_combo.setMinimumWidth(150)
        self.description_combo.setToolTip(
            "Applied to every label you place (Shift+1-9 to switch, "
            "Shift+0 for none). Edit the presets under Labels > Edit "
            "Descriptions...")
        row.addWidget(self.description_combo)
        self.menuBar().setCornerWidget(fields, Qt.TopRightCorner)
        self._update_description_combo()
        self._show_mode(CanvasMode.PAN)

    def _show_mode(self, mode: CanvasMode):
        """Name the map's mode beside the Class box, and Chain Link when
        it is on - the menu's ticks are out of sight until it is opened."""
        name = self._MODE_NAMES.get(mode, "")
        if self.chain_link_action.isChecked():
            name += " + Chain Link"
        self.mode_label.setText(f"Mode: <b>{name}</b>")

    def keyPressEvent(self, event: QKeyEvent):
        """Handle global key press events.

        Captures Space (next) / Ctrl+Space (previous) in cycle mode regardless of
        which widget has focus. Keys 1-9 switch to the corresponding class.
        """
        if event.key() == Qt.Key_Space and self.canvas._mode in STEP_CYCLE_MODES:
            # Handle space in stepping cycle modes globally. Ctrl+Space steps
            # backwards, matching the canvas handler and the documented
            # shortcut.
            if event.modifiers() & Qt.ControlModifier:
                self._cycle_to_prev_layer()
            else:
                self._cycle_to_next_layer()
            event.accept()
            return

        # Shift+1-9 switch the active description preset; Shift+0 clears it.
        # Checked before the plain digits, which switch classes.
        if event.modifiers() & Qt.ShiftModifier:
            number = SHIFTED_DIGITS.get(event.key())
            if number is not None and self._select_description(number):
                event.accept()
                return

        # Handle 1-9 keys for quick class switching
        if (Qt.Key_1 <= event.key() <= Qt.Key_9
                and not event.modifiers() & Qt.ShiftModifier):
            class_index = event.key() - Qt.Key_1  # 0-8
            if class_index < len(self.project.classes):
                self.class_combo.setCurrentIndex(class_index)
                # The class a cycle's stop shows already changes nothing in
                # the box, so no signal says the user chose it: say so here.
                self._class_chosen(self.class_combo.currentText())
                event.accept()
                return

        super().keyPressEvent(event)

    def eventFilter(self, obj, event: QEvent) -> bool:
        """Filter events from child widgets.

        Intercepts the Space key on the layer tree when in a cycle mode
        (Waterfall included) so the tree never toggles checkboxes: it steps
        the cycle instead, matching the canvas handler.
        """
        etype = event.type()
        if (etype in (QEvent.KeyPress, QEvent.KeyRelease)
                and event.key() == Qt.Key_Space):
            mode = self.canvas._mode
            if etype == QEvent.KeyPress and mode in STEP_CYCLE_MODES:
                # Ctrl+Space steps backwards, consistent with the canvas
                # handler. (This block sat unreachable below the glide-speed
                # one for a while - Space on the tree then toggled a
                # checkbox instead of stepping the cycle.)
                if event.modifiers() & Qt.ControlModifier:
                    self._cycle_to_prev_layer()
                else:
                    self._cycle_to_next_layer()
                return True  # Event consumed
        return super().eventFilter(obj, event)

    def _sync_mode_actions(self, mode: CanvasMode):
        """Keep the Mode menu's ticks, and the mode named on the menu
        bar, in step with the canvas."""
        self._show_mode(mode)
        self.pan_action.setChecked(mode == CanvasMode.PAN)
        self.label_action.setChecked(mode == CanvasMode.LABEL)
        self.cycle_action.setChecked(mode == CanvasMode.CYCLE)
        self.view_cycle_action.setChecked(mode == CanvasMode.VIEW_CYCLE)
        self.labeled_cycle_action.setChecked(
            mode == CanvasMode.LABELED_CYCLE)
        self.object_cycle_action.setChecked(mode == CanvasMode.OBJECT_CYCLE)
        self.ruler_action.setChecked(mode == CanvasMode.RULER)
        self.waterfall_action.setChecked(mode == CanvasMode.WATERFALL)

    def _set_mode(self, mode: CanvasMode):
        """Set the canvas interaction mode."""
        if mode == self.canvas._mode:
            # The mode actions are checkable and their shortcuts fire
            # triggered() whatever the checked state, so tapping C in Cycle
            # mode came straight back through here to _start_cycle_mode -
            # which reassigns the layer list and resets the index. A user
            # at image 150 of 300 jumped to 300 and lost the position the
            # park/resume machinery exists to protect.
            self._sync_mode_actions(mode)
            if (mode == CanvasMode.WATERFALL and self.canvas._waterfall_active
                    and self.layer_panel.selected_group_is_bottom_level()
                    is False):
                # A group of groups selected has no one run of images to
                # step through: the one being stepped through stays.
                self.statusBar.showMessage(
                    "Waterfall needs a bottom-level group (no sub-groups) "
                    "- the current one is kept", 5000)
                return
            # ...but ignoring EVERY repeat was too much: finish a group,
            # select the next, press C, and nothing happened - the canvas
            # was still in Cycle mode, so the fresh run the completion path
            # clears the way for was never reached. Restart when there is
            # something new to start; stay put mid-run.
            if self._repeat_starts_a_new_cycle(mode):
                from_the_top = self._cycle_at_end
                if from_the_top and self._view_cycle_runs_again():
                    self._restart_from_the_top()
                    return
                self._suspend_cycle()
                if from_the_top:
                    # Starting over - not resuming the end just reached.
                    self._cycle_parked.pop(mode, None)
                self._start_step_cycle(mode)
            return
        was_waterfall = self.canvas._waterfall_active
        left = self.canvas._mode
        # Where a cycle is, for a waterfall entered from it - read before
        # the cycle is parked.
        cycle_image = self._cycle_image()
        self.canvas.set_mode(mode)
        self._sync_mode_actions(mode)
        # Leaving a cycle parks it, whatever comes next - another cycle
        # mode included. Only a detour through a non-cycle mode used to
        # park, so C straight to V and back lost the C place.
        self._suspend_cycle()
        # Find Objects' rings belong to the image a cycle showed.
        self.canvas.clear_proposal_markers()
        if left in CYCLE_MODES:
            # Its status line describes a mode that is over: "Waterfall: 5
            # images - hold Space to glide" used to sit there in Pan mode.
            self.statusBar.clearMessage()

        if was_waterfall and mode != CanvasMode.WATERFALL:
            self._leave_waterfall(mode, cycle_image)

        # Handle mode entry
        if mode in STEP_CYCLE_MODES:
            self._start_step_cycle(mode, start_at=cycle_image)

    def _start_step_cycle(self, mode: CanvasMode,
                          start_at: "str | None" = None):
        """Start (or resume) the stepping cycle ``mode`` names. Waterfall
        opens on ``start_at``, the image a cycle was on, when it can."""
        if mode == CanvasMode.CYCLE:
            self._start_cycle_mode()
        elif mode == CanvasMode.VIEW_CYCLE:
            self._start_view_cycle_mode()
        elif mode == CanvasMode.OBJECT_CYCLE:
            self._start_object_cycle_mode()
        elif mode == CanvasMode.WATERFALL:
            self._start_waterfall_mode(start_at=start_at)
        else:
            self._start_labeled_cycle_mode()

    def _cycle_image(self) -> "str | None":
        """The image a cycle is on: the live run's, else a parked one's."""
        if (self._cycle_layers
                and 0 <= self._cycle_index < len(self._cycle_layers)):
            return self._cycle_layers[self._cycle_index]
        for parked_mode in STEP_CYCLE_MODES:
            parked = self._cycle_parked.get(parked_mode)
            if parked is not None and 0 <= parked[1] < len(parked[0]):
                return parked[0][parked[1]]
        return None

    def _leave_waterfall(self, mode: CanvasMode, focus: "str | None"):
        """Undo the raw layout - layout, visibility, labels - and keep the
        place: ``focus``, the image the run was on.

        The view goes to the geography of that image. Without that it
        stays parked over the emptied pixel zone: a blank canvas, and View
        Cycle then found nothing "in view". The image stays switched on,
        as a cycle's does when it is left, so the canvas is not left empty
        (a cycle started next hides it again when it steps on).

        And a cycle started next opens on that image, not wherever it
        was parked before the waterfall.
        """
        self._unstack_waterfall()
        if focus is None or self.canvas.get_layer(focus) is None:
            return
        self.canvas.zoom_to_layer(focus)
        group = self.layer_panel.get_all_layers_in_selected_group()
        if focus not in group:
            return
        self._cycle_parked[CanvasMode.CYCLE] = (list(group),
                                                group.index(focus))
        if mode == CanvasMode.VIEW_CYCLE:
            on_screen = set(self.canvas.get_layers_in_view())
            queue = [layer_id for layer_id in group if layer_id in on_screen]
            if focus in queue:
                self._cycle_parked[mode] = (queue, queue.index(focus))
        elif mode == CanvasMode.LABELED_CYCLE:
            queue = self._labeled_layers(group)
            if focus in queue:
                self._cycle_parked[mode] = (queue, queue.index(focus))

    def _stack_waterfall(self, layer_ids: list[str]):
        """Lay the group out raw for Waterfall, one image to be shown at a
        time: the images of it the user has switched on go off until the
        mode is left (_unstack_waterfall), so no other shows beside the
        one being looked at."""
        shown = [layer_id for layer_id in layer_ids
                 if (layer := self.canvas.get_layer(layer_id)) is not None
                 and layer.visible]
        # The user's: one a cycle switched on is the cycle's to hide.
        self._waterfall_hid = [layer_id for layer_id in shown
                               if layer_id not in self._cycle_turned_on]
        self.layer_panel.uncheck_layers(shown)
        self._waterfall_group = list(layer_ids)
        self.canvas.layout_waterfall(layer_ids)
        self._hover_look_changed()
        # Every label onto its (now raw) image, then the georeferenced
        # ones onto the other images that also contain them.
        self._refresh_label_markers()
        self._update_waterfall_projections()

    def _waterfall_go_to(self, layer_id: str) -> bool:
        """Waterfall shows one image of its run at a time, each in a place
        of its own: to show something on another image of the run, the run
        goes to that image, as Space would. Centring on it where it lies
        switched off showed an empty rectangle, and switching it on put a
        second image out of sight (bug hunt 2026-12-05). True when the
        image is one of the run's."""
        if (self.canvas._mode != CanvasMode.WATERFALL
                or layer_id not in self._cycle_layers):
            return False
        if layer_id != self._cycle_shown:
            self._cycle_at_end = False
            self._cycle_index = self._cycle_layers.index(layer_id)
            self._cycle_show(layer_id)
            self._show_cycle_status()
        return True

    def _layer_of_label(self, label_id: int) -> "str | None":
        image, _label = self.project.get_label_by_id(label_id)
        if image is None:
            return None
        return self.canvas._path_to_layer.get(image.path)

    def _hover_look_changed(self):
        """The hover snippet (Ctrl held) is turned as the canvas shows the
        image: in Waterfall that is as stored, not north-up as the map
        (bug hunt 2026-12-05). The reads in flight and the cache are of
        the other look - dropped and keyed apart, as for the View menu's
        switch."""
        hover_snippet.set_raw_display(self.canvas._waterfall_active)
        self.canvas.end_hover()
        if self._hover_loader is not None:
            self._hover_loader.cancel_all()
            self._hover_loader.set_cache_salt(hover_snippet.oriented())

    def _unstack_waterfall(self):
        """Put the group back as Waterfall found it: on the map again, and
        the images of it the user had switched on, on."""
        self.canvas.clear_waterfall()
        self._hover_look_changed()
        back, self._waterfall_hid = self._waterfall_hid, []
        self._waterfall_group = []
        back = [layer_id for layer_id in back
                if self.canvas.get_layer(layer_id) is not None]
        if back:
            self.layer_panel.check_layers(back)
            # The user's again, though the run switched them on in turn.
            self._cycle_turned_on.difference_update(back)
        self._refresh_label_markers()

    def _forget_waterfall(self):
        """The layers are gone (a new or opened project), and the raw
        layout with them: do not stay in a mode with nothing to show."""
        self._waterfall_hid = []
        self._waterfall_group = []
        if self.canvas._mode == CanvasMode.WATERFALL:
            self._set_mode(CanvasMode.PAN)
        self._hover_look_changed()

    def _repeat_starts_a_new_cycle(self, mode: CanvasMode) -> bool:
        """Whether pressing a cycle mode's key while in it means "go".

        Yes when the last run finished (nothing is being cycled), and - for
        Cycle - when a different group is selected: that is asking for
        that group. No mid-run otherwise, which is what keeps a stray key
        from throwing away the user's place.

        Both compare the SELECTED GROUP, not the queue: a View Cycle
        queue is the part of the group that was on screen, and the view
        follows the cycle, so the layers on screen differ on nearly every
        step - "the queue changed" would be true of almost every press.
        """
        if mode not in STEP_CYCLE_MODES:
            return False
        if (not self._cycle_layers or self._cycle_index < 0
                or self._cycle_at_end):
            return True
        selected = self.layer_panel.get_all_layers_in_selected_group()
        # No group selected is not a request for a different one.
        return bool(selected) and selected != self._cycle_group

    def _suspend_cycle(self):
        """Park the cycle on leaving it, so a detour can be resumed.

        Reaching for the ruler or the pan tool part-way through a group used to
        throw the queue away, and coming back restarted it from the top - on a
        few hundred images that is a lot of progress to lose over one
        measurement.
        """
        # Warmed neighbours are only worth their memory inside the cycle.
        self.canvas.clear_warmed_layers()
        # ...and the marking of "this image's labels" with the cycle too.
        self.canvas.set_active_image(None)
        # A detour comes back to the stop it left (2.10.8) - kept through
        # a second leave on the way (no stop then), taken by the next
        # image shown.
        if 0 <= self._stop_index < len(self._stops):
            self._stop_resume = (self._cycle_shown,
                                 self._stops[self._stop_index].obj.object_id)
        elif self._at_whole_view():
            self._stop_resume = (self._cycle_shown, None)
        self._stops, self._stop_index = [], -1
        self._stop_scale_set = None
        # Out of the cycle, the Class box is the user's own again.
        self._restore_own_class()
        self._cycle_direction = -1
        mode = self._cycle_mode
        if self._cycle_layers and self._cycle_index >= 0 and mode is not None:
            # Each mode parks its own run. A finished View Cycle is not
            # parked: coming back to it means the next area, not the end
            # of the last one. (Cycle resumes at its end; C there starts
            # the group over anyway.)
            if not (mode == CanvasMode.VIEW_CYCLE and self._cycle_at_end):
                self._cycle_parked[mode] = (list(self._cycle_layers),
                                            self._cycle_index)
        self._cycle_layers = []
        self._cycle_group = []
        self._cycle_mode = None
        self._cycle_index = -1
        self._cycle_at_end = False
        self._cycle_end_view = None
        self.group_label.setText("")

    def _start_afresh(self):
        """A run that starts over rather than resuming a detour's takes up
        no stop a run before it was left at. It did, when its first image
        was the one left: a one-image group pressed C at its end opened on
        the whole look and ended at once, its stops never seen again (bug
        hunt 2026-12-05)."""
        self._stop_resume = None

    def _parked_cycle_index(self, layers: list[str],
                            mode: CanvasMode = CanvasMode.CYCLE
                            ) -> int | None:
        """Where to resume ``mode``'s run in ``layers``, or None to start
        it fresh.

        Only resumes into the identical queue: change the group, or load a
        layer into it, and the parked position no longer refers to the
        same run, so the cycle starts over. (A removed layer drops out of
        the parked queue instead - _forget_cycled_layer.) The park is
        taken: it lives from one leave to the next start.
        """
        parked = self._cycle_parked.pop(mode, None)
        if parked is None:
            return None
        parked_layers, parked_index = parked
        if parked_layers != layers or not 0 <= parked_index < len(layers):
            return None
        return parked_index

    def _cycle_position(self) -> tuple[int, int]:
        """(position, count) of the image showing, counting UP from 1.

        The queue is walked from its end to its start (the bottom of the
        group in the tree first), so the index counts down; the counter
        used to as well - 300/300 on the first image, 1/300 on the last -
        which made "end of group, 1 of 300" read backwards.
        """
        count = len(self._cycle_layers)
        return count - self._cycle_index, count

    def _cycle_scope(self) -> tuple[str, str]:
        """What is being cycled, and the key that starts it again."""
        if self.canvas._mode == CanvasMode.VIEW_CYCLE:
            return "view cycle", "V"
        if self.canvas._mode == CanvasMode.LABELED_CYCLE:
            return "labeled images", "Shift+C"
        if self.canvas._mode == CanvasMode.OBJECT_CYCLE:
            return "object", "Shift+O"
        if self.canvas._mode == CanvasMode.WATERFALL:
            return "waterfall", "W"
        return "group", "C"

    def _show_cycle_status(self, prefix: str | None = None):
        if prefix is None:
            prefix = {CanvasMode.VIEW_CYCLE: "View Cycle",
                      CanvasMode.LABELED_CYCLE: "Labeled Cycle",
                      CanvasMode.OBJECT_CYCLE: "Object Cycle",
                      CanvasMode.WATERFALL: "Waterfall"}.get(
                          self._cycle_mode, "Cycle mode")
        position, count = self._cycle_position()
        self.statusBar.showMessage(
            f"{prefix}: Layer {position}/{count}{self._stop_status()} - "
            "Space=next, Ctrl+Space=prev", 0)

    def _cycle_show(self, layer_id: str):
        """Show ``layer_id`` as the cycle's image, hiding the one before.

        Only an image the cycle itself switched on is hidden - one the
        user had on already is theirs to keep, on this step and on every
        later one. (Hiding "the one before" regardless meant a checked
        group lost its images one by one as the cycle visited them.)
        """
        layer = self.canvas.get_layer(layer_id)
        if layer is None:
            # Gone without the panel saying so (a relocation dropped it):
            # out of the queue, and on to the next.
            self._forget_cycled_layer(layer_id)
            return
        previous = self._cycle_shown
        if (previous is not None and previous != layer_id
                and previous in self._cycle_turned_on):
            self.layer_panel.uncheck_layers([previous])
            self._cycle_turned_on.discard(previous)
        if not layer.visible:
            self._cycle_turned_on.add(layer_id)
        self.layer_panel.check_layers([layer_id])
        self._cycle_shown = layer_id
        # Its labels are marked: where images overlap, the neighbours'
        # labels lie over this one and nothing else says which are its.
        self.canvas.set_active_image(layer.file_path)
        if self._cycle_mode == CanvasMode.OBJECT_CYCLE:
            # The object's own view is the marker drawn for it here (one
            # marker per object, 2.9.2).
            view = self._object_cycle_views.get(layer_id)
            if view is not None:
                self.canvas.prefer_label(view)
        self._cycle_zoom_to(layer_id)
        self._find_objects_image_shown(layer)

    def _cycle_zoom_to(self, layer_id: str):
        """Zoom to a cycled layer - to its first stop when it has stops
        (arriving backwards, its whole-image look, else its last stop),
        else the whole of its data."""
        # A measurement belongs to the image it was taken on; leaving that
        # image behind should not leave the line hanging over the next one.
        self.canvas.clear_ruler()
        self._stops = self._stops_for(layer_id)
        resume, self._stop_resume = self._stop_resume, None
        if self._stops:
            self._stop_index = (0 if self._cycle_direction < 0
                                else self._last_stop_index())
            if resume is not None and resume[0] == layer_id:
                if resume[1] is None:       # left at the whole-image look
                    self._stop_index = self._last_stop_index()
                for index, stop in enumerate(self._stops):
                    if stop.obj.object_id == resume[1]:
                        self._stop_index = index
            self._go_to_stop(layer_id)
        else:
            self._stop_index = -1
            self._stop_scale_set = None
            self._restore_own_class()
            # At once: a step is one event, not motion to be coalesced, and
            # its image is normally in memory already (the prefetch below).
            self.canvas.zoom_to_layer(layer_id, immediate=True)
        self._prefetch_cycle_neighbours()

    # -- Stops at objects labelled on other images (2.10.8) -----------------
    #
    # Asked for 2026-11-20: in a survey flown in passes, an object labelled
    # on five images is almost always on a sixth covering the same ground,
    # and finding it there meant zooming in by hand on every image. With
    # View > Cycling > Stop at Objects Labelled on Other Images, Space
    # stops at each object the other images' labels put on this image's
    # data and not labelled here yet, one stop per object (Ryan), zoomed to
    # where the other passes put it, their places marked; then the next
    # image. A label placed at a stop is linked to its object (the second
    # switch). In Object Cycle every image is one stop at its object, and
    # the images covering it without its label come into the run.

    _STOPS_KEY = "cycle/stop_at_objects"
    _LINK_STOP_KEY = "cycle/link_to_stop"
    # Source pixels across the view's shorter side at a stop, until the
    # user zooms at one: then their zoom is kept for the stops after.
    _STOP_PIXELS = 192
    # (layer_id, object_id) a detour left; object_id None for the
    # whole-image look.
    _stop_resume = None
    # The Class box at a stop takes the object's class (2026-12-05).
    # _own_class is the class the user chose (a key, the box) - the box
    # is theirs again away from a stop; _class_switched says the box
    # shows a class a stop chose; _class_by_cycle is set while the window
    # itself fills or sets the box, so that is no choice of the user's.
    _own_class = None
    _class_switched = False
    _class_by_cycle = False

    @staticmethod
    def _cycle_flag(key: str, default: bool) -> bool:
        return str(settings_scope.settings().value(
            key, "true" if default else "false")).lower() != "false"

    def _stops_enabled(self) -> bool:
        action = getattr(self, "stop_at_objects_action", None)
        return action is not None and action.isChecked()

    def _set_stops_wanted(self, on: bool):
        settings_scope.settings().setValue(self._STOPS_KEY,
                                           "true" if on else "false")
        self.link_to_stop_action.setEnabled(bool(on))
        # Mid-run, the image shown takes the switch at once.
        if (self.canvas._mode in STEP_CYCLE_MODES
                and self._cycle_shown is not None
                and 0 <= self._cycle_index < len(self._cycle_layers)):
            if self._cycle_mode == CanvasMode.OBJECT_CYCLE:
                self._refresh_object_cycle()
                if not 0 <= self._cycle_index < len(self._cycle_layers):
                    return
                self._cycle_show(self._cycle_layers[self._cycle_index])
            else:
                # At its first stop, whichever way the run last moved: after
                # Ctrl+Space it opened on the whole look, and Space went on
                # past every stop (bug hunt 2026-12-05).
                self._cycle_direction = -1
                self._cycle_zoom_to(self._cycle_shown)
                if self._stop_index >= 0:
                    # Stops to see on the final image: not the end yet.
                    self._cycle_at_end = False
            self._show_cycle_status()

    def _known_objects(self) -> known_objects.ObjectIndex:
        """Every object's place, built again only when the project has
        changed since: an edit moves the history, an open replaces the
        project."""
        key = (id(self.project), self._history.position(),
               self.project.label_count, self.project._next_id,
               len(self.project.images))
        if self._object_index is None or key != self._object_index_key:
            if (self._object_index_key is None
                    or key[0] != self._object_index_key[0]):
                # Another project: what was on which image's data is
                # asked again (it holds from one run to the next).
                self._stop_data.clear()
                self._covering.clear()
            self._object_index = known_objects.ObjectIndex.of(self.project)
            self._object_index_key = key
        return self._object_index

    def _on_data(self, layer_id: str, layer, obj, x: float, y: float) -> bool:
        """Whether ``obj``'s place (x, y) is on the layer's data - asked of
        its picture when it has one, else of the file - once a run."""
        key = (layer_id, obj.object_id)
        known = self._stop_data.get(key)
        if known is None:
            known = layer.data_at(x, y)
            if known is None:
                if layer.geo:
                    lon, lat = known_objects.to_lonlat(x, y)
                    probe = read_values(layer.file_path, lon, lat, False)
                else:
                    # Shown as stored (Waterfall): (x, y) is its place
                    # there, the file asked at that pixel.
                    column, row = layer.scene_to_pixel(x, y)
                    probe = read_values(layer.file_path, column, row, True)
                known = probe is not None and any(
                    value is not None for value in probe.values)
            self._stop_data[key] = known
        return known

    def _stops_for(self, layer_id: str) -> list:
        """The stops on a cycled image, in order; none with the switch
        off, or on an image without georeferencing. In Waterfall an image
        is shown as stored, and its stops are where its own pixels have
        the objects' ground (2026-12-06)."""
        if not self._stops_enabled():
            return []
        layer = self.canvas.get_layer(layer_id)
        if layer is None or layer.bounds is None:
            return []
        if not layer.geo:
            return self._stops_as_stored(layer_id, layer)
        index = self._known_objects()
        if self._cycle_mode == CanvasMode.OBJECT_CYCLE:
            obj = index.by_id.get(self._object_cycle_object)
            if obj is None:
                return []
            view = self._object_cycle_views.get(layer_id)
            place = obj.place_of(view) if view is not None else None
            x, y = place if place is not None else (obj.x, obj.y)
            return [known_objects.Stop(
                obj, known_objects.x_on(layer.bounds, layer._wraps, x), y,
                labelled_here=view is not None)]
        return known_objects.stops_on(
            index, layer.bounds, layer._wraps, layer.file_path,
            lambda obj, x, y: self._on_data(layer_id, layer, obj, x, y))

    def _stops_as_stored(self, layer_id: str, layer) -> list:
        """The stops on an image Waterfall shows as stored (asked for
        2026-12-05, held until a label placed there was shown to carry
        the right latitude and longitude; started 2026-12-06). The same
        objects as on the map - found by the image's ground there - each
        put where the file's georeferencing has its ground among the
        stored pixels, its clump too: the stored rows may lie turned to
        the map, so the spread is measured as shown. An image without
        georeferencing has no ground, and no stops."""
        ground = self.canvas._waterfall_saved_bounds.get(layer_id)
        if (ground is None or layer_id not in self.canvas._waterfall_was_geo
                or layer._src_transform is None or layer._src_crs is None):
            return []
        west, _south, _east, north = layer.bounds

        def to_image(x: float, y: float):
            lon, lat = known_objects.to_lonlat(x, y)
            try:
                column, row = layer.latlon_to_pixel(lon, lat)
            except Exception:       # noqa: BLE001 - no place, no stop
                return None
            if not (math.isfinite(column) and math.isfinite(row)):
                return None
            return (west + column * PIXEL_ZONE_SCALE,
                    north - row * PIXEL_ZONE_SCALE)

        return known_objects.stops_on(
            self._known_objects(), ground, layer._wraps, layer.file_path,
            lambda obj, x, y: self._on_data(layer_id, layer, obj, x, y),
            to_image=to_image)

    def _map_metres_per_unit(self, layer) -> "float | None":
        """Map metres (Web Mercator, the map's own unit) across one scene
        unit of an image Waterfall shows as stored - by a pixel at its
        middle - or None without georeferencing. The zoom kept at stops
        is the map's, so one chosen in Cycle holds in Waterfall and back:
        the same ground across the view."""
        width, height = layer._src_width, layer._src_height
        if width <= 0 or height <= 0:
            return None
        middle = (width / 2.0, height / 2.0)
        try:
            places = [layer.pixel_to_latlon(*pixel) for pixel in (
                middle, (middle[0] + 1, middle[1]),
                (middle[0], middle[1] + 1))]
        except Exception:           # noqa: BLE001
            return None
        if any(place is None for place in places):
            return None
        here, across, down = [known_objects.to_mercator(*place)
                              for place in places]
        pixel = math.sqrt(math.dist(here, across) * math.dist(here, down))
        return pixel / PIXEL_ZONE_SCALE if pixel > 0 else None

    def _stop_floor(self, layer) -> float:
        """Scene units a screen pixel at a stop: the user's own zoom at a
        stop before, else _STOP_PIXELS of the image across the view."""
        if self._stop_zoom is not None:
            if layer.geo:
                return self._stop_zoom
            metres = self._map_metres_per_unit(layer)
            if metres:
                return self._stop_zoom / metres
        west, _south, east, _north = layer.bounds
        pixel = (east - west) / max(1, layer._src_width or 1)
        viewport = self.canvas.viewport()
        return (self._STOP_PIXELS * pixel
                / max(1, min(viewport.width(), viewport.height())))

    def _go_to_stop(self, layer_id: str | None = None):
        """Zoom to the stop the run is at, the Class box taking its
        object's class - or, past the last object, to the whole image.
        (2.10.8 ringed where each other image put its object as well;
        users found the rings overwhelming, and those labels are drawn as
        markers anyway - 2.10.9.)"""
        layer_id = layer_id or self._cycle_shown
        layer = self.canvas.get_layer(layer_id)
        if layer is None:
            return
        if self._at_whole_view():
            # Asked for 2026-12-05: after the image's objects, one more
            # Space frames the whole image as if it had none, to look for
            # anything the zoomed-in stops kept out of sight. Its zoom is
            # no zoom at a stop, so nothing is learned from it.
            self._stop_scale_set = None
            self._restore_own_class()
            self.canvas.zoom_to_layer(layer_id, immediate=True)
            return
        stop = self._current_stop()
        if stop is None:
            return
        viewport = self.canvas.viewport()
        self.canvas.zoom_to_world(
            known_objects.window(stop, self._stop_floor(layer),
                                 viewport.width(), viewport.height()),
            immediate=True)
        self._stop_scale_set = self.canvas._scene_units_per_pixel()
        self._follow_object_class(stop.obj)

    def _current_stop(self):
        """The stop the run is at, or None - its object as the project has
        it now. An image's stops are found once, when it is shown; a class
        renamed or a label re-classed since would otherwise leave the stop
        on the old class: the Class box kept the last object's class, and a
        label placed there was of it and linked to nothing (bug hunt
        2026-12-05). Where the stop is stays as it was found."""
        if not 0 <= self._stop_index < len(self._stops):
            return None
        stop = self._stops[self._stop_index]
        if not self._classes_as_found(stop.obj):
            fresh = self._known_objects().by_id.get(stop.obj.object_id)
            if fresh is not None:
                stop = dataclasses.replace(stop, obj=fresh)
                self._stops[self._stop_index] = stop
        return stop

    def _classes_as_found(self, obj) -> bool:
        """Whether the object's labels still have the classes it was found
        with, the most common the same. Its own labels only: reading every
        object again takes 130-190 ms at 20,000 labels - not a cost for
        each Space after an edit."""
        counts: dict = {}
        for member in self.project._object_id_index.get(obj.object_id, ()):
            _image, label = self.project.get_label_by_id(member)
            if label is not None:
                counts[label.class_name] = counts.get(label.class_name, 0) + 1
        return (set(counts) == obj.classes
                and counts.get(obj.class_name, 0) == max(counts.values(),
                                                         default=0))

    def _whole_view_index(self) -> "int | None":
        """The stop index of the whole-image look that follows an image's
        objects (one past the last), or None where there is none: an image
        without stops, or Object Cycle - its every stop is the one object,
        and a look round each image is not what it is for."""
        if not self._stops or self._cycle_mode == CanvasMode.OBJECT_CYCLE:
            return None
        return len(self._stops)

    def _at_whole_view(self) -> bool:
        whole = self._whole_view_index()
        return whole is not None and self._stop_index == whole

    def _last_stop_index(self) -> int:
        """The image's last step: its whole-image look, else its last
        object."""
        whole = self._whole_view_index()
        return whole if whole is not None else len(self._stops) - 1

    def _set_class_by_cycle(self, name: str):
        self._class_by_cycle = True
        try:
            self.class_combo.setCurrentText(name)
        finally:
            self._class_by_cycle = False

    def _follow_object_class(self, obj):
        """At a stop the Class box takes the object's class (2026-12-05):
        a label placed there is of the object - and, of its class, links
        to it. For a class the project no longer has, the box is the
        user's own - not the class the stop before left in it."""
        name = obj.class_name
        if not name or name not in self.project.classes:
            self._restore_own_class()
            return
        if self.class_combo.currentText() != name:
            self._set_class_by_cycle(name)
        self._class_switched = name != self._own_class

    def _restore_own_class(self):
        """Away from an object - the whole-image look, an image without
        stops, the cycle left - the box is the user's own class again, so
        something else spotted there is not labelled as the last object."""
        if not self._class_switched:
            return
        self._class_switched = False
        own = self._own_class
        if own not in self.project.classes:
            # The user's class went meanwhile (its add undone, merged away):
            # the box falls back as a refill does when the class it shows
            # goes - to the first - not left on the last object's class.
            own = self.project.classes[0] if self.project.classes else None
            self._own_class = own
        if own and self.class_combo.currentText() != own:
            self._set_class_by_cycle(own)

    def _learn_stop_zoom(self):
        """Leaving a stop: a zoom the user changed there is how close they
        like to look - the stops after take it."""
        if self._stop_index < 0 or not self._stop_scale_set:
            return
        now = self.canvas._scene_units_per_pixel()
        if now > 0 and abs(now - self._stop_scale_set) > (
                0.02 * self._stop_scale_set):
            layer = self.canvas.get_layer(self._cycle_shown)
            if layer is not None and not layer.geo:
                # Kept as the map's metres, whichever mode it was set in.
                metres = self._map_metres_per_unit(layer)
                if not metres:
                    return
                now *= metres
            self._stop_zoom = now

    def _step_stop(self, step: int) -> bool:
        """Space (+1) or Ctrl+Space (-1) between the stops of the image
        shown; False when the step leaves the image."""
        self._learn_stop_zoom()
        index = self._stop_index + step
        if self._stop_index < 0 or not 0 <= index <= self._last_stop_index():
            return False
        self._cycle_direction = -step
        self._stop_index = index
        # Back off the final image's last stop: no longer at the end.
        self._cycle_at_end = False
        self._go_to_stop()
        self._show_cycle_status()
        self.canvas.setFocus()
        return True

    def _stop_status(self) -> str:
        """" - object 2/4: vessel 'convoy lead', labelled on 3 other
        images" for the status bar, or nothing away from a stop."""
        if self._at_whole_view():
            return " - the whole image, for anything the stops missed"
        if not 0 <= self._stop_index < len(self._stops):
            return ""
        stop = self._stops[self._stop_index]
        if self._cycle_mode == CanvasMode.OBJECT_CYCLE:
            return ("" if stop.labelled_here
                    else " - not labelled on this image yet")
        others = len(stop.obj.paths)
        return (f" - object {self._stop_index + 1}/{len(self._stops)}: "
                f"{stop.obj.name}, labelled on {others} other "
                f"image{'' if others == 1 else 's'}")

    def _link_to_stop(self, label_id: int, image_path: str):
        """A label just placed at a stop joins the stop's object - when the
        switch is on, the label is on the image the run is at, the object
        is not labelled there already (a second label placed at one stop
        is not linked), and the classes agree. Its own undo step, after
        the placement's: Ctrl+Z unlinks and keeps the label."""
        if not (self._stops_enabled() and self.link_to_stop_action.isChecked()
                and self.canvas._mode in STEP_CYCLE_MODES
                and 0 <= self._stop_index < len(self._stops)):
            return
        if self.canvas._path_to_layer.get(image_path) != self._cycle_shown:
            return
        stop = self._current_stop()
        _image, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        here = known_objects.path_key(image_path)
        members, images = [], set()
        for member in sorted(self.project._object_id_index.get(
                stop.obj.object_id, ())):
            if member == label_id:
                continue
            other_image, other = self.project.get_label_by_id(member)
            if other is None or other_image is None:
                continue
            if known_objects.path_key(other_image.path) == here:
                return                  # labelled here already
            members.append(other)
            images.add(known_objects.path_key(other_image.path))
        if not members:
            return
        if label.class_name not in {member.class_name for member in members}:
            self.statusBar.showMessage(
                f"Added {label.class_name} - not linked: the object at this "
                f"stop is labelled {stop.obj.name}", 6000)
            return
        self._on_labels_linked(members[0].id, label_id)
        self.statusBar.showMessage(
            f"Added {label.class_name} and linked it to the object at this "
            f"stop, now on {len(images) + 1} images (Ctrl+Z unlinks it)",
            6000)

    def _covering_layers(self, object_id) -> list:
        """(layer_id, image name) of every image on the map whose data
        holds the object's place - for Object Cycle with the stops on.
        Kept for the run while the place and the map stay as they are."""
        obj = self._known_objects().by_id.get(object_id)
        if obj is None:
            return []
        key = (object_id, round(obj.x, 3), round(obj.y, 3),
               len(self.canvas._layers))
        if key in self._covering:
            return self._covering[key]
        found = []
        for layer_id, layer in list(self.canvas._layers.items()):
            if not layer.geo or layer.bounds is None:
                continue
            west, south, east, north = layer.bounds
            x = known_objects.x_on(layer.bounds, layer._wraps, obj.x)
            if not (west <= x <= east and south <= obj.y <= north):
                continue
            if self._on_data(layer_id, layer, obj, x, obj.y):
                image = self._project_image_for(layer.file_path)
                found.append((layer_id, image.name if image is not None
                              else layer.name))
        self._covering = {key: found}
        return found

    def _prefetch_cycle_neighbours(self):
        """Read the images either side of this one before they are asked for.

        Stepping through a group used to stall on every press while the next
        image came off disk - long enough to be in the way on a slow machine.
        The neighbours are read in the background instead, so a step is usually
        just tiles being built from memory. Holding the one behind as well
        makes Ctrl+Space free, which is the common "wait, go back" case.
        """
        if not self._cycle_layers or self._cycle_index < 0:
            return
        # Nearest first, and the direction of travel ahead of the other, so the
        # likelier image is the one already reading when the next key lands.
        offsets = sorted(
            (offset for radius in range(1, CYCLE_PREFETCH_RADIUS + 1)
             for offset in (radius, -radius)),
            key=lambda offset: (abs(offset),
                                offset * self._cycle_direction < 0))
        neighbours = []
        for offset in offsets:
            index = self._cycle_index + offset
            if 0 <= index < len(self._cycle_layers):
                neighbours.append(self._cycle_layers[index])
        self.canvas.warm_layers(neighbours)

    def _layer_name(self, layer_id: str) -> str:
        """Return a layer's display name for logging (falls back to its id)."""
        layer = self.canvas.get_layer(layer_id)
        return layer.name if layer is not None else layer_id

    def _start_cycle_mode(self):
        """Initialize cycle mode with layers from selected group."""
        # Get and display the selected group name
        group_name = self.layer_panel.get_selected_group_name()
        if group_name:
            self.group_label.setText(f"Group: {group_name}")
        else:
            self.group_label.setText("")

        self._cycle_layers = self.layer_panel.get_all_layers_in_selected_group()
        if not self._cycle_layers:
            self.statusBar.showMessage("No layers in selected group", 3000)
            self._cycle_index = -1
            return
        self._cycle_group = list(self._cycle_layers)
        self._cycle_mode = CanvasMode.CYCLE

        # Pick up where a detour left off, else start at the last layer.
        resumed = self._parked_cycle_index(self._cycle_layers)
        if resumed is None:
            self._start_afresh()
        self._cycle_at_end = False
        self._cycle_index = (resumed if resumed is not None
                             else len(self._cycle_layers) - 1)
        layer_id = self._cycle_layers[self._cycle_index]
        self._cycle_show(layer_id)
        position, count = self._cycle_position()
        debug(f"cycle {'resume' if resumed is not None else 'start'}: group "
              f"'{group_name}' - {count} images; "
              f"at {self._layer_name(layer_id)} [{position}/{count}]")
        self._show_cycle_status(
            "Cycle resumed" if resumed is not None else "Cycle mode")

        # Give canvas keyboard focus so Space key works immediately
        self.canvas.setFocus()

    def _labeled_layers(self, group: list) -> list:
        """The layers of ``group`` whose image has at least one label, in
        the group's order."""
        labeled = []
        for layer_id in group:
            layer = self.canvas.get_layer(layer_id)
            image = (self._project_image_for(layer.file_path)
                     if layer is not None else None)
            if image is not None and image.labels:
                labeled.append(layer_id)
        return labeled

    def _start_labeled_cycle_mode(self):
        """Cycle the selected group's images that have labels.

        Asked for 2026-10-02: going back over what has been labelled in a
        group meant stepping through every image of it, labelled or not.
        This is Cycle over the labelled ones only - same order, same
        keys. The queue is what is labelled when the run starts; an image
        labelled later joins the next run.
        """
        group = self.layer_panel.get_all_layers_in_selected_group()
        group_name = self.layer_panel.get_selected_group_name()
        self.group_label.setText("Labeled Cycle")
        if not group:
            self.statusBar.showMessage(
                "Labeled Cycle needs a group: select one in the layer "
                "panel (or one of its images) and press Shift+C again", 5000)
            self._cycle_index = -1
            return
        queue = self._labeled_layers(group)
        if not queue:
            self._cycle_parked.pop(CanvasMode.LABELED_CYCLE, None)
            self.statusBar.showMessage(
                f"No labeled images in '{group_name}' yet", 5000)
            self._cycle_index = -1
            return
        # Back to the image a detour left - while it is still one of the
        # labelled images of this group. (Not "the same queue", as Cycle
        # asks: the detour may well have been to label another image.)
        resumed = None
        parked = self._cycle_parked.pop(CanvasMode.LABELED_CYCLE, None)
        if parked is not None and 0 <= parked[1] < len(parked[0]):
            was_on = parked[0][parked[1]]
            if was_on in queue and set(parked[0]) <= set(group):
                resumed = queue.index(was_on)
        if resumed is None:
            self._start_afresh()
        self._cycle_layers = queue
        self._cycle_group = list(group)
        self._cycle_mode = CanvasMode.LABELED_CYCLE
        self._cycle_at_end = False
        self._cycle_end_view = None
        self._cycle_index = (resumed if resumed is not None
                             else len(queue) - 1)
        self.group_label.setText(
            f"Labeled Cycle: {group_name} - {len(queue)} of {len(group)} "
            "labeled")
        layer_id = queue[self._cycle_index]
        self._cycle_show(layer_id)
        position, count = self._cycle_position()
        debug(f"labeled cycle {'resume' if resumed is not None else 'start'}"
              f": '{group_name}' - {count} of {len(group)} labeled; "
              f"at {self._layer_name(layer_id)} [{position}/{count}]")
        self._show_cycle_status(
            "Labeled Cycle resumed" if resumed is not None
            else "Labeled Cycle")
        self.canvas.setFocus()

    # -- Object Cycle (2026-11-19) ----------------------------------------
    #
    # Asked for by Ryan: step through the images one linked object is on -
    # Labeled Cycle, but for that object only. One stop per image, each
    # image fitted as Labeled Cycle fits it, and a run always opens on the
    # image of the label it was started from.

    _OBJECT_CYCLE_HOW = ("Object Cycle: point at a linked label and press "
                         "Shift+O, or right-click it > Cycle This Object's "
                         "Images")

    def _object_cycle_key(self):
        """Shift+O, or the Mode menu's Object Cycle. The label it starts
        from is the one under the mouse pointer, else the Snippet
        Editor's snippet in hand. With neither: in the mode, stay (or
        start the object again from its first image, at the end of a
        run); out of it, resume the run a detour left."""
        label_id = self.canvas.label_under_cursor()
        if label_id is None:
            editor = self._snippet_editor
            if editor is not None and editor.isVisible():
                entry = editor.strip.current_entry()
                if entry is not None:
                    label_id = entry["label_id"]
        if label_id is not None:
            self._start_object_cycle(label_id)
            return
        if self.canvas._mode == CanvasMode.OBJECT_CYCLE:
            self._sync_mode_actions(CanvasMode.OBJECT_CYCLE)
            if self._cycle_at_end and self._object_cycle_object is not None:
                self._suspend_cycle()
                self._cycle_parked.pop(CanvasMode.OBJECT_CYCLE, None)
                self._start_object_cycle_mode()
            return
        if (self._object_cycle_object is not None
                and CanvasMode.OBJECT_CYCLE in self._cycle_parked):
            self._set_mode(CanvasMode.OBJECT_CYCLE)
            return
        self._sync_mode_actions(self.canvas._mode)
        self.statusBar.showMessage(self._OBJECT_CYCLE_HOW, 6000)

    def _object_cycle_from_editor(self, label_id: int):
        """The Snippet Editor's Cycle Object on Map: the map comes to the
        front with it, as for Show on Map."""
        self._start_object_cycle(label_id)
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _start_object_cycle(self, label_id: int):
        """Cycle the images ``label_id``'s linked object is on, opening
        on this label's image - a new run, whatever was parked."""
        image, label = self.project.get_label_by_id(label_id)
        if label is None or image is None:
            return
        paths = set()
        for member in self.project._object_id_index.get(label.object_id, ()):
            other_image, other = self.project.get_label_by_id(member)
            if other is not None and other_image is not None:
                paths.add(known_objects.path_key(other_image.path))
        covering = set()
        if self._stops_enabled():
            # Images covering it count too (2.10.8): one label is enough
            # to go looking for the object on the rest.
            covering = {
                known_objects.path_key(self.canvas._layers[lid].file_path)
                for lid, _name in self._covering_layers(label.object_id)
                if lid in self.canvas._layers}
        if len(paths | covering) < 2:
            self._sync_mode_actions(self.canvas._mode)
            self.statusBar.showMessage(
                "Object Cycle: this label is not linked to a label on "
                "another image, and no other image covers it"
                if self._stops_enabled() else
                "Object Cycle: this label is not linked to a label on "
                "another image", 6000)
            return
        self._object_cycle_object = label.object_id
        self._object_cycle_start = label_id
        self._cycle_parked.pop(CanvasMode.OBJECT_CYCLE, None)
        if self.canvas._mode == CanvasMode.OBJECT_CYCLE:
            self._suspend_cycle()
            self._cycle_parked.pop(CanvasMode.OBJECT_CYCLE, None)
            self._start_object_cycle_mode()
            self._sync_mode_actions(CanvasMode.OBJECT_CYCLE)
        else:
            self._set_mode(CanvasMode.OBJECT_CYCLE)

    def _object_cycle_stops(self, object_id) -> tuple[list, dict, int]:
        """The object's stops, in the Snippet Editor's linked-row order
        (image name, then label id): one layer per image - a second view
        on one image is no second stop - with the object's label on each,
        and how many of its images could not be shown (file missing). An
        image not on the map yet is added, hidden, for the cycle to show.

        With the stops at objects on (2.10.8), the images on the map that
        cover the object without a label of it join in, in name order
        among the others, each with None for its label."""
        views = []
        for member in self.project._object_id_index.get(object_id, ()):
            image, label = self.project.get_label_by_id(member)
            if label is not None and image is not None:
                views.append((image.name, label.id, image))
        views.sort(key=lambda view: (view[0], view[1]))
        entries, on, missing, seen = [], {}, 0, set()
        for _name, member, image in views:
            if image.path in seen:
                continue
            seen.add(image.path)
            layer_id = self.canvas._path_to_layer.get(image.path)
            if layer_id is None:
                if not os.path.exists(image.path):
                    missing += 1
                    continue
                layer_id = self._add_layer_for_reveal(image)
                if layer_id is None:
                    missing += 1
                    continue
                # Added shown (a reveal shows it); the cycle shows it at
                # its stop and hides it after, as one it switched on.
                self.layer_panel.uncheck_layers([layer_id])
            entries.append((_name, member, layer_id))
            on[layer_id] = member
        if self._stops_enabled():
            for layer_id, name in self._covering_layers(object_id):
                if layer_id not in on:
                    entries.append((name, math.inf, layer_id))
                    on[layer_id] = None
            entries.sort(key=lambda entry: (entry[0], entry[1]))
        return [entry[2] for entry in entries], on, missing

    def _object_cycle_title(self, object_id, count: int,
                            missing: int = 0) -> str:
        """"Object Cycle: vessel 'convoy lead' - 4 images, 2 not labelled
        yet"."""
        name = ""
        for member in self.project._object_id_index.get(object_id, ()):
            _image, label = self.project.get_label_by_id(member)
            if label is not None:
                name = label.class_name + (
                    f" '{label.group_id}'" if label.group_id else "")
                break
        lost = f", {missing} not found" if missing else ""
        unlabelled = sum(1 for view in self._object_cycle_views.values()
                         if view is None)
        if unlabelled:
            lost = f", {unlabelled} not labelled yet" + lost
        return f"Object Cycle: {name} - {count} images{lost}"

    def _start_object_cycle_mode(self):
        """Enter Object Cycle. A start asked for opens on its label's
        image; without one, the run a detour left resumes where it was,
        and a fresh run opens on the first image."""
        object_id = self._object_cycle_object
        parked = self._cycle_parked.pop(CanvasMode.OBJECT_CYCLE, None)
        start, self._object_cycle_start = self._object_cycle_start, None
        if object_id is None:
            self.statusBar.showMessage(self._OBJECT_CYCLE_HOW, 6000)
            self._cycle_index = -1
            return
        layers, views, missing = self._object_cycle_stops(object_id)
        if not layers:
            self.statusBar.showMessage(
                "Object Cycle: none of this object's images is on this "
                "machine - use File > Locate Missing Images", 6000)
            self._cycle_index = -1
            return
        # Walked from the end of the queue to its start, as every cycle is.
        queue = list(reversed(layers))
        index = None
        if start is not None:
            image, _label = self.project.get_label_by_id(start)
            layer_id = (self.canvas._path_to_layer.get(image.path)
                        if image is not None else None)
            if layer_id in queue:
                index = queue.index(layer_id)
        elif parked is not None and 0 <= parked[1] < len(parked[0]):
            was_on = parked[0][parked[1]]
            if was_on in queue:
                index = queue.index(was_on)
        resumed = start is None and index is not None
        if not resumed:
            self._start_afresh()
        if index is None:
            index = len(queue) - 1
        self._object_cycle_views = views
        self._cycle_layers = queue
        self._cycle_group = list(queue)
        self._cycle_mode = CanvasMode.OBJECT_CYCLE
        self._cycle_at_end = False
        self._cycle_end_view = None
        self._cycle_index = index
        self.group_label.setText(
            self._object_cycle_title(object_id, len(queue), missing))
        self._cycle_show(queue[index])
        position, count = self._cycle_position()
        debug(f"object cycle {'resume' if resumed else 'start'}: "
              f"{object_id} - {count} images; at "
              f"{self._layer_name(queue[index])} [{position}/{count}]")
        self._show_cycle_status(
            "Object Cycle resumed" if resumed else "Object Cycle")
        self.canvas.setFocus()

    def _refresh_object_cycle(self) -> bool:
        """Before a step: the stops as the object is now - a view linked,
        unlinked or removed since the last step changes them - keeping
        the place by image. False, and said, when there is nothing left
        to step to."""
        object_id = self._object_cycle_object
        layers, views, missing = (self._object_cycle_stops(object_id)
                                  if object_id is not None else ([], {}, 0))
        queue = list(reversed(layers))
        self._object_cycle_views = views
        if queue == self._cycle_layers:
            return True
        current = (self._cycle_layers[self._cycle_index]
                   if 0 <= self._cycle_index < len(self._cycle_layers)
                   else None)
        if len(queue) < 2:
            self._cycle_layers = queue
            self._cycle_group = list(queue)
            self._cycle_index = 0 if queue else -1
            self._cycle_at_end = False
            self.statusBar.showMessage(
                "Object Cycle: this object is no longer on more than one "
                "image", 6000)
            return False
        if current in queue:
            index = queue.index(current)
        else:
            # Its image left the object: the place in the run is kept.
            index = min(max(self._cycle_index, 0), len(queue) - 1)
        self._cycle_layers = queue
        self._cycle_group = list(queue)
        self._cycle_index = index
        self._cycle_at_end = False
        self.group_label.setText(
            self._object_cycle_title(object_id, len(queue), missing))
        return True

    def _start_view_cycle_mode(self):
        """Cycle the selected group's images that intersect the view.

        Not every layer on screen: that queued other groups' tiles and
        hidden ones, in load order, and zoomed to one image it was the
        handful overlapping the margins - "6/6" for a group of 100. The
        group is the tree's selected group (an image stands for its own),
        the order the tree's, and the status names both counts.
        """
        self.group_label.setText("View Cycle")
        group = self.layer_panel.get_all_layers_in_selected_group()
        group_name = self.layer_panel.get_selected_group_name()
        if not group:
            self.statusBar.showMessage(
                "View Cycle needs a group: select one in the layer panel "
                "(or one of its images) and press V again", 5000)
            self._cycle_index = -1
            return
        on_screen = set(self.canvas.get_layers_in_view())
        resumed = self._resume_view_cycle(group, on_screen)
        if resumed is not None:
            self._cycle_layers, self._cycle_index = resumed
        else:
            self._start_afresh()
            self._cycle_layers = [lid for lid in group if lid in on_screen]
            self._cycle_index = len(self._cycle_layers) - 1
        if not self._cycle_layers:
            self.statusBar.showMessage(
                f"No images of '{group_name}' on screen: zoom or pan to "
                "them and press V again", 5000)
            self._cycle_index = -1
            return
        self._cycle_group = list(group)
        self._cycle_mode = CanvasMode.VIEW_CYCLE
        self._cycle_at_end = False
        self._cycle_end_view = None
        self.group_label.setText(
            f"View Cycle: {group_name} - {len(self._cycle_layers)} of "
            f"{len(group)} on screen")
        layer_id = self._cycle_layers[self._cycle_index]
        self._cycle_show(layer_id)
        position, count = self._cycle_position()
        debug(f"view cycle {'resume' if resumed is not None else 'start'}: "
              f"'{group_name}' - {count} of {len(group)} on screen; "
              f"at {self._layer_name(layer_id)} [{position}/{count}]")
        self._show_cycle_status(
            "View Cycle resumed" if resumed is not None else "View Cycle")

        # Give canvas keyboard focus so Space key works immediately
        self.canvas.setFocus()

    def _resume_view_cycle(self, group: list[str],
                           on_screen: set) -> "tuple[list[str], int] | None":
        """The parked View Cycle to pick up, as (queue, index), or None.

        A detour - the ruler, a label, a nudge of the view - comes back to
        the image it left, as long as that image is still on screen and
        the group is the same. Pan away to another area, or pick another
        group, and V means a new run there. (Requiring the fresh on-screen
        list to EQUAL the parked queue, as Cycle does with its group,
        never matched: the view had followed the cycle, so every detour
        ended the run.) The park is taken either way.
        """
        parked = self._cycle_parked.pop(CanvasMode.VIEW_CYCLE, None)
        if parked is None:
            return None
        queue, index = parked
        if not queue or not 0 <= index < len(queue):
            return None
        if not set(queue) <= set(group) or queue[index] not in on_screen:
            return None
        return list(queue), index

    def _view_cycle_runs_again(self) -> bool:
        """V at the end of a View Cycle: the same run over, or a new one?

        The same, while the view has not moved since the end was reached
        and the group is the same: "V=start again" means these images
        again, not the few tiles around the last one. Once the user has
        panned or zoomed (the wheel and right-drag work inside the mode),
        V takes the group's images now on screen.
        """
        if (self._cycle_mode != CanvasMode.VIEW_CYCLE
                or not self._cycle_at_end or self._cycle_end_view is None):
            return False
        then, now = self._cycle_end_view, self.canvas._get_view_bounds()
        span = max(then[2] - then[0], then[3] - then[1], 1e-9)
        if any(abs(a - b) > span * 0.01 for a, b in zip(now, then)):
            return False
        selected = self.layer_panel.get_all_layers_in_selected_group()
        return not selected or selected == self._cycle_group

    def _restart_from_the_top(self):
        """Run the current queue again from its first image."""
        self._cycle_direction = -1
        self._cycle_at_end = False
        self._cycle_end_view = None
        self._cycle_index = len(self._cycle_layers) - 1
        layer_id = self._cycle_layers[self._cycle_index]
        self._cycle_show(layer_id)
        position, count = self._cycle_position()
        debug(f"view cycle again: {count} images; "
              f"at {self._layer_name(layer_id)} [{position}/{count}]")
        self._show_cycle_status()
        self.canvas.setFocus()

    def _forget_cycled_layer(self, layer_id: str):
        """A layer is gone from the canvas: take it out of every cycle.

        It used to stay in the queue, and a step onto it hid the image
        before, showed nothing, and counted on. The live run and the parked
        runs both drop it, the position moving with the images that
        remain. If it was the image showing, the run moves on to the next
        once the panel has finished removing (_settle_cycle_after_removal).
        """
        self._cycle_turned_on.discard(layer_id)
        if self._cycle_shown == layer_id:
            self._cycle_shown = None
            self.canvas.set_active_image(None)
        for mode, (queue, index) in list(self._cycle_parked.items()):
            if layer_id in queue:
                queue, index, _gone = self._without(queue, index, layer_id)
                if queue:
                    self._cycle_parked[mode] = (queue, index)
                else:
                    del self._cycle_parked[mode]
        if layer_id in self._cycle_group:
            self._cycle_group.remove(layer_id)
        if layer_id in self._cycle_layers:
            was_final = self._cycle_layers[0] == layer_id
            self._cycle_layers, self._cycle_index, gone = self._without(
                self._cycle_layers, self._cycle_index, layer_id)
            if gone:
                self._cycle_current_removed = True
                # The final image gone: the run ends on the one before it.
                self._cycle_at_end = was_final and bool(self._cycle_layers)
                self._cycle_settle_timer.start(0)

    @staticmethod
    def _without(queue: list, index: int, layer_id: str) -> tuple:
        """``queue`` less ``layer_id``, and ``index`` moved to keep its
        image - or, when that is the image removed, moved to the next the
        run would have shown (the one before it when it was the last).

        Returns (queue, index, current_was_removed).
        """
        position = queue.index(layer_id)
        queue = [lid for lid in queue if lid != layer_id]
        if not queue:
            return queue, -1, position == index
        if position < index:
            return queue, index - 1, False
        if position > index:
            return queue, index, False
        return queue, max(0, index - 1), True

    def _settle_cycle_after_removal(self):
        """The panel is done removing: show the image the run is on now."""
        if not self._cycle_current_removed:
            return
        self._cycle_current_removed = False
        if not self._cycle_layers:
            self._cycle_index = -1
            self._cycle_at_end = False
            if self.canvas._mode == CanvasMode.WATERFALL:
                # Not left in a Waterfall of nothing: the waypoints hidden
                # and the map's detail held back until another mode key
                # (bug hunt 2026-12-05).
                self._set_mode(CanvasMode.PAN)
            self.statusBar.showMessage(
                "Cycle ended: its images were removed", 5000)
            return
        # Opened at its first stop, as a step on shows an image - not at its
        # whole look because the step before was a step back.
        self._cycle_direction = -1
        self._cycle_show(self._cycle_layers[self._cycle_index])
        self._show_cycle_status()

    def _start_waterfall_mode(self, start_at: "str | None" = None):
        """Step through the selected bottom-level group one image at a time,
        each shown as its pixels are stored on disk.

        Asked for 2026-12-05 in place of the one long column the group used
        to be stacked into and glided along with Space held ("the old
        waterfall mode everybody dislikes"): this is Cycle - Space next,
        Ctrl+Space back, the ends said, the place kept through a detour -
        with every image raw, row 0 at the top as on disk rather than
        turned to north-up, and the whole image framed as close as the
        view allows. A label placed here is where its pixel is on the
        ground by the file's georeferencing, as anywhere else. With View >
        Cycling's switch on it stops at the objects other images labelled,
        as Cycle does (2026-12-06; _stops_as_stored).

        The group stays laid out raw while the mode lasts; the images of
        it the user had switched on are off meanwhile. It opens on
        ``start_at`` - the image a cycle was on - when that is in the
        group, else where Waterfall last left this group, else at the
        bottom of the group, where the cycles start.
        """
        # Waterfall only works on bottom-level groups: a group of groups has no
        # single well-defined image sequence to step through. (Pan first, then
        # the message: leaving a mode clears its status line.)
        if self.layer_panel.selected_group_is_bottom_level() is False:
            self._set_mode(CanvasMode.PAN)
            self.statusBar.showMessage(
                "Waterfall needs a bottom-level group (no sub-groups) - "
                "select one and try again", 5000)
            return

        group_name = self.layer_panel.get_selected_group_name()
        self.group_label.setText(f"Group: {group_name}" if group_name else "")

        layer_ids = self.layer_panel.get_all_layers_in_selected_group()
        if not layer_ids:
            self._set_mode(CanvasMode.PAN)
            self.statusBar.showMessage("No layers in selected group", 3000)
            return

        if (self.canvas._waterfall_active
                and layer_ids != self._waterfall_group):
            # Another group (W pressed again): put this one back as it was
            # found, first.
            self._unstack_waterfall()
        if not self.canvas._waterfall_active:
            self._stack_waterfall(layer_ids)

        self._cycle_layers = list(layer_ids)
        self._cycle_group = list(layer_ids)
        self._cycle_mode = CanvasMode.WATERFALL
        resumed = self._parked_cycle_index(layer_ids, CanvasMode.WATERFALL)
        if start_at in layer_ids:
            index = layer_ids.index(start_at)
        elif resumed is not None:
            index = resumed
        else:
            index = len(layer_ids) - 1      # the bottom, where cycles start
        if start_at not in layer_ids and resumed is None:
            # A fresh run, at its first image's first stop - not a stop a
            # run before was left at (_start_afresh). From a cycle on one
            # of the group's images, that cycle's stop is kept: the same
            # object, shown as stored.
            self._start_afresh()
        self._cycle_at_end = False
        self._cycle_index = index
        layer_id = layer_ids[index]
        self._cycle_show(layer_id)
        position, count = self._cycle_position()
        debug(f"waterfall: group '{group_name}' - {count} images; "
              f"at {self._layer_name(layer_id)} [{position}/{count}]")
        self._show_cycle_status()
        # Keyboard focus on the canvas, so Space steps at once.
        self.canvas.setFocus()

    def _cycle_to_next_layer(self):
        """Toggle off current layer, turn on and zoom to the next layer in the cycle."""
        if (self._cycle_mode == CanvasMode.OBJECT_CYCLE
                and not self._refresh_object_cycle()):
            return
        if not self._cycle_layers or self._cycle_index < 0:
            self.statusBar.showMessage("No layers to cycle through", 3000)
            return
        if self._step_stop(+1):         # the image's next stop (2.10.8)
            return

        self._cycle_direction = -1

        if self._cycle_index == 0:
            # On the final image. Stay on it, and say so. Running past the
            # end used to hide this image, throw the queue away and post
            # "Cycle complete" to the status bar - after which Ctrl+Space
            # had nothing to go back through, and the message was easy to
            # miss.
            if not self._cycle_at_end:
                # Where the view is at the end: V here runs the queue
                # again unless the view moves first (_view_cycle_runs_again).
                self._cycle_end_view = self.canvas._get_view_bounds()
            self._cycle_at_end = True
            scope, restart_key = self._cycle_scope()
            count = len(self._cycle_layers)
            on_screen = (" on screen"
                         if self._cycle_mode == CanvasMode.VIEW_CYCLE else "")
            debug(f"cycle at end: {count}/{count}")
            self.canvas.show_notice(
                f"End of {scope} \N{EM DASH} {count} of {count}{on_screen}")
            self.statusBar.showMessage(
                f"End of {scope}: Layer {count}/{count} - Ctrl+Space=prev, "
                f"{restart_key}=start again", 0)
            self.canvas.setFocus()
            return

        # Move to previous index (going backwards through the list), hiding
        # the current image and showing the next.
        self._cycle_index -= 1
        next_layer_id = self._cycle_layers[self._cycle_index]
        self._cycle_show(next_layer_id)
        position, count = self._cycle_position()
        debug(f"cycle next: {self._layer_name(next_layer_id)} "
              f"[{position}/{count}, {count - position} remaining]")
        self._show_cycle_status()

        # Refocus canvas so Space key continues to work
        self.canvas.setFocus()

    def _cycle_to_prev_layer(self):
        """Go back to the previous layer in the cycle (undo the last forward step)."""
        if (self._cycle_mode == CanvasMode.OBJECT_CYCLE
                and not self._refresh_object_cycle()):
            return
        if not self._cycle_layers or self._cycle_index < 0:
            self.statusBar.showMessage("No layers to cycle through", 3000)
            return
        if self._step_stop(-1):         # the image's stop before (2.10.8)
            return

        self._cycle_direction = 1

        # Already on the first image: stay, and say so.
        if self._cycle_index >= len(self._cycle_layers) - 1:
            scope, _key = self._cycle_scope()
            count = len(self._cycle_layers)
            self.canvas.show_notice(
                f"Start of {scope} \N{EM DASH} 1 of {count}")
            self.canvas.setFocus()
            return

        # Stepping back off the final image: no longer at the end, so a
        # stray C is once again a stray C.
        self._cycle_at_end = False

        # Move to next index (going forwards through the list = backwards in
        # cycle), hiding the current image and showing the previous one.
        self._cycle_index += 1
        prev_layer_id = self._cycle_layers[self._cycle_index]
        self._cycle_show(prev_layer_id)
        position, count = self._cycle_position()
        debug(f"cycle prev: {self._layer_name(prev_layer_id)} "
              f"[{position}/{count}, {count - position} remaining]")
        self._show_cycle_status()

        # Refocus canvas so keys continue to work
        self.canvas.setFocus()

    def _on_class_changed(self, class_name: str):
        """Handle class selection change."""
        self.canvas.set_current_class(class_name)
        if not self._class_by_cycle:
            self._class_chosen(class_name)

    def _class_chosen(self, class_name: str):
        """The user's choice: what the box comes back to away from a
        cycle's stop (2026-12-05) - also when it is the class a stop shows
        already, picked from the list or by its key."""
        self._own_class = class_name
        self._class_switched = False

    def _update_class_combo(self):
        """Update the class combo box with current classes."""
        current = self.class_combo.currentText()
        # A refill passes through other classes on the way: none of them
        # is the user's choice.
        self._class_by_cycle = True
        try:
            self.class_combo.clear()
            self.class_combo.addItems(self.project.classes)

            # Restore selection if possible
            if current in self.project.classes:
                self.class_combo.setCurrentText(current)
            elif self.project.classes:
                self.class_combo.setCurrentIndex(0)
        finally:
            self._class_by_cycle = False
        if not self._class_switched:
            self._own_class = self.class_combo.currentText()

        # Where else a class can be chosen for an existing label.
        self.canvas.class_names = list(self.project.classes)
        if self._snippet_editor is not None:
            self._snippet_editor.set_classes(self.project.classes)
        if self._model_review is not None:
            self._model_review.set_classes(self.project.classes,
                                           self._class_colours())

        # The description picker follows the same project switches (open,
        # new, combine, recovery) - refreshed here so no site can update
        # one picker and forget the other.
        self._update_description_combo()

    # The picker's "apply nothing" entry (index 0, Shift+0).
    NO_DESCRIPTION = "(none)"

    def _update_description_combo(self):
        """Rebuild the description picker: "(none)" plus the presets."""
        current = self.description_combo.currentText()
        self.description_combo.blockSignals(True)
        self.description_combo.clear()
        self.description_combo.addItem(self.NO_DESCRIPTION)
        self.description_combo.addItems(self.project.descriptions)
        if current in self.project.descriptions:
            self.description_combo.setCurrentText(current)
        else:
            self.description_combo.setCurrentIndex(0)
        self.description_combo.blockSignals(False)

    def _active_description(self) -> str:
        """The preset applied to newly placed labels ("" for none)."""
        if self.description_combo.currentIndex() <= 0:
            return ""
        return self.description_combo.currentText()

    def _edit_descriptions(self):
        """Open the description-preset editor (Labels menu)."""
        dialog = DescriptionEditorDialog(self.project.descriptions, self)
        if dialog.exec_():
            # Unlike classes, nothing to reconcile: presets only seed NEW
            # labels, so editing the list never touches existing ones.
            with self._recorded("Edit description presets",
                                lists=("descriptions",)):
                self.project.descriptions = dialog.get_descriptions()
            self._mark_unsaved()
            self._update_description_combo()

    def _mask_name_presets(self) -> list:
        """The presets to offer, seeded from the masks already painted.

        Projects predating 4.4 have no list but plenty of mask names, in
        their masks. Seeding from those means the picker is useful on the
        first open rather than after someone retypes a survey's worth of
        names.
        """
        presets = list(self.project.mask_names)
        known = set(presets)
        for name in mask_names_in_use(self.project):
            if name not in known:
                known.add(name)
                presets.append(name)
        return presets

    def _edit_mask_names(self):
        """Open the mask-name preset editor (Labels menu)."""
        dialog = MaskNameEditorDialog(self._mask_name_presets(), self)
        if dialog.exec_():
            # Like descriptions, nothing to reconcile: a mask already
            # painted keeps its name; this list only feeds the picker.
            with self._recorded("Edit mask names", lists=("mask_names",)):
                self.project.mask_names = dialog.get_mask_names()
            self._mark_unsaved()
            self._push_mask_names()

    def _push_mask_names(self):
        """Give the Snippet Editor, if open, the current preset list."""
        if self._snippet_editor is not None:
            self._snippet_editor.set_mask_names(self._mask_name_presets())

    def _on_mask_names_changed(self, names):
        """A name typed in the Snippet Editor joined the project's presets."""
        with self._recorded("Add mask name", lists=("mask_names",)):
            self.project.mask_names = list(names)
        self._mark_unsaved()

    def _select_description(self, number: int):
        """Shift+1-9 / Shift+0: activate preset ``number`` (0 = none).

        The preset already in hand switches itself off: pressing its own
        key again goes back to none. Reaching across the number row for
        Shift+0 meant letting go of the mouse, which is what labellers
        actually complained about (2026-09-20); 1-6 and back is now all
        left-hand work.
        """
        if number and number > len(self.project.descriptions):
            return False
        if number == self.description_combo.currentIndex():
            number = 0                      # the same one again: turn it off
        self.description_combo.setCurrentIndex(number)   # 0 is "(none)"
        # Over the imagery, where the eyes are - the status bar is not read
        # while labelling. It fades on its own (CanvasNotice).
        text = ("Description: none" if number == 0 else
                f"Description: {self.description_combo.currentText()}")
        self.statusBar.showMessage(text, 2000)
        self.canvas.show_notice(text)
        return True

    def _get_class_color(self, class_name: str) -> QColor:
        """Get the color for a class."""
        if class_name in self.project.classes:
            idx = self.project.classes.index(class_name)
            return CLASS_COLORS[idx % len(CLASS_COLORS)]
        return CLASS_COLORS[0]

    def _on_label_placed(
            self,
            pixel_x: float,
            pixel_y: float,
            lon: float,
            lat: float,
            image_name: str,
            image_group: str,
            image_path: str):
        """Handle a new label being placed."""
        class_name = self.canvas.get_current_class()
        if not class_name:
            self.statusBar.showMessage("No class selected", 3000)
            return

        # Add to project, seeded with the active description preset (the
        # Description box / Shift+1-9), so a "spring" pass never retypes it.
        self._mark_unsaved()
        with self._recorded("Place label"):
            label = self.project.add_label(
                class_name=class_name,
                pixel_x=pixel_x, pixel_y=pixel_y,
                lon=lon, lat=lat,
                image_name=image_name,
                image_group=image_group,
                image_path=image_path,
                description=self._active_description()
            )
            self._stamp(label, "created")
        debug(f"label added: #{label.id} '{class_name}' on {image_name} "
              f"at pixel ({pixel_x:.1f}, {pixel_y:.1f}) "
              f"[{self.project.label_count} total]")

        # Add visual marker
        color = self._get_class_color(class_name)
        self.canvas.add_label_marker(
            label.id,
            lon,
            lat,
            image_name,
            image_group,
            image_path,
            class_name,
            color,
            pixel_x=pixel_x,
            pixel_y=pixel_y)

        # The marker tooltip shows the description, like the refresh path.
        if label.description:
            self.canvas.set_label_description(label.id, label.description)
        made = label.attribution.get("created")
        if made:
            self.canvas.set_label_made_by(label.id,
                                          f"Labelled by {made['by']}")

        # Add to labeled images panel incrementally (O(1) instead of full refresh)
        image = self.project.images.get(image_path)
        if image:
            self.layer_panel.add_label_to_panel(label, image)
            self._snippet_panel_placed(image, label)

        # In waterfall, show this label on the other images that contain it.
        self._update_waterfall_projections()
        self._editor_follows()
        self._schedule_refresh("review")

        # Show appropriate message for geo vs pixel layers
        layer = self.canvas.get_layer(self.canvas._path_to_layer.get(image_path, ""))
        if layer and not layer.geo:
            self.statusBar.showMessage(
                f"Added label: {class_name} at pixel ({pixel_x:.1f}, {pixel_y:.1f}) on {image_name}",
                3000)
        else:
            self.statusBar.showMessage(
                f"Added label: {class_name} at ({
                    lon:.6f}, {
                    lat:.6f}) on {image_name}",
                3000
            )
        # At a cycle's stop: joined to the stop's object (2.10.8).
        self._link_to_stop(label.id, image_path)

    def _on_label_removed(self, label_id: int, image_path: str):
        """Handle a label being removed."""
        debug(f"label removed: #{label_id} "
              f"[{self.project.label_count - 1} remaining]")
        # Remove from project
        with self._recorded("Remove label", labels=[label_id],
                            coalesce=True):
            self.project.remove_label(label_id)
        self._mark_unsaved()

        # Remove visual marker
        self.canvas.remove_label_marker(label_id)

        # Remove from labeled images panel incrementally (O(1) instead of full refresh)
        self.layer_panel.remove_label_from_panel(label_id)
        self._snippet_panel_removed(label_id)

        # Its group may have shrunk to one label - that survivor's halo goes.
        self._update_ring_colors()

        # Projections may reference the removed label.
        self._update_waterfall_projections()
        self._editor_follows()
        self._refresh_cleaner()
        self._schedule_refresh("review")

        self.statusBar.showMessage("Removed label", 3000)

    # ------------------------------------------------------------------
    # Moving a label (canvas: right-click > Move, then click)
    # ------------------------------------------------------------------

    _WARN_MOVE_KEY = "labels/warn_move_other_image"

    def _warns_before_cross_image_move(self) -> bool:
        """Whether a move onto another image asks first (it does, until
        switched off)."""
        return str(settings_scope.settings().value(
            self._WARN_MOVE_KEY, "true")).lower() != "false"

    def _set_warn_before_move(self, on: bool):
        settings_scope.settings().setValue(
            self._WARN_MOVE_KEY, "true" if on else "false")
        if self.warn_move_action.isChecked() != bool(on):
            self.warn_move_action.setChecked(bool(on))

    def _cross_image_move_plan(self, label, target_image, lon, lat) -> tuple:
        """What a label keeps of its orientation on another image, and
        what it loses there: (pixel angle or None, [what is lost]).

        Masks are run-lengths over the image they were painted on, and the
        pixel angle is an angle in that image's grid; neither means
        anything on another. The true-north heading does, and is turned
        back into the new image's pixel angle where both have
        georeferencing - as it is for a heading shared between linked
        labels.
        """
        lost = []
        if label.masks:
            lost.append(f"its {len(label.masks)} mask(s)")
        px_rad = None
        if label.orientation_deg is not None and target_image is not None:
            px_rad = pixel_angle_from_heading(
                label.orientation_deg, lon, lat,
                target_image.get_affine(), target_image.get_crs())
        if px_rad is None and (label.orientation_px_rad is not None
                               or label.orientation_deg is not None):
            lost.append("its orientation")
        return px_rad, lost

    def _move_warning_box(self, text: str) -> QMessageBox:
        """The question asked before a label moves to another image, with
        its own switch for not being asked again."""
        box = QMessageBox(QMessageBox.Warning, "Move Label to Another Image",
                          text, QMessageBox.NoButton, self)
        box.move_button = box.addButton("Move", QMessageBox.AcceptRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.keep_warning = QCheckBox(
            "Warn me before moving a label to another image")
        box.keep_warning.setChecked(True)
        box.setCheckBox(box.keep_warning)
        return box

    def _ask_move_to_other_image(self, text: str) -> tuple:
        """(go ahead, keep warning) from the question box."""
        box = self._move_warning_box(text)
        box.exec_()
        return (box.clickedButton() is box.move_button,
                box.keep_warning.isChecked())

    def _on_label_move_requested(self, label_id: int, pixel_x: float,
                                 pixel_y: float, lon: float, lat: float,
                                 image_name: str, image_group: str,
                                 image_path: str):
        """Move a label to where the user clicked.

        On its own image that is its position and nothing else: what was
        recorded on it - masks, orientation, size, rating, review - was
        recorded on that image and stays. Onto ANOTHER image the label
        changes hands, which is rarely what a click meant, so it asks
        first (Labels > Warn Before Moving a Label to Another Image, on
        until switched off) and says what the label cannot take with it.
        One undo step either way.
        """
        image, label = self.project.get_label_by_id(label_id)
        if label is None or image is None:
            return
        target = self._project_image_for(image_path)
        other_image = (os.path.normcase(canonical_path(image_path))
                       != os.path.normcase(canonical_path(image.path)))
        px_rad, lost = None, []
        if other_image:
            px_rad, lost = self._cross_image_move_plan(
                label, target, lon, lat)
            if self._warns_before_cross_image_move():
                text = (f"Label #{label.id} ({label.class_name}) is on "
                        f"{image.name}.\n\nMove it to {image_name}?")
                if lost:
                    text += (f"\n\nIt will lose {' and '.join(lost)}, "
                             f"recorded on {image.name}'s pixels.")
                go_ahead, keep_warning = self._ask_move_to_other_image(text)
                if not go_ahead:
                    self.statusBar.showMessage(
                        "Move cancelled - the label is where it was", 4000)
                    return
                if not keep_warning:
                    self._set_warn_before_move(False)
        new_entry = target is None
        with self._recorded("Move label", labels=[label_id],
                            images=[image_path] if new_entry else ()):
            self.project.move_label(
                label_id, pixel_x, pixel_y, lon, lat,
                image_path=(target.path if target is not None
                            else image_path) if other_image else "",
                image_name=image_name, image_group=image_group)
            if other_image:
                label.masks = []
                label.orientation_px_rad = px_rad
                label.orientation_derived = px_rad is not None
                if px_rad is None:
                    label.orientation_deg = None
            self._stamp(label, "position")
        self._mark_unsaved()
        image, label = self.project.get_label_by_id(label_id)
        debug(f"label moved: #{label_id} to pixel ({pixel_x:.1f}, "
              f"{pixel_y:.1f}) on {image.name}"
              + (" (another image)" if other_image else ""))
        self.canvas.remove_label_marker(label_id)
        self._add_label_marker(image, label)
        if other_image:
            self.layer_panel.remove_label_from_panel(label_id)
            self.layer_panel.add_label_to_panel(label, image)
        else:
            self.layer_panel.update_label_in_panel(label, image)
        self._update_waterfall_projections()
        # Its snippet is cut around the label: every view of it is stale.
        self._reseat_open_editors()
        self._schedule_refresh("review")
        self.statusBar.showMessage(
            f"Moved label #{label_id} to {image.name}"
            + (f" - without {' and '.join(lost)}" if lost else "")
            if other_image else f"Moved label #{label_id}", 5000)

    def _on_label_position_changed(self, label_id: int, pixel_x: float,
                                   pixel_y: float):
        """The Snippet Editor's Move label tool: another place on the
        label's own image. The same move as the canvas's - one undo step,
        nothing else on the label touched - found from a pixel instead of
        a click on the map.
        """
        image, label = self.project.get_label_by_id(label_id)
        if label is None or image is None:
            return
        # (lat, lon), or None for an image that says nothing of the
        # ground - whose labels keep the placeholder they have.
        ground = image.pixel_to_latlon(pixel_x, pixel_y)
        lat, lon = ground if ground is not None else (label.lat, label.lon)
        self._on_label_move_requested(label_id, pixel_x, pixel_y, lon, lat,
                                      image.name, image.group, image.path)

    def _update_waterfall_projections(self):
        """Refresh the projected label markers in waterfall mode.

        Gathers every label whose source image carries georeferencing (only
        those have a real lat/lon) and asks the canvas to display each one on
        the other stacked images that geographically contain it. No-op outside
        waterfall mode.
        """
        if not self.canvas._waterfall_active:
            return
        infos = []
        for image, label in self.project.get_all_labels():
            layer = self.canvas.get_layer(
                self.canvas._path_to_layer.get(image.path, ""))
            if layer is None or layer._src_crs is None:
                continue  # plain image - a pixel has no meaningful lat/lon
            ground = image.ground_of(label)
            if ground is None:
                continue  # ...nor has a label nobody gave one (hunt M9)
            infos.append((label.id, ground[1], ground[0], label.class_name,
                          self._get_class_color(label.class_name), image.path,
                          self._label_ring_color(label)))
        self.canvas.set_waterfall_projections(infos)

    def _sync_measurements_in_group(self, label_id1: int, label_id2: int) -> int:
        """Make a just-linked object group share one measurement.

        Only runs when the "Wire meas. to linked objects" option is on. Picks a
        donor measurement (preferring the link source, then the clicked label,
        then any measured label in the group) and applies its length/width to
        every other label in the group. This is what makes linking a measured
        object to an unmeasured one propagate the values immediately.

        Returns the number of labels updated (0 if wiring is off, nobody in the
        group has a measurement, or the group is already consistent).
        """
        if not shares_with_linked():
            return 0

        linked = self.project.get_linked_labels(label_id1)
        if not linked:
            return 0
        group = [lbl for _, lbl in linked]

        def has_meas(lbl):
            """Return True if the label has a length or width measurement."""
            return lbl.length_m is not None or lbl.width_m is not None

        # Choose the donor: link source first, then the clicked label, then any
        # measured label in the group.
        _, l1 = self.project.get_label_by_id(label_id1)
        _, l2 = self.project.get_label_by_id(label_id2)
        donor = None
        if l1 and has_meas(l1):
            donor = l1
        elif l2 and has_meas(l2):
            donor = l2
        else:
            donor = next((lbl for lbl in group if has_meas(lbl)), None)
        if donor is None:
            return 0  # no measurements anywhere in the group

        length_m, width_m = donor.length_m, donor.width_m
        has_measurement = length_m is not None or width_m is not None
        updated = 0
        for lbl in group:
            if lbl.length_m == length_m and lbl.width_m == width_m:
                continue  # already consistent
            lbl.length_m = length_m
            lbl.width_m = width_m
            self.canvas.set_label_measured(
                lbl.id, has_measurement, length_m, width_m)
            updated += 1
        return updated

    def _on_labels_linked(self, label_id1: int, label_id2: int):
        """Handle two labels being linked."""
        with self._recorded("Link labels",
                            labels=self._object_ids_of(label_id1, label_id2),
                            coalesce=True):
            object_id = self.project.link_labels(label_id1, label_id2)
            if object_id:
                for lid in (label_id1, label_id2):
                    self._stamp(self.project.get_label_by_id(lid)[1], "link")
            # If wiring is on, propagate any existing measurement across
            # the newly-merged group - inside the step, so undo takes it
            # back with the link.
            synced = (self._sync_measurements_in_group(label_id1, label_id2)
                      if object_id else 0)

        if object_id:
            self._mark_unsaved()
            # Update the linked status for all labels with this object_id
            linked_labels = self.project.get_linked_labels(label_id1)
            for _, label in linked_labels:
                self.canvas.set_label_linked(label.id, True)
                # Linking may have spread a shared group name onto labels
                # that did not carry one; their tooltips must follow.
                self.canvas.set_label_group_id(label.id, label.group_id)

            # The whole merged group shares one halo colour now; markers on
            # every affected label (and any waterfall projections) follow.
            self._update_ring_colors()
            self._update_waterfall_projections()

            # Refresh labeled images panel (grouping may have changed)
            self._schedule_refresh("labeled", "snippets")
            self._editor_follows()

            count = len(linked_labels)
            msg = f"Linked labels (object has {count} labels)"
            if synced:
                msg += f" · shared measurements to {synced}"
            self.statusBar.showMessage(msg, 3000)
        else:
            self.statusBar.showMessage("Failed to link labels", 3000)

    def _describe_label(self, label_id: int):
        """Prompt for the free-text description of one label.

        Multi-line, because a description is a note rather than a name. The
        text is stored on this label only: linked labels are the same object
        seen in different images, and what is worth describing is usually what
        differs between those views. This is why it is not applied across the
        object group the way "Wire meas. to linked objects" applies
        measurements - see _on_size_changed.
        """
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        text, accepted = QInputDialog.getMultiLineText(
            self, "Label Description",
            f"Describe this {label.class_name}:", label.description)
        if not accepted:
            return
        self._set_label_description(label_id, text)
        # The Snippet Editor shows it too.
        self._schedule_refresh("editors")

    def _set_label_description(self, label_id: int, text: str):
        """Store a label's description - from the prompt above, or as the
        Snippet Editor's Notes section reports it. One undo step."""
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        with self._recorded("Describe label", labels=[label_id]):
            if label.description != text.strip():
                label.description = text.strip()
                self._stamp(label, "description")
        self._mark_unsaved()
        self.canvas.set_label_description(label_id, label.description)
        self._label_row_changed(label_id)
        self.statusBar.showMessage(
            "Description saved" if label.description else "Description cleared",
            3000)

    def _edit_group_id(self, label_id: int):
        """Prompt for the shared group name of a label's linked group.

        Unlike the description, this is one value for the whole group by
        contract: the project applies it to every linked label at once, and
        every affected marker's tooltip follows. Setting it on an unlinked
        label names just that label - the name travels when it is linked.
        """
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        text, accepted = QInputDialog.getText(
            self, "Group ID",
            "Shared name for this linked group:", text=label.group_id)
        if not accepted:
            return
        self._set_label_group_id(label_id, text)

    def _set_label_group_id(self, label_id: int, text: str):
        """Name a label's whole linked group - from the prompt above, or
        as the Snippet Editor's Notes section reports it. One undo step."""
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        with self._recorded("Set group ID",
                            labels=self._object_ids_of(label_id)):
            changed = self.project.set_group_id(label_id, text)
            for lid in changed:
                self._stamp(self.project.get_label_by_id(lid)[1], "group_id")
        self._mark_unsaved()
        for lid in changed:
            # Marker may not exist when its image is not loaded; the
            # refresh path re-applies it later, like the description.
            self.canvas.set_label_group_id(lid, label.group_id)
            self._label_row_changed(lid)
        # The Snippet Editor names objects by it, and shows it on every
        # label of the group. Once this turn is over: the name may have
        # come from the editor, part-way through showing its next snippet.
        self._schedule_refresh("editors")
        n = len(changed)
        note = f" across {n} linked labels" if n > 1 else ""
        self.statusBar.showMessage(
            (f"Group ID set{note}" if label.group_id
             else f"Group ID cleared{note}"), 4000)

    def _on_label_unlinked(self, label_id: int):
        """Handle a label being unlinked from its object group."""
        # First get the labels that were linked before unlinking
        old_linked = self.project.get_linked_labels(label_id)

        with self._recorded("Unlink label",
                            labels=self._object_ids_of(label_id),
                            coalesce=True):
            self.project.unlink_label(label_id)
        self._mark_unsaved()

        # Update the unlinked label; it left the named group, so its group
        # name is gone too.
        self.canvas.set_label_linked(label_id, False)
        self.canvas.set_label_group_id(label_id, "")

        # Clear highlight from the unlinked label
        self.canvas.highlight_labels([label_id], highlight=False)

        # Update remaining linked labels (if only 1 left, it's no longer
        # "linked")
        remaining = [l for _, l in old_linked if l.id != label_id]
        if len(remaining) == 1:
            self.canvas.set_label_linked(remaining[0].id, False)
            # Also clear highlight since it's no longer part of a group
            self.canvas.highlight_labels([remaining[0].id], highlight=False)

        # The leaver loses its halo; a group shrunk to one loses its too.
        self._update_ring_colors()
        self._update_waterfall_projections()

        # Grouping changed, so the tree really is rebuilt - but once
        # per gesture, not once per label an unlink or box link touches.
        self._schedule_refresh("labeled", "snippets")
        self._editor_follows()

        self.statusBar.showMessage("Label unlinked from object", 3000)

    def _on_link_mode_changed(self, is_active: bool, message: str):
        """Handle link mode state changes."""
        if is_active:
            self.statusBar.showMessage(message, 0)  # 0 = no timeout
        else:
            self.statusBar.clearMessage()

    def _on_size_changed(self, label_id: int, length_m, width_m):
        """Store a length and width the Snippet Editor measured.

        One label at a time: sharing a size with the labels of the same
        object is the editor's to decide (its "Apply size to linked
        labels"), and it reports each label it gave one to.
        """
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        # Coalesced: a size shared to the linked labels arrives as a report
        # per label in one turn.
        with self._recorded("Set size", labels=[label_id], coalesce=True):
            if (label.length_m, label.width_m) != (length_m, width_m):
                label.length_m, label.width_m = length_m, width_m
                self._stamp(label, "size")
        self._mark_unsaved()
        self._recovery_soon_timer.start()
        # The marker may not exist if its image is not loaded; it is
        # adorned when it is.
        self.canvas.set_label_measured(
            label_id, length_m is not None or width_m is not None,
            length_m, width_m)
        self._label_row_changed(label_id)
        self.statusBar.showMessage(
            f"Label #{label_id}: size cleared"
            if length_m is None and width_m is None else
            f"Label #{label_id}: " + size_text(length_m, width_m), 3000)

    def _on_ruler_changed(self, is_active: bool, message: str):
        """Show the live ruler distance in the status bar."""
        if is_active:
            self.statusBar.showMessage(message, 0)  # 0 = no timeout
        else:
            self.statusBar.clearMessage()

    def _reveal_label(self, label_id: int):
        """Show a label properly: image loaded, toggled on, view centred.

        The one pathway behind every "zoom to label" - the labeled-images
        panel and the snippet sidebar both land here, so revealing cannot
        behave differently depending on where the click happened. If the
        label's image is not on the canvas yet it is added (lazily - only
        its header is read), which is why a reveal can grow the layer tree.
        """
        image, label = self.project.get_label_by_id(label_id)
        if label is None or image is None:
            return
        layer_id = self.canvas._path_to_layer.get(image.path)
        if layer_id is None:
            if not os.path.exists(image.path):
                self.statusBar.showMessage(
                    f"Image not found: {image.path} - use File > Locate "
                    "Missing Images", 6000)
                return
            layer_id = self._add_layer_for_reveal(image)
            if layer_id is None:
                return
        if self._waterfall_go_to(layer_id):
            # Its image is one of the run's: shown as stored, the label in
            # it as close as on the map - not the whole image framed, nor
            # a second image switched on out of sight.
            self.canvas.prefer_label(label_id)
            self._zoom_to_raw_label(layer_id, label_id)
            return
        self.layer_panel.check_layers([layer_id])
        # With one marker per object, this is the one of its object to
        # draw (2.9.2).
        self.canvas.prefer_label(label_id)
        layer = self.canvas.get_layer(layer_id)
        ground = (image.ground_of(label)
                  if layer is not None and layer.geo else None)
        if ground is not None:
            # The layer named: across the 180 degree meridian the label
            # may be drawn past the map's east edge (hunt M5).
            self.canvas.zoom_to_point(ground[1], ground[0], size_meters=10.0,
                                      layer_id=layer_id)
        else:
            # Pixel-zone images have no meaningful lon/lat (nor has a
            # label nobody gave one, hunt M9); frame the layer.
            self.canvas.zoom_to_layer(layer_id)

    def _zoom_to_raw_label(self, layer_id: str, label_id: int):
        """Centre a label on an image shown as stored (Waterfall) with the
        ground across the view a reveal gives on the map, 10 m - by the
        image's own pixel size; an image without one is framed whole."""
        layer = self.canvas.get_layer(layer_id)
        item = self.canvas._label_items.get(label_id)
        metres = layer.source_metres_per_pixel() if layer is not None else None
        if item is None or not metres:
            self.canvas.zoom_to_layer(layer_id, immediate=True)
            return
        x, y = self.canvas._scene_to_web(item[0].sceneBoundingRect().center())
        half = 5.0 / metres * PIXEL_ZONE_SCALE
        self.canvas.zoom_to_world((x - half, y - half, x + half, y + half),
                                  immediate=True)

    def _zoom_to_layer_requested(self, layer_id: str):
        """Layer panel > Zoom to Layer. In Waterfall an image of the run is
        gone to, as Space would; framed where it lies switched off, the
        view showed an empty rectangle (bug hunt 2026-12-05)."""
        self._waterfall_go_to(layer_id)
        self.canvas.zoom_to_layer(layer_id)

    def _show_label_on_map(self, label_id: int):
        """The Snippet Editor's Show on Map (J; 2026-11-19): Zoom to Label,
        then this window to the front - the editor is a window of its
        own, often over this one, and the reveal is no use unseen. Raised
        when the label is not shown too (a missing image), so the status
        bar's reason is in view."""
        self._reveal_label(label_id)
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _add_layer_for_reveal(self, image) -> str | None:
        """Load a project image onto the canvas so its label can be shown."""
        try:
            with rasterio.open(image.path) as src:
                has_crs = crs_placeable(src.crs)
        except Exception as e:  # noqa: BLE001 - reported, not fatal
            self.statusBar.showMessage(
                f"Could not open {Path(image.path).name}: {e}", 6000)
            return None
        if has_crs:
            layer_id = self.canvas.add_layer(image.path, visible=True)
            if layer_id:
                parent = (self._get_or_create_group_async(image.group)
                          if image.group else None)
                self.layer_panel.add_layer(layer_id, image.path, parent)
                if image.group:
                    self.canvas.set_layer_group(layer_id, image.group)
        else:
            layer_id = self.canvas.add_pixel_layer(
                image.path, group_path=image.group or "")
            if layer_id:
                self.layer_panel.add_nongeo_layer(layer_id, image.path)
        return layer_id

    def _toggle_snippet_panel(self, shown: bool):
        """Show/hide the snippet sidebar (refreshing it on show)."""
        self.snippet_panel.setVisible(shown)
        if shown:
            # The panel's splitter slot starts at width 0, so showing it
            # alone leaves a closed drawer the user would have to find and
            # drag open. Hand it a usable width out of the canvas's share.
            sizes = self._splitter.sizes()
            if len(sizes) == 3 and sizes[2] < 50:
                want = 300
                take = min(want - sizes[2], max(0, sizes[1] - 400))
                if take > 0:
                    sizes[1] -= take
                    sizes[2] += take
                    self._splitter.setSizes(sizes)
            self._refresh_snippet_panel()

    def _shown_image_path(self) -> "str | None":
        """The project path of the image the map is showing (a cycle's
        active image), whose view of an object stands for it in the
        Snippet Editor's one-per-object list; None when there is none."""
        key = self.canvas._active_image_key
        if key is None:
            return None
        for path in self.project.images:
            if self.canvas._image_key(path) == key:
                return path
        return None

    def _label_entries(self) -> list:
        """Every label as a plain dict, for the snippet views."""
        entry = self._label_entry
        return [entry(image, label)
                for image in self.project.images.values()
                for label in image.labels]

    def _label_entry(self, image, label) -> dict:
        """One label as the plain dict the snippet views take."""
        lat, lon = label.lat, label.lon
        if lat is None or lon is None:
            # No ground position of its own (hunt M9): by the
            # image, as the map draws it; None when it has none.
            lat, lon = image.ground_of(label) or (None, None)
        return {
            "label_id": label.id,
            "image_path": image.path,
            "image_name": image.name,
            # The group (folder) the image was loaded from, shown
            # under each snippet in the Snippet Editor.
            "group": image.group or "",
            "pixel_x": label.pixel_x,
            "pixel_y": label.pixel_y,
            "class_name": label.class_name,
            "linked": len(self.project._object_id_index.get(
                label.object_id, ())) > 1,
            "object_id": label.object_id,
            "group_id": label.group_id,
            "description": label.description,
            "lon": lon,
            "lat": lat,
            "orientation_px_rad": label.orientation_px_rad,
            "orientation_deg": label.orientation_deg,
            "orientation_derived": label.orientation_derived,
            "confidence": label.confidence,
            "review": label.review,
            "length_m": label.length_m,
            "width_m": label.width_m,
            # Copies: the Snippet Editor mutates its entries and
            # commits through masks_changed, never by aliasing.
            "masks": [dict(m) for m in label.masks],
            # Full image dimensions when the project knows them -
            # what the Snippet Editor anchors full-image RLEs against
            # without re-reading the file header.
            "image_size": (
                (image.original_width, image.original_height)
                if image.original_width and image.original_height
                else None),
        }

    def _refresh_snippet_panel(self):
        """Feed the sidebar the current labels (no-op while hidden)."""
        if not self.snippet_panel.isVisible():
            return
        self.snippet_panel.set_labels(self._label_entries())

    def _snippet_panel_placed(self, image, label):
        """The sidebar takes the label just placed on the map: its one
        tile, at its place among the others (hunt M14, 2.10.2).

        A label placed or removed with the Snippet Editor closed used to
        leave the sidebar as it was. Feeding it every label again for
        the one (_refresh_snippet_panel) is 137 ms at 20,000 labels, on
        every click that places a label, so it is handed the one. Should
        it not hold exactly the labels there were before, it is fed
        whole after all."""
        panel = self.snippet_panel
        if not panel.isVisible():
            return                          # it is fed when it is shown
        index = total = 0
        for other in self.project.images.values():
            total += len(other.labels)
            if other is image:
                index = total - 1           # the last label of its image
        if panel.label_count() != total - 1:
            self._schedule_refresh("snippets")
            return
        panel.insert_label(index, self._label_entry(image, label))

    def _snippet_panel_removed(self, label_id: int):
        """...and lets go of a label removed there: its tile alone, or -
        for a linked label, whose object's other labels change with it,
        and for a sidebar that is not in step - every label fed again."""
        panel = self.snippet_panel
        if not panel.isVisible():
            return
        if (panel.label_count() != self.project.label_count + 1
                or not panel.remove_label(label_id)):
            self._schedule_refresh("snippets")

    def _schedule_refresh(self, *kinds: str):
        """Ask for project-wide refreshes once the current burst settles.

        ``kinds`` are "labeled", "snippets" and "editors" (the Snippet
        Editor, re-seated). Repeat requests within one gesture collapse
        into a single rebuild on the next event-loop turn.
        """
        self._pending_refreshes.update(kinds)
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def _run_pending_refreshes(self):
        """Do the coalesced refreshes that _schedule_refresh asked for."""
        kinds, self._pending_refreshes = self._pending_refreshes, set()
        if "labeled" in kinds:
            self.layer_panel.refresh_labeled_panel(self.project)
            self._refresh_cleaner()
        if "labeled" in kinds or "review" in kinds:
            self._refresh_review()
        if "editors" in kinds:
            self._reseat_open_editors()         # the sidebar panel too
        elif "snippets" in kinds:
            self._refresh_snippet_panel()

    def _label_row_changed(self, label_id: int):
        """One label's text changed - update its row without a rebuild.

        Falls back to a full refresh when the row cannot be found (its
        image is not in the panel yet, or the structure moved underneath).
        """
        image, label = self.project.get_label_by_id(label_id)
        if (label is not None and image is not None
                and self.layer_panel.update_label_in_panel(label, image)):
            self._refresh_snippet_panel()
            return
        self._schedule_refresh("labeled", "snippets")

    def _editor_follows(self):
        """A label placed, removed, linked or unlinked on the map while
        the Snippet Editor is showing: let it follow, once this gesture
        is over (a box link reports a label at a time).

        Only while it is showing - opening it re-seats it anyway, and a
        closed editor need not be rebuilt on every label placed. An edit
        made in an editor that did not follow a removal went to a label
        that was gone, and was dropped without a word.
        """
        if (self._snippet_editor is not None
                and self._snippet_editor.isVisible()):
            self._schedule_refresh("editors")

    def _reseat_open_editors(self):
        """Re-seat the Snippet Editor on the CURRENT project.

        It is a long-lived window holding its own snapshot of label entries,
        and it commits by bare label id. Left alone across a project switch
        or a Clear All Labels, the next stroke, drawn heading or rating is
        applied to whatever label now carries that id - in a different
        project - or dropped silently. Re-seating it (with an empty list
        when there is nothing to show) keeps it honest about what it is
        editing - while it shows. Closed, it flushed what it held and is
        re-seated when it is opened again, so it need not take every
        label (0.46 s at 20,000) on every map edit and undo made without
        it (audit 2026-10-28 P14, 2.9.15).
        """
        # The presets belong to the project too, so they are re-seated with
        # the labels rather than left showing the old project's.
        self._push_mask_names()
        if (self._snippet_editor is not None
                and self._snippet_editor.isVisible()):
            self._snippet_editor.set_labels(self._label_entries(),
                                            shown_image=self._shown_image_path())
        self._refresh_snippet_panel()
        # The cleaner holds pairs of the project's labels, as the editor
        # holds entries: re-seated with it (2.9.3); the review window's
        # chips are compared with the labels again (2.9.5).
        self._refresh_cleaner()
        self._refresh_review()

    # ------------------------------------------------------------------
    # Display Settings: how each group's imagery is drawn
    # ------------------------------------------------------------------

    def _image_group(self, file_path: str, fallback: str = "") -> str:
        """The project group an image is filed under."""
        image = self.project.images.get(file_path)
        if image is not None:
            return image.group or ""
        if fallback.startswith("Non-Georeferenced/"):
            fallback = fallback[len("Non-Georeferenced/"):]
        return "" if fallback == "Non-Georeferenced" else fallback

    def _display_for_layer(self, file_path: str, canvas_group: str):
        """The canvas's question: which settings draw this layer."""
        return display_settings.resolve(
            self.project.display_settings,
            self._image_group(file_path, canvas_group))

    def _display_for_image(self, file_path: str):
        """A snippet read's question, from a worker thread: plain dict
        lookups on the project, nothing that changes it."""
        return display_settings.resolve(
            self.project.display_settings, self._image_group(file_path))

    def _group_reference(self, group_path: str):
        """One of the group's images, for its band count and histograms:
        a loaded layer's file if there is one, else any the project files
        under the group."""
        def in_group(group):
            return group == group_path or group.startswith(group_path + "/")
        for info in self.canvas.get_layer_infos():
            path = info.get("file_path")
            if path and in_group(self._image_group(path,
                                                   info.get("group_path")
                                                   or "")):
                return path
        for path, image in self.project.images.items():
            if in_group(image.group or ""):
                return path
        return None

    def _open_display_settings(self, group_path: "str | None" = None):
        """View > Display Settings..., or a group's right-click menu."""
        if group_path is None:
            group_path = self.layer_panel.selected_project_group_path()
        if not group_path:
            QMessageBox.information(
                self, "Display Settings",
                "Select a group in the layer panel (or one of its "
                "images) first. Display settings belong to a group.")
            return
        self._close_display_dialog()
        reference = self._group_reference(group_path)
        band_count = 3
        values = None
        palette_bands = []
        legend = []
        if reference is not None:
            try:
                with gdal_config.opened(reference) as src:
                    band_count = src.count
                    palette_bands = [
                        b for b in range(1, src.count + 1)
                        if display_settings.colour_table(src, b) is not None]
                    if palette_bands:
                        legend = display_settings.colour_table_legend(
                            src, palette_bands[0])
                    # What its values look like, for the stretch controls
                    # to say - from the sample the stretch is read off.
                    values = display_settings.sampled_values(src)
            except Exception as exc:  # noqa: BLE001 - still editable
                debug(f"display settings: cannot read {reference}: {exc}")
                reference = None

        def histogram_for(band, stretch=None):
            if reference is None:
                return None
            with gdal_config.opened(reference) as src:
                return display_settings.band_histogram(
                    src, band, cached_band_scaling(src, stretch))

        own = self.project.display_settings.get(group_path)
        dialog = DisplaySettingsDialog(
            group_path, display_settings.resolve(
                self.project.display_settings, group_path),
            band_count, histogram_for, self, values=values,
            palette_bands=palette_bands, legend=legend)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.changed.connect(
            lambda s, g=group_path: self._set_group_display(g, s))
        dialog.accepted.connect(
            lambda d=dialog, g=group_path: self._finish_display_dialog(d, g))
        dialog.rejected.connect(
            lambda g=group_path, o=own: self._restore_group_display(g, o))
        self._display_dialog = dialog
        dialog.show()
        dialog.raise_()

    def _finish_display_dialog(self, dialog, group_path: str):
        dialog.flush()
        self._set_group_display(group_path, dialog.settings())
        self._display_dialog = None

    def _restore_group_display(self, group_path: str, own):
        """Cancel: put back the group's own settings (or none)."""
        dialog = self._display_dialog
        if dialog is not None:
            dialog._emit_timer.stop()
        self._display_dialog = None
        changed = self.project.display_settings.get(group_path) != own
        if own is None:
            self.project.display_settings.pop(group_path, None)
        else:
            self.project.display_settings[group_path] = own
        if changed:
            self._after_display_change()

    def _close_display_dialog(self):
        """The project is being replaced: the window edited the old one."""
        dialog, self._display_dialog = self._display_dialog, None
        if dialog is not None:
            dialog._emit_timer.stop()
            for signal in (dialog.changed, dialog.accepted, dialog.rejected):
                try:
                    signal.disconnect()
                except TypeError:
                    pass
            dialog.close()

    def _set_group_display(self, group_path: str, settings):
        """Give a group these settings (dropping its own entry when they
        are simply what it would inherit), and redraw what shows it."""
        others = {k: v for k, v in self.project.display_settings.items()
                  if k != group_path}
        inherited = display_settings.resolve(others, group_path)
        before = self.project.display_settings.get(group_path)
        after = None if settings == inherited else settings
        if before == after:
            return
        if after is None:
            del self.project.display_settings[group_path]
        else:
            self.project.display_settings[group_path] = after
        self._mark_unsaved()
        self._after_display_change()

    def _after_display_change(self):
        self.canvas.refresh_display()
        if self.snippet_panel.isVisible():
            self.snippet_panel._rebuild()
        if self._snippet_editor is not None \
                and self._snippet_editor.isVisible():
            self._snippet_editor.redraw_snippets()

    def _open_snippet_editor(self):
        """Open (or refresh) the Snippet Editor window."""
        if self._snippet_editor is None:
            editor = self._snippet_editor = SnippetEditor()
            editor.masks_changed.connect(self._on_masks_changed)
            editor.orientation_changed.connect(self._on_orientation_changed)
            editor.confidence_changed.connect(self._on_confidence_changed)
            editor.confidences_changed.connect(
                self._on_confidences_changed)      # One per object (2.10.1)
            editor.review_changed.connect(self._on_review_changed)
            editor.reviews_changed.connect(self._on_reviews_changed)
            editor.remove_requested.connect(self._on_editor_remove_requested)
            editor.class_changed.connect(self._on_label_class_changed)
            editor.classes_changed.connect(self._on_label_classes_changed)
            editor.object_class_requested.connect(
                self._on_object_class_requested)
            editor.unlink_requested.connect(self._on_editor_unlink_requested)
            editor.position_changed.connect(self._on_label_position_changed)
            editor.description_changed.connect(self._set_label_description)
            editor.group_id_changed.connect(self._set_label_group_id)
            editor.size_changed.connect(self._on_size_changed)
            editor.mask_names_changed.connect(self._on_mask_names_changed)
            editor.save_requested.connect(self._save_project)
            editor.undo_requested.connect(self._undo)
            editor.redo_requested.connect(self._redo)
            editor.show_on_map_requested.connect(self._show_label_on_map)
            editor.object_cycle_requested.connect(
                self._object_cycle_from_editor)
            editor.suggest_confidence_requested.connect(
                self._open_confidence_suggest)
        self._snippet_editor.set_mask_names(self._mask_name_presets())
        self._snippet_editor.set_classes(self.project.classes)
        # Suggest ratings... is greyed, saying why, once PyTorch has been
        # looked for and not found (the editor's package may not ask the
        # learner itself: test_snippet_editor_embed).
        known = learning_checked()
        self._snippet_editor.set_suggest_unavailable(
            known[1] if known is not None and known[0] is None else None)
        self._snippet_editor.set_labels(self._label_entries(),
                                        shown_image=self._shown_image_path())
        self._push_save_state()
        self._snippet_editor.show()
        self._snippet_editor.raise_()
        self._snippet_editor.activateWindow()

    def _on_masks_changed(self, label_id, masks):
        """Store a label's full replacement mask list.

        Every stroke commits, so the project (and its autosave snapshot) is
        never behind what the editor shows.
        """
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        with self._recorded("Paint mask", labels=[label_id]):
            new_masks = self._attributed_masks(label.masks, masks)
            if new_masks != label.masks:
                label.masks = new_masks
                self._stamp(label, "masks")
        self.setWindowModified(True)
        self._push_save_state(stored=True, label_id=label_id)
        self._recovery_soon_timer.start()
        n = len(label.masks)
        self.statusBar.showMessage(
            f"Label #{label_id}: {n} mask{'s' if n != 1 else ''} stored",
            3000)

    def _on_orientation_changed(self, label_id, px_rad, deg, derived=False):
        """Store a drawn, propagated or cleared orientation on the label."""
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        # Coalesced: one drawn heading propagates to the linked labels as a
        # report per label, all in the same turn - one step.
        with self._recorded("Set orientation", labels=[label_id],
                            coalesce=True):
            before = (label.orientation_px_rad, label.orientation_deg,
                      label.orientation_derived)
            label.orientation_px_rad = px_rad
            label.orientation_deg = deg
            label.orientation_derived = bool(derived) and px_rad is not None
            if before != (label.orientation_px_rad, label.orientation_deg,
                          label.orientation_derived):
                self._stamp(label, "orientation")
        self._mark_unsaved()
        if px_rad is None:
            self.statusBar.showMessage(
                f"Orientation cleared for label #{label_id}", 3000)
        else:
            heading = f", {deg:.1f}° true" if deg is not None                 else ""
            source = " (from linked label)" if derived else ""
            self.statusBar.showMessage(
                f"Label #{label_id} oriented: {px_rad:+.3f} rad{heading}"
                f"{source}", 4000)

    def _on_label_class_changed(self, label_id: int, class_name: str,
                                whole_object: bool = True):
        """Give a label another class - and, by default, every label linked
        to it, since linked labels are one object seen in different images.

        ``whole_object`` False changes only this label: the Snippet
        Editor's "Also change linked labels" unticked, for the part of an
        object that needs a label of its own. A name that is not a class
        yet becomes one (the editor's picker takes typed names), in the
        same undo step. From the canvas's Change Class menu (always the
        whole object) and the Snippet Editor's Label class picker.
        """
        _, label = self.project.get_label_by_id(label_id)
        class_name = (class_name or "").strip()
        if label is None or not class_name:
            return
        ids = (self._object_ids_of(label_id) if whole_object
               else {label_id})
        self._reclass_labels(ids, class_name, "of the object")

    def _on_label_classes_changed(self, label_ids, class_name: str):
        """Give these labels - and only these - another class: the
        Snippet Editor's Grid view, a selection at a time (2.9.16).
        Linked siblings are left alone; a name that is not a class yet
        becomes one, in the same undo step."""
        self._reclass_labels([int(i) for i in label_ids], class_name,
                             "picked")

    def _reclass_labels(self, ids, class_name: str, which: str):
        """The class change itself: one undo step over ``ids`` (those
        that exist and do not have the class already), the markers,
        panels and editor brought up to date. ``which`` names the
        labels in the status line when there are several."""
        class_name = (class_name or "").strip()
        ids = [i for i in ids if self.project.get_label_by_id(i)[1] is not None]
        if not ids or not class_name:
            return
        new_class = class_name not in self.project.classes
        if new_class and class_name == HARD_NEGATIVE:
            self.statusBar.showMessage(
                f"'{HARD_NEGATIVE}' is reserved for the HDF5 export's "
                "negatives and cannot be a class.", 6000)
            # An editor that showed the name before asking shows the
            # labels' real classes again (review 2026-10-30, 2.9.17).
            self._reseat_open_editors()
            return
        changed = [other for other in ids
                   if self.project.get_label_by_id(other)[1].class_name
                   != class_name]
        if not changed:
            return                           # it already had that class
        with self._recorded("Change class", labels=ids,
                            lists=("classes",) if new_class else ()):
            if new_class:
                self.project.add_class(class_name)
            for other in changed:
                lab = self.project.get_label_by_id(other)[1]
                lab.class_name = class_name
                self._stamp(lab, "class")
        if new_class:
            self._update_class_combo()
        self._mark_unsaved()
        for other in ids:
            self.canvas.remove_label_marker(other)
            image, lab = self.project.get_label_by_id(other)
            if lab is not None:
                self._add_label_marker(image, lab)
        self._update_ring_colors()
        self._update_waterfall_projections()
        self._schedule_refresh("labeled", "snippets")
        self._reseat_open_editors()
        n = len(changed)
        self.statusBar.showMessage(
            (f"New class '{class_name}'. " if new_class else "")
            + f"Class changed to {class_name}"
            + (f" on {n} labels {which}" if n > 1 else ""), 4000)

    def _on_review_changed(self, label_id, status):
        """Store a review the Snippet Editor reports ("" clears it)."""
        _, label = self.project.get_label_by_id(label_id)
        if label is None or valid_review(status) != status:
            return
        with self._recorded("Review label", labels=[label_id]):
            if label.review != status:
                label.review = status
                self._stamp(label, "review")
        self._mark_unsaved()
        self.canvas.set_label_rejected(label_id, status == REVIEW_REJECTED)
        self._label_row_changed(label_id)
        self.statusBar.showMessage(
            f"Label #{label_id} " + {
                REVIEW_ACCEPTED: "accepted",
                REVIEW_REJECTED: "rejected - left out of exports",
                REVIEW_RECHECK: "flagged to look at again",
            }.get(status, "back to not reviewed"), 3000)

    def _on_object_class_requested(self, label_ids, class_name: str):
        """The Snippet Editor's linked row asks for every view of the
        object in hand to take one class ("All as vessel (2)", offered
        while the views' classes differ): one undo step over exactly
        those views (2026-11-02)."""
        self._reclass_labels([int(i) for i in label_ids], class_name,
                             "of the object")

    def _on_editor_unlink_requested(self, label_id: int):
        """The linked row's Unlink this view: the view in hand leaves its
        object, as the map's Unlink does - one undo step, the editor
        following once the gesture is over."""
        label_id = int(label_id)
        if len(self._object_ids_of(label_id)) < 2:
            return
        self._on_label_unlinked(label_id)

    def _on_editor_remove_requested(self, label_id: int):
        """The Snippet Editor's Review section asks for the label in
        hand to be taken out of the project (Delete, or its button):
        Remove Label as the map does it, one undo step; the editor
        follows and lands on the next snippet."""
        image, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        self._on_label_removed(label_id, image.path)
        self.statusBar.showMessage(
            f"Removed label #{label_id} - Ctrl+Z puts it back", 4000)

    def _on_reviews_changed(self, label_ids, status):
        """Store one review on many labels - the Snippet Editor's review
        grid accepting a page - as ONE undo step."""
        if valid_review(status) != status:
            return
        labels = [label for label in
                  (self.project.get_label_by_id(i)[1] for i in label_ids)
                  if label is not None]
        if not labels:
            return
        with self._recorded("Review labels",
                            labels=[label.id for label in labels]):
            for label in labels:
                if label.review != status:
                    label.review = status
                    self._stamp(label, "review")
        self._mark_unsaved()
        for label in labels:
            self.canvas.set_label_rejected(label.id,
                                           status == REVIEW_REJECTED)
        # The sidebar once, as one label's review asks of it - and not
        # the Labeled Images panel: no row of it shows a review, nor do
        # the cleaner and Model Review that are refreshed with it read
        # one. Since a mark on an object's row comes this way (2.10.1),
        # rebuilding it was 0.6 s of every key at 20,000 labels, and
        # took the panel's selection and folds (hunt P1, 2.10.2).
        self._schedule_refresh("snippets")
        n = len(labels)
        self.statusBar.showMessage(
            f"{n} label{'s' if n != 1 else ''} " + {
                REVIEW_ACCEPTED: "accepted",
                REVIEW_REJECTED: "rejected - left out of exports",
                REVIEW_RECHECK: "flagged to look at again",
            }.get(status, "back to not reviewed"), 3000)

    def _on_confidences_changed(self, label_ids, value):
        """Store one rating on many labels - every view of an object, in
        the Snippet Editor's One per object list (2.10.1, audit
        2026-11-05 M2) - as ONE undo step; 0 clears them."""
        if value != CONFIDENCE_UNSET and valid_confidence(value) != value:
            return
        labels = [label for label in
                  (self.project.get_label_by_id(i)[1] for i in label_ids)
                  if label is not None]
        if not labels:
            return
        with self._recorded("Rate confidence",
                            labels=[label.id for label in labels]):
            for label in labels:
                # By hand now, whatever it was (2.11.0): learned from.
                label.attribution.pop(SUGGESTED_KEY, None)
                if label.confidence != value:
                    label.confidence = value
                    self._stamp(label, "confidence")
        self._mark_unsaved()
        # Nothing to refresh, as for one label's rating: neither the
        # Labeled Images panel nor the sidebar shows one (hunt P1,
        # 2.10.2; see _on_reviews_changed).
        n = len(labels)
        counted = f"{n} label{'' if n == 1 else 's'}"
        self.statusBar.showMessage(
            f"Confidence cleared for {counted}" if not value
            else f"{counted} rated {value} of 5", 3000)

    def _on_confidence_changed(self, label_id, value):
        """Store a rating (1-5) the Snippet Editor reports; 0 clears it."""
        _, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        if value != CONFIDENCE_UNSET and valid_confidence(value) != value:
            return          # not a rating; leave what is stored alone
        with self._recorded("Rate confidence", labels=[label_id]):
            # By hand now, whatever it was (2.11.0): learned from.
            label.attribution.pop(SUGGESTED_KEY, None)
            if label.confidence != value:
                label.confidence = value
                self._stamp(label, "confidence")
        self._mark_unsaved()
        self.statusBar.showMessage(
            f"Confidence cleared for label #{label_id}" if not value
            else f"Label #{label_id} rated {value} of 5", 3000)

    def _go_to_coordinates(self):
        """Move the view to a latitude/longitude the user types in."""
        dialog = GoToLocationDialog(self, defaults=self._goto_defaults)
        if not dialog.exec_():
            return
        coords = dialog.coordinates()
        if coords is None:
            return
        lat, lon = coords
        width_m = dialog.view_width_m()
        self._goto_defaults = {"text": dialog.entered_text(), "width": width_m}

        # zoom_to_point takes ground metres and handles the Web Mercator
        # stretch itself.
        self.canvas.zoom_to_point(lon, lat, size_meters=width_m)
        self.canvas.mark_location(lon, lat)
        # Focus the map so Escape reaches it without needing a click first.
        self.canvas.setFocus()
        self.statusBar.showMessage(
            f"Moved to {format_lat_lon(lat, lon)} - press Escape to clear the "
            "marker", 8000)

    # ------------------------------------------------------------------
    # Waypoints: named geographic bookmarks kept with the project
    # ------------------------------------------------------------------

    def _refresh_waypoints(self):
        """Redraw every waypoint marker and rebuild the panel list."""
        self.canvas.clear_waypoint_markers()
        for wp in self.project.waypoints:
            self.canvas.add_waypoint_marker(wp.id, wp.name, wp.lon, wp.lat)
        self.canvas.set_waypoints_visible(self.layer_panel.waypoints_shown())
        self.layer_panel.refresh_waypoints(
            self.project.waypoints, format_lat_lon)

    def _add_waypoint_at(self, lon: float, lat: float, name: str = ""):
        """Add a waypoint at a WGS84 position (from the map right-click)."""
        with self._recorded("Add waypoint", lists=("waypoints", "_next_waypoint_id")):
            wp = self.project.add_waypoint(lat, lon, name=name)
        self._mark_unsaved()
        self.canvas.add_waypoint_marker(wp.id, wp.name, wp.lon, wp.lat)
        self.layer_panel.refresh_waypoints(
            self.project.waypoints, format_lat_lon)
        debug(f"waypoint added: #{wp.id} '{wp.name}' at "
              f"({wp.lat:.6f}, {wp.lon:.6f})")
        self.statusBar.showMessage(
            f"Added waypoint '{wp.name}' at {format_lat_lon(wp.lat, wp.lon)}",
            5000)

    def _add_waypoint_by_coordinates(self):
        """Add a waypoint from a typed latitude/longitude."""
        dialog = WaypointDialog(self)
        if not dialog.exec_():
            return
        coords = dialog.coordinates()
        if coords is None:
            return
        lat, lon = coords
        self._add_waypoint_at(lon, lat, name=dialog.waypoint_name())

    def _goto_waypoint(self, waypoint_id: int):
        """Fly the view to a waypoint."""
        wp = self.project.get_waypoint(waypoint_id)
        if wp is None:
            return
        width_m = float(self._goto_defaults.get("width", 200))
        self.canvas.zoom_to_point(wp.lon, wp.lat, size_meters=width_m)
        self.canvas.setFocus()
        self.statusBar.showMessage(
            f"Moved to waypoint '{wp.name}' - "
            f"{format_lat_lon(wp.lat, wp.lon)}", 5000)

    def _rename_waypoint(self, waypoint_id: int):
        """Prompt for a new name for a waypoint."""
        wp = self.project.get_waypoint(waypoint_id)
        if wp is None:
            return
        name, accepted = QInputDialog.getText(
            self, "Rename Waypoint", "Name:", text=wp.name)
        if not accepted or not name.strip():
            return
        with self._recorded("Rename waypoint", lists=("waypoints", "_next_waypoint_id")):
            self.project.rename_waypoint(waypoint_id, name)
        self._mark_unsaved()
        self.canvas.add_waypoint_marker(wp.id, wp.name, wp.lon, wp.lat)
        self.layer_panel.refresh_waypoints(
            self.project.waypoints, format_lat_lon)
        self.statusBar.showMessage(f"Renamed waypoint to '{wp.name}'", 3000)

    def _remove_waypoint(self, waypoint_id: int):
        """Remove a waypoint from the project and the map."""
        wp = self.project.get_waypoint(waypoint_id)
        if wp is None:
            return
        name = wp.name
        with self._recorded("Remove waypoint", lists=("waypoints", "_next_waypoint_id")):
            self.project.remove_waypoint(waypoint_id)
        self._mark_unsaved()
        self.canvas.remove_waypoint_marker(waypoint_id)
        self.layer_panel.refresh_waypoints(
            self.project.waypoints, format_lat_lon)
        debug(f"waypoint removed: #{waypoint_id} '{name}'")
        self.statusBar.showMessage(f"Removed waypoint '{name}'", 3000)

    def _export_waypoints(self):
        """Write every waypoint to a GPX file (Export > Waypoints).

        GPX 1.1, because it is what everything else reads - GPS units,
        Google Earth, QGIS, GDAL - and File > Import Waypoints reads it
        back on another machine.
        """
        if not self.project.waypoints:
            QMessageBox.information(self, "Export Waypoints",
                                    "No waypoints to export.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Waypoints", recent.last_dir(recent.EXPORT),
            "GPX Files (*.gpx)")
        if not file_path:
            return
        recent.remember_dir(recent.EXPORT, file_path)
        if not file_path.lower().endswith(waypoint_io.EXTENSION):
            file_path += waypoint_io.EXTENSION
        try:
            count = waypoint_io.write_gpx(
                file_path, self.project.waypoints,
                creator=f"GeoLabeller {app_version()}")
        except OSError as e:
            QMessageBox.critical(self, "Export Waypoints",
                                 f"Could not write {file_path}:\n{e}")
            return
        debug(f"waypoints exported: {count} to {file_path}")
        self.statusBar.showMessage(
            f"Exported {count} waypoint(s) to {file_path}", 5000)

    def _export_kml(self):
        """Write every label with ground to a KML file (Export > Labels
        (KML)..., 2.8.15): what Google Earth, QGIS, ArcGIS and GDAL read.
        A label without ground, or rejected in review, is left out and
        counted on the status line."""
        if self.project.label_count == 0:
            QMessageBox.information(self, "Export Labels",
                                    "No labels to export.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Labels (KML)", recent.last_dir(recent.EXPORT),
            "KML Files (*.kml)")
        if not file_path:
            return
        recent.remember_dir(recent.EXPORT, file_path)
        if not file_path.lower().endswith(kml_export.EXTENSION):
            file_path += kml_export.EXTENSION
        colours = {name: self._get_class_color(name).name()
                   for name in self.project.classes}
        name = self._project_path.stem if self._project_path else None
        try:
            report = kml_export.write_kml(file_path, self.project, colours,
                                          name=name)
        except OSError as e:
            QMessageBox.critical(self, "Export Labels",
                                 f"Could not write {file_path}:\n{e}")
            return
        debug(f"labels exported as KML: {report.summary()} to {file_path}")
        self.statusBar.showMessage(
            f"Exported {report.summary()} to {file_path}", 8000)

    def _import_waypoints(self):
        """Add the waypoints in a GPX file or another project (File menu).

        Only what is new is added: a waypoint already in the project at
        that place, under that name (or unnamed in the file), is left as
        it is - so importing a file twice adds nothing the second time.
        The confirmation says how many will be added, how many are
        already here and how many entries could not be read.
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Waypoints", recent.last_dir(recent.PROJECT),
            "Waypoint files (*.gpx *.geolabel *.json);;GPX files (*.gpx);;"
            "GeoLabeller projects (*.geolabel *.json);;All files (*)")
        if not file_path:
            return
        recent.remember_dir(recent.PROJECT, file_path)
        try:
            read = waypoint_io.read_waypoints(file_path)
        except waypoint_io.WaypointFileError as e:
            QMessageBox.critical(self, "Import Waypoints", str(e))
            return
        new, already = waypoint_io.plan_import(self.project, read.found)
        name = os.path.basename(file_path)
        notes = []
        if already:
            notes.append(f"{already} already in this project")
        if read.skipped:
            notes.append(f"{read.skipped} "
                         f"{'entry' if read.skipped == 1 else 'entries'} "
                         "without a usable position")
        if not new:
            what = (f"{name} holds no waypoints." if not read.found
                    and not read.skipped
                    else f"Nothing new in {name}: " + ", ".join(notes) + ".")
            QMessageBox.information(self, "Import Waypoints", what)
            return
        message = f"Add {len(new)} waypoint(s) from {name}?"
        if notes:
            message += "\n\nLeft out: " + ", ".join(notes) + "."
        reply = QMessageBox.question(self, "Import Waypoints", message,
                                     QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        with self._recorded("Import waypoints", lists=("waypoints", "_next_waypoint_id")):
            added = waypoint_io.apply_import(self.project, new)
        self._mark_unsaved()
        self._refresh_waypoints()
        debug(f"waypoints imported: {len(added)} from {file_path} "
              f"({already} already here, {read.skipped} skipped)")
        self.statusBar.showMessage(
            f"Imported {len(added)} waypoint(s) from {name}", 5000)

    def _clear_coordinate_marker(self):
        """Remove the go-to crosshair from the map."""
        self.canvas.clear_location_marker()
        self.canvas.setFocus()
        self.statusBar.showMessage("Cleared the coordinate marker", 3000)

    # Linked-group halo colours. Distinct linked groups - even within one
    # class - get different ring colours so they read apart at a glance; the
    # colour is a stable hash of the object_id, so it never shuffles when
    # groups are added or the project is reloaded. Hues chosen to stay
    # distinguishable from the chain-highlight yellow and measured cyan.
    _RING_PALETTE = [
        QColor(230, 25, 75),    # crimson
        QColor(60, 180, 75),    # green
        QColor(0, 130, 200),    # blue
        QColor(245, 130, 48),   # orange
        QColor(145, 30, 180),   # purple
        QColor(240, 50, 230),   # magenta
        QColor(170, 110, 40),   # brown
        QColor(128, 128, 0),    # olive
        QColor(0, 128, 128),    # teal
        QColor(230, 190, 60),   # gold
        QColor(250, 140, 160),  # pink
        QColor(140, 220, 130),  # mint
    ]

    def _ring_color_for_object(self, object_id: str) -> QColor:
        # sha256, NOT md5: on a FIPS-enabled OS hashlib.md5() raises
        # ValueError, and this line then crashed the app the moment a
        # linked label needed its halo. Any FIPS-approved hash does - the
        # digest only picks a palette slot - it just must never be md5/sha1.
        digest = hashlib.sha256(object_id.encode("utf-8")).digest()
        return self._RING_PALETTE[digest[0] % len(self._RING_PALETTE)]

    def _label_ring_color(self, label) -> "QColor | None":
        """The label's linked-group halo colour, or None when unlinked."""
        group = self.project._object_id_index.get(label.object_id, ())
        if len(group) < 2:
            return None
        return self._ring_color_for_object(label.object_id)

    def _update_ring_colors(self):
        """Bring every marker's linked-group halo up to date.

        Called whenever links change (link, chain/box link, unlink, label
        removal), so the halo is always current - no "show linked" step.
        """
        for _image, label in self.project.get_all_labels():
            self.canvas.set_label_ring(
                label.id, self._label_ring_color(label))
            # ...and its object, for one marker per object (2.9.2).
            self.canvas.set_label_object(label.id, label.object_id)

    @staticmethod
    def _class_colours_shifted(step) -> bool:
        """Did the step move an existing class to another place in the
        class list? Marker colours index that list, so then every marker
        is redrawn. A class appended, or renamed in place, moves none,
        and the step's own labels are redrawn anyway: "classes" in the
        step's lists used to rebuild all 20,000 markers and the labelled
        panel for a one-label class change that typed a new name - 3.3 s
        to undo (audit 2026-11-05 P2)."""
        before = step.lists_before.get("classes")
        after = step.lists_after.get("classes")
        if before is None or after is None:
            return before is not None or after is not None
        common = set(before) & set(after)
        return any(before.index(name) != after.index(name)
                   for name in common)

    def _refresh_label_markers(self):
        """Refresh all label markers on the canvas."""
        self.canvas.clear_label_markers()
        for image, label in self.project.get_all_labels():
            self._add_label_marker(image, label)

        # Refresh labeled images panel
        self.layer_panel.refresh_labeled_panel(self.project)
        self._refresh_snippet_panel()
        self._refresh_cleaner()
        self._refresh_review()

    def _add_label_marker(self, image, label):
        """Draw one label with everything its marker shows."""
        color = self._get_class_color(label.class_name)
        # Where it is on the ground: for a label that came without a
        # position of its own, where its pixel is (hunt M9, 2.10.2). A
        # plain picture's marker is placed by pixel and these go unused.
        lat, lon = image.ground_of(label) or (0.0, 0.0)
        self.canvas.add_label_marker(
            label.id, lon, lat,
            image.name, image.group, image.path,
            label.class_name, color,
            pixel_x=label.pixel_x, pixel_y=label.pixel_y,
            ring_color=self._label_ring_color(label),
            object_id=label.object_id,
        )
        # Check if label is linked to others
        linked_labels = self.project.get_linked_labels(label.id)
        self.canvas.set_label_linked(label.id, len(linked_labels) > 1)

        # Restore measurement adornment for labels loaded with dimensions
        if label.length_m is not None or label.width_m is not None:
            self.canvas.set_label_measured(
                label.id, True, label.length_m, label.width_m)

        # ...and the description tooltip, which is otherwise lost every
        # time the markers are rebuilt (project load, mode change).
        if label.description:
            self.canvas.set_label_description(label.id, label.description)
        if label.group_id:
            self.canvas.set_label_group_id(label.id, label.group_id)
        if label.review == REVIEW_REJECTED:
            self.canvas.set_label_rejected(label.id, True)
        made = label.attribution.get("created")
        if made:
            self.canvas.set_label_made_by(label.id,
                                          f"Labelled by {made['by']}")

    # ------------------------------------------------------------------
    # Who did what (app/identity.py)
    # ------------------------------------------------------------------

    def _stamp(self, label, what: str):
        """Record that the current user just set ``what`` on ``label``.
        Called inside the edit's undo step, so undo takes it back too."""
        if label is None:
            return
        stamp = identity.stamp()
        if stamp is not None:
            label.attribution[what] = stamp

    @staticmethod
    def _attributed_masks(old: list, new: list) -> list:
        """``new`` masks, each carrying who drew it: a mask unchanged since
        last time keeps its author; a new or repainted one is the current
        user's."""
        before = {m.get("name"): m for m in old or ()}
        stamp = identity.stamp()
        result = []
        for mask in new or ():
            mask = {k: v for k, v in dict(mask).items()
                    if k not in ("by", "at")}
            previous = before.get(mask.get("name"))
            if previous is not None and {
                    k: v for k, v in previous.items()
                    if k not in ("by", "at")} == mask:
                for key in ("by", "at"):
                    if key in previous:
                        mask[key] = previous[key]
            elif stamp is not None:
                mask.update(stamp)
            result.append(mask)
        return result

    def _show_user(self):
        user = identity.current_user()
        self.user_label.setText(f"User: {user}" if user
                                else "User: not set")

    def _switch_user(self):
        """File > Switch User..., and the first-start question."""
        name, accepted = QInputDialog.getText(
            self, "User Name",
            "Your user name - your labels, masks, ratings and reviews "
            "will record it.\nNo password: this is a name, not a login.",
            text=identity.current_user())
        if accepted and identity.clean(name):
            identity.set_user(name)
            self._show_user()
            self.statusBar.showMessage(
                f"Working as {identity.current_user()}", 4000)

    # ------------------------------------------------------------------
    # Undo and redo
    # ------------------------------------------------------------------

    # Past this many labels a step redraws every marker rather than each.
    _HISTORY_REDRAW_ALL = 300

    @contextmanager
    def _recorded(self, name: str, labels=(), images=(), lists=(),
                  all_labels: bool = False, coalesce: bool = False):
        """Record the edit made inside the block as one undoable step
        (app/history.py). ``coalesce`` joins it to a step of the same name
        made earlier in this turn of the event loop."""
        token = self._history_token() if coalesce else None
        with self._history.edit(self.project, name, labels=labels,
                                images=images, lists=lists,
                                all_labels=all_labels, coalesce=token):
            yield
        self._recovery_dirty = True

    def _history_token(self):
        if not self._history_turn_open:
            self._history_turn += 1
            self._history_turn_open = True
            QTimer.singleShot(0, self._close_history_turn)
        return self._history_turn

    def _close_history_turn(self):
        self._history_turn_open = False

    def _object_ids_of(self, *label_ids) -> set:
        """These labels and every label linked to them: what a link,
        unlink or group-ID edit can change."""
        ids = set(label_ids)
        for label_id in label_ids:
            ids.update(lab.id for _img, lab
                       in self.project.get_linked_labels(label_id))
        return ids

    def _update_undo_actions(self):
        if not hasattr(self, "undo_action"):
            return
        undo, redo = self._history.undo_name(), self._history.redo_name()
        self.undo_action.setEnabled(bool(undo))
        self.undo_action.setText(f"&Undo {undo}" if undo else "&Undo")
        self.redo_action.setEnabled(bool(redo))
        self.redo_action.setText(f"&Redo {redo}" if redo else "&Redo")

    def _undo(self):
        """Edit > Undo (Ctrl+Z), also from the Snippet Editor."""
        step = self._history.undo(self.project)
        if step is None:
            self.statusBar.showMessage("Nothing to undo", 2000)
            return
        self._after_history(step, "Undid")

    def _redo(self):
        """Edit > Redo (Ctrl+Y or Ctrl+Shift+Z)."""
        step = self._history.redo(self.project)
        if step is None:
            self.statusBar.showMessage("Nothing to redo", 2000)
            return
        self._after_history(step, "Redid")

    def _after_history(self, step, verb: str):
        """The project changed under an undo or redo: show it.

        Only the markers of the labels the step touched are redrawn, unless
        it touched many (Clear All Labels, an import) or the classes, whose
        colours every marker takes from.
        """
        ids = step.label_ids()
        lists = set(step.lists_before) | set(step.lists_after)
        if (len(ids) > self._HISTORY_REDRAW_ALL
                or self._class_colours_shifted(step)):
            self._refresh_label_markers()
        else:
            for label_id in ids:
                self.canvas.remove_label_marker(label_id)
                image, label = self.project.get_label_by_id(label_id)
                if label is not None:
                    self._add_label_marker(image, label)
            self._update_ring_colors()
            self._schedule_refresh("labeled", "snippets")
        self._update_waterfall_projections()
        if step.images_before or step.images_after:
            self._refresh_hard_negative_panel()
        if "classes" in lists:
            self._rename_verdicts_after(step, verb)
            self._update_class_combo()
        if "descriptions" in lists:
            self._update_description_combo()
        if "waypoints" in lists:
            self._refresh_waypoints()
        self._reseat_open_editors()
        # The labels changed under the review window: a chip's label
        # gone (an import undone) or back, and what is labelled already
        # (2.9.5: hidden, it was refreshed on every undo and never when
        # shown again).
        self._refresh_review()
        # A suggested rating stands only while its label is as it was.
        if self._confidence_suggest is not None:
            self._confidence_suggest.sync()
        # A removal undone brings its pairs back only on the next Find;
        # what it shows must at least exist.
        self._refresh_cleaner()
        # The project's digest (0.35 s at 20,000 labels) only where it
        # can say "unchanged": back at the step the project was saved
        # at. Anywhere else a step the save does not hold was undone or
        # redone, which is a change (audit 2026-10-28 P4, 2.9.15).
        at_save = (self._saved_position is not None
                   and self._history.position() == self._saved_position)
        self.setWindowModified(self._has_unsaved_changes() if at_save
                               else True)
        self._push_save_state()
        self._recovery_dirty = True
        self._recovery_soon_timer.start()
        if len(ids) == 1:
            self._bring_into_view(next(iter(ids)))
        debug(f"history: {verb.lower()} '{step.name}' "
              f"({len(ids)} label(s))")
        self.statusBar.showMessage(f"{verb}: {step.name}", 4000)

    def _rename_verdicts_after(self, step, verb: str):
        """A rename undone or redone (2.9.3): the Model Review window's
        verdicts in hand follow the name, before set_classes would take
        them back as a class the project lost. A rename is the one step
        that changes a single name of the class list in place."""
        if self._model_review is None:
            return
        before = step.lists_after if verb == "Undid" else step.lists_before
        was = before.get("classes")
        now = self.project.classes
        if was is None or len(was) != len(now):
            return
        changed = [(a, b) for a, b in zip(was, now) if a != b]
        if len(changed) == 1:
            self._model_review.rename_verdicts(*changed[0])

    def _bring_into_view(self, label_id: int):
        """Centre an undone or redone label if it is off screen, so the
        user sees what came back or went."""
        item = self.canvas._label_items.get(label_id)
        if item is None:
            return
        if self.canvas._mode == CanvasMode.WATERFALL:
            # One image of the run at a time, each in a place of its own:
            # centred on a label of another, the view showed an empty
            # rectangle (bug hunt 2026-12-05). The run goes to its image;
            # a label off the run is left where it is.
            layer_id = self._layer_of_label(label_id)
            if layer_id is None or not self._waterfall_go_to(layer_id):
                return
        ellipse = item[0]
        point = self.canvas.mapFromScene(ellipse.sceneBoundingRect().center())
        if not self.canvas.viewport().rect().contains(point):
            # Not centerOn: the scene rect would clamp it short of a
            # label further off than its window reaches.
            self.canvas.centre_view_on(
                ellipse.sceneBoundingRect().center())

    def _edit_classes(self):
        """Open the class editor dialog."""
        dialog = ClassEditorDialog(self.project.classes, self)
        if dialog.exec_():
            new_classes = dialog.get_classes()

            # Find removed classes
            removed = set(self.project.classes) - set(new_classes)
            if removed:
                # Warn about label deletion
                # get_all_labels(), not project.labels - LabelProject has
                # no such attribute, and reaching for it raised
                # AttributeError before the confirmation dialog, so no
                # class could ever be removed.
                count = sum(1 for _image, label in self.project.get_all_labels()
                            if label.class_name in removed)
                if count > 0:
                    reply = QMessageBox.question(
                        self,
                        "Remove Classes",
                        f"Removing classes will delete {count} labels. Continue?",
                        QMessageBox.Yes | QMessageBox.No)
                    if reply == QMessageBox.No:
                        return

            # Delete each removed class and its labels FIRST: remove_class
            # is a no-op once the name is gone from project.classes, so
            # assigning the new list before calling it left every label of
            # a "removed" class behind, pointing at a class that no longer
            # exists (and silently dropped from exports). Masked until now
            # by the AttributeError above, which fired first.
            with self._recorded("Edit classes", all_labels=True,
                                lists=("classes",)):
                self._mark_unsaved()
                for class_name in removed:
                    self.project.remove_class(class_name)

                # Then adopt the new list, which also carries additions and any
                # reordering the user made.
                self.project.classes = new_classes

            self._update_class_combo()
            self._refresh_label_markers()

    def _rename_class(self):
        """Labels > Rename Class...: every label of the class, and Model
        Review's memory, takes the new name, in one undo step. A name the
        project has already merges the two classes, after a question."""
        if not self.project.classes:
            QMessageBox.information(
                self, "Rename Class",
                "The project has no classes yet; Labels > Edit Classes... "
                "adds them.")
            return
        dialog = RenameClassDialog(self.project.classes, self,
                                   current=self.class_combo.currentText())
        if not dialog.exec_():
            return
        old, new = dialog.chosen()
        if old not in self.project.classes or not new or new == old:
            return
        ids = [label.id for _image, label in self.project.get_all_labels()
               if label.class_name == old]
        if new in self.project.classes:
            n = len(ids)
            m = sum(1 for _image, label in self.project.get_all_labels()
                    if label.class_name == new)
            text = (f"'{new}' is a class already. The {n} {old} "
                    f"label{'' if n == 1 else 's'} will become {new}, "
                    f"beside the {m} it has, and the project will have one "
                    f"class, {new}. Merge them?")
            if not self._confirm_class_merge(text):
                return
        was_current = self.class_combo.currentText() == old
        if self._model_review is not None:
            # Its verdicts not yet imported say the old name; set_classes
            # below would take them back as a class the project lost.
            self._model_review.rename_verdicts(old, new)
        with self._recorded("Rename class", labels=ids,
                            lists=("classes", "model_review")):
            self._mark_unsaved()
            count = self.project.rename_class(old, new)
        if self._own_class == old:
            # The user's class, whatever a cycle's stop shows meanwhile -
            # left under its old name, the box had nothing to come back to.
            self._own_class = new
        self._update_class_combo()
        if was_current:
            if self._class_switched:
                # A stop's class, renamed: still the stop's, no choice of
                # the user's (it became their own class).
                self._set_class_by_cycle(new)
            else:
                self.class_combo.setCurrentText(new)
        self._refresh_label_markers()
        self._reseat_open_editors()
        if self._model_review is not None:
            self._model_review.refresh_earlier()
        self.statusBar.showMessage(
            f"Renamed {old} to {new}: {count} label"
            f"{'' if count == 1 else 's'}", 5000)

    def _confirm_class_merge(self, text: str) -> bool:
        return QMessageBox.question(
            self, "Merge Classes", text,
            QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes

    def _describe_layer_removal(self, entries: list, group_paths: list = (),
                                nongeo=None) -> "str | None":
        """Confirmation text for removing these layers, or None for no prompt.

        ``entries`` is the panel's [(layer_id, file_path), ...] and
        ``group_paths`` the project groups the gesture covers. Removal is
        a PROJECT deletion, so the prompt must say what really goes: how
        many images and how many labels - counting the images those
        groups hold that the tree never showed. A single image with no
        labels is the one case removed without asking - nothing of
        consequence dies.
        """
        images = self._images_to_remove(entries, group_paths, nongeo)
        n_labels = sum(len(image.labels) for image in images)
        n_images = max(len(images), len(entries))
        if n_images <= 1 and n_labels == 0:
            return None
        message = (f"Remove {n_images} image(s) from the project?"
                   if n_images > 1
                   else "Remove this image from the project?")
        if n_labels:
            message += (f"\n\n{n_labels} label(s) on "
                        f"{'them' if n_images > 1 else 'it'} "
                        "will be deleted.")
        else:
            message += "\n\nNo labels will be deleted."
        return message

    def _project_image_for(self, file_path: str):
        """The project's entry for a path the tree knew an image by.

        Normally a straight lookup. But the project may spell the same file
        differently - another machine's project, another drive-letter case
        - and a lookup that misses used to skip the image silently, leaving
        it and its labels in the project after "Remove".
        """
        image = self.project.images.get(file_path)
        if image is not None:
            return image
        wanted = os.path.normcase(canonical_path(file_path))
        # A row of a group just removed misses here by design: its image
        # is gone. Scanning 12,500 keys for each of 500 such rows cost
        # 3.4 s per group removal (audit 2026-11-05 P3).
        if wanted in self._removed_by_group:
            return None
        for key, image in self.project.images.items():
            if os.path.normcase(key) == wanted:
                return image
        return None

    def _images_to_remove(self, entries: list, group_paths=(),
                          nongeo=None) -> list:
        """Every project image a removal gesture covers, once each: the
        tree's rows, and what the removed groups hold that has no row
        anywhere in the tree - a shared project's images whose files are
        not on this machine (2.1.1).

        Not an image filed under such a group that has a row elsewhere.
        A plain picture sits under Non-Georeferenced in the tree and
        under its import path in the project, so removing the
        georeferenced group beside it took it out of the project and
        left its row and its layer (hunt M15, 2.10.2). The gesture's own
        rows are ``entries``: while the tree still holds them (the
        question, asked first) they are counted there.

        ``nongeo`` (the panel's, one per group path) says which groups
        are under Non-Georeferenced: such a group reaches row-less plain
        pictures only, not an image the project records georeferencing
        for. It has the project path of the georeferenced group beside
        it, and removing it deleted that group's missing image (retest
        panels R1, 2.10.3). A georeferenced group reaches every row-less
        image as before: a record without georeferencing may be a
        georeferenced image's from before affines were recorded.
        """
        images, seen = [], set()
        for _layer_id, file_path in entries:
            image = self._project_image_for(file_path)
            if image is not None and id(image) not in seen:
                seen.add(id(image))
                images.append(image)
        sides = [False] * len(group_paths) if nongeo is None else nongeo
        for group_path, side in zip(group_paths, sides):
            for image in self._images_in_group(group_path):
                if side and not _recorded_plain(image):
                    continue
                if id(image) not in seen and not \
                        self.layer_panel.has_layer_for(image.path):
                    seen.add(id(image))
                    images.append(image)
        return images

    def _remove_images_from_project(self, images: list) -> tuple:
        """Delete these images and their labels; (images, labels) counts."""
        # Removing imagery is not undoable: the history forgets these
        # images and keeps what its steps did to the rest of the project
        # (dropping those steps whole left older ones to write stale
        # copies back - hunt H3, 2.10.2).
        self._history.forget_images([image.path for image in images])
        removed_labels = 0
        for image in images:
            for label in image.labels:
                self.canvas.remove_label_marker(label.id)
            removed_labels += len(image.labels)
            self.project.remove_image(image.path)
        return len(images), removed_labels

    def _on_groups_removed(self, group_paths: list, nongeo=None):
        """Groups went from the tree: delete what the project files under
        them that the tree never showed.

        A shared project opened where some of a group's images are not on
        this machine gives those images no layer and no row (they wait for
        Locate Missing Images), so the tree's own removal never reached
        them - and their labels stayed in every save and export after the
        group was "removed". The rows the tree did have follow in
        _on_layers_removed, which also refreshes. They are out of the
        tree by now (the panel takes them out before it reports), so
        what still has a row is shown elsewhere and stays (hunt M15).
        """
        images = self._images_to_remove([], group_paths, nongeo)
        if images:
            self._removed_by_group = {
                os.path.normcase(canonical_path(image.path))
                for image in images}
            removed_images, removed_labels = \
                self._remove_images_from_project(images)
            self._mark_unsaved()
        # A group's Display Settings go with it - once no image is left
        # under it. One the tree shows elsewhere stays in the project
        # (hunt M15, 2.10.2), and goes on being drawn as it was.
        dropped = [key for key in self.project.display_settings
                   if any(key == g or key.startswith(g + "/")
                          for g in group_paths)
                   and not self._images_in_group(key)]
        for key in dropped:
            del self.project.display_settings[key]
        if dropped:
            self._mark_unsaved()
        if images:
            self._after_project_removal(removed_images, removed_labels)

    def _on_layers_removed(self, entries: list):
        """Complete a panel removal: delete the images from the project.

        The per-layer signal already dropped the canvas layers; this batch
        removes the ImageData entries (labels included, markers cleared)
        and refreshes every surface that listed them. Before this existed,
        "Remove" was view-only - the images and labels survived in the
        project and all came back on the next open.
        """
        images = self._images_to_remove(entries)
        self._removed_by_group = set()       # the gesture is complete
        removed_images, removed_labels = \
            self._remove_images_from_project(images)
        if not removed_images:
            return
        self._mark_unsaved()
        self._after_project_removal(removed_images, removed_labels)

    def _after_project_removal(self, removed_images: int,
                               removed_labels: int):
        """Refresh every surface that listed the images just deleted."""
        if removed_labels:
            # Removing an image can leave the OTHER half of a linked pair
            # alone in its object group: without this the survivor keeps
            # the halo that says it is linked, while the panel correctly
            # shows it is not. An image without labels was in none of
            # these - the labelled panel's rebuild alone was 1 s at
            # 20,000 labels (audit 2026-11-05 P3).
            self._update_ring_colors()
            self.layer_panel.refresh_labeled_panel(self.project)
            # The Snippet Editor too, not only the sidebar: it holds its
            # own copy of the labels and went on listing the ones just
            # deleted.
            self._reseat_open_editors()
        self._refresh_hard_negative_panel()
        self._update_waterfall_projections()
        self.statusBar.showMessage(
            f"Removed {removed_images} image(s) and {removed_labels} "
            "label(s) from the project", 5000)

    def _clear_all_labels(self):
        """Clear all labels after confirmation."""
        if self.project.label_count == 0:
            return

        reply = QMessageBox.question(
            self,
            "Clear Labels",
            f"Delete all {self.project.label_count} labels?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            with self._recorded("Clear all labels", all_labels=True):
                self.project.clear()
            self._mark_unsaved()
            self.canvas.clear_label_markers()
            # Refresh labeled images panel (now empty)
            self.layer_panel.refresh_labeled_panel(self.project)
            self._reseat_open_editors()
            self.statusBar.showMessage("All labels cleared", 3000)

    def _new_project(self):
        """Create a new project."""
        # Asks only when there is unsaved work. The old prompt asked
        # whenever the project had labels, saved or not - and said nothing
        # about saving, only about discarding.
        if not self._confirm_unsaved_changes("start a new project"):
            return

        # Cancel any pending async operations
        self._supersede_async_loading()
        self._async_missing_files.clear()

        self._hide_progress()

        # Clear project state
        self._close_display_dialog()
        self._close_model_review()
        self._close_cleaner()
        self._close_find_objects()
        self._history.clear()
        self.project = LabelProject()
        self._project_path = None
        self._set_saved_baseline()
        self._forget_cycle()

        # Clear canvas and UI
        self.canvas.clear_label_markers()
        self.canvas.clear_layers()
        self._forget_waterfall()
        self.layer_panel.clear()
        self._refresh_waypoints()  # the new project has none
        self._refresh_hard_negative_panel()
        self._update_class_combo()
        self._reseat_open_editors()
        self._apply_title(app_title())
        self.statusBar.showMessage("New project created", 3000)

    def _open_project(self):
        """Open a project file the user picks."""
        if not self._confirm_unsaved_changes("open another project"):
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Project",
            recent.last_dir(recent.PROJECT),
            "GeoLabeller Project (*.geolabel);;All Files (*)"
        )
        if file_path:
            recent.remember_dir(recent.PROJECT, file_path)
            self._load_project_file(file_path)

    def _fill_recent_menu(self):
        """Rebuild File > Open Recent from what has been opened lately."""
        self.recent_menu.clear()
        paths = recent.projects()
        if not paths:
            nothing = self.recent_menu.addAction("No recent projects")
            nothing.setEnabled(False)
            return
        for number, path in enumerate(paths, start=1):
            # &1..&9 pick an entry by number; the ampersand would
            # otherwise eat a literal & in somebody's folder name.
            label = Path(path).name.replace("&", "&&")
            action = self.recent_menu.addAction(
                f"&{number}  {label}" if number < 10 else f"   {label}")
            action.setData(path)
            action.setStatusTip(path)
            action.setToolTip(path)
            action.triggered.connect(
                lambda _checked=False, chosen=path:
                    self._open_recent_project(chosen))
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear List",
                                   self._clear_recent_projects)

    def _remember_recent_project(self, path):
        """A project was opened or saved: put it at the top of the list."""
        recent.remember_project(str(path))

    def _open_recent_project(self, path: str):
        """Open a project from the Open Recent menu."""
        if not self._confirm_unsaved_changes("open another project"):
            return
        if not os.path.exists(path):
            # Moved, renamed, or on a share that is not mounted today.
            recent.forget_project(path)
            QMessageBox.warning(
                self, "Open Recent",
                f"{Path(path).name} is no longer at:\n{path}\n\n"
                "It has been taken off the recent list.")
            return
        recent.remember_dir(recent.PROJECT, path)
        self._load_project_file(path)

    def _clear_recent_projects(self):
        recent.clear_projects()

    def _forget_cycle(self):
        """Drop the cycle state - the layer ids and parking of a project
        that is going away (New, Open, Open Recovery)."""
        self._cycle_layers.clear()
        self._cycle_group.clear()
        self._cycle_index = -1
        self._cycle_mode = None
        self._cycle_at_end = False
        self._cycle_parked.clear()
        self._cycle_turned_on.clear()
        self._cycle_shown = None
        self._object_cycle_object = None
        self._object_cycle_start = None
        self._object_cycle_views = {}
        # The stops too, and the Class box a stop chose: opened at one, the
        # box kept the object's class and the next click labelled with it
        # (bug hunt 2026-12-05). The box still holds the old project's
        # classes here; its refill after keeps the user's when the new
        # project has it, as for any open.
        self._stops, self._stop_index = [], -1
        self._stop_resume = None
        self._stop_scale_set = None
        if self._class_switched:
            self._class_switched = False
            own = self._own_class
            if own and self.class_combo.findText(own) >= 0:
                self._set_class_by_cycle(own)

    def _seat_project_controls(self, title: str):
        """Every control that reads the project, onto the project just
        assigned - BEFORE its images load, not after.

        The load is asynchronous and the window stays live. Until 2.10.1
        the class combo, the right-click class menu (canvas.class_names),
        the description presets, the waypoint and hard-negative panels,
        the cycle state and a hover read in flight were the previous
        project's for the whole load, and a label placed meanwhile was
        written with a class the new project did not have, which the H5
        export then dropped (audit 2026-11-05 H1). The Snippet Editor
        was moved here for the same reason in 2.9.12 (audit 2026-10-28
        H5). The calls after the load catch up on what the load itself
        changed.
        """
        self._forget_cycle()
        self._hover_wanted = None
        self._update_class_combo()
        self._refresh_waypoints()
        self._refresh_hard_negative_panel()
        self._reseat_open_editors()
        self._apply_title(title)

    def _load_project_file(self, file_path):
        """Open the project at ``file_path``, whoever chose it.

        File > Open Recent comes through here too, so a project opened
        from the menu is opened exactly as one picked in the dialog.
        """
        try:
            # Before clearing anything: a loader still running would
            # keep feeding the tree the user is about to replace.
            self._supersede_async_loading()
            self._size_check.cancel()
            self.canvas.clear_label_markers()
            self.canvas.clear_layers()
            self._forget_waterfall()
            self.layer_panel.clear()

            self._close_display_dialog()
            self._close_model_review()
            self._close_cleaner()
            self._close_find_objects()
            self._history.clear()
            # Taken before the read: a save from elsewhere during it must
            # not pass for what this window opened (see _changed_on_disk).
            seen = self._file_state(file_path)
            self.project = LabelProject.load(file_path)
            self._project_path = Path(file_path)
            self._file_seen = seen
            self._remember_recent_project(file_path)
            # What is on disk. Anything the load goes on to change -
            # imagery relocated beside the project, metadata backfilled
            # into an older file - is a real change, worth saving.
            self._set_saved_baseline()
            self._seat_project_controls(
                f"{app_title()} - {self._project_path.name}")

            # Show progress for loading images
            num_images = len(self.project.images)
            if num_images > 0:
                self._show_progress(num_images, "Loading project")
                # Start async project loading
                self._start_project_image_loading()
            else:
                self._refresh_label_markers()
                self.statusBar.showMessage(
                    f"Opened project with {
                        self.project.label_count} labels", 3000)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self, "Error", f"Failed to open project: {e}")

    def _start_project_image_loading(self):
        """Start async loading of project images."""
        # Whatever was loading is not this project's business, and its
        # queued files would otherwise land in this project's tree - and be
        # saved into it. This also resets the group cache, which holds
        # QTreeWidgetItems that _open_project has just destroyed via
        # layer_panel.clear(): carried across a project switch it hands
        # back deleted widgets and addChild raises "wrapped C/C++ object
        # ... has been deleted".
        self._supersede_async_loading()

        # A project shared from another machine often travels WITH its
        # imagery; resolving missing paths against the project file's own
        # folder fixes that case before the user sees a single warning.
        # ONE existence sweep for the whole open. Everything below that
        # needs to know whether a file is there reads this, rather than
        # asking the disk again: three sweeps over 20k paths on a share
        # was minutes of frozen window before any imagery appeared.
        def scan_progress(done, total):
            if done == 0:
                self._show_progress(total, "Checking project imagery")
            else:
                self._update_progress(done)
            QApplication.processEvents()

        missing_paths = missing_images(self.project, progress=scan_progress)

        if self._project_path is not None:
            def relocation_progress(done, total):
                # Repurpose the load progress bar for the relocation scan
                # and pump events - a 20k-image scan must not freeze the
                # window (it did, for minutes, before the prefix-rule fast
                # path and this pump existed).
                if done == 0:
                    self._show_progress(total, "Locating project imagery")
                else:
                    self._update_progress(done)
                QApplication.processEvents()

            fixed = silently_resolve(
                self.project, str(self._project_path.parent),
                progress=relocation_progress, missing=missing_paths)
            if fixed:
                self.statusBar.showMessage(
                    f"Relocated {fixed} image(s) next to the project file - "
                    "save the project to keep the new paths", 8000)
                # Back to the label the load itself uses.
                self._show_progress(len(self.project.images),
                                    "Loading project")

        geotiff_files = []
        missing_files = []
        fast_images = []

        # A relocated image is re-keyed in the project, so a path from the
        # sweep that is STILL a key is a path that is still missing -
        # derived, not re-stated.
        still_missing = {p for p in missing_paths if p in self.project.images}

        for image in self.project.images.values():
            if image.path in still_missing:
                missing_files.append(image.path)
            elif (image.affine_coeffs and image.crs_key() is not None
                    and image.original_width and image.original_height):
                # The project records everything a lazy layer needs, so
                # this image loads with ZERO file I/O. Entries without the
                # stored transform (older projects, non-geo imagery) go
                # through the header-reading worker below - and get their
                # metadata backfilled there, so the NEXT save makes them
                # fast too.
                fast_images.append(image)
            else:
                geotiff_files.append((image.path, image.group or ""))

        # Store for later use
        self._async_missing_files = missing_files
        self._project_geotiff_files = geotiff_files

        if fast_images:
            self._load_project_images_from_metadata(fast_images)

        if not geotiff_files:
            self._hide_progress()
            self._finish_async_loading_project()
            return

        self._start_project_geotiff_loading()

    def _load_project_images_from_metadata(self, images: list):
        """Construct layers straight from the project's stored metadata.

        No worker thread, no rasterio opens, no pacing: a tight batched
        loop that yields to the event loop every few hundred layers. This
        is what turns a minutes-long 17k-image load into seconds - the
        filesystem is not consulted until an image is actually displayed
        (and a file gone missing surfaces there, where Locate Missing
        Images already handles it).
        """
        from .canvas import stored_layer_metadata

        count = 0
        self.layer_panel.begin_batch_update()
        try:
            for image in images:
                if self.canvas.is_path_loaded(image.path):
                    # Already on the canvas. Relocation re-enters this whole
                    # routine for the WHOLE project, so without this guard
                    # every already-loaded image gained a second tree row -
                    # 20k duplicates per Apply, with the old row's checkbox
                    # no longer following its layer.
                    continue
                meta = stored_layer_metadata(
                    image.path, image.group or "",
                    image.original_width, image.original_height,
                    image.affine_coeffs, image.crs_epsg, image.crs_wkt)
                if meta is None:
                    # Corrupt stored metadata: hand it to the worker path.
                    self._project_geotiff_files.append(
                        (image.path, image.group or ""))
                    continue
                group_path = image.group or ""
                parent_group = self._get_or_create_group_async(group_path)
                layer_id = self.canvas.add_layer(
                    image.path, lazy=True, visible=False, metadata=meta)
                if layer_id:
                    self.layer_panel.add_layer(
                        layer_id, image.path, parent_group, visible=False)
                    self.canvas.set_layer_group(layer_id, group_path)
                count += 1
                if count % 500 == 0:
                    # Let the window breathe and the progress bar move.
                    self.layer_panel.end_batch_update()
                    self._update_progress(count)
                    QApplication.processEvents()
                    self.layer_panel.begin_batch_update()
        finally:
            self.layer_panel.end_batch_update()
        self._update_progress(count)

    def _start_project_geotiff_loading(self):
        """Start async loading of GeoTIFF files during project load."""
        geotiff_files = self._project_geotiff_files
        self._project_geotiff_files = []  # Clear

        if not geotiff_files:
            self._finish_async_loading_project()
            return

        # Use the unified async loader for GeoTIFFs
        self._start_unified_async_loading(
            geotiff_files,
            mode="project",
            progress_label="Loading GeoTIFFs",
            skip_project_add=True  # Images already in project
        )

    def _start_crash_detection(self):
        """Start crash detection and auto-save timer.

        Creates a crash marker file that persists while the app is running.
        If the app crashes, this file will still exist on next startup.
        """
        try:
            # Create crash marker with timestamp
            CRASH_MARKER_FILE.write_text(datetime.now().isoformat())
            # Start auto-save timer
            self._autosave_timer.start()
        except Exception as e:
            debug(f"crash detection could not start: {type(e).__name__}: {e}")
            # Without the timer there is no autosave at all this session.
            self.autosave_failed.emit(f"{type(e).__name__}: {e}")

    def _check_for_recovery(self, has_crash_marker: bool):
        """Offer to restore the previous session when it crashed.

        ``has_crash_marker`` must be sampled by the caller before
        _start_crash_detection() arms this session's own marker; reading
        it here would only ever find the file we just wrote.
        """
        try:
            has_recovery = RECOVERY_FILE.exists()

            if has_crash_marker and has_recovery:
                # Get recovery file age
                recovery_time = datetime.fromtimestamp(
                    RECOVERY_FILE.stat().st_mtime)
                age_minutes = (datetime.now() - recovery_time).total_seconds() / 60

                reply = QMessageBox.question(
                    self,
                    "Recover Previous Session",
                    f"GeoLabeller appears to have closed unexpectedly.\n\n"
                    f"A recovery file was found from {age_minutes:.0f} minutes ago.\n\n"
                    f"Would you like to restore your previous session?",
                    QMessageBox.Yes | QMessageBox.No
                )

                if reply == QMessageBox.Yes:
                    self._restore_from_recovery()
                else:
                    self._set_aside_recovery(recovery_time)

            # If has_recovery but no crash_marker, keep the recovery file
            # until user explicitly saves

        except Exception as e:
            debug(f"recovery check failed: {type(e).__name__}: {e}")

    def _set_aside_recovery(self, when):
        """A declined recovery copy, kept under a dated name beside the
        live one - which the next autosave overwrites, and did: 400
        labels to none the minute anything was opened (audit 2026-10-28
        M9, 2.9.15). File > Open Recovery... opens it; the last few
        such copies are kept."""
        kept = RECOVERY_DIR / f"recovery-{when:%Y%m%d-%H%M%S}.geolabel"
        try:
            RECOVERY_FILE.replace(kept)
        except OSError as exc:
            debug(f"recovery copy not set aside: {exc}")
            return
        for old in sorted(RECOVERY_DIR.glob("recovery-*.geolabel"))[
                :-KEPT_RECOVERIES]:
            old.unlink(missing_ok=True)
        QTimer.singleShot(0, lambda: self.statusBar.showMessage(
            f"The recovery copy is kept as {kept.name} - "
            "File > Open Recovery... opens it", 15000))

    def _open_recovery(self):
        """File > Open Recovery...: a recovery copy opened as an unsaved
        session - the live one, or one set aside when its offer was
        declined (2.9.15)."""
        if not self._confirm_unsaved_changes("open a recovery copy"):
            return
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open Recovery", str(RECOVERY_DIR),
            "Recovery copies (recovery*.geolabel);;All files (*)")
        if not path:
            return
        # As _load_project_file clears the last project away.
        self._supersede_async_loading()
        self._size_check.cancel()
        self.canvas.clear_label_markers()
        self.canvas.clear_layers()
        self._forget_waterfall()
        self.layer_panel.clear()
        self._close_display_dialog()
        self._close_model_review()
        self._close_cleaner()
        self._close_find_objects()
        self._project_path = None
        self._restore_from_recovery(path)

    def _restore_from_recovery(self, path=None):
        """Restore project state from the recovery file, or ``path``."""
        source = Path(path) if path else RECOVERY_FILE
        try:
            self._history.clear()
            self.project = LabelProject.load(source)
            self._set_saved_baseline(recovered=True)
            self._seat_project_controls(
                f"{app_title()} - Recovered Session (unsaved)")

            # Show progress for loading images
            num_images = len(self.project.images)
            if num_images > 0:
                self._show_progress(num_images, "Restoring session")
                self._start_project_image_loading()
            else:
                self._refresh_label_markers()
            self.statusBar.showMessage(
                f"Restored {self.project.label_count} labels from recovery", 5000)

            # Recovery file is preserved until user explicitly saves

        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(
                self,
                "Recovery Failed",
                f"Could not restore from recovery file:\n{e}\n\n"
                f"The recovery file will be preserved at:\n{source}"
            )

    def _autosave_recovery(self):
        """Auto-save current project state to recovery file.

        Called periodically by the auto-save timer. The snapshot is built on
        the UI thread (cheap dict construction over current project state)
        and the JSON serialization + file write are dispatched to a daemon
        thread so the UI doesn't stall every minute. Skips silently if a
        previous autosave is still in flight.
        """
        try:
            if self.project.label_count == 0 and not self.project.images:
                return
            # Nothing has changed since the last snapshot: the file on
            # disk already says it. Every minute of an idle session, and
            # 5 s after each burst of strokes, used to rebuild and rewrite
            # 13 MB regardless - 0.2-0.5 s on the UI thread and a second
            # of the writer holding the GIL at 20,000 labels (audit
            # 2026-11-05 P4). The flag is raised by every edit and undo.
            if not self._recovery_dirty:
                return

            # Skip if a previous autosave hasn't finished yet (don't queue up
            # writes if a save is genuinely slow).
            prev = self._autosave_thread
            if prev is not None and prev.is_alive():
                return

            # Build the serializable snapshot on the UI thread for consistency
            # with the project state. This is pure-Python and does not perform
            # any I/O.
            snapshot = self.project.to_dict()
            self._recovery_dirty = False
            recovery_path = RECOVERY_FILE
            crash_marker_path = CRASH_MARKER_FILE

            self._autosave_thread = threading.Thread(
                target=_write_recovery_snapshot,
                args=(snapshot, recovery_path, crash_marker_path,
                      self.autosave_failed.emit),
                name="GeoLabelAutosave",
                daemon=True,
            )
            self._autosave_thread.start()
        except Exception as e:
            debug(f"autosave failed: {type(e).__name__}: {e}")
            self.autosave_failed.emit(f"{type(e).__name__}: {e}")

    def _on_layer_load_failed(self, file_path: str, message: str):
        """Say why a layer stays blank - once per layer, not per retry.

        The canvas stops retrying that layer, so without this the user
        gets a blank image and no reason at all. Free Group (or a
        relocation) lets it try again.
        """
        name = os.path.basename(file_path) or file_path
        self.statusBar.showMessage(
            f"Could not load {name}: {message}. Use Locate Missing Images, "
            f"or Free Group to retry.", 12000)

    def _on_autosave_failed(self, message: str):
        """Tell the user once that crash recovery is not working.

        Silence here was the whole defect: the recovery file lives under
        the roaming profile, which can be read-only or offline, and the
        only report was a print() the Windows build discards.
        """
        if self._autosave_warned:
            return
        self._autosave_warned = True
        text = (f"Auto-save is failing - crash recovery is NOT active "
                f"({message}). Save your project manually.")
        # Crash detection is armed before the status bar is built, so the
        # very first failure has nowhere to go yet; the event loop's next
        # turn is after __init__ has finished.
        if getattr(self, "statusBar", None) is None:
            QTimer.singleShot(0, lambda: self.statusBar.showMessage(text,
                                                                    15000))
            return
        self.statusBar.showMessage(text, 15000)

    def _clear_recovery_file(self):
        """Clear the recovery file (called after manual save or new project)."""
        self._recovery_dirty = False         # the save holds it all
        try:
            if RECOVERY_FILE.exists():
                RECOVERY_FILE.unlink()
        except Exception as e:
            debug(f"recovery file not cleared: {type(e).__name__}: {e}")

    def _clean_exit(self):
        """Clean up crash detection on normal exit."""
        try:
            # Stop auto-save timer
            self._autosave_timer.stop()
            # Wait briefly for any in-flight autosave to finish so the
            # recovery file isn't left half-written.
            t = self._autosave_thread
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
            # Remove crash marker (indicates clean exit)
            if CRASH_MARKER_FILE.exists():
                CRASH_MARKER_FILE.unlink()
            # Recovery file is preserved until user explicitly saves
        except Exception as e:
            debug(f"exit cleanup failed: {type(e).__name__}: {e}")

    def _save_project(self):
        """Save the current project."""
        if self._project_path:
            self._do_save(self._project_path)
        else:
            self._save_project_as()

    def _save_project_as(self):
        """Save the project to a new file."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Project",
            recent.last_dir(recent.PROJECT),
            "GeoLabeller Project (*.geolabel)"
        )
        if file_path:
            recent.remember_dir(recent.PROJECT, file_path)
            if not file_path.endswith('.geolabel'):
                file_path += '.geolabel'
            self._do_save(Path(file_path))

    # -- the project file as last seen on disk (hunt M10, 2.10.2) ---------
    #
    # Save replaced whatever was at the path: two windows, or two people,
    # on one project and the last to save won without a word. The window
    # now remembers the file as it last read or wrote it and asks before
    # replacing one that is no longer that.

    @staticmethod
    def _file_key(path) -> str:
        """One spelling of a file's path, to compare two of them by."""
        return os.path.normcase(os.path.abspath(str(path)))

    def _file_state(self, path, seen: "tuple | None" = None):
        """The file at ``path`` as it is now: (path key, size,
        modification time, sha256 of its bytes); None when it is not
        there or cannot be read.

        With ``seen``, an earlier state of it: that same tuple when the
        size and time still match, without reading the file. sha256 and
        nothing else: md5 and sha1 raise on the FIPS deployments.
        """
        try:
            with open(path, "rb") as handle:
                stat = os.fstat(handle.fileno())
                if seen is not None and seen[1:3] == (stat.st_size,
                                                      stat.st_mtime_ns):
                    return seen
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        except OSError:
            return None
        return (self._file_key(path), stat.st_size, stat.st_mtime_ns,
                digest.hexdigest())

    def _changed_on_disk(self, path) -> bool:
        """Is the file a save is about to replace no longer the one this
        window last read or wrote?

        Asked only of the open project's own file: a Save As to another
        path, a new project and a recovered session have nothing
        remembered to compare with. Not when the file is gone, and not
        when only its time changed - both the size or time AND the bytes
        must differ, so a file touched or copied back as it was is taken
        as seen again. The recovery file is the app's own to rewrite.
        """
        seen, current = self._file_seen, self._project_path
        key = self._file_key(path)
        if (seen is None or current is None
                or not seen[0] == key == self._file_key(current)
                or key == self._file_key(RECOVERY_FILE)):
            return False
        now = self._file_state(path, seen)
        if now is None:
            return False            # gone, or unreadable: the save says so
        if now[3] == seen[3]:
            self._file_seen = now
            return False
        return True

    def _wrote_file(self, path):
        """The app itself just wrote ``path`` - Combine's output, a ground
        truth export. When that is the open project's file, what is there
        now is what this window last wrote: Save does not ask about it."""
        seen = self._file_seen
        if seen is not None and seen[0] == self._file_key(path):
            self._file_seen = self._file_state(path)

    def _changed_on_disk_box(self, name: str) -> QMessageBox:
        """The question asked before Save replaces a project file that
        was saved from somewhere else since this window read it."""
        box = QMessageBox(
            QMessageBox.Warning, "Save Project",
            f"{name} was changed on disk since you opened it - another "
            "window or another person saved it.",
            QMessageBox.NoButton, self)
        box.replace_button = box.addButton("Replace it",
                                           QMessageBox.AcceptRole)
        box.save_as_button = box.addButton("Save As...",
                                           QMessageBox.ActionRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        return box

    def _ask_changed_on_disk(self, name: str) -> str:
        """Ask it: "replace", "save_as" or "cancel".

        Its own method so tests can answer it, as _ask_save_changes is -
        a real modal box under the offscreen platform takes the process
        down.
        """
        box = self._changed_on_disk_box(name)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is box.replace_button:
            return "replace"
        if clicked is box.save_as_button:
            return "save_as"
        return "cancel"

    def _do_save(self, path: Path):
        """Perform the actual save operation."""
        if self._changed_on_disk(path):
            choice = self._ask_changed_on_disk(Path(path).name)
            if choice == "save_as":
                self._save_project_as()
            if choice != "replace":
                return
        try:
            data = self.project.save(path)
            # At once: whatever fails below, the file is this window's.
            self._file_seen = self._file_state(path)
            self._project_path = path
            self._remember_recent_project(path)
            self._set_saved_baseline(data=data)
            self._apply_title(f"{app_title()} - {path.name}")
            self.statusBar.showMessage(
                f"Saved {
                    self.project.label_count} labels to {
                    path.name}", 3000)
            # Clear recovery file after successful save
            self._clear_recovery_file()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save project: {e}")

    def _combine_projects(self):
        """Combine two .geolabel project files into a new project file."""
        # Select first project file
        file1, _ = QFileDialog.getOpenFileName(
            self,
            "Select First Project to Combine",
            recent.last_dir(recent.PROJECT),
            "GeoLabeller Project (*.geolabel);;All Files (*)"
        )
        if not file1:
            return

        # Select second project file
        file2, _ = QFileDialog.getOpenFileName(
            self,
            "Select Second Project to Combine",
            recent.last_dir(recent.PROJECT),
            "GeoLabeller Project (*.geolabel);;All Files (*)"
        )
        if not file2:
            return

        # Select output file
        output_file, _ = QFileDialog.getSaveFileName(
            self,
            "Save Combined Project As",
            recent.last_dir(recent.PROJECT),
            "GeoLabeller Project (*.geolabel)"
        )
        if not output_file:
            return
        recent.remember_dir(recent.PROJECT, output_file)

        if not output_file.endswith('.geolabel'):
            output_file += '.geolabel'

        try:
            project1 = LabelProject.load(file1)
            project2 = LabelProject.load(file2)
            combined = combine_projects(project1, project2)
            # The second project's labels that land on the first's
            # (2.8.11): the setting decides, or the window.
            first_ids = {label.id for image in project1.images.values()
                         for label in image.labels}
            second_ids = {label.id for image in combined.images.values()
                          for label in image.labels} - first_ids
            _old, _new, duplicates_text = self._settle_duplicates(
                second_ids, Path(file1).name, Path(file2).name,
                project=combined)
            combined_classes = combined.classes
            # The second project's waypoints the first holds already are
            # left out (2.11.7); the report says how many.
            shared_waypoints = (len(project1.waypoints)
                                + len(project2.waypoints)
                                - len(combined.waypoints))
            waypoints_text = f"{len(combined.waypoints)}" + (
                f" ({shared_waypoints} repeat"
                f"{'' if shared_waypoints == 1 else 's'} left out: the same "
                "place and name)" if shared_waypoints > 0 else "")
            # describe() writes a clause for the end of a sentence ("; 3
            # duplicates dropped ..."); a line of its own reads
            # "Duplicates: 3 duplicates dropped ..." (2.11.7).
            duplicates_line = duplicates_text.removeprefix("; ")

            # Save combined project
            combined.save(output_file)
            self._wrote_file(output_file)

            # Show summary
            QMessageBox.information(
                self,
                "Projects Combined",
                f"Successfully combined projects:\n\n"
                f"• Classes: {len(combined_classes)}\n"
                f"• Images: {len(combined.images)}\n"
                f"• Labels: {combined.label_count}\n"
                f"• Waypoints: {waypoints_text}\n"
                f"• Description presets: {len(combined.descriptions)}\n"
                + (f"• Duplicates: {duplicates_line}\n" if duplicates_line
                   else "")
                + f"\nSaved to: {Path(output_file).name}"
            )

            self.statusBar.showMessage(
                f"Combined projects saved to {
                    Path(output_file).name}", 5000)

        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self, "Error", f"Failed to combine projects: {e}")

    def _import_ground_truth(self):
        """Add the labels from another machine's GT file to this project.

        The GT names its images by paths on the machine that wrote it; here
        they are matched to the images already loaded, by filename, checked
        against the size and CRS it recorded (app/gt_import.py has the
        rules) - the same imagery at another resolution included, whose
        labels go across by ground position. A preview shows what will and
        will not come in, and nothing changes until the user chooses
        Import.
        """
        title = "Import Ground Truth"
        if not self.project.images:
            QMessageBox.information(
                self, title,
                "No images are loaded yet. Load the imagery the ground truth "
                "was made on first (File > Add Directory...), then import "
                "it: its labels are matched to the loaded images by "
                "filename.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, title, recent.last_dir(recent.PROJECT),
            "Ground Truth or Project (*.json *.geolabel);;All Files (*)")
        if not path:
            return
        recent.remember_dir(recent.PROJECT, path)
        try:
            gt = LabelProject.load(path)
        except Exception as exc:                  # noqa: BLE001
            debug(f"GT import could not read {path}: "
                  f"{type(exc).__name__}: {exc}")
            # The loader's own refusal is a sentence for the user (hunt
            # M9, 2.10.2): shown as it is. Anything else, with its kind.
            from .labels import ProjectFileError
            why = (str(exc) if isinstance(exc, ProjectFileError)
                   else f"{type(exc).__name__}: {exc}")
            QMessageBox.warning(
                self, title,
                f"Could not read {Path(path).name} as a ground truth or "
                f"project file.\n\n{why}")
            return
        if gt.label_count == 0:
            QMessageBox.information(
                self, title, f"{Path(path).name} has no labels to import.")
            return

        plan = plan_import(self.project, gt)
        if not self._confirm_gt_import(plan, Path(path).name):
            return
        with self._recorded(
                "Import ground truth", all_labels=True,
                # The matched images only: apply_import touches no other
                # (every image was snapshotted twice, 2.9.13).
                images=[match.local_path for match in plan.matched],
                lists=("classes", "descriptions", "mask_names")):
            result = apply_import(self.project, plan)
            _old, _new, duplicates_text = self._settle_duplicates(
                result.label_ids, "Already here", Path(path).name)

        self._update_class_combo()
        self._update_description_combo()
        self._refresh_label_markers()
        self._refresh_hard_negative_panel()
        self._reseat_open_editors()
        self._mark_unsaved()
        self._recovery_soon_timer.start()

        message = (f"Imported {result.labels_added} label"
                   f"{'' if result.labels_added == 1 else 's'} onto "
                   f"{result.images} image"
                   f"{'' if result.images == 1 else 's'} from "
                   f"{Path(path).name}")
        if result.duplicates:
            message += f"; {result.duplicates} already here"
        message += duplicates_text
        if result.left_out:
            message += f"; {result.left_out} left out (images not loaded)"
        if result.rescaled_images:
            message += (f"; {result.rescaled_images} at another resolution "
                        "here, placed by ground position")
        if result.masks_left_out:
            message += (f"; {result.masks_left_out} mask"
                        f"{'' if result.masks_left_out == 1 else 's'} left "
                        "out, to be redrawn")
        self.statusBar.showMessage(message, 12000)

    # -- duplicate labels on import (2.8.11) -----------------------------

    def _import_options(self):
        duplicates.ImportOptionsDialog(self).exec_()

    def _review_duplicates(self, overlaps, old_name: str,
                           new_name: str) -> bool:
        """The window deciding each pair; True when the user said OK.
        A method of its own so tests can answer it."""
        dialog = duplicates.DuplicateReviewDialog(overlaps, self, old_name,
                                                  new_name)
        return bool(dialog.exec_())

    def _settle_duplicates(self, new_ids, old_name: str, new_name: str,
                           project=None) -> tuple:
        """Labels just imported that sit on labels already here: the
        setting decides, or the window does (app/duplicates.py)."""
        return duplicates.settle(project or self.project, new_ids,
                                 ask=self._review_duplicates,
                                 old_name=old_name, new_name=new_name)

    def _confirm_gt_import(self, plan, source_name: str) -> bool:
        """The preview; a method of its own so tests can answer it."""
        return confirm_import(plan, source_name, self.project, self)

    # ------------------------------------------------------------------
    # Model Review (app/model_review): the model team's mistakes
    # ------------------------------------------------------------------

    def _class_colours(self) -> list:
        return [self._get_class_color(name) for name in self.project.classes]

    def _open_model_review(self):
        """Labels > Model Review...: a file of the model's mistakes, each
        chip to be given its real class or ignored, then imported."""
        if self._model_review is None:
            window = self._model_review = ModelReviewWindow(
                lambda: self.project)
            window.import_requested.connect(self._import_model_review)
            window.memory_moved.connect(self._mark_unsaved)
            window.class_requested.connect(self._add_class_from_review)
            window.save_requested.connect(self._save_project)
            window.undo_requested.connect(self._undo)
            window.redo_requested.connect(self._redo)
        self._model_review.set_classes(self.project.classes,
                                       self._class_colours())
        self._model_review.show()
        self._model_review.raise_()
        self._model_review.activateWindow()

    # ------------------------------------------------------------------
    # Clean Close Labels (app/close_labels, 2.9.2)
    # ------------------------------------------------------------------

    def _open_cleaner(self):
        """Labels > Clean Close Labels...: the window of pairs."""
        if self._cleaner is None:
            window = self._cleaner = CloseLabelsWindow(
                lambda: self.project, self)
            window.remove_requested.connect(self._remove_close_labels)
            window.reveal_requested.connect(self._reveal_label)
        self._cleaner.show()
        self._cleaner.raise_()
        self._cleaner.activateWindow()

    def _close_cleaner(self):
        """With the project replaced or the window closed: its pairs
        were the old project's."""
        window, self._cleaner = self._cleaner, None
        if window is not None:
            window.close()
            window.deleteLater()

    # ------------------------------------------------------------------
    # Find Objects (app/detection, 2026-12-09): a detector trained on the
    # project's labels proposes objects on the images nobody has
    # labelled; Model Review checks them
    # ------------------------------------------------------------------

    def _open_find_objects(self):
        """Labels > Find Objects...: the detector's window."""
        if self._find_objects is None:
            window = self._find_objects = FindObjectsWindow(
                lambda: self.project, lambda: self._project_path,
                self._selected_group_images, self)
            window.open_review.connect(self._open_review_file)
            window.proposals_shown.connect(self._show_proposals)
            window.cycling_changed.connect(self._on_find_cycling)
            window.closed.connect(self._find_objects_closed)
        self._find_objects.show()
        self._find_objects.raise_()
        self._find_objects.activateWindow()

    def _find_objects_closed(self):
        """Closed: its rings go with it; the next one is new."""
        window, self._find_objects = self._find_objects, None
        self.canvas.clear_proposal_markers()
        if window is not None:
            window.deleteLater()

    def _close_find_objects(self):
        """The project is being replaced, or the app closed: the window
        goes, its work stopped (or left to finish alone)."""
        window = self._find_objects
        if window is not None:
            window.close()          # -> _find_objects_closed

    def _selected_group_images(self) -> list:
        """The project images of the selected group (a group's sub-groups
        included), each once."""
        images, seen = [], set()
        for layer_id in self.layer_panel.get_all_layers_in_selected_group():
            layer = self.canvas.get_layer(layer_id)
            image = (self._project_image_for(layer.file_path)
                     if layer is not None else None)
            if image is not None and id(image) not in seen:
                seen.add(id(image))
                images.append(image)
        return images

    def _open_review_file(self, path: str):
        """A run's proposals: Model Review opens them."""
        self._open_model_review()
        self._model_review.open_file(path)

    def _find_objects_near(self, label_id: int):
        """A label's right-click > Find Objects on Images Here."""
        image, label = self.project.get_label_by_id(label_id)
        if image is None or label is None:
            return
        self._open_find_objects()
        self._find_objects.run_near(image, label)

    def _cycle_image_path(self, index: int) -> "str | None":
        """The project path of the cycle's ``index``-th image, or None."""
        if not 0 <= index < len(self._cycle_layers):
            return None
        layer = self.canvas.get_layer(self._cycle_layers[index])
        image = (self._project_image_for(layer.file_path)
                 if layer is not None else None)
        return image.path if image is not None else None

    def _find_objects_image_shown(self, layer):
        """A cycle stepped onto ``layer``: with Find Objects looking while
        cycling, its rings are this image's, and the image is looked at
        (then the next one the cycle will show)."""
        self.canvas.clear_proposal_markers()
        window = self._find_objects
        if (window is None or not window.cycling_on()
                or self.canvas._mode == CanvasMode.WATERFALL):
            return
        image = self._project_image_for(layer.file_path)
        if image is None:
            return
        ahead = self._cycle_image_path(self._cycle_index
                                       + (self._cycle_direction or -1))
        window.image_shown(image.path, ahead)

    def _on_find_cycling(self, on: bool):
        """Looking while cycling switched on or off."""
        self.canvas.clear_proposal_markers()
        if on and self.canvas._mode in STEP_CYCLE_MODES and self._cycle_shown:
            layer = self.canvas.get_layer(self._cycle_shown)
            if layer is not None:
                self._find_objects_image_shown(layer)

    def _show_proposals(self, path: str, records: list):
        """Rings for the proposals on ``path``, if it is the image the
        cycle shows; those a person answered (ignored, or made a label)
        are left out."""
        if (self.canvas._mode not in STEP_CYCLE_MODES
                or self.canvas._mode == CanvasMode.WATERFALL
                or self._cycle_shown is None):
            return
        layer = self.canvas.get_layer(self._cycle_shown)
        image = (self._project_image_for(layer.file_path)
                 if layer is not None else None)
        if image is None or image.path != path:
            return
        entries = []
        for record in records:
            note = record.get(OUTCOME_KEY)
            if isinstance(note, dict) and note.get("became"):
                continue
            try:
                x, y = float(record["x"]), float(record["y"])
            except (KeyError, TypeError, ValueError):
                continue
            ground = image.pixel_to_latlon(x, y)
            if ground is None:
                ground = (0.0, 0.0)
            score = record.get("score", 0.0)
            entries.append({
                "image_path": image.path, "image_name": image.name,
                "image_group": image.group or "", "lat": ground[0],
                "lon": ground[1], "x": x, "y": y,
                "text": f"{record.get('class', '')} {float(score):.2f}"})
        self.canvas.set_proposal_markers(entries)


    def _refresh_review(self):
        """The labels changed: the Model Review window's chips are
        compared with them again (2.9.4), its grid rebuilt only where
        a chip's standing changed; hidden, it catches up when shown."""
        if self._model_review is not None:
            self._model_review.refresh_labels()

    def _refresh_cleaner(self):
        """The labels changed under the cleaner (a removal on the map, a
        link, Clear All Labels, an undo): its pairs are checked against
        the project (2.9.3)."""
        if self._cleaner is not None and self._cleaner.isVisible():
            self._cleaner.refresh()

    def _remove_close_labels(self, label_ids: list):
        """The cleaner's decision: these labels go, as one undo step."""
        ids = [label_id for label_id in label_ids
               if self.project.get_label_by_id(label_id)[1] is not None]
        if not ids:
            return
        with self._recorded("Remove close labels", labels=ids):
            for label_id in ids:
                self.project.remove_label(label_id)
        self._mark_unsaved()
        for label_id in ids:
            self.canvas.remove_label_marker(label_id)
            self.layer_panel.remove_label_from_panel(label_id)
        # A survivor's group may have shrunk to one label: its halo goes.
        self._update_ring_colors()
        self._update_waterfall_projections()
        self._editor_follows()
        self._refresh_snippet_panel()
        self._schedule_refresh("review")
        n = len(ids)
        self.statusBar.showMessage(
            f"Removed {n} close label{'' if n == 1 else 's'}", 3000)

    def _close_model_review(self):
        """The project is being replaced: the window's chips were matched
        onto the old one."""
        window, self._model_review = self._model_review, None
        if window is not None:
            # Without asking about verdicts not imported: the user has
            # already answered for the project's unsaved work.
            window.discard_and_close()
            window.deleteLater()
        # The suggested ratings were for the old project's labels too.
        self._close_confidence_suggest()

    # ------------------------------------------------------------------
    # Suggested confidence ratings (app/confidence_review, 2.11.0)
    # ------------------------------------------------------------------

    def _open_confidence_suggest(self):
        """Labels > Suggest Confidence Ratings..., or the Snippet
        Editor's Confidence section: the window that trains on the
        ratings given and suggests the rest."""
        if self._confidence_suggest is None:
            window = self._confidence_suggest = SuggestWindow(
                lambda: self.project)
            window.accept_requested.connect(self._accept_suggested_confidence)
            window.closed.connect(self._confidence_suggest_closed)
        self._confidence_suggest.show()
        self._confidence_suggest.raise_()
        self._confidence_suggest.activateWindow()

    def _confidence_suggest_closed(self):
        """Closed: what it held is gone with it; the next one is new."""
        window, self._confidence_suggest = self._confidence_suggest, None
        if window is not None:
            window.deleteLater()

    def _close_confidence_suggest(self):
        window = self._confidence_suggest
        if window is not None:
            window.discard_and_close()      # -> _confidence_suggest_closed

    def _accept_suggested_confidence(self, ratings_by_id: dict,
                                     corrected: list):
        """Write the ratings accepted in the suggestions window, as one
        undo step. Only onto labels still without a rating: one rated
        since, in the editor, keeps the rating it was given. A rating
        the user corrected in the window is theirs, given by hand; the
        rest carry the mark of an accepted suggestion, which keeps them
        out of later trainings (and of nothing else - they export as any
        rating does)."""
        corrected = set(corrected)
        todo = []
        for label_id, rating in ratings_by_id.items():
            _image, label = self.project.get_label_by_id(label_id)
            if (label is not None and valid_confidence(rating) == rating
                    and rating != CONFIDENCE_UNSET
                    and label.confidence == CONFIDENCE_UNSET):
                todo.append((label, rating))
        if todo:
            with self._recorded("Accept suggested confidence",
                                labels=[label.id for label, _r in todo]):
                for label, rating in todo:
                    label.confidence = rating
                    self._stamp(label, "confidence")
                    if label.id in corrected:
                        label.attribution.pop(SUGGESTED_KEY, None)
                    else:
                        label.attribution[SUGGESTED_KEY] = {
                            "by": "model", "at": identity.now()}
            self._mark_unsaved()
            # The Snippet Editor holds its own copy of every rating.
            self._editor_follows()
        n = len(todo)
        self.statusBar.showMessage(
            f"{n} confidence rating{'' if n == 1 else 's'} accepted"
            if n else "No rating accepted: those labels are rated already",
            4000)
        if self._confidence_suggest is not None:
            self._confidence_suggest.accepted(list(ratings_by_id), n)

    def _add_class_from_review(self, name: str):
        """A class typed in the Model Review window for the clutter it
        shows - rock, wake - added to the project."""
        name = identity.clean(name)
        if not name or name in self.project.classes:
            return
        with self._recorded("Add class", lists=("classes",)):
            self.project.classes.append(name)
        self._mark_unsaved()
        self._update_class_combo()

    def _import_model_review(self, chips: list, source: str):
        """The window's verdicts: a label per chip given a class, or the
        class onto a label already there - one undo step; what each
        chip became noted in the review file (2.9.4)."""
        if not chips:
            return
        # A chip reviewed before may change the label it made (2.8.5),
        # and one labelled already the label it is near (2.9.4): those
        # labels are the step's to restore.
        touched = {chip.earlier.label_id for chip in chips
                   if chip.earlier is not None
                   and chip.earlier.label_id is not None}
        touched |= {near.label_id for chip in chips for near in chip.near}
        # ...and the labels a new one may displace as a duplicate.
        touched |= duplicates.nearby_ids(
            self.project, [(c.image_path, c.pixel_x, c.pixel_y)
                           for c in chips], duplicates.distance_px())
        with self._recorded("Model review import", labels=touched,
                            lists=("classes",)):
            result = apply_verdicts(self.project, chips, source)
            # A label asked for beside one already there is not a
            # duplicate of it: the user said so.
            added = [i for i in result.label_ids
                     if i not in result.changed_ids
                     and i not in result.as_new_ids]
            pairs = duplicates.find_overlaps(self.project, added,
                                             duplicates.distance_px())
            removed_old, removed_new, duplicates_text = (
                self._settle_duplicates(added, "Already here", source))
            # A note names the label kept, not a duplicate removed (3.0.0).
            name_kept_labels(result, self.project, pairs, removed_new)
        if self._model_review is not None:
            self._model_review.record_outcomes(result.outcomes)
        self._update_class_combo()
        for label_id in result.changed_ids + result.removed_ids + removed_old:
            self.canvas.remove_label_marker(label_id)
        for label_id in result.label_ids:
            image, label = self.project.get_label_by_id(label_id)
            if label is not None:
                self._add_label_marker(image, label)
        if result.changed_ids:
            self._update_ring_colors()
        self._schedule_refresh("labeled", "snippets")
        self._reseat_open_editors()
        self._mark_unsaved()
        self._recovery_soon_timer.start()
        summary = result.summary(source) + duplicates_text
        if self._model_review is not None:
            self._model_review.refresh_earlier()
            # Where the user is looking: the window's own status line.
            self._model_review.note("Imported: " + summary + ".")
        self.statusBar.showMessage("Model review: " + summary, 12000)

    def _export_ground_truth(self):
        """Export ground truth labels to a JSON file."""
        if self.project.label_count == 0:
            QMessageBox.information(self, "Export", "No labels to export.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Ground Truth",
            recent.last_dir(recent.EXPORT),
            "JSON Files (*.json)"
        )
        if file_path:
            recent.remember_dir(recent.EXPORT, file_path)
            if not file_path.endswith('.json'):
                file_path += '.json'
            try:
                self.project.save(file_path)
                self._wrote_file(file_path)
                self.statusBar.showMessage(
                    f"Exported {
                        self.project.label_count} labels to {file_path}",
                    3000)
            except Exception as e:
                QMessageBox.critical(
                    self, "Error", f"Failed to export ground truth: {e}")

    def _export_ground_truth_labeled_only(self):
        """Export ground truth JSON but include only images that have labels."""
        if self.project.label_count == 0:
            QMessageBox.information(self, "Export", "No labels to export.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Ground Truth (Labeled Only)",
            recent.last_dir(recent.EXPORT),
            "JSON Files (*.json)"
        )
        if not file_path:
            return
        recent.remember_dir(recent.EXPORT, file_path)
        if not file_path.endswith('.json'):
            file_path += '.json'

        try:
            # The same serializer Save Project uses, with the unlabelled
            # images filtered out. Hand-building the dict left a literal
            # "version": "3.2" over image entries carrying every field
            # added since - masks, orientations, group ids, descriptions,
            # location - and the ICD tells readers to gate features on that
            # string, so an ICD-compliant consumer dropped them all.
            data = self.project.to_dict()
            images = [img for img in data["images"] if img.get("labels")]

            if not images:
                QMessageBox.information(
                    self, "Export", "No labeled images to export.")
                return

            data["images"] = images

            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            self._wrote_file(file_path)

            total_labels = sum(len(img['labels']) for img in images)
            self.statusBar.showMessage(
                f"Exported {total_labels} labels from {
                    len(images)} images to {file_path}",
                3000
            )
        except Exception as e:
            QMessageBox.critical(
                self, "Error", f"Failed to export ground truth: {e}")

    def _export_optimized(self):
        """Export tiled + pyramided copies of the loaded GeoTIFFs."""
        infos = self.canvas.get_layer_infos()
        if not infos:
            QMessageBox.information(
                self, "Optimized GeoTIFFs",
                "No layers are loaded to optimize.")
            return

        dialog = OptimizeExportDialog(infos, self)
        if not dialog.exec_():
            return
        opts = dialog.get_options()

        # Build the (source, destination) task list, mirroring the group
        # tree. Planned together so two layers whose names collide get
        # distinct outputs instead of one clobbering the other.
        planned = plan_output_paths(
            opts["output_dir"],
            [(info.get("group_path", ""), info["file_path"])
             for info in infos])
        tasks = [(info["file_path"], str(dst))
                 for info, dst in zip(infos, planned)]

        self._start_optimize_worker(tasks, opts)

    def _start_optimize_worker(self, tasks, opts):
        """Run the optimize worker off the UI thread with a progress dialog."""
        total = len(tasks)
        dlg = QProgressDialog("Preparing...", "Cancel", 0, total, self)
        dlg.setWindowTitle("Creating Optimized GeoTIFFs")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        thread = QThread(self)
        worker = OptimizeWorker(tasks, opts)
        worker.moveToThread(thread)

        self._optimize_thread = thread
        self._optimize_worker = worker
        self._optimize_dialog = dlg
        self._optimize_total = total

        worker.progress.connect(self._on_optimize_progress)
        worker.finished.connect(self._on_optimize_finished)
        thread.started.connect(worker.process)
        thread.finished.connect(self._on_optimize_thread_finished)
        # Direct connection so Cancel is seen between files: the worker loop has
        # no event loop of its own to deliver a queued slot call.
        dlg.canceled.connect(worker.cancel, Qt.DirectConnection)

        thread.start()

    def _on_optimize_progress(self, index: int, total: int, filename: str):
        """Update the optimize progress dialog (runs on the main thread)."""
        if self._optimize_dialog is not None:
            self._optimize_dialog.setLabelText(
                f"Optimizing {index + 1}/{total}: {filename}")
            self._optimize_dialog.setValue(index)

    def _on_optimize_finished(self, done: int, skipped: int, errors):
        """Show a summary and stop the worker thread (main thread)."""
        if self._optimize_dialog is not None:
            self._optimize_dialog.setValue(self._optimize_total)
        if self._optimize_thread is not None:
            self._optimize_thread.quit()

        msg = f"Optimized {done} image(s)."
        worker = self._optimize_worker
        if worker is not None and worker._cancelled:
            msg = "Export cancelled. " + msg
        if skipped:
            msg += f"\nSkipped {skipped} (output already existed)."
        if errors:
            msg += f"\n\n{len(errors)} error(s):\n" + "\n".join(
                f"- {os.path.basename(p)}: {e}" for p, e in errors[:5])
            if len(errors) > 5:
                msg += f"\n... and {len(errors) - 5} more."
            QMessageBox.warning(self, "Optimized GeoTIFFs", msg)
        else:
            QMessageBox.information(self, "Optimized GeoTIFFs", msg)

        note = f"Optimized {done} image(s)"
        if skipped:
            note += f", {skipped} skipped"
        self.statusBar.showMessage(note, 5000)

    def _on_optimize_thread_finished(self):
        """Drop worker references after the thread ends (main thread)."""
        self._optimize_thread = None
        self._optimize_worker = None
        self._optimize_dialog = None

    def _h5_labels_for(self, path: str) -> list:
        """Labels on ``path`` that the export can actually use.

        Labels of a class the project no longer has are dropped here rather
        than silently inside the export, so a layer only counts as labelled
        when it would really contribute genuine (non-hard-negative) examples.
        """
        img = self.project.images.get(path)
        if img is None:
            return []
        classes = set(self.project.classes)
        # Rejected in review: kept in the project, not trained on.
        return [l for l in img.labels if l.class_name in classes
                and l.review != REVIEW_REJECTED]

    def _rejected_on(self, paths) -> int:
        """How many labels on these images the export left out for being
        rejected in review - not counting those of a class the project no
        longer has, which _h5_labels_for drops anyway."""
        classes = set(self.project.classes)
        return sum(1 for path in paths
                   for l in getattr(self.project.images.get(path),
                                    "labels", ())
                   if l.review == REVIEW_REJECTED
                   and l.class_name in classes)

    def _h5_is_hn_source(self, path: str) -> bool:
        """Is this image flagged as a hard-negative source?"""
        img = self.project.images.get(path)
        return bool(img is not None and img.hard_negative_source)

    def _h5_counts(self, infos) -> dict:
        """How many loaded images each scope option covers.

        ``unloaded_labelled`` is the one count that is NOT about a scope:
        images the project has labels for that are not on the canvas at
        all - their file was missing when the project opened, or a
        relocation was declined. The export is built from loaded layers, so
        those labels cannot be written whatever is chosen here, and saying
        nothing made a short dataset look like a complete one.
        """
        visible = [i for i in infos if i.get("visible")]
        loaded = {i["file_path"] for i in infos}
        unloaded_labelled = sum(
            1 for path, image in self.project.images.items()
            if path not in loaded and self._h5_labels_for(path))
        return {
            "unloaded_labelled": unloaded_labelled,
            "all": len(infos),
            "visible": len(visible),
            "labelled_all": sum(1 for i in infos
                                if self._h5_labels_for(i["file_path"])),
            "labelled_visible": sum(1 for i in visible
                                    if self._h5_labels_for(i["file_path"])),
            "flagged_all": sum(1 for i in infos
                               if self._h5_is_hn_source(i["file_path"])),
            "flagged_visible": sum(1 for i in visible
                                   if self._h5_is_hn_source(i["file_path"])),
        }

    def _h5_selection(self, infos, object_ids) -> "dict | None":
        """Describe the objects an export was opened on, for the dialog.

        Counts the images each object was labelled in, and how their labels
        are classed - a linked object whose views disagree about the class
        is worth seeing before the export rather than after.
        """
        if not object_ids:
            return None
        wanted = set(object_ids)
        visible_paths = {i["file_path"] for i in infos if i.get("visible")}
        loaded_paths = {i["file_path"] for i in infos}
        instances = 0
        instances_visible = 0
        instances_unloaded = 0
        classes: dict = {}
        for path, image in self.project.images.items():
            if path not in loaded_paths:
                # This object was labelled here too, but the image is not
                # on the canvas - so the export cannot reach it. Counted,
                # and said, rather than quietly narrowing the object.
                if any(getattr(l, "object_id", None) in wanted
                       for l in image.labels):
                    instances_unloaded += 1
                continue
            here = [l for l in image.labels
                    if getattr(l, "object_id", None) in wanted]
            if not here:
                continue
            instances += 1
            if path in visible_paths:
                instances_visible += 1
            for label in here:
                classes[label.class_name] = classes.get(label.class_name,
                                                        0) + 1
        return {"ids": list(object_ids), "instances": instances,
                "instances_visible": instances_visible,
                "instances_unloaded": instances_unloaded,
                "classes": classes}

    def _h5_images_for(self, infos, examples_scope, negatives_scope,
                       object_ids) -> list:
        """Turn the two scope axes into one request per image.

        The axes are independent by design: which images contribute example
        crops has nothing to do with which get the hard-negative window slid
        over them. Every image that takes part carries its FULL label list as
        `protect`, so no labelled ground is ever offered as background - see
        export_image.
        """
        wanted = set(object_ids or ())
        images = []
        for info in infos:
            path = info["file_path"]
            visible = bool(info.get("visible"))
            labels = self._h5_labels_for(path)

            if examples_scope == EXAMPLES_ALL:
                examples = labels
            elif examples_scope == EXAMPLES_VISIBLE:
                examples = labels if visible else []
            elif examples_scope == EXAMPLES_OBJECT:
                examples = [l for l in labels
                            if getattr(l, "object_id", None) in wanted]
            elif examples_scope == EXAMPLES_OBJECT_VISIBLE:
                examples = [l for l in labels
                            if visible
                            and getattr(l, "object_id", None) in wanted]
            else:                                   # EXAMPLES_NONE
                examples = []

            if negatives_scope == NEGATIVES_ALL:
                slide = True
            elif negatives_scope == NEGATIVES_VISIBLE:
                slide = visible
            elif negatives_scope == NEGATIVES_FLAGGED:
                slide = self._h5_is_hn_source(path)
            elif negatives_scope == NEGATIVES_SAME:
                slide = bool(examples)
            else:                                   # NEGATIVES_NONE
                slide = False

            if not examples and not slide:
                continue
            img = self.project.images.get(path)
            images.append(ExportImage(
                path=path,
                labels=examples,
                examples_only=not slide,
                location=img.location if img is not None else "",
                protect=list(img.labels) if img is not None else [],
                src_width=img.original_width if img is not None else 0,
                src_height=img.original_height if img is not None else 0))
        return images

    def _h5_estimate(self, infos, dialog) -> dict:
        """What the dialog's current settings would write - no file reads."""
        options = dialog.options()
        images = self._h5_images_for(
            infos, options["examples_scope"], options["negatives_scope"],
            options.get("object_ids") or [])
        return estimate_export(
            images, options["width"], options["height"], options["overlap"],
            options["channels"], options["positive_offset"],
            pixel_dtype=options["pixel_dtype"],
            class_names=list(self.project.classes))

    def _export_object_snippets(self, object_ids):
        """Export the snippets of one linked object (or several)."""
        ids = [oid for oid in object_ids if oid]
        if not ids:
            return
        self._export_h5(object_ids=ids)

    def _export_object_of_label(self, label_id: int):
        """Export the object a label belongs to, chosen by right-click."""
        _image, label = self.project.get_label_by_id(label_id)
        if label is None:
            return
        self._export_object_snippets([label.object_id])

    def _export_h5(self, object_ids=None):
        """Export sliding-window snippets to the HDF5 CNN dataset format.

        ``object_ids`` opens the dialog scoped to those linked objects - the
        per-object export reached by right-clicking a label or an object row.
        """
        # The editor refuses this name now, but a project written before the
        # guard (or edited by hand) can still carry it - and exporting would
        # write two indistinguishable 'hard_negative' classes.
        if HARD_NEGATIVE in self.project.classes:
            QMessageBox.warning(
                self, "HDF5 Export",
                f"A label class is named '{HARD_NEGATIVE}', which the export "
                "reserves for its sliding-window negatives - the dataset "
                "would contain two classes with that name.\n\n"
                "Rename the class (Edit Classes), or flag whole images as "
                "hard negative sources instead.")
            return
        infos = self.canvas.get_layer_infos()
        if not infos:
            QMessageBox.information(
                self, "HDF5 Export", "No layers are loaded to export.")
            return

        dialog = H5ExportDialog(
            self._h5_counts(infos), self,
            defaults=self._h5_last_options,
            selection=self._h5_selection(infos, object_ids),
            estimator=lambda dlg: self._h5_estimate(infos, dlg))
        if not dialog.exec_():
            return

        out_path = dialog.output_path()
        options = dialog.options()
        images = self._h5_images_for(
            infos, options["examples_scope"], options["negatives_scope"],
            options.get("object_ids") or [])
        if not images:
            QMessageBox.information(
                self, "HDF5 Export", "No images in the selected scope.")
            return

        remembered = dict(options, out_path=out_path)
        if object_ids:
            # One memory serves both dialogs, and an object export's own
            # pair (this object, no negatives - and with no negatives the
            # split tick reads as off) is not what the next whole-project
            # dialog should open with. Those three stay as the last
            # whole-project export left them, absent when there was none
            # (hunt 2026-11-16 M19, 2.10.2: Export pressed as that dialog
            # opened wrote no hard negatives, from layers toggled off).
            for key in ("examples_scope", "negatives_scope",
                        "split_negatives"):
                remembered.pop(key, None)
                if key in self._h5_last_options:
                    remembered[key] = self._h5_last_options[key]
        self._h5_last_options = remembered
        save_last_options(remembered)
        self._h5_rejected = self._rejected_on(img.path for img in images)
        options["classes"] = list(self.project.classes) + [HARD_NEGATIVE]
        self._start_h5_worker(out_path, images, options)

    def _start_h5_worker(self, out_path, images, options):
        """Run the HDF5 export off the UI thread with a progress dialog."""
        total = len(images)
        dlg = QProgressDialog("Preparing HDF5 export...", "Cancel", 0, total, self)
        dlg.setWindowTitle("Exporting HDF5 Dataset")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        thread = QThread(self)
        worker = H5ExportWorker(out_path, images, options)
        worker.moveToThread(thread)

        self._h5_thread = thread
        self._h5_worker = worker
        self._h5_dialog = dlg
        self._h5_total = total

        worker.progress.connect(self._on_h5_progress)
        worker.finished.connect(self._on_h5_finished)
        thread.started.connect(worker.process)
        thread.finished.connect(self._on_h5_thread_finished)
        dlg.canceled.connect(worker.cancel, Qt.DirectConnection)

        thread.start()

    def _on_h5_progress(self, index: int, total: int, samples: int):
        """Update the HDF5 export progress dialog (runs on the main thread)."""
        if self._h5_dialog is not None:
            self._h5_dialog.setLabelText(
                f"Image {index + 1}/{total}  ({samples:,} snippets so far)")
            self._h5_dialog.setValue(index)

    def _on_h5_finished(self, result, error: str):
        """Report the HDF5 export result and stop the worker (main thread)."""
        if self._h5_dialog is not None:
            self._h5_dialog.setValue(self._h5_total)
        if self._h5_thread is not None:
            self._h5_thread.quit()

        if error:
            QMessageBox.warning(
                self, "HDF5 Export", f"Export failed:\n\n{error}")
            return

        if not result:
            return
        msg = f"Wrote {result['total']:,} samples to\n{result['path']}"
        if result.get("cancelled"):
            msg = "Export cancelled. " + msg
        if result.get("excluded"):
            msg += (f"\n\n{result['excluded']:,} window(s) withheld from the "
                    "hard negatives for overlapping an example.")
        rejected = getattr(self, "_h5_rejected", 0)
        if rejected:
            msg += (f"\n\n{rejected:,} label(s) rejected in review were "
                    "left out.")
        if result.get("split_negatives"):
            counts = result.get("negative_counts") or [0, 0, 0]
            msg += ("\n\nHard negatives split "
                    f"{counts[0]:,} train / {counts[1]:,} validate / "
                    f"{counts[2]:,} test.")
        added = result.get("added_classes") or []
        dropped = result.get("dropped_classes") or []
        if added:
            msg += ("\n\nThe file's class list gained "
                    + ", ".join(added)
                    + "; its existing labels were re-indexed to match.")
        if dropped:
            msg += ("\n\nUnused class(es) dropped from the file's class list: "
                    + ", ".join(dropped) + ".")
        errors = result.get("errors") or []
        skipped = result.get("skipped_masks") or []
        if skipped:
            msg += (f"\n\n{len(skipped)} unreadable mask(s) of labels not "
                    "exported were left out:\n" + listed_problems(skipped))
        if errors:
            msg += (f"\n\n{len(errors)} image error(s):\n"
                    + listed_problems(errors))
        if errors or skipped:
            QMessageBox.warning(self, "HDF5 Export", msg)
        else:
            QMessageBox.information(self, "HDF5 Export", msg)
        self.statusBar.showMessage(
            f"HDF5 dataset: {result['total']:,} samples", 5000)

    def _on_h5_thread_finished(self):
        """Drop worker references after the thread ends (main thread)."""
        self._h5_thread = None
        self._h5_worker = None
        self._h5_dialog = None

    @staticmethod
    def _ground_res_per_pixel(src, px: int, py: int) -> tuple[float, float]:
        """Measure true ground metres per pixel at a pixel, for any CRS.

        Projects the pixel and its immediate right/below neighbours to WGS84
        and takes geodesic (Haversine) distances, so the result is correct for
        projected, geographic and Web Mercator sources alike (the last of which
        has a cos(lat) scale factor that raw transform coefficients ignore) and
        for non-square pixels.

        Returns (metres_per_pixel_x, metres_per_pixel_y); (0, 0) if it can't be
        determined.
        """
        try:
            transformer = Transformer.from_crs(src.crs, 4326, always_xy=True)
            ax, ay = src.transform * (px, py)
            bx, by = src.transform * (px + 1, py)
            cx, cy = src.transform * (px, py + 1)
            a_lon, a_lat = transformer.transform(ax, ay)
            b_lon, b_lat = transformer.transform(bx, by)
            c_lon, c_lat = transformer.transform(cx, cy)
            mppx = geodesic_distance(a_lat, a_lon, b_lat, b_lon)
            mppy = geodesic_distance(a_lat, a_lon, c_lat, c_lon)
            return mppx, mppy
        except Exception:
            return 0.0, 0.0

    def _export_subimages(self):
        """Export sub-images centered on labels as GeoTIFFs preserving original pixels."""

        if self.project.label_count == 0:
            QMessageBox.information(self, "Export", "No labels to export.")
            return

        # Prompt for sub-image size in meters
        size_meters, ok = QInputDialog.getDouble(
            self,
            "Sub-image Size",
            "Enter the sub-image size in meters (width and height):",
            value=10.0,
            min=0.1,
            max=10000.0,
            decimals=2
        )
        if not ok:
            return

        # Prompt for output directory
        output_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Output Directory for Sub-images",
            recent.last_dir(recent.EXPORT),
            QFileDialog.ShowDirsOnly
        )
        if not output_dir:
            return
        recent.remember_dir(recent.EXPORT, output_dir)

        output_path = Path(output_dir)

        # Progress dialog
        progress = QProgressDialog(
            "Exporting sub-images...",
            "Cancel",
            0,
            self.project.label_count,
            self)
        progress.setWindowModality(QtCore_Qt.WindowModal)
        progress.setMinimumDuration(0)

        exported = 0
        errors = []
        rejected = 0
        cancelled = False
        # The labels meant to be written, for a cancelled export's "N of
        # M" (2.11.7).
        to_export = sum(1 for _image, label in self.project.get_all_labels()
                        if label.review != REVIEW_REJECTED)

        for idx, (image_data, label) in enumerate(
                self.project.get_all_labels()):
            if progress.wasCanceled():
                cancelled = True
                break

            progress.setValue(idx)
            if label.review == REVIEW_REJECTED:
                rejected += 1          # kept in the project, not exported
                continue

            image_path = image_data.path
            if not os.path.exists(image_path):
                errors.append(f"Image not found: {image_path}")
                continue

            try:
                with rasterio.open(image_path) as src:
                    # Handle missing CRS
                    if src.crs is None:
                        errors.append(f"Image has no CRS: {image_path}")
                        continue

                    # Skip if the label is outside image bounds. Tested
                    # where it is, as the canvas tests a click, so that
                    # a label anywhere inside the raster gets a sub-image
                    # (hunt 2026-11-16 M2, 2.10.2: rounded to a whole
                    # pixel first, one in the last half pixel of its
                    # image was reported outside it).
                    if not (0 <= label.pixel_x < src.width
                            and 0 <= label.pixel_y < src.height):
                        errors.append(
                            f"Label {label.id}: pixel coords "
                            f"({label.pixel_x:.2f}, {label.pixel_y:.2f}) "
                            f"outside image bounds "
                            f"({src.width}x{src.height})")
                        continue

                    # The pixel the label is in, in the ORIGINAL image
                    # (absolute pixel coords)
                    pixel_x = int(label.pixel_x)
                    pixel_y = int(label.pixel_y)

                    # True ground metres per pixel at the label, measured from
                    # the actual pixel geometry so it is correct for any CRS
                    # (projected, geographic, or Web Mercator) and for
                    # non-square pixels.
                    pixel_width_m, pixel_height_m = self._ground_res_per_pixel(
                        src, pixel_x, pixel_y)
                    if pixel_width_m <= 0 or pixel_height_m <= 0:
                        errors.append(
                            f"Label {label.id}: could not determine pixel "
                            f"resolution")
                        continue

                    # Pixels spanning the requested square ground region:
                    # the nearest whole number to the metres asked for,
                    # at least one, on each axis from its own ground
                    # pixel size (M2: HALF the size was cut down to whole
                    # pixels and doubled, so 10 m of 1 m pixels - a hair
                    # over 1 m on the ground near a UTM zone's central
                    # meridian - came out 8 x 8, and 10 x 10 further out).
                    full_size_px_x = max(
                        1, int(round(size_meters / pixel_width_m)))
                    full_size_px_y = max(
                        1, int(round(size_meters / pixel_height_m)))

                    # Centre the window on the label using the shared rule the
                    # HDF5 snippet export also uses, so a given label frames
                    # exactly the same ground in both exports. The window is
                    # shifted (not cropped) to stay inside the raster.
                    col_start, row_start = centered_window(
                        label.pixel_x, label.pixel_y,
                        full_size_px_x, full_size_px_y, src.width, src.height)
                    col_end = min(src.width, col_start + full_size_px_x)
                    row_end = min(src.height, row_start + full_size_px_y)

                    window_width = col_end - col_start
                    window_height = row_end - row_start

                    # Skip if the resulting window is too small or invalid
                    if window_width <= 0 or window_height <= 0:
                        errors.append(
                            f"Label {
                                label.id}: invalid window size, skipped")
                        continue

                    if window_width < full_size_px_x // 2 or window_height < full_size_px_y // 2:
                        errors.append(
                            f"Label {
                                label.id} too close to edge, skipped")
                        continue

                    # Read the window using bounded reading
                    window = rasterio.windows.Window(
                        col_off=col_start,
                        row_off=row_start,
                        width=window_width,
                        height=window_height
                    )

                    # Use boundless=False to ensure we stay within image bounds
                    data = src.read(window=window, boundless=False)

                    # Create output directory for this class
                    class_dir = output_path / label.class_name
                    class_dir.mkdir(parents=True, exist_ok=True)

                    # Generate unique filename: {object_id}_{label_id:06d}.tif
                    out_filename = f"{label.object_id}_{label.id:06d}.tif"
                    out_path = class_dir / out_filename

                    # Calculate the transform for the sub-image window
                    # (preserves original CRS)
                    window_transform = rasterio.windows.transform(
                        window, src.transform)

                    # Write the cropped pixels unmodified: all source bands at
                    # the original dtype, preserving CRS/transform, colour
                    # interpretation and nodata so RGB (or any multi-band) data
                    # round-trips exactly.
                    with rasterio.open(
                        out_path,
                        'w',
                        driver='GTiff',
                        height=window_height,
                        width=window_width,
                        count=data.shape[0],
                        dtype=data.dtype,
                        crs=src.crs,
                        transform=window_transform,
                        nodata=src.nodata,
                        compress='lzw'
                    ) as dst:
                        dst.write(data)
                        # Preserve per-band colour interpretation (RGB tagging).
                        try:
                            dst.colorinterp = src.colorinterp
                        except Exception:
                            pass

                    exported += 1

            except Exception as e:
                errors.append(
                    f"Error processing label {
                        label.id} from {image_path}: {e}")

        if cancelled:
            progress.close()
        else:
            progress.setValue(self.project.label_count)

        # Show results. A cancelled export says so, and how far it got: it
        # was reported as complete (2.11.7).
        if cancelled:
            msg = (f"Export cancelled: {exported} of {to_export} sub-images "
                   f"written to {output_dir} before it stopped")
        else:
            msg = f"Exported {exported} sub-images to {output_dir}"
        if rejected:
            msg += (f"\n\n{rejected} label(s) rejected in review were "
                    "left out.")
        if errors:
            msg += f"\n\n{len(errors)} errors occurred:\n" + \
                "\n".join(errors[:5])
            if len(errors) > 5:
                msg += f"\n... and {len(errors) - 5} more errors"
            QMessageBox.warning(
                self, "Export Cancelled" if cancelled else "Export Complete",
                msg)
        else:
            self.statusBar.showMessage(msg, 5000)
            QMessageBox.information(
                self, "Export Cancelled" if cancelled else "Export Complete",
                msg)

    def _add_geotiff(self):
        """Open file dialog to add a GeoTIFF image."""
        file_filter = "GeoTIFF (*.tif *.tiff);;All Files (*)"
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Image",
            recent.last_dir(recent.IMAGERY),
            file_filter
        )
        if file_paths:
            recent.remember_dir(recent.IMAGERY, file_paths[0])

        skipped = 0
        local_crs = 0
        for file_path in file_paths:
            # Check if already loaded
            if self.canvas.is_path_loaded(file_path):
                skipped += 1
                continue

            # Check if the file has a valid CRS
            has_crs = True
            local = False
            try:
                with rasterio.open(file_path) as src:
                    if src.crs is None:
                        has_crs = False
                    elif not crs_placeable(src.crs):
                        # A CRS with no path to the map: a plain picture.
                        has_crs = False
                        local = True
            except Exception:
                pass

            if has_crs:
                layer_id = self.canvas.add_layer(file_path)
                if layer_id:
                    self.layer_panel.add_layer(layer_id, file_path)
            else:
                layer_id = self.canvas.add_pixel_layer(file_path)
                if layer_id:
                    self.layer_panel.add_nongeo_layer(layer_id, file_path)
                    if local:
                        local_crs += 1

            if layer_id:
                # Track the loaded image with original dimensions and transform
                name = Path(file_path).stem
                width, height = self.canvas.get_layer_source_dimensions(
                    layer_id)
                affine, crs = self.canvas.get_layer_transform(layer_id)
                self.project.add_image(
                    file_path, name, "", width, height,
                    affine=affine, crs=crs)
                self._mark_unsaved()

        # A re-added image whose path is flagged in the project should show
        # up in the mirror section straight away.
        self._refresh_hard_negative_panel()

        if skipped > 0:
            self.statusBar.showMessage(
                f"Skipped {skipped} already loaded image(s)", 3000)
        if local_crs:
            self.statusBar.showMessage(
                (f"Skipped {skipped} already loaded image(s) - "
                 if skipped else "") + local_crs_notice(local_crs), 10000)

    def _add_directory(self):
        """Open directory dialog and load all supported images preserving directory structure.

        Uses async loading for better performance with large directories:
        - Files are discovered and tree structure is built immediately
        - Actual file loading happens in background
        - Layers default to hidden (unchecked) during import
        - User can start working while files continue loading
        """
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Directory with Images",
            recent.last_dir(recent.IMAGERY),
            QFileDialog.ShowDirsOnly
        )

        if not dir_path:
            return
        recent.remember_dir(recent.IMAGERY, dir_path)

        # Find all supported files recursively
        root_path = Path(dir_path)
        image_files, has_sidecars = scan_directory_images(root_path)

        if not image_files:
            self.statusBar.showMessage(
                "No supported image files found in directory", 5000)
            return

        # Check for large import - use async for better UX
        use_async = len(image_files) > 50

        if use_async:
            self._add_directory_async(root_path, image_files,
                                      assume_no_sidecars=not has_sidecars)
        else:
            self._add_directory_sync(root_path, image_files)

    def _add_directory_sync(self, root_path: Path, image_files: list):
        """Synchronous directory loading for smaller imports."""
        # Create root group for the selected directory
        root_group_name = root_path.name
        root_group = self.layer_panel.add_group(
            root_group_name, None, visible=False)

        # Build directory structure with groups under the root group
        group_cache: dict[Path, any] = {}
        nongeo_group_cache: dict[str, any] = {}

        def get_or_create_group(rel_dir: Path):
            """Return the panel group for a directory, creating parents as needed."""
            if rel_dir == Path("."):
                return root_group  # Files at root level go under the root group
            if rel_dir in group_cache:
                return group_cache[rel_dir]
            parent_group = get_or_create_group(rel_dir.parent)
            group = self.layer_panel.add_group(
                rel_dir.name, parent_group, visible=False)
            group_cache[rel_dir] = group
            return group

        def get_or_create_nongeo_group(name: str):
            """Return the cached non-geo panel group for a name, creating it once."""
            if name in nongeo_group_cache:
                return nongeo_group_cache[name]
            group = self.layer_panel.add_nongeo_group(name)
            nongeo_group_cache[name] = group
            return group

        # Create progress dialog
        progress = QProgressDialog(
            "Loading image files...",
            "Cancel",
            0,
            len(image_files),
            self
        )
        progress.setWindowTitle("Loading Images")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        loaded_count = 0
        local_crs = 0
        for i, file_path in enumerate(image_files):
            if progress.wasCanceled():
                break

            progress.setValue(i)
            progress.setLabelText(
                f"Loading {
                    file_path.name}...\n({
                    i +
                    1} of {
                    len(image_files)})")
            QApplication.processEvents()

            rel_path = file_path.relative_to(root_path)
            rel_dir = rel_path.parent
            parent_group = get_or_create_group(rel_dir)

            file_path_str = str(file_path)
            if self.canvas.is_path_loaded(file_path_str):
                continue

            # Check CRS to decide geo vs pixel-mode loading
            has_crs = True
            local = False
            try:
                with rasterio.open(file_path_str) as src:
                    if src.crs is None:
                        has_crs = False
                    elif not crs_placeable(src.crs):
                        # A CRS with no path to the map: a plain picture.
                        has_crs = False
                        local = True
            except Exception:
                pass

            rel_dir_str = str(rel_dir).replace(
                "\\", "/") if rel_dir != Path(".") else ""
            group_path_str = f"{root_group_name}/{rel_dir_str}" if rel_dir_str else root_group_name

            if has_crs:
                layer_id = self.canvas.add_layer(
                    file_path_str, visible=False)
                if layer_id:
                    self.layer_panel.add_layer(
                        layer_id, file_path_str, parent_group, visible=False)
                    self.canvas.set_layer_group(layer_id, group_path_str)
            else:
                layer_id = self.canvas.add_pixel_layer(
                    file_path_str, group_path=group_path_str, visible=False)
                if layer_id:
                    nongeo_parent = get_or_create_nongeo_group(
                        rel_dir.name if rel_dir != Path(".") else root_group_name)
                    self.layer_panel.add_nongeo_layer(
                        layer_id, file_path_str, nongeo_parent, visible=False)
                    if local:
                        local_crs += 1

            if layer_id:
                name = file_path.stem
                width, height = self.canvas.get_layer_source_dimensions(
                    layer_id)
                affine, crs = self.canvas.get_layer_transform(layer_id)
                self.project.add_image(
                    file_path_str, name, group_path_str, width, height,
                    affine=affine, crs=crs)
                self._mark_unsaved()
                loaded_count += 1

        progress.setValue(len(image_files))

        # Remove empty geo groups (e.g. directory had only non-geo files)
        self._remove_empty_groups(root_group)

        self.layer_panel.tree.collapseAll()

        if progress.wasCanceled():
            self.statusBar.showMessage(
                f"Loading cancelled. Loaded {loaded_count} of {
                    len(image_files)} image files", 5000)
        else:
            self.statusBar.showMessage(
                f"Loaded {loaded_count} of {
                    len(image_files)} image files", 5000)
        if local_crs:
            self.statusBar.showMessage(
                f"{self.statusBar.currentMessage()} - "
                f"{local_crs_notice(local_crs)}", 10000)

    def _add_directory_async(self, root_path: Path, image_files: list,
                             assume_no_sidecars: bool = False):
        """Asynchronous directory loading for large imports.

        Layers are added with lazy loading (only bounds read initially) and
        default to hidden. The tree updates progressively as files are discovered.
        """
        # Get root folder name for the group
        root_group_name = root_path.name

        # Prepare file list with group paths (prefixed with root folder name)
        files_with_groups = []
        for file_path in image_files:
            rel_path = file_path.relative_to(root_path)
            rel_dir = rel_path.parent
            rel_dir_str = str(rel_dir).replace(
                "\\", "/") if rel_dir != Path(".") else ""
            # Prefix with root group name
            group_path_str = f"{root_group_name}/{rel_dir_str}" if rel_dir_str else root_group_name
            files_with_groups.append((str(file_path), group_path_str))

        # Use the unified async loader with directory mode
        self._start_unified_async_loading(
            files_with_groups,
            mode="directory",
            progress_label="Loading dir",
            skip_project_add=False,  # Add images to project
            assume_no_sidecars=assume_no_sidecars,
        )

    def _start_unified_async_loading(self,
                                     files_with_groups: list[tuple[str,
                                                                   str]],
                                     mode: str = "directory",
                                     progress_label: str = "Loading",
                                     skip_project_add: bool = False,
                                     assume_no_sidecars: bool = False):
        """Unified async loading for both Open Project and Add Directory.

        Args:
            files_with_groups: List of (file_path, group_path) tuples
            mode: "directory" or "project" - controls completion behavior
            progress_label: Label shown in progress bar
            skip_project_add: If True, don't add images to project (they're already there)
        """
        # Only one loader at a time: starting a second while the first runs
        # (Locate Missing Images during a long project load) clobbered the
        # thread reference, and the first one's completion then wait()ed on
        # the SECOND, freezing the UI and tearing progress state down under
        # a live load.
        self._supersede_async_loading()

        # Store state for the async operation
        self._async_group_cache: dict[Path, any] = {}
        self._async_loaded_count = 0
        self._async_local_crs = 0
        self._async_total_files = len(files_with_groups)
        self._async_mode = mode
        self._async_skip_project_add = skip_project_add

        # Create and start the async loader
        self._async_loader = AsyncFileLoaderThread(self)
        self._async_loader.set_files(files_with_groups,
                                     assume_no_sidecars=assume_no_sidecars)

        # Connect signals
        self._async_loader.file_loaded.connect(self._on_async_file_loaded)
        self._async_loader.file_error.connect(self._on_async_file_error)
        self._async_loader.batch_complete.connect(
            self._on_async_batch_complete)
        self._async_loader.progress_update.connect(self._on_async_progress)

        # Show progress indicator and status
        self._show_progress(len(files_with_groups), progress_label)
        status_msg = f"Loading {len(files_with_groups)} files in background..."
        if mode == "directory":
            status_msg += " (layers hidden by default)"
        self.statusBar.showMessage(status_msg)

        # Start the UI update timer
        self._async_ui_timer.start()
        self._async_loader.start()

    def _supersede_async_loading(self):
        """Stop and forget any running file loader, and its queued work.

        Every path that abandons what is loading goes through here: a new
        project, an opened project, another directory import. Doing it in
        pieces was how files from a directory import kept arriving in the
        project the user had opened in the meantime - added to its tree
        AND written into it on the next save - and how a stale group cache
        reached a deleted QTreeWidgetItem.
        """
        self._async_ui_timer.stop()
        loader = self._async_loader
        if loader is not None:
            # Disconnected first: cancel() cannot un-queue signals already
            # emitted, and those slots would otherwise act on the loader
            # that is going away.
            #
            # ONE AT A TIME, and nothing here may raise. These were five
            # statements in a single try/except TypeError, and `cancelled`
            # is emitted but never connected - so its disconnect raised
            # every time, jumped to the except, and progress_update was
            # never reached. The outgoing loader stayed wired to the
            # window, was deleted, and then delivered into it: a second
            # directory import ended the process outright.
            for name in ("file_loaded", "file_error", "batch_complete",
                         "cancelled", "progress_update"):
                try:
                    getattr(loader, name).disconnect()
                except Exception as exc:      # noqa: BLE001
                    # Nothing connected (TypeError), or PyQt can no longer
                    # find the signal on a half-torn-down object. Either
                    # way this is tidying up, and tidying up must not cost
                    # the user their session.
                    debug(f"supersede: {name} not disconnected: "
                          f"{type(exc).__name__}: {exc}")
            try:
                loader.cancel()
                loader.wait()
                loader.deleteLater()
            except Exception as exc:          # noqa: BLE001
                debug(f"supersede: stopping the loader failed: "
                      f"{type(exc).__name__}: {exc}")
            self._async_loader = None
        self._async_pending_files.clear()
        self._async_group_cache = {}

    def _stale_loader_signal(self) -> bool:
        """True when a signal came from a loader that has been superseded."""
        sender = self.sender()
        return sender is not None and sender is not self._async_loader

    def _remove_empty_groups(self, item):
        """Recursively remove empty group items from the layer tree.

        A group is empty if it has no children after pruning.
        """
        if item is None:
            return
        # Process children bottom-up
        for i in range(item.childCount() - 1, -1, -1):
            child = item.child(i)
            if child.data(0, Qt.UserRole + 1) == "group":
                self._remove_empty_groups(child)
        # If this group is now childless, remove it
        if item.childCount() == 0:
            parent = item.parent()
            if parent:
                parent.removeChild(item)
            else:
                index = self.layer_panel.tree.indexOfTopLevelItem(item)
                if index >= 0:
                    self.layer_panel.tree.takeTopLevelItem(index)

    def _find_existing_group(self, name: str, parent):
        """An already-present group item with this name, or None.

        ``parent`` None means the tree's top level, matching add_group.
        """
        tree = self.layer_panel.tree
        if parent is None:
            children = [tree.topLevelItem(i)
                        for i in range(tree.topLevelItemCount())]
        else:
            children = [parent.child(i) for i in range(parent.childCount())]
        for item in children:
            if (item is not None
                    and item.data(0, QtCore_Qt.UserRole + 1) == "group"
                    and item.text(0) == name):
                return item
        return None

    def _get_or_create_group_async(self, group_path: str):
        """Get or create group hierarchy for async loading."""
        if not group_path:
            return None

        # Convert to Path for consistency
        rel_dir = Path(group_path.replace("/", "\\"))

        if rel_dir in self._async_group_cache:
            return self._async_group_cache[rel_dir]

        # Build path parts
        parts = group_path.split("/")
        parent = None
        current_path = ""

        for part in parts:
            current_path = f"{current_path}/{part}" if current_path else part
            current_key = Path(current_path.replace("/", "\\"))

            if current_key not in self._async_group_cache:
                # A relocation pass re-enters loading on a populated panel;
                # the cache alone would recreate groups the first pass made,
                # putting the relocated image in a duplicate tree.
                existing = self._find_existing_group(part, parent)
                if existing is not None:
                    self._async_group_cache[current_key] = existing
                else:
                    # Create group with visible=False for async imports
                    group = self.layer_panel.add_group(
                        part, parent, visible=False)
                    self._async_group_cache[current_key] = group
            parent = self._async_group_cache[current_key]

        return parent

    def _get_or_create_nongeo_group_async(self, group_path: str):
        """Get or create group hierarchy for non-georeferenced async loading.

        Uses the 'Non-Georeferenced' tree section in the layer panel.
        """
        nongeo_key = Path("__nongeo__")
        if nongeo_key not in self._async_group_cache:
            nongeo_root = self.layer_panel.get_or_create_nongeo_root()
            self._async_group_cache[nongeo_key] = nongeo_root

        if not group_path:
            return self._async_group_cache[nongeo_key]

        # Build sub-groups under the non-geo root
        parts = group_path.split("/")
        parent = self._async_group_cache[nongeo_key]
        current_path = "__nongeo__"

        for part in parts:
            current_path = f"{current_path}/{part}"
            current_key = Path(current_path.replace("/", "\\"))

            if current_key not in self._async_group_cache:
                group = self.layer_panel.add_nongeo_group(part, parent, visible=False)
                self._async_group_cache[current_key] = group
            parent = self._async_group_cache[current_key]

        return parent

    def _on_async_file_loaded(self, file_path: str, layer_data: dict):
        """Handle a file being loaded asynchronously.

        Queues the file for processing - actual tree updates happen via timer
        to avoid reentrancy issues when user interacts with UI during loading.
        """
        if self._stale_loader_signal():
            return
        if self.canvas.is_path_loaded(file_path):
            return

        # Queue the file for processing
        self._async_pending_files.append((file_path, layer_data))

    def _process_pending_async_files(self):
        """Process queued async files and update UI.

        Called by timer to safely update the tree without reentrancy issues.
        Handles both directory import and project loading modes.
        """
        if not self._async_pending_files:
            return

        # Time-budgeted slice: process files until a UI-friendly deadline,
        # measured around the REAL work. The old fixed batch of 5 per 100ms
        # tick capped intake at 50 files/second - a 17k-image project spent
        # minutes waiting on that ceiling alone.
        deadline = time.perf_counter() + 0.030
        processed_any = False

        # Use batch mode to suppress tree updates during batch processing
        self.layer_panel.begin_batch_update()

        try:
            while self._async_pending_files and (
                    not processed_any or time.perf_counter() < deadline):
                file_path, layer_data = self._async_pending_files.popleft()
                processed_any = True
                if self.canvas.is_path_loaded(file_path):
                    continue

                group_path = layer_data['group_path']
                is_geo = layer_data.get('geo', True)

                if is_geo:
                    parent_group = self._get_or_create_group_async(group_path)

                    # Add georeferenced layer with lazy loading
                    # The worker already opened this file and shipped its
                    # header; passing it along means no rasterio open runs on
                    # the UI thread for the whole import.
                    layer_id = self.canvas.add_layer(
                        file_path, lazy=True, visible=False,
                        metadata=layer_data)
                    if layer_id:
                        self.layer_panel.add_layer(
                            layer_id, file_path, parent_group, visible=False)
                        self.canvas.set_layer_group(layer_id, group_path)
                else:
                    # Non-georeferenced: add to pixel zone
                    parent_group = self._get_or_create_nongeo_group_async(group_path)

                    layer_id = self.canvas.add_pixel_layer(
                        file_path, group_path=group_path, lazy=True,
                        visible=False, metadata=layer_data)
                    if layer_id:
                        self.layer_panel.add_nongeo_layer(
                            layer_id, file_path, parent_group, visible=False)
                        if layer_data.get('local_crs'):
                            self._async_local_crs += 1

                if layer_id:
                    # Track in project with original dimensions (skip for
                    # project loading)
                    if not self._async_skip_project_add:
                        name = Path(file_path).stem
                        width, height = self.canvas.get_layer_source_dimensions(
                            layer_id)
                        affine, crs = self.canvas.get_layer_transform(layer_id)
                        self.project.add_image(
                            file_path, name, group_path, width, height,
                            affine=affine, crs=crs)
                        self._mark_unsaved()
                    else:
                        # Project mode reached the worker because this
                        # entry's stored metadata was incomplete (an older
                        # project). Backfill it from the header the worker
                        # just read, so the next save makes this image load
                        # with zero file I/O.
                        image = self.project.images.get(file_path)
                        if image is not None:
                            if not image.original_width:
                                w, h = self.canvas.get_layer_source_dimensions(
                                    layer_id)
                                image.original_width = int(w or 0)
                                image.original_height = int(h or 0)
                            if image.affine_coeffs is None:
                                affine, crs = self.canvas.get_layer_transform(
                                    layer_id)
                                if affine is not None and crs is not None:
                                    image.set_affine(affine, crs)

                    self._async_loaded_count += 1
        finally:
            self.layer_panel.end_batch_update()

    def _on_async_file_error(self, file_path: str, error: str):
        """Handle a file failing to load."""
        if self._stale_loader_signal():
            return
        name = os.path.basename(file_path)
        debug(f"failed to load {file_path}: {error}")
        self.statusBar.showMessage(f"Failed to load {name}: {error}", 8000)

    def _on_async_progress(self, processed: int, total: int):
        """Handle progress updates during async loading."""
        if self._stale_loader_signal():
            return
        self._update_progress(processed)
        self.statusBar.showMessage(
            f"Loading files: {processed}/{total} ({
                self._async_loaded_count} added)..."
        )

    def _on_async_batch_complete(self, loaded: int, errors: int):
        """Handle async loading completion for both directory and project modes."""
        if self._stale_loader_signal():
            # A superseded loader finishing is not this load finishing:
            # acting on it stopped the live load's timer and wait()ed on
            # the live loader, freezing the window for its whole batch.
            return
        # Stop the UI update timer
        self._async_ui_timer.stop()

        # Process any remaining pending files with progress events
        while self._async_pending_files:
            self._process_pending_async_files()
            QApplication.processEvents()  # Keep UI responsive during final batch

        # Hide progress indicator
        self._hide_progress()

        # Collapse all groups (user expands as needed)
        self.layer_panel.tree.collapseAll()

        # Clean up loader
        if hasattr(self, '_async_loader') and self._async_loader is not None:
            self._async_loader.wait()  # Ensure thread is finished
            self._async_loader.deleteLater()
            self._async_loader = None

        # Call mode-specific completion handler
        if self._async_mode == "project":
            self._finish_async_loading_project(errors)
        else:
            self._finish_async_loading_directory(errors)

    def _finish_async_loading_directory(self, errors: int = 0):
        """Complete directory loading after all files are processed."""
        # Remove empty geo groups (e.g. directory had only non-geo files)
        if hasattr(self, '_async_group_cache'):
            for item in self._async_group_cache.values():
                self._remove_empty_groups(item)

        self._refresh_hard_negative_panel()
        msg = f"Loaded {self._async_loaded_count} GeoTIFF files"
        if errors > 0:
            msg += f" ({errors} errors)"
        msg += ". Check layers to display."
        if self._async_local_crs:
            msg += f" {local_crs_notice(self._async_local_crs)}."
        self.statusBar.showMessage(msg, 10000)

    def _finish_async_loading_project(self, errors: int = 0):
        """Complete project loading after all images are processed."""
        # Update UI for project
        self._update_class_combo()
        self._refresh_label_markers()
        self._refresh_waypoints()
        self._refresh_hard_negative_panel()
        self._reseat_open_editors()

        # Update window title (handle recovery case where _project_path is None)
        if self._project_path:
            self._apply_title(f"{app_title()} - {self._project_path.name}")
        else:
            self._apply_title(f"{app_title()} - Recovered Session (unsaved)")

        # Build status message
        msg = f"Opened project with {self.project.label_count} labels"
        if errors > 0:
            msg += f" ({errors} load errors)"
        self.statusBar.showMessage(msg, 3000)

        # Missing images: offer to find them rather than only reporting
        # them - a project shared from another machine usually has ALL of
        # them somewhere on this one, just under different paths.
        if self._async_missing_files:
            known = self._async_missing_files
            self._async_missing_files = []  # consumed; recomputed on demand
            self._offer_relocation(known)
        # Files cropped since they were labelled: a look at the headers
        # of the labelled images, off the UI thread (2.8.6).
        self._size_check.start(self.project)

    def _missing_project_images(self, known_paths: list | None = None) -> list:
        """The ImageData entries whose recorded paths do not exist.

        ``known_paths`` skips the sweep when the caller has just done one.
        """
        if known_paths is not None:
            wanted = set(known_paths)
            return [img for img in self.project.images.values()
                    if img.path in wanted]
        return [img for img in self.project.images.values()
                if not os.path.exists(img.path)]

    def _offer_missing_removal(self, known_paths: list | None = None):
        """File > Remove Missing Images: choose which to take out.

        An image that was not found, and that the user did not go looking
        for, stays in the project with every label that was on it - in
        each save and each ground truth export - and has no row in the
        layer tree to remove it from. Asked for 2026-10-01.

        Only images with no layer on the canvas are offered. One whose
        file vanished while it was open still has its row, and is removed
        there like any other.
        """
        missing = self._missing_project_images(known_paths)
        still_open = [img for img in missing
                      if self.canvas.is_path_loaded(img.path)]
        candidates = [img for img in missing
                      if not self.canvas.is_path_loaded(img.path)]
        if not candidates:
            QMessageBox.information(
                self, "Remove Missing Images",
                (f"The {len(still_open)} image(s) whose files have gone are "
                 "still open in the layer panel - remove them there.")
                if still_open else
                "Every image path in this project resolves on this machine.")
            return
        dialog = RemoveMissingImagesDialog(
            candidates, len(self.project.images), self)
        if not dialog.exec_():
            return
        self._remove_missing_images(dialog.chosen_paths())

    def _remove_missing_images(self, paths: list) -> tuple:
        """Take these images and their labels out of the project, as one
        undo step; (images, labels) removed.

        Undoable, unlike removing a layer: nothing was on the canvas, so
        putting the entries and their labels back is the whole of it - and
        missing is not the same as gone. A drive that was not connected
        makes every image on it missing, and the labels must not be one
        confirmed dialog from lost.
        """
        images = [self.project.images[path] for path in paths
                  if path in self.project.images
                  and not self.canvas.is_path_loaded(path)]
        if not images:
            return 0, 0
        label_ids = [label.id for image in images for label in image.labels]
        with self._recorded("Remove missing images", labels=label_ids,
                            images=[image.path for image in images]):
            for image in images:
                for label in image.labels:
                    self.canvas.remove_label_marker(label.id)
                self.project.remove_image(image.path)
        self._mark_unsaved()
        self._after_project_removal(len(images), len(label_ids))
        self.statusBar.showMessage(
            f"Removed {len(images)} missing image(s) and {len(label_ids)} "
            "label(s) from the project - Ctrl+Z brings them back", 8000)
        return len(images), len(label_ids)

    # -- labels on imagery cropped since it was labelled (2.8.6) --------

    def _on_sizes_checked(self, paths, labelled_only: bool = True):
        """The look at the images' headers found some whose file is not
        what the project recorded - another size, or the same size
        somewhere else (2.10.2): the labelled ones, after a project
        opens (an offer); or every image, after an accepted re-seat (the
        rest brought up to date quietly, 2.8.9)."""
        if not paths:
            if not labelled_only:
                self.statusBar.showMessage(
                    "Every other image matches the project's record", 6000)
            return
        labelled = [p for p in paths
                    if self.project.images.get(p) is not None
                    and self.project.images[p].labels]
        if not labelled or not labelled_only:
            # Nothing to move, or the sweep after an accepted re-seat:
            # the records brought up to date with the files, said on the
            # status bar, no question (2.8.8).
            rest = [p for p in paths if p not in labelled]
            if rest:
                self._reseat_images(rest, quiet=True)
            return
        n, k = len(paths), len(labelled)
        # What Yes would do, by how much where a look at a few of the
        # files can say (hunt M3, 2.10.2: see reseat.offer_question).
        looked = [] if k > reseat.OFFER_LOOKS else [
            reseat.plan(self.project.images[p], reseat.read_header(p))
            for p in labelled]
        if not self._confirm_reseat(reseat.offer_question(n, k, looked)):
            self.statusBar.showMessage(
                "Labels not re-seated - File > Re-seat Labels to "
                "Imagery... any time", 8000)
            return
        self._reseat_images(paths)
        # A set of files cropped together: every other image's record
        # brought up to date too, off the UI thread (2.8.9), so a project
        # saved afterwards matches the files throughout.
        self.statusBar.showMessage(
            "Checking every image against the project's record...", 10000)
        self._size_check.start(self.project, labelled_only=False)

    def _on_layer_read(self, path: str):
        """A layer has read its file (2.8.8): an unlabelled image whose
        record differs from the file has it brought up to date -
        nothing to move, nothing asked. A labelled one is the offer's
        after opening, or the command's."""
        image = self.project.images.get(path)
        layer_id = self.canvas._path_to_layer.get(path)
        if (image is None or layer_id is None or image.labels
                or not image.original_width):
            return
        width, height = self.canvas.get_layer_source_dimensions(layer_id)
        # The size, and where the file lies (hunt M3, 2.10.2) - from what
        # the layer holds of the file it has just read, nothing opened.
        # Left with its old record, an image labelled after this would
        # have those labels moved off their objects by the next re-seat.
        if not width or reseat.matches_record(image, reseat.header_of(
                width, height, *self.canvas.get_layer_transform(layer_id))):
            return
        self._reseat_images([path], quiet=True)

    def _confirm_reseat(self, text: str) -> bool:
        """A question before labels move; a method so tests answer it."""
        answer = QMessageBox.question(
            self, "Re-seat Labels to Imagery", text,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        return answer == QMessageBox.Yes

    def _say_reseat(self, text: str, headline: str = ""):
        """The report, in a window that scrolls and fits the screen."""
        dialog = reseat.ReportDialog("Re-seat Labels to Imagery",
                                    headline, text, self)
        dialog.exec_()

    def _reseat_labels(self):
        """File > Re-seat Labels to Imagery...: every image with a
        recorded size (an unlabelled one has its record checked)."""
        paths = [img.path for img in self.project.images.values()
                 if img.original_width]
        if not paths:
            self._say_reseat("No images to check.")
            return
        self._reseat_images(paths)

    def _reseat_images(self, paths: list, quiet: bool = False) -> list:
        """Labels put right on imagery whose files changed size
        (app/reseat.py): a crop's whole-pixel shift straight away, a
        regrid after a question naming the masks it loses; an image
        without labels has its record updated, nothing to move; one
        undo step; a report (``quiet``: the status bar only). Returns
        the plans."""
        plans = []
        many = len(paths) > 20
        if many:
            self._show_progress(len(paths), "Reading image headers")
        for i, path in enumerate(paths):
            image = self.project.images.get(path)
            if image is None:
                continue
            plans.append((image, reseat.plan(image, reseat.read_header(path))))
            if many and i % 20 == 0:
                self._update_progress(i)
                QApplication.processEvents()
        if many:
            self._hide_progress()
        # The question is for labels and masks; an unlabelled image's
        # record follows the file without one.
        regrids = [p for _img, p in plans
                   if p.kind == reseat.REGRID and (p.moves or p.dropped)]
        if regrids and not self._confirm_reseat(
                reseat.regrid_question(regrids)):
            for p in regrids:
                p.decline()
        applying = [(img, p) for img, p in plans if p.changes()]
        if applying:
            label_ids = [lab.id for img, _p in applying for lab in img.labels]
            if label_ids:
                with self._recorded("Re-seat labels", labels=label_ids,
                                    images=[img.path for img, _p in applying],
                                    lists=("model_review",)):
                    for img, p in applying:
                        reseat.apply(self.project, p)
            else:
                # Records only - unlabelled images brought up to date, as
                # a layer's first read does (2.8.8): nothing the user did,
                # so not a step for Ctrl+Z to undo in place of their edit,
                # and no marker moved (audit 2026-10-28 M7, 2.9.15).
                for img, p in applying:
                    reseat.apply(self.project, p)
            self._mark_unsaved()
            for img, p in applying:
                layer_id = self.canvas._path_to_layer.get(img.path)
                if layer_id is None or p.header is None:
                    continue
                # A layer that has read its file already is right as it is.
                if self.canvas.get_layer_source_dimensions(layer_id) != (
                        p.header.width, p.header.height):
                    self.canvas.refresh_layer_from_file(layer_id)
            if label_ids:
                self._refresh_label_markers()
                self._schedule_refresh("labeled", "snippets")
                self._reseat_open_editors()
            self._recovery_soon_timer.start()
        only = [p for _img, p in plans]
        self.statusBar.showMessage(reseat.summary(only), 10000)
        # Quiet or not, an image that could not be re-seated is explained
        # in front of the user (2.8.10).
        if not quiet or any(p.kind == reseat.UNKNOWN for p in only):
            self._say_reseat(reseat.report(only), reseat.summary(only))
        return only

    def _offer_relocation(self, known_paths: list | None = None):
        """Show the relocation dialog for whatever is currently missing.

        ``known_paths`` is the sweep the project open already did. The menu
        action passes nothing and gets a fresh look, which is right - the
        user may have plugged the drive in since.
        """
        missing = self._missing_project_images(known_paths)
        if not missing:
            QMessageBox.information(
                self, "Locate Missing Images",
                "Every image path in this project resolves on this machine.")
            return
        dialog = RelocateImagesDialog(missing, self)
        if not dialog.exec_():
            if dialog.remove_requested:
                self._offer_missing_removal([img.path for img in missing])
            return
        applied, refused = 0, 0
        for res in dialog.found_resolutions():
            old_path = res.old_path
            if self.canvas.is_path_loaded(old_path):
                # Loaded-but-missing: the file vanished after it was loaded.
                # Drop the stale layer so the reload builds a fresh one keyed
                # by the new path instead of stranding the old.
                layer_id = self.canvas._path_to_layer.get(old_path)
                if layer_id is not None:
                    self.canvas.remove_layer(layer_id)
            if self.project.relocate_image(
                    old_path, os.path.abspath(res.new_path)):
                applied += 1
                self._mark_unsaved()
            else:
                refused += 1
        if applied:
            # Steps name an image by its old path, and its labels are
            # still in the project under the new one: nothing a step holds
            # can be put back in the right place, so the history starts
            # again - once, before the load below relocates what it finds
            # beside the project file (hunt H3, 2.10.2; forgetting the old
            # path's steps left the others stale).
            self._history.clear()
        if not applied and not refused:
            return
        note = f" ({refused} could not be applied)" if refused else ""
        self.statusBar.showMessage(
            f"Relocated {applied} image(s){note} - save the project to keep "
            "the new paths", 8000)
        if not applied:
            return
        # Load the newly found images through the normal project pipeline;
        # already-loaded paths are skipped by the loader, and any still-
        # missing images simply come around again.
        self._show_progress(applied, "Loading relocated images")
        self._start_project_image_loading()

    def _on_batch_visibility_started(self, total: int):
        """Handle start of batch visibility change (e.g., group toggle)."""
        self._show_progress(total, "Toggling")

    # ── Group location tag ───────────────────────────────────────────

    def _images_in_group(self, group_path: str) -> list:
        """The project's images in ``group_path``, sub-groups included."""
        prefix = group_path + "/"
        return [img for img in self.project.images.values()
                if img.group == group_path or img.group.startswith(prefix)]

    def _on_group_location_edit(self, group_path: str,
                                file_paths: "list | None" = None):
        """Right-click a group > Set Location...: tag every image in it.

        The tag is stored per image (so it survives regrouping) but edited
        per group, which is how users think of it - "these geotiffs are the
        New York Area". Prefilled with the group's current tag when the
        images agree on one; an empty entry clears the tag.
        """
        images = self._images_in_group(group_path)
        if not images and file_paths:
            # A non-georeferenced group's tree path ("Non-Georeferenced/
            # tileA") is not its project group (the import path), so the
            # string match finds nothing there. The layers under the group
            # name their images directly.
            images = [img for img in (self.project.images.get(p)
                                      for p in file_paths)
                      if img is not None]
        if not images:
            QMessageBox.information(
                self, "Set Location",
                f'No project images in "{group_path}" - the location tag '
                "lives on the project's images, so label or save the "
                "project with this group first.")
            return
        current = {img.location for img in images}
        prefill = next(iter(current)) if len(current) == 1 else ""
        location, accepted = QInputDialog.getText(
            self, "Set Location",
            f'Location for the {len(images)} image(s) in "{group_path}"\n'
            "(applied to every image, sub-groups included; empty clears):",
            text=prefill)
        if not accepted:
            return
        location = location.strip()
        # One undo step (2.9.15): set by plain assignment, the tag was
        # not in the history at all, and undoing an older image step
        # wrote the older record back over it.
        with self._recorded("Set location",
                            images=[img.path for img in images]):
            for img in images:
                img.location = location
        self._mark_unsaved()
        self.statusBar.showMessage(
            (f'Tagged {len(images)} image(s) in "{group_path}" as '
             f'"{location}"' if location else
             f'Cleared the location of {len(images)} image(s) in '
             f'"{group_path}"'), 5000)

    # ── Group memory management ──────────────────────────────────────

    def _on_group_preload_requested(self, layer_ids: list[str]):
        """Preload all layers in a group into memory (full reproject)."""
        layers = []
        for lid in layer_ids:
            layer = self.canvas.get_layer(lid)
            if layer and not layer.is_fully_loaded():
                # Pass only load parameters - never the live layer, which
                # the worker must not touch off the UI thread. The header
                # goes with them so the worker's throwaway layer does not
                # re-read the file just to find its bounds.
                layers.append((lid, layer.file_path, layer.geo,
                               layer.header_metadata()))

        if not layers:
            QMessageBox.information(self, "Preload Group",
                                   "All layers in this group are already loaded.")
            return

        self._start_group_memory_worker(layers, "Preloading")

    def _on_group_free_requested(self, layer_ids: list[str]):
        """Free pixel data for all layers in a group."""
        layers = []
        for lid in layer_ids:
            layer = self.canvas.get_layer(lid)
            if layer and layer.is_fully_loaded():
                layers.append((lid, layer))

        if not layers:
            QMessageBox.information(self, "Free Group",
                                   "No loaded layers to free in this group.")
            return

        # Cancel any in-flight load and remove on-screen tiles before
        # freeing, or a refine already reading would reallocate the data
        # moments after the user freed it.
        for lid, layer in layers:
            self.canvas.free_layer_data(lid)

        QMessageBox.information(
            self, "Free Group",
            f"Freed pixel data for {len(layers)} layer(s).")

    def _start_group_memory_worker(self, layers, label):
        """Launch the preload worker with a progress dialog.

        The worker computes each layer's pixel data off-thread and emits it via
        ``layer_ready``; results are applied to the live layers on the main
        thread by ``_on_preload_layer_ready``. All worker signals connect to
        bound-method slots (not lambdas): because the worker lives on another
        thread, those connect as QueuedConnection and run on the UI thread,
        which is what keeps the shared layer state off the worker thread.
        """
        total = len(layers)

        dlg = QProgressDialog(f"{label} 0/{total}...", "Cancel", 0, total, self)
        dlg.setWindowTitle(label)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        thread = QThread(self)
        worker = GroupMemoryWorker(layers)
        worker.moveToThread(thread)

        # Store references so they aren't garbage-collected and so the
        # main-thread slots can reach the dialog/thread.
        self._group_mem_thread = thread
        self._group_mem_worker = worker
        self._group_mem_dialog = dlg
        self._group_mem_total = total
        self._group_mem_errors = []
        self._group_mem_label = label

        worker.progress.connect(self._on_preload_progress)
        worker.layer_ready.connect(self._on_preload_layer_ready)
        worker.finished.connect(self._on_preload_finished)
        worker.error.connect(self._on_preload_error)
        thread.started.connect(worker.process)
        thread.finished.connect(self._on_preload_thread_finished)

        # DirectConnection: the worker lives on another thread that is
        # inside process() for the whole run, so a queued cancel() would
        # only be delivered once the work it was meant to stop had
        # finished. cancel() only sets a bool, which is safe to do from
        # the UI thread; the worker reads it between layers.
        dlg.canceled.connect(worker.cancel, Qt.DirectConnection)
        dlg.canceled.connect(thread.quit)

        thread.start()

    def _on_preload_progress(self, current: int, total: int):
        """Update the preload progress dialog (runs on the main thread)."""
        if self._group_mem_dialog is not None:
            self._group_mem_dialog.setLabelText(
                f"{self._group_mem_label} {current}/{total}...")
            self._group_mem_dialog.setValue(current)

    def _on_preload_layer_ready(self, layer_id: str, result: dict):
        """Apply off-thread-computed pixel data to the live layer (main thread).

        Delivered via QueuedConnection, so the mutation of the live TiledLayer
        happens on the UI thread and can never race the renderer.
        """
        layer = self.canvas.get_layer(layer_id)
        if layer is None:
            return
        if layer._loading_level is not None:
            # The canvas is mid-load for this layer (the user zoomed or made
            # it visible while the preload ran). Cancel it rather than throw
            # this result away: the in-flight load can die without delivering
            # (culled, hidden, trimmed), which left the layer with nothing at
            # all despite the preload dialog reporting it loaded. The
            # scheduler below re-chases the zoom's own level if it differs.
            self.canvas._cancel_layer_load(layer)
        layer.apply_level_result(result)
        # Tiles rendered from the previous array are stale the moment the new
        # one lands; rebuild visible layers now rather than leaving mixed
        # generations on screen until the whole group finishes.
        if layer.visible:
            self.canvas._clear_layer_tiles(layer)
            self.canvas._rebuild_layer_tiles(layer)
        self.canvas._schedule_tile_update()

    def _on_preload_finished(self):
        """Complete the dialog and stop the worker thread (main thread)."""
        if self._group_mem_dialog is not None:
            self._group_mem_dialog.setValue(self._group_mem_total)
        if self._group_mem_thread is not None:
            self._group_mem_thread.quit()
        # The dialog runs to "N/N" whatever happened - the worker reports
        # progress for failed layers too - so a group with missing files
        # looked like a complete success. Say what did not load.
        failed = len(self._group_mem_errors)
        if failed:
            names = ", ".join(
                Path(self.canvas.get_layer_file_path(lid) or lid).name
                for lid, _msg in self._group_mem_errors[:3])
            if failed > 3:
                names += f" and {failed - 3} more"
            self.statusBar.showMessage(
                f"{self._group_mem_total - failed} of "
                f"{self._group_mem_total} layers preloaded - "
                f"{failed} failed ({names})", 10000)

    def _on_preload_thread_finished(self):
        """Refresh tiles for now-loaded layers and drop worker refs (main thread)."""
        self.canvas._update_visible_tiles()
        self._group_mem_thread = None
        self._group_mem_worker = None
        self._group_mem_dialog = None

    def _on_preload_error(self, layer_id: str, msg: str):
        """Record a per-layer preload failure so the total can report it."""
        debug(f"group preload error on {layer_id}: {msg}")
        self._group_mem_errors.append((layer_id, msg))

    def _show_progress(self, maximum: int, label: str = "Loading"):
        """Show the progress indicator with a maximum value."""
        self.progress_indicator.setMaximum(maximum)
        self.progress_indicator.setValue(0)
        self.progress_indicator.setFormat(f"{label}: %p% (%v/%m)")
        self.progress_indicator.show()

    def _update_progress(self, value: int):
        """Update the progress indicator value."""
        self.progress_indicator.setValue(value)

    def _hide_progress(self):
        """Hide the progress indicator."""
        self.progress_indicator.hide()
        self.progress_indicator.setValue(0)

    def _update_coordinates(self, x: float, y: float,
                            layer_name: str, group_path: str,
                            is_pixel: bool = False):
        """Update the coordinate display in the status bar."""
        self._coord_text = self._coordinate_text(x, y, layer_name,
                                                 group_path, is_pixel)
        self._show_coords()

    def _show_coords(self):
        """The status bar's readout: where the cursor is, and what is
        under it once that has been read."""
        text = html.escape(self._coord_text)
        if self._value_text:
            text += "&nbsp;&nbsp;|&nbsp;&nbsp;" + self._value_text
        self.coord_label.setText(text)

    # View > Label Markers (2.9.2)
    _MARKERS_KEY = "view/label_markers"

    def _marker_mode_wanted(self) -> str:
        value = str(settings_scope.settings().value(self._MARKERS_KEY,
                                                    MARKERS_EVERY))
        return value if value in MARKER_MODES else MARKERS_EVERY

    def _set_marker_mode(self, mode: str):
        if mode not in MARKER_MODES:
            return
        settings_scope.settings().setValue(self._MARKERS_KEY, mode)
        self.canvas.set_marker_mode(mode)
        for action in self.marker_actions.actions():
            if action.data() == mode and not action.isChecked():
                action.setChecked(True)

    # View > Hover Snippet (app/hover_snippet, 2.9.2)

    def _set_hover_px(self, size: int):
        hover_snippet.set_hover_px(int(size))
        self.canvas.set_hover_enabled(size > 0)
        self.canvas.end_hover()         # the one up is the old size
        for action in self.hover_actions.actions():
            if action.data() == size and not action.isChecked():
                action.setChecked(True)

    def _set_hover_north_up(self, on: bool):
        """View > Hover Snippet > Oriented as on the map (2.9.16)."""
        hover_snippet.set_north_up(bool(on))
        self.canvas.end_hover()         # the one up is the other look
        if self._hover_loader is not None:
            # The reads in flight are for the other look, and the cache
            # holds that look: dropped, and keyed apart from now on. The
            # loader stays: shutting it waited out a read in flight on
            # the UI thread, up to 5 s on a slow share (2.9.17).
            self._hover_loader.cancel_all()
            self._hover_loader.set_cache_salt(hover_snippet.oriented())

    def _on_label_hover(self, label_id: int, _image_path: str):
        """The canvas: Ctrl held, the mouse at rest on this label."""
        size = hover_snippet.hover_px()
        image, label = self.project.get_label_by_id(label_id)
        if size <= 0 or label is None:
            return
        if self._hover_loader is None:
            # Turned the way the map shows the image, unless the View
            # menu says the file's framing (2.9.16): the reader decides
            # at each read, the cache is keyed by the look.
            self._hover_loader = SnippetLoader(
                self, reader=hover_snippet.read_hover_snippet)
            self._hover_loader.set_cache_salt(hover_snippet.oriented())
            self._hover_loader.ready.connect(self._on_hover_snippet)
        if self._hover_popup is None:
            self._hover_popup = hover_snippet.HoverSnippet(self)
        self._hover_wanted = label_id
        self._hover_loader.request(label_id, image.path, label.pixel_x,
                                   label.pixel_y, size)

    def _on_hover_snippet(self, key, arr):
        if key != self._hover_wanted or arr is None:
            return
        image, label = self.project.get_label_by_id(key)
        if label is None:
            return
        caption = f"{label.class_name} on {image.name}"
        affine = image.get_affine()
        # ...when there is a map to turn to: a file with a CRS but no
        # transform is read as it lies (2.9.17).
        if (hover_snippet.oriented() and affine is not None
                and not affine.is_identity
                and (image.crs_epsg is not None or bool(image.crs_wkt))):
            caption += "  \N{MIDDLE DOT}  as on the map"
        if label.description:
            caption += f"\n{label.description}"
        self._hover_popup.show_at(QCursor.pos(), arr, caption, key)

    def _on_label_hover_ended(self):
        self._hover_wanted = None
        if self._hover_popup is not None:
            self._hover_popup.hide()

    _PIXEL_VALUES_KEY = "view/pixel_values"

    def _pixel_values_wanted(self) -> bool:
        value = settings_scope.settings().value(self._PIXEL_VALUES_KEY, True)
        return str(value).lower() in ("true", "1")

    def _on_pixel_values_toggled(self, checked: bool):
        settings_scope.settings().setValue(self._PIXEL_VALUES_KEY,
                                           bool(checked))
        if not checked:
            self._value_probe.clear()
            self._value_text = ""
            self._show_coords()

    def _on_cursor_probe(self, image_path: str, x: float, y: float,
                         is_pixel: bool):
        """The cursor moved: read the pixel under it, off the UI thread
        (2.8.1). Over no image, or with the readout switched off, the
        value goes and the coordinates stay."""
        if not image_path or not self.value_action.isChecked():
            self._value_probe.clear()
            if self._value_text:
                self._value_text = ""
                self._show_coords()
            return
        self._value_probe.request(image_path, x, y, is_pixel)

    def _on_value_probed(self, probe):
        self._value_text = probe.text() if probe is not None else ""
        self._show_coords()

    def _coordinate_text(self, x: float, y: float, layer_name: str,
                         group_path: str, is_pixel: bool = False) -> str:
        """Where the cursor is, as the status bar says it."""
        if layer_name:
            # Build display name with group path if present
            if group_path:
                display_name = f"{group_path}/{layer_name.lstrip('~')}"
            else:
                display_name = layer_name.lstrip('~')

            if is_pixel:
                # Non-georeferenced image: show pixel coordinates
                return (
                    f"Pixel: ({x:.1f}, {y:.1f})  |  Image: {display_name}")
            elif layer_name.startswith("~"):
                # Layer name prefixed with ~ means "closest to"
                return (
                    f"Lon: {
                        x:.6f}°  Lat: {
                        y:.6f}°  |  Nearest: {display_name}")
            else:
                return (
                    f"Lon: {
                        x:.6f}°  Lat: {
                        y:.6f}°  |  Image: {display_name}")
        else:
            if is_pixel:
                return (f"Pixel: ({x:.1f}, {y:.1f})")
            else:
                return (f"Lon: {x:.6f}°  Lat: {y:.6f}°")

    def _on_hard_negative_toggled(self, layer_id: str):
        """Flip an image's hard-negative-source flag.

        Reached from the canvas context menu and from the mirror panel's
        "Remove hard negative flag" (its entries are always flagged, so a
        flip there is an unflag). The project owns the flag; the canvas set
        and the panel are both refreshed from it afterwards.
        """
        file_path = self.canvas.get_layer_file_path(layer_id)
        if not file_path:
            return
        with self._recorded("Flag hard negative", images=[file_path]):
            img = self.project.images.get(file_path)
            if img is None:
                # A never-labelled image has no project entry yet; create one the
                # same way loading an image does, so the flag has somewhere to
                # live and survives save/load.
                name = Path(file_path).stem
                width, height = self.canvas.get_layer_source_dimensions(layer_id)
                affine, crs = self.canvas.get_layer_transform(layer_id)
                # In the group the layer is actually in - "" filed a flagged
                # image at the project root, where Set Location could not find
                # it and a reload put it back in the wrong place.
                group = self.canvas.get_layer_group(layer_id) or ""
                img = self.project.add_image(
                    file_path, name, group, width, height, affine=affine,
                    crs=crs)
            img.hard_negative_source = not img.hard_negative_source
        self._mark_unsaved()
        self._refresh_hard_negative_panel()
        self.statusBar.showMessage(
            f"'{img.name}' "
            f"{'flagged as' if img.hard_negative_source else 'no longer'} "
            f"a hard negative source", 4000)

    def _refresh_hard_negative_panel(self):
        """Rebuild the mirror section and the canvas's menu state.

        Entries are the project's flagged images joined against the loaded
        layers - a flagged image whose layer is not loaded keeps its flag in
        the project but has nothing to show or export right now.
        """
        entries = []
        for info in self.canvas.get_layer_infos():
            path = info["file_path"]
            img = self.project.images.get(path)
            flagged = bool(img is not None and img.hard_negative_source)
            self.canvas.set_hard_negative_flag(path, flagged)
            if flagged:
                entries.append({
                    "layer_id": info["layer_id"],
                    "file_path": path,
                    "name": info.get("name") or Path(path).stem,
                    "group": info.get("group_path", ""),
                    "visible": bool(info.get("visible")),
                })
        self.layer_panel.refresh_hard_negatives(entries)

    def _on_layer_group_changed(self, layer_id: str, group_path: str):
        """Handle layer group change - update both canvas and project."""
        # Update canvas
        self.canvas.set_layer_group(layer_id, group_path)

        # Update project
        file_path = self.canvas.get_layer_file_path(layer_id)
        if file_path:
            self.project.update_image_group(file_path, group_path)
            self._mark_unsaved()

    def _on_groups_moved(self, moves: list, nongeo=None):
        """Groups were dragged elsewhere in the tree: what the project
        keeps by group path goes with them (hunt M16, 2.10.2).

        ``moves`` is the panel's [(old path, new path), ...], one for
        each group the drag moved. Their layers were reported one by one
        (_on_layer_group_changed) and are filed under the new paths by
        now; a layer dragged on its own never comes here. Left behind
        under the old path were the group's Display Settings - it then
        drew by its new parent's, or the default - and its images the
        tree has no row for (files missing on this machine), which a
        later removal of the group no longer reached. An image filed
        there that the tree shows elsewhere (a plain picture, under
        Non-Georeferenced) did not move, and keeps its group and its
        settings.

        A group under Non-Georeferenced (``nongeo``, the panel's, one per
        move) takes no row-less image the project records georeferencing
        for (_images_to_remove): dragging the Non-Georeferenced twin of
        "survey" re-filed a missing georeferenced image of
        "survey/pass_a" while its present siblings stayed (retest panels
        R1, 2.10.3).
        """
        changed = False
        sides = [False] * len(moves) if nongeo is None else nongeo
        geo_moves = [move for move, side in zip(moves, sides) if not side]
        for image in self.project.images.values():
            target = display_settings.moved_path(
                image.group or "",
                moves if _recorded_plain(image) else geo_moves)
            if target is not None and not \
                    self.layer_panel.has_layer_for(image.path):
                image.group = target
                changed = True
        if display_settings.move_groups(
                self.project.display_settings, moves,
                still_filed=self._images_in_group):
            changed = True
        if changed:
            self._mark_unsaved()

    def _show_shortcuts(self):
        """Show the keyboard shortcut reference."""
        ShortcutsDialog(self).exec_()

    def _show_icd(self):
        """Help > ICD: the Interface Control Document."""
        self._open_document(icd_path(), "Interface Control Document",
                            "The ICD")

    def _show_howto(self):
        """Help > How-To: the user's guide."""
        self._open_document(howto_path(), "How-To", "The How-To guide")

    def _open_document(self, path, title: str, what: str):
        """Open a document that ships with the application in the system
        PDF viewer.

        The documents ship beside the executable, so an installed copy has
        them without needing the repository or a network connection.
        Handing one to the OS rather than rendering it here means the user
        gets whatever reader they already use, with their own search and
        bookmarks.
        """
        if not path.exists():
            QMessageBox.information(
                self, title,
                f"{what} was not found at:\n\n"
                f"{path}\n\n"
                "It ships with the installed application; a copy is also in "
                "the project's docs folder.")
            return

        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            # No handler registered for PDFs, or the shell refused it. Say
            # where the file is so it can be opened by hand.
            QMessageBox.warning(
                self, title,
                "Could not open the PDF viewer. The document is at:\n\n"
                f"{path}")

    def _show_release_notes(self):
        """Help > Release Notes (app/release_notes.py)."""
        ReleaseNotesDialog(self).exec_()

    def _show_about(self):
        """Help > About: the versions window (app/about.py)."""
        AboutDialog(self).exec_()

    def _show_debug_console(self):
        """Open (or focus) the live Debug Console window."""
        if self._debug_console is None:
            self._debug_console = DebugConsole(self)
        self._debug_console.show()
        self._debug_console.raise_()
        self._debug_console.activateWindow()
        debug("Debug Console opened")

    def closeEvent(self, event):
        """Handle window close - ensure async loaders are properly cleaned up."""
        # First, before anything is torn down: closing with unsaved work
        # used to discard it without a word. Recovery is only offered after
        # a crash, and _clean_exit below removes the crash marker.
        if not self._confirm_unsaved_changes("close"):
            event.ignore()
            return
        # The Snippet Editor is a window of its own and would otherwise
        # outlive this one, editing a project nobody can save.
        editor = getattr(self, "_snippet_editor", None)
        if editor is not None:
            editor.close()
        # So would the Model Review window, with verdicts nobody can import.
        self._close_model_review()
        self._close_cleaner()
        self._close_find_objects()
        # The hover snippet is a window of its own too; and a read for
        # it still going has nobody to tell.
        self.canvas.end_hover()
        if self._hover_loader is not None:
            self._hover_loader.shutdown()
        # Every reader whose pool is a child of this window: destroying
        # a QThreadPool waits for its whole queue, and the sidebar's could
        # hold thousands of reads at close (audit 2026-10-28 H6, 2.9.13).
        self.snippet_panel.shutdown()
        self._value_probe.clear()
        self._value_probe.wait()
        # The header sweep after an open (M10): cancelled, waited for.
        self._size_check.cancel()
        self._size_check.wait()
        # An export still running (M11): a QThread destroyed while running
        # aborts the process and leaves a half-written file. The worker is
        # told to stop and waited for - its stage in progress cannot be
        # interrupted, so the wait is as long as that stage.
        for name in ("_optimize", "_h5"):
            thread = getattr(self, name + "_thread", None)
            worker = getattr(self, name + "_worker", None)
            if thread is not None and thread.isRunning():
                if worker is not None:
                    worker.cancel()
                self.statusBar.showMessage(
                    "Finishing the export before closing...")
                thread.quit()
                thread.wait()

        # Clean up crash detection and recovery
        self._clean_exit()

        # Cancel and wait for any running async loader (GeoTIFF)
        if hasattr(self, '_async_loader') and self._async_loader is not None:
            if self._async_loader.isRunning():
                self._async_loader.cancel()
                self._async_loader.wait()
            self._async_loader = None

        # Cancel and wait for any running group memory worker. The wait
        # is bounded: the worker polls its cancel flag mid-load, but a read
        # stalled on a dead network share answers nothing, and a window
        # that will not close reads as a hang. A daemon-like abandon is
        # safe here - the process is going away.
        if hasattr(self, '_group_mem_thread') and self._group_mem_thread is not None:
            if self._group_mem_thread.isRunning():
                if self._group_mem_worker:
                    self._group_mem_worker.cancel()
                self._group_mem_thread.quit()
                if not self._group_mem_thread.wait(3000):
                    debug("group preload did not stop in 3 s; abandoning it")
            self._group_mem_thread = None
            self._group_mem_worker = None

        # Stop the UI timers if running
        if hasattr(self, '_async_ui_timer'):
            self._async_ui_timer.stop()

        # And the canvas's own pools. Without this the process outlived
        # the window by however much level-load and tile work was queued -
        # the pools are parented to the canvas, and destroying a
        # QThreadPool waits for its whole queue.
        if hasattr(self, 'canvas') and self.canvas is not None:
            self.canvas.shutdown()

        super().closeEvent(event)
