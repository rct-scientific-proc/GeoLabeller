"""The snippet sidebar: every label as its exported pixels, in one column.

A vertical stack of un-warped snippets on the right of the window, filtered
to all labels, one class, or only linked labels. Each entry is framed as
the HDF5/sub-image exports frame that label (the snippet service shares
their centring rule), so this doubles as a preview of what they take; it
is drawn with the image's Display Settings, as the map is.

Double-click or "Zoom to" reveals the label on the canvas - main_window owns
that (it must ensure the image is loaded and toggled on), the panel only
emits the label id.
"""
from pathlib import Path

import numpy as np

from PyQt5.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu,
    QSpinBox, QVBoxLayout, QWidget)

from . import display_settings
from .snippets import SnippetLoader

FILTER_ALL = "All"
FILTER_LINKED = "Linked only"
_CLASS_PREFIX = "All: "


def _array_to_icon(arr: np.ndarray) -> QIcon:
    """An RGB array as a list icon (fromImage copies, so no lifetime games)."""
    h, w = arr.shape[:2]
    image = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888)
    return QIcon(QPixmap.fromImage(image))


class SnippetPanel(QWidget):
    """One-column stack of label snippets with class/linked filtering."""

    # The user wants this label revealed on the canvas: (label_id).
    reveal_requested = pyqtSignal(int)

    _ID_ROLE = Qt.UserRole

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loader = SnippetLoader(self)
        self._loader.ready.connect(self._on_snippet_ready)
        self._entries: list = []          # current project labels, unfiltered
        self._items: dict[int, QListWidgetItem] = {}
        # What the strip currently shows, one _view_key per tile in order.
        # A rebuild compares against this and touches only what differs.
        self._view_keys: list = []
        # Tiles without a picture yet, by label id: read as they come
        # into view, not all at once (audit 2026-10-28 P1, 2.9.15). One
        # request per label on the UI thread was 13 s for 20,000, and
        # the icons for all of them 1.6 GB.
        self._unloaded: dict = {}
        self._view_timer = QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(40)
        self._view_timer.timeout.connect(self._request_in_view)
        self._setup_ui()

    # -- UI -----------------------------------------------------------------

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QLabel("Snippets")
        header.setStyleSheet("font-weight: bold; padding: 4px;")
        header.setToolTip(
            "Each label's snippet: un-warped, framed as the exports frame "
            "it, and drawn with its image's Display Settings.")
        layout.addWidget(header)

        controls = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.setToolTip("Which labels to show.")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        controls.addWidget(self.filter_combo, 1)

        # Which linked group to show; only meaningful (and only visible)
        # under the Linked filter. Groups are named by their group_id where
        # one is set - the readable name exists for exactly this - and by a
        # truncated object UUID otherwise. Keyed by object_id underneath, so
        # two groups that happen to share a name stay distinct.
        self.group_combo = QComboBox()
        self.group_combo.setToolTip("Which linked group to show.")
        self.group_combo.hide()
        self.group_combo.currentIndexChanged.connect(self._rebuild)
        controls.addWidget(self.group_combo, 1)

        self.size_spin = QSpinBox()
        self.size_spin.setRange(32, 512)
        self.size_spin.setSingleStep(32)
        self.size_spin.setValue(128)
        self.size_spin.setSuffix(" px")
        self.size_spin.setToolTip(
            "Snippet size in SOURCE pixels around each label.")
        self.size_spin.valueChanged.connect(self._on_size_changed)
        controls.addWidget(self.size_spin)
        layout.addLayout(controls)

        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setFlow(QListWidget.TopToBottom)
        self.list.setWrapping(False)
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Static)
        self.list.setUniformItemSizes(True)
        self._apply_display_size()
        self.list.itemDoubleClicked.connect(self._on_double_clicked)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._show_context_menu)
        self.list.verticalScrollBar().valueChanged.connect(
            lambda _value: self._view_timer.start())
        layout.addWidget(self.list)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._view_timer.start()        # more rows may show now

    def showEvent(self, event):
        super().showEvent(event)
        self._view_timer.start()

    def _apply_display_size(self):
        size = self.size_spin.value()
        # Snippets are read at source resolution and shown 1:1 up to a sane
        # display cap, so the panel width follows the spin box.
        display = min(size, 256)
        self.list.setIconSize(QSize(display, display))
        self.list.setGridSize(QSize(display + 16, display + 36))

    # -- Data in ------------------------------------------------------------

    def shutdown(self):
        """Nothing more will be read or delivered (the window is going)."""
        self._loader.shutdown()

    def set_labels(self, entries: list):
        """Feed the current project labels.

        ``entries`` are dicts: label_id, image_path, image_name, pixel_x,
        pixel_y, class_name, linked (bool), group_id, object_id. Built by
        main_window from the project, so the panel never touches project
        internals.
        """
        self._entries = list(entries)
        self._refresh_filter_choices()
        self._refresh_group_choices()
        self._rebuild()

    # One label at a time. A label placed or removed on the map used to
    # leave the strip as it was (hunt M14, 2.10.2), and feeding it every
    # label again for the one (set_labels) is 137 ms at 20,000 labels -
    # on every click that places one. So the strip takes the one; what it
    # holds afterwards is what set_labels would have left it holding.

    def label_count(self) -> int:
        """How many labels the strip holds, listed by its filter or not:
        what a caller checks before handing it one more, or one fewer."""
        return len(self._entries)

    def insert_label(self, index: int, entry: dict):
        """A label on its own - not linked, as one just placed is -
        joined the project: ``entry`` is at ``index`` of the list
        set_labels would now be given. Its tile goes where the filter
        in force lists it; no other entry is looked at again."""
        self._entries.insert(index, entry)
        if self.filter_combo.findText(
                f"{_CLASS_PREFIX}{entry['class_name']}") < 0:
            self._refresh_filter_choices()        # the first of its class
        choice = self.filter_combo.currentText() or FILTER_ALL
        if choice == FILTER_LINKED:
            return                                # no label on its own
        if choice.startswith(_CLASS_PREFIX):
            wanted = choice[len(_CLASS_PREFIX):]
            if entry["class_name"] != wanted:
                return
            row = sum(1 for e in self._entries[:index]
                      if e["class_name"] == wanted)
        else:
            row = index
        size = self.size_spin.value()
        label_id = entry["label_id"]
        item = self._make_item(entry, size)
        self.list.insertItem(row, item)
        self._items[label_id] = item
        self._view_keys.insert(row, self._view_key(entry, size))
        self._unloaded[label_id] = entry
        self._request_in_view()

    def remove_label(self, label_id: int) -> bool:
        """A label left the project: its entry and its tile go, the rest
        stay where they are. False, and nothing done, when the strip
        holds no such label or holds it as linked: the other labels of
        its object change with it (one left alone is linked no more),
        and only set_labels brings that in."""
        index = next((i for i, e in enumerate(self._entries)
                      if e["label_id"] == label_id), None)
        if index is None or self._entries[index].get("linked"):
            return False
        entry = self._entries.pop(index)
        item = self._items.pop(label_id, None)
        if item is not None:
            row = self.list.row(item)
            self.list.takeItem(row)
            del self._view_keys[row]
            self._unloaded.pop(label_id, None)
            self._loader.cancel(label_id)
        class_name = entry["class_name"]
        if not any(e["class_name"] == class_name for e in self._entries):
            # The last of its class: the class leaves the filter's list,
            # and a filter that was that class falls back to All.
            choice = self.filter_combo.currentText()
            self._refresh_filter_choices()
            if self.filter_combo.currentText() != choice:
                self._rebuild()
        self._request_in_view()
        return True

    ALL_GROUPS = "All groups"

    def _refresh_group_choices(self):
        """One entry per linked group, named readably, keyed by object_id."""
        groups: dict[str, tuple[str, int]] = {}
        for e in self._entries:
            if not e.get("linked"):
                continue
            oid = e.get("object_id", "")
            name, count = groups.get(oid, ("", 0))
            groups[oid] = (e.get("group_id") or name, count + 1)
        current = self.group_combo.currentData()
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        self.group_combo.addItem(self.ALL_GROUPS, None)
        # Named groups first, alphabetically; unnamed after, by id.
        def sort_key(item):
            oid, (name, _count) = item
            return (0, name.lower()) if name else (1, oid)
        for oid, (name, count) in sorted(groups.items(), key=sort_key):
            display = name or f"(unnamed) {oid[:8]}"
            self.group_combo.addItem(f"{display}  ({count})", oid)
        index = self.group_combo.findData(current)
        if index >= 0:
            self.group_combo.setCurrentIndex(index)
        self.group_combo.blockSignals(False)

    def _on_filter_changed(self):
        self.group_combo.setVisible(
            self.filter_combo.currentText() == FILTER_LINKED)
        self._rebuild()

    def _refresh_filter_choices(self):
        current = self.filter_combo.currentText()
        classes = sorted({e["class_name"] for e in self._entries})
        wanted = [FILTER_ALL] + [f"{_CLASS_PREFIX}{c}" for c in classes] \
            + [FILTER_LINKED]
        existing = [self.filter_combo.itemText(i)
                    for i in range(self.filter_combo.count())]
        if existing != wanted:
            self.filter_combo.blockSignals(True)
            self.filter_combo.clear()
            self.filter_combo.addItems(wanted)
            if current in wanted:
                self.filter_combo.setCurrentText(current)
            self.filter_combo.blockSignals(False)

    def _filtered(self) -> list:
        choice = self.filter_combo.currentText() or FILTER_ALL
        if choice == FILTER_LINKED:
            linked = [e for e in self._entries if e.get("linked")]
            wanted_oid = self.group_combo.currentData()
            if wanted_oid is None:
                return linked
            return [e for e in linked
                    if e.get("object_id") == wanted_oid]
        if choice.startswith(_CLASS_PREFIX):
            wanted = choice[len(_CLASS_PREFIX):]
            return [e for e in self._entries if e["class_name"] == wanted]
        return self._entries

    @staticmethod
    def _caption_for(entry) -> str:
        caption = f"{entry['class_name']}  ·  {entry['image_name']}"
        if entry.get("group_id"):
            caption = f"[{entry['group_id']}]  {caption}"
        return caption

    def _view_key(self, entry, size: int) -> tuple:
        """Everything about an entry that changes what its tile shows."""
        return (entry["label_id"], self._caption_for(entry),
                entry["image_path"], int(round(entry["pixel_x"])),
                int(round(entry["pixel_y"])), size,
                # Display Settings change what a tile looks like too.
                display_settings.for_image(entry["image_path"]))

    def _rebuild(self):
        size = self.size_spin.value()
        keys = [self._view_key(e, size) for e in self._filtered()]
        # Nothing the strip shows has changed, so keep the tiles - and the
        # icons already read for them. Every rebuild used to clear the list
        # and re-request every snippet, so editing one label's description
        # re-read the lot: measured at 1.6 s for 2,000 labels, with the
        # discarded read queue growing behind every edit.
        if keys == self._view_keys:
            return
        self._rebuild_items(keys, size)

    def _rebuild_items(self, keys, size: int):
        """Bring the strip in line with ``keys``, reusing unchanged tiles."""
        previous = {key[0]: key for key in self._view_keys}
        entries = {e["label_id"]: e for e in self._filtered()}

        # Take the existing tiles out without destroying them, so a tile
        # whose key is unchanged keeps the icon it already has.
        held = {}
        unloaded, self._unloaded = self._unloaded, {}
        self.list.setUpdatesEnabled(False)
        try:
            while self.list.count():
                item = self.list.takeItem(0)
                held[item.data(self._ID_ROLE)] = item
            self._items.clear()

            for key in keys:
                label_id = key[0]
                entry = entries.get(label_id)
                if entry is None:
                    continue
                item = held.pop(label_id, None)
                if item is None or previous.get(label_id) != key:
                    item = self._make_item(entry, size)
                    self._unloaded[label_id] = entry
                elif label_id in unloaded:
                    self._unloaded[label_id] = entry    # still waiting
                self.list.addItem(item)
                self._items[label_id] = item
        finally:
            self.list.setUpdatesEnabled(True)

        # Tiles that left the strip: stop their reads rather than letting
        # them finish for a tile that no longer exists.
        for label_id in held:
            self._loader.cancel(label_id)

        self._view_keys = list(keys)
        self._request_in_view()

    def _rows_in_view(self) -> tuple:
        """The first and last row the viewport shows; (-1, -1) if none.

        From the geometry: the strip is one column of equal cells, so
        the row at a viewport height is the scroll position plus that
        height, over the cell height. Not from a hit test - a point
        probed in the 4 px gap under each tile hit no item, which read
        as the strip's first or last row, and the fill then asked for
        every tile (audit 2026-11-05 P1, 2.10.1)."""
        count = self.list.count()
        if not count:
            return -1, -1
        cell = max(1, self.list.gridSize().height())
        top = self.list.verticalScrollBar().value()
        first = min(top // cell, count - 1)
        last = min((top + self.list.viewport().height()) // cell, count - 1)
        return first, last

    def _rows_per_screen(self) -> int:
        """The most rows a viewport's height can touch."""
        cell = max(1, self.list.gridSize().height())
        return self.list.viewport().height() // cell + 2

    def _request_in_view(self):
        """Ask for the pictures of the rows on screen and a screen's
        worth either side, in strip order and grouped by image, and no
        more: the rest are asked for as they scroll into view, so a
        strip of 20,000 costs what the user looks at. A Display
        Settings change, which remakes every tile, re-reads these
        few (audit 2026-10-28 P2, 2.9.15). Whatever the rows say, the
        window is a screenful and the margin another either side, so
        one request is a few screens at most (P1, 2.10.1)."""
        if not self._unloaded:
            return
        first, last = self._rows_in_view()
        if first < 0:
            return
        screen = self._rows_per_screen()
        last = min(last, first + screen - 1)
        margin = max(8, screen)
        wanted = []
        for row in range(max(0, first - margin),
                         min(self.list.count(), last + margin + 1)):
            label_id = self.list.item(row).data(self._ID_ROLE)
            entry = self._unloaded.pop(label_id, None)
            if entry is not None:
                wanted.append((label_id, entry["image_path"],
                               entry["pixel_x"], entry["pixel_y"]))
        if wanted:
            self._loader.request_many(wanted, self.size_spin.value())

    def _make_item(self, entry, size: int):
        """One strip tile, sized before its icon arrives.

        Items are created before their icons arrive (snippets load async),
        and with uniform item sizes the view caches the FIRST size hint it
        computes - a text-only strip - leaving every icon painted into a
        ~17px-tall rect until some resize forces a relayout. Pin an
        explicit icon+caption hint up front so geometry never depends on
        icon timing. Must stay inside the grid cell set by
        _apply_display_size.
        """
        display = min(size, 256)
        item = QListWidgetItem(self._caption_for(entry))
        item.setSizeHint(QSize(display + 12, display + 32))
        item.setData(self._ID_ROLE, entry["label_id"])
        item.setToolTip(
            f"{entry['class_name']} on {Path(entry['image_path']).name}"
            + (f"\nGroup: {entry['group_id']}" if entry.get("group_id")
               else ""))
        return item

    def _on_size_changed(self):
        self._apply_display_size()
        self._rebuild()

    def _on_snippet_ready(self, label_id, arr):
        item = self._items.get(label_id)
        if item is None:
            return   # filtered away while the read ran
        if arr is None:
            item.setForeground(QColor(150, 150, 150))
            item.setText(item.text() + "  (unreadable)")
            return
        item.setIcon(_array_to_icon(arr))

    # -- Interaction ---------------------------------------------------------

    def _on_double_clicked(self, item):
        label_id = item.data(self._ID_ROLE)
        if label_id is not None:
            self.reveal_requested.emit(label_id)

    def _show_context_menu(self, position):
        item = self.list.itemAt(position)
        if item is None:
            return
        label_id = item.data(self._ID_ROLE)
        if label_id is None:
            return
        menu = QMenu(self)
        zoom_action = menu.addAction("Zoom to")
        action = menu.exec_(self.list.viewport().mapToGlobal(position))
        if action == zoom_action:
            self.reveal_requested.emit(label_id)
