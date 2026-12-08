"""Undo and redo: a history of project edits, each kept as before and after.

Asked for 2026-09-28. Every edit the user makes - placing, removing,
linking and describing labels, the Snippet Editor's masks, orientation,
ratings and sizes, flags, presets, waypoints - becomes one step that can be
undone and redone.

A step does not remember how to reverse an operation; it remembers the
STATE of what the operation touched, before and after: copies of the
labels by id (with the image they sit on and their place in its list),
the flags of the images, and whichever project lists changed. Undo puts
the "before" copies back, redo the "after". One mechanism for every kind
of edit, so a value added to a label later is undone for free, and the
test for any edit is the same: do, undo, and the project's content digest
is back to what it was.

Only what an edit touches is copied - about 20 microseconds a label - not
the project (20 ms and megabytes at 20,000 labels, and every undo would
redraw every marker).

Qt-free, so it is tested on its own. MainWindow wraps each edit in
``history.edit(...)`` and refreshes what shows the labels afterwards.
"""
import bisect
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field

from .labels import canonical_path

DEFAULT_LIMIT = 200

# Project lists a step can carry, as attribute names on LabelProject.
LISTS = ("classes", "descriptions", "mask_names", "waypoints",
         "_next_waypoint_id", "model_review")


@dataclass
class Step:
    """One undoable edit.

    ``labels_*`` map a label id to (image path, index in that image's
    list, label copy), or None where the label did not exist - or sat on
    an image the project no longer has (forget_images). ``images_*``
    map an image path to a label-less copy of its entry (so its flags,
    and the entry itself when an edit made it, can be put back), or None
    where the project had no entry for it. ``lists_*`` map a LISTS name to a copy
    of its value. ``next_id_*`` is the label id counter - only ever raised
    when a step is applied, never lowered: an id an undo took out of use
    stays used, so a review note naming it can never find another label
    under it (audit 2026-10-28, 2.9.11).
    """
    name: str
    labels_before: dict = field(default_factory=dict)
    labels_after: dict = field(default_factory=dict)
    images_before: dict = field(default_factory=dict)
    images_after: dict = field(default_factory=dict)
    lists_before: dict = field(default_factory=dict)
    lists_after: dict = field(default_factory=dict)
    next_id_before: int = 1
    next_id_after: int = 1
    # The project's image paths in order, kept only when the edit
    # changed that order (images removed or brought back): a restored
    # entry returns to its place, not to the end.
    image_order_before: "tuple | None" = None
    image_order_after: "tuple | None" = None
    token: object = None
    serial: int = 0             # given when pushed; see position()

    def label_ids(self) -> set:
        return set(self.labels_before) | set(self.labels_after)

    def is_empty(self) -> bool:
        return (self.does_nothing()
                and self.next_id_before == self.next_id_after)

    def does_nothing(self) -> bool:
        """No difference left for undo or redo to put back? The id
        counter is not one: it only ever rises, so a step it alone would
        keep undoes nothing (hunt H3, 2.10.2). The lists first: a
        sweeping step holds every label, and they are the dear ones to
        compare."""
        return (self.lists_before == self.lists_after
                and self.image_order_before == self.image_order_after
                and self.images_before == self.images_after
                and self.labels_before == self.labels_after)

    def forget_images(self, is_gone) -> bool:
        """Take out of the step what names an image that left the project
        (``is_gone(path)``); True when anything went. The rule and its
        why are EditHistory.forget_images'."""
        went = False
        for label_id in self.label_ids():
            before = self.labels_before.get(label_id)
            after = self.labels_after.get(label_id)
            before_gone = before is not None and is_gone(before[0])
            after_gone = after is not None and is_gone(after[0])
            if not (before_gone or after_gone):
                continue
            went = True
            # Each side by itself: a label moved between images has one
            # side on an image that stays, and that side is kept.
            if before_gone:
                before = self.labels_before[label_id] = None
            if after_gone:
                after = self.labels_after[label_id] = None
            if before is None and after is None:
                self.labels_before.pop(label_id, None)
                self.labels_after.pop(label_id, None)
        for path in set(self.images_before) | set(self.images_after):
            if is_gone(path):
                self.images_before.pop(path, None)
                self.images_after.pop(path, None)
                went = True
        if self.image_order_before is not None:
            before = tuple(path for path in self.image_order_before
                           if not is_gone(path))
            after = tuple(path for path in self.image_order_after
                          if not is_gone(path))
            went = went or len(before) != len(self.image_order_before) \
                or len(after) != len(self.image_order_after)
            if before == after:
                before = after = None           # nothing left to restore
            self.image_order_before, self.image_order_after = before, after
        return went


# -- reading and writing project state ---------------------------------------

def _label_states(project, label_ids) -> dict:
    """The state of each label: (image path, place in its list, copy), or
    None where the project has no such label.

    A label's place comes from its image (``ImageData.index_of``), which
    walks its list once and remembers, not from a walk per label: at
    10,000 labels on one scene a sweep step's two snapshots were 2.5 s
    of scanning (audit 2026-11-05 P5, 2.10.1).
    """
    states = {}
    for label_id in label_ids:
        entry = project._label_id_index.get(label_id)
        image = project.images.get(entry[0]) if entry is not None else None
        if image is None:
            states[label_id] = None
            continue
        path, label = entry
        states[label_id] = (path, image.index_of(label), copy.deepcopy(label))
    return states


# What an ImageData keeps for itself and a snapshot must not copy: the
# pyproj transformers (deep-copying one builds a new PROJ object - two per
# image, 9 s and a gigabyte held for a 13,000-image step, audit 2026-10-28
# H7), the derived corners, which rebuild on demand from the fields, and
# the remembered places of its labels (P5), which are for its own list.
_IMAGE_CACHES = ("_to_wgs84_transformer", "_from_wgs84_transformer",
                 "_cached_transformer_epsg", "_derived_cache", "_label_at",
                 "_taken_out")


def _places_on(states: dict, path) -> list:
    """The places, lowest first, of the labels these states put on
    ``path``."""
    return sorted(state[1] for state in states.values()
                  if state is not None and state[0] == path)


def _place_through(place: int, gone: list, arrived: list) -> int:
    """Where a label an edit did not touch stands once the edit is made,
    from where it stood before: the edit took out of the label's image
    the labels at ``gone`` (places in the list before) and put in the
    labels at ``arrived`` (places in the list after), both lowest first.
    The labels it did not touch keep their order."""
    rank = place - bisect.bisect_left(gone, place)  # among the untouched
    for taken in arrived:
        if taken > rank:
            break
        rank += 1
    return rank


def _image_state(project, path):
    image = project.images.get(path)
    if image is None:
        return None
    stub = copy.copy(image)
    stub.labels = []
    for name in _IMAGE_CACHES:
        stub.__dict__.pop(name, None)
    return copy.deepcopy(stub)


def _list_state(project, name):
    return copy.deepcopy(getattr(project, name))


def _take_labels_out(project, label_ids):
    """Take these labels out of the project: each image's list is
    rebuilt once, without them, not once per label (P5, 2.10.1)."""
    leaving: dict = {}              # image path -> id() of each label going
    for label_id in label_ids:
        entry = project._label_id_index.get(label_id)
        if entry is None:
            continue
        path, label = entry
        project._unindex_label(label)
        leaving.setdefault(path, set()).add(id(label))
    for path, gone in leaving.items():
        image = project.images.get(path)
        if image is not None:
            image.labels = [lab for lab in image.labels
                            if id(lab) not in gone]


def _reorder_images(project, order):
    """Put the project's images in ``order``; any not named keep their
    relative order after those that are."""
    images = project.images
    wanted = [path for path in order if path in images]
    placed = set(wanted)
    entries = [(path, images[path]) for path in wanted]
    entries += [(path, image) for path, image in images.items()
                if path not in placed]
    images.clear()
    for path, image in entries:
        images[path] = image


# What a step puts back of an image's record - field by field, and only
# the fields the step changed (see _apply).
_IMAGE_FIELDS = ("hard_negative_source", "location", "original_width",
                 "original_height", "affine_coeffs", "crs_epsg", "crs_wkt")


def _apply(project, labels: dict, images: dict, lists: dict,
           image_order=None, other_images=None):
    """Make the project hold exactly these states.

    ``other_images`` is the step's other side (its "after" when undoing,
    its "before" when redoing): an image's record takes back only the
    fields the step changed between the two. The record is also written
    outside the history - a header read backfilling the geometry, a
    location tag set since by an older build - and undoing an older
    step used to rewind those too (audit 2026-10-28 M6, 2.9.15).
    """
    _take_labels_out(project, labels)
    # An entry the project no longer has comes back BEFORE the labels do:
    # undoing a removal of images, its labels need somewhere to return to.
    # (Put back after them, as it once was, they were skipped for want of
    # an image and the entry came back empty.)
    for path, state in images.items():
        if state is not None and path not in project.images:
            project.images[path] = copy.deepcopy(state)
    # Back in list order, so a whole image's labels return to their
    # places: each image's list is rebuilt once, the returning labels
    # merged in at their places, lowest first - an insert per label
    # walked the list each time (P5, 2.10.1). Every place on one side is a
    # place in the list as it stood at one moment - EditHistory._merge
    # keeps it so for steps joined together (2.11.7) - so two at one place
    # do not arise; were they to, they return in the order recorded.
    returning: dict = {}            # image path -> [(place, stored copy)]
    for state in labels.values():
        if state is not None:
            returning.setdefault(state[0], []).append((state[1], state[2]))
    for path, states in returning.items():
        image = project.images.get(path)
        if image is None:
            continue            # the image left the project; nothing to hold it
        states.sort(key=lambda item: item[0])
        existing = image.labels
        merged: list = []
        k = 0
        for index, stored in states:
            while len(merged) < index and k < len(existing):
                merged.append(existing[k])
                k += 1
            label = copy.deepcopy(stored)   # the stored copy stays pristine
            merged.append(label)
            project._index_label(label, path)
        merged.extend(existing[k:])
        image.labels = merged
    for path, state in images.items():
        image = project.images.get(path)
        if state is None:
            if image is not None and not image.labels:
                del project.images[path]
            continue
        # The recorded geometry too: re-seating labels on cropped
        # imagery changes it (2.8.6). The transformer cache goes by
        # the CRS key, so the fields can be set outright.
        other = other_images.get(path) if other_images else None
        for name in _IMAGE_FIELDS:
            value = getattr(state, name)
            if other is not None and getattr(other, name) == value:
                continue            # not this step's to put back
            if name == "affine_coeffs" and value is not None:
                value = list(value)
            setattr(image, name, value)
    if image_order is not None:
        _reorder_images(project, image_order)
    for name, value in lists.items():
        setattr(project, name, copy.deepcopy(value))
    # The label id counter is left alone: it only ever rises (2.9.11).
    # Redo recreates labels from the snapshots, ids included, and the
    # counter is already past them.


# -- the history ---------------------------------------------------------------

class EditHistory:
    """Undo and redo stacks of Steps, newest last."""

    def __init__(self, limit: int = DEFAULT_LIMIT):
        self.limit = limit
        self._undo: list = []
        self._redo: list = []
        self._listeners: list = []
        self._serial = 0            # the last serial given to a step

    # -- asking ---------------------------------------------------------------

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_name(self) -> str:
        return self._undo[-1].name if self._undo else ""

    def redo_name(self) -> str:
        return self._redo[-1].name if self._redo else ""

    def __len__(self):
        return len(self._undo)

    def position(self) -> tuple:
        """Where the history stands: how deep, and which step is on
        top. Two equal positions are the same project, barring edits
        made outside the history - a step pushed after an undo begins
        a new line, and its serial tells its states from the old
        line's. The window asks the project's digest only back at the
        position it was saved at, and takes any other for a change
        (2.9.15)."""
        return (len(self._undo), self._undo[-1].serial if self._undo else 0)

    def on_change(self, listener):
        """Call ``listener()`` whenever what can be undone or redone changes."""
        self._listeners.append(listener)

    def _changed(self):
        for listener in list(self._listeners):
            listener()

    # -- recording ------------------------------------------------------------

    @contextmanager
    def edit(self, project, name: str, labels=(), images=(), lists=(),
             all_labels: bool = False, coalesce=None):
        """Record the edit made inside the ``with`` block as one step.

        ``labels`` are the ids the edit may change or remove; labels it
        creates are found by themselves (new ids). ``all_labels`` takes every
        label, for edits that sweep the project (Clear All Labels, Import
        Ground Truth, removing a class). ``images`` are paths whose flags may
        change, ``lists`` the LISTS the edit may change.

        ``coalesce``: a token. A step recorded with the same token and name
        as the newest one joins it - one gesture that reports itself
        several times (Box Link emits one link per label) is one step.

        Nothing is recorded if the block raises, or if nothing changed (a
        dialog cancelled, a value set to what it was).
        """
        label_ids = set(project._label_id_index) if all_labels \
            else set(labels)
        before_labels = _label_states(project, label_ids)
        before_images = {p: _image_state(project, p) for p in images}
        order_before = tuple(project.images) if images else None
        before_lists = {n: _list_state(project, n) for n in lists}
        next_before = project._next_id
        yield
        created = set(range(next_before, project._next_id))
        if all_labels:
            created |= set(project._label_id_index)
        for label_id in created - label_ids:
            before_labels[label_id] = None
        order_after = tuple(project.images) if images else None
        if order_before == order_after:
            order_before = order_after = None     # nothing to restore
        step = Step(
            name=name,
            labels_before=before_labels,
            labels_after=_label_states(project, before_labels),
            images_before=before_images,
            images_after={p: _image_state(project, p) for p in images},
            lists_before=before_lists,
            lists_after={n: _list_state(project, n) for n in lists},
            next_id_before=next_before,
            next_id_after=project._next_id,
            image_order_before=order_before,
            image_order_after=order_after,
            token=coalesce,
        )
        self.push(step)

    def push(self, step: Step):
        if step.is_empty():
            return
        self._serial += 1
        step.serial = self._serial
        top = self._undo[-1] if self._undo else None
        if (step.token is not None and top is not None
                and top.token == step.token and top.name == step.name):
            self._merge(top, step)
            top.serial = step.serial    # a different state than before
        else:
            self._undo.append(step)
            del self._undo[:-self.limit]
        self._redo.clear()
        self._changed()

    @staticmethod
    def _merge(into: Step, later: Step):
        """``later`` happened straight after ``into``: one step for both.

        A label's place is a place in its image's list as that list stood
        when it was recorded, and the merged step's two sides each stand
        for one moment: before ``into``, and after ``later``. A label
        ``later`` touched first was recorded in the list as ``into`` left
        it, so its place is taken back through ``into``; and a label only
        ``into`` touched was recorded after it as ``into`` left the list,
        so its place is taken on through ``later``. Left as recorded,
        undoing two removals of labels apart on one image put them back
        out of order (A B C D, A then C removed: A C B D), and redoing a
        removal after an edit put the edited label a place too far
        (2.11.7). Only an image whose list ``into`` or ``later`` took
        labels out of or put labels into needs it: edits in place leave
        every other label where it was.
        """
        cache: dict = {}

        def places(step, path) -> tuple:
            key = (id(step), path)
            if key not in cache:
                cache[key] = (_places_on(step.labels_before, path),
                              _places_on(step.labels_after, path))
            return cache[key]

        earlier_places = {}         # later's first touches, back through into
        for label_id, state in later.labels_before.items():
            if state is None or label_id in into.labels_before:
                continue
            gone, arrived = places(into, state[0])
            if gone != arrived:
                # Back through into: what it put in goes, what it took
                # out comes back.
                earlier_places[label_id] = (
                    state[0], _place_through(state[1], arrived, gone),
                    state[2])
        later_places = {}           # into's results, on through later
        for label_id, state in into.labels_after.items():
            if state is None or label_id in later.labels_after:
                continue
            gone, arrived = places(later, state[0])
            if gone != arrived:
                later_places[label_id] = (
                    state[0], _place_through(state[1], gone, arrived),
                    state[2])
        for mine, theirs in ((into.labels_before, later.labels_before),
                             (into.images_before, later.images_before),
                             (into.lists_before, later.lists_before)):
            for key, state in theirs.items():
                mine.setdefault(key, state)
        into.labels_before.update(earlier_places)
        into.labels_after.update(later_places)
        into.labels_after.update(later.labels_after)
        into.images_after.update(later.images_after)
        into.lists_after.update(later.lists_after)
        into.next_id_after = later.next_id_after
        if later.image_order_after is not None:
            if into.image_order_before is None:
                into.image_order_before = later.image_order_before
            into.image_order_after = later.image_order_after

    # -- going back and forth --------------------------------------------------

    def undo(self, project) -> "Step | None":
        if not self._undo:
            return None
        step = self._undo.pop()
        _apply(project, step.labels_before, step.images_before,
               step.lists_before, step.image_order_before,
               other_images=step.images_after)
        self._redo.append(step)
        self._changed()
        return step

    def redo(self, project) -> "Step | None":
        if not self._redo:
            return None
        step = self._redo.pop()
        _apply(project, step.labels_after, step.images_after,
               step.lists_after, step.image_order_after,
               other_images=step.images_before)
        self._undo.append(step)
        self._changed()
        return step

    # -- forgetting ------------------------------------------------------------

    def clear(self):
        """A different project, or an edit history can no longer describe
        (images relocated): start again."""
        if self._undo or self._redo:
            self._undo.clear()
            self._redo.clear()
            self._changed()

    def forget_images(self, paths):
        """Images left the project for good (the layer panel's Remove,
        which is not undoable): the history becomes the history of the
        images that remain.

        From every step, undo and redo, goes exactly what names a removed
        image. A label state that sits on one becomes "the label is not
        there", and a label with nothing left on either side goes from
        the step; so do the image states and the order entries of those
        paths. Each state by itself, not each label: a label moved from
        one image to another has a side on each, and the step stays as
        what it did to the image that remains - moved onto the removed
        image, the label left this one; moved off it, the label arrived
        here. The step is kept, in its place, unless nothing it holds
        differs any more.

        Why this is exact: every state in a step is keyed by an image
        path or is a project list, so what is left is what each step did
        to the rest of the project, and the steps still follow one from
        the other. Dropping the whole step, as was done until 2.10.2,
        dropped with it what the step did to the other images and to the
        lists, and an older step then wrote its own stale copies back:
        deleted labels returned, a label kept a class the project had
        lost (hunt H3).

        Paths are compared as the project keys them: a step spells an
        image as its label was indexed, the caller as the entry does.
        """
        gone = {canonical_path(path) for path in paths}
        if not gone:
            return
        spelled: dict = {}          # a path as a step spells it -> gone?

        def is_gone(path) -> bool:
            answer = spelled.get(path)
            if answer is None:
                answer = spelled[path] = canonical_path(path) in gone
            return answer

        before = (len(self._undo), len(self._redo))
        self._undo = [s for s in self._undo
                      if not (s.forget_images(is_gone) and s.does_nothing())]
        self._redo = [s for s in self._redo
                      if not (s.forget_images(is_gone) and s.does_nothing())]
        # Only a step dropped changes what the menu names; one that was
        # kept has its name, its place and its serial as before.
        if (len(self._undo), len(self._redo)) != before:
            self._changed()
