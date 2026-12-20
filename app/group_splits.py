"""Which set a group's images are for: train, validate or test.

Software that trains a classifier on a project's labels has to be told
which imagery to train on, which to validate on and which to keep back
for the test. That is said here, per group of the layer tree, and kept in
the project file (format 5.4) under "group_splits", keyed by project
group path:

    "group_splits": {"survey_a": "train",
                     "survey_a/pass_3": "validate",
                     "survey_b": "test"}

A group's set is the set of every image in it and in its sub-groups. A
sub-group may name another set of its own, or "none" to be in no set
while a group above it is in one. Only groups that say something of
their own have an entry: a group whose choice is simply what it would
inherit has none.

Qt-free: the project file, the panel and the main window all ask here.
"""

TRAIN = "train"
VALIDATE = "validate"
TEST = "test"
# In no set, said outright: only ever stored under a group that is in one.
NONE = "none"

# The three sets, in the order every menu and document lists them.
SPLITS = (TRAIN, VALIDATE, TEST)
# Everything a group may be given.
CHOICES = SPLITS + (NONE,)

# As a person reads them: the menu's entries and the tree's tags.
TITLES = {TRAIN: "Train", VALIDATE: "Validate", TEST: "Test", NONE: "None"}


def _own_path(group_path: str) -> str:
    return (group_path or "").strip("/")


def resolve(by_group: dict, group_path: str) -> "tuple[str, str]":
    """What ``group_path`` is given, and the group that gives it: its own
    entry, else the nearest ancestor's. ("", "") when no group at or
    above it has one. The first of the pair is one of CHOICES or ""."""
    path = _own_path(group_path)
    while path:
        found = by_group.get(path)
        if found in CHOICES:
            return found, path
        path = path.rsplit("/", 1)[0] if "/" in path else ""
    return "", ""


def split_of(by_group: dict, group_path: str) -> str:
    """The set the images of ``group_path`` are for: "train", "validate"
    or "test", or "" when they are in none."""
    split, _source = resolve(by_group, group_path)
    return split if split in SPLITS else ""


def set_split(by_group: dict, group_path: str, split: str) -> bool:
    """Give ``group_path`` a set - one of SPLITS, or "none" (or "") for no
    set - and say whether ``by_group`` changed.

    The group keeps an entry only when it says something the groups
    above it do not: picking what it would inherit anyway drops its own
    entry, and "none" is stored only under a group that is in a set."""
    path = _own_path(group_path)
    wanted = split if split in SPLITS else NONE
    if not path or (split and split not in CHOICES):
        return False
    others = {key: value for key, value in by_group.items() if key != path}
    inherited = split_of(others, path) or NONE
    before = by_group.get(path)
    if wanted == inherited:
        if before is None:
            return False
        del by_group[path]
        return True
    if before == wanted:
        return False
    by_group[path] = wanted
    return True


def from_project_data(data) -> dict:
    """The "group_splits" entry of a project file, parsed. An entry that
    is not one of CHOICES says nothing and is left out."""
    if not isinstance(data, dict):
        return {}
    return {str(group): value for group, value in data.items()
            if isinstance(value, str) and value in CHOICES}


def to_project_data(by_group: dict) -> dict:
    """``by_group`` as the project file holds it: sorted by group path."""
    return dict(sorted(by_group.items()))


def describe(group_path: str, split: str) -> str:
    """One line for the status bar after a group was given ``split``."""
    if split in SPLITS:
        return f'"{group_path}" is in the {split} set'
    return f'"{group_path}" is in no set'
