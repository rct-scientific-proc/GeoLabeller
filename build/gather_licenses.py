"""The licence texts of what the installer bundles, for setup.py to ship.

The installed GeoLabeller carries other people's software, and most of it
asks that its notice travel with it. Each package brings its own in its
dist-info; cx_Freeze puts those inside library.zip, where nobody looks, so
they are copied beside the executable as well: licenses/<package>/<file>.

What is bundled is found by walking requirements.txt through the installed
packages' own requirements, so a package a dependency brings in is covered
without being listed here - and what only the developer's environment has
(PyTorch, pip) is not.

Run as a script it lists what it would ship:
    python build/gather_licenses.py
"""
import importlib.metadata
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = REPO_ROOT / "requirements.txt"

# A file of a dist-info that is a licence or a notice.
_LICENCE_FILE = re.compile(
    r"(^|/)(licen[cs]es?|copying|copyright|notice|authors)[^/]*(/|$)", re.I)


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(line: str) -> "str | None":
    """The package a requirement line names, or None: a comment, or a
    requirement of an extra nobody asked for."""
    line = line.split("#", 1)[0].strip()
    if not line or "extra ==" in line.replace("  ", " "):
        return None
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", line)
    return match.group(0) if match else None


def bundled(requirements: Path = REQUIREMENTS) -> list:
    """The distributions the application runs on, by name: those of
    requirements.txt, and what they require in turn."""
    waiting = [_requirement_name(line) for line in
               requirements.read_text(encoding="utf-8").splitlines()]
    found: dict = {}
    while waiting:
        name = waiting.pop()
        if name is None or canonical(name) in found:
            continue
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue        # for another platform or Python
        found[canonical(name)] = dist
        waiting += [_requirement_name(line) for line in dist.requires or ()]
    return [found[key] for key in sorted(found)]


def licence_files(dist) -> list:
    """The licence files of a distribution's dist-info, as paths."""
    files = []
    for entry in dist.files or ():
        parts = str(entry).replace("\\", "/").split("/", 1)
        if (len(parts) == 2 and parts[0].endswith(".dist-info")
                and _LICENCE_FILE.search(parts[1])):
            path = Path(dist.locate_file(entry))
            if path.is_file():
                files.append(path)
    return sorted(files)


def gather() -> list:
    """(source, destination) pairs for cx_Freeze's include_files."""
    pairs = []
    for dist in bundled():
        name = dist.metadata["Name"]
        taken = set()
        for path in licence_files(dist):
            # Several may share a name (numpy has nine LICENSE files): the
            # folders it is in go before it until it is one of its own.
            target, folder = path.name, path.parent
            while target.lower() in taken:
                target = f"{folder.name}-{target}"
                folder = folder.parent
            taken.add(target.lower())
            pairs.append((str(path), f"licenses/{name}/{target}"))
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.is_file():
        pairs.append((str(python), "licenses/Python/LICENSE.txt"))
    return pairs


if __name__ == "__main__":
    for source, destination in gather():
        print(f"{destination}  <-  {source}")
