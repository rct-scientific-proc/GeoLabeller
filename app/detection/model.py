"""A trained detector, as kept beside the project (detections.detector_path).

The file holds the two small heads - the detector's and the second
look's - with the figures they were trained with, their scores on the
training set's test split, the training set they learnt from, and a
fingerprint of what that was, so the window can say when the labels have
changed since. ResNet18 itself is not in it: each app keeps ImageNet's
weights once for every project. Labels > Find Objects > Save Weights...
writes one anywhere; Load Weights... reads one back.

Format 3 (2026-12-09, Ryan: the Python app and GeoLabeller Slim share
their Find Objects files) is HDF5, so both apps read and write it:

    attrs   mark "GeoLabeller detector", format 3, creator, network
            (features.NETWORK), trained_at, metres, pixels, signature,
            training_set; classes, settings, counts, scores, report and
            check as JSON text
    detector/   mean, std (512); layer1_weight (256 x 512), layer1_bias,
                layer2_weight (outputs x 256), layer2_bias - float32
    namer/      the same, and attrs classes (JSON), views, net_px - only
                with a second look

A head is Linear(512, 256), ReLU, Dropout, Linear(256, outputs)
(train.make_head); its first output is background for the detector.
Nothing in the file is code. Formats 1 and 2 (torch.save's, in a
.detector.pt) still read; an HDF5 file is format 3 or not read.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..version import app_version
from .classify import Classifier
from .snippet import SnippetSpec
from .train import Detector, make_head

FORMAT = 3
READS = (1, 2, 3)               # 1 and 2 in a .detector.pt, 3 in HDF5
MARK = "GeoLabeller detector"
_LAYERS = (("layer1_weight", "0.weight"), ("layer1_bias", "0.bias"),
           ("layer2_weight", "3.weight"), ("layer2_bias", "3.bias"))


@dataclass
class Model:
    detector: Detector
    namer: Classifier | None = None
    settings: dict = field(default_factory=dict)    # session.Settings.to_dict
    signature: str = ""         # of what it learned from (session.signature)
    check: dict | None = None   # format 1: the held-back check's scores
    counts: dict = field(default_factory=dict)      # images, labels, ...
    trained_at: str = ""
    scores: dict | None = None  # on the test split (session.detector_scores)
    training_set: str = ""      # the file it learnt from

    @property
    def spec(self) -> SnippetSpec:
        return self.detector.spec

    @property
    def classes(self) -> list[str]:
        return list(self.detector.classes)


def _write_head(group, head, mean, std) -> None:
    state = head.state_dict()
    for name, key in _LAYERS:
        group.create_dataset(name, data=state[key].detach().cpu().numpy()
                             .astype(np.float32))
    group.create_dataset("mean", data=np.asarray(mean, np.float32))
    group.create_dataset("std", data=np.asarray(std, np.float32))


def _json(value) -> str:
    return json.dumps(_plain(value))


def save(torch, model: Model, path) -> None:
    """Write ``model`` to ``path`` (format 3), whole or not at all."""
    import h5py
    detector = model.detector
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    try:
        with h5py.File(temp, "w") as f:
            from .features import NETWORK
            attrs = f.attrs
            attrs["mark"] = MARK
            attrs["format"] = FORMAT
            attrs["creator"] = f"GeoLabeller {app_version()}"
            attrs["network"] = NETWORK
            attrs["trained_at"] = model.trained_at or datetime.now(
                timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            attrs["metres"] = float(detector.spec.metres)
            attrs["pixels"] = int(detector.spec.pixels)
            attrs["signature"] = str(model.signature or "")
            attrs["training_set"] = str(model.training_set or "")
            attrs["classes"] = _json(list(detector.classes))
            attrs["settings"] = _json(model.settings or {})
            attrs["counts"] = _json(model.counts or {})
            attrs["scores"] = _json(model.scores)
            attrs["report"] = _json(detector.report or {})
            attrs["check"] = _json(dict(model.check) if model.check else None)
            _write_head(f.create_group("detector"), detector.head,
                        detector.mean, detector.std)
            if model.namer is not None:
                namer = model.namer
                group = f.create_group("namer")
                group.attrs["classes"] = _json(list(namer.classes))
                group.attrs["views"] = int(namer.views)
                group.attrs["net_px"] = int(namer.net_px)
                _write_head(group, namer.head, namer.mean, namer.std)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _plain(value):
    """``value`` as plain dicts, lists, numbers and text (what
    torch.load(weights_only=True) reads back)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _head(torch, state: dict, outputs: int):
    head = make_head(torch, int(state["0.weight"].shape[1]), outputs)
    head.load_state_dict(state)
    head.eval()
    return head


def _read_head(torch, group, outputs: int):
    """(head, mean, std) from a format 3 group. A mean or std of another
    size than the head's inputs is refused here (2026-12-09: it read,
    and failed only when the detector was first used)."""
    state = {key: torch.from_numpy(np.asarray(group[name], np.float32))
             for name, key in _LAYERS}
    if int(state["3.weight"].shape[0]) != outputs:
        raise ValueError(f"{group.name}: {state['3.weight'].shape[0]} "
                         f"outputs for {outputs} classes")
    head = _head(torch, state, outputs)
    inputs = int(state["0.weight"].shape[1])
    return (head, _sized(group.name, "mean", group["mean"], inputs),
            _sized(group.name, "std", group["std"], inputs))


def _sized(where: str, name: str, value, inputs: int) -> np.ndarray:
    """``value`` as float32, refused unless it is one per input."""
    value = np.asarray(value, np.float32)
    if value.shape != (inputs,):
        raise ValueError(f"{where}: a {name} of shape {tuple(value.shape)} "
                         f"for {inputs} inputs")
    return value


def _text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _format(attrs) -> "int | None":
    """The file's format attribute as a whole number, None when it is
    none (2026-12-09: a NaN or a word escaped as int()'s ValueError)."""
    try:
        return int(attrs.get("format", 0))
    except (TypeError, ValueError, OverflowError):
        return None


def _load_h5(torch, path) -> Model:
    import h5py
    with h5py.File(path, "r") as f:
        attrs = f.attrs
        if _text(attrs.get("mark", "")) != MARK:
            raise ValueError("not a detector file")
        # Formats 1 and 2 were never HDF5 (2026-12-09: one saying it was
        # read as format 3).
        if _format(attrs) != FORMAT:
            raise ValueError("not a detector file this version can read")
        try:
            classes = [str(name) for name in json.loads(
                _text(attrs["classes"]))]
            spec = SnippetSpec(float(attrs["metres"]), int(attrs["pixels"]))
            head, mean, std = _read_head(torch, f["detector"],
                                         len(classes) + 1)
            detector = Detector(spec, classes, mean, std, head,
                                dict(json.loads(_text(attrs["report"]))
                                     or {}))
            namer = None
            if "namer" in f:
                group = f["namer"]
                namer_classes = [str(name) for name in json.loads(
                    _text(group.attrs["classes"]))]
                n_head, n_mean, n_std = _read_head(torch, group,
                                                   len(namer_classes))
                namer = Classifier(namer_classes, n_head, n_mean, n_std,
                                   int(group.attrs["views"]),
                                   int(group.attrs["net_px"]))
            scores = json.loads(_text(attrs["scores"]))
            check = json.loads(_text(attrs["check"]))
            return Model(detector, namer,
                         dict(json.loads(_text(attrs["settings"])) or {}),
                         _text(attrs["signature"]), check,
                         dict(json.loads(_text(attrs["counts"])) or {}),
                         _text(attrs["trained_at"]),
                         scores if isinstance(scores, dict) else None,
                         _text(attrs["training_set"]))
        except (KeyError, TypeError, ValueError, RuntimeError,
                AttributeError, IndexError) as exc:
            raise ValueError(f"a damaged detector file "
                             f"({type(exc).__name__}: {exc})") from exc


def load(torch, path) -> Model:
    """The detector in the file at ``path``: format 3 (HDF5), or 1 and 2
    (torch.save's). Raises OSError when it cannot be read, ValueError
    when it is not one this version can use."""
    import h5py
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no file {path}")
    if h5py.is_hdf5(str(path)):
        return _load_h5(torch, path)
    return _load_pt(torch, path)


def _load_pt(torch, path) -> Model:
    """Formats 1 and 2: torch.save's, read with weights_only (no code).
    What is not one of torch.save's files, or does not unpickle, is "not
    a detector file" (2026-12-09: an empty file escaped as a bare
    EOFError, a text file as torch's own KeyError: 101)."""
    if not zipfile.is_zipfile(path):
        raise ValueError("not a detector file")
    try:
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001 - unpickling's many errors
        raise ValueError("not a detector file") from exc
    if not isinstance(data, dict) or data.get("format") not in (1, 2):
        raise ValueError("not a detector file this version can read")
    try:
        classes = [str(name) for name in data["classes"]]
        spec = SnippetSpec(float(data["metres"]), int(data["pixels"]))
        head = _head(torch, data["head"], len(classes) + 1)
        inputs = int(data["head"]["0.weight"].shape[1])
        detector = Detector(spec, classes,
                            _sized("detector", "mean", data["mean"], inputs),
                            _sized("detector", "std", data["std"], inputs),
                            head, dict(data.get("report") or {}))
        namer = None
        if data.get("namer"):
            n = data["namer"]
            namer_classes = [str(name) for name in n["classes"]]
            n_head = _head(torch, n["head"], len(namer_classes))
            inputs = int(n["head"]["0.weight"].shape[1])
            namer = Classifier(namer_classes, n_head,
                               _sized("namer", "mean", n["mean"], inputs),
                               _sized("namer", "std", n["std"], inputs),
                               int(n["views"]), int(n["net_px"]))
    except (KeyError, TypeError, ValueError, RuntimeError,
            AttributeError, IndexError) as exc:
        raise ValueError(f"a damaged detector file ({type(exc).__name__}: "
                         f"{exc})") from exc
    return Model(detector, namer, dict(data.get("settings") or {}),
                 str(data.get("signature") or ""), data.get("check"),
                 dict(data.get("counts") or {}),
                 str(data.get("trained_at") or ""),
                 data.get("scores") if isinstance(data.get("scores"), dict)
                 else None, str(data.get("training_set") or ""))
