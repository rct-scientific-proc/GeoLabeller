"""A trained detector, as kept beside the project (detections.detector_path).

The file holds the two small heads - the detector's and the second
look's - with the figures they were trained with, their scores on the
training set's test split, the training set they learnt from, and a
fingerprint of what that was, so the window can say when the labels have
changed since. ResNet18 itself is not in it: torchvision keeps
ImageNet's weights once for every project. Labels > Find Objects > Save
Weights... writes one anywhere; Load Weights... reads one back.

Format 2 (2026-12-09, the training set) adds ``scores`` and
``training_set``; a format 1 file (the held-back check's) still reads.

Written with torch.save and read with torch.load(weights_only=True):
nothing in it is code, so a file passed between people cannot run any.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..version import app_version
from .classify import Classifier
from .snippet import SnippetSpec
from .train import Detector, make_head

FORMAT = 2
READS = (1, 2)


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


def _state(torch, module) -> dict:
    return {key: value.detach().cpu().clone()
            for key, value in module.state_dict().items()}


def _array(torch, values) -> "object":
    return torch.from_numpy(np.asarray(values, np.float32).copy())


def save(torch, model: Model, path) -> None:
    """Write ``model`` to ``path``, whole or not at all."""
    detector = model.detector
    data = {
        "format": FORMAT,
        "creator": f"GeoLabeller {app_version()}",
        "trained_at": model.trained_at or datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "metres": float(detector.spec.metres),
        "pixels": int(detector.spec.pixels),
        "classes": list(detector.classes),
        "head": _state(torch, detector.head),
        "mean": _array(torch, detector.mean),
        "std": _array(torch, detector.std),
        "report": _plain(detector.report),
        "settings": _plain(model.settings),
        "signature": model.signature,
        "check": dict(model.check) if model.check else None,
        "counts": _plain(model.counts),
        "scores": _plain(model.scores),
        "training_set": str(model.training_set or ""),
    }
    if model.namer is not None:
        namer = model.namer
        data["namer"] = {"classes": list(namer.classes),
                         "head": _state(torch, namer.head),
                         "mean": _array(torch, namer.mean),
                         "std": _array(torch, namer.std),
                         "views": int(namer.views),
                         "net_px": int(namer.net_px)}
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    try:
        torch.save(data, temp)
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


def load(torch, path) -> Model:
    """The detector in the file at ``path``. Raises OSError when it
    cannot be read, ValueError when it is not one this version can use."""
    try:
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, EOFError):
        raise
    except Exception as exc:  # noqa: BLE001 - unpickling's many errors
        raise ValueError(f"not a detector file ({type(exc).__name__}: "
                         f"{exc})") from exc
    if not isinstance(data, dict) or data.get("format") not in READS:
        raise ValueError("not a detector file this version can read")
    try:
        classes = [str(name) for name in data["classes"]]
        spec = SnippetSpec(float(data["metres"]), int(data["pixels"]))
        detector = Detector(spec, classes, data["mean"].numpy(),
                            data["std"].numpy(),
                            _head(torch, data["head"], len(classes) + 1),
                            dict(data.get("report") or {}))
        namer = None
        if data.get("namer"):
            n = data["namer"]
            namer_classes = [str(name) for name in n["classes"]]
            namer = Classifier(namer_classes,
                               _head(torch, n["head"], len(namer_classes)),
                               n["mean"].numpy(), n["std"].numpy(),
                               int(n["views"]), int(n["net_px"]))
    except (KeyError, TypeError, ValueError, RuntimeError,
            AttributeError) as exc:
        raise ValueError(f"a damaged detector file ({type(exc).__name__}: "
                         f"{exc})") from exc
    return Model(detector, namer, dict(data.get("settings") or {}),
                 str(data.get("signature") or ""), data.get("check"),
                 dict(data.get("counts") or {}),
                 str(data.get("trained_at") or ""),
                 data.get("scores") if isinstance(data.get("scores"), dict)
                 else None, str(data.get("training_set") or ""))
