"""A second look at each proposal, to name its class.

The scan reads ResNet18's cells off the picture, which is quick and good
at "something is here", but an object a third of a snippet wide is
described there by cells that also see its neighbours. Naming the class
is done again on the proposal's own snippet: cut out exactly (the square
of ground, resampled), enlarged to NET_PX, run through the network and
averaged, and given to a classifier trained the same way on the labels'
snippets.

``net_px`` enlarges each snippet (bilinear) before the network sees it:
ResNet18 learnt ImageNet's objects at about 224 px, and an object a half
of a 100 px snippet is small to it. On the CIFAR test set 224 px named
the class right 71% of the time against 53% as cut
(research/DETECTION-PLAN.md).

Views: 1 the snippet as it is; 2 and its mirror; 8 the four quarter turns
of each (Model Review's eight). Training takes every view as an example,
a prediction averages over them. Overhead imagery shows an object at any
angle, so 8 is the default; a set whose objects are always upright does
better on 2.
"""
from __future__ import annotations

import numpy as np

from .features import pooled_chips
from .train import Stopped, _fit

NET_PX = 224                    # what the network sees (see above)
VIEWS = 8
PER_CLASS = 300                 # labels of a class learnt from at most
NAMER_STEPS = 1500


def _views(chips: np.ndarray, views: int) -> list[np.ndarray]:
    out = [chips]
    if views >= 2:
        out.append(chips[:, :, ::-1])
    if views >= 8:
        for turn in (1, 2, 3):
            out.append(np.rot90(chips, turn, axes=(1, 2)))
            out.append(np.rot90(chips[:, :, ::-1], turn, axes=(1, 2)))
    return out


def describe(torch, trunk, chips: np.ndarray, views: int,
             net_px: int = NET_PX) -> list[np.ndarray]:
    """One (n, 512) array per view."""
    return [pooled_chips(torch, trunk, np.ascontiguousarray(view), net_px)
            for view in _views(chips, views)]


class Classifier:
    def __init__(self, classes, head, mean, std, views, net_px=NET_PX):
        self.classes = list(classes)
        self.head, self.mean, self.std, self.views = head, mean, std, views
        self.net_px = net_px

    def probabilities(self, torch, described: list[np.ndarray]) -> np.ndarray:
        total = None
        for X in described:
            x = torch.from_numpy(((np.asarray(X, np.float32) - self.mean)
                                  / self.std).astype(np.float32))
            with torch.inference_mode():
                p = torch.softmax(self.head(x), dim=1).numpy()
            total = p if total is None else total + p
        return total / len(described)

    def name(self, torch, trunk, chips: np.ndarray) -> np.ndarray:
        """(n, classes) probabilities for ``chips``."""
        if not len(chips):
            return np.zeros((0, len(self.classes)), np.float32)
        return self.probabilities(torch, describe(torch, trunk, chips,
                                                  self.views, self.net_px))


def label_chips(sources, classes, spec, rng, per_class: int = PER_CLASS,
                progress=None, should_stop=None):
    """(chips, targets, source index of each): the snippets of the taught
    labels, at most ``per_class`` of a class (taken at random), read
    image by image."""
    index = {name: i for i, name in enumerate(classes)}
    by_class: dict = {}
    for s, source in enumerate(sources):
        for k, (_x, _y, name) in enumerate(source.objects):
            if name in index:
                by_class.setdefault(name, []).append((s, k))
    chosen = []
    for name in classes:
        items = by_class.get(name, [])
        if len(items) > per_class:
            picks = rng.choice(len(items), per_class, replace=False)
            items = [items[i] for i in sorted(picks)]
        chosen += items
    by_source: dict = {}
    for s, k in chosen:
        by_source.setdefault(s, []).append(k)
    chips, targets, owners = [], [], []
    done = 0
    for s, ks in by_source.items():
        if should_stop is not None and should_stop():
            raise Stopped()
        source = sources[s]
        if progress is not None:
            progress(f"Reading snippets of {source.name}", done, len(chosen))
        done += len(ks)
        try:
            with source.resampled() as reader:
                cut = reader.chips([source.objects[k][0] for k in ks],
                                   [source.objects[k][1] for k in ks],
                                   spec.pixels)
        except Exception:  # noqa: BLE001 - an unreadable image is left out
            continue
        chips.append(cut)
        targets += [index[source.objects[k][2]] for k in ks]
        owners += [s] * len(ks)
    if not chips:
        return (np.zeros((0, spec.pixels, spec.pixels, 3), np.uint8),
                np.zeros(0, np.int64), np.zeros(0, np.int64))
    return (np.concatenate(chips), np.asarray(targets, np.int64),
            np.asarray(owners, np.int64))


def fit_classifier(torch, described: list[np.ndarray], targets: np.ndarray,
                   classes, views: int, net_px: int = NET_PX, seed: int = 0,
                   should_stop=None) -> Classifier:
    """From each label's views (describe) - every view an example."""
    X = np.concatenate(described)
    y = np.tile(targets, len(described))
    head, mean, std = _fit(torch, X, y, len(classes), seed,
                           steps=NAMER_STEPS, should_stop=should_stop)
    return Classifier(classes, head, mean, std, views, net_px)


def name_proposals(torch, trunk, classifier: Classifier, reader, proposals,
                   size: int):
    """Give each of ``proposals`` (on the image ``reader`` reads) the
    classifier's class and how sure it is; returns them."""
    if not proposals:
        return proposals
    chips = reader.chips([q.x for q in proposals], [q.y for q in proposals],
                         size)
    probs = classifier.name(torch, trunk, chips)
    for q, row in zip(proposals, probs):
        best = int(np.argmax(row))
        q.class_name = classifier.classes[best]
        q.class_score = float(row[best])
    return proposals
