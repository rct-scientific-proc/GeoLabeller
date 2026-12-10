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
the class right 71% of the time against 53% as cut.

Views: 1 the snippet as it is; 2 and its mirror; 8 the four quarter turns
of each (Model Review's eight). Training takes every view as an example,
a prediction averages over them. Overhead imagery shows an object at any
angle, so 8 is the default; a set whose objects are always upright does
better on 2.
"""
from __future__ import annotations

import numpy as np

from .features import pooled_chips

NET_PX = 224                    # what the network sees (see above)
VIEWS = 8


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
             net_px: int = NET_PX, should_stop=None) -> list[np.ndarray]:
    """One (n, 512) array per view."""
    return [pooled_chips(torch, trunk, np.ascontiguousarray(view), net_px,
                         should_stop=should_stop)
            for view in _views(chips, views)]


class Classifier:
    def __init__(self, classes, head, mean, std, views, net_px=NET_PX):
        self.classes = list(classes)
        self.head, self.mean, self.std, self.views = head, mean, std, views
        self.net_px = net_px

    def probabilities(self, torch, described: list[np.ndarray]) -> np.ndarray:
        total = None
        self.head.eval()                # dropout off, whoever had it on
        for X in described:
            x = torch.from_numpy(((np.asarray(X, np.float32) - self.mean)
                                  / self.std).astype(np.float32))
            with torch.inference_mode():
                p = torch.softmax(self.head(x), dim=1).numpy()
            total = p if total is None else total + p
        return total / len(described)

    def name(self, torch, trunk, chips: np.ndarray,
             should_stop=None) -> np.ndarray:
        """(n, classes) probabilities for ``chips``."""
        if not len(chips):
            return np.zeros((0, len(self.classes)), np.float32)
        return self.probabilities(torch, describe(
            torch, trunk, chips, self.views, self.net_px, should_stop))


def name_proposals(torch, trunk, classifier: Classifier, reader, proposals,
                   size: int, should_stop=None):
    """Give each of ``proposals`` (on the image ``reader`` reads) the
    classifier's class and how sure it is; returns them. A stop asked for
    (``should_stop``) ends it with train.Stopped."""
    if not proposals:
        return proposals
    chips = reader.chips([q.x for q in proposals], [q.y for q in proposals],
                         size)
    probs = classifier.name(torch, trunk, chips, should_stop)
    for q, row in zip(proposals, probs):
        best = int(np.argmax(row))
        q.class_name = classifier.classes[best]
        q.class_score = float(row[best])
    return proposals
