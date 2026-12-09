"""A second look at each proposal, to name its class.

The scan reads ResNet18's cells off the whole picture, which is quick and
good at "something is here", but an object a third of a snippet wide is
described there by cells that also see its neighbours. Naming the class
is done again on the proposal's own snippet: cut out exactly (the square
of ground, resampled), run through the whole network as Model Review's
learner runs a chip, and given to a classifier trained the same way on
the labels' snippets.

Views: 1 the snippet as it is; 2 and its mirror; 8 the four quarter turns
of each (Model Review's eight). Training takes every view as an example,
a prediction averages over them.

``net_px`` enlarges each snippet (bilinear) before the network sees it:
ResNet18 learnt ImageNet's objects at about 224 px, and an object a half
of a 100 px snippet is small to it. 0 gives the snippet as cut. On
the CIFAR test set 224 px named the class right 71% of the time
against 53% as cut (research/DETECTION-PLAN.md).
"""
from __future__ import annotations

import numpy as np

from .features import IMAGENET_MEAN, IMAGENET_STD

NET_PX = 224                    # what the network sees (see above)


def load_net(torch):
    """ResNet18 with ImageNet's weights up to its 512 pooled numbers."""
    import torchvision
    net = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net.eval()
    return net


def cut(rgb: np.ndarray, xs, ys, size: int) -> np.ndarray:
    """(n, size, size, 3) snippets of ``rgb`` centred at (xs, ys), the
    picture mirrored where one runs off its edge."""
    pad = size
    padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    out = np.empty((len(xs), size, size, 3), np.uint8)
    for i, (x, y) in enumerate(zip(xs, ys)):
        left = int(round(x - size / 2.0)) + pad
        top = int(round(y - size / 2.0)) + pad
        out[i] = padded[top:top + size, left:left + size]
    return out


def _views(chips: np.ndarray, views: int) -> list[np.ndarray]:
    out = [chips]
    if views >= 2:
        out.append(chips[:, :, ::-1])
    if views >= 8:
        for turn in (1, 2, 3):
            out.append(np.rot90(chips, turn, axes=(1, 2)))
            out.append(np.rot90(chips[:, :, ::-1], turn, axes=(1, 2)))
    return out


def describe(torch, net, chips: np.ndarray, views: int,
             batch: int = 128, net_px: int = 0) -> list[np.ndarray]:
    """One (n, 512) array per view."""
    mean = np.array(IMAGENET_MEAN, np.float32) * 255.0
    std = np.array(IMAGENET_STD, np.float32) * 255.0
    out = []
    with torch.inference_mode():
        for view in _views(chips, views):
            parts = []
            for start in range(0, len(view), batch):
                x = (view[start:start + batch].astype(np.float32) - mean) / std
                x = torch.from_numpy(np.ascontiguousarray(
                    x.transpose(0, 3, 1, 2)))
                if net_px and net_px != x.shape[-1]:
                    x = torch.nn.functional.interpolate(
                        x, size=(net_px, net_px), mode="bilinear",
                        align_corners=False)
                parts.append(net(x).numpy())
            out.append(np.concatenate(parts) if parts
                       else np.zeros((0, 512), np.float32))
    return out


class Classifier:
    def __init__(self, classes, head, mean, std, views, net_px=0):
        self.classes = list(classes)
        self.head, self.mean, self.std, self.views = head, mean, std, views
        self.net_px = net_px

    def probabilities(self, torch, described: list[np.ndarray]) -> np.ndarray:
        total = None
        for X in described:
            x = torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))
            with torch.inference_mode():
                p = torch.softmax(self.head(x), dim=1).numpy()
            total = p if total is None else total + p
        return total / len(described)


def train_classifier(torch, net, prepared, classes, size: int, views: int,
                     seed: int = 0, net_px: int = NET_PX) -> Classifier:
    """From every label of ``classes`` on the prepared images (which must
    have kept their pixels)."""
    from .train import _fit
    index = {name: i for i, name in enumerate(classes)}
    X, y = [], []
    for p in prepared:
        labels = [l for l in p.image.labels if l.class_name in index]
        if not labels:
            continue
        xs, ys = p.to_resampled([l.pixel_x for l in labels],
                                [l.pixel_y for l in labels])
        for view in describe(torch, net, cut(p.rgb, xs, ys, size), views,
                             net_px=net_px):
            X.append(view)
            y.extend(index[l.class_name] for l in labels)
    X = np.concatenate(X)
    head, mean, std = _fit(torch, X, np.asarray(y, np.int64), len(classes),
                           seed, steps=1500)
    return Classifier(classes, head, mean, std, views, net_px)


def name_classes(torch, net, classifier: Classifier, prepared, proposals,
                 size: int):
    """Give each of ``proposals`` (on ``prepared``) the classifier's class
    and how sure it is; returns them."""
    if not proposals:
        return proposals
    xs, ys = prepared.to_resampled([q.x for q in proposals],
                                   [q.y for q in proposals])
    described = describe(torch, net, cut(prepared.rgb, xs, ys, size),
                         classifier.views, net_px=classifier.net_px)
    probs = classifier.probabilities(torch, described)
    for q, row in zip(proposals, probs):
        best = int(np.argmax(row))
        q.class_name = classifier.classes[best]
        q.class_score = float(row[best])
    return proposals


def name_places(torch, net, classifier: Classifier, prepared, xs, ys,
                size: int) -> list[str]:
    """The classifier's class at each place (original pixels)."""
    if len(xs) == 0:
        return []
    rx, ry = prepared.to_resampled(xs, ys)
    probs = classifier.probabilities(torch, describe(
        torch, net, cut(prepared.rgb, rx, ry, size), classifier.views,
        net_px=classifier.net_px))
    return [classifier.classes[int(i)] for i in np.argmax(probs, axis=1)]
