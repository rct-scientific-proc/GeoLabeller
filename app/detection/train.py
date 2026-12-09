"""What an object is, learned from the training set (trainingset.py).

Ryan, 2026-12-09: an image with any label on it has every object on it
labelled. So on a labelled image the snippet on a label is an example of
its class, and every snippet well away from all labels is an example of
background - decoys, tracks, texture and all (the hard negatives).

The head is small (512 -> 256 -> classes + background) and learns on
ResNet18's frozen descriptions of each place as the scan computes them:
the cells round it, with their context, pooled (features.read_places).
2026-12-09, on the CIFAR test set: a lone snippet's own description
learnt this way scored 0.66 average precision on the scan, the scan's
own description 0.94 - the head must learn from what it will be shown.

It learns with the focal loss (``fit_focal``), MIC's: each example's loss
scaled by (1 - p)^gamma, so the many easy background examples count for
little, and by a weight for its class - the background's HN_ALPHA, each
class's by how few examples it has.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .snippet import Resampled, SnippetSpec, resampled_size


class Stopped(Exception):
    """The user asked to stop."""


@dataclass
class Source:
    """One image as the detector sees it, taken from the project on the
    GUI thread (the project may change while a job runs). Places are
    original pixels."""
    path: str
    name: str
    group: str
    width: int                  # original pixels
    height: int
    scale: tuple                # resampled px per original px (scale_of)
    display: object = None      # the group's DisplaySettings
    objects: list = field(default_factory=list)   # (x, y, class) taught
    others: list = field(default_factory=list)    # (x, y): not background,
                                                  # not taught (rejected, or
                                                  # a class left out)
    ignored: list = field(default_factory=list)   # (x, y): background
    complete: bool = False      # every object on it is labelled

    def resampled(self) -> Resampled:
        return Resampled(self.path, self.scale, self.display)

    def factors(self) -> tuple[float, float]:
        out_w, out_h = resampled_size(self.width, self.height, self.scale)
        return out_w / self.width, out_h / self.height

    def size(self) -> tuple[int, int]:
        return resampled_size(self.width, self.height, self.scale)


@dataclass
class Detector:
    spec: SnippetSpec
    classes: list[str]          # object classes; the head's 0 is background
    mean: np.ndarray
    std: np.ndarray
    head: object                # torch module
    report: dict = field(default_factory=dict)

    def probabilities(self, torch, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(((np.asarray(X, np.float32) - self.mean)
                              / self.std).astype(np.float32))
        self.head.eval()                # dropout off, whoever had it on
        with torch.inference_mode():
            return torch.softmax(self.head(x), dim=1).numpy()


def make_head(torch, inputs: int, outputs: int):
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(256, outputs))


SPREAD_FLOOR = 0.1


def spread(X: np.ndarray) -> np.ndarray:
    """Each feature's standard deviation, never under SPREAD_FLOOR of the
    typical one. Many of ResNet's features are nearly always zero after
    its last ReLU: divided by their own tiny spread, a little of one on
    ground unlike any it learnt from becomes a huge number and the head
    is certain of an object there (2026-12-09: 50 false places on the
    bare ground of an image at another resolution).

    When most features never vary (few rows), the typical spread is that
    of those that do; when none does, there is none to go by and the
    features are left as they are (2026-12-09: the floor was nought and
    a feature that never varied was magnified a millionfold)."""
    std = X.std(axis=0)
    typical = float(np.median(std))
    if typical == 0.0:
        varying = std[std > 0]
        if not len(varying):
            return np.ones_like(std) + 1e-6
        typical = float(np.median(varying))
    floor = SPREAD_FLOOR * typical
    return np.maximum(std, floor) + 1e-6


# -- focal loss (2026-12-09, Ryan: "a modern focal loss for imbalanced
# datasets"), MIC's (MIC/losses.py) with its defaults --------------------------

GAMMA = 2.0                     # focusing: easy examples count for little
HN_ALPHA = 0.25                 # the background's weight; MIC's --hn-alpha
CLASS_BETA = 0.999              # class-balanced weights (Cui et al. 2019)
PATIENCE = 10                   # epochs without a better validation loss
LEARNING_RATE = 1e-3


def class_alphas(counts, hn_alpha: float = HN_ALPHA,
                 beta: float = CLASS_BETA,
                 background: bool = True) -> np.ndarray:
    """The focal loss's weight of each output: the background (output 0,
    unless ``background`` is False) ``hn_alpha``; each class by its
    effective number of examples, (1 - beta) / (1 - beta^n) - a rare
    class weighs more, a common one less - scaled so the classes'
    weights average 1 (MIC's --class-alpha-auto)."""
    counts = np.asarray(counts, np.float64)
    genuine = np.maximum(counts[1:] if background else counts, 1.0)
    weight = (1.0 - beta) / (1.0 - np.power(beta, genuine))
    weight = weight / weight.mean() if len(weight) else weight
    head = [hn_alpha] if background else []
    return np.concatenate([head, weight]).astype(np.float32)


def focal_loss(torch, logits, target, alpha, gamma: float = GAMMA):
    """FL = -alpha[y] (1 - p_y)^gamma log p_y, averaged."""
    logp = torch.log_softmax(logits, dim=1)
    logp_t = logp.gather(1, target[:, None]).squeeze(1)
    p_t = logp_t.exp()
    return (-alpha[target] * (1.0 - p_t) ** gamma * logp_t).mean()


@dataclass
class Fitted:
    head: object
    mean: np.ndarray
    std: np.ndarray
    epochs: int                 # run
    best_epoch: int             # the one kept
    loss: float                 # its validation loss (training's, without)


def fit_focal(torch, X: np.ndarray, y: np.ndarray, split: np.ndarray,
              outputs: int, batch: int = 64, max_epochs: int = 100,
              patience: int = PATIENCE, seed: int = 0, alpha=None,
              gamma: float = GAMMA, progress=None,
              should_stop=None) -> Fitted:
    """A head learnt on the rows of ``X`` whose ``split`` is train, in
    batches of ``batch``, epoch by epoch with the focal loss; after each
    epoch the loss on the validation rows, and the head of the best
    epoch kept - stopping when ``patience`` epochs pass without a better
    one. Without validation rows, the training loss decides.

    Its draws (the head's first weights, dropout, the order of the rows)
    come from ``seed``, and the rest of the process draws afterwards as
    it would have without it (2026-12-09: it once reseeded PyTorch's
    generator for the whole process)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _fit_focal(torch, X, y, split, outputs, batch, max_epochs,
                          patience, seed, alpha, gamma, progress,
                          should_stop)


def _fit_focal(torch, X, y, split, outputs, batch, max_epochs, patience,
               seed, alpha, gamma, progress, should_stop) -> Fitted:
    from .trainingset import TRAIN, VALIDATE
    generator = torch.Generator().manual_seed(seed)
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.int64)
    split = np.asarray(split)
    train_rows = np.flatnonzero(split == TRAIN)
    check_rows = np.flatnonzero(split == VALIDATE)
    if not len(train_rows):
        raise ValueError("nothing in the training split to learn from")
    if not len(check_rows):
        check_rows = train_rows
    # Once a NaN or infinity here left no epoch best, and PyTorch said
    # "Expected state_dict to be dict-like" (2026-12-09).
    if not (np.isfinite(X[train_rows]).all()
            and np.isfinite(X[check_rows]).all()):
        raise ValueError("a description to learn from is not a number "
                         "(NaN or infinity): the training set is damaged")
    max_epochs = max(1, int(max_epochs))    # and said so in the progress
    mean = X[train_rows].mean(axis=0)
    std = spread(X[train_rows])

    # Only the rows learnt from and checked on are normalised: the test
    # rows were once a second copy of the whole set.
    def normalised(rows):
        return (torch.from_numpy(((X[rows] - mean) / std).astype(np.float32)),
                torch.from_numpy(y[rows]))
    train_x, train_t = normalised(train_rows)
    check_x, check_t = ((train_x, train_t) if check_rows is train_rows
                        else normalised(check_rows))
    if alpha is None:
        alpha = class_alphas(np.bincount(y[train_rows], minlength=outputs))
    alpha = torch.as_tensor(np.asarray(alpha, np.float32))
    head = make_head(torch, X.shape[1], outputs)
    optimiser = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE,
                                  weight_decay=1e-4)
    batch = max(1, int(batch))
    best, best_state, best_epoch, waited, epochs = math.inf, None, 0, 0, 0
    for epoch in range(max_epochs):
        if should_stop is not None and should_stop():
            raise Stopped()
        head.train()
        order = torch.randperm(len(train_rows), generator=generator)
        for start in range(0, len(order), batch):
            pick = order[start:start + batch]
            optimiser.zero_grad()
            focal_loss(torch, head(train_x[pick]), train_t[pick], alpha,
                       gamma).backward()
            optimiser.step()
        head.eval()
        with torch.inference_mode():
            loss = float(focal_loss(torch, head(check_x), check_t, alpha,
                                    gamma))
        epochs = epoch + 1
        if progress is not None:
            progress(f"Learning: epoch {epochs}, validation loss {loss:.4f}",
                     epochs, max_epochs)
        if loss < best - 1e-6:
            best, best_epoch, waited = loss, epochs, 0
            best_state = {k: v.detach().clone()
                          for k, v in head.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    if best_state is None:
        raise ValueError("the training went wrong: its loss was not a "
                         "number in any epoch")
    head.load_state_dict(best_state)
    head.eval()
    return Fitted(head, mean, std, epochs, best_epoch, best)
