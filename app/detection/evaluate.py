"""Proposals against objects whose places are known.

A proposal finds an object when it lies within the object's radius and the
object has not been found by a surer proposal. Every other proposal is a
false alarm; one on a decoy (a known thing that is not one of the classes)
is counted apart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Known:
    image: str                  # the image's name
    x: float                    # original pixels
    y: float
    class_name: str
    radius: float               # original pixels within which it is found
    decoy: bool = False


def match(proposals, known: list[Known]) -> list[dict]:
    """One record per proposal (surest first, image by image): its score,
    whether it found an object, whether it named the class, whether it lay
    on a decoy."""
    by_image: dict[str, list[Known]] = {}
    for k in known:
        by_image.setdefault(k.image, []).append(k)
    records = []
    for name in sorted({p.image.name for p in proposals}
                       | set(by_image)):
        objects = [k for k in by_image.get(name, []) if not k.decoy]
        decoys = [k for k in by_image.get(name, []) if k.decoy]
        found = [False] * len(objects)
        mine = sorted((p for p in proposals if p.image.name == name),
                      key=lambda p: -p.score)
        for p in mine:
            best, best_d = -1, None
            for i, k in enumerate(objects):
                if found[i]:
                    continue
                d = (p.x - k.x) ** 2 + (p.y - k.y) ** 2
                if d <= k.radius ** 2 and (best_d is None or d < best_d):
                    best, best_d = i, d
            on_decoy = best < 0 and any(
                (p.x - k.x) ** 2 + (p.y - k.y) ** 2 <= k.radius ** 2
                for k in decoys)
            if best >= 0:
                found[best] = True
            records.append({
                "image": name, "score": p.score, "hit": best >= 0,
                "class_right": best >= 0
                and objects[best].class_name == p.class_name,
                "class": objects[best].class_name if best >= 0 else None,
                "decoy": on_decoy})
    return records


def summary(records: list[dict], known: list[Known], images: int,
            thresholds=(0.3, 0.5, 0.7, 0.9)) -> dict:
    """Average precision over every threshold, and at each of
    ``thresholds``: proposals, objects found, recall, precision, false
    alarms per image (of them on decoys), class right among those found."""
    total = sum(1 for k in known if not k.decoy)
    ordered = sorted(records, key=lambda r: -r["score"])
    hits = np.cumsum([r["hit"] for r in ordered]) if ordered else np.zeros(0)
    seen = np.arange(1, len(ordered) + 1)
    precision = hits / np.maximum(seen, 1)
    recall = hits / max(total, 1)
    # Area under the precision-recall curve, precision made non-increasing.
    ap = 0.0
    if len(ordered):
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        steps = np.diff(np.concatenate([[0.0], recall]))
        ap = float((steps * envelope).sum())
    rows = []
    for t in thresholds:
        chosen = [r for r in records if r["score"] >= t]
        found = [r for r in chosen if r["hit"]]
        false = [r for r in chosen if not r["hit"]]
        rows.append({
            "threshold": t, "proposals": len(chosen), "found": len(found),
            "recall": len(found) / max(total, 1),
            "precision": len(found) / max(len(chosen), 1),
            "false_per_image": len(false) / max(images, 1),
            "false_on_decoys": sum(r["decoy"] for r in false),
            "class_right": sum(r["class_right"] for r in found)
            / max(len(found), 1)})
    return {"objects": total, "images": images, "average_precision": ap,
            "rows": rows}


def per_class_recall(records: list[dict], known: list[Known],
                     threshold: float) -> dict:
    found: dict[str, int] = {}
    for r in records:
        if r["hit"] and r["score"] >= threshold:
            found[r["class"]] = found.get(r["class"], 0) + 1
    totals: dict[str, int] = {}
    for k in known:
        if not k.decoy:
            totals[k.class_name] = totals.get(k.class_name, 0) + 1
    return {name: found.get(name, 0) / n for name, n in sorted(totals.items())}
