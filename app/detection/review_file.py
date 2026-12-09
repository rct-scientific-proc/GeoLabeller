"""Proposals as a Model Review file: the format the ML team's files use
(app/model_review/source.py), so a person accepts, rejects or relabels
them in Model Review and imports the good ones as labels."""
from __future__ import annotations

import json
from pathlib import Path


def write(path, proposals) -> int:
    """Write ``proposals`` (scan.Proposal) to ``path``; how many."""
    chips = []
    for p in proposals:
        chips.append({
            "image": Path(p.image.path).name,
            "image_width": p.image.original_width,
            "image_height": p.image.original_height,
            "x": round(p.x, 1),
            "y": round(p.y, 1),
            "class": p.class_name,
            "score": round(p.score, 4),
            "description": f"Detector: {p.score:.0%} sure something is "
                           f"here, {p.class_score:.0%} that it is a "
                           f"{p.class_name}",
        })
    Path(path).write_text(json.dumps(chips, indent=1), encoding="utf-8")
    return len(chips)
