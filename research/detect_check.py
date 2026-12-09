"""Trains the detector on a project's labelled images, scans the images
nobody has labelled, and says how well it did - through the app's own
code (app/detection/session.py), as Labels > Find Objects... runs it.

    .venv\\Scripts\\python.exe research\\detect_check.py <project.geolabel>
        [--metres 32] [--pixels 100] [--threshold 0.5]
        [--no-check]            skip the held-back check
        [--views 8]             the second look's views: 1, 2 or 8;
                                0 leaves the scan's class
        [--mining 1]
        [--truth truth.json]    where the unlabelled images' objects really
                                are, to score the blind run (test imagery)
        [--review out.json]     the proposals as a Model Review file

Images: labelled = any label on it (every object on it labelled); hard
negative sources = all background; the rest are scanned.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.detection import evaluate, session  # noqa: E402
from app.detection.detections import (proposals_path,  # noqa: E402
                                      read_notes)
from app.labels import LabelProject  # noqa: E402


@dataclass
class _Image:
    name: str


@dataclass
class _Found:
    image: _Image
    x: float
    y: float
    class_name: str
    score: float


def show(title: str, result: dict, by_class: dict | None = None):
    print(f"\n{title}: {result['objects']} objects on {result['images']} "
          f"images, average precision {result['average_precision']:.3f}")
    print("  threshold  proposals  found  recall  precision  false/image  "
          "(on decoys)  class right")
    for row in result["rows"]:
        print(f"  {row['threshold']:9.2f}  {row['proposals']:9d}  "
              f"{row['found']:5d}  {row['recall']:6.1%}  "
              f"{row['precision']:9.1%}  {row['false_per_image']:11.2f}  "
              f"{row['false_on_decoys']:11d}  {row['class_right']:11.1%}")
    if by_class:
        print("  recall by class: " + ", ".join(
            f"{name} {value:.0%}" for name, value in by_class.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--metres", type=float, default=32.0)
    parser.add_argument("--pixels", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--mining", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--truth")
    parser.add_argument("--review")
    args = parser.parse_args()

    project = LabelProject.load(args.project)
    settings = session.Settings(
        metres=args.metres, pixels=args.pixels, mining=args.mining,
        second_look=args.views > 0, views=max(1, args.views),
        check=not args.no_check, threshold=args.threshold, seed=args.seed)
    spec = settings.spec()
    images = [image.path for image in project.images.values()]
    notes = read_notes(proposals_path(args.project), images)
    classes = session.taught_classes(project, settings, notes)
    gathered = session.training_sources(project, settings, notes, classes)
    print(f"{len(gathered.sources)} images to learn from "
          f"({sum(len(s.objects) for s in gathered.sources)} labels, "
          f"{sum(s.complete for s in gathered.sources)} fully labelled); "
          f"classes {', '.join(classes)}; "
          f"snippet {spec.metres:g} m -> {spec.pixels} px")

    def progress(text, done, total):
        pass
    result = session.train_job(gathered.sources, classes, settings,
                               gathered.signature, progress)
    model = result.model
    print(f"trained in {result.seconds:.1f} s on {model.counts}; "
          f"head report {model.detector.report}")
    print(session.check_summary(result.check) or
          f"no check: {result.check_note}")

    targets, no_ground = session.scan_sources(
        project.images.values(), spec, notes)
    began = time.perf_counter()
    floor = session.evaluate_floor(settings) if args.truth else args.threshold
    scanned = session.scan_job(targets, model, floor, progress)
    seconds = time.perf_counter() - began
    print(f"scanned {len(targets)} images in {seconds:.1f} s "
          f"({seconds / max(1, len(targets)):.2f} s each); "
          f"{scanned.summary()}")
    if args.review:
        chosen = [r for r in scanned.records if r["score"] >= args.threshold]
        Path(args.review).write_text(json.dumps(chosen, indent=1),
                                     encoding="utf-8")
        print(f"{len(chosen)} proposals at {args.threshold} or above -> "
              f"{args.review}")
    if args.truth:
        names = {Path(s.path).stem for s in targets}
        known = [evaluate.Known(
            Path(r["image"]).stem, r["x"], r["y"], r["class"],
            r.get("side_px", 0) / 2.0, r.get("decoy", False))
            for r in json.loads(Path(args.truth).read_text())
            if Path(r["image"]).stem in names]
        found = [_Found(_Image(Path(r["image"]).stem), r["x"], r["y"],
                        r["class"], r["score"]) for r in scanned.records]
        records = evaluate.match(found, known)
        show(f"Blind run on {len(targets)} unlabelled images",
             evaluate.summary(records, known, len(targets),
                              thresholds=(0.3, 0.5, 0.7, 0.9)),
             evaluate.per_class_recall(records, known, args.threshold))


if __name__ == "__main__":
    main()
