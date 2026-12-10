"""Trains the detector on a project's labelled images, scans the images
nobody has labelled, and says how well it did - through the app's own
code (app/detection/session.py), as Labels > Find Objects... runs it.

    .venv\\Scripts\\python.exe research\\detect_check.py <project.geolabel>
        [--metres 32] [--pixels 100] [--threshold 0.5]
        [--views 8]             the second look's views: 1, 2 or 8;
                                0 leaves the scan's class
        [--mining 1] [--ratio 10] [--batch 64] [--epochs 100]
        [--split 70 15 15]
        [--set file.h5]         the training set (default: beside the
                                project, one a size; it is added to)
        [--truth truth.json]    where the unlabelled images' objects really
                                are, to score the blind run (test imagery)
        [--review out.json]     the proposals as a Model Review file
        [--keep detector.h5]    keep the trained detector in that file
        [--detector file.h5]    scan with a detector kept before (by
                                either app), without training: its own
                                square and second look, this threshold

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

from app.detection import evaluate, session, trainingset, update  # noqa: E402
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
    parser.add_argument("--ratio", type=float, default=10.0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--split", type=int, nargs=3, default=[70, 15, 15])
    parser.add_argument("--set")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--mining", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--truth")
    parser.add_argument("--review")
    parser.add_argument("--keep")
    parser.add_argument("--detector")
    args = parser.parse_args()

    project = LabelProject.load(args.project)
    settings = session.Settings(
        metres=args.metres, pixels=args.pixels, mining=args.mining,
        second_look=args.views > 0, views=max(1, args.views),
        split=list(args.split), ratio=args.ratio, batch=args.batch,
        epochs=args.epochs, threshold=args.threshold, seed=args.seed)
    spec = settings.spec()
    images = [image.path for image in project.images.values()]
    notes = read_notes(proposals_path(args.project), images)
    facts = update.project_facts(project, spec, notes)
    set_path = Path(args.set) if args.set else trainingset.default_path(
        args.project, spec.metres, spec.pixels)
    print(f"{len(facts.images)} images to learn from "
          f"({sum(len(f.labels) for f in facts.images)} labels, "
          f"{sum(f.complete for f in facts.images)} fully labelled); "
          f"snippet {spec.metres:g} m -> {spec.pixels} px; training set "
          f"{set_path}")

    last = [0.0]

    def progress(text, done, total):
        now = time.perf_counter()
        if now - last[0] > 10:
            last[0] = now
            print(f"  {text} ({done}/{total})", flush=True)
    from app.detection import model as model_file
    from app.detection.features import torch_module
    if args.detector:
        model = model_file.load(torch_module(), args.detector)
        print(f"detector {args.detector}: {model.spec.metres:g} m -> "
              f"{model.spec.pixels} px, {', '.join(model.classes)}; trained "
              f"{model.trained_at}; second look "
              f"{'yes' if model.namer is not None else 'no'}")
    else:
        result = session.train_job(facts, session.class_order(project),
                                   settings, set_path, "", progress)
        model = result.model
        print(f"trained in {result.seconds:.1f} s; the update "
              f"{result.applied.added}, {result.applied.removed} set aside; "
              f"mined {result.mined}")
        if args.keep:
            model_file.save(torch_module(), model, args.keep)
            print(f"kept as {args.keep}")
    print(f"head report {model.detector.report}")
    print(session.scores_summary(model.scores))
    if model.scores and model.scores.get("detector"):
        print("  per class: " + ", ".join(
            f"{name} R{c['recall'] or 0:.2f} P{c['precision'] or 0:.2f}"
            for name, c in model.scores["detector"]["classes"].items()))

    targets, no_ground = session.scan_sources(
        project.images.values(), model.spec, notes)
    began = time.perf_counter()
    floor = min(0.1, args.threshold) if args.truth else args.threshold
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
