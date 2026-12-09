"""Trains the detector on a project's labelled images, scans the images
nobody has labelled, and says how well it did (branch blind-detection).

    .venv\\Scripts\\python.exe research\\detect_check.py <project.geolabel>
        [--metres 32] [--pixels 100] [--threshold 0.5]
        [--check 0.25]          hold back this share of the labelled
                                images, train on the rest and score it on
                                them first - what a user would see before
                                running it blind
        [--truth truth.json]    where the unlabelled images' objects really
                                are, to score the blind run (test imagery)
        [--review out.json]     the proposals as a Model Review file
        [--classify-views 8]    name each proposal's class with a second
                                look at its own snippet (classify.py), 1,
                                2 or 8 views; 0 leaves the scan's class
        [--classify-net-px 224] enlarge each snippet to this before the
                                second look (0: as cut; 224 default)

Images: labelled = any label on it (every object on it labelled); hard
negative sources with no labels = all background; the rest are scanned.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.detection import classify, evaluate, review_file, scan, train  # noqa: E402
from app.detection.features import load_trunk  # noqa: E402
from app.detection.snippet import SnippetSpec, metres_per_pixel  # noqa: E402
from app.labels import LabelProject  # noqa: E402

FLOOR = 0.1                     # proposals kept for scoring, whatever --threshold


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
        print("  recall by class at 0.5: " + ", ".join(
            f"{name} {value:.0%}" for name, value in by_class.items()))


def label_radius(image, spec: SnippetSpec) -> float:
    """A label is found within a quarter of the snippet's side."""
    per_pixel = metres_per_pixel(image)
    return 0.25 * spec.metres / per_pixel[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--metres", type=float, default=32.0)
    parser.add_argument("--pixels", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--check", type=float, default=0.25)
    parser.add_argument("--truth")
    parser.add_argument("--review")
    parser.add_argument("--negatives", type=int, default=400)
    parser.add_argument("--mining", type=int, default=1)
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--classify-views", type=int, default=0)
    parser.add_argument("--classify-net-px", type=int,
                        default=classify.NET_PX)
    args = parser.parse_args()

    import torch
    spec = SnippetSpec(args.metres, args.pixels)
    project = LabelProject.load(args.project)
    images = sorted(project.images.values(), key=lambda i: i.name)
    labelled = [i for i in images if i.labels]
    sources = [i for i in images
               if not i.labels and getattr(i, "hard_negative_source", False)]
    targets = [i for i in images if not i.labels and i not in sources]
    counts = Counter(l.class_name for i in labelled for l in i.labels)
    classes = sorted(c for c, n in counts.items() if n >= args.min_per_class)
    print(f"{len(labelled)} labelled images ({sum(counts.values())} labels), "
          f"{len(sources)} background-only, {len(targets)} to scan; "
          f"classes {', '.join(f'{c} {counts[c]}' for c in classes)}")
    print(f"snippet: {spec.metres:g} m square -> {spec.pixels} x "
          f"{spec.pixels} px")

    trunk = load_trunk(torch)
    began = time.perf_counter()
    keep = args.classify_views > 0
    prepared = [p for p in (train.prepare(torch, trunk, i, spec, keep)
                            for i in labelled + sources) if p is not None]
    print(f"read and described {len(prepared)} training images in "
          f"{time.perf_counter() - began:.1f} s "
          f"(resampled to {prepared[0].shape[1]} px wide and more)")
    net = classify.load_net(torch) if keep else None

    def second_look(training):
        if not keep:
            return None
        began = time.perf_counter()
        classifier = classify.train_classifier(
            torch, net, training, classes, spec.pixels, args.classify_views,
            seed=args.seed, net_px=args.classify_net_px)
        print(f"class namer ({args.classify_views} views, "
              f"{args.classify_net_px or spec.pixels} px) trained in "
              f"{time.perf_counter() - began:.1f} s")
        return classifier

    def look(classifier, p, found):
        if classifier is not None:
            classify.name_classes(torch, net, classifier, p, found, spec.pixels)
        return found

    if args.check > 0:
        rng = np.random.default_rng(args.seed)
        held_count = max(1, int(round(args.check * len([p for p in prepared
                                                        if p.image.labels]))))
        candidates = [p for p in prepared if p.image.labels]
        held = set(id(p) for p in rng.choice(
            np.array(candidates, dtype=object), held_count, replace=False))
        training = [p for p in prepared if id(p) not in held]
        detector = train.train(torch, training, classes, spec, args.negatives,
                               args.mining, seed=args.seed)
        namer = second_look(training)
        proposals, known = [], []
        for p in prepared:
            if id(p) not in held:
                continue
            proposals += look(namer, p,
                              scan.find_objects(torch, detector, p, FLOOR))
            known += [evaluate.Known(p.image.name, l.pixel_x, l.pixel_y,
                                     l.class_name, label_radius(p.image, spec))
                      for l in p.image.labels]
        records = evaluate.match(proposals, known)
        show(f"Check on {held_count} held-back labelled images",
             evaluate.summary(records, known, held_count),
             evaluate.per_class_recall(records, known, 0.5))

    detector = train.train(torch, prepared, classes, spec, args.negatives,
                           args.mining, seed=args.seed)
    report = detector.report
    print(f"\ntrained on {report['positives']} object snippets and "
          f"{report['negatives']} background (+{sum(report['mined'])} hard "
          f"negatives) in {report['seconds']:.1f} s")
    namer = second_look(prepared)
    truth: dict[str, list[dict]] = {}
    if args.truth:
        for record in json.loads(Path(args.truth).read_text()):
            truth.setdefault(Path(record["image"]).stem, []).append(record)

    began = time.perf_counter()
    proposals = []
    named = right = 0
    for image in targets:
        p = train.prepare(torch, trunk, image, spec, keep)
        if p is not None:
            proposals += look(namer, p,
                              scan.find_objects(torch, detector, p, FLOOR))
            objects = [r for r in truth.get(image.name, ())
                       if not r.get("decoy") and r["class"] in classes]
            if namer is not None and objects:
                said = classify.name_places(
                    torch, net, namer, p, [r["x"] for r in objects],
                    [r["y"] for r in objects], spec.pixels)
                named += len(objects)
                right += sum(s == r["class"] for s, r in zip(said, objects))
    seconds = time.perf_counter() - began
    print(f"scanned {len(targets)} images in {seconds:.1f} s "
          f"({seconds / max(1, len(targets)):.2f} s each)")
    if named:
        print(f"class namer at the true places: {right / named:.1%} of "
              f"{named}")
    if args.review:
        written = review_file.write(
            args.review, [p for p in proposals if p.score >= args.threshold])
        print(f"{written} proposals at {args.threshold} or above -> "
              f"{args.review}")
    if args.truth:
        names = {i.name for i in targets}
        known = [evaluate.Known(
            name, record["x"], record["y"], record["class"],
            record.get("side_px", 0) / 2.0, record.get("decoy", False))
            for name, records in truth.items() if name in names
            for record in records]
        records = evaluate.match(proposals, known)
        show(f"Blind run on {len(targets)} unlabelled images",
             evaluate.summary(records, known, len(targets)),
             evaluate.per_class_recall(records, known, 0.5))


if __name__ == "__main__":
    main()
