"""Labels > Find Objects...: finding objects on images nobody has looked
at yet, from what the project's labels say an object is (2026-12-09).

The engine is Qt-free; window.py is the only part that uses Qt.

- snippet:    the square of ground looked at - metres on the ground, read
              from the original pixels and resampled to a fixed snippet
              size, a rectangle at a time;
- features:   ResNet18 (ImageNet weights, frozen) run over a tile of the
              resampled image, pooled to one 512-number description per
              snippet place;
- train:      a small head learns the project's classes against
              background, tile by tile (an image with any label has all
              its objects labelled), with a round of hard negatives;
- classify:   the second look - each proposal's class named again from
              its own snippet, enlarged;
- scan:       every place on an image scored, tile by tile, one proposal
              per object;
- evaluate:   proposals against known objects (recall, precision);
- model:      the trained detector, kept beside the project;
- detections: the proposals file beside the project, which Model Review
              opens, keeping what was said of earlier proposals;
- session:    what the project gives to learn from and to look at, and the
              training and scanning jobs the window runs;
- window:     the Find Objects window.

Needs PyTorch and torchvision (requirements-ml.txt), as Model Review's
learning does; imported through importlib, so the installed build (which
leaves PyTorch out) still freezes.
"""
