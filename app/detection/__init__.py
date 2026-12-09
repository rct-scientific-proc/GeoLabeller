"""Finding objects on images nobody has looked at yet, from what the
project's labels say an object is (branch blind-detection, 2026-12-09).

A proof of concept, Qt-free, before any window is built round it:

- snippet:   the square of ground looked at - metres on the ground, read
             from the original pixels and resampled to a fixed snippet size;
- features:  ResNet18 (ImageNet weights, frozen) run over a whole resampled
             image, pooled to one 512-number description per snippet place;
- train:     a small head learns the project's classes against background,
             from every labelled image (a labelled image has all its
             objects labelled), with a round of hard negatives;
- scan:      every place on an image scored, one proposal per object;
- evaluate:  proposals against known objects (recall, precision);
- review_file: proposals as a Model Review file, where a person accepts
             or rejects them.

Needs PyTorch and torchvision (requirements-ml.txt), as Model Review's
learning does.
"""
