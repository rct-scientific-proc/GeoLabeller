# Finding objects on images not yet looked at

Branch `blind-detection` (local, not pushed), started 2026-12-09.

The request (Ryan, 2026-12-05): "training a small model on already
labelled objects that can then be [run] blindly on other images not yet
viewed". It replaces the classical detectors (Find Candidates) that were
removed in 2.11.3.

## Decisions (Ryan, 2026-12-09)

1. Python first, then a port to GeoLabeller Slim. PyTorch goes in
   `python\.venv` (the CPU build, 2.15, is there already).
2. Three ways to run it:
   - **near this object:** the images round a chosen object;
   - **during cycling:** each new image as Cycle mode shows it;
   - **the whole selected group:** proposals for every image, corrected
     in Model Review.
3. An image with any label on it has every object on it labelled.
4. The snippet is a square of ground: the user gives its side in metres.
   It is read from the GeoTIFF's original pixels and resampled to a fixed
   snippet size in pixels (for example 100 x 100). This changed on
   2026-12-09 from a constant pixel square.
5. Proposals are checked in Model Review, never written straight into the
   project.
6. ResNet18 with ImageNet's weights.
7. Tested on real pictures with real classes: CIFAR-10's animals set into
   GeoTIFFs (test_project/detection, made by
   test_project/scripts/make_detection.py).

## How it works (app/detection, Qt-free)

| Step | Module | What it does |
|---|---|---|
| The square | `snippet.py` | Metres per pixel from the image's recorded ground size. The whole image is resampled so that the square is `pixels` across: averaged when shrinking, bicubic when enlarging, from full resolution. |
| Descriptions | `features.py` | ResNet18 without its pooling and last layer runs over the resampled image in 2048 px tiles, with a 128 px margin round each. That gives 512 numbers per 32 px cell. A snippet anywhere is the average of the cells it covers, weighted by how much of each it covers. |
| Training | `train.py` | Labels give the examples of their class: the label's place and 8 places a little either side of it. Places farther than half a snippet from every label are background. After a first fit, whatever the head is sure of away from every label goes back in as background (hard negatives), and it is fitted again. The head is 512 -> 256 -> classes + background, with class weights balanced (square-rooted). |
| Scan | `scan.py` | Places a sixth of a snippet apart. Something-is-here = 1 - P(background). It keeps local peaks above the threshold, no two within half a snippet, each placed at the weighted centre of its 3 x 3. |
| Second look | `classify.py` | Names each proposal's class again from its own snippet, cut exactly and enlarged (224 px). The whole of ResNet18 runs on it, over 1, 2 or 8 views, and a head trained the same way on the labels' snippets reads the result. |
| Scoring | `evaluate.py` | A proposal finds an object within its radius, surest first. It reports average precision, recall and precision at thresholds, false alarms per image (and how many of them were on decoys), and whether the class was right. |
| Out | `review_file.py` | A Model Review file (image, size, x, y, class, score, description). |

`tests/test_detection.py` tests the pieces. It covers the scale from
metres, resampling, pooling at the edges, cutting, the scan keeping one
proposal per object, scoring, and the review file read back by Model
Review. With ResNet18's weights present, it also runs a train-and-scan
across two resolutions (~17 s).

`research/detect_check.py <project>` runs the whole loop. It trains on the
labelled images, checks itself on held-back labelled images (`--check`),
scans the unlabelled ones, scores them against `--truth` when given, and
writes `--review`.

## Results

### The test set

`test_project/detection` has 40 scenes, each 1600 x 1600 px, at 0.4, 0.5
or 0.65 m a pixel (UTM). Each scene holds 5 of each of six CIFAR-10
animals (bird, cat, deer, dog, frog, horse), 14-20 m across, and 15
vehicles that are labelled as nothing (decoys). The animals are pasted
upright, some mirrored, never turned. Scenes 1-20 use CIFAR's training
pictures and are labelled. Scenes 21-40 use its test pictures and are
not labelled; `truth.json` says what is on them.

The pictures are CIFAR's 32 x 32, so an animal carries 32 px of detail
whatever size it is pasted at. The class is chance at 1 in 6 (17%).

### Detection: the square and the snippet size

Blind run on scenes 21-40 (600 animals, 300 decoys), threshold 0.5, the
class from the scan:

| Square | Snippet | Animal in px | Mining | AP | Recall | Precision | False/image | Class right | Scan s/image |
|---|---|---|---|---|---|---|---|---|---|
| 32 m | 64 px | 28-40 | 1 | 0.643 | 69.5% | 79.0% | 5.55 | 43% | 1.3 |
| 40 m | 100 px | 35-50 | 1 | 0.665 | 74.8% | 79.3% | 5.85 | 49% | 1.8 |
| 32 m | 100 px | 44-62 | 0 | 0.728 | 89.2% | 72.0% | 10.40 | 53% | 2.8 |
| 32 m | 100 px | 44-62 | 1 | 0.800 | 79.5% | 90.0% | 2.65 | 54% | 2.8 |
| 32 m | 100 px | 44-62 | 2 | 0.816 | 81.8% | 88.3% | 3.25 | 56% | 2.8 |
| 24 m | 100 px | 58-83 | 1 | 0.873 | 86.0% | 87.8% | 3.60 | 62% | 5.1 |
| 32 m | 160 px | 70-100 | 1 | 0.907 | 89.3% | 94.0% | 1.70 | 65% | ~7 |

- **What decides it is the object's size after resampling,** not the
  square or the snippet alone. AP climbs from 0.64 to 0.91 as an animal
  grows from about 30 to about 85 px, even though the detail in it is
  CIFAR's 32 px throughout. ResNet18 learnt ImageNet's objects at about
  224 px and recognises small ones poorly.
- **Cost is the resampled area:** time per image grows with
  (pixels / metres)². 32 m / 160 px is the best and the dearest.
- **One round of hard-negative mining** takes false alarms from 10.4 to
  2.65 a image (AP 0.73 to 0.80). A second round adds little.
- **The held-back check predicts the blind run:** at 32 m / 100 px,
  training on 15 labelled scenes and checking on 5 gave AP 0.799. The
  blind run gave 0.800. The app can show this number before anyone
  runs it blind.
- The scan is CPU only (torch 2.15 cpu, 20 cores). Times are for a
  1600 x 1600 image.

### Naming the class: a second look

The scan names the class from the cells round the place, which also see
the ground round the animal. `classify.py` takes a second look at each
proposal: it cuts the proposal's snippet exactly, runs it through the
whole of ResNet18 and asks a classifier trained the same way on the
labels' snippets. Class right among the animals found, threshold 0.5:

| Setting | Views | Network sees | Class right | At the true places |
|---|---|---|---|---|
| 32 m / 100 px, the scan's own | - | - | 54% | - |
| 32 m / 100 px | 8 | 100 px | 50% | 48% |
| 32 m / 100 px | 2 | 100 px | 53% | 57% |
| 32 m / 100 px | 2 | **224 px** | **71%** | 71% |
| 32 m / 160 px, the scan's own | - | - | 65% | - |
| 32 m / 160 px | 8 | 160 px | 57% | 58% |
| 24 m / 100 px, the scan's own | - | - | 62% | - |
| 24 m / 100 px | 2 | **224 px** | **77%** | 76% |

- **Enlarging the snippet to 224 px before the network** is the gain:
  +18 points at 32 m. It adds no detail; it puts the object at the size
  ResNet18 knows.
- The **eight views** (four turns, each also mirrored) cost about 3
  points here only because the test animals are never turned. In
  overhead imagery, where a boat or a vehicle lies at any angle, the
  turns are what the data looks like, so 8 should stay the default for
  real imagery. Making the test set turn its animals would show this.
- **The check still predicts the blind run with the second look.** At
  24 m / 100 px, 224 px, 2 views, held back (5 scenes): AP 0.888, recall
  86%, precision 85%, class right 74%. Blind (20 scenes): AP 0.873,
  recall 86%, precision 88%, class right 77%. All 588 proposals load into
  Model Review against the project (`match_candidates`: 588 of 588
  placed).
- "At the true places" is the classifier on the truth's own places.
  Close to the figure on proposals, so placement costs little.
- The second look costs about 0.7 s an image for ~30 proposals at
  224 px, 2 views. Its training takes 16 s.

### Recommended defaults (from this set)

- **Square:** about 1.5 x the largest object's length. **Snippet:**
  100 px. Then check that an object comes out at 60 px or more, and
  raise the pixels if not, at a cost of time.
- **Mining:** 1 round. **Threshold:** 0.5, which gave about 88%
  precision and 86% recall.
- **Second look:** on, 224 px; 8 views for overhead imagery (2 on this
  upright test set).

## Next

- A test set whose animals are turned at random, to set the second
  look's views on data that looks like overhead imagery.
- Run it on real imagery with real labels: the `large/` check (48 m ->
  100 px) gave AP 0.918 on synthetic shapes, but CIFAR is the only real
  test so far.
- Read through the app's Display Settings, as Model Review's chips are.
  Today it reads the first three bands, stretched if they are not 8-bit.
- Speed: ~10 s to describe a 6000 x 6000 image on this CPU.
- The three ways to run it, as windows: the group run first (Model
  Review), then near this object, then during cycling (read ahead, as the
  cycle's prefetch does).
- Keep the trained detector beside the project, and retrain when the
  labels change. Model Review's Ignore verdicts on proposals become hard
  negatives.
- Slim: export the trunk with dynamic height and width
  (models/make_resnet18_features.py exports 64 x 64 chips only). The head
  is trained in C++ as learn/head.cpp does, and the Python results serve
  as the test reference.
