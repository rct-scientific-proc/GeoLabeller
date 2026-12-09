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
| The square | `snippet.py` | Metres per pixel from the image's recorded ground size. The image is resampled so that the square is `pixels` across, a rectangle at a time (averaged when shrinking, bicubic when enlarging, from full resolution, mirrored past the edges), drawn as the app draws it (Display Settings: bands, stretch, gamma). A rectangle read alone equals the same rectangle of the whole resampled image. |
| Descriptions | `features.py` | ResNet18 without its pooling and last layer runs over a tile of the resampled image, with a margin of half a snippet plus 128 px round it. That gives 512 numbers per 32 px cell. A snippet anywhere is the average of the cells it covers, weighted by how much of each it covers. An all-black tile (no data) is background without running the network. |
| Training | `train.py` | It reads 512 px squares round the labels and ignored places, plus 2 random squares of each fully labelled image (at most 600 and 300). Labels give the examples of their class: the label's place and 8 places a little either side of it. Places more than half a snippet from every label are background: 40 a square, more when there are few squares (3000 in all). Ignored places are background. After a first fit, whatever the head is surest of away from every label goes back in as background (hard negatives, 15 a square), and it is fitted again. The head is 512 -> 256 -> classes + background, with class weights balanced (square-rooted); each feature is divided by its spread, never less than a tenth of the typical one. |
| Scan | `scan.py` | 2048 px tiles. Places a sixth of a snippet apart. Something-is-here = 1 - P(background). It keeps local peaks above the threshold, no two within half a snippet, each placed at the weighted centre of its 3 x 3. Small tiles give exactly what one big tile gives. |
| Second look | `classify.py` | Names each proposal's class again from its own snippet, cut exactly and enlarged (224 px). The whole of ResNet18 runs on it, over 1, 2 or 8 views, and a head trained the same way on the labels' snippets (300 a class at most) reads the result. |
| Scoring | `evaluate.py` | A proposal finds an object within its radius, surest first. It reports average precision, recall and precision at thresholds, false alarms per image (and how many of them were on decoys), and whether the class was right. |
| The detector | `model.py` | Both heads, their spreads, the settings, the check's scores and what it learnt from, in one file (`torch.save`, read with `weights_only`). |
| The proposals | `detections.py` | The file beside the project, in Model Review's format, written by the keep rule (in the app section). Also reads which labels came from proposals and where Ignore was said. |
| The jobs | `session.py` | What the project gives to learn from and to look at (the rules in the app section), and the training and scanning jobs the window runs on its thread. |
| The window | `window.py` | Labels > Find Objects... (the app section). |

`tests/test_detection.py` (51 tests) tests the engine. It covers the
scale from metres, a resampled rectangle against the whole, mirroring,
16-bit drawing, chips, pooling at the edges, peaks, tiles not changing
the scan, scoring, what a training learns from, the squares it reads,
the spread floor and the negatives a square, the proposals file's keep
rule (Find Candidates' hunt tests, ported), the notes, the detector file
read back, and, with ResNet18's weights present, a train-and-scan across
two resolutions (~20 s). `tests/test_find_objects_window.py` (30 tests)
covers the window and its main-window part with stand-ins for the
engine; twelve mutations of the window and the wiring are each caught.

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

### The app's engine on the same set (2026-12-09)

The pipeline as the app runs it - read in tiles, drawn through Display
Settings, the check first - at 24 m / 100 px, 2 views, through
`research/detect_check.py`:

| Run | AP | Recall | Precision | False/image | Class right | Scan s/image |
|---|---|---|---|---|---|---|
| Prototype (whole images) | 0.873 | 86.0% | 87.8% | 3.60 | 77% | 5.8 |
| App, 40 negatives a square | 0.852 | 85.8% | 85.1% | 4.50 | 73% | 6.9 |
| App, 100 negatives a square | 0.848 | 85.0% | 85.6% | 4.30 | 74% | 6.9 |

- Close to the prototype. The tiles' overlap costs about 20% more scan
  time; in exchange, memory stays bounded however large the image.
- The class figure moves by about 4 points with the order the second
  look's examples come in (its check: 77% against the prototype's 74%).
- More negatives a square did not help here (the held-back check fell
  from 0.81 to 0.73), so 40 stays; only small sets get more (below).
- Training took 214 s with the check, 470 s with another run beside it.

Two faults found by the end-to-end test (two small images at 0.5 m a
pixel, a third at 0.8 m):

- **The spread floor.** Many of ResNet's features are nearly always zero
  after its last ReLU. Divided by their own tiny spread, a little of one
  on ground unlike the training's became a huge number, and the head was
  certain (1.00) of an object there: 50 false places on the bare ground.
  Each feature's spread is now at least a tenth of the typical one. On
  CIFAR this changes nothing (no feature is that flat there).
- **Too few negatives on a small set.** Two small images gave 480
  negatives, and found 7-11 of the 12 objects across seeds. 3000 in all
  gives 9-12. Fitting takes as long whatever the count.

The misses that remain are rings on the image at 0.8 m: enlarged 3.2
times against the training's 2, they are blurrier. Imagery of mixed
sharpness is what a blur augmentation in training would address (Next).

### Recommended defaults (from this set)

- **Square:** about 1.5 x the largest object's length. **Snippet:**
  100 px. Then check that an object comes out at 60 px or more, and
  raise the pixels if not, at a cost of time.
- **Mining:** 1 round. **Threshold:** 0.5, which gave about 88%
  precision and 86% recall.
- **Second look:** on, 224 px; 8 views for overhead imagery (2 on this
  upright test set).

## In the app (2026-12-09, "go ahead and continue implementing the full feature")

Decisions I made building it. Each is easy to change.

1. **Labels > Find Objects...** opens a window where Find Candidates
   used to sit. It needs PyTorch, so it works only in source runs, as
   Model Review's training does; in the installed Python build the
   window opens with Train greyed out and says why. GeoLabeller Slim gets it in the port.
2. **What it learns from.** Every image in the project with a label on
   it.
   - An image counts as fully labelled when at least one of its labels
     was placed by a person. Labels accepted from the detector's own
     proposals (its file's notes say which) teach their class, but do
     not make the rest of their image background.
   - Hard-negative-source images teach background.
   - Ignore verdicts on the detector's proposals teach background at
     those spots.
   - Rejected labels (Snippet Editor Review) are neither object nor
     background.
   - Classes need at least 10 labels; any class can be unticked.
3. **It reads windows, not whole images.** Training reads squares
   round the labels plus some random background squares, capped in
   number. A scan reads the image in tiles. Either way, memory stays
   bounded on a 20,000 px image.
4. **The check comes first:** a quarter of the fully labelled images
   (from 4; at most 6 scanned) are held back. The window shows the
   scores, then trains on everything.
5. **The trained detector is kept beside the project**
   (`<project>.detector.pt`) and reloaded with the window. The window
   says when the labels have changed since it was trained.
6. **Proposals go into a file beside the project**
   (`<project>.detections.json`, Model Review's format). A run keeps
   every verdict already given, and everything on images it did not
   look at (Find Candidates' rule, restored from 2.11.2). A group run
   or a near-object run opens the file in Model Review.
7. **Which images are scanned:** only images with no labels that are
   not hard-negative sources.
   - **Group:** the selected group's images.
   - **Near this object:** the images covering a label's place (label
     right-click > Find Objects on Images Here).
   - **While cycling:** each image the cycle shows, and the next one
     read ahead. Its proposals are drawn on the map as dashed rings
     with class and score; they are not labels. They also go into the
     file for Model Review.

## Next

- A blur augmentation in training (each square also read from a
  coarser copy), for imagery of mixed sharpness.
- A test set whose animals are turned at random, to set the second
  look's views on data that looks like overhead imagery.
- Run it on real imagery with real labels: CIFAR is the only real test
  so far.
- Scan speed: about 7 s for a 1600 x 1600 image resampled to 2500 px.
  Larger tiles cut the overlap where memory allows.
- At release: a How-To chapter, and the release notes.
- Slim, after Ryan has tried the Python version: export the trunk with
  dynamic height and width (models/make_resnet18_features.py exports
  64 x 64 chips only). The heads are trained in C++ as learn/head.cpp
  does, and the Python results serve as the test reference.
