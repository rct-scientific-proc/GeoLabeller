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

   Later that day, having tried it, Ryan kept only the group run: "I
   think the 'run on non labelled images in group' is the best way
   forward. During cycle mode it really slows down processing and
   labelling. Lets remove both of the other ways to run the detector in
   place of the group run." The near-object run (a label's right-click)
   and the look while cycling (with its dashed rings on the map) are
   gone; the port to Slim has the group run only.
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
8. The two apps share their files (asked before the port, answered "Share
   them"). The detector is one HDF5 file both read and write
   (`<project>.detector.h5`, format 3). The trunk is ResNet18's ImageNet
   weights rounded to half precision, as GeoLabeller Slim ships them, so
   either app can add to a training set the other cut. Files kept before
   (`.detector.pt`, formats 1 and 2) still load in this app.
9. Mining is made faster in both apps ("Faster in both"): it scans a fixed
   area of ground, in squares drawn at random across the labelled images,
   instead of 20 whole images. Progress moves square by square, and the
   mistakes come from the scan's own squares.

## How it works (app/detection, Qt-free)

| Step | Module | What it does |
|---|---|---|
| The square | `snippet.py` | Metres per pixel from the image's recorded ground size. The image is resampled so that the square is `pixels` across, a rectangle at a time (averaged when shrinking, bicubic when enlarging, from full resolution, mirrored past the edges), drawn as the app draws it (Display Settings: bands, stretch, gamma). A rectangle read alone equals the same rectangle of the whole resampled image. |
| Descriptions | `features.py` | ResNet18 without its pooling and last layer runs over a tile of the resampled image, with a margin of half a snippet plus 128 px round it. That gives 512 numbers per 32 px cell. A snippet anywhere is the average of the cells it covers, weighted by how much of each it covers. An all-black tile (no data) is background without running the network. |
| Training set | `trainingset.py`, `update.py` | An HDF5 file in MIC's format (Ryan, 2026-12-09), beside the project for each square and snippet size (`<project>.training-24m-100px.h5`) unless another is chosen. A row is a snippet at the square's size in metres, resampled to the snippet size, with its class (hard negatives `hard_negative`, last), its split (0 train, 1 validate, 2 test), `removed`, and its description as the scan computes one (the cells round the place, with their context, pooled). Rows are: every label's; ground more than half a snippet from every label on fully labelled images (background), up to `ratio` x the labels, cut in 512 px squares and shared out by area; ignored proposals; the detector's own mistakes (mining). An update compares the file with the project: a label moved, re-classed or deleted marks its row removed and gets a new one; a change of Display Settings or ground size cuts the image's rows again. New rows are split at random, every class near the shares (70 / 15 / 15), a linked object's views together. The row count is written last, so an update cut short leaves the file as it was. |
| Training | `train.py`, `session.py` | The rows of the classes taught, and at most `ratio` hard negatives a label in each split (the ignored places first, then mistakes up to half, then background). The head (512 -> 256 -> classes + background) learns on the train split with the focal loss (gamma 2; background alpha 0.25; each class weighted by its effective number, Cui et al. 2019), in batches of `batch`, epoch by epoch; the epoch with the best validation loss is kept, stopping after 10 without a better one. Then `mining` rounds: 128 million resampled pixels of the fully labelled images are scanned, in squares drawn at random, and the places it is at least 0.2 sure of away from every label, every hard negative already held and each other (at most 100 an image) go into the file as mistakes, and it learns again. Scored on the test split. Each feature is divided by its spread, never less than a tenth of the typical one. |
| Scan | `scan.py` | 2048 px tiles. Places a sixth of a snippet apart. Something-is-here = 1 - P(background). It keeps local peaks above the threshold, no two within half a snippet, each placed at the weighted centre of its 3 x 3. Small tiles give exactly what one big tile gives. |
| Second look | `classify.py` | Names each proposal's class again from its own snippet, cut exactly and enlarged (224 px). The whole of ResNet18 runs on it, over 1, 2 or 8 views, and a head trained with the focal loss on the labels' snippets (500 a class at most, their eight views cached in the training set) reads the result. |
| Scoring | `evaluate.py` | A proposal finds an object within its radius, surest first. It reports average precision, recall and precision at thresholds, false alarms per image (and how many of them were on decoys), and whether the class was right. |
| The detector | `model.py` | Both heads, their spreads, the settings, the test split's scores, the training set it learnt from and a fingerprint of the labels, in one HDF5 file GeoLabeller Slim reads and writes too (format 3: the heads' layers as float32 datasets, the rest as attributes and JSON text); the `torch.save` files of formats 1 and 2 still read. Save / Load Weights write and read one anywhere. |
| The proposals | `detections.py` | The file beside the project, in Model Review's format, written by the keep rule (in the app section). Also reads which labels came from proposals and where Ignore was said. |
| The jobs | `session.py` | What the project gives to look at, which rows of the training set a training takes, the mining of mistakes, the test split's scores, and the training, update and scanning jobs the window runs on its thread. |
| The window | `window.py` | Labels > Find Objects... (the app section). |

`tests/test_detection.py` (47 tests) tests the engine: the scale from
metres, a resampled rectangle against the whole (with the Pillow fault
below), mirroring, 16-bit drawing, chips, pooling at the edges, a
training row read as the scan and the chips see it, peaks, tiles not
changing the scan, scoring, what a run looks at, the settings, the
spread floor, the proposals file's keep rule (Find Candidates' hunt
tests, ported), the notes, the detector file read back (format 1 too),
and, with ResNet18's weights present, a train-and-scan across two
resolutions through the training set (~40 s).
`tests/test_training_set.py` (39 tests) covers the file (MIC's format,
read by MIC's own `validate_h5` when the MIC repository is beside this
one), the update's rules, the split, which rows a training takes, the
focal loss and early stopping, the scores and the mining; 23 mutations of
those rules are each caught. `tests/test_find_objects_window.py` (42
tests) covers the window and its main-window part with stand-ins for the
engine.

`research/detect_check.py <project>` runs the whole loop as the window
does: updates the training set (`--set`, default beside the project),
trains, scores on the test split, scans the unlabelled images, scores
them against `--truth` when given, and writes `--review`.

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

### The training set on the same set (2026-12-09, Ryan's redesign)

First an experiment (scratchpad `chip_experiment.py`, `chip_experiment2.py`)
on what a row of the file should hold: each label once, 10 x as many
random background places on the fully labelled images, split 70 / 15 /
15 at random, MIC's focal loss, the blind scan on the 20 unlabelled
images (24 m / 100 px, scan's class):

| Each row described as | AP | Recall | Precision | False/image |
|---|---|---|---|---|
| A: the snippet alone through ResNet18 | 0.657 | 75.0% | 9.8% | 207 |
| C: the snippet with a margin round it | 0.801 | 89.7% | 12.8% | 183 |
| D: the scan's own description (cells round it, with context) | 0.937 | 98.8% | 71.0% | 12.1 |
| D, 1 mining round (407 mistakes added) | **0.960** | 98.8% | 74.6% | 10.1 |
| D, 2 mining rounds (304 more) | 0.947 | 95.0% | 84.2% | 5.35 |

The head must learn from the description the scan will show it, so a
row keeps that description beside its snippet. Mining helps, and
mistakes kept in the file build up over trainings.

Then the app's own pipeline (`research/detect_check.py`, 24 m / 100 px,
8 views, 1 mining round, ratio 10, batch 64; the training set cut from
nothing):

| Run | AP | Recall | Precision | False/image | Class right |
|---|---|---|---|---|---|
| Before (tiles, cross-entropy, check) | 0.852 | 85.8% | 85.1% | 4.50 | 73% (2 views) |
| The training set | **0.951** | **95.8%** | 85.6% | 4.85 | 65% (8 views) |

- At 0.9 it finds 75% with 97% precision (0.70 false a image).
- Cutting the set: 6,606 rows (600 labels, 6,006 background), 129 MB
  (about 18 KB a row), ~10 min with another run beside it; a second
  update finds nothing to do. Training on the cached set: seconds a
  fit; mining scans 20 images (~3 min); the second look's eight views
  of 600 labels ~1 min, cached.
- The test split's own scores (snippets, not images): found 93% of its
  90 labels, took 3% of its 900 hard negatives for objects, AP 0.94.
- Through the window (real platform, off screen) on that set: Train
  167 s with the test suite running beside it (the set up to date, 16
  mistakes added; test split 94% found, AP 0.93, the second look 79%
  with 2 views); Save Weights and Load Weights round-trip. The window
  grows when its text would be cut short (it opened at 560 x 640).
- Class right fell with 8 views on this upright set, not with the
  redesign: on the cached views (scratchpad `namer_check.py`) the
  second look names 78-80% of the test split right with 2 views, focal
  or the old cross-entropy alike, and 58-61% with 8 (the old trainer
  61-66%). Keep 8 for overhead imagery, where objects lie at any angle.

Then the shared files and mining by area (decisions 8 and 9). The trunk
became the half-precision one, so every image's mark changed and the
training set was cut again from nothing (6,606 rows as before). The same
check, one mining round, at three areas:

| Mining area | Mistakes | AP | Recall | Precision | False/image | Class right |
|---|---|---|---|---|---|---|
| Whole images (110 squares, about 260 M px) | 524 | 0.950 | 94.7% | 85.8% | 4.70 | 64% |
| **128 M px** (the default) | 222 | **0.955** | 96.7% | 82.4% | 6.20 | 64% |
| 64 M px | 116 | 0.941 | 98.0% | 73.7% | 10.5 | 64% |

- Each run cuts its own background and splits (the update draws at
  random), so the detectors differ a little. Mining copies of one set
  with one detector separates the area from that: 534 mistakes from the
  whole images in 293 s, 287-326 from 128 M px in 73-112 s, 136-149 from
  64 M px in 49-57 s (two seeds each; the machine was building beside
  it, so the times are high but comparable). Mistakes grow with the area.
- 128 M keeps the whole images' average precision at half their scan on
  this set, and a round costs the same on 20,000 px imagery, where 20
  whole images would be billions of pixels. Mistakes found stay in the
  file, so each training adds more.

### Recommended defaults (from this set)

- **Square:** about 1.5 x the largest object's length. **Snippet:**
  100 px. Then check that an object comes out at 60 px or more, and
  raise the pixels if not, at a cost of time.
- **Mining:** 1 round (2 for fewer false places, at some recall).
  **Threshold:** 0.5, which gave 86% precision and 96% recall.
- **Training set:** split 70 / 15 / 15, 10 hard negatives a label at
  most, batch 64, 100 epochs at most (early stopping ends it at 10-20).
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
3. **It learns from a training set** (Ryan, 2026-12-09: "Gather all the
   tp labels at the meter size and resampled snippet size. Then
   partition, randomly, ... into a train validate and test set. ... grab
   sections from labelled images that are not labelled and add them to
   a hard negative class ... Allow the max hard negative ratio ... split
   percentages, default 70 15 15. Use a modern focal loss ... allow the
   batch size to be set ... a training h5 file that caches the snippets
   ... can grow as more labels are added ... save the resulting weights
   for quickly using later.") The window has the file (Choose... /
   Default / Update), the split shares, the hard negatives a label at
   most, the batch, the epochs at most and the mining rounds; Train
   updates the file first; Save Weights... / Load Weights... write and
   read a trained detector anywhere. Choices I made:
   - one default file a square and snippet size, so trying another
     square does not throw away the first's snippets;
   - a row's split never changes once given (new rows top each class up
     to the shares), so the test split stays unseen across trainings;
   - a linked object's views go to one split (otherwise the test split
     would hold views of objects it learnt from);
   - background is cut at `ratio` x the labels; lowering the ratio later
     takes fewer at training, it does not delete any;
   - mistakes found by mining stay in the file and build up over
     trainings, as Ryan's "grows" asks; at training they take at most
     half the hard negatives (more when background runs short).
   This replaces the held-back check (whole images kept back): the test
   split scores the snippets, which is quicker but says nothing of false
   places per image - `research/detect_check.py --truth` still does.
4. **It reads windows, not whole images.** An update reads squares round
   the rows it adds; a scan reads the image in tiles. Either way, memory
   stays bounded on a 20,000 px image. The snippet in the file is cut
   from the square read for its description.
5. **The trained detector is kept beside the project**
   (`<project>.detector.h5`; a `.detector.pt` kept before is read when
   there is no .h5) and reloaded with the window. The window says when
   the labels have changed since it was trained.
6. **Proposals go into a file beside the project**
   (`<project>.detections.json`, Model Review's format). A run keeps
   every verdict already given, and everything on images it did not
   look at (Find Candidates' rule, restored from 2.11.2). A run opens
   the file in Model Review.
7. **Which images are scanned:** the selected group's images (its
   sub-groups' too) that are not fully labelled and not hard-negative
   sources. The only way to run it (decision 2).

## Next

- A blur augmentation in training (each square also read from a
  coarser copy), for imagery of mixed sharpness.
- A test set whose animals are turned at random, to set the second
  look's views on data that looks like overhead imagery.
- Run it on real imagery with real labels: CIFAR is the only real test
  so far.
- Scan speed: about 7 s for a 1600 x 1600 image resampled to 2500 px.
  Larger tiles cut the overlap where memory allows. Mining scans 128 M
  resampled pixels a round, about 10 of these images.
- The training set's size on disk: a background row is a 100 px
  snippet and its description (1 KB); at 20 x the labels a project of
  10,000 labels holds 200,000 rows. Not built: a "Split Again", and a
  way to drop the removed rows from the file (dropping rows renumbers
  them, and the second look's table points at rows by number).
- Released in 3.0.1 (2026-12-10), with its release notes. GeoLabeller
  Slim's How-To has a chapter on it; this app's How-To, like Model
  Review, has none.
- The port to GeoLabeller Slim, done for 3.0.1 (Ryan, 2026-12-09: "it is
  ready to port to C++ with the onnx runtime"). It runs the same
  half-precision trunk, reads and writes the same training sets and
  detector files, and takes this app's results as its test reference.
