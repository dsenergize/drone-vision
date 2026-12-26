# panels

Finds every solar module in a GeoTIFF mosaic (thermal or RGB), outlines it and gives it a table, row and column number. No hand-drawn grids.

```bash
pip install -r requirements.txt
```

```bash
python -m panelfinder thermal.tif -o panels.geojson
```

For a later flight of the same site, add `--previous old/panels.geojson` so that every module keeps its number.

Other options: `--module-size 2.28x1.13` (metres, optional hint), `--max-memory-gb 4`, `--threads 3`, `--device cuda`, `--work-dir`, `--keep-work`. A stopped run continues when the same command is run again.

## Output

`panels.geojson` as described in the main README, with two extra properties: `review_reason` and `recovered` (the grid put the module back after the network missed it). `panels.report.json` next to it holds counts, review reasons, empty places inside tables, discarded weak candidates, area, time and peak memory.

## How it works

1. A small network (MobileNetV3-Large encoder, light U-Net decoder, 4.5 MB ONNX) reads the mosaic in 512 px tiles at 5 cm per pixel. For each module it gives a centre, a size, a direction and a mask. If the modules look too large or small, the tool rescales by itself. Sun glare and unusual ground lower its scores.
2. A geometric step links neighbouring modules into tables, fits a smooth grid to each table, puts back modules the network missed where the mask supports them, and drops detections that lie on top of others. Outlines come from the fitted grid, so they are straight and regular.
3. Whatever remains doubtful is written with `needs_review: true` and a reason. Detections that fit no table are kept as single modules for review.

### Numbering

- Columns run along the site's rows and count to the east. Rows count to the south.
- For north-south trackers, columns count to the south and rows to the east.
- Tables are numbered along each site row, starting in the north (or west).
- The same mosaic always gives the same numbers. With `--previous`, tables are matched to the earlier result, after correcting a shift of up to 5 m, and new tables get new numbers.

## Results

**Measured on sites the model had never seen: every one of 550 panels on a thermal solar farm (8 photos), and 96.5% of 4,051 panels on RGB roofs. The target of 99.5% is met in the thermal test, but that is one site and a small sample. It is not met on RGB roofs. In the first round, a harder thermal source (India) gave only 90.5%.**

A panel counts as found when its outline overlaps the label by at least half (IoU 0.5), one to one. Ranges are 95% intervals, resampled by image. The same modules often appear in several images, so the true uncertainty is larger. "False" is the share of outlines without a labelled module; in brackets, how many of them were *not* marked for review.

### Real images, held out from training

Clean results. Each row was measured once, on a frozen model:

| Test set | Model | Images | Panels found | False | IoU | Tables fully correct |
|---|---|---|---|---|---|---|
| Thermal solar farm, PV-DV, unseen source † | **version 2 (shipped)** | 8 | **550 / 550 = 100%** (at least 99.3) | 0 | 0.91 | 26 / 26 |
| the same † | version 1 | 8 | 548 / 550 = 99.6% (98.9–100) | 2 = 0.4% (1) | 0.90 | 24 / 26 = 92% (82–100) |
| RGB roofs, 3 new PVIS stations (005, 006, 032) | **version 2 (shipped)** | 32 | **3909 / 4051 = 96.5%** (90.7–99.9) | 398 = 9.2% (108) | 0.87 | 116 / 171 = 68% (55–84) |
| the same | version 1 | 32 | 3904 / 4051 = 96.4% (90.9–100) | 404 = 9.4% (73) | 0.87 | 113 / 171 = 66% (52–85) |
| RGB roofs, 5 new PVIS stations (022, 024, 028, 030, 031) | version 1 | 90 | 10135 / 10861 = 93.3% (89.9–96.0) | 735 = 6.8% (127) | 0.90 | 292 / 613 = 48% (37–59) |
| Thermal, Sindos flight C, same site as training | version 1 | 51 | 1295 / 1302 = 99.5% (99.0–99.9) | 3 = 0.2% (0) | 0.89 | 97 / 149 = 65% (36–98) |
| RGB roofs, Ostrava, unseen source * | version 1 | 8 | 172 / 187 = 92.0% (88.1–95.3) | 0 | 0.87 | 15 / 21 = 71% (58–85) |
| Thermal, India, unseen source * | version 1 | 8 | 411 / 454 = 90.5% (76.9–99.3) | 1 = 0.2% (0) | 0.84 | 10 / 18 = 56% (33–83) |

\* A few of these images were looked at during development of version 1, so these two rows may be slightly optimistic.

† Labelled by us before any model saw the images; frames chosen evenly over the flight. Tables cut by the photo edge were not scored, which leaves out the most slanted ones. Regular tables, clear contrast, one site. The 99.3% bound treats panels as independent.

After this first round, version 2 was trained with three more RGB stations, more varied thermal ground and sun glare. The errors above guided that work, so version 2 on the same sets is **not** a clean test:

| Set, already used for development | Version 2, panels found | False | Tables fully correct |
|---|---|---|---|
| Sindos flight C | 1300 / 1302 = 99.8% | 2 (0) | 99 / 149 |
| PVIS, 5 stations | 10203 / 10861 = 93.9% | 778 (256) | 310 / 613 |
| Ostrava | 175 / 187 = 93.6% | 0 | 16 / 21 |
| India | 427 / 454 = 94.1% | 0 | 13 / 18 |

On the three new RGB stations version 2 is no better than version 1, and more of its false outlines are not marked for review (108 against 73).

### What goes wrong

- Two of the 32 fresh images hold 137 of the 142 missed panels. Both show modules at very different sizes in one slanted photo. A proper mosaic has one scale, so this should be rarer there, but that is not tested.
- In India, 26 of the 27 missed panels are in one frame, most of them in one table at the picture edge.
- False outlines on roofs: pale metal strips next to modules (some not marked for review), roof tiles, windows.
- Table figures are low partly because the labels have no table numbers. The reference tables are derived from the outlines, and this breaks on the rough Sindos outlines: of 23 tables lying fully inside a Sindos C image, 0 count as correct, all in one image where the reference itself is in pieces. Among the 40 tables fully inside the fresh RGB images, 25 are correct (62%).

### Does the grid step help?

On the fresh stations the network alone finds 3921 panels with 345 false; with the grid it is 3909 with 398 false. So on single slanted photos the grid does not find more. It provides the tables, rows, columns and review marks. On thermal it helps: PV-DV outlines improve from IoU 0.86 to 0.91, and in round one India went from 87.0% to 90.5% found.

### Synthetic scenes (not real performance)

40 new scenes, thermal and RGB: 18941 / 18959 found (99.9%), 387 false (2.0%), IoU 0.95, 822 / 1010 tables fully correct (81%). The network was trained on scenes from the same generator.

### Speed and memory

Synthetic mosaic, 12288 × 8192 px at 5 cm, 25.2 ha, 53,496 modules, 3 threads, CPU only:

| | Seconds per hectare | Seconds per 1,000 modules | Peak memory |
|---|---|---|---|
| Thermal | 2.7 | 1.2 | 0.67 GB |
| RGB | 2.9 | 1.3 | 1.09 GB |

Measured on a 4-core cloud machine, not on the target computer.

### Not tested

A real full mosaic (all real tests use single photos), real repeat flights of one site, the GPU option, the target computer, and how coarse a mosaic may be. The rebuild script itself has only been syntax-checked: its steps were run by hand, not through the script.

All figures: `results/run1.json` (version 1) and `results/run2.json`.

## Data and licences

| Source | Content | Licence | Used for |
|---|---|---|---|
| [Zenodo 16420123](https://doi.org/10.5281/zenodo.16420123), Christakakis, Pechlivani, Dimou (CERTH): thermal PV panel detection, Sindos, Greece | DJI M3T thermal, 252 unique frames | CC BY 4.0 | flight B: training; flight A: validation; flight C: test |
| [Zenodo 23886365](https://doi.org/10.5281/zenodo.23886365), PVIS-10K, Zhang P. et al., Ningbo and Shenzhen, China | rooftop RGB, module polygons | CC BY 4.0 | stations 009, 010, 016, 017, 018, 019, 020, 029, 034: training; 033: validation; 022, 024, 028, 030, 031: first test; 005, 006, 032: second test |
| [Zenodo 24676653](https://doi.org/10.5281/zenodo.24676653), Kačmařík, Kukuliač, Ostrava, Czechia | rooftop RGB, no module labels | CC BY 4.0 | whole source held out; 8 photos labelled by us for test |
| [Hugging Face Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images](https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images), India | ground-mount thermal, no module labels | Apache-2.0 | whole source held out; 8 frames labelled by us for test |
| [figshare 32855822](https://doi.org/10.6084/m9.figshare.32855822), PV-DV | ground-mount thermal, defect labels only | **none stated** | test only, never training; 8 frames labelled by us |
| Synthetic sites, `panelfinder/synth.py` | 9,000 thermal and RGB tiles | ours | training, tests |
| MobileNetV3-Large ImageNet weights (Keras Applications) | encoder start weights | Apache-2.0 | start of training |

Changes made to the data: resized, cropped, labels converted to four-corner outlines (Sindos labels are upright boxes; the slanted outlines are derived from them). 101 of the 353 published Sindos files are byte-identical copies, spread over the published training and test parts, so the published split was not used.

Our own labels for the three held-out sources are in `training/labels/`. No image is stored in this repository.

Software used at run time: NumPy, SciPy (BSD), OpenCV (Apache-2.0), Rasterio (BSD), ONNX Runtime (MIT). For training also PyTorch and torchvision (BSD).

Looked at and not used:

| Source | Why not |
|---|---|
| CTU Prague PVsegmentation, `imr.ciirc.cvut.cz` (136 RGB and 74 thermal images with module masks) | the server dropped every connection, also after the host was allowed; licence not seen |
| DTU PV plant thermography, figshare 29665346 (CC BY 4.0) | files are on `s3q.ait.dtu.dk:9000`, not reachable; no module outlines |
| Mendeley Data 5jkd8b3zh5 (CC BY 4.0) | the download asks for a browser check; not worked around |
| Zenodo 17404247, 14644158 (CC BY) | no module outlines |
| Hugging Face berkimren | copy of the Sindos images; would leak between training and test |
| Hugging Face kwmk | no licence stated, roof-level labels |
| Ultralytics YOLO | AGPL code and weights |
| RF-DETR Nano (Apache-2.0) | about 30 million parameters, so about 30 MB even with 8-bit weights: over the size limit. Ruled out by size, not by a test |

## Research track

There is no research model. No research-only dataset with module outlines could be downloaded, so there was nothing to train it on, and the question whether such data would help is open. If one becomes available, put it in the tile format described in `training/build.sh` and run:

```bash
EXTRA_DATA="/data/new-set:0.2" OUT=/data/research-panels.onnx bash training/build.sh ~/panels-work train
```

Keep such weights out of this repository.

## Rebuild the model

On a training machine (4 CPU cores are enough: about 3 hours of training, 22 GB of downloads):

```bash
pip install -r requirements-train.txt
```

```bash
bash training/build.sh ~/panels-work all
```

The steps `data`, `train` and `test` can also be run one by one. Training continues from its last checkpoint after a stop. The shipped weights came from the same data and step counts, but some of it joined midway (RGB background crops at step 1,500 of the first round, sun glare at step 2,500 of the second), and the varied thermal ground only in the second round. So a rebuild gives a similar model, not an identical one.

## Tests

```bash
python -m pytest tests
```

They cover the grid, the numbering, and the whole tool on synthetic GeoTIFFs: rotated tables, trackers, mixed portrait and landscape, missing modules, warped mosaics, nodata, tile borders, stop and resume, a second flight, and running without PyTorch.
