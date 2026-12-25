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

1. A small network (MobileNetV3-Large encoder, light U-Net decoder, 4.5 MB ONNX) reads the mosaic in 512 px tiles at 5 cm per pixel. For each module it gives a centre, a size, a direction and a mask. If the modules look too large or small, the tool rescales by itself.
2. A geometric step links neighbouring modules into tables, fits a smooth grid to each table, puts back modules the network missed where the mask supports them, and drops detections that lie on top of others. Outlines come from the fitted grid, so they are straight and regular.
3. Whatever remains doubtful is written with `needs_review: true` and a reason. Detections that fit no table are kept as single modules for review.

### Numbering

- Columns run along the site's rows and count to the east. Rows count to the south.
- For north-south trackers, columns count to the south and rows to the east.
- Tables are numbered along each site row, starting in the north (or west).
- The same mosaic always gives the same numbers. With `--previous`, tables are matched to the earlier result, after correcting a shift of up to 5 m, and new tables get new numbers.

## Results

Not measured yet: the model is still in training.

## Data and licences

| Source | Content | Licence | Used for |
|---|---|---|---|
| [Zenodo 16420123](https://doi.org/10.5281/zenodo.16420123), Christakakis, Pechlivani, Dimou (CERTH): thermal PV panel detection, Sindos, Greece | DJI M3T thermal, 252 unique frames | CC BY 4.0 | flight B: training; flight A: validation; flight C: test |
| [Zenodo 23886365](https://doi.org/10.5281/zenodo.23886365), PVIS-10K, Zhang P. et al., Ningbo and Shenzhen, China | rooftop RGB, module polygons | CC BY 4.0 | stations 009, 010, 016, 018, 019, 029: training; 033: validation; 022, 024, 028, 030, 031: test |
| [Zenodo 24676653](https://doi.org/10.5281/zenodo.24676653), Kačmařík, Kukuliač, Ostrava, Czechia | rooftop RGB, no module labels | CC BY 4.0 | whole source held out; 8 photos labelled by us for test |
| [Hugging Face Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images](https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images), India | ground-mount thermal, no module labels | Apache-2.0 | whole source held out; 8 frames labelled by us for test |
| Synthetic sites, `panelfinder/synth.py` | 9,000 thermal and RGB tiles | ours | training, tests |
| MobileNetV3-Large ImageNet weights (Keras Applications) | encoder start weights | Apache-2.0 | start of training |

Changes made to the data: resized, cropped, labels converted to four-corner outlines (Sindos labels are upright boxes; the slanted outlines are derived from them). 101 of the 353 published Sindos files are byte-identical copies, spread over the published training and test parts, so the published split was not used.

Our own labels for the two held-out sources are in `training/labels/`. No image is stored in this repository.

Software used at run time: NumPy, SciPy (BSD), OpenCV (Apache-2.0), Rasterio (BSD), ONNX Runtime (MIT). For training also PyTorch and torchvision (BSD).

Looked at and not used:

| Source | Why not |
|---|---|
| CTU Prague PVsegmentation, `imr.ciirc.cvut.cz` | host blocked in the build environment; licence not seen |
| Mendeley Data 5jkd8b3zh5 (CC BY 4.0) | the download asks for a browser check; not worked around |
| Zenodo 17404247, 14644158 (CC BY) | no module outlines |
| Hugging Face berkimren | copy of the Sindos images; would leak between training and test |
| Hugging Face kwmk | no licence stated, roof-level labels |
| Ultralytics YOLO | AGPL code and weights |
| RF-DETR Nano (Apache-2.0) | about 30 million parameters, so about 30 MB even with 8-bit weights: over the size limit. Ruled out by size, not by a test |

## Research track

No research model yet. No suitable research-only dataset with module outlines has been reachable so far.

## Rebuild the model

On a training machine (4 CPU cores are enough: about 90 minutes of training, 12 GB of downloads):

```bash
pip install -r requirements-train.txt
```

```bash
bash training/build.sh ~/panels-work all
```

The steps `data`, `train` and `test` can also be run one by one. Training continues from its last checkpoint after a stop. The shipped weights came from the same data and step counts, but the RGB background crops joined at step 1,500 of 5,000, so a rebuild gives a similar model, not an identical one.

## Tests

```bash
python -m pytest tests
```

They cover the grid, the numbering, and the whole tool on synthetic GeoTIFFs: rotated tables, trackers, mixed portrait and landscape, missing modules, warped mosaics, nodata, tile borders, stop and resume, a second flight, and running without PyTorch.
