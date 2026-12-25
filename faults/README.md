# faults

Finds faults on each solar panel in a thermal mosaic, an RGB mosaic, or both, using the panel outlines from `panels/`.
It also takes a folder of single-panel thermal images.

```bash
pip install -r faults/requirements.txt
python -m faults --thermal thermal.tif --rgb rgb.tif --panels panels.geojson --out out/faults.geojson
python -m faults --crops folder_of_panel_images --out out/faults.geojson
```

It writes `faults.geojson` (format in the main README), `faults.panels.csv` with one row for every panel (`normal`,
`fault`, `unsure` or `not_checked`), and `faults.summary.json` with counts, warnings, time and memory. No PyTorch is
needed. A stopped run goes on when the same command is given again.

<!-- summary -->

## How it decides

1. **Cut out** every panel, a tile at a time, and turn it upright (24 x 40 pixels).
2. **Neighbour check, no model.** Compare the panel with up to 24 neighbours in its table: evenly hot module, hot third
   (bypass diode), hot cells. It gives `delta_t_c`. Limits: 2 K for a module or substring, 5 K for a cell, marked for
   review below 10 K. IEC TS 62446-3 lists 2 to 7 K and 10 to 40 K for these; we read those ranges in secondary sources,
   not in the standard itself. A table that is hot as a whole is compared with the tables around it.
3. **Classifier.** A small residual network that ignores level and contrast, so it does not depend on the camera's grey
   scale.
4. **Join.** Sure when both agree, or when the neighbours show an evenly hot module, which one crop cannot show.
   Otherwise `needs_review`.

RGB has **no trained model**. The tool only marks panels that look different from their neighbours
(`visual_anomaly`) or carry something green (`vegetation`), always for review. Why: see "RGB" below.

## Which fault can be seen, and at what resolution

The tool prints a warning for every fault the mosaic is too coarse to show.

| Fault | Coarsest usable | Basis | Status |
|---|---|---|---|
| Module or string offline | thermal 15 cm | derived: 6 pixels across a panel | neighbour check |
| Bypass diode, substring | thermal 8 cm | derived: 4 pixels across a substring | classifier and neighbour check |
| Shading, vegetation, soiling | thermal 5 cm | derived: 2 pixels on 10 cm | classifier; no new-site test |
| Hot cell, several hot cells | thermal 3 cm | IEC TS 62446-3, as quoted by IEA PVPS slides | classifier and neighbour check |
| Hot spot smaller than a cell | thermal 1.5 cm | derived: 2 to 3 pixels on 3 to 5 cm | classifier |
| Snail trail | RGB 1.25 mm | published: 8 to 10 pixels per cm | **not detected** |
| Visible crack, broken glass | RGB 2 mm | derived | **not detected** |
| Soiling | RGB 3.3 mm | published: 3 to 5 pixels per cm | **not detected by name** |
| Bird droppings | RGB 5 mm | derived: 4 pixels on 2 cm | **not detected by name** |
| Discolouration | RGB 5 mm | published: 2 to 3 pixels per cm | **not detected by name** |
| Vegetation over the panel | RGB 3 cm | derived | marked by colour, unmeasured |
| Fine cell cracks | – | need electroluminescence imaging | **never reported** |

"Derived" is our estimate from object size, not a published limit. The "published" RGB figures come from a search
excerpt of a paper on UAV visual inspection; we could not open the paper itself.

## Results

All numbers are from images the models never saw. Models and limits were fixed on validation data, then every test set
was run once. Brackets: count, then the exact 95% interval. Where one panel shows up in several overlapping frames,
those intervals are too narrow; "range over frames" resamples whole frames instead.

<!-- results -->

## RGB: tried, and why nothing is shipped

No open dataset with a clear licence was found for snail trails, cracks, broken glass, soiling, droppings or
discolouration on aerial RGB images. As a research test only, a linear layer on frozen ImageNet features was trained on
794 web photos (`Faulty_solar_panel`, no licence stated; 142 exact duplicates removed):

<!-- rgb -->

So the good-looking score on photos from the same collection does not carry over to another one. It would be wrong to
offer this as a detector.

## Datasets and licences

| Dataset | Licence | Where checked | Used for |
|---|---|---|---|
| [InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules), Raptor Maps, 20,000 crops | MIT | LICENSE in the repository | training, validation, test (both tracks) |
| [Paired RGB-thermal UAV dataset of four PV plants in Vietnam](https://doi.org/10.5281/zenodo.23942610), part 1 | CC BY 4.0 | Zenodo record and README | plant TN19: training, validation, test. Plants TT, BIM2, TNDL: test only |
| [sUAS Infrared Image Dataset for PV Module Fault Classification](https://zenodo.org/records/20860870), 3,675 crops | CC BY 4.0 | Zenodo record | test only |
| [PVF-10](https://github.com/wangbobby1026/PVF-Dataset), 5,579 crops | **non-commercial research only**; its licence names "algorithm evaluation" and "benchmarking" for commercial software as needing a paid licence | LICENSE.md in the repository | research track, training |
| `Faulty_solar_panel` and a clean/dirty set, [re-uploaded on Hugging Face](https://huggingface.co/datasets/adityashirsatrao007/solar-dust-datasets-raw) | **none stated**, photos collected from the web | dataset page | research test for RGB, nothing kept |

Looked at and not used:

| Dataset | Licence | Why not |
|---|---|---|
| Mendeley 5jkd8b3zh5 (Catanzaro, radiometric, 4 fault types) | CC BY 4.0 | page readable, download answered by a bot check |
| Mendeley 5ssmfpgrpc (PVMD, 1,000 thermal), zn4gr8vyx3 (Dhaka), 8sxfmrpfpv (Egypt), 82vzccxb6y (snail trails, thermal), 8x7wjsr94v (3,000 images from ground nodes) | CC BY 4.0 | same bot check |
| Zenodo 14644158, "curated" thermal set from five sources | CC BY 4.0 stated | the five sources are not named; files are mixed Roboflow exports, so neither rights nor overlap can be checked |
| Zenodo 16420123 (Sindos) | CC BY 4.0 | panel outlines only, no faults |
| PVIS-10K, Zenodo 23886365 (22 rooftop plants, RGB) | CC BY 4.0 | panel outlines only, no faults |
| Hugging Face Manishsahu53 (50 MW plant, India) | Apache 2.0 as stated | no labels |
| Hugging Face hareshgautham/detect_solar_dust | – | access request needed |
| SolarFCD | dataset CC BY 4.0 per its preprint; two of three parts come from Kaggle collections | on figshare and DFKI, not reachable |
| PV-Multi-Defect | upstream states none | grey images of panels, no aerial RGB |
| Kaggle, Roboflow Universe, IEEE DataPort | varies | login needed or not reachable |

Attribution required by CC BY 4.0: the two Zenodo datasets above, their authors as listed on the records. Changes made:
panels cut out, rescaled, and for the Vietnamese set, outlines of unlabelled panels added by our own code.
Code: numpy (BSD), rasterio (BSD), onnxruntime (MIT), Pillow (MIT-CMU); for training PyTorch (BSD) and timm (Apache 2.0).
The thermal networks start from random weights, so no pretrained weights are part of them.

### What the audit of InfraredSolarModules found

- 22 pairs of identical images; **6 of the 22 pairs carry two different labels**. 182 near-identical pairs, 23 of them
  with different labels.
- No site or flight information. Neighbouring file numbers look alike (brightness correlation 0.43 at distance 1, about
  0 at 20), so they often come from the same flight and a random split leaks. We split by blocks of 50 file numbers,
  drop training images within 5 of a held-out block, and remove near duplicates across parts.
- Its README counts differ slightly from the files (for example 1,877 Cell but 940 rather than 941 Cracking).
- Even so it is one source. It is not a test of a new site.

### How the Vietnamese plants were used

Annotators drew a box around each faulty module in 3,000 thermal frames. `training/vietnam.py` grows the panel grid
outward from those boxes to get the unlabelled, normal panels, which also gives each panel its real neighbours in
degrees C. Things to know:

- The first version cut faulty panels from the drawn boxes and normal ones from grown outlines. A network can tell such
  cuts apart without looking at the fault, on every plant. Now both are placed from a neighbour in the same way, and the
  networks were trained again. On validation the difference was small (AUC 0.9968 before, 0.9962 after, same network).
  A labelled panel that cannot be placed from a neighbour is left out. That costs plant BIM2 76 of its 125 faulty
  panels, so its numbers rest on 49. TT loses 2 of 412, TNDL none.
- Labels were made by eye. On the TN19 training frames we checked, half of the "single hot spot" panels were at most
  1.2 K warmer than their neighbours, far below what IEC TS 62446-3 lists as a heated cell.
- Frames were picked because they hold a fault, so fault rates there are not real ones. The same panel can appear in
  several frames.
- Panels far from any labelled one, and outlines our code was unsure of, are not in the test.
- The evenly hot "ModuleOpenCircuit" class exists at one spot of TN19 only and is left out of training and validation.
  For it, only made-up mosaics were tested.

## Rebuild

```bash
pip install -r faults/requirements-train.txt
bash faults/training/run_all.sh open ~/solar-work
```

`research` instead of `open` rebuilds `research-thermal.onnx` in the work folder. That file is for non-commercial
research only, and is not published here. Use it with `--model ~/solar-work/research-thermal.onnx`.

No GPU is needed: one network trains in about 15 to 20 minutes on 4 CPU cores.

## Tests

```bash
python -m pytest faults/tests
```

They use made-up mosaics. They show that the tool works as described, not that it is accurate.
