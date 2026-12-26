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

## In short

- **The 99.5% target is not met.** On three plants the networks never saw, the tool decided 88.8% of panels without a
  person and was right on 97.2% of them (7,610/7,830; range over frames 96.5–97.9%).
- There it flagged 77.5% of the labelled faults (396/511): all 73 with a step of 10 K or more, 140 of 141 from 3 to
  10 K, and 55% (141/255) below 3 K. It also flagged 8.9% of normal panels.
- At a 2% fault rate that means about 103 panels to look at per 1,000, 15 of them faulty, and 4.5 faults missed. The
  accuracy of the automatic answers is then 98.1%, no better than calling every panel normal (98%). Use the tool to
  sort panels for a person, not to replace one.
- In a separate area of the plant it was trained on, the automatic answers were 99.7% right (7,510/7,530) for 90.2% of
  panels. That does not carry over to a new plant.
- **Single crops from another source do not work yet**: 89.3% of normal sUAS panels were flagged. The order is good
  (AUC 0.976) but the limit is wrong for that source, so it must be set on labelled local images first.
- On 43 modules with electrically confirmed defects, single-image mode flagged all 43, but it flags nearly everything.
  Compared with neighbours, both strong faults were found and defects of about 1 K mostly were not.
- Nothing trained for RGB is shipped.
- The research track (adds PVF-10) was not better: 76.5% of faults flagged on the new plants, 97.1% accuracy.
- Speed for 10,000 made-up panels with `--threads 3 --max-memory-gb 4` on a 4-core machine: 7.4 s per 1,000 panels for
  thermal (3 cm), 5.8 s for RGB (1 cm), 12.9 s for both; at most 0.59 GB of memory. The model file is 5.8 MB.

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

Tracks: `open` is the shipped model (data that allows commercial use). `research` adds PVF-10.

### Whole tool on plants never used for training

Classifier plus neighbour check. TT and TNDL use the same dataset and annotators as TN19, so they are new plants but not
fully independent. "Accuracy" counts the share of right answers among panels decided without a person.

| Plant | Track | Frames / panels / faulty | Faults flagged | Normal panels flagged | Decided without a person | Accuracy of those | Range over frames |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TT | open | 182 / 5,281 / 410 | 75.1% (308/410; 70.6–79.2) | 5.8% (283/4,871; 5.2–6.5) | 90.0% (4,751/5,281; 89.1–90.8) | 97.50% (4,632/4,751; 97.01–97.92) | 96.71–98.22% |
| TT | research | 182 / 5,281 / 410 | 73.9% (303/410; 69.4–78.1) | 7.0% (341/4,871; 6.3–7.8) | 89.0% (4,702/5,281; 88.2–89.9) | 97.36% (4,578/4,702; 96.86–97.80) | 96.44–98.23% |
| BIM2 (other camera) | open | 50 / 2,722 / 49 | 73.5% (36/49; 58.9–85.1) | 15.5% (413/2,673; 14.1–16.9) | 86.7% (2,361/2,722; 85.4–88.0) | 95.72% (2,260/2,361; 94.83–96.50) | 94.48–96.98% |
| BIM2 (other camera) | research | 50 / 2,722 / 49 | 73.5% (36/49; 58.9–85.1) | 18.2% (486/2,673; 16.7–19.7) | 84.1% (2,289/2,722; 82.7–85.4) | 95.59% (2,188/2,289; 94.66–96.39) | 94.41–96.84% |
| TNDL | open | 50 / 815 / 52 | 100.0% (52/52; 93.2–100.0) | 6.2% (47/763; 4.6–8.1) | 88.1% (718/815; 85.7–90.2) | 100.00% (718/718; 99.49–100.00) | 100.00–100.00% |
| TNDL | research | 50 / 815 / 52 | 100.0% (52/52; 93.2–100.0) | 13.0% (99/763; 10.7–15.6) | 81.7% (666/815; 78.9–84.3) | 100.00% (666/666; 99.45–100.00) | 100.00–100.00% |
| All three | open | 282 / 8,818 / 511 | 77.5% (396/511; 73.6–81.0) | 8.9% (743/8,307; 8.3–9.6) | 88.8% (7,830/8,818; 88.1–89.4) | 97.19% (7,610/7,830; 96.80–97.55) | 96.49–97.91% |
| All three | research | 282 / 8,818 / 511 | 76.5% (391/511; 72.6–80.1) | 11.1% (926/8,307; 10.5–11.8) | 86.8% (7,657/8,818; 86.1–87.5) | 97.06% (7,432/7,657; 96.66–97.43) | 96.34–97.83% |

The frames hold 5.8% faulty panels. Reweighted to a real fault rate:

| Test set | Track | Fault rate | Decided without a person | Accuracy of those | Always "normal" would score | Panels flagged per 1,000 | Faults missed per 1,000 |
|---|---|---|---|---|---|---|---|
| Plant TN19, separate area | open | 1% | 94.1% | 99.95% | 99% | 59 | 0.43 |
| Plant TN19, separate area | open | 2% | 93.3% | 99.91% | 98% | 68 | 0.86 |
| Plant TN19, separate area | research | 1% | 94.1% | 99.94% | 99% | 60 | 0.52 |
| Plant TN19, separate area | research | 2% | 93.3% | 99.89% | 98% | 69 | 1.03 |
| Three new plants | open | 1% | 91.7% | 98.39% | 99% | 96 | 2.25 |
| Three new plants | open | 2% | 91.1% | 98.15% | 98% | 103 | 4.50 |
| Three new plants | research | 1% | 89.5% | 98.34% | 99% | 118 | 2.35 |
| Three new plants | research | 2% | 89.0% | 98.08% | 98% | 124 | 4.70 |

### Faults caught by temperature step, three new plants

42 of the 511 faults had too few neighbours in the frame for a temperature step and are not in this table.

| Step against neighbours | Track | Classifier at 0.5 | Neighbour check | Whole tool |
| --- | --- | --- | --- | --- |
| below 3 K | open | 88.6% (226/255; 84.1–92.2) | 0.0% (0/255; 0.0–1.4) | 55.3% (141/255; 49.0–61.5) |
| 3 to 10 K | open | 100.0% (141/141; 97.4–100.0) | 57.4% (81/141; 48.8–65.7) | 99.3% (140/141; 96.1–100.0) |
| 10 K and more | open | 100.0% (73/73; 95.1–100.0) | 100.0% (73/73; 95.1–100.0) | 100.0% (73/73; 95.1–100.0) |
| below 3 K | research | 80.4% (205/255; 75.0–85.1) | 0.0% (0/255; 0.0–1.4) | 52.9% (135/255; 46.6–59.2) |
| 3 to 10 K | research | 100.0% (141/141; 97.4–100.0) | 57.4% (81/141; 48.8–65.7) | 100.0% (141/141; 97.4–100.0) |
| 10 K and more | research | 100.0% (73/73; 95.1–100.0) | 100.0% (73/73; 95.1–100.0) | 100.0% (73/73; 95.1–100.0) |

### Classifier alone: faulty or normal

"The limit meant to catch 99.5%" was chosen on validation. sUAS is a different dataset, from other cameras and sites.

| Test set | Track | Accuracy at 0.5 | Faults caught | False alarms | AUC | False alarms at the limit meant to catch 99.5% | Faults caught there |
| --- | --- | --- | --- | --- | --- | --- | --- |
| InfraredSolarModules test | open | 89.0% (2,756/3,095; 87.9–90.1) | 95.5% (1,524/1,595; 94.4–96.5) | 17.9% (268/1,500; 16.0–19.9) | 0.9719 | 77.6% (1,164/1,500; 75.4–79.7) | 99.6% (1,589/1,595; 99.2–99.9) |
| InfraredSolarModules test | research | 89.8% (2,778/3,095; 88.6–90.8) | 94.5% (1,508/1,595; 93.3–95.6) | 15.3% (230/1,500; 13.5–17.3) | 0.972 | 75.2% (1,128/1,500; 72.9–77.4) | 99.6% (1,589/1,595; 99.2–99.9) |
| Plant TN19, separate area | open | 97.3% (8,129/8,352; 97.0–97.7) | 98.5% (458/465; 96.9–99.4) | 2.7% (216/7,887; 2.4–3.1) | 0.9971 | 7.5% (590/7,887; 6.9–8.1) | 99.6% (463/465; 98.5–99.9) |
| Plant TN19, separate area | research | 97.7% (8,157/8,352; 97.3–98.0) | 97.8% (455/465; 96.1–99.0) | 2.3% (185/7,887; 2.0–2.7) | 0.997 | 4.9% (384/7,887; 4.4–5.4) | 98.9% (460/465; 97.5–99.7) |
| Three new plants | open | 80.4% (7,094/8,818; 79.6–81.3) | 93.0% (475/511; 90.4–95.0) | 20.3% (1,688/8,307; 19.5–21.2) | 0.9269 | 66.9% (5,554/8,307; 65.8–67.9) | 98.0% (501/511; 96.4–99.1) |
| Three new plants | research | 78.7% (6,943/8,818; 77.9–79.6) | 89.0% (455/511; 86.0–91.6) | 21.9% (1,819/8,307; 21.0–22.8) | 0.9092 | 50.0% (4,152/8,307; 48.9–51.1) | 96.5% (493/511; 94.5–97.9) |
| Other source (sUAS), without evenly hot modules | open | 22.0% (713/3,244; 20.6–23.4) | 100.0% (409/409; 99.1–100.0) | 89.3% (2,531/2,835; 88.1–90.4) | 0.9756 | 100.0% (2,835/2,835; 99.9–100.0) | 100.0% (409/409; 99.1–100.0) |
| Other source (sUAS), without evenly hot modules | research | 21.2% (687/3,244; 19.8–22.6) | 100.0% (409/409; 99.1–100.0) | 90.2% (2,557/2,835; 89.0–91.3) | 0.9635 | 100.0% (2,834/2,835; 99.8–100.0) | 100.0% (409/409; 99.1–100.0) |

### Classifier alone, with the answer "unsure"

| Test set | Track | Decided without a person | Accuracy of those | Faults called normal | Normals called faulty |
| --- | --- | --- | --- | --- | --- |
| InfraredSolarModules test | open | 40.1% (1,241/3,095; 38.4–41.8) | 99.03% (1,229/1,241; 98.32–99.50) | 5 | 7 |
| InfraredSolarModules test | research | 37.1% (1,148/3,095; 35.4–38.8) | 99.39% (1,141/1,148; 98.75–99.76) | 3 | 4 |
| Plant TN19, separate area | open | 94.7% (7,910/8,352; 94.2–95.2) | 99.71% (7,887/7,910; 99.56–99.82) | 21 | 2 |
| Plant TN19, separate area | research | 95.0% (7,933/8,352; 94.5–95.4) | 99.65% (7,905/7,933; 99.49–99.77) | 27 | 1 |
| Three new plants | open | 91.0% (8,022/8,818; 90.4–91.6) | 97.61% (7,830/8,022; 97.25–97.93) | 124 | 68 |
| Three new plants | research | 88.8% (7,833/8,818; 88.2–89.5) | 97.46% (7,634/7,833; 97.09–97.80) | 129 | 70 |
| Other source (sUAS), without evenly hot modules | open | 6.5% (211/3,244; 5.7–7.4) | 90.52% (191/211; 85.74–94.11) | 0 | 20 |
| Other source (sUAS), without evenly hot modules | research | 3.9% (126/3,244; 3.2–4.6) | 83.33% (105/126; 75.66–89.38) | 0 | 21 |

### Classifier alone, at a real fault rate

| Test set | Track | Fault rate | Precision | Accuracy | Always "normal" would score | Alarms per 1,000 panels | Missed per 1,000 panels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| InfraredSolarModules test | open | 1% | 5% | 82.3% | 99% | 186.4 | 0.45 |
| InfraredSolarModules test | open | 2% | 10% | 82.4% | 98% | 194.2 | 0.89 |
| InfraredSolarModules test | research | 1% | 6% | 84.8% | 99% | 161.3 | 0.55 |
| InfraredSolarModules test | research | 2% | 11% | 84.9% | 98% | 169.2 | 1.09 |
| Plant TN19, separate area | open | 1% | 27% | 97.3% | 99% | 37.0 | 0.15 |
| Plant TN19, separate area | open | 2% | 42% | 97.3% | 98% | 46.5 | 0.3 |
| Plant TN19, separate area | research | 1% | 30% | 97.7% | 99% | 33.0 | 0.22 |
| Plant TN19, separate area | research | 2% | 46% | 97.7% | 98% | 42.6 | 0.43 |
| Three new plants | open | 1% | 4% | 79.8% | 99% | 210.5 | 0.7 |
| Three new plants | open | 2% | 9% | 80.0% | 98% | 217.7 | 1.41 |
| Three new plants | research | 1% | 4% | 78.2% | 99% | 225.7 | 1.1 |
| Three new plants | research | 2% | 8% | 78.3% | 98% | 232.4 | 2.19 |
| Other source (sUAS), without evenly hot modules | open | 1% | 1% | 11.6% | 99% | 893.8 | 0.0 |
| Other source (sUAS), without evenly hot modules | open | 2% | 2% | 12.5% | 98% | 894.9 | 0.0 |
| Other source (sUAS), without evenly hot modules | research | 1% | 1% | 10.7% | 99% | 902.9 | 0.0 |
| Other source (sUAS), without evenly hot modules | research | 2% | 2% | 11.6% | 98% | 903.9 | 0.0 |

### Per class, InfraredSolarModules test

| Class | open precision | open recall | research precision | research recall |
| --- | --- | --- | --- | --- |
| No-Anomaly | 92.7% (1,317/1,420; 91.3–94.0) | 87.8% (1,317/1,500; 86.0–89.4) | 92.2% (1,318/1,430; 90.7–93.5) | 87.9% (1,318/1,500; 86.1–89.5) |
| Cell | 76.7% (174/227; 70.6–82.0) | 58.2% (174/299; 52.4–63.8) | 74.9% (185/247; 69.0–80.2) | 61.9% (185/299; 56.1–67.4) |
| Cell-Multi | 66.0% (101/153; 57.9–73.5) | 50.5% (101/200; 43.4–57.6) | 67.6% (100/148; 59.4–75.0) | 50.0% (100/200; 42.9–57.1) |
| Cracking | 68.1% (124/182; 60.8–74.8) | 83.2% (124/149; 76.2–88.8) | 64.9% (122/188; 57.6–71.7) | 81.9% (122/149; 74.7–87.7) |
| Diode | 95.4% (188/197; 91.5–97.9) | 94.5% (188/199; 90.3–97.2) | 94.9% (187/197; 90.9–97.5) | 94.0% (187/199; 89.7–96.8) |
| Diode-Multi | 91.8% (45/49; 80.4–97.7) | 90.0% (45/50; 78.2–96.7) | 93.8% (45/48; 82.8–98.7) | 90.0% (45/50; 78.2–96.7) |
| Hot-Spot | 60.0% (30/50; 45.2–73.6) | 60.0% (30/50; 45.2–73.6) | 58.2% (32/55; 44.1–71.3) | 64.0% (32/50; 49.2–77.1) |
| Hot-Spot-Multi | 52.6% (30/57; 39.0–66.0) | 60.0% (30/50; 45.2–73.6) | 49.2% (32/65; 36.6–61.9) | 64.0% (32/50; 49.2–77.1) |
| Offline-Module | 51.6% (94/182; 44.1–59.1) | 63.1% (94/149; 54.8–70.8) | 51.6% (95/184; 44.2–59.0) | 63.8% (95/149; 55.5–71.5) |
| Shadowing | 60.7% (108/178; 53.1–67.9) | 72.5% (108/149; 64.6–79.5) | 65.8% (106/161; 58.0–73.1) | 71.1% (106/149; 63.2–78.3) |
| Soiling | 40.5% (15/37; 24.8–57.9) | 30.0% (15/50; 17.9–44.6) | 46.4% (13/28; 27.5–66.1) | 26.0% (13/50; 14.6–40.3) |
| Vegetation | 58.1% (211/363; 52.9–63.3) | 84.4% (211/250; 79.3–88.7) | 59.6% (205/344; 54.2–64.8) | 82.0% (205/250; 76.7–86.6) |
| **All 12 classes, accuracy** | 78.7% (2,437/3,095; 77.3–80.2) | mean recall 69.5% | 78.8% (2,440/3,095; 77.4–80.3) | mean recall 69.7% |

### Second source (sUAS): share flagged as faulty, per class

| Class | open | research |
| --- | --- | --- |
| Cell | 100.0% (249/249; 98.5–100.0) | 100.0% (249/249; 98.5–100.0) |
| Multi-Cell | 100.0% (96/96; 96.2–100.0) | 100.0% (96/96; 96.2–100.0) |
| Open-Circuit Substring | 100.0% (26/26; 86.8–100.0) | 100.0% (26/26; 86.8–100.0) |
| Open-Circuit Module | 81.9% (353/431; 77.9–85.4) | 86.8% (374/431; 83.2–89.8) |
| Open-Circuit Multi-Substring | 100.0% (2/2; 15.8–100.0) | 100.0% (2/2; 15.8–100.0) |
| Short-Circuit Substring | 100.0% (15/15; 78.2–100.0) | 100.0% (15/15; 78.2–100.0) |
| Short-Circuit Module | 100.0% (21/21; 83.9–100.0) | 100.0% (21/21; 83.9–100.0) |
| Normal | 89.3% (2,531/2,835; 88.1–90.4) | 90.2% (2,557/2,835; 89.0–91.3) |

### Modules with electrically confirmed defects (DTU)

43 single modules with electroluminescence images or IV curves (soiled ones: photos), each in 12 to 16 thermal images from 8 to
20 m and at four levels of sunlight. Run after everything else, with the same frozen models. **The set holds no healthy
module**, so it cannot give an accuracy or a false alarm rate. Counted per module, because images of one module are not
independent; a module counts when more than half of its images do.

**Single images (`--crops`)**: all 43 modules were flagged (43/43; 91.8–100%), both tracks. Read this together with the
sUAS test, where the same mode also flagged 89% of normal panels: it flags nearly everything. Only 12 of 640 images
gave an automatic answer (research: 7); the rest said "a person should look". It does not tell warm from cool either:
461 of 461 images with a step below 3 K were flagged.

**Against neighbours**: 24 modules hang in one table, so they can be compared with each other.

| Defect | Modules | Median step in the module, 600 W/m² and more | Neighbour check finds | Whole tool flags, open | Whole tool flags, research |
|---|---|---|---|---|---|
| Short-circuited bypass diode | 2 | 25.6 K (all 7 such modules) | 2/2 | 2/2 | 2/2 |
| Cell cracks | 8 | 0.8 K | 0/8 | 4/8 | 1/8 |
| Cell interconnects | 8 | 1.3 K | 0/8 | 7/8 | 4/8 |
| Potential-induced degradation (PID) | 6 | 0.9 K | 0/6 | 0/6 | 0/6 |

- The neighbour check found the two diode faults in all 24 images from 600 W/m² up and in none of the 8 at 200 W/m².
  Do not fly in weak sun.
- Defects that warm the module by about 1 K are mostly invisible to the neighbour check, and what the classifier says
  about them is not reliable. Cracked cells were never named as such, as intended: that needs electroluminescence.
- Fault names are weak here: short-circuited diodes were called several hot cells or a possible broken module.
- Two diode modules are too few to say how often such faults are caught in general.

To repeat: unpack the archive, then
`python -m faults.training.dtu_check --data "IRT DATASET" --model faults/models/open-thermal.onnx --out dtu.json`.

### From baseline to final, on validation data

| Network | Faulty or normal, accuracy | 12 classes, accuracy | 12 classes, mean recall |
|---|---|---|---|
| Baseline: plain small CNN | 89.4% | 74.9% | 53.3% |
| Small residual network, augmentation, class weights | 92.3% | 79.9% | 68.6% |
| `open`: 2 networks, any grey scale, TN19 added | 89.6% | 78.8% | 69.3% |

The last step costs accuracy on InfraredSolarModules on purpose: the network no longer uses absolute brightness, which
means nothing with another camera.

## RGB: tried, and why nothing is shipped

No open dataset with a clear licence was found for snail trails, cracks, broken glass, soiling, droppings or
discolouration on aerial RGB images. As a research test only, a linear layer on frozen ImageNet features was trained on
794 web photos (`Faulty_solar_panel`, no licence stated; 142 exact duplicates removed):

| Test | Result |
|---|---|
| Six classes, same collection, 5-fold | 79.0% right (627/794; 76.0–81.8) |
| Another collection: dirty panels found | 31.4% (91/290; 26.1–37.1) |
| Another collection: clean panels called dirty | 23.0% (115/501; 19.3–26.9) |

So the good-looking score on photos from the same collection does not carry over to another one. It would be wrong to
offer this as a detector.

## Datasets and licences

| Dataset | Licence | Where checked | Used for |
|---|---|---|---|
| [InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules), Raptor Maps, 20,000 crops | MIT | LICENSE in the repository | training, validation, test (both tracks) |
| [Paired RGB-thermal UAV dataset of four PV plants in Vietnam](https://doi.org/10.5281/zenodo.23942610), part 1 | CC BY 4.0 | Zenodo record and README | plant TN19: training, validation, test. Plants TT, BIM2, TNDL: test only |
| [sUAS Infrared Image Dataset for PV Module Fault Classification](https://zenodo.org/records/20860870), 3,675 crops | CC BY 4.0 | Zenodo record | test only |
| [DTU PV plant, drone infrared](https://doi.org/10.11583/DTU.29665346.v1), 43 modules, 640 images | CC BY 4.0 | figshare record | test only; defects confirmed by electroluminescence or IV curves |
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
| [SolarFCD](https://arxiv.org/abs/2604.23662) | CC BY 4.0 as a whole, but one of its three parts is "Unknown" by its own table | a mix of a dust photo set, the web photos tested above and PVMD; its authors report that PVMD nearly vanished when duplicates were removed |
| PV-Multi-Defect | upstream states none | grey images of panels, no aerial RGB |
| Kaggle, Roboflow Universe, IEEE DataPort | varies | downloads need a login, or automated access is refused |

Attribution required by CC BY 4.0: the two Zenodo datasets and the DTU dataset above (contact: Rodrigo del Prado Santamaria, DTU), their authors as listed on the records. Changes made:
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
