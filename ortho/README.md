# ortho

Turns a folder of geotagged drone photos of a solar site into one georeferenced GeoTIFF per camera:
`rgb.tif`, `thermal.tif` and a `report.json` that says what was used, what was left out and how far
positions can be trusted. Thermal and RGB are never mixed in one mosaic.

```bash
pip install -r ortho/requirements.txt
```

```bash
cd ortho && python -m drone_ortho quick /path/to/photos /path/to/output
```

| | `quick` | `accurate` |
|---|---|---|
| Needs | pip packages only | Docker and the image `opendronemap/odm:3.6.2` |
| Photos | straight down, with gimbal angles | straight down; angles optional |
| Terrain | flat to gently sloping | also hilly |
| How | geotags and gimbal angles, photo matching, one adjustment over the whole site | OpenDroneMap, called as an external program |

Start with `quick`. On the synthetic solar rows below it was at least as exact as `accurate`, and faster
on the real set that both were run on.

## What to expect

**The tool cannot remove an error that all photos share.** Ordinary GPS is off by one to a few metres for
a whole flight, and nothing in the photos shows it. The mosaic is then even in itself but sits beside
its true place. `report.json` states an estimate, and calls it measured only when check points are given.

| Positions from | Whole mosaic is off by | How this is known |
|---|---|---|
| Ordinary GPS | 1 to 3.5 m | measured, see Sheffield Cross and the synthetic sets |
| RTK geotags | about 0.1 m with `quick`, 0.2 m with `accurate` | measured on one site, Helenenschacht |
| Ordinary GPS and ground control points | about as much as the control points are wrong | measured: 0.1 m with exact points, 0.9 m with points probably read from a map |

For fault detection the more important question is whether neighbouring photos agree, because a jump of
one panel puts a fault on the wrong panel. That is in the next section.

## Measured

All runs used the defaults, `--max-memory-gb 4 --threads 3`, on a cloud machine with 4 virtual CPUs and
no GPU, often with a second job running beside them. **Nothing has been run on the target computer.**

### Real photos

| Set | Mode | Photos used | Error at check points (RMSE) | Time | Peak memory |
|---|---|---|---|---|---|
| Helenenschacht, RTK, 20 MP, 1.1 cm per pixel | `quick` | 166 of 176 | 0.085 m in the mosaic, 0.048 m for the camera positions; 5 points | 6.0 min | 2.5 GB |
| the same | `accurate`, 9 parts | 166 of 176 | 0.20 m in the mosaic; 5 points | 51 min | 3.8 GB |
| Sheffield Cross, ordinary GPS, 12 MP, 2.6 cm | `quick` | 172 of 172 | 1.9 m in the mosaic (3 of 5 points found), 2.9 m for the camera positions (5 points) | 7.9 min | 2.4 GB |
| the same, 3 control points used | `quick` | 172 of 172 | 0.88 m in the mosaic; 2 other points. The tool's own estimate was 0.92 m | 7.9 min | 2.4 GB |
| Aukerman, ordinary GPS, 18 MP, 2.7 cm | `quick` | 77 of 77 | no check points | 4.3 min | 2.4 GB |

- No check point was used to make the mosaic it checks.
- Helenenschacht: 10 photos taken at 45 degrees were rejected. The site is half forest, where `quick`
  matched only 430 of 1390 photo pairs, fell into several blocks and placed 6 photos by geotag alone.
  RTK kept it in place; with ordinary GPS such a site would show steps.
- Control points were also tried on Helenenschacht. All survey points were moved by 2.5 m on purpose and
  three of them given as control points. The mosaic followed: at the two others the camera positions were
  off by 0.075 m (RMSE). The mosaic check found one of the two, 0.12 m off.
- `accurate` on Helenenschacht reported by itself that the site was bent, by about 0.4 m at its edge.
- Sheffield Cross: its control points all have the same rounded height, so they were probably read from
  a map. Treat errors below about a metre on this set with caution.
- **None of these sets shows a solar site and none is thermal.** No public one with a usable licence and
  known positions was found.

### Synthetic solar sites, where the truth is known

Drawn by `tests/synth.py`: rows of panels 1.05 m wide and 1.5 m above ground, seen from 35 m by a
640 x 512 thermal camera or an RGB camera. Every photo has a GPS error of up to a few metres shared by the
flight, plus its own scatter. "Inner error" is what is left after taking away the shared shift.

| Site | Photos | Scatter per photo and axis | Mode | Inner error, median / worst window | Windows a panel or more off |
|---|---|---|---|---|---|
| Panels vary a little | 152 thermal | 0.3 m | `quick` | 0.05 / 0.14 m | 0 of 60 |
| the same | 152 thermal | 0.3 m | `accurate`, 3 parts | 0.07 / 5.3 m | 2 of 60 |
| Panels vary a little | 950 thermal | 0.3 m | `quick` | 0.05 / 0.11 m | 0 of 468 |
| Panels vary a little | 60 thermal | 0.6 m | `quick` | 0.07 / 0.15 m | 0 of 15 |
| the same | 60 thermal | 0.6 m | `accurate` | 0.07 / 0.11 m | 0 of 15 |

Photos in `quick` that ended half a panel or more from their true place:

| Scatter per photo and axis | Panels vary a little | Every panel identical |
|---|---|---|
| 0.3 m | 0 of 152 | 0 of 152 |
| 0.6 m | 0 of 60 | 0 of 60 |
| 1.0 m | 0 of 60 | **19 of 60** |

So with identical panels and geotags that scatter by a metre, whole groups of photos can sit one panel
off. The report warns about the situation (`whole groups of photos may sit one panel off`) but does not
name all the photos. In that failed run only 2 of the 19 were listed. RTK avoids this.

Thermal to RGB, two sites with a separate GPS error for each camera: the true offset went from 1.65 m to
0.10 m on the first, and on the second both mosaics ended with the same shift to within 0.05 m. The tool's
own figure, taken at windows it did not use for the fit, was 0.05 and 0.04 m. If a shift by one panel would
fit nearly as well, thermal is left where it was and `ambiguous` is true.

Temperatures in the finished mosaic at the 50th, 99th and 99.9th percentile, in degrees Celsius: true
24.99, 38.68, 38.88; `quick` 24.82, 38.64, 38.86; `accurate` 25.22, 38.67, 39.32.

## How large a site

`quick`: time grows with the number of photos, memory hardly does. The largest run was 950 thermal
photos over about 5 hectares: 20 minutes and 2.0 GB, with another job running beside it. Photos of 12 to
20 MP took 2 to 3.5 seconds each, so 1000 of them should take about an hour. That is an estimate, and
nothing above 176 such photos was run.

`accurate`: OpenDroneMap's own guide asks for 16 GB at 250 photos. At 4 GB it is run in one process and,
above about 68 photos of 20 MP or 136 of 10 MP or less, split into parts sized to stay under the limit.
The largest runs were 166 photos of 20 MP (51 minutes, 3.8 GB, so close to the limit) and 152 thermal
photos (6 minutes, 1.2 GB). A first try with larger parts was stopped by the memory limit. At that pace,
500 photos of 20 MP would take 2.5 hours or more. **That is an estimate; larger sites were not run.**
If it stops with "ran out of memory", give a smaller `--split`.

## What is refused

- photos without GPS position; a folder where fewer than 3 usable photos are left
- photos tilted more than 20 degrees from straight down (`--max-off-nadir`)
- overlap below 50 percent. Fly 75 percent along and 65 percent across the lines, **measured for the
  thermal camera**, which sees less than the RGB camera.
- the same point given as control point and as check point

## Real temperatures

| Source | Result |
|---|---|
| TIFF with temperatures | float32 degrees Celsius with `--tiff-units`; the tool does not guess the unit |
| FLIR radiometric JPEG | read directly, with the camera settings stored in the file; **tested only on files made for the test** |
| DJI radiometric JPEG | only with `--dji-irp /path/to/dji_irp` from DJI's Thermal SDK; **not tested with the real program** |
| Anything else | an image, tagged `RADIOMETRIC=NO`. No temperatures may be read from it. |

The DJI Thermal SDK is neither included nor downloaded. Its licence text is only inside the download, so
commercial use and passing it on **could not be confirmed**. Read it before use.

OpenDroneMap can calibrate some thermal cameras itself (its documentation names the MicaSense Altum, DJI
Zenmuse XT and H20 series). That route is not used: `accurate` hands it temperatures already read by this
tool, as whole numbers of 0.01 kelvin, and turns off its colour levelling. With levelling on, the hottest
percentiles came out 1.9 degrees too high.

## Output

- `rgb.tif`: Cloud Optimized GeoTIFF, 8-bit, 4 bands with alpha. `thermal.tif`: one float32 band in degrees
  Celsius, nodata -9999, or an image like `rgb.tif` with the tag `RADIOMETRIC=NO`. Both in the UTM zone of the site.
- Where thermal photos overlap, each pixel comes from one photo, so hot cells are not averaged away.
- `report.json`: photos used, photos rejected with the reason, metres per pixel, position error,
  matching, thermal to RGB offset, warnings, time and peak memory.

Notes on `report.json`:

| Entry | Meaning |
|---|---|
| `position_error.measured` | false: an estimate from the kind of GPS; true: compared with check points |
| `placed_by_geotag_only` | nothing matched, the photo sits where its geotag says |
| `could_be_one_panel_off` | another place, usually one panel away, fits almost as well |
| `separate_blocks` | more than one number: steps are possible where blocks meet |
| `dome` (accurate) | how far OpenDroneMap bent the site, from its camera tilts against the gimbal's |
| `thermal_to_rgb.remaining_p95_m` | offset left between the two mosaics |

A stopped run continues when the same command is given again. Temporary files are removed when it is done,
unless `--keep-work` is given. `accurate` needs free disk space of roughly 5 times the photos (a rough allowance, not measured).

Flat sites photographed only straight down can be bent into a dome by OpenDroneMap, because lens
distortion and a curved site look alike. On a synthetic site this put the edges more than a metre off.
`accurate` therefore uses its planar solver (`--solver`) when all photos look straight down from
an even height, and compares camera tilts with the gimbal afterwards.

## Tests

```bash
pip install -r ortho/requirements-dev.txt
```

```bash
cd ortho && python -m pytest -q
```

About 4 minutes. They cover metadata, map maths, temperatures, file checks, whole runs on synthetic sites,
thermal onto RGB, control points, a killed run that continues, and refusals. Runs of OpenDroneMap are not part of the tests.

Not tested: real thermal files of any maker, a real solar site, terrain with strong relief in `quick`, the
target computer, `--dji-irp` with DJI's program, and control points in `accurate`.

## Licences

| What | Licence | How it is used |
|---|---|---|
| NumPy, SciPy, OpenCV (headless), Rasterio, pyproj, Pillow | BSD-3-Clause, BSD-3-Clause, Apache-2.0, BSD-3-Clause, MIT, MIT-CMU | installed with pip |
| OpenDroneMap 3.6.2 | AGPL-3.0 | separate program in Docker, only for `accurate`; no code copied. Offering a changed version to others over a network obliges you to publish the changes. |
| DJI Thermal SDK | not confirmed | optional, supplied by the user |
| Aukerman photos (OpenDroneMap `odm_data_aukerman`) | CC0 | measurements only, not in this repository |
| Helenenschacht photos (`odm_data_helenenschacht`) | GPL-3.0 | measurements only, not in this repository |
| Sheffield Cross photos (`drone_dataset_sheffield_cross`) | Unlicense | measurements only, not in this repository |

The wheels of OpenCV and Rasterio include further libraries under their own licences, FFmpeg (LGPL-2.1) in
OpenCV among them.
