---
name: solar-panel-finder
description: Find, outline and number every solar module in a GeoTIFF mosaic (thermal or RGB) with the panels/ tool, read its output, and work through modules marked needs_review. Use when someone has thermal.tif or rgb.tif of a solar site and wants panels.geojson, panel counts, table/row/column numbers, or asks why a panel is missing, doubtful or renumbered.
---

# Solar panel finder

Turns one georeferenced mosaic into `panels.geojson`. Nobody draws grids. It runs on the CPU without PyTorch.

## Run

```bash
cd panels
```

```bash
pip install -r requirements.txt
```

```bash
python -m panelfinder /path/to/thermal.tif -o /path/to/panels.geojson
```

Useful options:

| Option | When |
|---|---|
| `--previous old/panels.geojson` | A new flight of the same site. Keeps table, row and column numbers. Always use it when an earlier result exists. |
| `--module-size 2.28x1.13` | Only if the user knows the module size in metres. Not needed otherwise; a wrong value makes the result worse. |
| `--max-memory-gb 4 --threads 3` | These are the defaults. Do not raise them on the shared computer without asking. |
| `--device cuda` | Needs `onnxruntime-gpu`. Optional. |

If a run is stopped, run the same command again: finished rows of tiles are reused. Exit code 130 means stopped, 3 means the memory limit was reached.

If both mosaics exist, run each one separately and compare the counts. A large difference is worth reporting.

## Read the output

`panels.geojson`: one WGS84 polygon per module.

| Property | Meaning |
|---|---|
| `panel_id` | `T0003-R02-C015`: table 3, row 2, column 15 |
| `table_id`, `row`, `col` | Columns count to the east, rows to the south. For north-south trackers columns count to the south and rows to the east. |
| `confidence` | 0 to 1. Useful for sorting; it is not a calibrated probability. |
| `needs_review`, `review_reason` | See below |
| `recovered` | `true` if the network missed the module and the table grid put it back |

`panels.report.json`, next to it: counts, review reasons, `empty_places_in_tables` (grid places without a module), `discarded_weak_candidates`, area, time and peak memory.

## Review doubtful modules

1. Read `needs_review` and `review_reasons` in the report. Tell the user the number and the main reasons first.
2. Look at the places. Cut a window around the module from the mosaic with `rasterio`, draw the outline, and look at the picture. Take one picture per table, not one per module.
3. Decide per reason:

| `review_reason` | What to check |
|---|---|
| `recovered_weak` | Is there a module, only faint, or an empty place? |
| `weak` | Module or something similar: window, skylight, car, solar water heater? |
| `table_edge` | Does the table end here, or does it go on? |
| `gap_in_row` | One table with an absent module, or two tables? This decides the column numbers. |
| `isolated`, `unplaced` | A real single module, or a false find? |
| `irregular_table` | Do the outlines follow the modules? Often a seam or warp in the mosaic. |
| `nodata_edge` | Module cut off by the edge of the flight. A better flight is needed, not a decision. |
| `weak_table` | The whole table scored low: often ground or modules unlike the training data. Are they modules at all? |
| `odd_size` | Different module type, or something else? |

4. Write decisions to a copy, `panels.reviewed.geojson`: set `needs_review` to `false` for confirmed modules and delete false ones. Do not renumber the remaining modules. Keep the original file.
5. If you cannot tell from the picture, leave `needs_review` as it is and say so.

## When the result looks wrong

- **No or few modules:** check `working_gsd_m` in the report. The network works at 5 cm per pixel; on a much coarser mosaic modules may be too small to separate (not tested). Fly lower.
- **Wrong scale:** the coordinate system may be wrong. Pass `--module-size`.
- **Many false finds on roofs:** windows and skylights are the usual cause. Look at `isolated` and `weak` first.
- **Numbers changed since the last flight:** `--previous` was not used, or the mosaics are more than 5 m apart. See `previous.shift_m` and `previous.agreement`.
- **"no coordinate system":** the mosaic is not georeferenced. Make it with `ortho/`.

Never report the 99.5% target as an achieved result. The measured numbers and their limits are in `panels/README.md`.
