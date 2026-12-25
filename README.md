# drone-vision

Drone photos in, one GeoTIFF and a list of faults per solar panel out. Nobody draws grids or outlines by hand.

```
drone photos -> ortho/ -> one GeoTIFF per camera -> panels/ -> every panel found and numbered -> faults/ -> faults per panel
```

| Folder | Job | Runs on |
|---|---|---|
| `ortho/` | Geotagged thermal or RGB photos to a single georeferenced GeoTIFF | ground computer |
| `panels/` | Find each panel, its row and its table automatically, replacing hand-drawn grids | ground computer |
| `faults/` | Classify faults on each panel from thermal and RGB | ground computer |
| `edge/` | Small first-pass detector and capture checks on the drone (later) | drone |
| `lines/` | Transmission lines and towers (later) | ground computer |

Status: nothing is trained or measured yet.

## Shared file formats

Every stage is a command line tool that reads and writes files, so any stage can be replaced or run alone.

- **Mosaic**: `rgb.tif`, `thermal.tif`. Cloud Optimized GeoTIFF, projected CRS in metres, nodata or alpha set. Thermal is float32 degrees Celsius in band 1 when the source is radiometric; otherwise it is an image and the tag `RADIOMETRIC=NO` is set.
- **`panels.geojson`** (WGS84 polygons): `panel_id`, `table_id`, `row`, `col`, `confidence`, `needs_review`.
- **`faults.geojson`** (the panel polygon, or a smaller box inside it): `panel_id`, `fault_type`, `source` (`thermal` or `rgb`), `confidence`, `delta_t_c` (null when not radiometric), `severity`, `needs_review`.

## Target computer

6-core desktop CPU (Ryzen 5 5600G), 16 GB RAM, optionally a GTX 1650 with 4 GB of video memory. **The machine is shared with other services that must not slow down**, so every tool:

- takes `--max-memory-gb` (default 4) and `--threads` (default 3), stays inside them, and works through large files in tiles;
- runs on the CPU alone, and uses the GPU only as an optional speed-up within 3.5 GB of video memory;
- can be stopped and resumed, and cleans up its temporary files.

Training never runs on this machine.

## Rules

- Small models only: exported to ONNX, runnable without PyTorch, able to run on a CPU.
- The current goal is research: find out how accurate this can be. Published datasets with non-commercial or research-only licences may be used for that. Every dataset, code base and set of weights is listed with its licence.
- Two tracks, reported side by side. **open**: trained only on data that allows commercial use. **research**: trained on everything. Research models are named `research-*`, are not for commercial use, and their weights are not published here.
- Accuracy is reported only as measured on held-out images, split by site or flight, with counts and confidence intervals. The target is 99.5%; it is not a claim.
- "Unsure" is a valid answer. A finding the model is not sure of is marked `needs_review`.
- No datasets, customer data or secrets in this repository. It is public.
