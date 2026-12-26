---
name: solar-fault-detection
description: Find faults on solar panels from thermal or RGB drone mosaics plus panels.geojson, or from a folder of single-panel thermal images, using the repo's faults tool. Use when asked to check, classify or report panel faults (hot cells, hot spots, bypass diodes, offline modules or strings, shading, vegetation, soiling, snail trails, cracks), to read faults.geojson, or to say how accurate the fault results are.
---

# Solar fault detection

## Run

From the repository root, once: `pip install -r faults/requirements.txt`

```bash
python -m faults --thermal thermal.tif --rgb rgb.tif --panels panels.geojson --out out/faults.geojson
```

Either mosaic may be left out. For a folder of single-panel thermal images:

```bash
python -m faults --crops folder --out out/faults.geojson
```

- Needs a projected GeoTIFF and `panels.geojson` from `panels/`. If there is none, make it with `panels/` first.
- Defaults stay inside the shared machine's limits: `--max-memory-gb 4 --threads 3`. Do not raise them unless asked.
- If a run is stopped, repeat the same command and it goes on. `--fresh` starts over.
- `--fault-rate 0.02` is the expected share of faulty panels. It changes `confidence`, not what is flagged.

## Read the results

Three files. Always read all three, and the warnings.

| File | Holds |
|---|---|
| `faults.geojson` | one feature per finding: `panel_id`, `fault_type`, `source`, `confidence`, `delta_t_c`, `severity`, `needs_review` |
| `faults.panels.csv` | one row for **every** panel: `normal`, `fault`, `unsure` or `not_checked`, with the reason |
| `faults.summary.json` | counts, ground resolution, warnings, time and memory |

- A panel missing from `faults.geojson` is not proof that it is fine. Look it up in `faults.panels.csv`:
  `not_checked` means it was not (fully) in the mosaic. Report that number.
- `delta_t_c` is the step in degrees C against the neighbours, or null when the mosaic is not radiometric. Drone
  temperatures are apparent values: good for differences, not for absolute readings.
- `severity` is a simple rule from type and temperature step, not a power-loss estimate.
- Pass every "too coarse" warning on to the user. The faults it names were not looked for properly.

## When to answer "unsure"

Say "unsure, a person should look" and do not turn it into yes or no when:

- `status` is `unsure` or `needs_review` is true;
- the warning says the mosaic is too coarse for that fault;
- the type is `possible_broken_module`, `unknown_anomaly` or `visual_anomaly`;
- the source is `rgb`: there is no trained RGB model, only "looks different from its neighbours";
- single crops are used and the question is about an offline module or string: one crop cannot show it.

Never do these:

- Never claim fine cell cracks from drone photos. They need electroluminescence imaging.
- Never say that snail trails, cracks, broken glass, droppings, soiling or discolouration are absent because the RGB
  step found nothing. It does not detect them by name.
- Never say the tool is 99.5% accurate. That is the project's target. It has not been reached.

## What the measured accuracy covers

The numbers are in `faults/README.md`, section "Results". Quote them with their count, interval and test set, and add
the limits:

- The new-plant results are the best guide to an unseen site. The InfraredSolarModules test comes from the same source
  as the training data and says little about a new site.
- Labels were made by people looking at pictures. Only the DTU test has electrically confirmed defects. It has no healthy
  module, so its "43 of 43 flagged" is not an accuracy: single-image mode flags nearly everything.
- Thermal photos taken in weak sun (well below 600 W/m²) hide even strong faults from the neighbour check.
- At a real fault rate of 1 to 2%, a good share of flagged panels are false alarms. Quote the precision at that rate,
  not the balanced accuracy.
- Not covered: thin film other than InfraredSolarModules, half-cut and glass-glass panels, low sun, wind, and mosaics
  made by `ortho/`. The plants were tested on single thermal frames, not on stitched mosaics.

At a new site, ask the user to have 300 random `normal` panels and all flagged ones checked before relying on the
result (`faults/LABELLING.md`, section 5).

## Research models

`--model /path/to/research-thermal.onnx` uses a model trained with non-commercial data. It is not in the repository and
must not be used for commercial work. `faults/README.md` has the command that rebuilds it.
