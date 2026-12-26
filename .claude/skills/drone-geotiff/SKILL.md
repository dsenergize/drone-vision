---
name: drone-geotiff
description: Turn a folder of geotagged drone photos (thermal or RGB) of a solar site into one georeferenced GeoTIFF per camera, and explain the result. Use when someone has drone photos and wants a mosaic, orthophoto, GeoTIFF or map of a site, wants thermal and RGB lined up, or asks why a run was refused or how accurate a mosaic is.
---

# Drone photos to GeoTIFF

The tool is in `ortho/`. It writes `rgb.tif`, `thermal.tif` and `report.json`. `panels/` reads the
mosaics next. Limits, measured errors and licences are in `ortho/README.md`; quote numbers from
there, never from memory.

## Before running

1. Put all photos of one site and one flight day in one folder. Thermal and RGB may be mixed; the
   tool separates them and never puts both in one mosaic.
2. Use the original files. Photos sent through chat apps or edited have lost their GPS data.
3. Do not copy photos, mosaics or reports into the repository. It is public.

## Pick a mode

| Situation | Mode |
|---|---|
| Flat or gently sloping site, straight-down photos, answer wanted soon, or no Docker | `quick` |
| Hilly site, tall objects or forest, photos without gimbal angles, or `quick` reports many unmatched photos or several blocks | `accurate` |
| Not sure | `quick` first, read the report, then decide |

On flat solar rows `accurate` is not more exact than `quick`; see the measurements in the README.
It runs OpenDroneMap (AGPL-3.0) in Docker as a separate program, is much slower and needs disk space.
Neither mode removes the GPS error shared by a whole flight. Only RTK or ground control points do.

## Run

```bash
pip install -r ortho/requirements.txt
```

```bash
cd ortho && python -m drone_ortho quick /path/to/photos /path/to/output
```

```bash
cd ortho && python -m drone_ortho accurate /path/to/photos /path/to/output
```

Useful options:

- `--max-memory-gb 4 --threads 3` are the defaults for the shared computer. Do not raise them there.
- `--gcp points.txt` uses ground control points; `--check-points points.txt` only measures them.
  Both use OpenDroneMap's `gcp_list.txt` layout. Never give the same point to both.
- `--dji-irp /path/to/dji_irp` reads real temperatures from DJI thermal photos. The user must
  download DJI's Thermal SDK and accept its licence themselves. Do not fetch it for them.
- `--tiff-units celsius|kelvin|centikelvin|decikelvin` for thermal TIFFs. Ask; do not guess.
- `--ground-elevation` and `--hfov` when the tool says height or lens is missing.

Long runs belong in the background. If a run stops, give the same command again: it continues.

Exit codes: 0 done, 1 error, 2 refused (the photos cannot give a trustworthy mosaic), 3 stopped at the
memory limit, 130 stopped by the user.

## When it refuses

Tell the user the reason and what to change in the next flight. Do not loosen `--max-off-nadir` to
get past a refusal without saying what that does to the result.

- **No GPS position**: original files are needed.
- **Oblique view**: fly with the camera straight down (gimbal pitch -90).
- **Too little overlap**: fly 75% along and 65% across the lines, measured for the *thermal* camera,
  which sees less than the RGB camera.

## Read report.json

Check in this order and tell the user what you find:

1. `warnings`: pass every one on.
2. `photos.rejected`: how many and why.
3. `mosaics.<name>.position_error`: `measured: false` means an **estimate** from the kind of GPS.
   Say "estimated". Only `check_points` with `found` above 0 is a measurement.
4. `mosaics.<name>.matching` (quick): `separate_blocks` should hold one number. Several mean the
   mosaic can have steps.
5. `could_be_one_panel_off` and `placed_by_geotag_only` (quick): faults seen in these photos may be
   assigned to the wrong panel. If either is more than a few photos, suggest `accurate`.
   A warning that **whole groups of photos may sit one panel off** is worse: the photos are not
   all listed. Do not hand out panel numbers from such a mosaic before comparing a few known panels.
6. `dome` (accurate): `error_at_edge_m` above 0.4 gives a warning. Positions near the edge of the
   site are off by about that much. Try the other `--solver`, or `quick`.
7. `thermal_to_rgb`: panels found on one mosaic are used on the other, so
   `remaining_p95_m` must stay well under half a panel width (about 0.5 m). If `ambiguous` is
   true, the mosaics were **not** aligned; do not carry panels across.
8. `mosaics.thermal.radiometric`: false means the thermal file is only a picture. No temperatures or
   temperature differences may be stated from it.

Check a file at any time:

```bash
cd ortho && python -m drone_ortho check /path/to/output/thermal.tif
```
