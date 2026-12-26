"""Command line. See README.md for examples."""
import argparse
import math
import os
import shutil
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def build_parser():
    ap = argparse.ArgumentParser(prog="drone_ortho", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--max-memory-gb", type=float, default=4.0)
        p.add_argument("--threads", type=int, default=3)

    for mode, text in (("quick", "pip packages only"), ("accurate", "OpenDroneMap in Docker")):
        p = sub.add_parser(mode, help=text)
        p.add_argument("photos", help="folder of geotagged photos, searched with its subfolders")
        p.add_argument("out", help="folder for rgb.tif, thermal.tif and report.json")
        common(p)
        p.add_argument("--gsd", type=float, help="metres per pixel (default: that of the photos)")
        p.add_argument("--gps-accuracy", type=float,
                       help="GPS error in metres per axis (default: from the photo, else 1.5)")
        p.add_argument("--ground-elevation", type=float,
                       help="terrain height, in the height system of the photos' GPS altitude")
        p.add_argument("--hfov", type=float, help="horizontal field of view in degrees")
        p.add_argument("--max-off-nadir", type=float, default=20.0,
                       help="reject photos tilted more than this many degrees")
        p.add_argument("--tiff-units", choices=["celsius", "kelvin", "centikelvin", "decikelvin"],
                       help="what the numbers in thermal TIFFs mean")
        p.add_argument("--dji-irp", help="path to dji_irp from DJI's Thermal SDK, if installed")
        p.add_argument("--gcp", help="ground control points, used (gcp_list.txt layout)")
        p.add_argument("--check-points", help="same layout, only measured, never used")
        p.add_argument("--keep-work", action="store_true", help="keep the temporary files")
        if mode == "accurate":
            p.add_argument("--split", type=int, help="photos per part (default: from memory)")
            p.add_argument("--solver", choices=["auto", "planar", "incremental"], default="auto",
                           help="how ODM places cameras: planar for flat sites photographed "
                                "straight down, incremental otherwise")
            p.add_argument("--odm-image", default=None)
    p = sub.add_parser("align", help="move thermal.tif onto rgb.tif")
    p.add_argument("rgb"), p.add_argument("thermal"), common(p)
    p = sub.add_parser("check", help="check that a file is a usable mosaic")
    p.add_argument("tif")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    from . import Refused
    from .limits import MemoryGuard, apply_threads
    if a.command == "check":
        from .mosaic import check_cog
        bad = check_cog(a.tif)
        print("\n".join(bad) or "OK")
        return 1 if bad else 0
    if a.threads < 1 or a.max_memory_gb < 1:
        print("--threads must be at least 1 and --max-memory-gb at least 1", file=sys.stderr)
        return 2
    apply_threads(a.threads)
    try:
        with MemoryGuard(a.max_memory_gb):
            if a.command == "align":
                import json
                from .align import align
                print(json.dumps(align(a.rgb, a.thermal, a.max_memory_gb, a.threads), indent=2))
                return 0
            return run(a)
    except Refused as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. Run the same command again to continue.", file=sys.stderr)
        return 130


def run(a):
    import numpy as np

    from . import Refused, __version__, odm, quick
    from .align import align
    from .checks import measure_points
    from .geometry import ground_size, outline
    from .limits import Clock, peak_gb, write_json
    from .match import choose_pairs
    from .metadata import scan
    from .mosaic import check_cog
    from .prepare import (group_cameras, project_crs, read_points, refuse_if_bad,
                          refuse_low_overlap, reject, set_priors)
    from .radiometry import Reader
    from .surface import Surface

    log = lambda s: print(s, flush=True)
    clock = Clock()
    accurate = a.command == "accurate"
    if not os.path.isdir(a.photos):
        raise Refused(f"no such folder: {a.photos}")
    os.makedirs(a.out, exist_ok=True)
    if accurate:
        a.odm_image = a.odm_image or odm.IMAGE
        odm.docker_ready(a.odm_image)

    photos, unreadable = scan(a.photos)
    if a.hfov:
        for p in photos:
            p.focal_px = p.width / 2 / math.tan(math.radians(a.hfov / 2))
            p.focal_source = "--hfov"
    log(f"{len(photos)} photos found")
    # Quick mode needs angles; ODM works them out itself.
    good, bad = reject(photos, need_angles=not accurate, max_off_nadir=a.max_off_nadir)
    refuse_if_bad("this folder", good, bad + unreadable)
    crs = project_crs(good)
    used = read_points(a.gcp, crs) if a.gcp else {}
    checks = read_points(a.check_points, crs) if a.check_points else {}
    if set(used) & set(checks):
        raise Refused("the same point is in --gcp and --check-points, so it cannot check anything")

    # Settings that change the result get their own work folder, so a restart never mixes runs.
    import hashlib
    settings = {k: v for k, v in vars(a).items() if k not in ("threads", "max_memory_gb", "keep_work", "out")}
    state = [(p.name, os.path.getsize(p.path), os.path.getmtime(p.path)) for p in photos]
    key = hashlib.sha256(repr((__version__, sorted(settings.items()), state)).encode()).hexdigest()[:12]
    work = os.path.join(a.out, ".work", key)
    os.makedirs(work, exist_ok=True)

    report = dict(tool="drone_ortho", version=__version__, mode=a.command, crs=crs.to_string(),
                  photos=dict(found=len(photos) + len(unreadable), used=0, rejected=[
                      dict(photo=n, reason=r) for n, r in bad + unreadable]),
                  mosaics={}, thermal_to_rgb=None, warnings=[],
                  limits=dict(max_memory_gb=a.max_memory_gb, threads=a.threads))
    clock.lap("read_metadata")
    if a.command == "accurate":
        report["warnings"].append("accurate mode needs disk space of roughly 5 times the photos")

    made = {}
    for cam in group_cameras(good):
        n = len(cam.photos)
        if n < 3:
            report["photos"]["rejected"] += [dict(photo=p.name, reason=(
                f"only {n} photos from this camera or zoom setting")) for p in cam.photos]
            continue
        log(f"{cam.name}: {n} photos, {cam.photos[0].model or 'unknown camera'}, "
            f"{cam.size[0]} x {cam.size[1]}")
        reader = Reader(cam.photos, a.tiff_units, a.dji_irp)
        if reader.note:
            report["warnings"].append(f"{cam.name}: {reader.note}")
        out = os.path.join(a.out, f"{cam.name}.tif")
        poses = lens = None
        surface = Surface.flat()
        if accurate:
            ready = all(p.focal_px and p.tilt is not None for p in cam.photos)
            if ready:
                h, _ = quick.heights_above_ground(cam, crs, a, reader, os.path.join(work, cam.name), log)
                set_priors(cam, crs, h, a.gps_accuracy)
                poses, lens = cam.prior, np.array([cam.focal, 0.0, 0.0])
                refuse_low_overlap(cam.name, choose_pairs(poses, lens, cam.size)[1])
                gsd = a.gsd or float(np.median(ground_size(poses, lens)))
                shape = outline(poses[0], lens, cam.size)
                reach = 0.2 * float(np.linalg.norm(shape[0] - shape[2]))
            else:
                report["warnings"].append(f"{cam.name}: no angles or focal length, so overlap was "
                                          "not checked before running")
                gsd, reach = a.gsd or 0.02, 30.0
            section = odm.run_camera(cam, reader, crs, out, work, a, gsd, reach, used, log)
            dome = section["dome"]
            if used:
                report["warnings"].append(f"{cam.name}: the estimated error ignores the control points, "
                                          "whose fit is not checked here; use --check-points")
            if dome and dome["error_at_edge_m"] > 0.4:
                report["warnings"].append(
                    f"{cam.name}: OpenDroneMap bent the site; positions near its edge are off by "
                    f"about {dome['error_at_edge_m']} m. Try the other --solver or mode quick, and "
                    "add some tilted photos or ground control points to the next flight")
        else:
            section, poses, lens, surface = quick.run_camera(cam, reader, crs, out, work, a, used, log)
            if section["placed_by_geotag_only"]:
                k = len(section["placed_by_geotag_only"])
                report["warnings"].append(f"{cam.name}: {k} photos could not be matched and sit "
                                          "where their geotag says")
            if section["could_be_one_panel_off"]:
                k = len(section["could_be_one_panel_off"])
                report["warnings"].append(f"{cam.name}: {k} photos fit almost as well one panel or "
                                          "row further along; see could_be_one_panel_off")
            if quick.slip_likely(section):
                report["warnings"].append(
                    f"{cam.name}: the geotags scatter by {section['geotag_scatter_m']} m from photo to "
                    "photo and most overlaps fit at several shifts, so whole groups of photos may "
                    "sit one panel off without being listed; use RTK photos or mode accurate, and "
                    "compare with known panels")
            if used and section["control_points_used"] < 3:
                report["warnings"].append(f"{cam.name}: only {section['control_points_used']} control "
                                          "points are seen in its photos; use at least 3, well spread")
            if len(section["matching"]["separate_blocks"]) > 1:
                report["warnings"].append(f"{cam.name}: matched photos form several separate "
                                          "blocks; steps are possible where blocks meet")
        section.update(file=os.path.basename(out), photos_used=n - len(section.get("left_out_by_odm", [])),
                       radiometric=reader.radiometric if cam.photos[0].kind == "thermal" else None)
        section["position_error"] = quick.estimated_error(cam, section)
        if poses is not None and checks:
            found = measure_points(out, cam, reader, checks, poses, lens, surface,
                                   solved=not accurate)
            section["position_error"]["check_points"] = found
            section["position_error"]["measured"] = found["found"] > 0
        problems = check_cog(out)
        if problems:
            raise RuntimeError(f"{out}: {', '.join(problems)}")
        report["mosaics"][cam.name] = section
        report["photos"]["used"] += section["photos_used"]
        report["photos"]["rejected"] += [dict(photo=p, reason="OpenDroneMap could not place it")
                                         for p in section.get("left_out_by_odm", [])]
        made[cam.name] = out
        clock.lap(cam.name)
    if not made:
        raise Refused("no camera has at least 3 usable photos")
    if "rgb" in made and "thermal" in made:
        try:
            report["thermal_to_rgb"] = align(made["rgb"], made["thermal"], a.max_memory_gb, a.threads)
            if report["thermal_to_rgb"]["ambiguous"]:
                report["warnings"].append("thermal and RGB could not be aligned with certainty")
        except ValueError as e:
            report["warnings"].append(f"thermal and RGB not aligned: {e}")
        clock.lap("align")
    odm_peak = max([m.get("odm", {}).get("peak_memory_gb") or 0 for m in report["mosaics"].values()])
    report["resources"] = dict(peak_memory_gb=round(max(peak_gb(), odm_peak), 2),
                               seconds=clock.steps, seconds_total=round(sum(clock.steps.values()), 1))
    write_json(os.path.join(a.out, "report.json"), report)
    if not a.keep_work:
        shutil.rmtree(os.path.join(a.out, ".work"), ignore_errors=True)
    for w in report["warnings"]:
        log(f"warning: {w}")
    log(f"Done: {', '.join(sorted(made.values()))} and report.json")
    return 0
