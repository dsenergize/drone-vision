"""Accurate mode: run OpenDroneMap in Docker as a separate program.

OpenDroneMap is AGPL-3.0. Nothing from it is copied or imported here; this module only
writes a project folder, starts the container and reads the files it leaves behind.
"""
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import Refused
from .geometry import pixel_to_ground, to_map
from .mosaic import BLOCK, NODATA, finish_cog, gdal_env

IMAGE = "opendronemap/odm:3.6.2"
KELVIN_STEP = 0.01


def most_photos(max_memory_gb, megapixels):
    """Photos ODM can take at once. Measured: 77 of 18 MP peaked at 3.5 GB, 134 of 20 MP failed at 4 GB."""
    return max(20, int(17 * max_memory_gb * min(2.0, 20 / megapixels)))


def split_size(xy, most, reach_m):
    """(photos per part before overlap, overlap in metres), so that a part with its overlap
    holds at most `most`. The overlap is two photo spacings, but no more than reach_m.

    ODM adds every photo within `overlap_m` of a part to it. On a small site that can double
    or triple the part, which is what decides the memory.
    """
    if len(xy) <= most:
        return len(xy), reach_m
    area = max(float(cv2.contourArea(cv2.convexHull(np.float32(xy - xy.mean(0))))), 1.0)
    density = len(xy) / area
    overlap_m = min(reach_m, 2 / math.sqrt(density))
    for split in range(most, 10, -1):
        side = math.sqrt(split / density)
        if density * (side**2 + 4 * side * overlap_m + math.pi * overlap_m**2) <= most:
            return split, overlap_m
    return 10, overlap_m


def docker_ready(image):
    if not shutil.which("docker"):
        raise Refused("accurate mode needs Docker, which is not installed; use quick mode")
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        raise Refused("Docker is installed but not running or not allowed for this user")
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        raise Refused(f"the OpenDroneMap image is missing; run: docker pull {image}")


def _stage_name(p):
    return p.name.replace(os.sep, "__")


def stage(cam, reader, project):
    """Put the usable photos in the project folder. Temperatures become 0.01 K integers."""
    folder = os.path.join(project, "images")
    os.makedirs(folder, exist_ok=True)
    geo = ["EPSG:4326"]
    for p in cam.photos:
        name = _stage_name(p)
        if reader.radiometric:
            name = os.path.splitext(name)[0] + ".tif"
        out = os.path.join(folder, name)
        alt = p.gps_alt if p.gps_alt is not None else p.rel_alt
        geo.append(f"{name} {p.lon:.9f} {p.lat:.9f}" + (f" {alt:.3f}" if alt is not None else ""))
        if os.path.exists(out):
            continue
        tmp = os.path.join(folder, ".partial")
        if reader.radiometric:
            k = (reader.load(p) + 273.15) / KELVIN_STEP
            exif = Image.Exif()
            exif[271], exif[272] = p.make or "thermal", p.model or "thermal"
            sub = exif.get_ifd(0x8769)
            if p.focal_px:
                sub[37386] = p.focal_mm or 10.0
                sub[41989] = max(1, round(p.focal_px / max(p.width, p.height) * 36))
            sub[36867] = p.time or "2000:01:01 00:00:00"
            exif[0x8769] = 0  # Pillow writes the sub-table to TIFF only when this exists
            Image.fromarray(np.clip(np.round(k), 0, 65535).astype(np.uint16)).save(
                tmp, format="TIFF", exif=exif)
        else:
            try:
                os.link(p.path, tmp)  # no copy when on the same disk
            except OSError:
                shutil.copyfile(p.path, tmp)
        os.replace(tmp, out)
    with open(os.path.join(project, "geo.txt"), "w") as f:
        f.write("\n".join(geo) + "\n")


def pick_solver(cam):
    """'planar' for straight-down photos from an even height, else 'incremental'.

    From such photos alone the lens distortion cannot be told from a curved site, and the
    incremental solver then bends the site into a dome. The planar solver starts from a plane.
    """
    if any(p.off_nadir is None or p.off_nadir > 10 or p.rel_alt is None for p in cam.photos):
        return "incremental"
    h = np.array([p.rel_alt for p in cam.photos])
    return "planar" if np.ptp(np.percentile(h, [5, 95])) < 0.1 * np.median(h) else "incremental"


def dome_check(cam, project):
    """Compare ODM's camera tilts with the gimbal's to find a site bent into a dome or bowl.

    A single gimbal reading is off by a degree or so, but a tilt that grows steadily away from
    the middle of the site is a mistake of the reconstruction. Returns None if not measurable.
    """
    if cam.prior is None or any("sensefly" in p.angle_source for p in cam.photos):
        return None    # no gimbal, or a camera fixed in a wing whose angles are too rough
    # Where each photo should look, sideways per metre of height, by its gimbal.
    middle = np.array([[(cam.size[0] - 1) / 2, (cam.size[1] - 1) / 2]])
    look = {os.path.splitext(_stage_name(p))[0]:
            (pixel_to_ground(pose, np.array([cam.focal, 0, 0]), cam.size, middle)[0] - pose[:2]) / pose[2]
            for p, pose in zip(cam.photos, cam.prior)}
    folders = sorted(glob.glob(os.path.join(project, "submodels", "submodel_*"))) or [project]
    worst = None
    for folder in folders:
        path = os.path.join(folder, "opensfm", "reconstruction.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            parts = json.load(f)
        for part in parts:
            place, gap = [], []
            ground = np.median([q["coordinates"][2] for q in part["points"].values()] or [0])
            for name, shot in part["shots"].items():
                wanted = look.get(os.path.splitext(name)[0])
                if wanted is None:
                    continue
                R = cv2.Rodrigues(np.array(shot["rotation"], float))[0]
                c, axis = -R.T @ np.array(shot["translation"]), R[2]
                if axis[2] > -0.5:
                    continue
                h = c[2] - ground
                place.append(c[:2])
                gap.append((axis[:2] / -axis[2] - wanted) * h)
            if len(place) < 12:
                continue
            place, gap = np.array(place), np.array(gap)
            q = place - place.mean(0)
            keep = np.ones(len(q), bool)
            for _ in range(4):
                d = gap - np.median(gap[keep], axis=0)
                k = float((q[keep] * d[keep]).sum() / (q[keep] ** 2).sum())
                r = np.linalg.norm(d - k * q, axis=1)
                keep = r <= 3 * np.median(r[keep]) + 1e-6
            reach = float(np.percentile(np.linalg.norm(q, axis=1), 90))
            found = dict(stretch_percent=round(100 * k, 2), error_at_edge_m=round(abs(k) * reach, 2))
            if worst is None or found["error_at_edge_m"] > worst["error_at_edge_m"]:
                worst = found
    return worst


def options(cam, crs, gsd, opts, overlap_m, use_geo, gcp):
    """Command line for ODM, set for a small shared machine."""
    mp = cam.size[0] * cam.size[1] / 1e6
    xy = np.column_stack(to_map(crs, [p.lon for p in cam.photos], [p.lat for p in cam.photos]))
    split, overlap_m = split_size(xy, most_photos(opts.max_memory_gb, mp), overlap_m)
    split = opts.split or split
    sigma = float(np.median([p.sigma_xy or 1.5 for p in cam.photos]))
    args = [
        "--fast-orthophoto", "--skip-3dmodel", "--skip-report", "--optimize-disk-space",
        # One worker: with more, ODM queues photos by the free memory of the whole computer,
        # not of its container, and is killed at 4 GB.
        "--max-concurrency", "1", "--no-gpu",
        "--feature-quality", "high" if mp < 2 else "medium",
        "--gps-accuracy", f"{max(sigma, 0.05):.3f}",
        "--orthophoto-resolution", f"{gsd * 100:.3f}",
        "--orthophoto-compression", "DEFLATE",
        "--sfm-algorithm", opts.solver if opts.solver != "auto" else pick_solver(cam),
    ]
    if len(cam.photos) > split:
        args += ["--split", str(split), "--split-overlap", str(math.ceil(overlap_m))]
    if use_geo:
        # Evening out colours between photos would change temperatures, by almost 2 degrees C at
        # the hottest spots of a synthetic site.
        args += ["--texturing-skip-global-seam-leveling", "--merge-skip-blending"]
        args += ["--geo", "/datasets/project/geo.txt"]
    if gcp:
        args += ["--gcp", "/datasets/project/gcp_list.txt"]
    return args, split


class _PeakMemory:
    """Highest memory of the container, from the kernel's own counters when readable."""

    def __init__(self, name):
        self.name, self.peak, self._stop = name, 0.0, threading.Event()

    def __enter__(self):
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _watch(self):
        while not self._stop.wait(2):
            r = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}",
                                self.name], capture_output=True, text=True)
            text = r.stdout.split("/")[0].strip()
            for unit, scale in (("GiB", 1), ("MiB", 1 / 1024), ("KiB", 1 / 1024**2)):
                if text.endswith(unit):
                    self.peak = max(self.peak, float(text[:-3]) * scale)


def run_docker(project, args, opts, log_path, log):
    name = f"drone-ortho-{os.getpid()}"
    limit = f"{opts.max_memory_gb:g}g"
    cmd = ["docker", "run", "--rm", "--name", name, "--memory", limit, "--memory-swap", limit,
           "--cpus", str(opts.threads), "--cpu-shares", "256", "--network", "none",
           "--user", f"{os.getuid()}:{os.getgid()}",
           "-v", f"{os.path.abspath(project)}:/datasets/project", opts.odm_image,
           "--project-path", "/datasets", "project", *args]
    log("  " + " ".join(cmd))

    def stop(*_):
        subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, stop)
    try:
        with open(log_path, "a") as f, _PeakMemory(name) as mem:
            begin = time.monotonic()
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    except KeyboardInterrupt:
        subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
    return code, round(mem.peak, 2), round(time.monotonic() - begin, 1)


def _used(project):
    """Names of the photos ODM placed, over all parts of a split site."""
    used = set()
    for f in (glob.glob(os.path.join(project, "opensfm", "reconstruction.json"))
              + glob.glob(os.path.join(project, "submodels", "*", "opensfm", "reconstruction.json"))):
        with open(f) as fh:
            for part in json.load(fh):
                used |= set(part.get("shots", {}))
    return used


def convert(src, out, radiometric, tags, crs, opts):
    """ODM's orthophoto to this project's mosaic format, a tile at a time."""
    part = out + ".part.tif"
    with gdal_env(opts.max_memory_gb, opts.threads), rasterio.open(src) as s:
        alpha = s.count if s.count in (2, 4) else None
        # ODM writes the same system in an older notation; keep one notation for all mosaics.
        crs = crs if s.crs.to_epsg() == crs.to_epsg() else s.crs
        prof = dict(driver="GTiff", width=s.width, height=s.height, crs=crs, transform=s.transform,
                    tiled=True, blockxsize=BLOCK, blockysize=BLOCK, compress="DEFLATE",
                    BIGTIFF="IF_SAFER", SPARSE_OK=True)
        prof.update(dict(count=1, dtype="float32", nodata=NODATA) if radiometric else
                    dict(count=4, dtype="uint8", photometric="RGB", alpha="YES"))
        with rasterio.open(part, "w", **prof) as d:
            for r in range(0, s.height, 4 * BLOCK):
                for c in range(0, s.width, 4 * BLOCK):
                    w = Window(c, r, min(4 * BLOCK, s.width - c), min(4 * BLOCK, s.height - r))
                    a = s.read(window=w)
                    ok = a[alpha - 1] > 0 if alpha else (a[0] != s.nodata if s.nodata is not None
                                                         else a.any(0))
                    if radiometric:
                        t = a[0].astype(np.float32) * KELVIN_STEP - 273.15
                        # Blending with empty surroundings leaves impossible values at the edge.
                        ok = ok & (t > -100)
                        d.write(np.where(ok, t, NODATA).astype(np.float32)[None], window=w)
                    else:
                        rgb = a[:3] if a.shape[0] >= 3 else np.repeat(a[:1], 3, 0)
                        if rgb.dtype != np.uint8:
                            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                        d.write(np.concatenate([rgb, (ok * 255).astype(np.uint8)[None]]), window=w)
    finish_cog(part, out, tags, opts.max_memory_gb, opts.threads)
    os.unlink(part)


def run_camera(cam, reader, crs, out, work, opts, gsd, overlap_m, points, log):
    project = os.path.join(work, cam.name, "project")
    os.makedirs(project, exist_ok=True)
    stage(cam, reader, project)
    if points:
        lines = [f"EPSG:{crs.to_epsg()}"]
        names = {os.path.basename(p.name): _stage_name(p) for p in cam.photos}
        with open(opts.gcp, encoding="utf-8-sig") as f:
            raw = [ln.split() for ln in f.read().splitlines()[1:] if ln.strip() and ln[0] != "#"]
        height = {(c[6] if len(c) > 6 else f"{c[0]},{c[1]}"): c[2] for c in raw}
        for k, (x, y, seen) in points.items():
            lines += [f"{x:.4f} {y:.4f} {height[k]} {px} {py} {names[n]} {k}"
                      for n, px, py in seen if n in names]
        with open(os.path.join(project, "gcp_list.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    args, split = options(cam, crs, gsd, opts, overlap_m, reader.radiometric, bool(points))
    ortho = os.path.join(project, "odm_orthophoto", "odm_orthophoto.tif")
    log_path = os.path.join(work, cam.name, "odm.log")
    code, peak, seconds = 0, None, 0.0
    if not os.path.exists(ortho):
        code, peak, seconds = run_docker(project, args, opts, log_path, log)
    if code or not os.path.exists(ortho):
        with open(log_path, errors="replace") as f:
            tail = f.read()[-1500:]
        hint = ("it ran out of memory: lower --split or raise --max-memory-gb"
                if code == 137 or "out of memory" in tail else "see the end of its log")
        raise RuntimeError(f"OpenDroneMap stopped with code {code}; {hint}: {log_path}")
    tags = dict(MODE="accurate", CAMERA=cam.name, SOFTWARE="drone_ortho; OpenDroneMap (AGPL-3.0)")
    if cam.photos[0].kind == "thermal":
        tags["RADIOMETRIC"] = "YES" if reader.radiometric else "NO"
        if reader.radiometric:
            tags["UNITS"] = "degC"
    convert(ortho, out, reader.radiometric, tags, crs, opts)
    used = _used(project)
    stem = lambda n: os.path.splitext(n)[0]
    placed = {stem(u) for u in used}
    left_out = [p.name for p in cam.photos if stem(_stage_name(p)) not in placed]
    with rasterio.open(out) as d:
        size, res = [d.width, d.height], d.res[0]
    return dict(gsd_m=round(res, 4), size_px=size, split_photos_per_part=split,
                parts=len(glob.glob(os.path.join(project, "submodels", "submodel_*"))) or 1,
                odm=dict(image=opts.odm_image, options=args, licence="AGPL-3.0, run as a separate program",
                         peak_memory_gb=peak, seconds=seconds),
                left_out_by_odm=left_out, dome=dome_check(cam, project))
