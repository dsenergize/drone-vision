"""Find faults on solar panels.

  python -m faults --thermal thermal.tif --rgb rgb.tif --panels panels.geojson --out faults.geojson
  python -m faults --crops folder_of_panel_images --out faults.geojson
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    # numpy reads these once, so they are set before it is imported
    _n = "3"
    for _k, _a in enumerate(sys.argv):
        if _a == "--threads" and _k + 1 < len(sys.argv):
            _n = sys.argv[_k + 1]
        elif _a.startswith("--threads="):
            _n = _a.split("=", 1)[1]
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "GDAL_NUM_THREADS"):
        os.environ[_v] = _n
    os.environ.setdefault("GDAL_CACHEMAX", "128")       # MB

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import __version__, neighbours, resolution, rgb
from .decide import decide, severity
from .extract import Mosaic, bilinear_corners, read_panels
from .model import ThermalModel, to_grey

IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def rss_gb():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except OSError:
        return 0.0


def peak_gb():
    try:
        import resource
        k = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return k / 2**30 if sys.platform == "darwin" else k / 2**20
    except ImportError:
        return 0.0


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def write_atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


def job_key(a):
    h = hashlib.sha256(__version__.encode())
    for p in (a.thermal, a.rgb, a.panels):
        if p:
            s = os.stat(p)
            h.update(f"{Path(p).resolve()}|{s.st_size}|{s.st_mtime_ns}|".encode())
        else:
            h.update(b"none|")
    return h.hexdigest()


def extract_all(mosaic, corners, work, tag, a, keep):
    """Read every panel, saving each finished group so that a stopped run can go on."""
    groups = mosaic.plan(corners)
    n = len(corners)
    data, share = None, np.zeros(n, "f4")
    budget = max(a.max_memory_gb - rss_gb() - 0.5, 0.25) * 2**30
    t = time.time()
    for g, idx in enumerate(groups):
        f = work / f"{tag}_{g:06d}.npz"
        if f.exists():
            z = np.load(f)
            d, s = z["d"], z["s"]
        else:
            crops, s = mosaic.crops([corners[i] for i in idx], budget / 3)
            d = keep(crops)
            tmp = f.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, d=d, s=s)
            tmp.replace(f)
        if data is None:
            data = np.zeros((n,) + d.shape[1:], "f4")
        data[idx], share[idx] = d, s
        if rss_gb() > a.max_memory_gb:
            raise SystemExit("Stopped: --max-memory-gb would be exceeded. Finished parts are kept; "
                             "run the same command with a higher limit to go on.")
        if time.time() - t > 10:
            t = time.time()
            say(f"{tag}: {g + 1}/{len(groups)} tiles")
    return data, share


def run_mosaic(a, out):
    panels = read_panels(a.panels)
    if not panels:
        raise SystemExit("panels.geojson holds no panels")
    work = out.with_name(out.name + ".work")
    key = job_key(a)
    if work.exists() and (a.fresh or not (work / "key").exists() or (work / "key").read_text() != key):
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "key").write_text(key)

    n = len(panels)
    tables, rows, cols = [p.table_id for p in panels], [p.row for p in panels], [p.col for p in panels]
    warn, rings = [], [p.ring for p in panels]
    records = [{"panel_id": p.panel_id, "status": "not_checked", "thermal": "no thermal mosaic",
                "rgb": "no rgb mosaic", "delta_t_c": None, "reason": ""} for p in panels]
    features = []

    def add(i, d, source, delta_c, box):
        sev = severity(d.fault_type, delta_c)
        ring = rings[i]
        if box is not None:
            cg = geo[i]
            ring = np.array([bilinear_corners(cg, u, v) for u, v in
                             ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))])
        ring = [[round(float(x), 9), round(float(y), 9)] for x, y in ring]
        features.append({"type": "Feature",
                         "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                         "properties": {"panel_id": panels[i].panel_id, "fault_type": d.fault_type, "source": source,
                                        "confidence": None if d.confidence is None else round(d.confidence, 4),
                                        "delta_t_c": None if delta_c is None else round(delta_c, 1),
                                        "severity": sev, "needs_review": bool(d.needs_review or panels[i].needs_review)}})

    gsd = {}
    if a.thermal:
        m = Mosaic(a.thermal, "thermal")
        gsd["thermal"] = m.gsd_cm
        warn += resolution.warnings("thermal", m.gsd_cm)
        if not m.radiometric:
            warn.append("thermal mosaic is not radiometric: no temperatures, delta_t_c is null")
        coarse = resolution.too_coarse("thermal", m.gsd_cm)
        corners = m.corners(panels)
        geo = geo_corners(m, corners)
        crops, share = extract_all(m, corners, work, "thermal", a, lambda c: c[:, 0])
        ok = share >= 0.95
        crops[ok] = np.where(np.isfinite(crops[ok]), crops[ok], np.nanmedian(crops[ok], axis=(1, 2), keepdims=True))
        xy = np.array([c.mean(0) for c in corners]) * m.gsd_cm / 100
        noise = neighbours.noise_unit(crops[ok])
        unit = 1.0 if m.radiometric else noise
        found, ref, used = neighbours.compare(crops, ok, tables, rows, cols, xy, unit)
        level = np.where(np.isfinite(ref), ref * unit, 0)
        model = ThermalModel(a.model, a.threads, a.gpu)
        idx = np.nonzero(ok)[0]
        probs = np.zeros((n, len(model.classes)), "f4")
        for s in range(0, len(idx), 4096):
            j = idx[s:s + 4096]
            probs[j] = model(to_grey(crops[j], level[j], noise))
        for i in range(n):
            if not ok[i]:
                records[i]["thermal"] = f"only {share[i]:.0%} of the panel is in the mosaic"
                continue
            d = decide(probs[i], model, found[i], used[i], coarse, a.fault_rate)
            dc = float(d.delta) if d.delta is not None and m.radiometric else None
            records[i].update(status=d.status, thermal=d.status, delta_t_c=None if dc is None else round(dc, 1),
                              reason=d.reason)
            if d.status != "normal":
                add(i, d, "thermal", dc, d.box)
    if a.rgb:
        m = Mosaic(a.rgb, "rgb")
        gsd["rgb"] = m.gsd_cm
        warn += resolution.warnings("rgb", m.gsd_cm)
        warn.append("there is no trained RGB model: the RGB step only marks panels that look different from their "
                    "neighbours. Snail trails, cracks, broken glass, soiling, droppings and discolouration are not "
                    "detected by name, and no result does not mean they are absent")
        corners = m.corners(panels)
        geo = geo_corners(m, corners)
        feat, share = extract_all(m, corners, work, "rgb", a, lambda c: rgb.features(np.nan_to_num(c)))
        ok = share >= 0.95
        xy = np.array([c.mean(0) for c in corners]) * m.gsd_cm / 100
        from .decide import Decision
        for i, r in enumerate(rgb.compare(feat, ok, tables, xy)):
            if not ok[i]:
                records[i]["rgb"] = f"only {share[i]:.0%} of the panel is in the mosaic"
                continue
            records[i]["rgb"] = "no visible difference" if r is None else r[0]
            if r is not None:
                add(i, Decision("unsure", r[0], None, needs_review=True), "rgb", None, None)
                if records[i]["status"] in ("not_checked", "normal"):
                    records[i]["status"] = "unsure"
    return features, records, warn, gsd, work


def geo_corners(m, corners):
    """Ordered pixel corners back to WGS84, so boxes inside a panel can be placed."""
    from rasterio.warp import transform as warp_xy
    c = np.concatenate(corners)
    t = ~m.inv
    x, y = t.a * c[:, 0] + t.b * c[:, 1] + t.c, t.d * c[:, 0] + t.e * c[:, 1] + t.f
    lon, lat = warp_xy(m.crs, "EPSG:4326", x, y)
    return np.stack([lon, lat], 1).reshape(-1, 4, 2)


def straighten(img):
    """One panel image -> (H, W) crop. Cuts away a black surround and turns it upright."""
    from .extract import _sample, order_corners
    img = np.asarray(img, "f4")
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    good = np.isfinite(img)
    img = np.where(good, img, 0)
    dark = (img <= 6) & good if img.max() > 20 else np.zeros_like(good)
    border = np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]]).mean()
    h, w = img.shape
    quad = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    use = good
    if border > 0.15 and 0.02 < dark.mean() < 0.7:
        use = ~dark
        y, x = np.nonzero(use)
        # outline of the lit area: the extreme points along the two diagonals
        s, d = x + y, x - y
        quad = np.array([[x[k] + ox, y[k] + oy] for k, ox, oy in
                         ((s.argmin(), 0, 0), (d.argmax(), 1, 0), (s.argmax(), 1, 1), (d.argmin(), 0, 1))], float)
        c = quad.mean(0)
        quad = c + (quad - c) * 0.96
    crop, _ = _sample(img[None], use, order_corners(quad), np.zeros(2))
    crop = crop[0]
    return np.where(np.isfinite(crop), crop, np.nanmedian(crop))


def run_crops(a):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    Image.MAX_IMAGE_PIXELS = 50_000_000
    root = Path(a.crops)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGES and p.is_file())
    if not files:
        raise SystemExit(f"{root}: no images")
    model = ThermalModel(a.model, a.threads, a.gpu)
    features, records = [], []
    for s in range(0, len(files), 1024):
        part, crops, keep = files[s:s + 1024], [], []
        for f in part:
            try:
                with Image.open(f) as im:
                    crops.append(straighten(np.asarray(im if im.mode in ("F", "I;16", "L", "RGB") else im.convert("RGB"))))
                keep.append(f)
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                records.append({"panel_id": str(f.relative_to(root)), "status": "not_checked", "thermal": f"unreadable: {e}",
                                "rgb": "", "delta_t_c": None, "reason": ""})
        if not keep:
            continue
        x = np.stack(crops)
        x = to_grey(x, np.median(x, axis=(1, 2)), neighbours.noise_unit(x))
        for f, p in zip(keep, model(x)):
            d = decide(p, model, None, 0, {}, a.fault_rate, crops_only=True)
            pid = str(f.relative_to(root))
            records.append({"panel_id": pid, "status": d.status, "thermal": d.status, "rgb": "", "delta_t_c": None,
                            "reason": d.reason})
            if d.status != "normal":
                features.append({"type": "Feature", "geometry": None, "properties": {
                    "panel_id": pid, "fault_type": d.fault_type, "source": "thermal", "confidence": round(d.confidence, 4),
                    "delta_t_c": None, "severity": severity(d.fault_type, None), "needs_review": d.needs_review}})
    warn = ["single crops: a panel or string that is evenly hot cannot be told from a normal one without its neighbours",
            "single crops from a new camera or site: on a second source the classifier flagged 89% of normal panels. "
            "Check a sample by hand before using these results"]
    return features, records, warn


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m faults", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--thermal", help="thermal mosaic (GeoTIFF)")
    p.add_argument("--rgb", help="RGB mosaic (GeoTIFF)")
    p.add_argument("--panels", help="panels.geojson")
    p.add_argument("--crops", help="folder of single-panel thermal images, instead of mosaics")
    p.add_argument("--out", required=True, help="faults.geojson to write; a .panels.csv and .summary.json go next to it")
    p.add_argument("--model", default="open-thermal", help="model name in faults/models, or a path to an .onnx file")
    p.add_argument("--fault-rate", type=float, default=0.02, help="expected share of faulty panels, used for confidence")
    p.add_argument("--max-memory-gb", type=float, default=4.0)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--gpu", action="store_true", help="use CUDA if onnxruntime-gpu is installed (at most 3 GB)")
    p.add_argument("--fresh", action="store_true", help="ignore the parts kept from a stopped run")
    a = p.parse_args(argv)
    if bool(a.crops) == bool(a.thermal or a.rgb):
        p.error("give either --crops, or --thermal and/or --rgb with --panels")
    if not a.crops and not a.panels:
        p.error("--panels is needed with a mosaic")
    if not 0 < a.fault_rate < 1 or a.threads < 1 or not a.max_memory_gb >= 0.5:
        p.error("--fault-rate must be between 0 and 1, --threads at least 1, --max-memory-gb at least 0.5")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    work, gsd = None, {}
    if a.crops:
        features, records, warn = run_crops(a)
    else:
        features, records, warn, gsd, work = run_mosaic(a, out)
    for w in warn:
        say(f"warning: {w}")
    write_atomic(out, json.dumps({"type": "FeatureCollection", "features": features}, allow_nan=False))
    table = out.with_name(out.stem + ".panels.csv")
    tmp = table.with_name(table.name + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, ["panel_id", "status", "thermal", "rgb", "delta_t_c", "reason"])
        w.writeheader()
        w.writerows(records)
    tmp.replace(table)
    status = Counter(r["status"] for r in records)
    summary = {
        "panels": len(records), "status": dict(status),
        "faults_by_type": dict(Counter(f["properties"]["fault_type"] for f in features)),
        "needs_review": sum(f["properties"]["needs_review"] for f in features),
        "ground_resolution_cm": {k: round(v, 2) for k, v in gsd.items()},
        "model": a.model if not a.rgb or a.thermal else None, "expected_fault_rate": a.fault_rate,
        "warnings": warn, "never_reported": resolution.NEVER,
        "accuracy_note": "See faults/README.md. Accuracy at a new site is not known until a sample is checked by a person.",
        "seconds": round(time.time() - t, 1), "peak_memory_gb": round(peak_gb(), 2),
    }
    write_atomic(out.with_name(out.stem + ".summary.json"), json.dumps(summary, indent=1))
    if work:
        shutil.rmtree(work)
    say(f"{len(records)} panels: " + ", ".join(f"{v} {k}" for k, v in status.items())
        + f"; {summary['seconds']} s, {summary['peak_memory_gb']} GB peak")


if __name__ == "__main__":
    main()
