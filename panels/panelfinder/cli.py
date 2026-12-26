"""python -m panelfinder MOSAIC.tif -o panels.geojson"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # the network has its own thread setting

import numpy as np  # noqa: E402

from . import __version__, detect, grid, numbering  # noqa: E402
from . import preprocess as pp  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "models" / "panels.onnx"
REASONS = {
    "recovered_weak": "added by the grid where the image shows a module only faintly",
    "weak": "the detector was unsure",
    "weak_table": "the detector was unsure about the whole table: perhaps windows, roof lights or faint modules",
    "table_edge": "something like a partial module continues past this end of the table",
    "gap_in_row": "next to an empty place one or two modules wide: an absent module or a gap between two tables",
    "isolated": "one or two modules without a table around them",
    "irregular_table": "the modules do not follow a regular grid",
    "nodata_edge": "partly outside the mapped area",
    "odd_size": "size differs from the rest of the site",
    "unplaced": "found by the detector but does not fit any table",
}


def parse_size(s):
    m = re.fullmatch(r"\s*([\d.]+)\s*[xX*]\s*([\d.]+)\s*", s)
    if not m:
        raise argparse.ArgumentTypeError("use LONGxSHORT in metres, for example 2.28x1.13")
    v = sorted((float(m[1]), float(m[2])), reverse=True)
    if not (0.3 < v[1] <= v[0] < 4):
        raise argparse.ArgumentTypeError("module size must be in metres")
    return tuple(v)


def rss_gb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def peak_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def check_memory(limit):
    try:
        r = rss_gb()
    except OSError:
        return
    if r > limit:
        raise MemoryError(f"using {r:.1f} GB, over --max-memory-gb {limit}; progress is kept, "
                          "run the same command with a higher limit to continue")


def scan(net, ras, stats, work, args, log):
    """Run the network tile by tile. Finished tiles are kept in `work`, so a stopped run continues."""
    n, k = detect.CORE, pp.STRIDE
    W, H = ras.width, ras.height
    mshape = ((H + k - 1) // k + n // k, (W + k - 1) // k + n // k)
    mpath = work / "mask.u8"
    if not mpath.exists():
        np.memmap(mpath, np.uint8, "w+", shape=mshape).flush()
    mask = np.memmap(mpath, np.uint8, "r+", shape=mshape)
    done = work / "tiles"
    done.mkdir(exist_ok=True)
    rows, dets, t0 = range(0, H, n), [], time.time()
    for r, y in enumerate(rows):
        f = done / f"{r:05d}.npy"
        if f.exists():
            dets.append(np.load(f))
            continue
        row = []
        for x in range(0, W, n):
            d, m = detect.run_tile(net, ras, stats, x, y, n, n)
            row.append(d)
            mask[y // k:y // k + n // k, x // k:x // k + n // k] = m
        check_memory(args.max_memory_gb)
        row = np.concatenate(row)
        mask.flush()
        tmp = f.with_name("part.npy")
        np.save(tmp, row)
        os.replace(tmp, f)
        dets.append(row)
        log(f"tiles: row {r + 1}/{len(rows)}, {sum(map(len, dets))} candidates, {time.time() - t0:.0f} s")
    return detect.nms(np.concatenate(dets)), mask


def assemble(tables, rejected, ras, stats=None, previous=None, prefix="T", keep=0.3, max_shift=5.0, world=None):
    """Tables to numbered records. Returns (records, notes)."""
    crs = ras.to_crs
    world = world or (lambda p: crs(np.asarray(p, float)) * [1, -1])
    # detections that fit no table are kept as single modules for review, never dropped silently
    extra = []
    for d in rejected:
        if d[5] < keep:
            continue
        u = np.array([np.cos(d[4]), np.sin(d[4])])
        v = np.array([-u[1], u[0]])
        q = d[:2] + np.array([-u * d[2] - v * d[3], u * d[2] - v * d[3], u * d[2] + v * d[3], -u * d[2] + v * d[3]]) / 2
        extra.append(grid.Table(np.zeros((1, 2), int), d[None, :2], q[None], d[5:6], d[5:6] * 0 + 0.5,
                                np.array([False]), [{"unplaced"}], np.stack([u * d[2], v * d[3]]), 0.0))
    tables = tables + extra
    if not tables:
        return [], {}
    order, rc = numbering.number(tables, world)
    ids, notes = {}, {}
    if previous:
        pxy, info = previous
        cur = [world(t.xy) for t in tables]
        S = float(np.median([np.linalg.norm(np.subtract(*world(t.corners[0][[1, 2]]))) for t in tables]))
        m, (score, shift) = numbering.match_previous(cur, pxy, info, S, max_shift)
        for t, (tid, known) in m.items():
            ids[t] = tid
            rc[t] = numbering.carry_indices(rc[t], {a: (b[0] - 1, b[1] - 1) for a, b in known.items()})
        notes = {"matched_tables": len(m), "tables_in_previous": len({i[0] for i in info}),
                 "agreement": round(max(score, 0), 4), "shift_m": [round(float(v), 3) for v in shift]}
        n0 = max([int(re.sub(r"\D", "", i[0]) or 0) for i in info], default=0)
    else:
        n0 = 0
    for t in order:
        if t not in ids:
            n0 += 1
            ids[t] = f"{prefix}{n0:04d}"
    med = float(np.median(np.concatenate([np.linalg.norm(t.corners[:, 1] - t.corners[:, 2], axis=1) for t in tables])))
    rec = []
    for t in sorted(range(len(tables)), key=lambda t: ids[t]):
        T = tables[t]
        for i in np.lexsort((rc[t][:, 1], rc[t][:, 0])):
            why = set(T.review[i])
            short = np.linalg.norm(T.corners[i][1] - T.corners[i][2])
            if not 0.75 < short / med < 1.33:
                why.add("odd_size")
            if ((T.corners[i] < -2) | (T.corners[i] > [ras.width + 2, ras.height + 2])).any():
                why.add("nodata_edge")
            r, c = (int(v) + 1 for v in rc[t][i])
            conf = 0.5 * min(1.0, float(T.score[i]) * 1.15) + 0.5 * float(T.mask[i]) if not T.recovered[i] else 0.6 * float(T.mask[i])
            rec.append(dict(panel_id=f"{ids[t]}-R{r:02d}-C{c:03d}", table_id=ids[t], row=r, col=c,
                            confidence=round(min(conf, 0.999), 3), needs_review=bool(why),
                            review_reason=",".join(sorted(why)) or None, recovered=bool(T.recovered[i]), corners=T.corners[i]))
    return rec, notes


def flag_nodata(rec, ras):
    """Mark modules that reach into nodata. Reads only small windows."""
    if not rec:
        return
    q = 1024
    by = {}
    for r in rec:
        c = r["corners"].mean(0)
        by.setdefault((int(c[0] // q), int(c[1] // q)), []).append(r)
    k = max(1.0, 4.0)
    from rasterio.windows import Window
    for (a, b), rs in by.items():
        P = np.stack([r["corners"] for r in rs])
        lo, hi = np.floor(P.min((0, 1))).astype(int) - 2, np.ceil(P.max((0, 1))).astype(int) + 2
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [ras.width, ras.height])
        if (hi <= lo).any():
            continue
        shape = tuple(int(np.ceil(v / k)) for v in (hi - lo)[::-1])
        m = ras.src.dataset_mask(window=Window(lo[0] * ras.fx, lo[1] * ras.fy, (hi[0] - lo[0]) * ras.fx, (hi[1] - lo[1]) * ras.fy),
                                 out_shape=shape) > 0
        if m.all():
            continue
        g = np.array([-.42, 0, .42])
        for r in rs:
            c = r["corners"]
            o, u, v = c.mean(0), c[1] - c[0], c[3] - c[0]
            p = ((o + u * g[:, None, None] + v * g[None, :, None]) - lo) / k
            i = np.clip(p.astype(int), 0, np.array(shape)[::-1] - 1)
            if not m[i[..., 1], i[..., 0]].all():
                r["needs_review"] = True
                r["review_reason"] = ",".join(sorted(set((r["review_reason"] or "").split(",")) - {""} | {"nodata_edge"}))


def write_geojson(path, rec, ras):
    from rasterio.warp import transform
    if rec:
        P = ras.to_crs(np.stack([r["corners"] for r in rec]))
        lon, lat = transform(ras.src.crs, "EPSG:4326", P[..., 0].ravel(), P[..., 1].ravel())
        LL = np.round(np.column_stack([lon, lat]), 9).reshape(-1, 4, 2)
        a = LL - LL[:, :1]
        area = (a[:, 1, 0] * a[:, 2, 1] - a[:, 2, 0] * a[:, 1, 1]) + (a[:, 2, 0] * a[:, 3, 1] - a[:, 3, 0] * a[:, 2, 1])
        LL[area < 0] = LL[area < 0][:, ::-1]                 # RFC 7946: outer rings run counter-clockwise
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        f.write('{"type": "FeatureCollection", "features": [\n')
        for i, r in enumerate(rec):
            ring = LL[i].tolist()
            p = {k: v for k, v in r.items() if k != "corners"}
            f.write((",\n" if i else "") + json.dumps({"type": "Feature", "properties": p,
                    "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}}))
        f.write("\n]}\n")
    os.replace(tmp, path)


def run(args, log=print):
    import rasterio
    t0 = time.time()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_CACHEMAX=128 * 2 ** 20, GDAL_NUM_THREADS=1):
        try:
            ras = detect.Raster(args.mosaic)
        except ValueError:
            raise SystemExit("error: the mosaic has no coordinate system, so WGS84 outlines cannot be written. "
                             "Use a georeferenced GeoTIFF, as ortho/ produces.")
        import cv2
        cv2.setNumThreads(args.threads)
        net = detect.Net(args.model, args.threads, args.device)
        fp = detect.fingerprint(args.mosaic, args.model, [args.module_size, __version__])
        work = Path(args.work_dir) if args.work_dir else out.with_name(f".{out.name}.work-{fp}")
        work.mkdir(parents=True, exist_ok=True)
        plan = work / "plan.json"
        if plan.exists() and json.loads(plan.read_text()).get("fp") == fp:
            pl = json.loads(plan.read_text())
            log("resuming an interrupted run")
        else:
            for old in ("mask.u8", "tiles"):
                p = work / old
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            pl = {"fp": fp, "factor": detect.choose_factor(net, ras, args.module_size, log), "stats": ras.stats()}
            plan.write_text(json.dumps(pl))
        ras.set_factor(pl["factor"])
        d, mask = scan(net, ras, pl["stats"], work, args, log)
        t1 = time.time()
        tables, rejected = grid.build(d, mask, pp.STRIDE)
        prev = None
        if args.previous:
            from rasterio.warp import transform
            prev = numbering.load_previous(args.previous, lambda ll: np.column_stack(
                transform("EPSG:4326", ras.src.crs, ll[:, 0], ll[:, 1])) * [1, -1])
        rec, notes = assemble(tables, rejected, ras, previous=prev)
        flag_nodata(rec, ras)
        check_memory(args.max_memory_gb)
        write_geojson(out, rec, ras)
        px = ras.metres * ras.factor
        k = max(1, int(2 / px))
        from rasterio.enums import Resampling  # noqa: F401
        shp = (max(1, ras.height // k), max(1, ras.width // k))
        area = float((ras.src.dataset_mask(out_shape=shp) > 0).mean() * ras.width * ras.height * px * px / 1e4)
        reasons = {}
        for r in rec:
            for w in (r["review_reason"] or "").split(","):
                if w:
                    reasons[w] = reasons.get(w, 0) + 1
        ll = lambda p: [[round(float(v), 7) for v in q] for q in _wgs(ras, np.atleast_2d(p))]
        rep = {
            "mosaic": os.path.basename(args.mosaic), "version": __version__, "model": os.path.basename(args.model),
            "panels": len(rec), "tables": len({r["table_id"] for r in rec}),
            "needs_review": sum(r["needs_review"] for r in rec), "review_reasons": reasons,
            "review_reason_help": {k: REASONS[k] for k in reasons},
            "recovered_by_grid": sum(r["recovered"] for r in rec),
            "empty_places_in_tables": ll(np.array([e.mean(0) for t in tables for e in t.empty])) if any(t.empty for t in tables) else [],
            "discarded_weak_candidates": [[*ll(x[:2])[0], round(float(x[5]), 3)] for x in rejected if x[5] < 0.3],
            "previous": notes or None, "area_ha": round(area, 3), "working_gsd_m": round(px, 4),
            "seconds": {"network": round(t1 - t0, 1), "grid_and_output": round(time.time() - t1, 1)},
            "peak_memory_gb": round(peak_gb(), 2), "threads": args.threads,
        }
        out.with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
        del mask
        ras.src.close()
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
    log(f"{rep['panels']} panels in {rep['tables']} tables, {rep['needs_review']} need review -> {out}")
    return rep


def _wgs(ras, p):
    from rasterio.warp import transform
    c = ras.to_crs(np.asarray(p, float))
    return np.column_stack(transform(ras.src.crs, "EPSG:4326", c[:, 0], c[:, 1]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="panelfinder", description="Find, outline and number every solar module in a GeoTIFF mosaic.")
    ap.add_argument("mosaic", help="thermal.tif or rgb.tif, georeferenced")
    ap.add_argument("-o", "--output", default="panels.geojson")
    ap.add_argument("--previous", help="panels.geojson of an earlier flight: keep its table, row and column numbers")
    ap.add_argument("--module-size", type=parse_size, help="optional hint, metres, for example 2.28x1.13")
    ap.add_argument("--max-memory-gb", type=float, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--work-dir", help="folder for resumable progress (default: hidden, next to the output)")
    ap.add_argument("--keep-work", action="store_true", help="do not delete the progress folder at the end")
    a = ap.parse_args(argv)
    if a.threads < 1 or a.max_memory_gb < 0.5:
        ap.error("--threads must be at least 1 and --max-memory-gb at least 0.5")
    if not os.path.exists(a.mosaic):
        ap.error(f"no such file: {a.mosaic}")
    try:
        run(a)
    except KeyboardInterrupt:
        print("stopped; run the same command again to continue", file=sys.stderr)
        return 130
    except MemoryError as e:
        print("error:", e, file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
