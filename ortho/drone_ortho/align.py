"""Measure and remove the offset between the thermal and the RGB mosaic of one site.

RGB is the reference: it has more detail and usually the better position. Thermal and RGB
look different, so edges are compared, not brightness.
"""
import math
import os

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds

from .match import masked_ncc
from .mosaic import BLOCK, finish_cog, gdal_env

MIN_LEAD = 4.0      # standard errors by which the best shift must beat every other one


def _edges(d, window, shape, bounds=None):
    """Edge strength and valid mask of one window, read at the wanted resolution."""
    kw = dict(window=window, boundless=True, out_shape=shape, resampling=Resampling.average)
    if d.count >= 3:
        img = d.read([1, 2, 3], **kw).astype(np.float32).mean(0)
        ok = d.read(4, **kw) > 250 if d.count >= 4 else img > 0
    else:
        img = d.read(1, fill_value=d.nodata or 0, **kw).astype(np.float32)
        ok = img != d.nodata if d.count == 1 else d.read(d.count, **kw) > 250
        if d.dtypes[0].startswith("float"):
            ok = ok & (img > -200)
    if ok.mean() < 0.02:
        return None
    img[~ok] = np.median(img[ok])
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    g = cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
    ok = cv2.erode(ok.astype(np.uint8), np.ones((7, 7))).astype(np.float32)
    if ok.sum() < 200:
        return None
    top = np.percentile(g[ok > 0], 95) + 1e-6
    return np.minimum(g / top, 1.5) * ok, ok


def _window(d, x0, y0, x1, y1):
    return from_bounds(x0, y0, x1, y1, d.transform)


def _part(line, k):
    """Sub-pixel position of the peak near line[k], from a parabola."""
    if not 0 < k < len(line) - 1:
        return 0.0
    a, b, c = line[k - 1], line[k], line[k + 1]
    return float(np.clip(0.5 * (a - c) / min(a - 2 * b + c, -1e-9), -1, 1))


def _peak(score):
    """Best shift with sub-pixel fit, its score, and the best score of a clearly different shift."""
    r = score.shape[0] // 2
    y, x = np.unravel_index(score.argmax(), score.shape)
    best = float(score[y, x])
    yy, xx = np.mgrid[:2 * r + 1, :2 * r + 1]
    s = score.copy()
    s[(yy - y) ** 2 + (xx - x) ** 2 <= 16] = -1
    return x + _part(score[y], x) - r, y + _part(score[:, x], y) - r, best, float(s.max())


def _offset(rgb, th, box, gsd, reach_m, shift=(0.0, 0.0)):
    """Move (dx, dy) in metres to add to thermal positions inside `box`. None if unclear."""
    x0, y0, x1, y1 = box
    shape = (max(8, round((y1 - y0) / gsd)), max(8, round((x1 - x0) / gsd)))
    a = _edges(rgb, _window(rgb, x0, y0, x1, y1), shape)
    b = _edges(th, _window(th, x0 - shift[0], y0 - shift[1], x1 - shift[0], y1 - shift[1]), shape)
    if a is None or b is None:
        return None
    dx, dy, best, second = _peak(masked_ncc(a[0], a[1], b[0], b[1], max(3, round(reach_m / gsd))))
    # b read at +dx fits a, so thermal lies dx too far: move it back.
    return shift[0] - dx * gsd, shift[1] + dy * gsd, best, second


def _rivals(rgb, th, box, gsd, reach_m, block_m=5.0):
    """Overall shift, and how surely it beats every other one.

    On a solar field a shift by one panel still puts panel edges on panel edges, so its score
    is close behind. What counts is whether the best shift wins steadily all over the site:
    the site is cut into blocks, and the mean lead over a rival is divided by its standard
    error. Returns dx, dy, score, best rival score and the smallest such lead.
    """
    x0, y0, x1, y1 = box
    shape = (max(8, round((y1 - y0) / gsd)), max(8, round((x1 - x0) / gsd)))
    a = _edges(rgb, _window(rgb, *box), shape)
    b = _edges(th, _window(th, *box), shape)
    if a is None or b is None:
        return None
    r = max(3, round(reach_m / gsd))
    score = masked_ncc(a[0], a[1], b[0], b[1], r)
    fx, fy, best, _ = _peak(score)
    yy, xx = np.mgrid[:2 * r + 1, :2 * r + 1]
    left, places = score.copy(), []
    near = max(4.0, 0.3 / gsd)
    for _ in range(12):
        y, x = np.unravel_index(left.argmax(), left.shape)
        if left[y, x] < 0.7 * best and places:
            break
        places.append((x - r + _part(score[y], x), y - r + _part(score[:, x], y), float(left[y, x])))
        left[(yy - y) ** 2 + (xx - x) ** 2 <= near**2] = -1

    def moved(dx, dy):
        """Thermal read again at exactly this shift, so no rival suffers from lying between pixels."""
        e = _edges(th, _window(th, x0 + dx * gsd, y0 - dy * gsd, x1 + dx * gsd, y1 - dy * gsd), shape)
        return e if e else (np.zeros(shape, np.float32),) * 2

    def product(q, ok):
        p = a[0] - a[0][ok].mean()
        q = q - q[ok].mean()
        return p * q / (p[ok].std() * q[ok].std() + 1e-9) * ok

    lead, n = math.inf, max(4, round(block_m / gsd))
    top = moved(*places[0][:2])
    for dx, dy, _ in places[1:]:
        rival = moved(dx, dy)
        ok = (a[1] > 0) & (top[1] > 0) & (rival[1] > 0)
        if ok.sum() < 200:
            continue
        d = product(top[0], ok) - product(rival[0], ok)
        rows = [(d[i:i + n, j:j + n].sum() / m, m) for i in range(0, shape[0], n)
                for j in range(0, shape[1], n) if (m := ok[i:i + n, j:j + n].sum()) > 0.3 * n * n]
        if len(rows) < 8:
            lead = 0.0       # too small an area to tell
            continue
        v = np.array([x[0] for x in rows])
        lead = min(lead, float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)) + 1e-9)))
    second = places[1][2] if len(places) > 1 else 0.0
    return -fx * gsd, fy * gsd, best, second, lead


def common_box(rgb, th):
    a, b = rgb.bounds, th.bounds
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 - x0 < 5 or y1 - y0 < 5:
        raise ValueError("the thermal and RGB mosaics do not overlap")
    return x0, y0, x1, y1


def measure(rgb, th, reach_m, local_reach_m=0.6, start=None, side_m=None):
    """Overall offset, then local offsets on a grid. Returns (overall, local rows)."""
    box = common_box(rgb, th)
    x0, y0, x1, y1 = box
    fine = max(rgb.res[0], th.res[0])
    whole = max(fine, max(x1 - x0, y1 - y0) / 1200)
    if start is None:
        found = _rivals(rgb, th, box, max(whole, 0.15), reach_m)
        if found is None:
            raise ValueError("the thermal and RGB mosaics have no usable common area")
        dx, dy, best, second, lead = found
        overall = dict(dx=dx, dy=dy, score=best, runner_up=second, lead=min(lead, 99.0),
                       ambiguous=bool(best < 0.08 or lead < MIN_LEAD))
    else:
        overall = dict(dx=start[0], dy=start[1])
    side = side_m or float(np.clip(max(x1 - x0, y1 - y0) / 6, 12, 60))
    gsd = max(fine, side / 500)
    nx, ny = max(1, int((x1 - x0) / side)), max(1, int((y1 - y0) / side))
    skip = math.ceil(math.sqrt(max(1, nx * ny / 200)))  # at most about 200 windows
    rows = []
    for r in range(0, ny, skip):
        for c in range(0, nx, skip):
            bx = (x0 + c * side, y1 - (r + 1) * side, x0 + (c + 1) * side, y1 - r * side)
            o = _offset(rgb, th, bx, gsd, max(local_reach_m, 4 * max(whole, 0.15) if start is None else 0), (overall["dx"], overall["dy"]))
            if o and o[2] > 0.12 and o[3] < 0.93 * o[2]:
                rows.append(((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, o[0], o[1]))
    return overall, np.array(rows).reshape(-1, 4)


def _fit_affine(rows):
    """Robust similarity: returns a function giving the move at a position, and its matrix."""
    c = rows[:, :2].mean(0)
    keep = np.ones(len(rows), bool)
    for _ in range(4):
        q, d = rows[keep, :2] - c, rows[keep, 2:]
        A = np.zeros((2 * len(q), 4))
        A[0::2] = np.c_[np.ones(len(q)), np.zeros(len(q)), q[:, 0], -q[:, 1]]
        A[1::2] = np.c_[np.zeros(len(q)), np.ones(len(q)), q[:, 1], q[:, 0]]
        tx, ty, a, b = np.linalg.lstsq(A, d.ravel(), rcond=None)[0]
        M = np.array([[1 + a, -b, tx], [b, 1 + a, ty]])
        res = np.linalg.norm(rows[:, 2:] - ((rows[:, :2] - c) @ (M[:, :2] - np.eye(2)).T + M[:, 2]),
                             axis=1)
        keep = res <= max(3 * np.median(res[keep]), 0.02)
    e, f = M[:, 2] + c - M[:, :2] @ c
    return Affine(M[0, 0], M[0, 1], e, M[1, 0], M[1, 1], f)


def align(rgb_path, th_path, memory_gb, threads, reach_m=6.0):
    """Shift (and if needed turn and scale) thermal onto RGB in place. Returns a report."""
    with rasterio.open(rgb_path) as rgb, rasterio.open(th_path) as th, gdal_env(memory_gb, threads):
        if rgb.crs != th.crs:
            raise ValueError("the mosaics are in different coordinate systems")
        overall, rows = measure(rgb, th, reach_m)
        out = dict(method="edges, RGB as reference", windows=len(rows),
                   offset_before_m=round(math.hypot(overall["dx"], overall["dy"]), 3),
                   shift_applied_m=None, remaining_median_m=None, remaining_p95_m=None,
                   score=round(overall["score"], 3),
                   runner_up_score=round(overall["runner_up"], 3),
                   lead_over_runner_up=round(overall["lead"], 1), ambiguous=overall["ambiguous"])
        if overall["ambiguous"]:
            out["note"] = ("Two or more shifts fit about equally well, so thermal was NOT moved. "
                           "Do not carry panels from one mosaic to the other without checking.")
            return out
        if len(rows) >= 8:
            # Every other window fits the move; the rest only check it.
            fit, check = rows[0::2], rows[1::2]
            move = _fit_affine(fit)
        else:
            move, check = Affine.translation(overall["dx"], overall["dy"]), rows
        transform = move * th.transform
        profile, tags, crs = th.profile, th.tags(), th.crs
        w, h, (res, res_y) = th.width, th.height, th.res
        mid = (th.bounds.left + th.bounds.right) / 2, (th.bounds.bottom + th.bounds.top) / 2
        turned = max(abs(move.b), abs(move.a - 1)) * max(w, h) * res > 0.5 * res
        px = [transform * p for p in ((0, 0), (w, 0), (w, h), (0, h))]
    tmp = th_path + ".align.tif"
    try:
        xs, ys = [p[0] for p in px], [p[1] for p in px]
        profile = dict(driver="GTiff", count=profile["count"], dtype=profile["dtype"], crs=crs,
                       nodata=profile.get("nodata"), tiled=True, blockxsize=BLOCK,
                       blockysize=BLOCK, compress="DEFLATE", BIGTIFF="IF_SAFER", SPARSE_OK=True)
        if profile["count"] == 4:
            profile.update(photometric="RGB", alpha="YES")
        with gdal_env(memory_gb, threads), rasterio.open(th_path) as th:
            if turned:
                grid = Affine(res, 0, min(xs), 0, -res_y, max(ys))
                nw, nh = math.ceil((max(xs) - min(xs)) / res), math.ceil((max(ys) - min(ys)) / res_y)
                src = WarpedVRT(th, crs=crs, transform=grid, width=nw, height=nh, src_crs=crs,
                                src_transform=transform, resampling=Resampling.bilinear,
                                warp_mem_limit=64)
            else:  # a pure shift needs no resampling, so every value stays exactly as it was
                grid, nw, nh, src = Affine(res, 0, transform.c, 0, -res_y, transform.f), w, h, th
            with rasterio.open(tmp, "w", width=nw, height=nh, transform=grid, **profile) as dst:
                for r in range(0, nh, 4 * BLOCK):
                    for c in range(0, nw, 4 * BLOCK):
                        win = Window(c, r, min(4 * BLOCK, nw - c), min(4 * BLOCK, nh - r))
                        dst.write(src.read(window=win), window=win)
            if turned:
                src.close()
        finish_cog(tmp, th_path, {k: v for k, v in tags.items() if k != "AREA_OR_POINT"},
                   memory_gb, threads)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    moved = move * mid
    out["shift_applied_m"] = [round(moved[0] - mid[0], 3), round(moved[1] - mid[1], 3)]
    out["turned_or_scaled"] = bool(turned)
    if len(check):
        left = np.array([np.hypot(*(np.array(move * (x, y)) - (x + dx, y + dy)))
                         for x, y, dx, dy in check])
        out.update(check_windows=len(left), remaining_median_m=round(float(np.median(left)), 3),
                   remaining_p95_m=round(float(np.percentile(left, 95)), 3),
                   check_is_independent=len(rows) >= 8)
    return out
