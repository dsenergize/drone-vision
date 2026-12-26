"""Measure known ground points on a finished mosaic, whichever mode made it."""
import math
import os

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from .geometry import ground_size, ground_to_pixel


def _agreeing(hits, within_m=0.15):
    """The largest group of photos that name the same place. One photo alone can be fooled, for
    example by sliding along the edge of a path, so at least two must agree."""
    best = []
    for h in hits:
        near = [k for k in hits if np.hypot(k[0] - h[0], k[1] - h[1]) <= within_m]
        if len(near) > len(best):
            best = near
    return best if len(best) >= 2 and len(best) > len(hits) / 3 else []


def measure_points(mosaic, cam, reader, points, poses, lens, surface, solved,
                   reach_m=2.5, half_m=1.0):
    """Find each point's surroundings, as seen in its photos, in the mosaic.

    Returns one row per point: offset of the mosaic from the surveyed position in metres.
    With `solved` camera poses (quick mode) also `camera_error_m`: where the photos themselves
    put the marked pixel. It does not depend on recognising the spot in the mosaic.
    """
    index = {os.path.basename(p.name): i for i, p in enumerate(cam.photos)}
    rows = []
    with rasterio.open(mosaic) as d:
        gsd = max(d.res[0], float(np.median(ground_size(poses, lens))), half_m / 60)
        n, r = int(half_m / gsd), int(reach_m / gsd)
        for name, (x, y, seen) in points.items():
            hits, direct = [], []
            half = (n + r + 0.5) * gsd
            win = from_bounds(x - half, y - half, x + half, y + half, d.transform)
            bands = 1 if d.count == 1 else [1, 2, 3]
            area = d.read(bands, window=win, boundless=True, fill_value=0,
                          resampling=Resampling.average, out_shape=((2 * (n + r) + 1,) * 2 if d.count == 1
                                     else (3, 2 * (n + r) + 1, 2 * (n + r) + 1))).astype(np.float32)
            area = area if area.ndim == 2 else area.mean(0)
            for photo, px, py in seen:
                if photo not in index:
                    continue
                i = index[photo]
                img = reader.load(cam.photos[i]).astype(np.float32)
                img = img if img.ndim == 2 else img.mean(2)
                here = surface.locate(poses[i], lens, cam.size, np.array([px, py], float))
                direct.append(here - (x, y))
                g = np.arange(-n, n + 1) * gsd
                X, Y = np.meshgrid(g, -g)
                shrink = gsd / float(ground_size(poses[i], lens))
                if shrink > 1.3:
                    img = cv2.GaussianBlur(img, (0, 0), 0.4 * shrink)
                found = None
                # Gimbal angles and heights are only roughly right, so other turns and sizes are tried.
                for turn, zoom in ([(0, 1)] if solved else
                                   [(t, z) for t in range(-6, 7, 2) for z in (0.95, 1.0, 1.05)]):
                    co, si = zoom * math.cos(math.radians(turn)), zoom * math.sin(math.radians(turn))
                    spot = np.stack([here[0] + co * X - si * Y, here[1] + si * X + co * Y], -1)
                    p = ground_to_pixel(poses[i], lens, cam.size, spot,
                                        float(surface.at(here))).astype(np.float32)
                    patch = cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR)
                    if patch.std() < 1:
                        continue
                    s = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
                    _, best, _, (cx, cy) = cv2.minMaxLoc(s)
                    if best > 0.5 and (found is None or best > found[2]):
                        found = ((cx - r) * gsd, -(cy - r) * gsd, best)
                if found:
                    hits.append(found)
            hits = _agreeing(hits)
            if hits:
                h = np.median(np.array(hits), 0)
                rows.append(dict(point=name, dx_m=round(float(h[0]), 3), dy_m=round(float(h[1]), 3),
                                 error_m=round(float(np.hypot(h[0], h[1])), 3), photos=len(hits)))
            else:
                rows.append(dict(point=name, error_m=None, photos=0))
            if solved and direct:
                rows[-1]["camera_error_m"] = round(float(np.hypot(*np.mean(direct, 0))), 3)
    e = np.array([r["error_m"] for r in rows if r["error_m"] is not None])
    c = np.array([r["camera_error_m"] for r in rows if "camera_error_m" in r])
    return dict(points=rows, camera_rmse_m=round(float(np.sqrt((c**2).mean())), 3) if len(c) else None,
                found=len(e), total=len(points),
                rmse_m=round(float(np.sqrt((e**2).mean())), 3) if len(e) else None,
                median_m=round(float(np.median(e)), 3) if len(e) else None,
                max_m=round(float(e.max()), 3) if len(e) else None)
