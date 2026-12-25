"""Made-up mosaics with known faults. They test the plumbing and the neighbour
check. They say nothing about accuracy on real panels."""
import json

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform as warp_xy

CRS = "EPSG:32643"
E0, N0 = 500000.0, 2500000.0


def site(folder, faults=None, tables=6, rows=2, cols=12, gsd=0.03, angle=8.0, radiometric=True,
         with_rgb=True, seed=0, hot_table=None):
    """faults: {(table, row, col): name}. Returns paths."""
    faults = faults or {}
    rng = np.random.default_rng(seed)
    pw, ph, gap = 1.0, 1.7, 0.03
    a = np.radians(angle)
    ux, uy = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    width, depth = cols * (pw + gap), rows * (ph + gap)
    corners, props = [], []
    for t in range(tables):
        o = ux * ((t % 2) * (width + 2)) + uy * ((t // 2) * (depth + 3))
        for r in range(rows):
            for c in range(cols):
                p = o + ux * c * (pw + gap) + uy * r * (ph + gap)
                corners.append(np.array([p, p + ux * pw, p + ux * pw + uy * ph, p + uy * ph]))
                props.append((t, r, c))
    allp = np.concatenate(corners)
    lo, hi = allp.min(0) - 2, allp.max(0) + 2
    w, h = np.ceil((hi - lo) / gsd).astype(int)
    tr = Affine(gsd, 0, E0 + lo[0], 0, -gsd, N0 + hi[1])
    yy, xx = np.mgrid[0:h, 0:w]
    px, py = lo[0] + (xx + .5) * gsd, hi[1] - (yy + .5) * gsd
    therm = np.full((h, w), 28.0, "f4") + rng.normal(0, .5, (h, w))
    col = np.stack([np.full((h, w), v, "f4") for v in (120, 105, 80)]) + rng.normal(0, 6, (3, h, w))
    for q, (t, r, c) in zip(corners, props):
        u, v = (px - q[0, 0]) * ux[0] + (py - q[0, 1]) * ux[1], (px - q[0, 0]) * uy[0] + (py - q[0, 1]) * uy[1]
        m = (u >= 0) & (u < pw) & (v >= 0) & (v < ph)
        u, v = u / pw, v / ph
        temp = 45 + 0.8 * v + (4.0 if hot_table == t else 0)
        f = faults.get((t, r, c))
        if f == "hot_cell":
            temp = temp + 18 * ((abs(u - .42) < .083) & (abs(v - .55) < .05))
        elif f == "hot_cells_multiple":
            temp = temp + 15 * (((abs(u - .25) < .083) & (abs(v - .25) < .05)) | ((abs(u - .75) < .083) & (abs(v - .75) < .05)))
        elif f == "bypass_diode":
            temp = temp + 5 * (u < 1 / 3)
        elif f == "module_offline":
            temp = temp + 5
        therm[m] = (temp + rng.normal(0, .3, temp.shape))[m]
        rgb = np.array([35, 45, 80.0])
        col[:, m] = rgb[:, None] + rng.normal(0, 4, (3, m.sum()))
        if f == "vegetation":
            g = m & (v < .4)
            col[:, g] = np.array([60, 140, 40.0])[:, None]
        elif f == "white_patch":
            g = m & (abs(u - .5) < .25) & (abs(v - .5) < .2)
            col[:, g] = 230
    kw = dict(driver="GTiff", width=int(w), height=int(h), crs=CRS, transform=tr, tiled=True, compress="deflate")
    th = folder / "thermal.tif"
    if radiometric:
        with rasterio.open(th, "w", count=1, dtype="float32", nodata=-9999, **kw) as d:
            d.write(therm.astype("f4"), 1)
    else:
        with rasterio.open(th, "w", count=1, dtype="uint8", **kw) as d:
            d.write(np.clip((therm - 20) * 5, 1, 255).astype("u1"), 1)
            d.update_tags(RADIOMETRIC="NO")
    out = {"thermal": th}
    if with_rgb:
        out["rgb"] = folder / "rgb.tif"
        with rasterio.open(out["rgb"], "w", count=3, dtype="uint8", nodata=0, **kw) as d:
            d.write(np.clip(col, 1, 255).astype("u1"))
    fts = []
    for q, (t, r, c) in zip(corners, props):
        lon, lat = warp_xy(CRS, "EPSG:4326", q[:, 0] + E0, q[:, 1] + N0)
        ring = [[x, y] for x, y in zip(lon, lat)]
        fts.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                    "properties": {"panel_id": f"T{t}-R{r}-C{c}", "table_id": f"T{t}", "row": r, "col": c,
                                   "confidence": 0.99, "needs_review": False}})
    out["panels"] = folder / "panels.geojson"
    out["panels"].write_text(json.dumps({"type": "FeatureCollection", "features": fts}))
    return out
