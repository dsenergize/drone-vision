"""Read panels out of a mosaic, a tile at a time, as straightened crops."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.warp import transform as warp_xy
from rasterio.windows import Window

H, W = 40, 24                   # canonical crop, long side of the panel vertical
MIN_VALID = 0.95                # share of a panel that must hold data
TILE = 2048


@dataclass
class Panel:
    panel_id: str
    table_id: str
    row: int | None
    col: int | None
    confidence: float
    needs_review: bool
    ring: np.ndarray             # WGS84 corners, open ring
    props: dict = field(default_factory=dict)


def read_panels(path) -> list[Panel]:
    with open(path) as f:
        gj = json.load(f)
    if gj.get("type") != "FeatureCollection":
        raise SystemExit(f"{path}: not a GeoJSON FeatureCollection")
    out, seen = [], set()
    for k, ft in enumerate(gj["features"]):
        p, g = ft.get("properties") or {}, ft.get("geometry") or {}
        if "panel_id" not in p or "table_id" not in p:
            raise SystemExit(f"{path}: feature {k} lacks panel_id or table_id")
        pid = str(p["panel_id"])
        if pid in seen:
            raise SystemExit(f"{path}: panel_id {pid} appears twice")
        seen.add(pid)
        if g.get("type") == "MultiPolygon" and len(g["coordinates"]) == 1:
            g = {"type": "Polygon", "coordinates": g["coordinates"][0]}
        if g.get("type") != "Polygon":
            raise SystemExit(f"{path}: panel {pid} is not a polygon")
        ring = np.asarray(g["coordinates"][0], float)[:, :2]
        if len(ring) > 1 and np.allclose(ring[0], ring[-1], atol=1e-12):
            ring = ring[:-1]
        if len(ring) < 3 or not np.isfinite(ring).all():
            raise SystemExit(f"{path}: panel {pid} has a broken outline")
        num = lambda v: int(v) if isinstance(v, (int, float)) else None  # noqa: E731
        c = p.get("confidence")
        out.append(Panel(pid, str(p["table_id"]), num(p.get("row")), num(p.get("col")),
                         1.0 if c is None else float(c), bool(p.get("needs_review")), ring))
    return out


def min_rect(pts):
    """Corners of the smallest rectangle around pts (4 points stay as they are)."""
    if len(pts) == 4:
        return pts
    best = None
    d = np.roll(pts, -1, 0) - pts
    for a in np.arctan2(d[:, 1], d[:, 0]):
        r = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        q = pts @ r.T
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            c = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
            best = (area, c @ r)
    return best[1]


# "Down" in a crop is the half of the compass around this direction, so all
# panels of a table get the same orientation. An odd angle keeps the switch-over
# away from the usual horizontal, vertical and diagonal layouts.
_DOWN = np.array([math.cos(math.radians(67.5)), math.sin(math.radians(67.5))])


def order_corners(px):
    """Order pixel corners as top-left, top-right, bottom-right, bottom-left."""
    c = min_rect(np.asarray(px, float))
    if np.cross(np.append(c[1] - c[0], 0), np.append(c[2] - c[1], 0))[2] < 0:
        c = c[::-1]
    a = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
    b = np.linalg.norm(c[2] - c[1]) + np.linalg.norm(c[3] - c[0])
    if a > b:
        c = np.roll(c, -1, 0)
    if (c[3] - c[0] + c[2] - c[1]) @ _DOWN < 0:
        c = np.roll(c, -2, 0)
    return c


def bilinear_corners(c, u, v):
    """Map unit coordinates (u right, v down) into the quadrilateral c."""
    u, v = np.asarray(u)[..., None], np.asarray(v)[..., None]
    return (1 - v) * ((1 - u) * c[0] + u * c[1]) + v * ((1 - u) * c[3] + u * c[2])


def _sample(img, valid, c, off):
    """Average-resample quadrilateral c into H x W. img is (bands, h, w)."""
    long_px = np.linalg.norm(c[3] - c[0])
    short_px = np.linalg.norm(c[1] - c[0])
    sy = int(np.clip(math.ceil(long_px / H), 1, 12))
    sx = int(np.clip(math.ceil(short_px / W), 1, 12))
    v, u = np.meshgrid((np.arange(H * sy) + .5) / (H * sy), (np.arange(W * sx) + .5) / (W * sx), indexing="ij")
    p = bilinear_corners(c, u, v) - off - 0.5
    x, y = p[..., 0], p[..., 1]
    h, w = valid.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0).astype("f4"), (y - y0).astype("f4")
    acc = np.zeros((img.shape[0],) + x.shape, "f4")
    wsum = np.zeros(x.shape, "f4")
    for dy, dx, wt in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        yy, xx = y0 + dy, x0 + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yy, xx = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        wt = wt * (inside & valid[yy, xx])
        acc += img[:, yy, xx] * wt
        wsum += wt
    ok = wsum > 0.25
    val = np.where(ok, acc / np.maximum(wsum, 1e-6), 0)
    b = img.shape[0]
    n = ok.reshape(H, sy, W, sx).sum((1, 3))
    s = val.reshape(b, H, sy, W, sx).sum((2, 4))
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype("f4"), float(ok.mean())


class Mosaic:
    def __init__(self, path, kind):
        self.path, self.kind = str(path), kind
        with rasterio.open(self.path) as d:
            if d.crs is None or not d.crs.is_projected:
                raise SystemExit(f"{path}: needs a projected CRS in metres")
            self.crs, self.inv = d.crs, ~d.transform
            self.size = (d.height, d.width)
            t = d.transform
            unit = d.crs.linear_units_factor[1]
            self.gsd_cm = 100 * unit * math.sqrt(abs(t.a * t.e - t.b * t.d))
            tags = {k.upper(): v for k, v in d.tags().items()}
            self.radiometric = (kind == "thermal" and tags.get("RADIOMETRIC", "").upper() != "NO"
                                and d.dtypes[0].startswith("float"))
            colour = [c.name for c in d.colorinterp]
            self.bands = [1] if kind == "thermal" else [1, 2, 3]
            if kind == "thermal" and not self.radiometric and "red" in colour:
                self.bands = [1, 2, 3]
            if d.count < len(self.bands):
                raise SystemExit(f"{path}: {kind} mosaic has only {d.count} band(s)")

    def corners(self, panels):
        """Ordered pixel corners for every panel."""
        n = [len(p.ring) for p in panels]
        pts = np.concatenate([p.ring for p in panels])
        x, y = warp_xy("EPSG:4326", self.crs, pts[:, 0], pts[:, 1])
        x, y, t = np.asarray(x), np.asarray(y), self.inv
        px = np.stack([t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f], 1)
        return [order_corners(q) for q in np.split(px, np.cumsum(n)[:-1])]

    def plan(self, corners, chunk=400):
        """Group panels that lie close together: list of index arrays."""
        ctr = np.array([c.mean(0) for c in corners])
        cell = (ctr // TILE).astype(int)
        order = np.lexsort((ctr[:, 0], cell[:, 0], cell[:, 1]))
        out, cur = [], [order[0]]
        for k in order[1:]:
            if len(cur) < chunk and tuple(cell[k]) == tuple(cell[cur[0]]):
                cur.append(k)
            else:
                out.append(np.array(cur))
                cur = [k]
        return out + [np.array(cur)]

    def crops(self, corners, max_bytes):
        """Return (N, bands, H, W) float32 and the valid share of each panel."""
        nb = 1 if self.kind == "thermal" else 3
        out = np.full((len(corners), nb, H, W), np.nan, "f4")
        share = np.zeros(len(corners), "f4")
        allc = np.concatenate(corners)
        lo = np.maximum(np.floor(allc.min(0)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(allc.max(0)).astype(int) + 2, self.size[::-1])
        if (hi <= lo).any():
            return out, share
        need = float(np.prod(hi - lo)) * (len(self.bands) * 8 + 4)
        if need > max_bytes:
            if len(corners) == 1:
                raise SystemExit("One panel outline covers more of the mosaic than --max-memory-gb allows; "
                                 "check panels.geojson")
            axis = int(np.argmax(np.ptp(np.array([c.mean(0) for c in corners]), axis=0)))
            o = np.argsort([c.mean(0)[axis] for c in corners])
            for part in np.array_split(o, 2):
                a, s = self.crops([corners[i] for i in part], max_bytes)
                out[part], share[part] = a, s
            return out, share
        with rasterio.open(self.path) as d:
            win = Window(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
            img = d.read(self.bands, window=win).astype("f4")
            valid = d.dataset_mask(window=win) > 0
        valid &= np.isfinite(img).all(0)
        img = np.where(valid, img, 0)
        if self.kind == "thermal" and len(img) == 3:
            img = img.mean(0, keepdims=True)
        for k, c in enumerate(corners):
            out[k], share[k] = _sample(img, valid, c, lo)
        return out, share
