"""Tiled reading of the mosaic and ONNX inference with bounded memory."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from . import preprocess as pp

DET_FIELDS = ("x", "y", "long", "short", "angle", "score")
CORE = 512


class Raster:
    """A GeoTIFF seen at the working resolution. Windows are read and resampled on demand."""

    def __init__(self, path, gsd=pp.GSD, factor=None):
        import rasterio
        self.path = str(path)
        self.src = rasterio.open(path)
        s = self.src
        self.rgb = s.count >= 3
        self.metres = self._metres_per_pixel()
        if factor is None:
            if self.metres is None:
                raise ValueError("no scale")
            factor = gsd / self.metres
        self.set_factor(factor)

    def _metres_per_pixel(self):
        s = self.src
        if s.crs is None or s.transform.is_identity:
            return None
        t = s.transform
        size = math.sqrt(abs(t.determinant))
        if s.crs.is_geographic:
            lat = s.xy(s.height // 2, s.width // 2)[1]
            ax, ay = math.hypot(t.a, t.d), math.hypot(t.b, t.e)
            return 111320.0 * math.sqrt(ax * math.cos(math.radians(lat)) * ay)
        return size * s.crs.linear_units_factor[1]

    def set_factor(self, factor):
        """factor: source pixels per working pixel."""
        s = self.src
        self.width, self.height = max(1, round(s.width / factor)), max(1, round(s.height / factor))
        self.fx, self.fy = s.width / self.width, s.height / self.height
        self.factor = factor

    def read(self, x, y, w, h):
        """Working-resolution window (may leave the image). Returns float32 image, valid mask."""
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.width, x + w), min(self.height, y + h)
        img = np.zeros((h, w, 3) if self.rgb else (h, w), np.float32)
        valid = np.zeros((h, w), bool)
        if x1 <= x0 or y1 <= y0:
            return img, valid
        win = Window(x0 * self.fx, y0 * self.fy, (x1 - x0) * self.fx, (y1 - y0) * self.fy)
        shape = (y1 - y0, x1 - x0)
        res = Resampling.average if self.factor > 1.2 else Resampling.cubic if self.factor < 0.8 else Resampling.bilinear
        bands = [1, 2, 3] if self.rgb else [1]
        a = self.src.read(bands, window=win, out_shape=(len(bands),) + shape, resampling=res).astype(np.float32)
        v = self.src.dataset_mask(window=win, out_shape=shape) > 0
        v &= np.isfinite(a).all(0)
        a = np.where(v, a, 0)
        sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
        img[sl] = np.moveaxis(a, 0, -1) if self.rgb else a[0]
        valid[sl] = v
        return img, valid

    def stats(self):
        """Robust global range from a decimated read, using overviews when present."""
        s = self.src
        k = max(1.0, max(s.width, s.height) / 1500)
        shape = (max(1, int(s.height / k)), max(1, int(s.width / k)))
        bands = [1, 2, 3] if self.rgb else [1]
        a = s.read(bands, out_shape=(len(bands),) + shape).astype(np.float32)
        v = (s.dataset_mask(out_shape=shape) > 0) & np.isfinite(a).all(0)
        g = pp.to_gray(np.moveaxis(a, 0, -1)) if self.rgb else a[0]
        return pp.global_stats(g, v)

    def to_crs(self, pts):
        """Working pixels (corner origin) to the raster CRS."""
        t = self.src.transform
        c, r = pts[..., 0] * self.fx, pts[..., 1] * self.fy
        return np.stack([t.a * c + t.b * r + t.c, t.d * c + t.e * r + t.f], -1)


class Net:
    def __init__(self, path, threads=3, device="cpu"):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.enable_cpu_mem_arena = False
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")   # do not burn shared CPU while waiting
        prov = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("--device cuda needs the onnxruntime-gpu package and a CUDA GPU")
            prov.insert(0, ("CUDAExecutionProvider", {"gpu_mem_limit": int(3.0 * 2 ** 30),
                                                      "arena_extend_strategy": "kSameAsRequested"}))
        self.s = ort.InferenceSession(str(path), o, providers=prov)

    def __call__(self, x):
        return self.s.run(None, {"image": x[None]})[0][0]


def decode(out, thr=0.12):
    """Network output to an Nx6 array in tile pixels, plus nothing else. Peaks only; no grid logic."""
    from scipy.ndimage import maximum_filter
    s = pp.STRIDE
    hm = out[0]
    ys, xs = np.nonzero((hm >= thr) & (hm == maximum_filter(hm, 5)))
    if len(ys) == 0:
        return np.zeros((0, 6))
    H, W = hm.shape
    acc, wt = np.zeros((len(ys), 6)), np.zeros(len(ys))
    for dy in (-1, 0, 1):                      # average the regression over the 3x3 peak
        for dx in (-1, 0, 1):
            y, x = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
            w = hm[y, x] + 1e-6
            r = out[2:, y, x].T.astype(np.float64).copy()
            r[:, 0] = (x + 0.5) * s + 16 * r[:, 0]
            r[:, 1] = (y + 0.5) * s + 16 * r[:, 1]
            acc += r * w[:, None]
            wt += w
    r = acc / wt[:, None]
    return np.column_stack([r[:, 0], r[:, 1], 40 * np.exp(r[:, 2]), 20 * np.exp(r[:, 3]),
                            0.5 * np.arctan2(r[:, 5], r[:, 4]), hm[ys, xs]])


def nms(d, frac=0.55):
    """Keep the best of detections whose centres are closer than frac x the short side."""
    from scipy.spatial import cKDTree
    if len(d) < 2:
        return d
    d = d[np.lexsort((d[:, 1], d[:, 0], -d[:, 5]))]
    tree = cKDTree(d[:, :2])
    keep = np.ones(len(d), bool)
    for i, j in sorted(tree.query_pairs(frac * np.percentile(d[:, 3], 95))):
        if keep[i] and keep[j] and np.hypot(*(d[i, :2] - d[j, :2])) < frac * min(d[i, 3], d[j, 3]):
            keep[j] = False
    return d[keep]


def run_tile(net, raster, stats, x0, y0, w, h, thr=0.12):
    """Detections whose centre is inside [x0,x0+w) x [y0,y0+h), and the mask of that core (stride 2, uint8)."""
    m = pp.MARGIN
    W, H = (int(math.ceil((n + 2 * m) / 32)) * 32 for n in (w, h))
    img, valid = raster.read(x0 - m, y0 - m, W, H)
    k = pp.STRIDE
    if not valid[m:m + h, m:m + w].any():
        return np.zeros((0, 6)), np.zeros((h // k, w // k), np.uint8)
    out = net(pp.normalise(img, valid, stats))
    mask = np.where(valid[::k, ::k], out[1], 0)[m // k:(m + h) // k, m // k:(m + w) // k]
    d = decode(out, thr)
    d = d[(d[:, 0] >= m) & (d[:, 0] < m + w) & (d[:, 1] >= m) & (d[:, 1] < m + h)]
    if len(d):
        cy, cx = np.clip(d[:, 1].astype(int), 0, H - 1), np.clip(d[:, 0].astype(int), 0, W - 1)
        d = d[valid[cy, cx]]
    d[:, 0] += x0 - m
    d[:, 1] += y0 - m
    return d, np.round(mask * 255).astype(np.uint8)


def fingerprint(path, model, extra):
    st = os.stat(path)
    h = hashlib.sha256(Path(model).read_bytes())
    h.update(json.dumps([os.path.abspath(path), st.st_size, st.st_mtime_ns, extra]).encode())
    return h.hexdigest()[:16]


def choose_factor(net, raster, module_size=None, log=print):
    """Working scale. Starts from the georeference, or searches when there is none, then
    corrects itself if the modules found are far from the size the network was trained on."""
    target = 21.0
    stats = raster.stats()
    if module_size and raster.metres:
        return min(module_size) / target / raster.metres
    base = [pp.GSD / raster.metres] if raster.metres else [2.0 ** k for k in np.arange(-1.5, 3.6, 0.5)]
    best = (-1, base[0], None)
    for f in base:
        raster.set_factor(f)
        n = CORE
        spots = [(int(raster.width * a) - n // 2, int(raster.height * b) - n // 2) for b in (.5, .25, .75) for a in (.5, .25, .75)]
        if raster.width <= n and raster.height <= n:
            spots = [(0, 0)]
        ds = []
        for x, y in spots:
            d = run_tile(net, raster, stats, max(0, x), max(0, y), n, n, 0.3)[0]
            if len(d) >= 5:
                ds.append(d)
            if len(ds) >= 3:
                break
        if ds:
            d = np.concatenate(ds)
            med = float(np.median(d[:, 3]))
            fit = d[:, 5].mean() * math.exp(-abs(math.log(med / target)))
            area = (d[:, 5] * d[:, 2] * d[:, 3]).sum() / (len(ds) * n * n)
            if fit * min(area, 0.5) > best[0]:
                best = (fit * min(area, 0.5), f, med)
    f, med = best[1], best[2]
    if med and not 0.8 < med / target < 1.3:
        f *= med / target
        log(f"modules measure {med:.0f} px at the default scale; rescaling")
    return f
