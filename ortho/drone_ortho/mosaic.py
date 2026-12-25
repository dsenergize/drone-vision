"""Draw the adjusted photos into one GeoTIFF, block by block, and turn it into a COG."""
import json
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rasterio
import rasterio.shutil
from rasterio.transform import from_origin
from rasterio.windows import Window

from .geometry import edge_pixels, ground_size, ground_to_pixel
from .limits import write_json

BLOCK = 512
STEP = 2048            # pixels drawn at a time
GRID = 16
NODATA = -9999.0
MAX_ANGLE_TAN = math.tan(math.radians(50))


def gdal_env(memory_gb, threads):
    # GDAL's own cache is part of the memory limit, so keep it small.
    return rasterio.Env(GDAL_CACHEMAX=int(max(64, memory_gb * 1024 * 0.06)),
                        GDAL_NUM_THREADS=str(threads))


class PhotoCache:
    """Decoded photos, the least recently used dropped first, under a byte limit."""

    def __init__(self, load, limit_bytes):
        self.load, self.limit = load, limit_bytes
        self.items, self.bytes = OrderedDict(), 0
        self.lock, self.busy = threading.Lock(), {}

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            gate = self.busy.setdefault(key, threading.Lock())
        with gate:  # two threads never decode the same photo
            with self.lock:
                if key in self.items:
                    return self.items[key]
            img = self.load(key)
            with self.lock:
                self.items[key] = img
                self.bytes += img.nbytes
                self.busy.pop(key, None)
                while self.bytes > self.limit and len(self.items) > 1:
                    _, old = self.items.popitem(last=False)
                    self.bytes -= old.nbytes
            return img


def solve_gains(n, pairs, levels):
    """One brightness factor per photo so that neighbours match; close to 1 on average."""
    if not pairs:
        return np.ones(n)
    A, b = np.eye(n) * 0.5, np.zeros(n)
    for (i, j), (a, c) in zip(pairs, levels):
        d = math.log(max(c, 1) / max(a, 1))
        A[i, i] += 1; A[j, j] += 1; A[i, j] -= 1; A[j, i] -= 1
        b[i] += d; b[j] -= d
    return np.clip(np.exp(np.linalg.solve(A, b)), 0.7, 1.4)


class Mosaic:
    def __init__(self, photos, reader, poses, lens, surface, crs, gsd, gains=None, pick_one=False):
        self.photos, self.reader, self.poses, self.lens = photos, reader, poses, lens
        self.size = (photos[0].width, photos[0].height)
        self.surface = surface
        self.crs, self.gsd, self.gains, self.pick_one = crs, gsd, gains, pick_one
        self.single = reader.radiometric
        edge = edge_pixels(self.size, 8)
        shapes = [surface.locate(p, lens, self.size, edge) for p in poses]
        self.boxes = np.array([[*s.min(0), *s.max(0)] for s in shapes])
        x0, y0 = np.floor(self.boxes[:, :2].min(0) / gsd) * gsd
        x1, y1 = np.ceil(self.boxes[:, 2:].max(0) / gsd) * gsd
        self.width, self.height = int(round((x1 - x0) / gsd)), int(round((y1 - y0) / gsd))
        self.transform = from_origin(x0, y1, gsd, gsd)
        self.origin = (x0, y1)
        fine = float(np.median(ground_size(poses, lens)))
        self.reduce = 1  # decode smaller when the mosaic is much coarser than the photos
        while not self.single and self.reduce < 8 and gsd / fine >= 2 * self.reduce * 0.95:
            self.reduce *= 2
        self.blur = 0.4 * gsd / (fine * self.reduce) if gsd / (fine * self.reduce) > 1.3 else 0

    def _load(self, i):
        img = self.reader.load(self.photos[i], self.reduce)
        if self.gains is not None and not self.single:
            table = np.clip(np.arange(256) * self.gains[i] + 0.5, 0, 255).astype(np.uint8)
            img = cv2.LUT(np.ascontiguousarray(img), table)
        if self.blur:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        return np.ascontiguousarray(img)

    def _weight(self, px):
        """1 at the centre of the photo, 0 at its edge or outside it."""
        w, h = self.size
        u = np.abs(px[..., 0] / (w - 1) * 2 - 1)
        v = np.abs(px[..., 1] / (h - 1) * 2 - 1)
        d = np.sqrt(u * u + v * v * (h / w) ** 2) / math.hypot(1, h / w)
        return np.where((u < 0.995) & (v < 0.995), 1.0 - d, 0.0)

    def block(self, col, row, w, h, cache):
        """Returns (bands, h, w), or None where no photo reaches."""
        x0, y0 = self.origin[0] + (col + 0.5) * self.gsd, self.origin[1] - (row + 0.5) * self.gsd
        x1, y1 = x0 + (w - 1) * self.gsd, y0 - (h - 1) * self.gsd
        b = self.boxes
        near = np.flatnonzero((b[:, 0] <= x1) & (b[:, 2] >= x0) & (b[:, 1] <= y0) & (b[:, 3] >= y1))
        if not len(near):
            return None
        # Coarse look first, so only photos that will really be used are decoded.
        n = 33
        X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        coarse = np.stack([X, Y], -1)
        z = self.surface.at(coarse)
        W = np.stack([self._weight(ground_to_pixel(self.poses[i], self.lens, self.size, coarse, z))
                      for i in near])
        top = W.max(0)
        if top.max() <= 0:
            near = near[:0]
        use = near[((W > 0) & (W >= top - 0.05)).any((1, 2))] if len(near) else near
        if not len(use):
            return None
        # The way from map to photo is smooth, so work it out every 16 pixels and interpolate.
        nx, ny = (w - 2) // GRID + 2, (h - 2) // GRID + 2
        X, Y = np.meshgrid(x0 + np.arange(nx) * GRID * self.gsd, y0 - np.arange(ny) * GRID * self.gsd)
        grid = np.stack([X, Y], -1)
        z = self.surface.at(grid)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) / GRID, np.arange(h, dtype=np.float32) / GRID)
        bands = 1 if self.single else 3
        total = np.zeros((h, w), np.float32)
        acc = np.zeros((h, w, bands), np.float32)
        for i in use:
            px = ground_to_pixel(self.poses[i], self.lens, self.size, grid, z).astype(np.float32)
            px = cv2.remap(px, gx, gy, cv2.INTER_LINEAR)
            weight = self._weight(px).astype(np.float32)
            if not weight.any():
                continue
            img = cache.get(int(i))
            k = np.array([img.shape[1] / self.size[0], img.shape[0] / self.size[1]])
            px = ((px + 0.5) * k - 0.5).astype(np.float32)
            v = cv2.remap(img, px, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            v = v.astype(np.float32).reshape(h, w, bands)
            if self.pick_one:  # every temperature comes from one photo, never a mixture
                better = weight > total
                total[better] = weight[better]
                acc[better] = v[better]
            else:              # a narrow soft seam where two photos are equally close
                weight = weight**48 * 1e6 + (weight > 0) * 1e-30
                total += weight
                acc += v * weight[..., None]
        if not self.pick_one:
            acc /= np.maximum(total, 1e-36)[..., None]
        hit = total > 0
        if self.single:
            return np.where(hit, acc[..., 0], NODATA)[None].astype(np.float32)
        out = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
        out[~hit] = 0
        return np.concatenate([out.transpose(2, 0, 1), (hit * 255).astype(np.uint8)[None]])

    def write(self, out, tags, memory_gb, threads, log=print):
        """Draw strip by strip. Finished strips survive a stop and are not drawn again."""
        part, state = out + ".part.tif", out + ".part.json"
        key = [self.width, self.height, self.gsd, *map(float, self.origin), len(self.photos),
               float(np.abs(self.poses).sum())]
        done = 0
        if os.path.exists(part) and os.path.exists(state):
            with open(state) as f:
                saved = json.load(f)
            done = saved["done"] if saved["key"] == key else 0
        profile = dict(driver="GTiff", width=self.width, height=self.height, crs=self.crs,
                       transform=self.transform, tiled=True, blockxsize=BLOCK, blockysize=BLOCK,
                       compress="DEFLATE", zlevel=1, BIGTIFF="IF_SAFER", SPARSE_OK=True)
        if self.single:
            profile.update(count=1, dtype="float32", nodata=NODATA, predictor=3)
        else:
            profile.update(count=4, dtype="uint8", photometric="RGB", alpha="YES", predictor=2)
        cache = PhotoCache(self._load, memory_gb * 0.3 * 1024**3)
        with gdal_env(memory_gb, threads), ThreadPoolExecutor(threads) as pool:
            if not done:
                with rasterio.open(part, "w", **profile):
                    pass
            for n, row in enumerate(range(0, self.height, STEP)):
                if n < done:
                    continue
                h = min(STEP, self.height - row)
                cols = list(range(0, self.width, STEP))
                if n % 2:
                    cols.reverse()  # back and forth, so photos in memory are used again
                with rasterio.open(part, "r+") as dst:
                    for at in range(0, len(cols), 2 * threads):  # bounded number of results
                        some = cols[at:at + 2 * threads]
                        draw = lambda c: self.block(c, row, min(STEP, self.width - c), h, cache)
                        for c, data in zip(some, pool.map(draw, some)):
                            if data is not None:
                                dst.write(data, window=Window(c, row, data.shape[2], h))
                write_json(state, dict(key=key, done=n + 1))
        finish_cog(part, out, tags, memory_gb, threads)
        for f in (part, state):
            os.unlink(f)


def finish_cog(src, out, tags, memory_gb, threads):
    """Copy to a Cloud Optimized GeoTIFF with overviews. GDAL streams it."""
    tmp = out + ".tmp.tif"
    with gdal_env(memory_gb, threads):
        with rasterio.open(src, "r+") as d:
            d.update_tags(**tags)
            kind = d.dtypes[0]
        rasterio.shutil.copy(src, tmp, driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=str(BLOCK),
                             PREDICTOR="YES", LEVEL="3", BIGTIFF="IF_SAFER", NUM_THREADS=str(threads),
                             OVERVIEW_RESAMPLING="AVERAGE" if kind == "float32" else "BILINEAR")
    os.replace(tmp, out)


def check_cog(path):
    """Problems that would stop the file working as a tiled, georeferenced COG."""
    bad = []
    with rasterio.open(path) as d:
        if d.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") != "COG":
            bad.append("not laid out as a COG")
        if not d.profile.get("tiled"):
            bad.append("not tiled")
        if max(d.shape) > BLOCK and not d.overviews(1):
            bad.append("no overviews")
        if d.crs is None or not d.crs.is_projected or d.crs.linear_units not in ("metre", "meter"):
            bad.append("not in a projected CRS in metres")
        if d.nodata is None and "alpha" not in [c.name for c in d.colorinterp]:
            bad.append("neither nodata nor alpha is set")
        d.read(1, window=Window(0, 0, min(64, d.width), min(64, d.height)))
    return bad
