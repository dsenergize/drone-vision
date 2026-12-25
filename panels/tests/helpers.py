"""Simulated detector output and synthetic GeoTIFFs."""
import cv2
import numpy as np

from data import long_first
from panelfinder import preprocess as pp


def oracle(mods, w, h, rng, noise=0.6, miss=0.0, false=0, weak=0.0, angle_noise=0.015):
    """What a detector would return for these modules: N x 6 detections and the stride-2 mask."""
    s = pp.STRIDE
    mask = np.zeros((h // s, w // s), np.uint8)
    d = []
    for m in mods:
        if not m.present:
            continue
        c, L, S, a = long_first(m.poly)
        if not (0 <= c[0] < w and 0 <= c[1] < h):
            continue
        cv2.fillConvexPoly(mask, np.round((m.poly / s - .5) * 16).astype(np.int32), 235, cv2.LINE_AA, 4)
        if rng.random() < miss:
            continue
        sc = rng.uniform(0.15, 0.3) if rng.random() < weak else rng.uniform(0.6, 0.95)
        d.append([*(c + rng.normal(0, noise, 2)), L * np.exp(rng.normal(0, .02)), S * np.exp(rng.normal(0, .02)),
                  a + rng.normal(0, angle_noise) + np.pi * (rng.random() < .5), sc])
    for _ in range(false):
        d.append([rng.uniform(0, w), rng.uniform(0, h), 40, 21, rng.uniform(0, 3), rng.uniform(.13, .4)])
    return np.array(d).reshape(-1, 6), mask


def visible(mods, w, h, margin=0):
    """Truth restricted to whole tables that lie inside the image."""
    bad = {m.table for m in mods if (m.poly < margin).any() or (m.poly[:, 0] > w - margin).any() or (m.poly[:, 1] > h - margin).any()}
    return [m for m in mods if m.table not in bad]


def write_tif(path, scene, epsg=32643, origin=(500000.0, 2500000.0), scale=1.0, nodata=-9999.0, shift=(0, 0)):
    import rasterio
    from rasterio.transform import from_origin
    im, g = scene.image, scene.gsd / scale
    v = scene.valid
    if scale != 1:
        size = (round(im.shape[1] * scale), round(im.shape[0] * scale))
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        v = cv2.resize(v.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    kw = dict(driver="GTiff", width=im.shape[1], height=im.shape[0], crs=f"EPSG:{epsg}", tiled=True, compress="deflate",
              transform=from_origin(origin[0] + shift[0], origin[1] + shift[1], g, g))
    if im.ndim == 2:
        with rasterio.open(path, "w", count=1, dtype="float32", nodata=nodata, **kw) as f:
            f.write(np.where(v, im, nodata).astype(np.float32), 1)
    else:
        with rasterio.open(path, "w", count=4, dtype="uint8", photometric="RGB", **kw) as f:
            f.write(np.moveaxis(np.clip(im, 0, 255).astype(np.uint8), -1, 0), [1, 2, 3])
            f.write((v * 255).astype(np.uint8), 4)
    return path
