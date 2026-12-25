"""Image normalisation shared by training and inference, so the two cannot drift apart."""
from __future__ import annotations

import cv2
import numpy as np

GSD = 0.05            # working resolution, metres per pixel: a module is about 20-26 px wide
STRIDE = 2            # network output stride
LOCAL_SIGMA = 20.0    # pixels, for the local contrast channel
MARGIN = 64           # pixels of context needed around a tile


def to_gray(img):
    return img if img.ndim == 2 else img @ np.array([0.299, 0.587, 0.114], np.float32)


def global_stats(gray, valid):
    v = gray[valid]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [1, 99])
    return float(lo), float(max(hi - lo, 1e-3) + lo)


def normalise(img, valid, stats):
    """HxW or HxWx3 -> 3xHxW float32: global stretch, local contrast, blue minus red."""
    img = img.astype(np.float32, copy=False)
    lo, hi = stats
    rng = hi - lo
    g = np.where(valid, to_gray(img), 0.0).astype(np.float32)
    w = valid.astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), LOCAL_SIGMA, borderType=cv2.BORDER_REPLICATE)
    n = blur(w) + 1e-3
    c = np.where(valid, (g - lo) / rng, 0.0).astype(np.float32)
    m = blur(c) / n
    sd = np.sqrt(np.maximum(blur(c * c) / n - m * m, 0))
    out = np.zeros((3,) + g.shape, np.float32)
    out[0] = np.clip(c, -0.25, 1.25) * 2 - 1
    out[1] = np.clip((c - m) / (sd + 0.02), -4, 4) / 2
    if img.ndim == 3:
        out[2] = np.clip((img[..., 2] - img[..., 0]) / rng * 2, -2, 2)
    out *= w
    return out
