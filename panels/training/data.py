"""Training tiles: synthetic scenes and real annotated images, with the same targets."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panelfinder import preprocess as pp  # noqa: E402
from panelfinder.synth import make_scene  # noqa: E402

cv2.setNumThreads(1)


def long_first(q):
    """Order a quadrilateral so its first edge is a long side; return centre, long, short, angle."""
    q = np.asarray(q, np.float64)
    e0 = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    e1 = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2
    if e1 > e0:
        q = np.roll(q, -1, axis=0)
        e0, e1 = e1, e0
    d = (q[1] - q[0]) + (q[2] - q[3])
    return q.mean(0), e0, e1, float(np.arctan2(d[1], d[0]))


def targets(polys, h, w, ignore_polys=()):
    s = pp.STRIDE
    H, W = h // s, w // s
    hm, mask, ign = np.zeros((H, W), np.float32), np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    reg, wr = np.zeros((6, H, W), np.float32), np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    px, py = (xx + 0.5) * s, (yy + 0.5) * s          # full-resolution position of each output cell
    fx = lambda q: np.round((np.asarray(q) / s - 0.5) * 16).astype(np.int32)
    for q in ignore_polys:
        cv2.fillPoly(ign, [fx(q)], 1, cv2.LINE_8, 4)
    for q in polys:
        c, L, B, th = long_first(q)
        if (np.max(q, 0) < 0).any() or np.min(q[:, 0]) > w or np.min(q[:, 1]) > h or B < 4:
            continue
        cv2.fillConvexPoly(mask, fx(q), 1, cv2.LINE_8, 4)
        r = L / 2 + 4
        x0, x1 = int(max(0, (c[0] - r) // s)), int(min(W, (c[0] + r) // s + 1))
        y0, y1 = int(max(0, (c[1] - r) // s)), int(min(H, (c[1] + r) // s + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        sl = (slice(y0, y1), slice(x0, x1))
        dx, dy = c[0] - px[sl], c[1] - py[sl]
        a = abs(dx * np.cos(th) + dy * np.sin(th)) / (L / 2)
        b = abs(-dx * np.sin(th) + dy * np.cos(th)) / (B / 2)
        inside = (a < 1) & (b < 1)
        weight = np.where(inside, np.exp(-2.0 * (a ** 2 + b ** 2)), 0)
        better = weight > wr[sl]
        vals = (dx / 16, dy / 16, np.log(L / 40), np.log(B / 20), np.cos(2 * th), np.sin(2 * th))
        for k, v in enumerate(vals):
            reg[k][sl] = np.where(better, v, reg[k][sl])
        wr[sl] = np.maximum(wr[sl], weight)
        if 0 <= c[0] < w and 0 <= c[1] < h:
            sig = max(B * 0.11, 1.6)
            g = np.exp(-(dx ** 2 + dy ** 2) / (2 * sig ** 2))
            hm[sl] = np.maximum(hm[sl], g)
            ci, cj = int(c[1] // s), int(c[0] // s)
            hm[min(ci, H - 1), min(cj, W - 1)] = 1.0
    ign[mask > 0] = 0
    return dict(hm=hm, mask=mask.astype(np.float32), reg=reg, w=wr, ignore=ign.astype(np.float32))


def restyle_ground(rng, im, polys):
    """Swap the look of the ground around the modules of a one-band image: brighter or darker, with
    speckle from fine gravel to bushes. Public thermal data shows few kinds of ground; sites have many."""
    m = np.zeros(im.shape, np.uint8)
    for q in polys:
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    if m.mean() < 0.03:
        return im
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    on, sd = im[m > 0], None
    mean, sd = float(on.mean()), float(on.std()) + 0.02 * float(np.ptp(im)) + 1e-3
    step = sd * rng.uniform(1.5, 8)
    g = np.zeros(im.shape, np.float32)
    for sig in np.exp(rng.uniform(np.log(0.7), np.log(9), int(rng.integers(1, 4)))):
        n = cv2.GaussianBlur(rng.standard_normal(im.shape).astype(np.float32), (0, 0), sig)
        g += n / (n.std() + 1e-6) * rng.uniform(0.3, 1)
    g *= step * rng.uniform(0.05, 0.9) / (g.std() + 1e-6)
    ground = mean + step * rng.choice([-1, 1]) + g
    if rng.random() < 0.5:                                 # keep some of the real structure
        ground += (im - float(im[m == 0].mean() if (m == 0).any() else mean)) * rng.uniform(0.3, 1)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), rng.uniform(0.5, 1.2))
    return im * a + ground.astype(np.float32) * (1 - a)


def add_glare(rng, im, polys):
    """Sun glare in RGB, or whole overheated modules in thermal: a few neighbours washed out, strongest in the middle."""
    c = np.array([q.mean(0) for q in polys])
    inside = np.nonzero((c > 0).all(1) & (c < np.array(im.shape[1::-1])).all(1))[0]
    if len(inside) == 0:
        return im
    i = rng.choice(inside)
    side = np.linalg.norm(polys[i][1] - polys[i][0]) + np.linalg.norm(polys[i][2] - polys[i][1])
    near = np.argsort(np.linalg.norm(c - c[i], axis=1))[:int(rng.integers(1, 6))]
    a = np.zeros(im.shape[:2], np.float32)
    top = rng.uniform(0.7, 1.0)
    shrink = rng.uniform(0.86, 1.0)                        # frames often stay visible
    for j in near:
        v = top * np.exp(-(np.linalg.norm(c[j] - c[i]) / side) ** 2 * rng.uniform(0.3, 3))
        cv2.fillConvexPoly(a, np.round(((polys[j] - c[j]) * shrink + c[j]) * 16).astype(np.int32), float(v), cv2.LINE_AA, 4)
    a *= 1 + 0.25 * cv2.GaussianBlur(rng.standard_normal(a.shape).astype(np.float32), (0, 0), 2)
    a = np.clip(a, 0, 1).reshape(a.shape + (1,) * (im.ndim - 2))
    return im * (1 - a) + float(im.max()) * a


def augment(rng, img, valid, polys, ignore, size, scale=(0.6, 1.4), perspective=0.0002):
    """Random rotation, scale, flip, slight perspective, contrast, drop-outs. Returns a size x size crop."""
    h, w = img.shape[:2]
    s = np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1])))
    a = rng.choice([0, np.pi / 2, np.pi, -np.pi / 2]) + (rng.uniform(-np.pi / 4, np.pi / 4) if rng.random() < 0.6 else rng.normal(0, .03))
    fl = rng.choice([-1, 1])
    R = np.array([[np.cos(a) * s * fl, -np.sin(a) * s, 0], [np.sin(a) * s * fl, np.cos(a) * s, 0], [0, 0, 1]])
    c = np.array([rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h])
    P = np.eye(3)
    if rng.random() < 0.4:
        P[2, :2] = rng.uniform(-perspective, perspective, 2)
    T0, T1 = np.eye(3), np.eye(3)
    T0[:2, 2], T1[:2, 2] = -c, size / 2
    M = T1 @ P @ R @ T0
    if s < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), 0.4 / s)
    C = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])     # pixel centres are at +0.5
    Mi = np.linalg.inv(C) @ M @ C
    im = cv2.warpPerspective(img, Mi, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    va = cv2.warpPerspective(valid.astype(np.uint8), Mi, (size, size), flags=cv2.INTER_NEAREST) > 0
    tf = lambda q: cv2.perspectiveTransform(np.asarray(q, np.float64)[None], M)[0]
    polys, ignore = [tf(q) for q in polys], [tf(q) for q in ignore]
    im = im.astype(np.float32)
    if im.ndim == 3:
        im = im * rng.uniform(0.8, 1.2, 3).astype(np.float32)
        if rng.random() < 0.35:
            im = pp.to_gray(im)
    if im.ndim == 2 and rng.random() < 0.3:
        im = -im
    if im.ndim == 2 and rng.random() < 0.4:
        im = restyle_ground(rng, im, polys + ignore)
    if len(polys) and rng.random() < 0.25:
        im = add_glare(rng, im, polys)
    if rng.random() < 0.3:                                 # uneven tone curve
        a0, k0 = float(im.min()), float(np.ptp(im)) + 1e-6
        im = a0 + k0 * np.clip((im - a0) / k0, 0, 1) ** rng.uniform(0.5, 2)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.4, 1.3))
    lo, hi = pp.global_stats(pp.to_gray(im), va)
    k = hi - lo
    if rng.random() < 0.5:
        im = im + rng.standard_normal(im.shape).astype(np.float32) * k * rng.uniform(0, 0.05)
    stats = (lo - k * rng.uniform(-0.1, 0.8), hi + k * rng.uniform(-0.1, 0.8))   # a mosaic is wider than a tile
    return pp.normalise(im, va, stats), polys, ignore


class Tiles(torch.utils.data.Dataset):
    """Items on disk: <name>.npy image (float16/uint8) and <name>.json {polys, ignore}."""

    def __init__(self, folders, size=384, length=None, seed=0, scale=(0.6, 1.4), names=None, weights=None):
        self.items, p = [], []
        for i, f in enumerate(folders):
            fs = sorted(Path(f).rglob("*.json"))
            if names and names.get(str(f)) is not None:
                fs = [x for x in fs if x.stem in names[str(f)]]
            self.items += fs
            p += [(weights[i] if weights else 1.0) / max(1, len(fs))] * len(fs)
        self.p = np.array(p) / np.sum(p)
        self.size, self.length, self.seed, self.scale, self.epoch = size, length or len(self.items), seed, scale, 0

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        f = self.items[rng.choice(len(self.items), p=self.p)]
        meta = json.loads(f.read_text())
        img = np.load(f.with_suffix(".npy"), allow_pickle=False).astype(np.float32)
        x, polys, ign = augment(rng, img, np.ones(img.shape[:2], bool), meta["polys"], meta.get("ignore", []), self.size, self.scale)
        t = targets(polys, self.size, self.size, ign)
        t["ignore"] = np.maximum(t["ignore"], 0)
        return torch.from_numpy(x), {k: torch.from_numpy(v) for k, v in t.items()}


def _make(args):
    out, seed, size = args
    f = Path(out) / f"s{seed:07d}"
    if f.with_suffix(".json").exists():
        return
    sc = make_scene(seed, size, size, pp.GSD)
    img = sc.image.astype(np.uint8) if sc.kind == "rgb" else sc.image.astype(np.float16)
    np.save(f.with_suffix(".npy"), img)
    f.with_suffix(".json").write_text(json.dumps({"polys": [np.round(m.poly, 2).tolist() for m in sc.modules if m.present]}))


def make_synthetic(out, n, first_seed=1_000_000, size=448, workers=4):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(_make, [(out, first_seed + i, size) for i in range(n)], 16):
            pass


if __name__ == "__main__":
    make_synthetic(sys.argv[1], int(sys.argv[2]), *(int(a) for a in sys.argv[3:4]))
