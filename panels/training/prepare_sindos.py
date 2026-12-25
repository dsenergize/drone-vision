"""Zenodo 16420123 (CC BY 4.0) -> training tiles with oriented outlines.

The published labels are axis-aligned boxes. The direction of each table comes from the lattice
of box centres and the module size from the box sizes, so the oriented outline follows without
hand work. Boxes cut by the image border are marked as ignored.

python training/prepare_sindos.py EXTRACTED_DIR OUT_DIR
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

TARGET_SHORT = 24.0


def flight(name):
    """Flights are separated by gaps in the capture times (all on 13 February 2023)."""
    t = int(re.search(r"DJI_\d{8}(\d{6})_", name).group(1))
    return "A" if t < 155000 else "B" if t < 163000 else "C"


def orient(box, w, h):
    """box: N x 4 (cx, cy, bw, bh) px. Returns quads N x 4 x 2, cut flags, fit error."""
    c, wh = box[:, :2], box[:, 2:]
    cut = (c[:, 0] - wh[:, 0] / 2 < 2) | (c[:, 1] - wh[:, 1] / 2 < 2) | (c[:, 0] + wh[:, 0] / 2 > w - 2) | (c[:, 1] + wh[:, 1] / 2 > h - 2)
    full = np.nonzero(~cut)[0]
    if len(full) < 4:
        return None
    med = np.median(wh[full], 0)

    def size(th, k):
        C, S = abs(np.cos(th)), abs(np.sin(th))
        # aspect k = short / long is shared by the image: bw + bh = long (1 + k)(C + S)
        return wh[k].sum(-1) / ((1 + asp) * (C + S))

    def cost_angle(th, k, a):
        C, S = abs(np.cos(th)), abs(np.sin(th))
        L = wh[k].sum(1) / ((1 + a) * (C + S))
        return np.median(abs(L * (C + a * S) - wh[k, 0]) + abs(L * (S + a * C) - wh[k, 1]))
    best = None
    tree = cKDTree(c[full])
    _, nb = tree.query(c[full], k=min(5, len(full)))
    v = c[full][nb[:, 1:]] - c[full][:, None]
    dirs = np.arctan2(v[..., 1], v[..., 0]).ravel()
    ln = np.hypot(v[..., 0], v[..., 1]).ravel()
    dirs = dirs[ln < 1.3 * np.median(ln)]
    # direction of the lattice modulo 90 degrees
    hist = [abs(np.exp(4j * (dirs - t)).real.clip(0) ** 8).sum() for t in np.radians(np.arange(0, 90, 0.5))]
    t0 = np.radians(np.argmax(hist) * 0.5)
    for q in (0, np.pi / 2):
        for a in np.arange(0.45, 0.72, 0.01):
            for dt in np.radians(np.arange(-4, 4.1, 0.5)):
                e = cost_angle(t0 + q + dt, full, a)
                if best is None or e < best[0]:
                    best = (e, t0 + q + dt, a)
    err, th, asp = best
    L = np.median(size(th, full))
    # refine the angle with the lattice itself: neighbours along the short side
    s = asp * L
    a = np.array([np.cos(th), np.sin(th)]); b = np.array([-a[1], a[0]])
    p, r = v @ a, v @ b
    along = (abs(p) < 0.3 * L) & (abs(abs(r) - s) < 0.25 * s)
    if along.sum() >= 4:
        th += float(np.median(np.arctan2(-p[along] * np.sign(r[along]), abs(r[along]))))
        a = np.array([np.cos(th), np.sin(th)]); b = np.array([-a[1], a[0]])
        s = min(s, float(np.median(abs(v @ b)[along])))
    # each outline takes its own scale from its own box (perspective), limited to the plausible range
    C, S = abs(np.cos(th)), abs(np.sin(th))
    want = np.array([L * C + s * S, L * S + s * C])
    k = np.clip(wh.sum(1) / want.sum(), 0.85, 1.18)
    q = np.array([(-L, -s), (L, -s), (L, s), (-L, s)]) / 2
    quads = c[:, None] + k[:, None, None] * (q[None, :, :1] * a + q[None, :, 1:] * b)
    bad = (abs(wh / (want * k[:, None]) - 1) > 0.18).any(1)      # partly hidden or mislabelled: not a target
    for i, j in cKDTree(c).query_pairs(0.6 * s):                 # annotated twice
        bad[i if wh[i].sum() < wh[j].sum() else j] = True
    return quads, cut | bad, err / med.mean(), s


def main(src, out):
    out = Path(out)
    stat, seen = {}, set()
    for lab in sorted(Path(src).rglob("labels/*.txt")):
        img = lab.parent.parent / "images" / (lab.stem + ".jpg")
        # about 100 images are published twice, in different splits: keep one copy of each frame
        frame, digest = lab.name.split("_JPG")[0], hashlib.sha256(img.read_bytes()).hexdigest()
        if frame in seen or digest in seen:
            continue
        seen |= {frame, digest}
        im = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        h, w = im.shape
        rows = [list(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        box = np.array(rows) * [w, h, w, h]
        r = orient(box, w, h)
        fl = flight(lab.name)
        st = stat.setdefault(fl, [0, 0, 0])
        if r is None or r[2] > 0.06:
            st[2] += 1
            continue
        quads, cut, err, s = r
        f = TARGET_SHORT / s
        small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        fx, fy = small.shape[1] / w, small.shape[0] / h
        d = out / fl
        d.mkdir(parents=True, exist_ok=True)
        x0, y0 = (box[:, :2] - box[:, 2:] / 2).T
        rect = np.stack([np.column_stack([x0 + a * box[:, 2], y0 + b * box[:, 3]]) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
        k = np.array([fx, fy])
        np.save(d / (lab.stem + ".npy"), small)
        json.dump({"polys": (quads[~cut] * k).round(2).tolist(), "ignore": (rect[cut] * k).round(2).tolist(),
                   "boxes": (box * [fx, fy, fx, fy]).round(2).tolist(), "cut": cut.tolist(),
                   "source": "sindos", "site": "sindos", "flight": fl}, open(d / (lab.stem + ".json"), "w"))
        st[0] += 1
        st[1] += len(box)
    print("flight: [images, panels, images skipped]", stat)


if __name__ == "__main__":
    main(*sys.argv[1:3])
