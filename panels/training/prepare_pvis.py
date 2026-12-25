"""Zenodo 23886365, PVIS-10K (CC BY 4.0), one station archive -> tiles at the working scale.

python training/prepare_pvis.py PVDataset_train_018.zip OUT_DIR [--per-image 2] [--every 1] [--whole]

Each image is resized so that a module's short side is about 24 px. --whole keeps the full image
(for testing); otherwise crops of 640 px centred on modules are written. Everything stays in one
folder per station so splits can never share a station.
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

TARGET_SHORT = 24.0


def to_quad(seg, w, h):
    """Polygon to 4 corners, or None when it is cut by the image border or not four-sided."""
    if len(seg) != 1:
        return None
    p = np.array(seg[0], np.float32).reshape(-1, 2)
    if len(p) < 4 or p[:, 0].min() < 2 or p[:, 1].min() < 2 or p[:, 0].max() > w - 3 or p[:, 1].max() > h - 3:
        return None
    hull = cv2.convexHull(p)[:, 0]
    area = cv2.contourArea(hull)
    if len(hull) > 4:
        per = cv2.arcLength(hull, True)
        for e in (0.01, 0.02, 0.03, 0.05):
            q = cv2.approxPolyDP(hull, e * per, True)[:, 0]
            if len(q) <= 4:
                break
        hull = q
    if len(hull) != 4 or area < 30 or abs(cv2.contourArea(hull) / area - 1) > 0.08:
        return None
    return hull.astype(np.float64)


def sides(q):
    e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    return max(a, b), min(a, b)


def squareness(q):
    """0 for a rectangle seen from straight above; grows with the viewing angle."""
    d = np.roll(q, -1, 0) - q
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return abs((d * np.roll(d, -1, 0)).sum(1)).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip"); ap.add_argument("out")
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--random", type=int, default=0, help="extra crops anywhere in the image, for background")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-skew", type=float, default=0.3, help="skip oblique views; 0 is straight down")
    ap.add_argument("--whole", action="store_true")
    a = ap.parse_args()
    station = re.search(r"(train|test)_(\d+)", a.zip)
    tag = station.group(1) + station.group(2)
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(a.zip)
    names = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
    j = json.load(z.open(next(n for n in z.namelist() if n.endswith("instances.json"))))
    ann = {}
    for x in j["annotations"]:
        ann.setdefault(x["image_id"], []).append(x["segmentation"])
    rng = np.random.default_rng(0)
    n_img = n_mod = 0
    for im in sorted(j["images"], key=lambda x: x["file_name"])[::a.every]:
        segs = ann.get(im["id"], [])
        w, h = im["width"], im["height"]
        quads = [to_quad(s, w, h) for s in segs]
        good = [q for q in quads if q is not None]
        if len(good) < 6:
            continue
        if np.median([squareness(q) for q in good]) > a.max_skew:
            continue                    # a mosaic is seen from above, so steep oblique views are not useful
        s = np.array([sides(q) for q in good])
        short = float(np.median(s[:, 1]))
        if np.median(s[:, 0] / s[:, 1]) > 4.5:
            print("labels join two modules, skipped", im["file_name"]); continue
        f = TARGET_SHORT / short
        raw = z.read(names[Path(im["file_name"]).name])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img.shape[:2] != (h, w):
            print("size differs, skipped", im["file_name"]); continue
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)[..., ::-1]
        k = np.array([img.shape[1] / w, img.shape[0] / h])
        good = [q * k for q in good]
        ign = [np.array(p, float).reshape(-1, 2) * k for q, s_ in zip(quads, segs) if q is None for p in s_ if len(p) >= 6]
        info = {"source": "pvis10k", "site": tag, "image": im["file_name"], "aspect": round(float(np.median(s[:, 0] / s[:, 1])), 3),
                "skew": round(float(np.median([squareness(q) for q in good])), 4), "source_short_px": round(short, 1)}
        H, W = img.shape[:2]
        if a.whole:
            boxes = [(0, 0, W, H)]
        else:
            boxes = []
            for _ in range(a.per_image):
                c = good[rng.integers(len(good))].mean(0) + rng.uniform(-220, 220, 2)
                x0, y0 = (int(np.clip(c[i] - 320, 0, max(0, (W, H)[i] - 640))) for i in (0, 1))
                boxes.append((x0, y0, min(W, x0 + 640), min(H, y0 + 640)))
            for _ in range(a.random):
                x0, y0 = int(rng.uniform(0, max(1, W - 640))), int(rng.uniform(0, max(1, H - 640)))
                boxes.append((x0, y0, min(W, x0 + 640), min(H, y0 + 640)))
        for b, (x0, y0, x1, y1) in enumerate(boxes):
            o = np.array([x0, y0])
            near = lambda q: (q.max(0) > (x0, y0)).all() and (q.min(0) < (x1, y1)).all()
            stem = out / f"{Path(im['file_name']).stem}_{b}"
            np.save(str(stem) + ".npy", img[y0:y1, x0:x1])
            p = [(q - o).round(2).tolist() for q in good if near(q)]
            json.dump({"polys": p, "ignore": [(q - o).round(2).tolist() for q in ign if near(q)], **info}, open(str(stem) + ".json", "w"))
            n_mod += len(p)
        n_img += 1
    print(tag, "images", n_img, "modules in tiles", n_mod)


if __name__ == "__main__":
    main()
