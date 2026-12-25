"""Zenodo 24676653 (CC BY 4.0), rooftop site in Ostrava -> an independent RGB test set.

The oblique drone photos are rectified to the module plane, which is how a mosaic shows them, and
combined with the hand-made row labels in labels/ostrava_rows.json. Test only: never train on this.

python training/prepare_ostrava.py data.zip OUT_DIR
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

TILT = 25.0            # approximate module tilt, degrees
TARGET_SHORT = 24.0
LABELS = Path(__file__).parent / "labels" / "ostrava_rows.json"


def rectify(raw):
    pitch = -np.radians(float(re.search(rb'GimbalPitchDegree="([+-]?[\d.]+)"', raw).group(1)))
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = im.shape[:2]
    f = 24 / 43.267 * np.hypot(w, h)                 # both cameras have a 24 mm equivalent lens
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    a = np.pi / 2 - np.radians(TILT) - pitch
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    M = K @ R @ np.linalg.inv(K)
    c = cv2.perspectiveTransform(np.array([[[0, h * .22], [w, h * .22], [w, h], [0, h]]], float), M)[0]
    lo, hi = c.min(0), c.max(0)
    s = 3900 / (hi - lo).max()
    M = np.array([[s, 0, -lo[0] * s], [0, s, -lo[1] * s], [0, 0, 1]]) @ M
    size = tuple(np.ceil((hi - lo) * s).astype(int).tolist())
    r = cv2.warpPerspective(im, M, size, flags=cv2.INTER_AREA)
    v = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, size, flags=cv2.INTER_NEAREST)
    n = (size[0] // 3, size[1] // 3)
    return cv2.resize(r, n, interpolation=cv2.INTER_AREA), cv2.resize(v, n, interpolation=cv2.INTER_NEAREST)


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(src)
    lab = json.loads(LABELS.read_text())
    names = {}
    for n in z.namelist():
        m = re.search(r"imagery_dji_3([ET])/.*DJI_\d{8}(\d{6}_\d{4})_V\.JPG$", n)
        if m:
            names[m[1] + m[2]] = n
    total = 0
    for key, L in lab.items():
        if key == "about":
            continue
        im, v = rectify(z.read(names[key]))
        polys, ids, ign = [], [], [[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in L["ignore"]]
        for t, (tl, tr, br, bl, n) in enumerate(L["rows"]):
            tl, tr, br, bl = (np.array(p, float) for p in (tl, tr, br, bl))
            p = lambda a, b: tl + (tr - tl) * a if b == 0 else bl + (br - bl) * a
            for i in range(n):
                a, b = i / n, (i + 1) / n
                polys.append([p(a, 0), p(b, 0), p(b, 1), p(a, 1)])
                ids.append([t, 0, i])
            k = 1.3 / n                               # cut modules at both ends of the row
            ign += [[p(-k, 0), p(0, 0), p(0, 1), p(-k, 1)], [p(1, 0), p(1 + k, 0), p(1 + k, 1), p(1, 1)]]
        polys = np.array(polys)
        f = TARGET_SHORT / np.median(np.linalg.norm(polys[:, 1] - polys[:, 0], axis=1))
        small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)[..., ::-1]
        va = cv2.resize(v, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        np.save(out / f"{key}.npy", small)
        np.save(out / f"{key}_valid.npy", va > 0)
        (out / f"{key}.json").write_text(json.dumps({
            "polys": (polys * f).round(2).tolist(), "ignore": [(np.array(q) * f).round(2).tolist() for q in ign],
            "tables": ids, "source": "ostrava", "site": "ostrava", "flight": key[0]}))
        total += len(polys)
    print("modules labelled", total)


if __name__ == "__main__":
    main(*sys.argv[1:3])
