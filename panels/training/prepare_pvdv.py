"""Cut the 8 hand-labelled thermal test frames out of the PV-DV archive (figshare 32855822, no licence stated; test only).

    python -I training/prepare_pvdv.py PV-DV.zip OUT_DIR
"""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

LABELS = Path(__file__).resolve().parent / "labels" / "pvdv_tables.json"
TARGET_SHORT = 24.0          # modules are about 1.1 m wide: 5 cm per pixel


def main(archive, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z, total = zipfile.ZipFile(archive), 0
    for name, L in json.loads(LABELS.read_text()).items():
        if name == "about":
            continue
        # colours are a heat palette whose brightness rises with temperature
        im = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        polys, ids, ign = [], [], [[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in L["ignore"]]
        for t, (tl, tr, br, bl, nx, ny) in enumerate(L["tables"]):
            unit = np.float32([[0, 0], [nx, 0], [nx, ny], [0, ny]])
            H = cv2.getPerspectiveTransform(unit, np.float32([tl, tr, br, bl]))
            for j in range(ny):
                for i in range(nx):
                    q = np.float32([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]])
                    polys.append(cv2.perspectiveTransform(q[None], H)[0])
                    ids.append([t, j, i])
        polys = np.array(polys, float)
        f = TARGET_SHORT / np.median(np.linalg.norm(polys[:, 1] - polys[:, 0], axis=1))
        stem = Path(name).stem
        np.save(out / f"{stem}.npy", cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR))
        (out / f"{stem}.json").write_text(json.dumps({
            "polys": (polys * f).round(2).tolist(), "ignore": [(np.array(q) * f).round(2).tolist() for q in ign],
            "tables": ids, "source": "pvdv", "site": "pvdv", "flight": "20241029"}))
        total += len(polys)
    print("modules labelled", total)


if __name__ == "__main__":
    main(*sys.argv[1:3])
