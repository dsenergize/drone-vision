"""Hugging Face Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images (Apache-2.0) -> independent thermal test set.

Reads only the eight labelled frames out of the 19 GB of archives, with HTTP range requests, and
combines them with the hand-made labels in labels/india_tables.json. Test only: never train on this.

python training/prepare_india.py OUT_DIR        (needs the 'requests' package)
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE = "https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images/resolve/main/"
LABELS = Path(__file__).parent / "labels" / "india_tables.json"
TARGET_SHORT = 24.0


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        import requests
        self.http, self.url, self.pos = requests.Session(), url, 0
        r = self.http.get(url, headers={"Range": "bytes=0-0"})
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.pos

    def seek(self, o, whence=0):
        self.pos = [0, self.pos, self.size][whence] + o
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        r = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        r.raise_for_status()
        b[:len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lab = {k: v for k, v in json.loads(LABELS.read_text()).items() if k != "about"}
    zips, total = {}, 0
    for key, L in lab.items():
        arc, name = key.split("|")
        if arc not in zips:
            zips[arc] = zipfile.ZipFile(io.BufferedReader(RemoteFile(BASE + arc), 1 << 20))
        # colours are a heat palette whose brightness rises with temperature
        im = cv2.imdecode(np.frombuffer(zips[arc].read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        polys, ids, ign = [], [], [[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in L["ignore"]]
        for t, (tl, tr, br, bl, nx, ny) in enumerate(L["tables"]):
            # straight interpolation keeps equal steps along the edges, which matches the frames better
            P = lambda x, y: (1 - y / ny) * ((1 - x / nx) * np.array(tl, float) + x / nx * np.array(tr, float)) \
                + y / ny * ((1 - x / nx) * np.array(bl, float) + x / nx * np.array(br, float))
            for j in range(ny):
                for i in range(nx):
                    polys.append([P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)])
                    ids.append([t, j, i])
            ign += [[P(0, -1.3), P(nx, -1.3), P(nx, 0), P(0, 0)], [P(0, ny), P(nx, ny), P(nx, ny + 1.3), P(0, ny + 1.3)]]
        s = np.median([np.linalg.norm(np.subtract(q[3], q[0])) for q in polys]) if polys else 29.0
        f = TARGET_SHORT / s
        small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        stem = re.sub(r"\W+", "_", arc[:7] + "_" + Path(name).stem)
        np.save(out / f"{stem}.npy", small)
        (out / f"{stem}.json").write_text(json.dumps({
            "polys": (np.array(polys) * f).round(2).tolist(), "ignore": [(np.array(q) * f).round(2).tolist() for q in ign],
            "tables": ids, "source": "india", "site": "india", "flight": name.split("/")[-3]}))
        total += len(polys)
    print("modules labelled", total)


if __name__ == "__main__":
    main(sys.argv[1])
