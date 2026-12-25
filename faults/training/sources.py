"""Join the training sources into train_all.npz and val_all.npz.

open track:     ism   InfraredSolarModules (MIT)
                tn19  plant TN19 of the Vietnamese UAV dataset (CC BY 4.0)
research track: + pvf10  PVF-10 (free for non-commercial research only)

Held-out files (test.npz, vn_TT, vn_TNDL, vn_BIM2, the sUAS set) are not read here.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from faults.model import to_grey
from faults.neighbours import noise_unit

# PVF-10 class -> InfraredSolarModules class. The two sets name faults differently,
# so this is our reading of their pictures and definitions.
PVF = {"substring open circuit": 4, "short circuit panel": 2, "string short circuit": 2, "Debris cover": 11,
       "shadow": 9, "bottom dirt": 10, "break": 3, "junction box heat": 1, "hot cell": 1, "healthy panel": 0}
PVF_VAL_DATES = {"20230222", "20231116"}      # whole flight days kept for validation


def panels_to_grey(d, idx):
    """°C crops -> training greys, flight by flight, as the tool does mosaic by mosaic."""
    flight = np.array([n.split("/")[0] for n in d["frame_name"]])[d["frame"]]
    out = np.zeros((len(idx), 40, 24), "f4")
    crops = d["crops"]
    for f in np.unique(flight[idx]):
        q = flight[idx] == f
        c = crops[idx[q]].astype("f4")
        u = noise_unit(c[d["y"][idx[q]] == 0]) if (d["y"][idx[q]] == 0).any() else noise_unit(c)
        out[q] = to_grey(c, np.median(c, axis=(1, 2)), u)
    return out


def tn19(work, rng, normals_per_fault=1.5):
    d = dict(np.load(Path(work) / "vn_TN19.npz"))
    res = {}
    for s in ("train", "val"):
        # 'crop' frames hold the only ModuleOpenCircuit patch and overlap several splits: not used
        q = d["split"] == s
        fault = np.nonzero(q & (d["y"] > 0) & (d["y"] != 8))[0]
        normal = np.nonzero(q & (d["y"] == 0))[0]
        k = min(len(normal), int(len(fault) * normals_per_fault))
        idx = np.sort(np.concatenate([fault, rng.choice(normal, k, False)]))
        res[s] = panels_to_grey(d, idx), d["y"][idx].astype("i8")
    return res


def pvf10(path):
    from PIL import Image

    from faults.__main__ import straighten
    z = zipfile.ZipFile(path)
    x, y, val = [], [], []
    for n in z.namelist():
        m = re.match(r"PVF-10/PVF_10_Ori/(?:train|test)/\d\d([^/]+)/.*DJI_(\d{8})\d*_.*\.tif$", n)
        if m:
            a = np.asarray(Image.open(io.BytesIO(z.read(n))))
            x.append(straighten(a))
            y.append(PVF[m[1]])
            val.append(m[2] in PVF_VAL_DATES)
    x, y, val = np.stack(x), np.array(y), np.array(val)
    x = to_grey(x, np.median(x, axis=(1, 2)), noise_unit(x[y == 0]))
    return {"train": (x[~val], y[~val]), "val": (x[val], y[val])}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True)
    a.add_argument("--pvf10", help="PVF-10.zip, research track only")
    a = a.parse_args()
    work = Path(a.work)
    rng = np.random.default_rng(1)
    s = np.load(work / "split.npz")
    parts = {"ism": {k: (s["x"][s["split"] == k].astype("f4"), s["y"][s["split"] == k]) for k in ("train", "val")}}
    parts["tn19"] = tn19(work, rng)
    if a.pvf10:
        parts["pvf10"] = pvf10(a.pvf10)
    for k in ("train", "val"):
        x = np.concatenate([p[k][0] for p in parts.values()]).astype("f2")
        y = np.concatenate([p[k][1] for p in parts.values()])
        src = np.concatenate([[n] * len(p[k][1]) for n, p in parts.items()])
        np.savez(work / f"{k}_all.npz", x=x, y=y, src=src)
        print(k, json.dumps({n: dict(sorted(Counter(y[src == n].tolist()).items())) for n in parts}))


if __name__ == "__main__":
    main()
