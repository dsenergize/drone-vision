"""Panel crops in degrees C from the Vietnamese UAV dataset (CC BY 4.0).

doi 10.5281/zenodo.23942610 (part 1: labels and temperature matrices).
Annotators drew a box around every faulty module of 3,000 thermal frames. All
other modules of those frames count as normal. Their outlines are not given, so
the module grid is grown outward from each labelled box: step one module to the
side, snap to the dark gap around it, stop where there is no such gap.

Labelled modules are placed the same way: from a neighbour, then snapped. The
annotator's own box is used only to find them. Cutting faulty modules from drawn
boxes and normal ones from grown outlines would let a network tell the two apart
by how they are framed, on every plant, held-out ones included.

Whole plants are held out: only plant TN19 is used for training. TT, TNDL and
BIM2 are written to their own files, which training code never opens.

  python -m faults.training.vietnam --zip core.zip --work WORK
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import multiprocessing as mp
import zipfile
from pathlib import Path

import numpy as np

from faults.extract import _sample, order_corners

URL = "https://zenodo.org/api/records/23942610/files/uavpv_R1_core_01.zip/content"
FARMS = {"TN19": "farm_01_thuan_nam_19", "BIM2": "farm_02_bim_2",
         "TNDL": "farm_03_thuan_nam_duc_long", "TT": "farm_04_thien_tan"}
LABEL = {"SingleHotSpot": 1, "MultiHotSpot": 2, "Bypass": 4, "ModuleOpenCircuit": 8}   # index in data.CLASSES
SHIFT = np.array([(x, y) for y in range(-5, 6) for x in range(-5, 6)], float)

_LINE = (np.arange(16) + .5) / 16
# points on the outline of a unit square, and the same a little inside
_OUT = np.array([(t, 0) for t in _LINE] + [(t, 1) for t in _LINE] + [(0, t) for t in _LINE] + [(1, t) for t in _LINE])
_IN = .5 + (_OUT - .5) * np.array([.62, .78])


def _at(q, uv):
    u, v = uv[:, :1], uv[:, 1:]
    return (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])


def _look(t, p):
    x = np.clip(np.round(p[..., 0] - .5).astype(int), 0, t.shape[1] - 1)
    y = np.clip(np.round(p[..., 1] - .5).astype(int), 0, t.shape[0] - 1)
    return t[y, x]


def snap(t, q):
    """Best small shift of quad q and how clearly it is framed by cooler gaps (weakest side, K)."""
    o, i = _at(q, _OUT), _at(q, _IN)
    so = _look(t, o[None] + SHIFT[:, None]).reshape(len(SHIFT), 4, 16)
    si = _look(t, i[None] + SHIFT[:, None]).reshape(len(SHIFT), 4, 16)
    side = np.median(si - so, axis=2)
    k = int((np.clip(side, -1, 2).sum(1) - 0.02 * (SHIFT ** 2).sum(1)).argmax())
    return q + SHIFT[k], np.sort(side[k]), float(np.median(si[k]))


_G = np.stack(np.meshgrid((np.arange(20) + .5) / 20, (np.arange(36) + .5) / 36), -1).reshape(-1, 2)


def is_module(t, q, rough0):
    """True for a well placed module outline. Robust on purpose: hot cells, hot
    substrings and hot modules must pass, bare ground and crooked outlines not."""
    a = _look(t, _at(q, _G)).reshape(36, 20)
    inner = a[3:-3, 2:-2]
    r = inner - np.median(inner, 1, keepdims=True) - np.median(inner, 0, keepdims=True) + np.median(inner)
    rough = 1.4826 * np.median(np.abs(r))
    if rough > max(2.5 * rough0, .45):
        return False, rough
    for m in (np.median(a, 1), np.median(a, 0)):         # a cool line inside = gap between two modules
        k = np.arange(5, len(m) - 5)
        dip = m[k] - np.minimum(np.maximum(m[k - 3], m[k - 4]), np.maximum(m[k + 3], m[k + 4]))
        if dip.min() < -.7:
            return False, rough
    return True, rough


def grow(t, seeds):
    """seeds: list of (quad, label). Returns list of (quad, label, component, row, col, passed).
    passed: the outline meets the test that every normal module had to meet."""
    h, w = t.shape
    done, out, comp = [], [], 0
    todo = [(np.asarray(order_corners(q), float), lab) for q, lab in seeds]
    centres = np.array([q.mean(0) for q, _ in todo])
    used = np.zeros(len(todo), bool)

    def inside(q):
        return (q[:, 0] >= 1).all() and (q[:, 0] <= w - 1).all() and (q[:, 1] >= 1).all() and (q[:, 1] <= h - 1).all()

    for s in range(len(todo)):
        if used[s]:
            continue
        used[s] = True
        q0, lab0 = todo[s]
        lab = lab0
        stack = [(q0, lab, 0, 0, float(np.median(_look(t, _at(q0, _IN)))), False)]
        rough0 = min(is_module(t, q0, 9)[1], .3)
        first, alone = len(out), True
        while stack:
            q, lab, r, c, lev, ok = stack.pop()
            if any(np.abs(q.mean(0) - d).max() < 8 for d in done):
                continue
            done.append(q.mean(0))
            if inside(q):
                out.append((q, lab, comp, r, c, ok))
            a, b = (q[1] - q[0] + q[2] - q[3]) / 2, (q[3] - q[0] + q[2] - q[1]) / 2
            for dr, dc, step in ((0, 1, a * 1.03), (0, -1, -a * 1.03), (1, 0, b * 1.015), (-1, 0, -b * 1.015)):
                p = q + step
                m = p.mean(0)
                if not (0 < m[0] < w and 0 < m[1] < h):
                    continue
                back = (r + dr, c + dc) == (0, 0)
                near = np.nonzero(np.abs(centres - m).max(1) < 0.4 * np.linalg.norm(a))[0]
                if not inside(p):
                    continue
                p, side, inner = snap(t, p)
                # Three clear sides; the fourth may face warm ground.
                ok = bool(side[1] > .3 and side[0] > -6 and abs(inner - lev) < 8 and is_module(t, p, rough0)[0])
                if len(near):
                    j = near[0]
                    if j == s and back and alone and first < len(out) and out[first][3:5] == (0, 0):
                        out[first] = (p, lab0, comp, 0, 0, ok)      # the box we started from, now placed from its neighbour
                        alone = False
                    elif not used[j]:
                        used[j] = True
                        stack.append((p, todo[j][1], r + dr, c + dc, inner, ok))
                elif ok:
                    stack.append((p, 0, r + dr, c + dc, inner, ok))
        if alone and first < len(out) and out[first][3:5] == (0, 0):
            del out[first]                                           # never placed from a neighbour: not comparable
        comp += 1
    return out


def _frame(job):
    path, flight, name, seeds = job
    global _Z
    if _Z is None:
        _Z = zipfile.ZipFile(path)
    t = np.load(io.BytesIO(_Z.read(f"derived/thermal_temperature_celsius/{flight}/{name[:-4]}.npz")))["temp_c"].astype("f4")
    good = [(np.array(q), lab) for q, lab, frac in seeds]
    res, crops = [], []
    edge = np.array([np.mean(q, 0) for q, lab, frac in seeds if frac < .98]).reshape(-1, 2)
    for q, lab, comp, r, c, ok in grow(t, good):
        if lab and len(edge) and np.abs(edge - q.mean(0)).max(1).min() < 8:
            continue
        crop, share = _sample(t[None], np.isfinite(t), q, np.zeros(2))
        if share < .99:
            continue
        crops.append(crop[0].astype("f2"))
        res.append((lab, comp, r, c, *q.mean(0), ok))
    return flight, name, np.array(res, "f4").reshape(-1, 7), np.array(crops, "f2").reshape(-1, 40, 24)


_Z = None


def build(zpath, farm, limit=None, procs=2):
    z = zipfile.ZipFile(zpath)
    base = f"{FARMS[farm]}/annotations/thermal_anomaly_obb"
    split = {}
    for r in csv.DictReader(io.TextIOWrapper(z.open("metadata/splits/frame_label_split.csv"), "utf8")):
        split[(r["flight_id"], r["thermal_file"])] = r["split"]
    jobs = collections.defaultdict(list)
    for r in csv.DictReader(io.TextIOWrapper(z.open(f"{base}/thermal_frame_boxes.csv"), "utf8")):
        q = [(float(r[f"x{j}_px"]), float(r[f"y{j}_px"])) for j in (1, 2, 3, 4)]
        jobs[(r["flight_id"], r["thermal_file"])].append((q, LABEL[r["class_name"]], float(r["frac_area_inside_frame"])))
    keys = sorted(jobs)
    if limit:
        keys = keys[:: max(1, len(keys) // limit)]
    todo = [(str(zpath), *k, jobs[k]) for k in keys]
    boxes = sum(f >= .98 for k in keys for _, _, f in jobs[k])
    with mp.Pool(procs) as pool:
        got = pool.map(_frame, todo, chunksize=8)
    n = [len(g[2]) for g in got]
    info = np.concatenate([g[2] for g in got])
    return dict(crops=np.concatenate([g[3] for g in got]), y=info[:, 0].astype("i2"), comp=info[:, 1].astype("i2"),
                row=info[:, 2].astype("i2"), col=info[:, 3].astype("i2"), xy=info[:, 4:6].astype("f4"), passed=info[:, 6] > 0,
                frame=np.repeat(np.arange(len(got)), n), frame_name=np.array([f"{g[0]}/{g[1]}" for g in got]),
                split=np.repeat(np.array([split.get((g[0], g[1]), "none") for g in got]), n)), boxes


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--zip", required=True)
    a.add_argument("--work", required=True)
    a.add_argument("--farms", nargs="+", default=list(FARMS), choices=list(FARMS))
    a.add_argument("--limit", type=int)
    a.add_argument("--procs", type=int, default=2)
    a = a.parse_args()
    for farm in a.farms:
        d, boxes = build(a.zip, farm, a.limit, a.procs)
        np.savez(Path(a.work) / f"vn_{farm}.npz", **d)
        print(json.dumps(dict(farm=farm, frames=len(d["frame_name"]), panels=len(d["y"]), whole_boxes=boxes,
                              labels={k: int((d["y"] == v).sum()) for k, v in dict(LABEL, normal=0).items()},
                              labelled_outlines_that_pass=round(float(d["passed"][d["y"] > 0].mean()), 4),
                              frame_splits=dict(collections.Counter(d["split"][np.unique(d["frame"], return_index=True)[1]].tolist())))), flush=True)


if __name__ == "__main__":
    main()
