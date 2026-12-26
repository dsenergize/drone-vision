"""Measure an ONNX model plus the grid step on prepared real images.

python training/evaluate.py --model models/panels.onnx --data sindos=DIR --data pvis=DIR [--json out.json]

Counting rules
* found: a true outline matched one-to-one by a result with IoU >= 0.5
* false: a result matched to nothing, unless it lies on a module that the labels leave out
  (cut by the image border, labelled twice, ...) or is itself cut by the border
* Sindos labels are axis-aligned boxes, so IoU there compares axis-aligned boxes
* table correct: every labelled module of a table found, nothing extra, same rows and columns.
  The real labels of Sindos and PVIS carry no table numbers; the reference follows from which
  labelled outlines touch (reference_tables, separate from the tool's own code).
  Tables cut by the image border have no complete truth, so "whole" counts only the others.
  The Ostrava rows and the India tables were numbered by hand.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402
from data import long_first  # noqa: E402
from panelfinder import detect, grid  # noqa: E402
from panelfinder import preprocess as pp  # noqa: E402


class ArrayRaster:
    """An image in memory behind the same interface as detect.Raster."""
    metres = None

    def __init__(self, img, valid=None):
        self.full = img.astype(np.float32)
        self.ok = np.ones(img.shape[:2], bool) if valid is None else valid
        self.rgb = img.ndim == 3
        self.set_factor(1.0)

    def set_factor(self, f):
        h, w = self.full.shape[:2]
        self.factor = f
        self.width, self.height = max(1, round(w / f)), max(1, round(h / f))
        self.fx, self.fy = w / self.width, h / self.height
        self.img = self.full if f == 1 else cv2.resize(self.full, (self.width, self.height),
                                                       interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)
        self.v = cv2.resize(self.ok.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST) > 0

    def read(self, x, y, w, h):
        out = np.zeros((h, w) + self.img.shape[2:], np.float32)
        v = np.zeros((h, w), bool)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.width, x + w), min(self.height, y + h)
        if x1 > x0 and y1 > y0:
            out[y0 - y:y1 - y, x0 - x:x1 - x] = self.img[y0:y1, x0:x1]
            v[y0 - y:y1 - y, x0 - x:x1 - x] = self.v[y0:y1, x0:x1]
        return out, v

    def stats(self):
        g = pp.to_gray(self.full)
        return pp.global_stats(g, self.ok)


def detections(net, ras):
    n, k = detect.CORE, pp.STRIDE
    st = ras.stats()
    mask = np.zeros(((ras.height // n + 1) * n // k, (ras.width // n + 1) * n // k), np.uint8)
    ds = []
    for y in range(0, ras.height, n):
        for x in range(0, ras.width, n):
            d, m = detect.run_tile(net, ras, st, x, y, n, n)
            ds.append(d)
            mask[y // k:(y + n) // k, x // k:(x + n) // k] = m
    return detect.nms(np.concatenate(ds)), mask


def reference_tables(polys, shape=None, gap=0.17):
    """Table, row and column of the labelled outlines, without any code of the tool itself.

    Two outlines side by side with less than `gap` x the short side between them are neighbours;
    neighbours form a table; rows and columns follow by counting steps from neighbour to neighbour.
    """
    from collections import deque
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    q = np.array([[*c, a, b, t] for c, a, b, t in map(long_first, polys)])
    shp = [Polygon(p) for p in polys]
    nb = [[] for _ in polys]
    for i, j in sorted(cKDTree(q[:, :2]).query_pairs(1.35 * q[:, 2].max())):
        L, S = (q[i, 2:4] + q[j, 2:4]) / 2
        t = q[i, 4]
        if abs(np.sin(t - q[j, 4])) > 0.2 or shp[i].distance(shp[j]) > gap * S:
            continue
        v = q[j, :2] - q[i, :2]
        a, b = v @ [np.cos(t), np.sin(t)], v @ [-np.sin(t), np.cos(t)]
        if abs(a) > 0.7 * L and abs(b) < 0.4 * S:
            step = (int(np.sign(a)), 0)
        elif abs(b) > 0.7 * S and abs(a) < 0.3 * L:
            step = (0, int(np.sign(b)))
        else:
            continue
        turn = 1 if np.cos(t - q[j, 4]) > 0 else -1
        nb[i].append((j, step, turn))
        nb[j].append((i, (-step[0] * turn, -step[1] * turn), turn))
    tab, rc = np.full(len(polys), -1), np.zeros((len(polys), 2), int)
    for r in range(len(polys)):
        if tab[r] >= 0:
            continue
        tab[r], todo = r, deque([(r, 1)])
        while todo:
            i, f = todo.popleft()
            for j, st, turn in nb[i]:
                if tab[j] < 0:
                    tab[j], rc[j] = r, rc[i] + np.array(st) * f
                    todo.append((j, f * turn))
    return tab, rc


def evaluate_image(net, f, auto_scale, raw_only=False):
    m = json.loads(f.read_text())
    img = np.load(f.with_suffix(".npy"), allow_pickle=False)
    va = f.with_name(f.stem + "_valid.npy")
    ras = ArrayRaster(img, np.load(va) if va.exists() else None)
    if auto_scale:
        ras.set_factor(detect.choose_factor(net, ras, log=lambda *_: None))
    d, mask = detections(net, ras)
    k = np.array([ras.fx, ras.fy])
    if raw_only:
        d = d[d[:, 5] >= 0.3]
        u = np.column_stack([np.cos(d[:, 4]), np.sin(d[:, 4])]); v = np.column_stack([-u[:, 1], u[:, 0]])
        a, b = u * d[:, 2:3] / 2, v * d[:, 3:4] / 2
        P = [np.array(q) for q in np.stack([d[:, :2] - a - b, d[:, :2] + a - b, d[:, :2] + a + b, d[:, :2] - a + b], 1)] if len(d) else []
        tab, rc, rev = np.arange(len(P)), np.zeros((len(P), 2), int), np.zeros(len(P), bool)
    else:
        ts, rej = grid.build(d, mask, pp.STRIDE)
        P = [c for t in ts for c in t.corners]
        tab = np.array([i for i, t in enumerate(ts) for _ in t.xy], int)
        rc = np.concatenate([t.ij for t in ts]) if ts else np.zeros((0, 2), int)
        rev = np.array([bool(w) for t in ts for w in t.review], bool)
        for x in rej[rej[:, 5] >= 0.3]:             # the tool reports these as single modules for review
            u = np.array([np.cos(x[4]), np.sin(x[4])]); v = np.array([-u[1], u[0]])
            a, b = u * x[2] / 2, v * x[3] / 2
            P.append(np.array([x[:2] - a - b, x[:2] + a - b, x[:2] + a + b, x[:2] - a + b]))
            tab, rc, rev = np.r_[tab, tab.max(initial=-1) + 1], np.r_[rc, [[0, 0]]], np.r_[rev, True]
    P = [p * k for p in P]
    T = [np.array(q) for q in m["polys"]]
    aabb = m["source"] == "sindos"
    box = lambda q: np.array([[q[:, 0].min(), q[:, 1].min()], [q[:, 0].max(), q[:, 1].min()], [q[:, 0].max(), q[:, 1].max()], [q[:, 0].min(), q[:, 1].max()]])
    if aabb:
        c = np.array(m["boxes"])[~np.array(m["cut"])]
        T0, T = T, [np.array([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]]) for x, y, w, h in c]
        pairs = M.match([box(p) for p in P], T)
        T = T0
    else:
        pairs = M.match(P, T)
    H, W = img.shape[:2]
    hit = {p for p, _, _ in pairs}
    ign = np.zeros((H, W), np.uint8)
    for q in m["ignore"]:
        cv2.fillPoly(ign, [np.round(np.array(q)).astype(np.int32)], 1)
    skip = np.zeros(len(P), bool)
    for i, p in enumerate(P):
        if i in hit:
            continue
        c = np.clip(p.mean(0).astype(int), 0, [W - 1, H - 1])
        skip[i] = bool(ign[c[1], c[0]]) or p[:, 0].min() < 3 or p[:, 1].min() < 3 or p[:, 0].max() > W - 3 or p[:, 1].max() > H - 3
    keep = np.nonzero(~skip)[0]
    r = {"image": f.stem, "site": m["site"], "flight": m.get("flight"), "n": len(T), "found": len(pairs),
         "false": int(len(P) - len(hit) - skip.sum()), "iou": [round(x[2], 3) for x in pairs],
         "review": int(rev[keep].sum()), "false_unflagged": int(sum(not rev[i] for i in keep if i not in hit)), "pred": int(len(keep))}
    r["missed_at"] = [np.round(T[t].mean(0)).tolist() for t in range(len(T)) if t not in {q for _, q, _ in pairs}]
    if len(T) and not raw_only:
        if "tables" in m:                            # numbered by hand
            tt, tr = np.array(m["tables"])[:, 0], np.array(m["tables"])[:, 1:]
        else:
            tt, tr = reference_tables(T, (H, W))
        re = {int(i): n for n, i in enumerate(keep)}
        ok = [t for t in range(len(T)) if tt[t] >= 0]
        rt = {t: n for n, t in enumerate(ok)}
        g = M.tables_correct(rc[keep], tr[ok], [(re[p], rt[t], v) for p, t, v in pairs if p in re and t in rt], tt[ok].tolist(), tab[keep].tolist())
        r["tables"], r["tables_ok"] = len(g), int(sum(g.values()))
        # whole tables: no labelled module near the image border or near a module without a usable label
        from shapely.geometry import Polygon, box as rect
        from shapely.ops import unary_union
        cut = unary_union([rect(0, 0, W, H).boundary] + [Polygon(q).convex_hull for q in m["ignore"] if len(q) >= 3])
        near = {tt[t] for t in ok if Polygon(T[t]).distance(cut) < 0.5 * np.linalg.norm(T[t][1] - T[t][0])}
        whole = [v for k_, v in g.items() if k_ not in near]
        r["whole"], r["whole_ok"] = len(whole), int(sum(whole))
    return r, P, T, rev


def summary(rs):
    k = lambda f: [r.get(f, 0) for r in rs]
    out = {"images": len(rs), "sites": len({(r["site"], r["flight"]) for r in rs}), "modules": sum(k("n")), "found": sum(k("found"))}
    p = lambda v: [round(float(x), 4) for x in v]
    out["found_share"] = p(M.cluster_ci(k("found"), k("n")))
    out["false"] = sum(k("false"))
    out["false_share"] = p(M.cluster_ci(k("false"), k("pred")))
    out["false_not_flagged"] = sum(k("false_unflagged"))
    iou = np.array([x for r in rs for x in r["iou"]])
    out["iou_mean"], out["iou_p5"] = (round(float(iou.mean()), 3), round(float(np.percentile(iou, 5)), 3)) if len(iou) else (None, None)
    out["review_share"] = round(sum(k("review")) / max(1, sum(k("pred"))), 4)
    if any("tables" in r for r in rs):
        out["tables"], out["tables_ok"] = sum(k("tables")), sum(k("tables_ok"))
        out["tables_share"] = p(M.cluster_ci(k("tables_ok"), k("tables")))
        out["whole"], out["whole_ok"], out["whole_share"] = sum(k("whole")), sum(k("whole_ok")), p(M.cluster_ci(k("whole_ok"), k("whole")))
    return out


_net = None


def _work(a):
    global _net
    f, model, auto, raw = a
    if _net is None:
        cv2.setNumThreads(1)
        _net = detect.Net(model, 1)
    return evaluate_image(_net, Path(f), auto, raw)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", action="append", required=True, help="name=folder")
    ap.add_argument("--auto-scale", action="store_true", help="find the scale from the image alone, without the label size")
    ap.add_argument("--raw", action="store_true", help="network only, without the grid step")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()
    from multiprocessing import Pool
    res = {}
    with Pool(a.workers) as pool:
        for d in a.data:
            name, folder = d.split("=", 1)
            fs = sorted(Path(folder).rglob("*.json"))
            if a.limit and len(fs) > a.limit:
                fs = [fs[i] for i in np.linspace(0, len(fs) - 1, a.limit).astype(int)]
            rs = pool.map(_work, [(str(f), a.model, a.auto_scale, a.raw) for f in fs], 1)
            res[name] = {"summary": summary(rs), "images": rs}
            print(name, json.dumps(res[name]["summary"]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
