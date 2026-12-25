"""Matching of found modules to the truth, and the reported figures."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import Polygon


def iou(a, b):
    p, q = Polygon(a), Polygon(b)
    if not p.is_valid or not q.is_valid:
        p, q = p.buffer(0), q.buffer(0)
    i = p.intersection(q).area
    return i / (p.area + q.area - i + 1e-9)


def match(pred, truth, min_iou=0.5, fn=iou):
    """One-to-one matching by IoU. Returns list of (pred index, truth index, IoU)."""
    if len(pred) == 0 or len(truth) == 0:
        return []
    pc, tc = np.array([np.mean(p, 0) for p in pred]), np.array([np.mean(t, 0) for t in truth])
    r = max(np.ptp(np.asarray(t), 0).max() for t in truth)
    near = cKDTree(pc).query_ball_point(tc, r * 0.8)
    w = {(p, t): fn(pred[p], truth[t]) for t, ps in enumerate(near) for p in ps}
    w = {k: v for k, v in w.items() if v >= min_iou}
    if not w:
        return []
    ps, ts = sorted({k[0] for k in w}), sorted({k[1] for k in w})
    pi, ti = {p: i for i, p in enumerate(ps)}, {t: i for i, t in enumerate(ts)}
    # split in connected blocks so that large sites stay cheap
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(ps)
    k = np.array([(pi[p], n + ti[t]) for p, t in w])
    lab = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (n + len(ts),) * 2), False)[1]
    blocks = {}
    for (p, t), v in w.items():
        blocks.setdefault(lab[pi[p]], []).append((p, t, v))
    out = []
    for b in blocks.values():
        P, T = sorted({x[0] for x in b}), sorted({x[1] for x in b})
        C = np.zeros((len(P), len(T)))
        for p, t, v in b:
            C[P.index(p), T.index(t)] = v
        for i, j in zip(*linear_sum_assignment(-C)):
            if C[i, j] > 0:
                out.append((P[i], T[j], C[i, j]))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def cluster_ci(k, n, reps=2000, seed=0):
    """Interval for sum(k)/sum(n) that resamples whole images, because panels in one image are not independent."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    if n.sum() == 0:
        return (float("nan"),) * 3
    i = np.random.default_rng(seed).integers(0, len(k), (reps, len(k)))
    s = k[i].sum(1) / np.maximum(n[i].sum(1), 1)
    return k.sum() / n.sum(), *np.percentile(s, [2.5, 97.5])


def tables_correct(pred_rc, truth_rc, pairs, truth_table, pred_table):
    """For each true table: every module found, one predicted table with nothing extra in it, and
    rows and columns equal up to the counting direction (which is checked by separate tests)."""
    by = {}
    for p, t, _ in pairs:
        by.setdefault(truth_table[t], []).append((p, t))
    size, psize = {}, {}
    for t in truth_table:
        size[t] = size.get(t, 0) + 1
    for p in pred_table:
        psize[p] = psize.get(p, 0) + 1
    good = {}
    for tt, n in size.items():
        m = by.get(tt, [])
        ok = len(m) == n and len({pred_table[p] for p, _ in m}) == 1 and psize[pred_table[m[0][0]]] == n
        if ok:
            a = np.array([pred_rc[p] for p, _ in m]); b = np.array([truth_rc[t] for _, t in m])
            a, b = a - a.min(0), b - b.min(0)
            c = [a, a[:, ::-1]]
            ok = any((np.where(np.array(f) > 0, q.max(0) - q, q) == b).all() for q in c for f in ((0, 0), (0, 1), (1, 0), (1, 1)))
        good[tt] = bool(ok)
    return good
