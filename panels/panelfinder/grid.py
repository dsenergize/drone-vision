"""Turn raw detections into tables with a regular row and column lattice.

Lengths are compared with the short side S of a module (about 1.05 m), never with metres,
so the step also works on a mosaic without a usable scale.

Axis convention inside this file: lattice axis 0 runs along the long side of the modules,
axis 1 along the short side. Rows and columns are named later, in numbering.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

LINK_GAP = 0.45       # x S: largest gap between neighbours considered (about 0.3 m)
SPLIT_GAP = 0.12      # x S: a joint wider than the others by this much separates two tables
WEAK_TABLE = 0.6      # mean detector score below which a whole table goes to review
FILL, FILL_REVIEW = 0.5, 0.25   # mask evidence for a module the detector missed


@dataclass
class Table:
    ij: np.ndarray          # N x 2 lattice indices
    xy: np.ndarray          # N x 2 fitted centres
    corners: np.ndarray     # N x 4 x 2
    score: np.ndarray       # detector score, 0 for recovered modules
    mask: np.ndarray        # mean mask inside the outline
    recovered: np.ndarray   # bool
    review: list            # N sets of reasons
    axes: np.ndarray        # 2 x 2 lattice steps (px per index)
    residual: float         # median distance between detections and the fit, x S
    empty: list = field(default_factory=list)   # outlines of empty places inside the table


def axis_vectors(d):
    u = np.column_stack([np.cos(d[:, 4]), np.sin(d[:, 4])])
    return u, np.column_stack([-u[:, 1], u[:, 0]])


def local_sizes(d):
    """Median size among nearby similar modules: steadier than each single regression."""
    k = min(12, len(d))
    _, nb = cKDTree(d[:, :2]).query(d[:, :2], k=k)
    nb = nb.reshape(len(d), k)
    ok = (np.hypot(*(d[nb, :2] - d[:, None, :2]).transpose(2, 0, 1)) < 5 * d[:, 3:4]) \
        & (abs(np.sin(d[nb, 4] - d[:, None, 4])) < 0.12)
    f = lambda c: np.nanmedian(np.where(ok, d[nb, c], np.nan), 1)
    return f(2), f(3)


def link(d, L, S):
    """Edges between lattice neighbours: i, j, axis, step sign (in i's frame), cost, gap / S."""
    tree = cKDTree(d[:, :2])
    pairs = tree.query_pairs(float(np.percentile(L, 99) * 1.25), output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 6))
    i, j = pairs[:, 0], pairs[:, 1]
    dth = d[j, 4] - d[i, 4]
    ok = (abs(np.sin(dth)) < 0.12) & (np.minimum(L[i], L[j]) / np.maximum(L[i], L[j]) > 0.85) \
        & (np.minimum(S[i], S[j]) / np.maximum(S[i], S[j]) > 0.85)
    i, j, dth = i[ok], j[ok], dth[ok]
    u, _ = axis_vectors(d)
    uj = u[j] * np.sign(np.cos(dth))[:, None]
    um = u[i] + uj
    um /= np.linalg.norm(um, axis=1, keepdims=True)
    vm = np.column_stack([-um[:, 1], um[:, 0]])
    v = d[j, :2] - d[i, :2]
    a, b = (v * um).sum(1), (v * vm).sum(1)
    l, s = (L[i] + L[j]) / 2, (S[i] + S[j]) / 2
    ga, gb = (abs(a) - l) / s, (abs(b) - s) / s
    e0 = (ga > -0.32) & (ga < LINK_GAP) & (abs(b) < 0.2 * s)
    e1 = (gb > -0.32) & (gb < LINK_GAP) & (abs(a) < 0.35 * s)
    out = []
    for e, g, off, t, ax in ((e0, ga, b, a, 0), (e1, gb, a, b, 1)):
        out.append(np.column_stack([i[e], j[e], np.full(e.sum(), ax), np.sign(t[e]), abs(g[e]) + abs(off[e]) / s[e] + 0.01, g[e]]))
    return np.concatenate(out)


def lattice_indices(d, edges, n):
    """Integer lattice coordinates for every detection, by walking the cheapest links."""
    comp = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0].astype(int), edges[:, 1].astype(int))), (n, n)), False)[1] \
        if len(edges) else np.arange(n)
    ij = np.zeros((n, 2), int)
    if not len(edges):
        return comp, ij
    u, _ = axis_vectors(d)
    ei, ej = edges[:, 0].astype(int), edges[:, 1].astype(int)
    g = coo_matrix((edges[:, 4], (ei, ej)), (n, n)).tocsr()
    t = minimum_spanning_tree(g)
    look = {(a, b): k for k, (a, b) in enumerate(zip(ei, ej))}
    flip = np.ones(n)
    order = np.argsort(comp, kind="stable")
    for root in order[np.r_[True, np.diff(comp[order]) > 0]]:
        seq, pred = breadth_first_order(t, root, directed=False)
        for k in seq[1:]:
            p = pred[k]
            e = look.get((p, k))
            sgn = 1
            if e is None:
                e, sgn = look[(k, p)], -1
            same = np.sign(u[p] @ u[k]) or 1
            # the step sign is stored in the frame of the edge's first point
            first = p if sgn == 1 else k
            flip[k] = flip[p] * same
            step = sgn * edges[e, 3] * flip[first]
            ij[k] = ij[p]
            ij[k, int(edges[e, 2])] += int(step)
    return comp, ij


class Surface:
    """Smooth map from lattice coordinates to pixels: a plane plus locally averaged residuals.

    Long tables also get second-order terms, for the uneven scale of a tilted view or a warped mosaic.
    """

    def __init__(self, ij, xy, w):
        self.ij, self.w = ij.astype(float), np.maximum(w, 0.05)
        self.o = self.ij.mean(0)
        self.missing_axis = [np.ptp(ij[:, k]) == 0 for k in (0, 1)]
        span = np.ptp(ij, 0)
        self.quad = [(a, b) for a, b in ((0, 0), (1, 1), (0, 1)) if len(ij) >= 12
                     and (span[a] >= 5 if a == b else span.max() >= 5 and span.min() >= 1)]
        A = self._design(self.ij)
        ww = self.w.copy()
        for _ in range(4):
            sw = np.sqrt(ww)[:, None]
            self.c = np.linalg.lstsq(A * sw, xy * sw, rcond=None)[0]
            r = np.linalg.norm(xy - A @ self.c, axis=1)
            k = max(1.5 * np.median(r), 0.3)
            ww = self.w * np.minimum(1, k / np.maximum(r, 1e-6))
        self.ww = ww
        self.res = xy - A @ self.c
        self.local = len(ij) >= 12

    def _design(self, q):
        t = q - self.o
        return np.column_stack([np.ones(len(q)), t] + [t[:, a] * t[:, b] for a, b in self.quad])

    def set_axis(self, k, vec):
        self.c[1 + k] = vec

    def __call__(self, q):
        q = np.asarray(q, float).reshape(-1, 2)
        base = self._design(q) @ self.c
        if not self.local:
            return base
        out = np.empty_like(base)
        for s in range(0, len(q), 512):
            d2 = ((q[s:s + 512, None] - self.ij[None]) ** 2).sum(2)
            d2 -= np.minimum(d2.min(1, keepdims=True), 25)      # far from data: nearest residuals
            k = np.exp(-d2 / (2 * 1.8 ** 2)) * self.ww
            out[s:s + 512] = (k @ self.res) / (k.sum(1, keepdims=True) + 0.4)
        return base + out


def sample(mask, pts, stride):
    """Bilinear mask values (0..1) at working-pixel points; 0 outside."""
    H, W = mask.shape
    x, y = pts[..., 0] / stride - 0.5, pts[..., 1] / stride - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    out = np.zeros(x.shape)
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (yi >= 0) & (xi < W) & (yi < H)
            v = np.zeros(x.shape)
            v[ok] = mask[yi[ok], xi[ok]]
            out += v * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
    return out / 255.0


_G = np.array([(a, b) for a in (-.36, -.18, 0, .18, .36) for b in (-.33, 0, .33)])


class Claimed:
    """Ground already covered by an accepted module. Evidence there cannot create a second one."""

    def __init__(self, shape, stride):
        self.a, self.stride = np.zeros(shape, np.uint8), stride

    def add(self, corners):
        import cv2
        c = np.round((corners / self.stride - 0.5) * 16).astype(np.int32)
        for q in c:
            cv2.fillConvexPoly(self.a, q, 1, cv2.LINE_8, 4)

    def at(self, pts):
        i = np.clip((pts / self.stride).astype(int), 0, np.array(self.a.shape)[::-1] - 1)
        return self.a[i[..., 1], i[..., 0]] > 0


def cell_mask(surface, ij, mask, stride, claimed=None):
    p = surface((np.asarray(ij, float)[:, None] + _G[None]).reshape(-1, 2))
    v = sample(mask, p, stride)
    if claimed is not None:
        v = v * ~claimed.at(p)
    return v.reshape(len(ij), -1).mean(1)


class Size:
    """Module size over a table: the median, or for long tables a gentle slope along the lattice."""

    def __init__(self, ij, L, S):
        y = np.log(np.column_stack([L, S]))
        self.o, self.k = ij.mean(0), np.zeros((3, 2))
        self.k[0] = np.median(y, 0)
        use = [a for a in (0, 1) if np.ptp(ij[:, a]) >= 4] if len(ij) >= 8 else []
        if use:
            A = np.column_stack([np.ones(len(ij)), (ij - self.o)[:, use]])
            w = np.ones(len(ij))
            for _ in range(4):
                c = np.linalg.lstsq(A * w[:, None], y * w[:, None], rcond=None)[0]
                r = abs(y - A @ c).max(1)
                w = np.sqrt(np.minimum(1, max(1.5 * np.median(r), 1e-3) / np.maximum(r, 1e-6)))
            self.k[[0] + [a + 1 for a in use]] = c
        self.stretch = np.ones(2)

    def __call__(self, cells):
        t = np.asarray(cells, float).reshape(-1, 2) - self.o
        return np.exp(self.k[0] + t @ self.k[1:]) * self.stretch


def outlines(f, cells, size):
    """Outline of the local size around each lattice cell, never wider than the lattice step."""
    cells = np.asarray(cells, float).reshape(-1, 2)
    e = np.eye(2) / 2
    steps = np.column_stack([np.linalg.norm(f(cells + e[a]) - f(cells - e[a]), axis=1) for a in (0, 1)])
    half = np.minimum(size(cells) / np.maximum(steps, 1e-6), 1) / 2
    off = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])[None] * half[:, None]
    return f((cells[:, None] + off).reshape(-1, 2)).reshape(-1, 4, 2)


def close_joints(f, ij, size, mask, stride):
    """Stretch the modules of a table to its lattice step where the mask shows no gap between them.

    On sites unlike the training data the network can be right about the centres and still draw
    every module too small. The regular step and an unbroken mask across the joints reveal that.
    """
    have = {tuple(q) for q in ij}
    for ax in (0, 1):
        e = np.eye(2)[ax]
        a = np.array([q for q in ij if (q[0] + int(e[0]), q[1] + int(e[1])) in have], float)
        if len(a) < 2:
            continue
        step = np.linalg.norm(f(a + e) - f(a), axis=1)
        gap = np.median(step / size(a + e / 2)[:, ax])
        if gap < 1.03:
            continue
        o = np.eye(2)[1 - ax]
        v = np.median([sample(mask, f(a + e / 2 + o * t), stride) for t in (-.25, 0, .25)], 0)
        if np.median(v) > 0.5:
            size.stretch[ax] = min(gap * 0.99, 1.6)


def fit(d, ij, L, S):
    s = Surface(ij, d[:, :2], d[:, 5])
    a = 0.5 * np.arctan2((np.sin(2 * d[:, 4]) * d[:, 5]).sum(), (np.cos(2 * d[:, 4]) * d[:, 5]).sum())
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-u[1], u[0]])
    miss = s.missing_axis
    gap = 0.02 * S
    if miss[0] and miss[1]:
        s.set_axis(0, u * (L + gap)); s.set_axis(1, v * (S + gap))
    elif miss[0]:
        t = s.c[2] / np.linalg.norm(s.c[2])
        s.set_axis(0, np.array([t[1], -t[0]]) * (L + gap))
    elif miss[1]:
        t = s.c[1] / np.linalg.norm(s.c[1])
        s.set_axis(1, np.array([-t[1], t[0]]) * (S + gap))
    return s


def dedupe(ij, score):
    order = np.lexsort((np.arange(len(ij)), -score))
    _, first = np.unique(ij[order], axis=0, return_index=True)
    return np.sort(order[first])


def split_joints(d, ij, L, S, mask=None, stride=2):
    """Labels that separate two tables joined across an unusually wide joint.

    L and S are the local sizes at each detection. A joint fully covered by the mask is closed,
    however small the outlines are drawn."""
    lab = np.zeros(len(ij), int)
    s0 = float(np.median(S))
    for ax, size in ((0, L), (1, S)):
        look = {tuple(q): k for k, q in enumerate(ij)}
        joints, open_ = {}, set()
        for q, k in look.items():
            n = look.get((q[0] + (ax == 0), q[1] + (ax == 1)))
            if n is not None:
                joints.setdefault(q[ax], []).append((np.linalg.norm(d[n, :2] - d[k, :2]) - (size[n] + size[k]) / 2, k, n))
        if not joints:
            continue
        for q, v in joints.items():
            w = np.array([x[0] for x in v]) / s0
            if mask is not None and np.median(w) > SPLIT_GAP:
                c = np.array([(d[a, :2] + d[b, :2]) / 2 for _, a, b in v])
                seen = np.median(sample(mask, c, stride))
                if seen < 0.5 and np.median(w) > 0.15:
                    open_.add(q)            # ground shows between the modules
                elif seen > 0.6:
                    w = w - np.median(w) + min(np.median(w), 0.04)
            joints[q] = w
        g = {k: np.median(v) for k, v in joints.items()}
        vals = np.array(list(g.values()))
        single = np.concatenate([v - g[k] for k, v in joints.items() if len(v) > 1] or [vals - np.median(vals)])
        noise = 1.48 * np.median(abs(single)) if len(single) >= 5 else 0.0
        base = np.median(vals) if len(vals) >= 3 else min(vals.min(), 0.04)
        for k in sorted(g):
            if k in open_ or g[k] - base > max(SPLIT_GAP if len(vals) >= 3 else 0.17, 4.5 * noise / np.sqrt(len(joints[k]))):
                lab = lab * 2 + (ij[:, ax] > k)
    return np.unique(lab, axis=0, return_inverse=True)[1].ravel() if lab.any() else lab


def build(d, mask, stride, weak=0.3):
    """Detections (N x 6) and the mask mosaic -> tables, rejected detections (rows of d)."""
    d = d[np.lexsort((d[:, 0], d[:, 1]))]
    if len(d) == 0:
        return [], d
    L, S = local_sizes(d)
    # expected size: the clear detections around, not the whole site, so mixed module types and
    # uneven scale are fine
    ref = np.nonzero(d[:, 5] > 0.4)[0] if (d[:, 5] > 0.4).any() else np.arange(len(d))
    n = min(40, len(ref))
    med = np.median(S[ref][cKDTree(d[ref, :2]).query(d[:, :2], k=n)[1].reshape(len(d), n)], 1)
    odd = (S < 0.55 * med) | (S > 1.8 * med)
    # strong detections form the lattice first, so weak false ones cannot bridge two tables
    strong = (d[:, 5] >= weak) & ~odd
    groups, used = [], np.zeros(len(d), bool)
    idx = np.nonzero(strong)[0]
    if len(idx):
        e = link(d[idx], L[idx], S[idx])
        comp, ij = lattice_indices(d[idx], e, len(idx))
        for c in range(comp.max() + 1):
            k = np.nonzero(comp == c)[0]
            k = k[dedupe(ij[k], d[idx[k], 5])]
            lab = split_joints(d[idx[k]], ij[k], L[idx[k]], S[idx[k]], mask, stride)
            for t in np.unique(lab):
                kk = k[lab == t]
                groups.append((idx[kk], ij[kk] - ij[kk].min(0)))
    groups = _merge(groups, d, L, S, mask, stride)
    groups, gap_ends = _bridge_absent(groups, d, L, S)
    # largest first: a big regular table outranks a stray one on the same ground
    groups.sort(key=lambda g: (-d[g[0], 5].sum(), g[0].min()))
    claimed = Claimed(mask.shape, stride)
    drafts = []
    for k, ij in groups:
        l, s = float(np.median(L[k])), float(np.median(S[k]))
        for _ in range(2):
            f = fit(d[k], ij, l, s)
            p = f((ij[:, None] + _G[None]).reshape(-1, 2))
            ok = claimed.at(p).reshape(len(k), -1).mean(1) < 0.4
            if ok.all() or not ok.any():
                break
            k, ij = k[ok], ij[ok]
        if ok.any():
            size = Size(ij, L[k], S[k])
            close_joints(f, ij, size, mask, stride)
            claimed.add(outlines(f, ij, size))
            drafts.append((k, ij, size, s, f))
            used[k] = True
    tables = []
    free = cKDTree(d[:, :2])
    for g in drafts:
        tables.append(_complete(d, *g, mask, stride, claimed, used, free, gap_ends))
    _drop_overlaps(tables)
    left = ~used
    if len(tables) and left.any():      # leftovers on top of an accepted module are duplicates, not losses
        t = cKDTree(np.concatenate([t.xy for t in tables]))
        left[left] = t.query(d[left, :2])[0] > 0.6 * S[left]
    return tables, d[left]


def _drop_overlaps(tables, limit=0.25):
    """Remove recovered modules that cover a detected one. When two recovered ones collide, the one
    with more detected neighbours in its own grid stays.

    A lone weak detection is the exception: there the grid place with good evidence stays."""
    from cv2 import intersectConvexConvex
    if len(tables) == 0:
        return
    t = np.concatenate([np.full(len(x.xy), i) for i, x in enumerate(tables)])
    n = np.concatenate([np.arange(len(x.xy)) for x in tables])
    c = np.concatenate([x.corners for x in tables])
    rec = np.concatenate([x.recovered for x in tables])
    lone = np.concatenate([(len(x.xy) <= 2) & (x.score < 0.6) for x in tables])
    ev = np.concatenate([x.mask for x in tables])
    support = []
    for x in tables:
        have = {tuple(q) for q in x.ij[~x.recovered]}
        support += [sum((q[0] + a, q[1] + b) in have for a in (-1, 0, 1) for b in (-1, 0, 1)) for q in x.ij]
    rank = [(s_, -i) for s_, i in zip(support, t)]
    if not rec.any():
        return
    area = np.linalg.norm(c[:, 1] - c[:, 0], axis=1) * np.linalg.norm(c[:, 3] - c[:, 0], axis=1)
    mid = c.mean(1)
    reach = np.linalg.norm(c[:, 2] - c[:, 0], axis=1)
    tree = cKDTree(mid)
    drop = np.zeros(len(c), bool)
    for i in np.nonzero(rec)[0]:
        for j in tree.query_ball_point(mid[i], reach[i]):
            if t[j] == t[i] or drop[j] or (rec[j] and rank[j] < rank[i]):
                continue
            if intersectConvexConvex(c[i].astype(np.float32), c[j].astype(np.float32))[0] > limit * min(area[i], area[j]):
                if lone[j] and not lone[i] and ev[i] > 0.6:
                    drop[j] = True
                    continue
                drop[i] = True
                break
    for i in np.unique(t[drop]):
        x, keep = tables[i], np.ones(len(tables[i].xy), bool)
        keep[n[drop & (t == i)]] = False
        for a in ("ij", "xy", "corners", "score", "mask", "recovered"):
            setattr(x, a, getattr(x, a)[keep])
        x.review = [r for r, k in zip(x.review, keep) if k]
    tables[:] = [x for x in tables if len(x.xy)]


def _merge(groups, d, L, S, mask, stride):
    """Join groups lying on one lattice whose separating cells look like missed modules."""
    changed = True
    while changed and len(groups) > 1:
        changed = False
        info = []
        for k, ij in groups:
            l, s = np.median(L[k]), np.median(S[k])
            info.append((fit(d[k], ij, l, s), l, s))
        owner = np.concatenate([np.full(len(k), g) for g, (k, _) in enumerate(groups)])
        pts = np.concatenate([k for k, _ in groups])
        tree = cKDTree(d[pts, :2])
        dead = set()
        for g in sorted(range(len(groups)), key=lambda g: -len(groups[g][0])):
            if g in dead or len(groups[g][0]) < 2:
                continue
            k, ij = groups[g]
            f, l, s = info[g]
            near = {int(owner[q]) for qs in tree.query_ball_point(d[k, :2], 3.3 * l) for q in qs} - {g} - dead
            J = np.array([f.c[1], f.c[2]])
            for h in sorted(near):
                kh, ih = groups[h]
                if abs(l / info[h][1] - 1) > 0.12 or abs(s / info[h][2] - 1) > 0.12:
                    continue
                if np.median(abs(np.sin(d[kh, 4] - d[k[0], 4]))) > 0.12:
                    continue
                # position of h in g's lattice, extrapolated from the closest member of g
                D = np.linalg.norm(d[kh, None, :2] - d[None, k, :2], axis=2)
                a, b = np.unravel_index(np.argmin(D), D.shape)
                q = ij[b] + (d[kh[a], :2] - d[k[b], :2]) @ np.linalg.inv(J)
                r = np.round(q).astype(int)
                if abs((q - r) @ J).max() > 0.16 * s:
                    continue
                sgn = 1 if np.cos(d[kh, 4] - np.arctan2(J[0, 1], J[0, 0])).mean() * np.cos(
                    np.arctan2(info[h][0].c[1][1], info[h][0].c[1][0]) - d[kh, 4]).mean() > 0 else -1
                new = r + sgn * (ih - ih[a])
                have = {tuple(x) for x in ij}
                if any(tuple(x) in have for x in new):
                    continue
                lo, hi = np.minimum(ij[b], r), np.maximum(ij[b], r)
                gap = [(x, y) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1)
                       if (x, y) not in have and (x, y) != tuple(r)]
                if len(gap) > 3 or (not gap and (abs(r - ij[b]).sum() == 1)):
                    continue            # touching but not linked: the joint is a real table gap
                if gap and np.min(cell_mask(f, gap, mask, stride)) < 0.4:
                    continue
                m = np.concatenate([ij, new])
                groups[g] = (np.concatenate([k, kh]), m - m.min(0))
                dead.add(h)
                changed = True
                break
        groups = [g for i, g in enumerate(groups) if i not in dead]
    return groups


def _bridge_absent(groups, d, L, S):
    """Single-row pieces separated by exactly one or two module widths with nothing there.

    Either a module is absent or two tables happen to stand that far apart; one gap alone cannot
    tell. Real tables repeat their length, pieces left by absent modules do not. So the pieces are
    joined unless most of them share one length. Both ends of every such gap are marked for review.
    """
    ends = {}
    row = [None if len(k) < 2 or np.ptp(ij, 0).min() > 0 else int(np.argmax(np.ptp(ij, 0))) for k, ij in groups]
    for g, (k, ij) in enumerate(groups):
        if row[g] is None:
            continue
        o = np.argsort(ij[:, row[g]])
        ends[g] = (k[o[0]], k[o[-1]])
    if len(ends) < 2:
        return groups, set()
    own = [(g, e) for g, es in ends.items() for e in es]
    single = [(g, k[0]) for g, (k, ij) in enumerate(groups) if len(k) == 1]
    pts = own + single
    xy = np.array([d[i, :2] for _, i in pts])
    tree = cKDTree(xy)
    cand = []
    for g, (k, ij) in enumerate(groups):
        if row[g] is None:
            continue
        ax = row[g]
        o = np.argsort(ij[:, ax])
        p = d[k[o], :2]
        n = ij[o[-1], ax] - ij[o[0], ax]
        step = (p[-1] - p[0]) / n
        u, pitch = step / np.linalg.norm(step), np.linalg.norm(step)
        l, s = np.median(L[k]), np.median(S[k])
        for end, sgn in ((o[0], -1), (o[-1], 1)):
            for q in tree.query_ball_point(d[k[end], :2], 3.2 * pitch):
                h, i = pts[q]
                if h == g or abs(S[i] / s - 1) > 0.12 or abs(L[i] / l - 1) > 0.12 or abs(np.sin(d[i, 4] - d[k[end], 4])) > 0.12:
                    continue
                if row[h] is not None and row[h] != ax:
                    continue
                v = d[i, :2] - d[k[end], :2]
                a, b = sgn * (v @ u) / pitch, abs(v @ [-u[1], u[0]]) / s
                m = int(round(a))
                if m in (2, 3) and abs(a - m) * pitch / s < 0.08 and b < 0.15:
                    cand.append((g, h, int(k[end]), int(i), m))
    if not cand:
        return groups, set()
    flags = {c[2] for c in cand} | {c[3] for c in cand}
    size = [len(groups[g][0]) for g in sorted({c[0] for c in cand} | {c[1] for c in cand})]
    common = max(size.count(v) for v in set(size)) / len(size)
    if len(size) >= 4 and common >= 0.5 and max(set(size), key=size.count) > 1:
        return groups, flags
    parent = list(range(len(groups)))
    data = {g: (list(map(int, k)), np.array(ij)) for g, (k, ij) in enumerate(groups)}
    for g, h, i, j, m in cand:
        a, b = parent[g], parent[h]
        if a == b:
            continue
        (ka, ia), (kb, ib) = data[a], data[b]
        ax = row[g]
        pa = {i_: q for i_, q in zip(ka, ia)}
        other = [x for x in ka if x != i and x in set(map(int, groups[g][0]))]
        sgn = np.sign(pa[i][ax] - pa[other[0]][ax])         # outward direction in a's indices
        qb = {i_: q for i_, q in zip(kb, ib)}
        mates = [x for x in kb if x != j]
        flip = 1
        if mates:
            va = (d[i, :2] - d[other[0], :2]) * np.sign(pa[i][ax] - pa[other[0]][ax])
            vb = (d[mates[0], :2] - d[j, :2]) * np.sign(qb[mates[0]][ax] - qb[j][ax])
            flip = 1 if va @ vb > 0 else -1
        new = pa[i] + np.eye(2, dtype=int)[ax] * int(sgn) * m + flip * (ib - qb[j])
        if {tuple(x) for x in ia} & {tuple(x) for x in new}:
            continue
        ij = np.concatenate([ia, new])
        data[a] = (ka + kb, ij - ij.min(0))
        del data[b]
        parent = [a if x == b else x for x in parent]
    return [(np.array(k), ij) for k, ij in data.values()], flags


def _complete(d, k, ij, size, s, f, mask, stride, claimed, used, free, gap_ends=()):
    """Fit the lattice, recover missed modules inside it and beyond its edges."""
    score = {tuple(q): float(d[i, 5]) for q, i in zip(ij, k)}
    recovered, empty = {}, []
    mean = float(np.mean(list(score.values())))

    def try_cells(cells, grow):
        cells = [c for c in cells if c not in score and c not in recovered]
        if not cells:
            return 0
        n = 0
        for c, m, p in zip(cells, cell_mask(f, cells, mask, stride, claimed), f(cells)):
            near = [i for i in free.query_ball_point(p, 0.35 * s) if not used[i]]
            sc = max((float(d[i, 5]) for i in near), default=0.0)
            ev = max(m, min(1.0, m * 0.5 + sc))
            if ev < (FILL if grow else FILL_REVIEW):
                continue
            recovered[c] = sc
            claimed.add(outlines(f, [c], size))
            for i in near:
                used[i] = True
            n += 1
        return n

    lo, hi = ij.min(0), ij.max(0)
    if mean >= WEAK_TABLE - 0.1:        # a doubtful table must not add modules of its own
        try_cells([(a, b) for a in range(lo[0], hi[0] + 1) for b in range(lo[1], hi[1] + 1)], False)
    if len(k) >= 3 and mean >= WEAK_TABLE:
        for _ in range(12):             # grow while whole module-sized pieces of mask continue the lattice
            have = np.array(list(score) + list(recovered))
            ring = {(a + da, b + db) for a, b in have for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))}
            if not try_cells(sorted(ring), True):
                break
    cells = np.array(list(score) + list(recovered))
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    cells = cells[order]
    sc = np.array(list(score.values()) + list(recovered.values()))[order]
    rec = np.array([False] * len(score) + [True] * len(recovered))[order]
    m = cell_mask(f, cells, mask, stride)
    corners = outlines(f, cells, size)
    # where the grid and a clear detection disagree, the detection wins
    at = {tuple(q): i for q, i in zip(ij, k)}
    xy = f(cells)
    for n, c in enumerate(map(tuple, cells)):
        i = at.get(c)
        if i is not None and d[i, 5] > 0.4 and 0.15 * s < np.linalg.norm(d[i, :2] - xy[n]) < 0.4 * s:
            corners[n] += d[i, :2] - xy[n]
            xy[n] = d[i, :2]
    res = float(np.median(np.linalg.norm(f(ij) - d[k, :2], axis=1)) / s)
    have = {tuple(c) for c in cells}
    # outside edges: half-covered neighbours mean the lattice may be shifted or a module cut
    edge = sorted({(a + da, b + db) for a, b in have for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))} - have)
    doubtful = {c for c, v in zip(edge, cell_mask(f, edge, mask, stride, claimed)) if v >= 0.3}
    at_gap = {tuple(q) for q, i in zip(ij, k) if i in gap_ends}
    review = []
    for q, c in enumerate(map(tuple, cells)):
        why = set()
        if rec[q] and m[q] < 0.75:
            why.add("recovered_weak")
        if not rec[q] and sc[q] < 0.35 and m[q] < 0.6:
            why.add("weak")
        if mean < WEAK_TABLE:
            why.add("weak_table")
        if any((c[0] + a, c[1] + b) in doubtful for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            why.add("table_edge")
        if c in at_gap:
            why.add("gap_in_row")
        if len(cells) <= 2 and sc[q] < 0.6:
            why.add("isolated")
        if res > 0.12:
            why.add("irregular_table")
        review.append(why)
    lo, hi = cells.min(0), cells.max(0)
    rows = {a: [b for x, b in have if x == a] for a in range(lo[0], hi[0] + 1)}
    cols = {b: [a for a, x in have if x == b] for b in range(lo[1], hi[1] + 1)}
    holes = [(a, b) for a in rows for b in cols if (a, b) not in have and
             ((rows[a] and min(rows[a]) < b < max(rows[a])) or (cols[b] and min(cols[b]) < a < max(cols[b])))]
    if holes:
        empty = list(outlines(f, holes, size))
    return Table(cells, xy, corners, sc, m, rec, review, f.c[1:3].copy(), res, empty)
