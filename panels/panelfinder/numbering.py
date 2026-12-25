"""Deterministic table, row and column numbers, and matching to an earlier run.

Rules (documented in README.md):
* columns run along the direction of the table rows of the site, rows across it;
* columns count towards the east (towards the south for north-south trackers);
* rows count towards the south (towards the east for north-south trackers);
* tables count along site rows, starting in the north (or west).
"""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial import cKDTree

# (east, south) directions that decide which way an axis counts. They are tilted by 20 degrees
# so that the two common layouts, east-west and north-south, are far from the switching point.
COL_REF = np.array([np.cos(np.radians(20)), np.sin(np.radians(20))])
ROW_REF = COL_REF[::-1]


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def site_direction(axes, shape):
    """Weighted main direction (unit vector) of the long extents of all tables."""
    z = 0j
    for ax, n in zip(axes, shape):
        ext = np.linalg.norm(ax, axis=1) * n
        k = int(np.argmax(ext))
        v = _unit(ax[k])
        z += (ext.max() - ext.min() + 1e-6) * n.prod() * np.exp(2j * np.arctan2(v[1], v[0]))
    a = np.angle(z) / 2
    return np.array([np.cos(a), np.sin(a)])


def order_tables(cent, half, direction):
    """Order tables by site row, then along the row. half: half-extent across the direction."""
    n = np.array([-direction[1], direction[0]])
    n = n if n @ ROW_REF > 0 else -n
    d = direction if direction @ COL_REF > 0 else -direction
    across, along = cent @ n, cent @ d
    rows, todo = [], list(np.argsort(across, kind="stable"))
    # follow each row from table to table, so slightly curved or skewed rows stay together
    while todo:
        k = todo.pop(0)
        row = [k]
        for sgn in (1, -1):
            cur = k
            while True:
                c = [t for t in todo if (along[t] - along[cur]) * sgn > 0
                     and abs(across[t] - across[cur]) < 0.5 * min(half[t], half[cur]) * 2 * 0.6]
                if not c:
                    break
                cur = min(c, key=lambda t: (abs(along[t] - along[cur]), t))
                todo.remove(cur)
                row.append(cur)
        rows.append(sorted(row, key=lambda t: along[t]))
    rows.sort(key=lambda r: (float(np.mean(across[r])), float(along[r[0]])))
    return [t for r in rows for t in r]


def number(tables, world):
    """tables: grid.Table list. world: function from working pixels to (east, south) metres.

    Returns the table order and, per table, zero-based (row, col) for each module.
    """
    if not tables:
        return [], []
    axes, shape, cent, rc = [], [], [], []
    for t in tables:
        c = t.xy.mean(0)
        o = world(np.stack([c, c + t.axes[0], c + t.axes[1]]))
        axes.append(np.stack([o[1] - o[0], o[2] - o[0]]))
        shape.append(np.ptp(t.ij, axis=0) + 1)
        cent.append(world(t.xy).mean(0))
    main = site_direction(axes, shape)
    half = []
    for t, ax, n in zip(tables, axes, shape):
        u = np.array([_unit(ax[0]), _unit(ax[1])])
        al = abs(u @ main)
        if abs(al[0] - al[1]) > 0.15:
            col = int(al[1] > al[0])
        else:                                       # about 45 degrees off: use the longer side
            col = int(np.argmax(np.linalg.norm(ax, axis=1) * n))
        row = 1 - col
        ci, ri = t.ij[:, col], t.ij[:, row]
        ci = ci - ci.min() if u[col] @ COL_REF > 0 else ci.max() - ci
        ri = ri - ri.min() if u[row] @ ROW_REF > 0 else ri.max() - ri
        rc.append(np.column_stack([ri, ci]))
        half.append(np.linalg.norm(ax[row]) * n[row] / 2)
    return order_tables(np.array(cent), np.array(half), main), rc


def match_previous(cur_xy, prev_xy, prev, spacing, max_shift):
    """Best common shift between two runs, then per-table identity and index offsets.

    cur_xy: list of module centres per table; prev_xy: centres of the earlier run; prev: list of
    (table_id, row, col) for them. Returns {table index: (table_id, {module: (row, col)})}.
    """
    allc = np.concatenate(cur_xy)
    tree = cKDTree(prev_xy)
    lim = 0.35 * spacing
    # A shift by one module looks almost as good as the right one inside a table, so every
    # candidate on a fine raster is scored by how many modules of the whole site agree.
    sub = allc[np.linspace(0, len(allc) - 1, min(len(allc), 1500)).astype(int)]
    r = np.arange(-max_shift, max_shift + 1e-9, 0.5 * spacing)
    cand = sorted(((float(np.hypot(x, y)), x, y) for x in r for y in r if np.hypot(x, y) <= max_shift))
    best = (-1.0, np.zeros(2))
    for dist, x, y in cand:
        s = np.array([x, y])
        for _ in range(3):
            d, i = tree.query(sub + s, distance_upper_bound=lim * 1.5)
            ok = np.isfinite(d)
            if ok.sum() < 3:
                break
            s = np.median(prev_xy[i[ok]] - sub[ok], axis=0)
        d, _ = tree.query(sub + s, distance_upper_bound=lim)
        score = np.isfinite(d).mean() - 0.002 * dist
        if score > best[0] + 1e-9:
            best = (score, s)
    out, used = {}, {}
    for t, xy in enumerate(cur_xy):
        d, i = tree.query(xy + best[1], distance_upper_bound=lim)
        ok = np.isfinite(d)
        if ok.mean() < 0.5:
            continue
        ids = [prev[k][0] for k in i[ok]]
        top = max(sorted(set(ids)), key=ids.count)
        used.setdefault(top, []).append((sum(x == top for x in ids), -t))
        out[t] = (top, {int(m): prev[k][1:] for m, k in zip(np.nonzero(ok)[0], i[ok]) if prev[k][0] == top})
    for top, c in used.items():                     # one table keeps an identity; the largest match wins
        for n, t in sorted(c, reverse=True)[1:]:
            out.pop(-t, None)
    return out, best


def carry_indices(rc, known):
    """Shift and orient freshly numbered (row, col) so they agree with the matched modules."""
    if not known:
        return rc
    k = np.array(sorted(known))
    old = np.array([known[i] for i in k])
    best = None
    for sr in (1, -1):
        for sc in (1, -1):
            for swap in (False, True):
                q = (rc[:, ::-1] if swap else rc) * [sr, sc]
                off = np.median(old - q[k], axis=0).astype(int)
                hit = (q[k] + off == old).all(1).mean()
                if best is None or hit > best[0]:
                    best = (hit, q + off)
    return best[1]


def load_previous(path, to_crs):
    gj = json.load(open(path))
    xy, info = [], []
    for f in gj["features"]:
        p = f["properties"]
        ring = np.array(f["geometry"]["coordinates"][0][:4], float)
        xy.append(ring.mean(0))
        info.append((p["table_id"], int(p["row"]), int(p["col"])))
    return to_crs(np.array(xy)), info
