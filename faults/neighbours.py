"""Model-free check: compare each panel with its neighbours in the same table.

Temperatures are in kelvin when the mosaic is radiometric. Otherwise they are
expressed in units of the mosaic's own noise, and no temperature is reported.
The limits follow the ranges in IEC TS 62446-3 as given by secondary sources:
2 to 7 K for a module or substring in open circuit, 10 to 40 K for a hot cell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODULE_K = 2.0
SUBSTRING_K = 2.0
CELL_K = 5.0             # reported from here, sent to a person below 10 K
CELL_SURE_K = 10.0
MIN_NEIGHBOURS = 5
MAX_NEIGHBOURS = 24
EDGE = 2                 # frame and outline errors
CELL_AREA = 16           # crop pixels in one cell of a 6 x 10 panel


@dataclass
class Finding:
    fault_type: str
    delta: float                 # K, or noise units
    box: tuple | None            # (u0, v0, u1, v1) inside the panel, None = whole panel
    sure: bool


def _smooth(a):
    p = np.pad(a, 1, mode="edge")
    return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)) / 9


def _components(mask):
    lab, out = np.zeros(mask.shape, int), []
    for s in zip(*np.nonzero(mask)):
        if lab[s]:
            continue
        lab[s] = len(out) + 1
        stack, pts = [s], []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not lab[q]:
                    lab[q] = len(out) + 1
                    stack.append(q)
        out.append(np.array(pts))
    return out


def _thirds(a):
    """Hot substrings in a: (which thirds, temperature step) or None."""
    w = a.shape[1]
    cut = [0, round(w / 3), round(2 * w / 3), w]
    parts = [a[:, cut[i] + (i > 0):cut[i + 1] - (i < 2)] for i in range(3)]
    m = np.array([np.median(p) for p in parts])
    o = np.argsort(m)
    gaps = np.diff(m[o])
    k = int(np.argmax(gaps))
    # A slope across the panel gives two similar steps; a substring gives one.
    if gaps[k] < SUBSTRING_K or gaps[1 - k] > 0.4 * gaps[k]:
        return None
    hot = sorted(o[k + 1:])
    mid = (m[o[k]] + m[o[k + 1]]) / 2
    even = min(np.mean(parts[i] > mid) if i in hot else np.mean(parts[i] < mid) for i in range(3))
    return (hot, float(gaps[k])) if even >= 0.8 else None


def within_panel(res) -> Finding | None:
    """Look for hot cells and hot substrings in one crop (H, W), neighbour pattern removed."""
    h, w = res.shape
    a = _smooth(res)[EDGE:h - EDGE, EDGE:w - EDGE]
    a = a - np.median(a)
    third = _thirds(a)
    v0, v1 = 0.0, 1.0
    if third is None:                     # half-cut panels: a substring covers one half
        n = a.shape[0] // 2
        top, bottom = _thirds(a[:n]), _thirds(a[n:])
        if top or bottom:
            third = top or bottom
            v0, v1 = (0.0, 1.0) if top and bottom else (0.0, 0.5) if top else (0.5, 1.0)
    if third:
        hot, step = third
        return Finding("bypass_diode" if len(hot) == 1 else "bypass_diode_multiple", step,
                       (hot[0] / 3, v0, (hot[-1] + 1) / 3, v1), True)
    mask = a > CELL_K
    if not mask.any():
        return None
    comp = [c for c in _components(mask) if len(c) >= 2]
    if not comp:
        return None
    area = max(len(c) for c in comp)
    if len(comp) > 1 or area > 2.5 * CELL_AREA:
        kind = "hot_cells_multiple"
    else:
        kind = "hot_cell"
    pts = np.concatenate(comp) + EDGE
    peak = float(a[mask].max())
    (y0, x0), (y1, x1) = pts.min(0), pts.max(0) + 1
    return Finding(kind, peak, (x0 / w, y0 / h, x1 / w, y1 / h), peak >= CELL_SURE_K)


def noise_unit(crops):
    """Typical pixel noise inside a panel, used when there are no temperatures."""
    if not len(crops):
        return 1.0
    a = crops[:, EDGE:-EDGE, EDGE:-EDGE]
    m = np.median(a, axis=(1, 2), keepdims=True)
    return float(max(np.median(1.4826 * np.median(np.abs(a - m), axis=(1, 2))), 1e-3))


def compare(crops, ok, tables, rows, cols, xy, unit=1.0):
    """Check every panel. crops: (N, H, W); xy: centres in metres.

    Returns findings (list, None = nothing seen), reference level of each panel,
    and the number of neighbours used.
    """
    n = len(crops)
    level = np.full(n, np.nan)
    level[ok] = np.median(crops[ok], axis=(1, 2)) / unit
    ref, used, found = np.full(n, np.nan), np.zeros(n, int), [None] * n
    groups = {}
    for i in np.nonzero(ok)[0]:
        groups.setdefault(tables[i], []).append(i)
    offset = np.full(n, np.nan)
    spread = np.zeros(n)
    for idx in groups.values():
        idx = np.array(idx)
        for i in idx:
            o = idx[idx != i]
            if len(o) > MAX_NEIGHBOURS:
                o = o[np.argsort(((xy[o] - xy[i]) ** 2).sum(1), kind="stable")[:MAX_NEIGHBOURS]]
            used[i] = len(o)
            if len(o) < MIN_NEIGHBOURS:
                ref[i] = level[i]
                found[i] = within_panel(crops[i] / unit)
                continue
            shape = np.median(crops[o] / unit - level[o][:, None, None], axis=0)
            ref[i] = np.median(level[o])
            spread[i] = 1.4826 * np.median(np.abs(level[o] - ref[i]))
            offset[i] = level[i] - ref[i]
            found[i] = within_panel(crops[i] / unit - shape)
    hot = np.nan_to_num(offset, nan=0) > np.maximum(MODULE_K, 4 * spread)
    for i in np.nonzero(hot)[0]:
        f = found[i]
        # A big hot spot can lift the median; keep the more specific finding then.
        if f is None or f.delta < 2 * offset[i]:
            found[i] = Finding("module_offline", float(offset[i]), None, offset[i] >= 1.5 * MODULE_K)
    _strings(found, groups, rows, cols)
    _tables(found, groups, level, xy, ref)
    cold = np.nan_to_num(offset, nan=0) < -np.maximum(1.5 * MODULE_K, 4 * spread)
    for i in np.nonzero(cold)[0]:
        if found[i] is None:
            found[i] = Finding("unknown_anomaly", float(offset[i]), None, False)
    return found, ref, used


def _strings(found, groups, rows, cols, run=3):
    for idx in groups.values():
        by_row = {}
        for i in idx:
            f = found[i]
            if f and f.fault_type == "module_offline" and rows[i] is not None and cols[i] is not None:
                by_row.setdefault(rows[i], []).append((cols[i], i))
        for cells in by_row.values():
            cells.sort()
            cur = [cells[0]]
            for c in cells[1:] + [(None, None)]:
                if c[0] is not None and c[0] - cur[-1][0] == 1:
                    cur.append(c)
                    continue
                if len(cur) >= run:
                    for _, i in cur:
                        found[i].fault_type = "string_offline"
                cur = [c]


def _tables(found, groups, level, xy, ref):
    """A table that is hot as a whole is only visible against the tables around it."""
    names = [t for t, i in groups.items() if len(i) >= 3]
    if len(names) < 4:
        return
    lv = np.array([np.median(level[groups[t]]) for t in names])
    ctr = np.array([xy[groups[t]].mean(0) for t in names])
    for k, t in enumerate(names):
        o = np.argsort(((ctr - ctr[k]) ** 2).sum(1), kind="stable")[1:9]
        base = np.median(lv[o])
        s = 1.4826 * np.median(np.abs(lv[o] - base))
        d = lv[k] - base
        if d > max(MODULE_K, 4 * s):
            for i in groups[t]:
                if found[i] is None and level[i] - base > MODULE_K:
                    ref[i] = base
                    found[i] = Finding("string_offline", float(level[i] - base), None, False)
