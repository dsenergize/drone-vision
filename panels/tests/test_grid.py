"""Geometry on simulated detections with exact ground truth. No network involved."""
import numpy as np
import pytest

import helpers as H
import metrics as M
from panelfinder import grid, numbering
from panelfinder.synth import layout, warp_layout

W, GSD = 1200, 0.05


def scene(seed, style, warp=0.0, absent=0.0, angle=None):
    rng = np.random.default_rng(seed)
    mods = warp_layout(rng, layout(rng, W * GSD, W * GSD, style, angle, absent), warp)
    for m in mods:
        m.poly = m.poly / GSD
    mods = H.visible(mods, W, W)
    if not any(m.present for m in mods):            # this seed left no complete table: take another
        return scene(seed + 100, style, warp, absent, angle)
    return rng, mods


def solve(mods, d, mask):
    t, rej = grid.build(d, mask, 2)
    _, rc = numbering.number(t, lambda p: p)
    P = np.concatenate([x.corners for x in t])
    tab = np.concatenate([[i] * len(x.xy) for i, x in enumerate(t)])
    tr = [m for m in mods if m.present]
    pairs = M.match(P, [m.poly for m in tr])
    good = M.tables_correct(np.concatenate(rc), [(m.row, m.col) for m in tr], pairs, [m.table for m in tr], tab)
    flagged = {i for i, x in enumerate(t) if any(x.review)}
    owner = {}
    for p, q, _ in pairs:
        owner.setdefault(tr[q].table, set()).add(int(tab[p]))
    silent = sum(not ok and not (owner.get(k, set()) & flagged) for k, ok in good.items())
    return dict(silent=silent, found=len(pairs), n=len(tr), false=len(P) - len(pairs), good=sum(good.values()), tables=len(good),
                iou=np.mean([p[2] for p in pairs]), t=t, rej=rej, P=P, pairs=pairs)


@pytest.mark.parametrize("style", ["fixed", "tracker", "mixed", "roof"])
def test_clean_layouts(style):
    tot, silent = np.zeros(5), 0
    for s in range(4):
        rng, mods = scene(s, style)
        r = solve(mods, *H.oracle(mods, W, W, rng, noise=0.3))
        tot += [r["found"], r["n"], r["false"], r["good"], r["tables"]]
        silent += r["silent"]
    assert tot[0] == tot[1] and tot[2] == 0
    # On roofs, short single rows may stand exactly one module apart by chance. From above that looks
    # like an absent module, so a wrong join is tolerated there, but only when it is flagged.
    assert tot[3] / tot[4] >= (0.75 if style == "roof" else 0.95)
    assert silent <= 0.02 * tot[4]


def test_missed_modules_are_recovered_and_false_ones_removed():
    found = n = false = raw = 0
    for s in range(5):
        rng, mods = scene(s, "fixed")
        d, mask = H.oracle(mods, W, W, rng, noise=0.4, miss=0.08, false=15)
        r = solve(mods, d, mask)
        found, n, false, raw = found + r["found"], n + r["n"], false + r["false"], raw + len(d) - 15
    assert raw / n < 0.95
    assert found / n > 0.995 and false / n < 0.01


def test_smooth_distortion():
    for s in range(3):
        rng, mods = scene(s, "tracker", warp=0.25)
        r = solve(mods, *H.oracle(mods, W, W, rng, noise=0.4))
        assert r["found"] == r["n"] and r["iou"] > 0.88


def table(n_rows, n_cols, x0=200.0, y0=200.0, L=40.0, S=21.0, gap=0.5, portrait=False, tid=0, absent=()):
    from panelfinder.synth import Module
    w, h = (S, L) if portrait else (L, S)
    out = []
    for r in range(n_rows):
        for c in range(n_cols):
            x, y = x0 + c * (w + gap), y0 + r * (h + gap)
            q = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
            out.append(Module(np.roll(q, -1, 0) if portrait else q, tid, r, c, (r, c) not in absent))
    return out


def test_absent_module_is_not_invented_but_reported():
    mods = table(3, 8, absent={(1, 4)})
    rng = np.random.default_rng(0)
    r = solve(mods, *H.oracle(mods, W, W, rng, noise=0.2))
    assert r["false"] == 0 and r["good"] == 1
    assert len(r["t"][0].empty) == 1


def test_absent_module_in_single_row_keeps_columns_and_asks_for_review():
    mods = table(1, 12, absent={(0, 4)})
    r = solve(mods, *H.oracle(mods, W, W, np.random.default_rng(0), noise=0.2))
    assert r["good"] == 1
    assert sum("gap_in_row" in w for t in r["t"] for w in t.review) == 2


def test_repeated_tables_one_module_apart_stay_separate():
    mods = []
    for i in range(4):
        mods += table(1, 5, x0=60 + i * (5 * 40.5 + 40.5), tid=i)
    r = solve(mods, *H.oracle(mods, W, W, np.random.default_rng(0), noise=0.2))
    assert r["good"] == 4


def test_narrow_table_gap_separates_tables():
    mods = table(2, 6, portrait=True) + table(2, 6, x0=200 + 6 * 21.5 + 4.5, portrait=True, tid=1)
    r = solve(mods, *H.oracle(mods, W, W, np.random.default_rng(0), noise=0.2))
    assert r["good"] == 2


def test_portrait_and_landscape_side_by_side():
    mods = table(2, 6) + table(1, 8, y0=200 + 2 * 21.5 + 1, portrait=True, tid=1)
    r = solve(mods, *H.oracle(mods, W, W, np.random.default_rng(0), noise=0.2))
    assert r["found"] == r["n"] and r["false"] == 0 and r["good"] == 2


def test_lonely_weak_detection_is_returned_as_rejected():
    mods = table(2, 6)
    d, mask = H.oracle(mods, W, W, np.random.default_rng(0), noise=0.2)
    d = np.vstack([d, [900, 900, 40, 21, 0.3, 0.2]])
    r = solve(mods, d, mask)
    assert len(r["rej"]) == 1 and r["false"] == 0


def test_no_overlapping_modules():
    from shapely import STRtree
    from shapely.geometry import Polygon
    rng, mods = scene(5, "mixed")
    r = solve(mods, *H.oracle(mods, W, W, rng, noise=0.8, miss=0.1, false=30))
    p = [Polygon(q) for q in r["P"]]
    a, b = STRtree(p).query(p, predicate="intersects")
    assert max((p[i].intersection(p[j]).area / p[i].area for i, j in zip(a, b) if i < j), default=0) < 0.35


def test_order_of_detections_does_not_matter():
    rng, mods = scene(2, "fixed")
    d, mask = H.oracle(mods, W, W, rng, noise=0.5, miss=0.03, false=10)
    a = solve(mods, d, mask)["P"]
    b = solve(mods, d[np.random.default_rng(1).permutation(len(d))], mask)["P"]
    assert np.allclose(a, b)


def test_empty():
    assert grid.build(np.zeros((0, 6)), np.zeros((10, 10), np.uint8), 2)[0] == []
