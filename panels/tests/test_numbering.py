"""Numbers must follow the documented rules and survive a new flight."""
import numpy as np

import helpers as H
from panelfinder import grid, numbering
from test_grid import W, table


def run(mods, seed=0, rot=0.0, noise=0.2, shift=(0, 0), **kw):
    import copy
    mods = copy.deepcopy(mods)
    R = np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
    for m in mods:
        m.poly = (m.poly - W / 2) @ R + W / 2 + shift
    t, _ = grid.build(*H.oracle(mods, W, W, np.random.default_rng(seed), noise=noise, **kw), 2)
    order, rc = numbering.number(t, lambda p: np.asarray(p))
    return mods, t, order, rc


def lookup(mods, t, order, rc):
    """(true table, row, col) -> (table rank, row, col)"""
    out = {}
    for m in mods:
        c = m.poly.mean(0)
        for rank, i in enumerate(order):
            k = np.hypot(*(t[i].xy - c).T)
            if k.min() < 6:
                out[m.table, m.row, m.col] = (rank, *map(int, rc[i][k.argmin()]))
    return out


def test_rows_go_south_columns_go_east():
    mods = table(3, 7) + table(3, 7, x0=600, tid=1) + table(3, 7, y0=500, tid=2)
    for rot in (0, 0.1, -0.1, 0.4, -0.4):
        got = lookup(*run(mods, rot=rot))
        assert len(got) == 63 and all(k == v for k, v in got.items()), rot


def test_north_south_tracker():
    mods = table(20, 2, portrait=False, y0=100) + table(20, 2, portrait=False, y0=100, x0=500, tid=1)
    got = lookup(*run(mods))
    # columns count along the tracker towards the south, rows across it towards the east
    assert all(v == (k[0], k[2], k[1]) for k, v in got.items()) and len(got) == 80


def test_same_numbers_for_noisy_repeats():
    mods = []
    for i in range(3):
        for j in range(3):
            mods += table(2, 6, x0=80 + 330 * j, y0=100 + 200 * i, tid=3 * i + j)
    base = lookup(*run(mods, 0, rot=0.2))
    for s in range(1, 6):
        assert lookup(*run(mods, s, rot=0.2, noise=0.6, miss=0.03)) == base


def test_previous_flight_keeps_ids_when_a_table_is_new_and_the_map_moved():
    mods = []
    for j in range(3):
        mods += table(2, 6 + j, x0=60 + 380 * j, y0=300, tid=j)
    _, t0, o0, rc0 = run(mods)
    prev, xy = [], []
    for rank, i in enumerate(o0):
        for q, (r, c) in zip(t0[i].xy, rc0[i]):
            prev.append((f"T{rank + 1:04d}", int(r), int(c)))
            xy.append(q)
    new = table(2, 5, x0=60, y0=100, tid=9) + mods            # would be table 1 without the old file
    new = [m for m in new if not (m.table == 0 and m.col == 0)]  # and one table lost its first column
    m, t1, o1, rc1 = run(new, 3, shift=(9.0, -13.0))
    got, (score, shift) = numbering.match_previous([x.xy for x in t1], np.array(xy), prev, 21.0, 60.0)
    assert np.allclose(shift, (-9, 13), atol=1.0)
    ids = {got[i][0] for i in got}
    assert ids == {"T0001", "T0002", "T0003"} and len(t1) == 4
    for i, (tid, known) in got.items():
        rc = numbering.carry_indices(rc1[i], known)
        assert all(tuple(rc[k]) == v for k, v in known.items())
        if tid == "T0001":
            assert rc[:, 1].min() == 1
