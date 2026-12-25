import numpy as np

from faults import neighbours as nb
from faults.extract import order_corners


def panel(rng, base=45.0):
    return base + rng.normal(0, .3, (40, 24))


def table(n=12):
    rng = np.random.default_rng(1)
    crops = np.stack([panel(rng) for _ in range(n)]).astype("f4")
    return crops, np.ones(n, bool), ["A"] * n, [0] * n, list(range(n)), np.array([[i, 0.0] for i in range(n)])


def run(crops, rest):
    found, _, _ = nb.compare(crops, *rest)
    return [f.fault_type if f else None for f in found], found


def test_clean_table_has_no_findings():
    c, *r = table()
    assert run(c, r)[0] == [None] * 12


def test_hot_cell_and_its_temperature():
    c, *r = table()
    c[4, 20:24, 8:12] += 18
    k, f = run(c, r)
    assert k[4] == "hot_cell" and k.count(None) == 11
    assert 14 < f[4].delta < 19 and f[4].sure
    u0, v0, u1, v1 = f[4].box
    assert u0 <= 8 / 24 and u1 >= 12 / 24 and v0 <= 20 / 40 and v1 >= 24 / 40


def test_two_hot_cells():
    c, *r = table()
    c[4, 8:12, 4:8] += 15
    c[4, 28:32, 16:20] += 15
    assert run(c, r)[0][4] == "hot_cells_multiple"


def test_substrings():
    c, *r = table()
    c[2, :, :8] += 5
    c[7, :, :16] += 5
    k = run(c, r)[0]
    assert k[2] == "bypass_diode" and k[7] in ("bypass_diode_multiple", "module_offline")
    c, *r = table()
    c[3, :20, 16:] += 5             # half-cut panel: one third of one half
    k, f = run(c, r)
    assert k[3] == "bypass_diode" and f[3].box[3] == .5


def test_slope_is_not_a_substring():
    c, *r = table()
    c[5] += np.linspace(0, 6, 24)
    assert run(c, r)[0][5] != "bypass_diode"


def test_module_and_string():
    c, *r = table()
    c[3] += 5
    k, f = run(c, r)
    assert k[3] == "module_offline" and 4 < f[3].delta < 6
    c, *r = table()
    c[3:6] += 5
    assert run(c, r)[0][3:6] == ["string_offline"] * 3


def test_common_pattern_is_ignored():
    c, *r = table()
    c[:, :4, 10:14] += 12            # every junction box is warm
    assert run(c, r)[0] == [None] * 12


def test_too_few_neighbours_is_reported():
    c, *r = table(3)
    _, _, used = nb.compare(c, *r)
    assert (used < nb.MIN_NEIGHBOURS).all()


def test_noise_units_find_the_same_fault():
    c, ok, *r = table()
    c[4, 20:24, 8:12] += 18
    g = c * 9 + 3
    f, _, _ = nb.compare(g, ok, *r, nb.noise_unit(g))
    assert f[4].fault_type == "hot_cell"


def test_corner_order_is_the_same_for_any_start_and_direction():
    q = np.array([[10, 5], [22, 8], [17, 28], [5, 25]], float)
    want = order_corners(q)
    for k in range(4):
        assert np.allclose(order_corners(np.roll(q, k, 0)), want)
        assert np.allclose(order_corners(np.roll(q[::-1], k, 0)), want)
