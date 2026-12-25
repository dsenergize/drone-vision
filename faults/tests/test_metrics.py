import numpy as np

from faults.training import metrics as m


def test_known_intervals():
    assert m.interval(0, 100)[1] == 0.03622
    lo, hi = m.interval(50, 100)
    assert abs(lo - .39832) < 1e-4 and abs(hi - .60168) < 1e-4


def test_sample_sizes_to_prove_the_target():
    assert m.needed(0) == 598
    assert m.needed(1) == 947


def test_selective_thresholds_keep_the_target():
    rng = np.random.default_rng(0)
    f = rng.random(4000) < .5
    p = np.clip(np.where(f, rng.beta(5, 1.5, 4000), rng.beta(1.5, 5, 4000)), 0, 1)
    lo, hi = m.selective_thresholds(p, f)
    d = (p <= lo) | (p >= hi)
    assert ((p[d] >= hi) == f[d]).mean() >= .995 and d.mean() > .1


def test_always_normal_is_shown_next_to_the_result():
    assert m.at_rate(.9, .1, .02)["always_normal_accuracy"] == .98
