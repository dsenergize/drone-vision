"""Metrics with exact (Clopper-Pearson) 95% intervals. numpy only."""
import math

import numpy as np

TARGET = 0.995


def _cdf(k, n, p):
    """P(X <= k) for a binomial, summed in logs."""
    if k < 0:
        return 0.0
    if p <= 0 or k >= n:
        return 1.0
    if p >= 1:
        return 0.0
    i = np.arange(0, k + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(a + 1) - math.lgamma(n - a + 1) for a in i])
    return float(min(1.0, np.exp(lg + i * math.log(p) + (n - i) * math.log1p(-p)).sum()))


def _solve(f):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) else (lo, m)
    return (lo + hi) / 2


def interval(k, n, alpha=0.05):
    """Two-sided exact interval for k successes in n."""
    k, n = int(k), int(n)
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else _solve(lambda p: 1 - _cdf(k - 1, n, p) < alpha / 2)
    hi = 1.0 if k == n else _solve(lambda p: _cdf(k, n, p) > alpha / 2)
    return [round(lo, 5), round(hi, 5)]


def share(k, n):
    return {"value": round(k / n, 5) if n else None, "k": int(k), "n": int(n), "ci95": interval(k, n)}


def needed(errors=0, target=TARGET, conf=0.95):
    """Smallest n for which `errors` mistakes still prove accuracy > target (one-sided)."""
    lo, hi = errors + 1, 10
    while _cdf(errors, hi, 1 - target) > 1 - conf:
        hi *= 2
    while lo < hi:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if _cdf(errors, m, 1 - target) <= 1 - conf else (m + 1, hi)
    return lo


def selective_thresholds(p, fault, target=TARGET):
    """Pick (low, high): below low = normal, above high = fault, between = unsure.

    Most panels decided, while accuracy among the decided ones stays >= target on
    the data given (validation)."""
    o = np.argsort(p, kind="stable")
    p, f = p[o], fault[o].astype(int)
    n = len(p)
    miss = np.concatenate([[0], np.cumsum(f)])                       # faults among the i lowest
    false = np.concatenate([[0], np.cumsum(1 - f[::-1])])            # normals among the j highest
    best = (0, 0, 0)
    j = np.arange(n + 1)
    for i in range(n + 1):
        jj = j[: n - i + 1]
        dec = i + jj
        good = miss[i] + false[jj] <= (1 - target) * dec + 1e-9
        if good.any():
            k = int(jj[good].max())
            if i + k > best[0]:
                best = (i + k, i, k)
    _, i, k = best
    low = -1.0 if i == 0 else float((p[i - 1] + p[min(i, n - 1)]) / 2)
    high = 2.0 if k == 0 else float((p[n - k] + p[max(n - k - 1, 0)]) / 2)
    return low, high


def mosaic_thresholds(p, fault, rate=0.02, npv=0.999, precision=0.90):
    """Limits for whole mosaics, where faults are rare. At fault rate `rate`:

    low:  highest limit at which at most 1 in 1000 panels called normal is faulty
    high: lowest limit at which at least 90% of panels called faulty without a person are faulty
    """
    f, n = np.sort(p[fault]), np.sort(p[~fault])
    grid = np.unique(p)
    miss = np.searchsorted(f, grid, "right") / len(f) * rate
    clear = np.searchsorted(n, grid, "right") / len(n) * (1 - rate)
    good = clear / np.maximum(miss + clear, 1e-12) >= npv
    low = float(grid[good].max()) if good.any() else -1.0
    hit = (1 - np.searchsorted(f, grid, "left") / len(f)) * rate
    false = (1 - np.searchsorted(n, grid, "left") / len(n)) * (1 - rate)
    ok = hit / np.maximum(hit + false, 1e-12) >= precision
    ok &= hit > 0
    bad = np.nonzero(~ok)[0]
    k = bad.max() + 1 if len(bad) else 0
    high = float(grid[k]) if k < len(grid) else 2.0
    return low, max(high, low + 1e-6)


def recall_threshold(p, fault, recall=TARGET):
    """Highest threshold that still catches `recall` of the faulty panels."""
    s = np.sort(p[fault])
    return float(s[int(math.floor(len(s) * (1 - recall)))]) if len(s) else 0.0


def at_rate(tpr, fpr, rate):
    prec = tpr * rate / max(tpr * rate + fpr * (1 - rate), 1e-12)
    return {"fault_rate": rate, "precision": round(prec, 4),
            "accuracy": round(tpr * rate + (1 - fpr) * (1 - rate), 4),
            "always_normal_accuracy": 1 - rate,
            "alarms_per_1000_panels": round(1000 * (tpr * rate + fpr * (1 - rate)), 1),
            "missed_faults_per_1000_panels": round(1000 * (1 - tpr) * rate, 2)}


def binary_report(p, fault, thr):
    """thr: dict with recall995, normal_below, fault_above (chosen on validation)."""
    p, fault = np.asarray(p), np.asarray(fault, bool)
    nf, nn = int(fault.sum()), int((~fault).sum())
    out = {"faulty": nf, "normal": nn}
    order = np.argsort(p)
    r = np.empty(len(p))
    r[order] = np.arange(len(p))
    if nf and nn:
        out["auc"] = round(float((r[fault].sum() - nf * (nf - 1) / 2) / (nf * nn)), 4)
    a = p >= 0.5
    tp, fp = int((a & fault).sum()), int((a & ~fault).sum())
    out["at_0.5"] = {"accuracy": share(tp + nn - fp, nf + nn), "recall": share(tp, nf), "false_alarm_rate": share(fp, nn),
                     "at_fault_rate": [at_rate(tp / max(nf, 1), fp / max(nn, 1), q) for q in (0.01, 0.02)]}
    a = p >= thr["recall995"]
    tp, fp = int((a & fault).sum()), int((a & ~fault).sum())
    out["catch_99.5%_of_faults"] = {"threshold": thr["recall995"], "recall": share(tp, nf), "false_alarm_rate": share(fp, nn),
                                    "at_fault_rate": [at_rate(tp / max(nf, 1), fp / max(nn, 1), q) for q in (0.01, 0.02)]}
    lo, hi = p <= thr["normal_below"], p >= thr["fault_above"]
    dec = lo | hi
    wrong_n, wrong_f = int((lo & fault).sum()), int((hi & ~fault).sum())
    s = {"decided": share(int(dec.sum()), len(p)), "accuracy_of_decided": share(int(dec.sum()) - wrong_n - wrong_f, int(dec.sum())),
         "faults_called_normal": wrong_n, "normals_called_fault": wrong_f}
    if nf and nn:
        for q in (0.01, 0.02):
            w_f, w_n = q / nf, (1 - q) / nn
            d = (dec & fault).sum() * w_f + (dec & ~fault).sum() * w_n
            e = wrong_n * w_f + wrong_f * w_n
            called = (hi & fault).sum() * w_f + wrong_f * w_n
            s[f"at_{q:.0%}_faults"] = {"decided": round(float(d), 4), "accuracy_of_decided": round(float(1 - e / max(d, 1e-12)), 5),
                                       "precision_of_automatic_faults": round(float((hi & fault).sum() * w_f / called), 4) if called else None}
    out["with_unsure"] = s
    return out


def class_report(probs, y, classes):
    pred = probs.argmax(1)
    out = {"accuracy": share(int((pred == y).sum()), len(y)), "per_class": {}}
    for c, name in enumerate(classes):
        tp = int(((pred == c) & (y == c)).sum())
        if (y == c).sum() or (pred == c).sum():
            out["per_class"][name] = {"precision": share(tp, int((pred == c).sum())), "recall": share(tp, int((y == c).sum()))}
    rec = [v["recall"]["value"] for v in out["per_class"].values() if v["recall"]["n"]]
    out["mean_recall"] = round(float(np.mean(rec)), 4)
    return out


def fit_temperature(logits, y):
    best = (1e9, 1.0)
    for t in np.exp(np.linspace(-1.2, 1.2, 97)):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))
        best = min(best, (nll, float(t)))
    return best[1]


def calibration_error(p, fault, bins=15):
    e, n = 0.0, len(p)
    for q in np.array_split(np.argsort(p), bins):
        if len(q):
            e += len(q) / n * abs(p[q].mean() - fault[q].mean())
    return round(float(e), 4)
