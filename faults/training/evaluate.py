"""Measure a finished model on data it has never seen. Run once, at the end.

  python -m faults.training.evaluate --work WORK --model faults/models/open-thermal.onnx --out results.json
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from faults import neighbours as nb
from faults.__main__ import straighten
from faults.decide import decide
from faults.model import FAMILY, ThermalModel, to_grey
from faults.training import metrics as M

GROUP = {0: "normal", 1: "hot cell(s)", 2: "hot cell(s)", 6: "hot cell(s)", 7: "hot cell(s)", 4: "bypass", 5: "bypass", 8: "module"}
SUAS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 5, 6: 4, 7: 2, 8: 0}          # folder -> class
SUAS_NAMES = {1: "Cell", 2: "Multi-Cell", 3: "Open-Circuit Substring", 4: "Open-Circuit Module",
              5: "Open-Circuit Multi-Substring", 6: "Short-Circuit Substring", 7: "Short-Circuit Module", 8: "Normal"}


def frames_report(d, model, q):
    """Classifier, neighbour check and both together on frames in degrees C."""
    idx = np.nonzero(q)[0]
    crops, y, fr = d["crops"][idx].astype("f4"), d["y"][idx], d["frame"][idx]
    flight = np.array([n.split("/")[0] for n in d["frame_name"]])[fr]
    n = len(idx)
    ref, used, found = np.zeros(n), np.zeros(n, int), [None] * n
    for f in np.unique(fr):
        j = np.nonzero(fr == f)[0]
        a, b, c = nb.compare(crops[j], np.ones(len(j), bool), d["comp"][idx][j].tolist(), d["row"][idx][j].tolist(),
                             d["col"][idx][j].tolist(), d["xy"][idx][j] * .03)
        ref[j], used[j] = b, c
        for k, v in zip(j, a):
            found[k] = v
    grey = np.zeros_like(crops)
    for f in np.unique(flight):
        j = flight == f
        grey[j] = to_grey(crops[j], ref[j], nb.noise_unit(crops[j]))
    p = model(grey)
    dec = [decide(p[i], model, found[i], used[i], {}, .02) for i in range(n)]
    peak = np.full(n, np.nan)
    for f in np.unique(fr):                 # hottest patch against the median of the neighbours, K
        j = np.nonzero(fr == f)[0]
        lev = np.median(crops[j], axis=(1, 2))
        for a, i in enumerate(j):
            o = [b for b, m in enumerate(j) if b != a and d["comp"][idx][m] == d["comp"][idx][i]][:60]
            if y[i] > 0 and len(o) >= 5:
                r = nb._smooth(crops[i] - lev[a] - np.median(crops[j[o]] - lev[o][:, None, None], axis=0))[2:-2, 2:-2]
                peak[i] = max(float(r.max() - np.median(r)), float(lev[a] - np.median(lev[o])))
    return dict(peak=peak, p=p, y=y, frame=fr, found=np.array([f is not None for f in found]), used=used,
                status=np.array([x.status for x in dec]), kind=np.array([x.fault_type or "" for x in dec]),
                review=np.array([x.needs_review for x in dec]))


def by_frame(r, fn, rounds=300):
    """95% range from resampling whole frames: panels of a frame are not independent."""
    rng = np.random.default_rng(0)
    u, inv = np.unique(r["frame"], return_inverse=True)
    where = [np.nonzero(inv == k)[0] for k in range(len(u))]
    v = [fn(np.concatenate([where[k] for k in rng.integers(0, len(u), len(u))])) for _ in range(rounds)]
    v = [x for x in v if x is not None]
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] if v else None


def rate_with_range(r, hit, group):
    def fn(i):
        g = group[i]
        return hit[i][g].mean() if g.any() else None
    s = M.share(int((hit & group).sum()), int(group.sum()))
    s["range_by_frame"] = by_frame(r, fn)
    return s


def site_report(r, thr):
    y, p = r["y"], 1 - r["p"][:, 0]
    fault = y > 0
    out = {"frames": int(len(np.unique(r["frame"]))), "panels": len(y),
           "labels": {k: int((y == v).sum()) for k, v in dict(single_hot_spot=1, multi_hot_spot=2, bypass=4, module_open_circuit=8, normal=0).items()},
           "classifier_alone": M.binary_report(p, fault, thr)}
    a = p >= .5
    out["classifier_alone"]["recall_by_frame"] = rate_with_range(r, a, fault)
    out["classifier_alone"]["false_alarm_by_frame"] = rate_with_range(r, a, ~fault)
    f = r["found"]
    out["neighbour_check_alone"] = {"recall": rate_with_range(r, f, fault), "false_alarm_rate": rate_with_range(r, f, ~fault),
                                    "recall_per_label": {k: M.share(int((f & (y == v)).sum()), int((y == v).sum()))
                                                         for k, v in dict(single_hot_spot=1, multi_hot_spot=2, bypass=4, module_open_circuit=8).items() if (y == v).any()}}
    st = r["status"]
    sure = (st == "normal") | ((st == "fault") & ~r["review"])
    right = np.where(st == "normal", ~fault, fault)
    flagged = st != "normal"
    tpr, fpr = flagged[fault].mean(), flagged[~fault].mean()
    w = {}
    for q in (.01, .02):
        wf, wn = q / fault.sum(), (1 - q) / (~fault).sum()
        wt = np.where(fault, wf, wn)
        w[f"at_{q:.0%}_faults"] = {"decided": round(float(wt[sure].sum()), 4),
                                   "accuracy_of_decided": round(float((wt * right)[sure].sum() / max(wt[sure].sum(), 1e-12)), 5),
                                   **{k: v for k, v in M.at_rate(tpr, fpr, q).items() if k != "accuracy"}}
    out["tool"] = {"faults_flagged": rate_with_range(r, flagged, fault), "normals_flagged": rate_with_range(r, flagged, ~fault),
                   "decided_without_a_person": M.share(int(sure.sum()), len(y)),
                   "accuracy_of_decided": M.share(int((right & sure).sum()), int(sure.sum())),
                   "accuracy_of_decided_by_frame": by_frame(r, lambda i: right[i][sure[i]].mean() if sure[i].any() else None),
                   "called_normal_but_labelled_faulty": int(((st == "normal") & fault).sum()), **w}
    steps = {}
    for name, lo, hi in (("below 3 K", -99, 3), ("3 to 10 K", 3, 10), ("10 K and more", 10, 1e9)):
        g = fault & (r["peak"] >= lo) & (r["peak"] < hi)
        steps[name] = {"classifier_at_0.5": M.share(int((a & g).sum()), int(g.sum())),
                       "neighbour_check": M.share(int((f & g).sum()), int(g.sum())),
                       "tool_flags_it": M.share(int((flagged & g).sum()), int(g.sum()))}
    out["recall_by_temperature_step"] = steps
    fam = {1: "cell", 2: "cell", 4: "substring", 8: "module"}
    j = (st == "fault") & fault & np.isin(y, list(fam))
    ok = np.array([FAMILY.get(k) == fam.get(int(v)) for k, v in zip(r["kind"], y)])
    out["tool"]["right_fault_family_when_reported"] = M.share(int((ok & j).sum()), int(j.sum()))
    return out


def suas_report(path, model, thr):
    from PIL import Image
    z = zipfile.ZipFile(path)
    x, c = [], []
    for n in sorted(z.namelist()):
        if n.endswith(".jpg"):
            x.append(straighten(np.asarray(Image.open(io.BytesIO(z.read(n))))))
            c.append(int(n.split("/")[-2]))
    x, c = np.stack(x), np.array(c)
    p = model(to_grey(x, np.median(x, axis=(1, 2)), nb.noise_unit(x)))
    fault, pf = c != 8, 1 - p[:, 0]
    keep = c != 4
    return {"crops": len(c),
            "all": M.binary_report(pf, fault, thr),
            "without_evenly_hot_modules": M.binary_report(pf[keep], fault[keep], thr),
            "flagged_at_0.5_per_class": {SUAS_NAMES[k]: M.share(int((pf[c == k] >= .5).sum()), int((c == k).sum())) for k in sorted(SUAS_NAMES)}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--suas", help="zip of Zenodo 20860870")
    a.add_argument("--val-only", action="store_true", help="only validation data, for development")
    a = a.parse_args()
    work, model = Path(a.work), ThermalModel(a.model, threads=4)
    thr, thr_m = model.meta["thresholds"], model.meta["thresholds_mosaic"]
    res = {"model": model.meta["name"], "trained_on": model.meta["trained_on"], "thresholds": thr, "thresholds_mosaic": thr_m}

    def ism(x, y):
        p = model(x)
        f = y > 0
        return {**M.binary_report(1 - p[:, 0], f, thr), "calibration_error": M.calibration_error(1 - p[:, 0], f),
                "classes": M.class_report(p, y, model.classes)}
    d = np.load(work / "val_all.npz")
    q = d["src"] == "ism"
    res["ism_validation"] = ism(d["x"][q].astype("f4"), d["y"][q])
    tn = work / "vn_TN19.npz"
    if tn.exists():
        d = dict(np.load(tn))
        res["tn19_validation"] = site_report(frames_report(d, model, d["split"] == "val"), thr_m)
    if not a.val_only:
        d2 = np.load(work / "test.npz")
        res["ism_test"] = ism(d2["x"].astype("f4"), d2["y"])
        if tn.exists():
            res["tn19_test"] = site_report(frames_report(d, model, d["split"] == "test"), thr_m)
        parts = []
        for farm in ("TT", "BIM2", "TNDL"):
            f = work / f"vn_{farm}.npz"
            if f.exists():
                d = dict(np.load(f))
                r = frames_report(d, model, np.ones(len(d["y"]), bool))
                res[f"new_plant_{farm}"] = site_report(r, thr_m)
                r["frame"] = r["frame"] + 100000 * len(parts)
                parts.append(r)
        if parts:
            res["new_plants_together"] = site_report({k: np.concatenate([r[k] for r in parts]) for k in parts[0]}, thr_m)
        if a.suas:
            res["other_source_suas"] = suas_report(a.suas, model, thr)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
