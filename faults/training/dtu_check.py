"""Check the finished model on modules whose defects were confirmed electrically.

DTU PV plant, drone infrared (CC BY 4.0), doi 10.11583/DTU.29665346.v1: 43 modules
with electroluminescence images or IV curves, 12 to 16 thermal images each. The set
holds NO healthy module, so it shows what is caught and nothing about false alarms.
Never used for training or for choosing limits.

  python -m faults.training.dtu_check --data "extracted/IRT DATASET" --model faults/models/open-thermal.onnx --out dtu.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from faults import neighbours as nb
from faults.__main__ import straighten
from faults.decide import decide
from faults.model import ThermalModel, to_grey
from faults.training.metrics import share


def read(root):
    out = []
    for f in sorted(Path(root).glob("*/Module */IRT/*.raw")):
        a = np.fromfile(f, "<f4")
        if a.size != 605 * 363 or not np.isfinite(a).all():
            print("skipped", f.name)
            continue
        height = int(re.search(r"_(\d+)m", f.name)[1])
        sun = re.search(r"(?:^|_)(200|600|800|abv800)(?=_|\.)", f.name)[1]
        table = re.match(r"T\d+", f.name)
        out.append(dict(group=f.parts[-4], module=f"{f.parts[-4]}/{f.parts[-3]}", height=height, sun=sun,
                        table=table[0] if table else None, crop=straighten(a.reshape(605, 363))))
    return out


def per_module(items, hit):
    """A module counts as caught when most of its images are."""
    m = defaultdict(list)
    for i, h in zip(items, hit):
        m[i["module"]].append(bool(h))
    return {k: float(np.mean(v)) for k, v in m.items()}


def table(items, hit, key):
    res = {}
    for g in sorted({i[key] for i in items}, key=str):
        q = [(i, h) for i, h in zip(items, hit) if i[key] == g]
        r = per_module([i for i, _ in q], [h for _, h in q])
        res[str(g)] = dict(images=share(sum(bool(h) for _, h in q), len(q)), modules=share(sum(v > .5 for v in r.values()), len(r)))
    r = per_module(items, hit)
    res["all"] = dict(images=share(int(sum(map(bool, hit))), len(hit)), modules=share(sum(v > .5 for v in r.values()), len(r)))
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    model = ThermalModel(a.model, threads=4)
    d = read(a.data)
    x = np.stack([i["crop"] for i in d])

    # 1. the tool's single-image mode, exactly as --crops runs it
    noise = nb.noise_unit(x)
    p = model(to_grey(x, np.median(x, axis=(1, 2)), noise))
    single = [decide(q, model, None, 0, {}, .02, crops_only=True) for q in p]
    # how warm the warmest patch is against the rest of its own module, K
    s = np.stack([nb._smooth(c)[4:-2, 2:-2] for c in x])            # top rows hold the junction box
    step = s.max((1, 2)) - np.median(s, axis=(1, 2))

    res = dict(modules=len({i["module"] for i in d}), images=len(d), healthy_modules=0, model=model.meta["name"], single_images={})
    r = res["single_images"]
    flagged, sure = [k.status != "normal" for k in single], [k.status == "fault" and not k.needs_review for k in single]
    r["flagged"], r["automatic_fault"] = table(d, flagged, "group"), table(d, sure, "group")
    r["called_normal"] = table(d, [not f for f in flagged], "group")["all"]
    r["flagged_by_sunlight"], r["flagged_by_height"] = table(d, flagged, "sun"), table(d, flagged, "height")
    r["types"] = {g: dict(Counter(k.fault_type or "normal" for i, k in zip(d, single) if i["group"] == g).most_common(4)) for g in sorted({i["group"] for i in d})}
    r["fault_probability_median"] = {g: round(float(np.median([1 - q[0] for i, q in zip(d, p) if i["group"] == g])), 3) for g in sorted({i["group"] for i in d})}

    # 2. neighbour check: modules of one table, same flight height and sunlight
    box = defaultdict(list)
    for n, i in enumerate(d):
        if i["table"]:
            box[i["table"], i["height"], i["sun"]].append(n)
    items, seen, tool, found_type = [], [], [], []
    for key, j in box.items():
        if len(j) < nb.MIN_NEIGHBOURS + 1:
            continue
        n = len(j)
        f, ref, used = nb.compare(x[j], np.ones(n, bool), ["t"] * n, [0] * n, list(range(n)), np.stack([np.arange(n), np.zeros(n)], 1).astype(float))
        q = model(to_grey(x[j], np.where(np.isfinite(ref), ref, np.median(x[j], axis=(1, 2))), nb.noise_unit(x[j])))
        for k in range(n):
            e = decide(q[k], model, f[k], used[k], {}, .02)
            items.append(d[j[k]]); seen.append(f[k] is not None); tool.append(e.status != "normal")
            found_type.append(f[k].fault_type if f[k] else "nothing")
    if items:
        good = [i["sun"] != "200" for i in items]
        res["with_neighbours"] = dict(tables=sorted({i["table"] for i in items}), neighbour_check=table(items, seen, "group"), whole_tool=table(items, tool, "group"),
                                      neighbour_check_600_and_more=table([i for i, g in zip(items, good) if g], [h for h, g in zip(seen, good) if g], "group"),
                                      whole_tool_600_and_more=table([i for i, g in zip(items, good) if g], [h for h, g in zip(tool, good) if g], "group"),
                                      types=dict(Counter(found_type)))
    # 3. does a flag follow the heat?
    r["flagged_by_step"] = {n: share(sum(f for f, t in zip(flagged, step) if lo <= t < hi), int(sum(lo <= t < hi for t in step)))
                            for n, lo, hi in (("below 3 K", -99, 3), ("3 to 10 K", 3, 10), ("10 K and more", 10, 1e9))}
    r["step_median_by_group"] = {g: round(float(np.median([t for i, t in zip(d, step) if i["group"] == g and i["sun"] != "200"])), 1) for g in sorted({i["group"] for i in d})}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
