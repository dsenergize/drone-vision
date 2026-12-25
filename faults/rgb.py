"""RGB: a comparison with neighbouring panels. There is no trained RGB model.

It can say "this panel looks different" or "there is something green on it".
It does not name snail trails, cracks, droppings, soiling or discolouration,
because no measured detector for them exists here. Every result needs a person.
"""
from __future__ import annotations

import numpy as np

from .neighbours import EDGE, MAX_NEIGHBOURS, MIN_NEIGHBOURS

FEATURES = ("lightness", "red_green", "yellow_blue", "texture", "bright_share", "green_share")


def features(crops):
    """crops: (N, 3, H, W) in 0-255. Returns (N, 6)."""
    c = crops[:, :, EDGE:-EDGE, EDGE:-EDGE].reshape(len(crops), 3, -1)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    light = c.mean(1)
    med = np.median(light, axis=1, keepdims=True)
    total = c.sum(1) + 1e-3
    green = ((2 * g - r - b) / total > 0.10) & (g > 40)
    return np.stack([med[:, 0], np.median(r - g, axis=1), np.median((r + g) / 2 - b, axis=1),
                     1.4826 * np.median(np.abs(light - med), axis=1),
                     (light > med + 50).mean(1), green.mean(1)], 1).astype("f4")


FLOOR = np.array([10, 5, 6, 3, 0.03, 0.03], "f4")      # smallest spread treated as real


def compare(feat, ok, tables, xy):
    """Returns per panel None or (fault_type, strength in robust deviations)."""
    out = [None] * len(feat)
    groups = {}
    for i in np.nonzero(ok)[0]:
        groups.setdefault(tables[i], []).append(i)
    for idx in groups.values():
        idx = np.array(idx)
        for i in idx:
            o = idx[idx != i]
            if len(o) < MIN_NEIGHBOURS:
                continue
            if len(o) > MAX_NEIGHBOURS:
                o = o[np.argsort(((xy[o] - xy[i]) ** 2).sum(1), kind="stable")[:MAX_NEIGHBOURS]]
            m = np.median(feat[o], axis=0)
            s = np.maximum(1.4826 * np.median(np.abs(feat[o] - m), axis=0), FLOOR)
            z = (feat[i] - m) / s
            if feat[i, 5] > 0.10 and z[5] > 3:
                out[i] = ("vegetation", float(z[5]))
            elif np.abs(z[:5]).max() > 6:
                out[i] = ("visual_anomaly", float(np.abs(z[:5]).max()))
    return out
