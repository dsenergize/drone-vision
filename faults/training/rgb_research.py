"""RESEARCH ONLY: how well do web photos of panels teach RGB faults?

Faulty_solar_panel and a clean/dirty set, both as re-uploaded on Hugging Face by
adityashirsatrao007/solar-dust-datasets-raw. No licence is stated and the photos
were collected from the web, so nothing trained here may be shipped. Frozen
ImageNet features (timm mobilenetv3_large_100, Apache 2.0) and a linear layer.

  python -m faults.training.rgb_research --data FOLDER --out rgb.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from faults.training import metrics as M

NAMES = ["Clean", "Bird-drop", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]


def small(im):
    """Fingerprint for near duplicates: 16x16 grey, zero mean, unit length."""
    a = np.asarray(im.convert("L").resize((16, 16)), "f4").ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    torch.set_num_threads(2)
    net = timm.create_model("mobilenetv3_large_100.ra_in1k", pretrained=True, num_classes=0).eval()
    root, F, S, Y, D, seen = Path(a.data), [], [], [], [], set()
    items = [(f, NAMES.index(c), 2) for c in NAMES for f in sorted((root / "dataset2/Faulty_solar_panel" / c).rglob("*"))]
    items += [(f, k, 1) for c, k in (("clean", 0), ("dirty", 2)) for f in sorted((root / "dataset1/dataset" / c).rglob("*"))]
    mean, std = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
    exact = 0
    for f, y, d in items:
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        b = f.read_bytes()
        h = hashlib.sha256(b).digest()
        if h in seen:
            exact += 1
            continue
        seen.add(h)
        try:
            im = Image.open(f)
            im.draft("RGB", (512, 512))
            im = im.convert("RGB")
        except OSError:
            continue
        x = (torch.from_numpy(np.asarray(im.resize((224, 224)), "f4") / 255).permute(2, 0, 1) - mean) / std
        with torch.inference_mode():
            F.append(net(torch.stack([x, x.flip(2)])).mean(0).numpy())
        S.append(small(im)); Y.append(y); D.append(d)
    F, S, Y, D = np.array(F), np.array(S), np.array(Y), np.array(D)
    # near duplicates share a group, across both sets
    g = np.arange(len(F))
    C = S @ S.T
    for i, j in zip(*np.nonzero(np.triu(C > .95, 1))):
        g[g == g[j]] = g[i]
    rng = np.random.default_rng(0)
    fold = dict(zip(np.unique(g), rng.integers(0, 5, len(np.unique(g)))))
    fold = np.array([fold[k] for k in g])
    shared = set(g[D == 1]) & set(g[D == 2])

    def fit(q, classes):
        X = torch.from_numpy((F[q] - F[q].mean(0)) / (F[q].std(0) + 1e-3))
        t = torch.from_numpy(np.searchsorted(classes, Y[q]))
        w = torch.zeros(X.shape[1], len(classes), requires_grad=True)
        b = torch.zeros(len(classes), requires_grad=True)
        cw = 1 / torch.bincount(t, minlength=len(classes)).float()
        o = torch.optim.LBFGS([w, b], max_iter=200)

        def step():
            o.zero_grad()
            loss = torch.nn.functional.cross_entropy(X @ w + b, t, weight=cw) + 3e-3 * (w ** 2).sum()
            loss.backward()
            return loss
        o.step(step)
        m, s = F[q].mean(0), F[q].std(0) + 1e-3
        return lambda Z: (((Z - m) / s) @ w.detach().numpy() + b.detach().numpy())
    two = np.nonzero(D == 2)[0]
    pred = np.zeros(len(F), int)
    for k in range(5):
        pred[two[fold[two] == k]] = fit(two[fold[two] != k], np.arange(6))(F[two[fold[two] == k]]).argmax(1)
    P = np.eye(6)[pred[two]]
    res = {"status": "research only, not shipped", "exact_duplicates_removed": exact,
           "photos": {"Faulty_solar_panel": len(two), "clean_dirty": int((D == 1).sum())},
           "near_duplicate_groups_in_both_sets": len(shared),
           "same_source_5_fold": M.class_report(P, Y[two], NAMES)}
    # other source: train Clean/Dusty on one, test clean/dirty on the other
    q = two[np.isin(Y[two], (0, 2))]
    o = np.nonzero((D == 1) & ~np.isin(g, list(shared)))[0]
    dirty = fit(q, np.array([0, 2]))(F[o]).argmax(1) == 1
    res["other_source_clean_vs_dirty"] = {"dirty_found": M.share(int((dirty & (Y[o] == 2)).sum()), int((Y[o] == 2).sum())),
                                          "clean_called_dirty": M.share(int((dirty & (Y[o] == 0)).sum()), int((Y[o] == 0).sum()))}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
