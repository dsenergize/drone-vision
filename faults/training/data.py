"""InfraredSolarModules: download, audit, and a leak-free split.

The crops carry no site or flight information. File numbers are the only
trace of it: inside a class, neighbouring numbers look alike (brightness
correlation about 0.4 at distance 1, about 0 at distance 20), so they often
come from the same flight. We therefore split by contiguous blocks of file
numbers, keep near duplicates together, and drop training images next to a
validation or test block.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

URL = ("https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/"
       "master/2020-02-14_InfraredSolarModules.zip")
SHA256 = "b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e"
CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Diode",
           "Diode-Multi", "Hot-Spot", "Hot-Spot-Multi", "Offline-Module",
           "Shadowing", "Soiling", "Vegetation"]
BLOCK = 50          # file numbers per block
GUARD = 5           # training images this close to a held-out block are dropped
NEAR = 0.99         # correlation above which two crops count as near duplicates
SPLIT_SEED = 20261225


def load(data_dir: Path):
    """Return images (N,40,24) uint8, labels, file numbers. Reads the zip in memory."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "ism.zip"
    if not zpath.exists():
        tmp = zpath.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(zpath)
    raw = zpath.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{zpath}: sha256 {digest} is not the audited file")
    z = zipfile.ZipFile(io.BytesIO(raw))
    meta = json.loads(z.read("InfraredSolarModules/module_metadata.json"))
    ids = np.array(sorted(int(i) for i in meta))
    x = np.stack([np.asarray(Image.open(io.BytesIO(
        z.read(f"InfraredSolarModules/images/{i}.jpg"))).convert("L")) for i in ids])
    y = np.array([CLASSES.index(meta[str(i)]["anomaly_class"]) for i in ids])
    return x, y, ids


def _unit(a):
    a = a.reshape(len(a), -1).astype("f4")
    a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)


def near_pairs(x, thr=NEAR):
    """Pairs (i<j) whose crops correlate above thr, also under flips."""
    f = _unit(x)
    out = set()
    for a in (x, x[:, :, ::-1], x[:, ::-1], x[:, ::-1, ::-1]):
        g = _unit(a)
        for s in range(0, len(f), 1000):
            i, j = np.nonzero(f[s:s + 1000] @ g.T > thr)
            i = i + s
            out.update((int(p), int(q)) for p, q in zip(i, j) if p < q)
    return sorted(out)


def audit_and_split(x, y, ids):
    n = len(x)
    exact = collections.defaultdict(list)
    for k in range(n):
        exact[x[k].tobytes()].append(k)
    dup = [v for v in exact.values() if len(v) > 1]
    conflict = [v for v in dup if len(set(y[v])) > 1]
    drop = np.zeros(n, bool)
    for v in dup:
        drop[v if len(set(y[v])) > 1 else v[1:]] = True

    # blocks of consecutive file numbers inside each class
    blocks = np.zeros(n, int)
    for c in range(len(CLASSES)):
        q = np.where(y == c)[0]
        k = (ids[q] - ids[q].min()) // BLOCK
        last = max(1, int(round((ids[q].max() - ids[q].min() + 1) / BLOCK))) - 1
        blocks[q] = c * 10000 + np.minimum(k, last)   # short tail joins the last block

    pairs = near_pairs(x)
    # Merging whole blocks through every near pair would chain most of the set
    # together, so blocks are assigned first and near duplicates of held-out
    # images are then removed from the smaller-priority side.
    rng = np.random.default_rng(SPLIT_SEED)
    split = np.full(n, "train", dtype="<U5")
    for c in range(len(CLASSES)):
        b = np.unique(blocks[y == c])
        rng.shuffle(b)
        k = max(1, round(0.15 * len(b)))
        split[np.isin(blocks, b[:k])] = "test"
        split[np.isin(blocks, b[k:2 * k])] = "val"
    split[drop] = "drop"
    n_guard = 0
    for c in range(len(CLASSES)):
        q = np.where(y == c)[0]
        held = np.isin(split[q], ["test", "val"])
        near_held = np.convolve(held, np.ones(2 * GUARD + 1), "same") > 0
        g = q[near_held & (split[q] == "train")]
        split[g] = "drop"
        n_guard += len(g)
    n_near = 0
    rank = {"test": 2, "val": 1, "train": 0}
    for i, j in pairs:
        a, b = split[i], split[j]
        if "drop" in (a, b) or a == b:
            continue
        split[i if rank[a] < rank[b] else j] = "drop"
        n_near += 1
    report = {
        "images": int(n),
        "class_counts": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)},
        "exact_duplicate_groups": len(dup),
        "exact_duplicate_groups_with_conflicting_labels": len(conflict),
        "conflicting_label_pairs": [[CLASSES[y[k]] for k in v] for v in conflict],
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_pairs_with_different_labels": int(sum(y[i] != y[j] for i, j in pairs)),
        "dropped_as_duplicate": int(drop.sum()),
        "dropped_as_guard": int(n_guard),
        "dropped_as_near_duplicate_across_splits": int(n_near),
        "split_counts": {s: {c: int(((split == s) & (y == k)).sum())
                             for k, c in enumerate(CLASSES)}
                         for s in ("train", "val", "test", "drop")},
    }
    return split, report


def prepare(data_dir: Path, work_dir: Path):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    f = work_dir / "split.npz"
    if not f.exists():
        x, y, ids = load(data_dir)
        split, report = audit_and_split(x, y, ids)
        (work_dir / "audit.json").write_text(json.dumps(report, indent=1))
        tr = np.isin(split, ["train", "val"])
        # The test part goes to its own file. Training code never opens it.
        np.savez_compressed(work_dir / "test.npz", x=x[split == "test"],
                            y=y[split == "test"], ids=ids[split == "test"])
        np.savez_compressed(f, x=x[tr], y=y[tr], ids=ids[tr], split=split[tr])
    return np.load(f)


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", required=True)
    a = a.parse_args()
    prepare(a.data, a.work)
    print((Path(a.work) / "audit.json").read_text())
