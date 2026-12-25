"""Join trained networks into one ONNX file, calibrate it and choose its limits.

Everything here uses validation data only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from data import CLASSES  # noqa: E402
from nets import Normalise  # noqa: E402
from train import build  # noqa: E402


class Joined(torch.nn.Module):
    """Average of the networks over four mirrored views, then class probabilities."""

    def __init__(self, nets, temperature=1.0, views=4):
        super().__init__()
        self.nets, self.views = torch.nn.ModuleList(nets), views
        self.register_buffer("t", torch.tensor(float(temperature)))

    def logits(self, x):
        flips = [[], [3], [2], [2, 3]][: self.views]
        logp = [torch.log_softmax(n(x.flip(f) if f else x), 1) for n in self.nets for f in flips]
        return torch.stack(logp).mean(0)

    def forward(self, x):
        return torch.softmax(self.logits(x) / self.t, 1)


def load_nets(dirs):
    out = []
    for d in map(Path, dirs):
        cfg = json.loads((d / "config.json").read_text())
        n = torch.nn.Sequential(Normalise(cfg["norm"]), build(cfg, pretrained=False))
        n.load_state_dict(torch.load(d / "final.pt", weights_only=True))
        out.append(n.eval())
    return out


@torch.inference_mode()
def run_logits(j, x):
    x = torch.from_numpy(np.asarray(x, "f4"))[:, None]
    return torch.cat([j.logits(x[i:i + 500]) for i in range(0, len(x), 500)]).numpy()


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True)
    a.add_argument("--runs", nargs="+", required=True, help="run folders inside WORK")
    a.add_argument("--name", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--data", nargs="+", required=True, help="training sources, for the record")
    a = a.parse_args()
    torch.set_num_threads(4)
    j = Joined(load_nets([Path(a.work) / r for r in a.runs])).eval()
    d = np.load(Path(a.work) / "val_all.npz")
    x, y, src = d["x"], d["y"], d["src"]
    z = run_logits(j, x)
    # Every source counts the same, whatever its size, and normal and faulty panels count half each.
    t = float(np.exp(np.mean([np.log(M.fit_temperature(z[src == s], y[src == s])) for s in np.unique(src)])))
    j.t.fill_(t)
    p = softmax(z / t)
    pf, fault = 1 - p[:, 0], y > 0
    main_src = src == "ism"
    low, high = M.selective_thresholds(pf[main_src], fault[main_src])
    rest = p.copy()
    rest[:, 0] = 0
    sure = rest.max(1) / np.maximum(rest.sum(1), 1e-9)
    q = main_src & fault & (pf >= high)
    good = rest.argmax(1) == y
    order = np.argsort(-sure[q])
    acc = np.cumsum(good[q][order]) / np.arange(1, q.sum() + 1)
    k = np.nonzero(acc >= .95)[0]
    type_above = float(sure[q][order][k.max()]) if len(k) else 1.01
    tn = src == "tn19"
    # the tool sees whole mosaics, so all normal panels of the TN19 validation frames count here
    lo2, hi2 = M.mosaic_thresholds(pf[tn], fault[tn])
    meta = dict(name=a.name, classes=CLASSES, input="crops: float32 (N,1,40,24), long side vertical, any grey scale",
                trained_on=a.data, trained_fault_rate=.5, temperature=t,
                thresholds=dict(normal_below=low, fault_above=high, type_above=type_above,
                                recall995=M.recall_threshold(pf[main_src], fault[main_src])),
                thresholds_mosaic=dict(normal_below=lo2, fault_above=hi2, type_above=type_above,
                                       recall995=M.recall_threshold(pf[tn], fault[tn])),
                thresholds_chosen_on=dict(thresholds="validation part of InfraredSolarModules",
                                          thresholds_mosaic="validation frames of plant TN19, for a 2% fault rate"), networks=len(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.name}.onnx"
    torch.onnx.export(j, (torch.zeros(2, 1, 40, 24),), str(f), input_names=["crops"], output_names=["probs"],
                      dynamic_axes={"crops": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    (out / f"{a.name}.json").write_text(json.dumps(meta, indent=1))
    import onnxruntime as ort
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    got = s.run(None, {"crops": x[:64, None].astype("f4")})[0]
    diff = float(np.abs(got - p[:64]).max())
    print(json.dumps(dict(size_mb=round(f.stat().st_size / 1e6, 2), max_difference_to_torch=diff, crops=meta["thresholds"], mosaic=meta["thresholds_mosaic"], temperature=t)))
    if diff > 1e-3:
        raise SystemExit("the ONNX file does not match the network")


if __name__ == "__main__":
    main()
