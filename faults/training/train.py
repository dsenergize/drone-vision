"""Train one configuration. Never opens test.npz.

  python faults/training/train.py --work WORK --config small --seed 0
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nets import Baseline, Lite0, Normalise, SmallRes  # noqa: E402

SMALL = dict(net="small", w=32, epochs=45, lr=3e-3, aug=True, gain=0.2, smooth=0.05, balance=0.5, mixup=0.2, bs=128, sources=["ism"])
CONFIGS = {
    # on InfraredSolarModules only
    "baseline": dict(net="baseline", norm="fixed", epochs=25, lr=1e-3, aug=False, smooth=0.0, balance=0.0, mixup=0.0, bs=128, sources=["ism"]),
    "small": dict(SMALL, norm="fixed"),
    "small_median": dict(SMALL, norm="median"),
    "small_robust": dict(SMALL, norm="robust", gain=0.5),
    # the two tracks
    "open": dict(SMALL, norm="robust", gain=0.5, epochs=36, sources=["ism", "tn19"]),
    "research": dict(SMALL, norm="robust", gain=0.5, epochs=36, sources=["ism", "tn19", "pvf10"]),
    # ImageNet start, slower
    "lite0": dict(net="lite0", norm="robust", gain=0.5, epochs=14, lr=1e-3, aug=True, smooth=0.05, balance=0.5, mixup=0.2, bs=64, sources=["ism", "tn19"]),
}


def build(cfg, pretrained=True):
    if cfg["net"] == "baseline":
        return Baseline()
    if cfg["net"] == "small":
        return SmallRes(w=cfg["w"])
    return Lite0(pretrained=pretrained)


def augment(x, gain_sd=0.2, top=255.0):
    n = len(x)
    for dim in (2, 3):
        m = torch.rand(n) < 0.5
        x[m] = x[m].flip(dim)
    # shift up to 2 px, as a badly placed panel outline would
    x = F.pad(x, (2, 2, 2, 2), mode="replicate")
    dy, dx = torch.randint(0, 5, (2, n))
    r, c = torch.arange(40)[None] + dy[:, None], torch.arange(24)[None] + dx[:, None]
    x = x[torch.arange(n)[:, None, None], 0, r[:, :, None], c[:, None, :]][:, None]
    mean = x.mean((2, 3), keepdim=True)
    gain = torch.exp(torch.randn(n, 1, 1, 1) * gain_sd)
    x = (x - mean) * gain + mean + torch.randn(n, 1, 1, 1) * 10
    return (x + torch.randn_like(x) * 2 * torch.rand(n, 1, 1, 1)).clamp(0, top)


def predict(model, x):
    model.eval()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        return torch.cat([model(x[i:i + 500]).float() for i in range(0, len(x), 500)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--config", required=True, choices=CONFIGS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int)
    p.add_argument("--time-only", action="store_true", help="time 20 steps and stop")
    a = p.parse_args()
    cfg = dict(CONFIGS[a.config])
    if a.epochs:
        cfg["epochs"] = a.epochs
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    d, v = np.load(Path(a.work) / "train_all.npz"), np.load(Path(a.work) / "val_all.npz")
    keep, vkeep = np.isin(d["src"], cfg["sources"]), v["src"] == "ism"
    if missing := set(cfg["sources"]) - set(np.unique(d["src"])):
        raise SystemExit(f"train_all.npz lacks {missing}; run sources.py with that dataset")
    top = 255.0 if cfg["sources"] == ["ism"] else 2000.0
    xt = torch.from_numpy(d["x"][keep].astype("f4"))[:, None]
    yt = torch.from_numpy(d["y"][keep]).long()
    xv = torch.from_numpy(v["x"][vkeep].astype("f4"))[:, None]
    yv = torch.from_numpy(v["y"][vkeep]).long()
    model = torch.nn.Sequential(Normalise(cfg["norm"]), build(cfg)).to(memory_format=torch.channels_last)
    decay = [q for q in model.parameters() if q.ndim > 1]
    rest = [q for q in model.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": rest, "weight_decay": 0}], lr=cfg["lr"])
    ema = torch.optim.swa_utils.AveragedModel(model, avg_fn=lambda e, m, n: e + (m - e) * (1 - min(0.998, (1 + float(n)) / (10 + float(n)))) if e.is_floating_point() else m, use_buffers=True)
    freq = torch.bincount(yt, minlength=12).float()
    weight = (freq.mean() / freq) ** cfg["balance"]
    weight = weight / (weight * freq).sum() * freq.sum()
    steps = len(xt) // cfg["bs"]
    total = steps * cfg["epochs"]
    out = Path(a.work) / f"{a.config}_s{a.seed}"
    out.mkdir(exist_ok=True)
    ck, start = out / "last.pt", 0
    if ck.exists() and not a.time_only:
        s = torch.load(ck, weights_only=True)
        model.load_state_dict(s["m"]); ema.load_state_dict(s["e"]); opt.load_state_dict(s["o"])
        start = s["epoch"]
        torch.manual_seed(a.seed + 1000 * start)
    for ep in range(start, cfg["epochs"]):
        model.train()
        t, perm, loss_sum = time.time(), torch.randperm(len(xt)), 0.0
        for k in range(steps):
            it = ep * steps + k
            f = min(1, (it + 1) / (2 * steps)) * 0.5 * (1 + math.cos(math.pi * it / total))
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * f
            b = perm[k * cfg["bs"]:(k + 1) * cfg["bs"]]
            xb, yb = xt[b], yt[b]
            if cfg["aug"]:
                xb = augment(xb.clone(), cfg["gain"], top)
            lam, yb2 = 1.0, yb
            if cfg["mixup"]:
                lam = float(torch.distributions.Beta(cfg["mixup"], cfg["mixup"]).sample())
                j = torch.randperm(len(xb))
                xb, yb2 = lam * xb + (1 - lam) * xb[j], yb[j]
            with torch.autocast("cpu", torch.bfloat16):
                o = model(xb.contiguous(memory_format=torch.channels_last)).float()
            loss = sum(q * F.cross_entropy(o, t_, weight=weight, label_smoothing=cfg["smooth"])
                       for q, t_ in ((lam, yb), (1 - lam, yb2)) if q > 0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update_parameters(model)
            loss_sum += loss.item()
            if a.time_only and k == 20:
                print(f"{a.config}: {(time.time() - t) / 21 * steps:.1f} s per epoch at {a.threads} threads, "
                      f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f} M weights")
                return
        lv = predict(ema.module, xv)
        pv = lv.argmax(1)
        rec = [float((pv[yv == c] == c).float().mean()) for c in range(12)]
        row = dict(epoch=ep + 1, loss=round(loss_sum / steps, 4), acc12=round(float((pv == yv).float().mean()), 4),
                   macro_recall=round(float(np.mean(rec)), 4),
                   acc2=round(float(((pv > 0) == (yv > 0)).float().mean()), 4), raw=round(float((predict(model, xv).argmax(1) == yv).float().mean()), 4), sec=round(time.time() - t, 1))
        print(json.dumps(row), flush=True)
        with open(out / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        torch.save(dict(m=model.state_dict(), e=ema.state_dict(), o=opt.state_dict(), epoch=ep + 1), str(ck) + ".tmp")
        Path(str(ck) + ".tmp").rename(ck)
    torch.save(ema.module.state_dict(), out / "final.pt")
    np.save(out / "val_logits.npy", predict(ema.module, xv).numpy())
    (out / "config.json").write_text(json.dumps(dict(cfg, name=a.config, seed=a.seed)))


if __name__ == "__main__":
    main()
