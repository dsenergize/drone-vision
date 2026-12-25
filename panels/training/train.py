"""Train PanelNet on the CPU (or a GPU if there is one). Resumes from <out>/last.pt.

python training/train.py --out RUN --data DIR:WEIGHT [--data DIR:WEIGHT ...] --steps N [--init enc.pth|run/last.pt]
"""
import argparse
import json
import math
import os
import time

import torch

from data import Tiles
from model import PanelNet, load_encoder, loss_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", action="append", required=True, help="folder[:weight]")
    ap.add_argument("--split", help="JSON {folder name: [item names]} limiting a folder to training items")
    ap.add_argument("--init")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--stop-after", type=int, help="stop at this step, keeping the schedule (for timing)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = PanelNet()
    if a.init:
        s = torch.load(a.init, map_location="cpu", weights_only=True)
        net.load_state_dict(s["ema"]) if "ema" in s else load_encoder(net, s)
    net = net.to(dev).to(memory_format=torch.channels_last).train()
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    enc = [p for n, p in net.named_parameters() if n[0] == "e"]
    dec = [p for n, p in net.named_parameters() if n[0] != "e"]
    opt = torch.optim.AdamW([{"params": enc, "k": 0.5 if a.init else 1.0}, {"params": dec, "k": 1.0}], lr=a.lr, weight_decay=1e-2)
    step, last = 0, os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=True)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); ema, step = s["ema"], s["step"]
        print("resumed at", step, flush=True)
    if step >= min(a.steps, a.stop_after or a.steps):
        print("nothing left to do"); return
    folders, weights = zip(*[(d.rsplit(":", 1) + ["1"])[:2] for d in a.data])
    names = {f: set(v) for f, v in json.load(open(a.split)).items()} if a.split else None
    ds = Tiles(folders, a.size, (a.steps - step) * a.batch, seed=step, names=names, weights=[float(w) for w in weights])
    dl = torch.utils.data.DataLoader(ds, a.batch, num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    t0, run = time.time(), {}

    def save():
        torch.save({"net": net.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step}, last + ".tmp")
        os.replace(last + ".tmp", last)

    for x, t in dl:
        lr = a.lr * min(1, (step + 1) / 200) * (0.02 + 0.98 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        for g in opt.param_groups:
            g["lr"] = lr * g["k"]
        x = x.to(dev, memory_format=torch.channels_last)
        with torch.autocast(dev, dtype=torch.bfloat16):
            y = net(x)
        loss, parts = loss_fn(y, {k: v.to(dev) for k, v in t.items()})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        step += 1
        d = min(0.998, (1 + step) / (10 + step))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        for k, v in {**parts, "loss": loss.item()}.items():
            run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if step % 50 == 0:
            print(f"{step} {(time.time() - t0) / 50:.2f}s/step " + " ".join(f"{k}={v:.4f}" for k, v in run.items()), flush=True)
            t0 = time.time()
        if step % 250 == 0 or step == a.steps or step == a.stop_after:
            save()
        if step == a.stop_after:
            break
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
