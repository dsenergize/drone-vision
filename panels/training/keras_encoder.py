"""Convert the official Keras MobileNetV3-Large ImageNet weights (Apache-2.0) to torchvision naming.

curl -O https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v3/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5
python training/keras_encoder.py FILE.h5 encoder.pth
"""
import re
import sys

import h5py
import torch
from torchvision.models import mobilenet_v3_large


def main(src, dst):
    f = h5py.File(src, "r")
    convs, bns = {}, {}

    def visit(name, d):
        if isinstance(d, h5py.Dataset):
            path, leaf = name.rsplit("/", 1)
            path = path[:len(path) // 2]                  # the layer path is stored twice
            (bns if path.endswith("BatchNorm") else convs).setdefault(path, {})[leaf.split(":")[0]] = d[()]
    f.visititems(visit)

    parts = ["expand", "depthwise", "squeeze_excite/Conv", "squeeze_excite/Conv_1", "project"]

    def order(item):
        n = item[0].replace("/BatchNorm", "")
        if n in ("Conv", "Conv_1"):
            return (-1 if n == "Conv" else 99), 0
        block, part = n.split("/", 1)
        return int((re.findall(r"\d+$", block) or [0])[0]), parts.index(part)
    convs, bns = sorted(convs.items(), key=order), sorted(bns.items(), key=order)
    net = mobilenet_v3_large(weights=None)
    tc = [(n, m) for n, m in net.features.named_modules() if isinstance(m, torch.nn.Conv2d)]
    tb = [(n, m) for n, m in net.features.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert (len(convs), len(bns)) == (len(tc), len(tb))
    with torch.no_grad():
        for (kn, k), (tn, t) in zip(convs, tc):
            w = k.get("depthwise_kernel", k.get("kernel"))
            w = torch.from_numpy(w).permute((2, 3, 0, 1) if "depthwise" in kn else (3, 2, 0, 1))
            assert w.shape == t.weight.shape, (kn, tn, w.shape, t.weight.shape)
            t.weight.copy_(w)
            if t.bias is not None:
                t.bias.copy_(torch.from_numpy(k["bias"]))
        for (kn, k), (tn, t) in zip(bns, tb):
            assert t.weight.shape[0] == len(k["gamma"]), (kn, tn)
            for a, b in (("weight", "gamma"), ("bias", "beta"), ("running_mean", "moving_mean"), ("running_var", "moving_variance")):
                getattr(t, a).copy_(torch.from_numpy(k[b]))
    torch.save(net.state_dict(), dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
