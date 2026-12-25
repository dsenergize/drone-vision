"""Export a checkpoint to ONNX: python training/export.py RUN/last.pt models/panels.onnx"""
import sys

import torch

from model import PanelNet

net = PanelNet()
net.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)["ema"])
net.eval()


class Wrapped(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        y = self.n(x)
        return torch.cat([y[:, :2].sigmoid(), y[:, 2:]], 1)


torch.onnx.export(Wrapped(net), torch.zeros(1, 3, 512, 512), sys.argv[2], input_names=["image"], output_names=["out"],
                  dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "out": {0: "n", 2: "h", 3: "w"}}, opset_version=17, dynamo=False)
print("wrote", sys.argv[2])
