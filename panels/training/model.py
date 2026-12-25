"""Small U-Net: MobileNetV3-Large encoder (cut at stride 16) and a light decoder.

Output at stride 2, 8 channels:
  0 centre heatmap logit   1 module mask logit   2,3 offset to the centre / 16 px
  4 log(long side / 40 px) 5 log(short side / 20 px)   6,7 cos and sin of twice the long-side angle
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_large

OUT = 8


def conv(i, o, d=1, groups=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, groups=groups, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class PanelNet(nn.Module):
    def __init__(self):
        super().__init__()
        f = mobilenet_v3_large(weights=None).features
        self.e1, self.e2, self.e3, self.e4 = f[:2], f[2:4], f[4:7], f[7:13]
        self.ctx = nn.Sequential(nn.Conv2d(112, 96, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
                                 conv(96, 96, 2), conv(96, 96, 4))
        self.d3 = conv(96 + 40, 64)
        self.d2 = conv(64 + 24, 48)
        self.d1 = nn.Sequential(conv(48 + 16, 40), conv(40, 40))
        self.head = nn.Conv2d(40, OUT, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.head.bias.data[0] = -4.0

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        c = self.e3(b)
        d = self.e4(c)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="bilinear", align_corners=False)
        y = self.ctx(d)
        y = self.d3(torch.cat([up(y), c], 1))
        y = self.d2(torch.cat([up(y), b], 1))
        y = self.d1(torch.cat([up(y), a], 1))
        return self.head(y)


def load_encoder(net, state):
    """Copy ImageNet MobileNetV3-Large weights (torchvision naming) into the encoder."""
    ref = mobilenet_v3_large(weights=None)
    ref.load_state_dict(state)
    f = ref.features
    for dst, src in ((net.e1, f[:2]), (net.e2, f[2:4]), (net.e3, f[4:7]), (net.e4, f[7:13])):
        dst.load_state_dict(src.state_dict())


def loss_fn(out, tgt):
    hm, mask, reg, wreg, ign = tgt["hm"], tgt["mask"], tgt["reg"], tgt["w"], tgt["ignore"]
    out = out.float()
    keep = 1 - ign
    p = out[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5)
    pos = (hm > 0.99).float()
    n = pos.sum().clamp(min=1)
    l_hm = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - hm) ** 4 * p ** 2 * (1 - p).log())
    l_hm = (l_hm * keep).sum() / n
    m = out[:, 1]
    l_mask = (F.binary_cross_entropy_with_logits(m, mask, reduction="none") * keep).sum() / keep.sum().clamp(min=1)
    s = m.sigmoid() * keep
    l_dice = 1 - (2 * (s * mask).sum() + 1) / ((s + mask * keep).sum() + 1)
    d = F.smooth_l1_loss(out[:, 2:], reg, reduction="none", beta=0.05)
    l_reg = (d * wreg[:, None]).sum((0, 2, 3)) / wreg.sum().clamp(min=1)
    l_reg = (l_reg * l_reg.new_tensor([4, 4, 2, 2, 1, 1])).sum()
    return l_hm + l_mask + l_dice + 2 * l_reg, dict(hm=l_hm.item(), mask=l_mask.item(), reg=l_reg.item())
