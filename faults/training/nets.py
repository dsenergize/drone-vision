"""Small networks for 24x40 thermal crops. Input: grey levels 0-255, (N,1,40,24)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Baseline(nn.Module):
    """Three plain convolutions: the number to beat."""

    def __init__(self, n=12):
        super().__init__()
        def b(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(b(1, 32), b(32, 64), b(64, 64))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(64 * 5 * 3, 128), nn.ReLU(), nn.Linear(128, n))

    def forward(self, x):
        return self.h(self.f(x))


class Res(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.se = nn.Sequential(nn.Conv2d(o, o // 4, 1), nn.SiLU(), nn.Conv2d(o // 4, o, 1), nn.Sigmoid())
        self.s = nn.Identity() if i == o and stride == 1 else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.a(x)
        return F.silu(self.s(x) + y * self.se(y.mean((2, 3), keepdim=True)))


class SmallRes(nn.Module):
    """Residual net that keeps full resolution early, because one hot cell is 4 px wide."""

    def __init__(self, n=12, w=32, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU())
        self.f = nn.Sequential(Res(w, w, 1), Res(w, 2 * w, 2), Res(2 * w, 2 * w, 1),
                               Res(2 * w, 4 * w, 2), Res(4 * w, 4 * w, 1))
        self.drop = nn.Dropout(drop)
        self.h = nn.Linear(8 * w, n)

    def forward(self, x):
        x = self.f(self.stem(x))
        return self.h(self.drop(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)))


class Lite0(nn.Module):
    """EfficientNet-Lite0 with ImageNet weights (safetensors, from Hugging Face
    through timm, Apache 2.0) on crops enlarged four times."""

    def __init__(self, n=12, scale=4, pretrained=True):
        super().__init__()
        import timm
        self.scale = scale
        self.net = timm.create_model("tf_efficientnet_lite0.in1k", pretrained=pretrained, num_classes=n)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return self.net(x.repeat(1, 3, 1, 1))


class Normalise(nn.Module):
    """grey levels -> network input.

    fixed   keeps level and contrast (only right for InfraredSolarModules greys)
    median  removes each crop's own level
    robust  removes level and contrast, for images with an unknown grey scale
    """

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        if self.mode == "fixed":
            return (x - 155.0) / 25.0
        n = x.shape[2] * x.shape[3]
        top = torch.topk(x.flatten(1), n * 85 // 100, dim=1).values
        med = top[:, n // 2, None, None, None]
        if self.mode == "median":
            return (x - med) / 20.0
        half = (top[:, n * 15 // 100] - top[:, -1])[:, None, None, None] / 2
        return ((x - med) / (half + 2.0)).clamp(-10, 10)
