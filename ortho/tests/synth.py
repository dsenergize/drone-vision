"""Make-believe solar sites, photographed by a make-believe drone whose true pose is known.

The panels stand above the ground, so photos show real parallax, as on a real site.
"""
import math
import os

import cv2
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_origin

from drone_ortho.geometry import grid_convergence, ground_to_pixel, pixel_to_ground, utm_crs

LAT, LON = 47.0, 9.7        # nowhere in particular; 0.5 degrees of grid convergence
PANEL_HEIGHT = 1.5


class Site:
    """rgb: uint8 (h, w, 3); temp: float32 Celsius; panel: which pixels are panels."""

    def __init__(self, size_m=(120, 90), res=0.05, seed=1, uniform=False, pitch=(1.05, 5.0)):
        rng = np.random.default_rng(seed)
        self.res, self.crs = res, utm_crs(LAT, LON)
        w, h = int(size_m[0] / res), int(size_m[1] / res)
        x, y = Transformer.from_crs(4326, self.crs, always_xy=True).transform(LON, LAT)
        self.x0, self.y1 = round(x), round(y)
        self.transform = from_origin(self.x0, self.y1, res, res)

        def noise(cell, amp):
            n = rng.normal(0, 1, (int(h * res / cell) + 3, int(w * res / cell) + 3)).astype(np.float32)
            return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        ground = noise(0.15, 9) + noise(0.8, 10) + noise(6, 9)
        self.rgb = np.clip(np.stack([95 + ground, 110 + ground, 70 + ground * 0.7], -1), 0, 255)
        self.temp = 24 + noise(0.3, 0.5) + noise(1.5, 0.7) + noise(9, 0.8)
        self.panel = np.zeros((h, w), bool)
        self.centres = []
        pw, depth = pitch[0], 3.2
        n_cols = 20
        row = 0
        yy = 4.0
        while yy + depth < size_m[1] - 3:
            xx = 4.0 + (0 if uniform else rng.uniform(0, 3))
            while xx + n_cols * pw < size_m[0] - 3:
                for c in range(n_cols):
                    if not uniform and rng.random() < 0.004:
                        continue
                    a, b = int((xx + c * pw) / res), int((xx + (c + 1) * pw) / res)
                    t, u = int(yy / res), int((yy + depth) / res)
                    tone = rng.normal(0, 2)
                    self.rgb[t:u, a:b] = np.array([28, 38, 72]) + tone
                    self.rgb[t:u, a:a + 1] = self.rgb[t:u, b - 1:b] = 165
                    self.rgb[t:t + 1, a:b] = self.rgb[u - 1:u, a:b] = 165
                    self.temp[t:u, a:b] = 38 + rng.normal(0, 0.35)
                    self.temp[t:u, a:a + 1] = self.temp[t:u, b - 1:b] = 34
                    if rng.random() < 0.01:     # a hot cell
                        cx, cy = rng.integers(a, b - 3), rng.integers(t, u - 4)
                        self.temp[cy:cy + 4, cx:cx + 3] += rng.uniform(5, 25)
                    self.panel[t:u, a:b] = True
                    self.centres.append((self.x0 + (a + b) / 2 * res, self.y1 - (t + u) / 2 * res, row, c))
                xx += n_cols * pw + (1.0 if uniform else rng.uniform(0.8, 2.5))
            yy += pitch[1]
            row += 1
        self.rgb = np.clip(self.rgb, 0, 255).astype(np.uint8)
        self.temp = self.temp.astype(np.float32)

    def save(self, path, layer="rgb"):
        a = self.rgb.transpose(2, 0, 1) if layer == "rgb" else self.temp[None]
        with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1],
                           count=len(a), dtype=a.dtype, crs=self.crs, transform=self.transform) as d:
            d.write(a)

    def view(self, pose, lens, size, layer):
        """What a camera sees: panels standing above the ground hide what is behind them."""
        u, v = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
        px = np.stack([u, v], -1)

        def at(height, img, how):
            g = pixel_to_ground(pose, lens, size, px, height)
            mx = ((g[..., 0] - self.x0) / self.res - 0.5).astype(np.float32)
            my = ((self.y1 - g[..., 1]) / self.res - 0.5).astype(np.float32)
            return cv2.remap(img, mx, my, how, borderMode=cv2.BORDER_REFLECT)
        img = (self.rgb if layer == "rgb" else self.temp).astype(np.float32)
        low = at(0.0, img, cv2.INTER_LINEAR)
        if PANEL_HEIGHT:
            high = at(PANEL_HEIGHT, img, cv2.INTER_LINEAR)
            on = at(PANEL_HEIGHT, self.panel.astype(np.uint8), cv2.INTER_NEAREST) > 0
            low[on] = high[on]
        return low


def _dms(v):
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    return (float(d), float(m), float((v - d - m / 60) * 3600))


def xmp(yaw, pitch, rel_alt, lat, lon, source, rtk=None):
    extra = "" if rtk is None else (
        f' drone-dji:RtkFlag="50" drone-dji:RtkStdLat="{rtk}" drone-dji:RtkStdLon="{rtk}"'
        f' drone-dji:RtkStdHgt="{2 * rtk}"')
    return (f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/'
            f'22-rdf-syntax-ns#"><rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"'
            f' drone-dji:ImageSource="{source}" drone-dji:GpsLatitude="{lat:.9f}"'
            f' drone-dji:GpsLongitude="{lon:.9f}" drone-dji:RelativeAltitude="{rel_alt:+.3f}"'
            f' drone-dji:AbsoluteAltitude="{rel_alt + 400:+.3f}" drone-dji:GimbalRollDegree="+0.00"'
            f' drone-dji:GimbalYawDegree="{yaw:+.2f}" drone-dji:GimbalPitchDegree="{pitch:+.2f}"'
            f'{extra}/></rdf:RDF></x:xmpmeta>').encode()


def save_photo(path, img, lat, lon, alt, f35, focal_mm, stamp, meta, model="SYNTH"):
    e = Image.Exif()
    e[271], e[272] = "DJI", model
    sub = e.get_ifd(0x8769)
    sub[37386], sub[41989], sub[36867] = float(focal_mm), int(f35), stamp
    g = e.get_ifd(0x8825)
    if lat is not None:
        g[1], g[2] = ("N" if lat >= 0 else "S"), _dms(lat)
        g[3], g[4] = ("E" if lon >= 0 else "W"), _dms(lon)
        g[5], g[6] = b"\x00", float(alt)
    if img.dtype == np.float32:
        e[700] = meta
        e[0x8769] = e[0x8825] = 0   # Pillow writes sub-tables to TIFF only when these exist
        Image.fromarray(img).save(path, exif=e)
    else:
        Image.fromarray(img).save(path, quality=92, exif=e, xmp=meta)


CAMERAS = {  # size, 35 mm equivalent, true lens distortion
    "thermal": dict(size=(640, 512), f35=40, k=(-0.03, 0.0), focal_mm=9.1),
    "rgb": dict(size=(1200, 900), f35=24, k=(0.02, -0.01), focal_mm=6.7),
}


def true_lens(kind):
    c = CAMERAS[kind]
    f = c["f35"] * math.hypot(*c["size"]) / 43.2666
    return np.array([f * 1.006, *c["k"]])  # the EXIF value is always slightly wrong


def fly(site, folder, kind="thermal", height=35.0, forward=0.8, side=0.7, gps=(1.5, 0.3),
        angle_sd=0.6, seed=5, rtk=None, tilt=0.0, bias=None, margin=6.0, max_photos=None,
        radiometric=True, noise=None):
    """Photograph a site in strips. Returns {file name: true pose} and the lens.

    gps = (error shared by the whole flight, extra error of each photo), metres per axis.
    """
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    size, lens = CAMERAS[kind]["size"], true_lens(kind)
    gw, gh = size[0] * height / lens[0], size[1] * height / lens[0]
    H, W = site.panel.shape
    sx, sy = W * site.res, H * site.res
    back = Transformer.from_crs(site.crs, 4326, always_xy=True)
    turn = grid_convergence(site.crs, LON, LAT)
    shared = rng.normal(0, gps[0], 2) if bias is None else np.array(bias, float)
    xs = np.arange(margin, sx - margin + 0.1, gh * (1 - forward))
    ys = np.arange(margin, sy - margin + 0.1, gw * (1 - side))
    truth, n = {}, 0
    for r, yy in enumerate(ys):
        heading = 90.0 if r % 2 == 0 else 270.0
        for xx in (xs if r % 2 == 0 else xs[::-1]):
            if max_photos and n >= max_photos:
                break
            pose = np.array([site.x0 + xx + rng.normal(0, 0.4), site.y1 - yy + rng.normal(0, 0.4),
                             height + rng.normal(0, 0.3), math.radians(heading + rng.normal(0, 1.0)),
                             math.radians(tilt + rng.normal(0, angle_sd)),
                             math.radians(rng.normal(0, angle_sd))])
            img = site.view(pose, lens, size, kind)
            err = shared + rng.normal(0, gps[1], 2)
            lon, lat = back.transform(pose[0] + err[0], pose[1] + err[1])
            meta = xmp((math.degrees(pose[3]) + turn + rng.normal(0, 0.5) + 180) % 360 - 180,
                       -90 + tilt, height + rng.normal(0, 0.2), lat, lon,
                       "InfraredCamera" if kind == "thermal" else "WideCamera", rtk)
            stamp = f"2026:06:01 10:{n // 60:02d}:{n % 60:02d}"
            c = CAMERAS[kind]
            if kind == "thermal" and radiometric:
                name = f"DJI_{n:04d}_T.tif"
                out = (img + rng.normal(0, 0.05 if noise is None else noise, img.shape)).astype(np.float32)
            else:
                name = f"DJI_{n:04d}_{'T' if kind == 'thermal' else 'W'}.jpg"
                if kind == "thermal":
                    img = np.repeat(np.clip((img - 15) * 6, 0, 255)[..., None], 3, -1)
                out = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
            save_photo(os.path.join(folder, name), out, lat, lon, height + 400, c["f35"],
                       c["focal_mm"], stamp, meta, "SYNTH-" + kind.upper())
            truth[name] = pose
            n += 1
    return truth, lens


def pose_error(truth, true_lens_, names, poses, lens, surface, size, n=5):
    """Per photo, how far from their true place panel points end up in the mosaic (metres)."""
    g = np.stack(np.meshgrid(np.linspace(0.25, 0.75, n) * size[0],
                             np.linspace(0.25, 0.75, n) * size[1]), -1).reshape(-1, 2)
    out = []
    for name, p in zip(names, poses):
        out.append(surface.locate(p, lens, size, g)
                   - pixel_to_ground(truth[name], true_lens_, size, g, PANEL_HEIGHT))
    return np.array(out)     # photo, point, (east, north)


def mosaic_error(site, tif, layer, reach_m=3.0, side_m=12.0, step_m=9.0):
    """Offsets of a finished mosaic from the known site, by comparing small windows."""
    from rasterio.windows import from_bounds
    H, W = site.panel.shape
    out, maps = [], []
    with rasterio.open(tif) as d:
        k = max(1, round(d.res[0] / site.res))
        res = site.res * k
        r, n = int(reach_m / res), int(side_m / res)
        img = site.rgb.mean(2) if layer == "rgb" else site.temp
        for y in np.arange(12, H * site.res - 12 - side_m, step_m):
            for x in np.arange(12, W * site.res - 12 - side_m, step_m):
                a, b = int(y / site.res), int(x / site.res)
                want = cv2.resize(img[a:a + n * k, b:b + n * k].astype(np.float32), (n, n),
                                  interpolation=cv2.INTER_AREA)
                X, Y = site.x0 + b * site.res, site.y1 - a * site.res
                win = from_bounds(X - r * res, Y - (n + r) * res, X + (n + r) * res, Y + r * res,
                                  d.transform)
                got = d.read(window=win, boundless=True, fill_value=0,
                             out_shape=(d.count, n + 2 * r, n + 2 * r),
                             resampling=rasterio.enums.Resampling.bilinear).astype(np.float32)
                got = got[:3].mean(0) if d.count > 1 else got[0]
                maps.append(cv2.matchTemplate(got, want, cv2.TM_CCOEFF_NORMED))
    peak = lambda m: np.unravel_index(m.argmax(), m.shape)
    # A window can hold nothing but rows that look like the next row. Its best place then says
    # nothing, so it counts as moved only if the place shared by all windows fits clearly worse.
    shared = np.median([peak(m) for m in maps], axis=0)
    yy, xx = np.mgrid[:maps[0].shape[0], :maps[0].shape[1]]
    near = np.hypot(yy - shared[0], xx - shared[1]) <= 0.5 / res
    for m in maps:
        close = np.where(near, m, -1)
        pick = close if close.max() > m.max() - 0.02 else m
        cy, cx = peak(pick)
        out.append(((cx - r) * res, -(cy - r) * res, float(pick[cy, cx])))
    return np.array(out)
