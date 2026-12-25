"""Synthetic solar sites with exact ground truth, for training and for geometry tests.

Everything is described in metres and rendered with sub-pixel edges. A scene is
deterministic for a given numpy Generator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Module:
    poly: np.ndarray            # 4x2, metres (x right, y down); first edge is the long side
    table: int
    row: int
    col: int
    present: bool = True


@dataclass
class Scene:
    image: np.ndarray           # HxW (thermal) or HxWx3 (RGB), float32
    valid: np.ndarray           # HxW bool
    modules: list = field(default_factory=list)   # polygons in pixels
    gsd: float = 0.05
    kind: str = "thermal"


def fractal_noise(rng, h, w, octaves=5, base=4, persistence=0.55):
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = base * 2 ** o
        gh, gw = max(2, int(np.ceil(n * h / max(h, w))) + 1), max(2, int(np.ceil(n * w / max(h, w))) + 1)
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= persistence
    return out / (out.std() + 1e-6)


def _table(origin, angle, n_rows, n_cols, long_m, short_m, portrait, gap_r, gap_c, tid):
    """A table whose columns run along `angle`. Portrait: long side across the columns."""
    ux = np.array([np.cos(angle), np.sin(angle)])
    uy = np.array([-np.sin(angle), np.cos(angle)])
    w, h = (short_m, long_m) if portrait else (long_m, short_m)
    mods = []
    for r in range(n_rows):
        for c in range(n_cols):
            p = origin + ux * (c * (w + gap_c)) + uy * (r * (h + gap_r))
            q = np.array([p, p + ux * w, p + ux * w + uy * h, p + uy * h])
            if portrait:
                q = np.roll(q, -1, axis=0)
            mods.append(Module(q, tid, r, c))
    size = np.array([n_cols * (w + gap_c) - gap_c, n_rows * (h + gap_r) - gap_r])
    return mods, size


def layout(rng, width_m, height_m, style=None, angle=None, missing=None):
    """Place tables over a width x height area. Returns a list of Module in metres."""
    style = style or rng.choice(["fixed", "tracker", "roof", "mixed"], p=[0.45, 0.2, 0.2, 0.15])
    if angle is None:
        angle = rng.choice([rng.normal(0, 0.06), rng.uniform(-np.pi / 2, np.pi / 2)])
        if style == "tracker" and rng.random() < 0.6:
            angle += np.pi / 2
    long_m = rng.uniform(1.55, 2.4)
    short_m = np.clip(long_m * rng.uniform(0.48, 0.66), 0.95, 1.32)
    if missing is None:
        missing = rng.choice([0.0, 0.01, 0.05], p=[0.5, 0.35, 0.15])
    ux = np.array([np.cos(angle), np.sin(angle)])
    uy = np.array([-np.sin(angle), np.cos(angle)])
    diag = float(np.hypot(width_m, height_m))
    centre = np.array([width_m, height_m]) / 2
    if style == "tracker":
        n_rows, portrait = int(rng.integers(1, 3)), True
        n_cols, pitch_gap = int(rng.integers(14, 60)), rng.uniform(1.5, 5)
    elif style == "roof":
        n_rows, portrait = int(rng.integers(1, 6)), bool(rng.random() < 0.5)
        n_cols, pitch_gap = int(rng.integers(2, 16)), rng.uniform(0.3, 2)
    else:
        n_rows, portrait = int(rng.integers(1, 7)), bool(rng.random() < 0.6)
        n_cols, pitch_gap = int(rng.integers(4, 30)), rng.uniform(0.6, 5)
    gap_r, gap_c = rng.uniform(0.01, 0.04, 2)
    if rng.random() < 0.15:
        gap_r = rng.uniform(0.04, 0.09)
    table_gap = rng.uniform(0.3, 1.5)
    out, tid, y = [], 0, -diag / 2 + rng.uniform(0, 3)
    while y < diag / 2:
        x = -diag / 2 + rng.uniform(-3, 3)
        rows_here = n_rows
        depth = 0.0
        while x < diag / 2:
            nr, nc, po = rows_here, n_cols, portrait
            if style == "roof":
                nr, nc = max(1, int(rng.integers(1, n_rows + 1))), int(rng.integers(2, n_cols + 2))
            if style == "mixed":
                po = bool(rng.random() < 0.5)
                nr = int(rng.integers(1, 5))
            a = angle + (rng.normal(0, 0.004) if style != "roof" else 0)
            mods, size = _table(centre + ux * x + uy * y, a, nr, nc, long_m, short_m, po, gap_r, gap_c, tid)
            if not (rng.random() < (0.06 if style != "roof" else 0.25)):
                for m in mods:
                    if rng.random() < missing:
                        m.present = False
                out += mods
                tid += 1
            depth = max(depth, size[1])
            x += size[0] + table_gap + (rng.uniform(0, 3) if style == "roof" else 0)
        y += depth + pitch_gap
    return out


def render(rng, modules, width_px, height_px, gsd=0.05, kind="thermal", oversample=3,
           contrast=None, hard=True):
    """Draw modules (metres) into an image of width_px x height_px."""
    s = oversample
    W, H = width_px * s, height_px * s
    k = s / gsd
    rgb = kind == "rgb"
    nb = 3 if rgb else 1

    def poly_px(p):
        return np.round((np.asarray(p) * k - 0.5) * 16).astype(np.int32)

    def fill(img, p, v):
        cv2.fillConvexPoly(img, poly_px(p), v, cv2.LINE_AA, 4)

    # ---- ground
    small = (max(2, H // 3), max(2, W // 3))
    tex = cv2.resize(fractal_noise(rng, *small, octaves=int(rng.integers(3, 8))), (W, H))
    if rgb:
        base = np.array([rng.uniform(60, 190), rng.uniform(60, 180), rng.uniform(40, 150)], np.float32)
        if rng.random() < 0.25:
            base[:] = rng.uniform(120, 230)
        img = base + tex[..., None] * rng.uniform(4, 28) * rng.uniform(0.7, 1.2, 3).astype(np.float32)
        img = np.ascontiguousarray(img, np.float32)
    else:
        ground = 0.0
        img = np.ascontiguousarray(ground + tex * rng.uniform(0.2, 2.2), np.float32)[..., None].copy()

    def level(lo, hi):
        v = rng.uniform(lo, hi)
        return tuple(float(v + rng.uniform(-12, 12)) for _ in range(3)) if rgb else float(v)

    # ---- distractors under the modules: roads, roofs, vehicles, skylights, trees
    if hard:
        wm, hm = width_px * gsd, height_px * gsd
        for _ in range(int(rng.poisson(1.5))):
            a, c = rng.uniform(0, np.pi), rng.uniform(0, 1, 2) * (wm, hm)
            u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            L, B = (60, rng.uniform(0.3, 5)) if rng.random() < 0.5 else rng.uniform(2, 14, 2)
            fill(img, [c - u * L - v * B, c + u * L - v * B, c + u * L + v * B, c - u * L + v * B],
                 level(40, 230) if rgb else level(-5, 6))
        for _ in range(int(rng.poisson(3))):   # rows of module-sized rectangles that are not modules
            a, c = rng.uniform(0, np.pi), rng.uniform(0, 1, 2) * (wm, hm)
            u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            L, B = rng.uniform(0.3, 1.6), rng.uniform(0.3, 1.0)
            fill(img, [c - u * L - v * B, c + u * L - v * B, c + u * L + v * B, c - u * L + v * B],
                 level(90, 250) if rgb else level(-6, 8))

    # ---- modules
    sep = contrast if contrast is not None else rng.choice([rng.uniform(1.5, 9), -rng.uniform(1.5, 7)])
    gapc = rng.uniform(0.15, 1.0)          # how visible the frame is, 0 = invisible
    frame_w = rng.uniform(0.015, 0.045)
    mod_sd = rng.uniform(0.02, 0.35)
    cells = rng.random() < 0.5
    cell_c = rng.uniform(0.02, 0.35)
    half_cut = rng.random() < 0.4
    jbox = rng.random() < 0.4
    if rgb:
        mc = np.array([rng.uniform(8, 70), rng.uniform(15, 80), rng.uniform(30, 130)], np.float32)
        fr = float(rng.choice([rng.uniform(120, 240), rng.uniform(5, 60)]))
        frame_v = np.array([fr] * 3, np.float32)
        gap_v = np.array([rng.uniform(10, 110)] * 3, np.float32)
    by_table = {}
    for m in modules:
        by_table.setdefault(m.table, []).append(m)
    lim = np.array([width_px * gsd, height_px * gsd])
    for tid, mods in by_table.items():
        pts = np.concatenate([m.poly for m in mods])
        if (pts.max(0) < -3).any() or (pts.min(0) > lim + 3).any():
            continue
        shadow = np.array([rng.uniform(-0.6, 0.6), rng.uniform(0.1, 0.9)])
        t_off = rng.normal(0, 0.25)
        grad = rng.normal(0, 0.12, 2)
        c0 = pts.mean(0)
        vis = [m for m in mods if (m.poly.max(0) > 0).all() and (m.poly.min(0) < lim).all()]
        for m in vis:                      # ground shadow
            if m.present:
                fill(img, m.poly + shadow, tuple(float(x) for x in base * 0.4) if rgb else float(-rng.uniform(.8, 1.2)))
        hot_string = set()
        if rng.random() < 0.08:
            hot_string = {(m.row, m.col) for m in mods if m.col // 8 == 0}
        for m in vis:
            if not m.present:
                continue
            p, c = m.poly, m.poly.mean(0)
            u, v = p[1] - p[0], p[3] - p[0]
            L, B = np.linalg.norm(u), np.linalg.norm(v)
            u, v = u / L, v / B
            rect = lambda x0, x1, y0, y1: [p[0] + u * x0 + v * y0, p[0] + u * x1 + v * y0,
                                           p[0] + u * x1 + v * y1, p[0] + u * x0 + v * y1]
            if rgb:
                val = mc * (1 + t_off * 0.3) + rng.normal(0, 14 * mod_sd) + (c - c0) @ grad * 5
                g = p.mean(0) + (p - p.mean(0)) * 1.03
                fill(img, g, tuple(map(float, gap_v)))
                f = val + (frame_v - val) * gapc
                fill(img, p, tuple(map(float, f)))
                fill(img, rect(frame_w, L - frame_w, frame_w, B - frame_w), tuple(map(float, val)))
                line = tuple(map(float, val + (frame_v - val) * cell_c * 0.5))
            else:
                val = sep * (1 + t_off * 0.3) + rng.normal(0, 1) * mod_sd + (c - c0) @ grad
                if (m.row, m.col) in hot_string:
                    val += 2.0
                fill(img, p, float(val - np.sign(sep) * gapc * abs(sep) * 0.6))
                fill(img, rect(frame_w, L - frame_w, frame_w, B - frame_w), float(val))
                line = float(val - cell_c)
            if cells:
                nl = 12 if half_cut else 10
                for i in range(1, nl):
                    x = L * i / nl
                    fill(img, rect(x - .006, x + .006, frame_w, B - frame_w), line)
                for i in range(1, 6):
                    y = B * i / 6
                    fill(img, rect(frame_w, L - frame_w, y - .006, y + .006), line)
            if half_cut:
                fill(img, rect(L / 2 - .015, L / 2 + .015, frame_w, B - frame_w), line)
            if not rgb:
                if jbox:
                    x = L * (0.5 if half_cut else 0.08)
                    fill(img, rect(x - .08, x + .08, B / 2 - .1, B / 2 + .1), float(val + 0.8))
                r = rng.random()
                if r < 0.03:               # hot cell
                    x, y = rng.uniform(.1, .9) * L, rng.uniform(.1, .9) * B
                    fill(img, rect(x - .09, x + .09, y - .09, y + .09), float(val + rng.uniform(3, 25)))
                elif r < 0.05:             # bypassed substring
                    i = rng.integers(0, 3)
                    fill(img, rect(frame_w, L - frame_w, B * i / 3, B * (i + 1) / 3), float(val + rng.uniform(1, 4)))
                elif r < 0.06:
                    fill(img, rect(frame_w, L - frame_w, frame_w, B - frame_w), float(val + rng.uniform(1, 6)))
            elif rng.random() < 0.02:      # soiling
                fill(img, rect(0, L * rng.uniform(.1, .5), 0, B), tuple(map(float, val + 40)))

    # ---- things on top: tree and cloud shadows, glare
    if hard:
        for _ in range(int(rng.poisson(0.8))):
            blob = fractal_noise(rng, small[0] // 4 + 2, small[1] // 4 + 2, 4)
            a = cv2.resize((blob > rng.uniform(1.6, 2.6)).astype(np.float32), (W, H))[..., None]
            if rgb:
                img *= 1 - a * rng.uniform(0.2, 0.65)
            else:
                img -= a * rng.uniform(0.3, 1.5)
        if rng.random() < 0.3:
            g = cv2.resize(fractal_noise(rng, small[0] // 4 + 2, small[1] // 4 + 2, 2, base=2), (W, H))[..., None]
            img += np.clip(g - 0.8, 0, None) * (rng.uniform(10, 60) if rgb else rng.uniform(0.3, 2) * rng.choice([-1, 1]))
    img = cv2.resize(img, (width_px, height_px), interpolation=cv2.INTER_AREA)
    if hard:
        sig = rng.uniform(0.0, 1.5)
        if sig > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), sig)
        if rng.random() < 0.3:             # coarse sensor
            f = rng.uniform(0.4, 0.9)
            img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
                             (width_px, height_px), interpolation=cv2.INTER_CUBIC)
    noise = rng.uniform(0.5, 7) if rgb else rng.uniform(0.02, 0.3)
    img = img + rng.standard_normal(img.shape).astype(np.float32) * noise
    if rgb:
        return np.clip(img, 0, 255).astype(np.float32)
    return (img + rng.uniform(15, 45)).astype(np.float32).reshape(height_px, width_px)


def warp_layout(rng, modules, amount_m=0.0, scale_m=40.0):
    """Bend positions smoothly, as an imperfect mosaic does. Modules stay rigid."""
    if amount_m <= 0:
        return modules
    ph, k = rng.uniform(0, 6.28, (2, 2)), rng.uniform(0.6, 1.2, (2, 2)) * 2 * np.pi / scale_m
    for m in modules:
        c = m.poly.mean(0)
        m.poly = m.poly + amount_m * np.array([np.sin(c @ k[0] + ph[0, 0]), np.sin(c @ k[1] + ph[1, 0])])
    return modules


def make_scene(seed, width_px=512, height_px=512, gsd=0.05, kind=None, style=None, angle=None,
               missing=None, warp_m=0.0, hard=True, nodata=False, oversample=3, contrast=None):
    rng = np.random.default_rng(seed)
    kind = kind or str(rng.choice(["thermal", "rgb"]))
    mods = layout(rng, width_px * gsd, height_px * gsd, style, angle, missing)
    mods = warp_layout(rng, mods, warp_m)
    img = render(rng, mods, width_px, height_px, gsd, kind, oversample, contrast, hard)
    valid = np.ones((height_px, width_px), bool)
    if nodata:
        yy, xx = np.mgrid[:height_px, :width_px]
        a = rng.uniform(0, 2 * np.pi)
        d = (xx - width_px / 2) * np.cos(a) + (yy - height_px / 2) * np.sin(a)
        valid = d < 0.36 * min(width_px, height_px) + 6 * fractal_noise(rng, height_px, width_px, 3)
    for m in mods:
        m.poly = m.poly / gsd
    return Scene(img, valid, mods, gsd, kind)
