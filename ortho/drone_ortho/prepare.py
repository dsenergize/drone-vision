"""Checks and set-up shared by both modes: sort, reject, refuse, and starting positions."""
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from pyproj import CRS, Transformer

from . import Refused
from .geometry import grid_convergence, to_map, utm_crs

MAX_OFF_NADIR = 20.0
MIN_OVERLAP = 0.5
GPS_SIGMA = 1.5          # metres per axis, ordinary drone GPS without corrections


@dataclass
class Camera:
    """The photos of one camera, which become one mosaic."""
    name: str
    photos: list
    focal: float = 0.0
    prior: np.ndarray = None
    sigma: np.ndarray = None
    notes: list = field(default_factory=list)

    @property
    def size(self):
        return self.photos[0].width, self.photos[0].height


def group_cameras(photos):
    """One group per physical camera. Thermal and RGB can never share a group."""
    found = {}
    for p in photos:
        lens = round(math.log(p.focal_px) / 0.05) if p.focal_px else 0
        found.setdefault((p.kind, p.make, p.model, p.width, p.height), {}).setdefault(lens, []).append(p)
    cams = []
    for (kind, *_), by_lens in found.items():
        # Zoom steps are different lenses, but rounding must not split one lens in two.
        run = []
        for lens in sorted(by_lens):
            if run and lens - run[-1][0] <= 1:
                run[-1] = (lens, run[-1][1] + by_lens[lens])
            else:
                run.append((lens, list(by_lens[lens])))
        cams += [(kind, ps) for _, ps in run]
    cams.sort(key=lambda c: (c[0], -len(c[1])))
    out, count = [], Counter()
    for kind, ps in cams:
        count[kind] += 1
        ps.sort(key=lambda p: (p.time, p.name))
        out.append(Camera(kind if count[kind] == 1 else f"{kind}-{count[kind]}", ps))
    return out


def reject(photos, need_angles, max_off_nadir=MAX_OFF_NADIR):
    """Split into usable photos and [(name, reason)]."""
    good, bad = [], []
    for p in photos:
        if p.lat is None:
            bad.append((p.name, "no GPS position"))
        elif p.off_nadir is not None and p.off_nadir > max_off_nadir:
            bad.append((p.name, f"oblique view: {p.off_nadir:.0f} degrees from straight down"))
        elif need_angles and p.tilt is None:
            bad.append((p.name, "no camera angles (gimbal yaw and pitch)"))
        elif need_angles and not p.focal_px:
            bad.append((p.name, "no focal length (state it with --hfov)"))
        else:
            good.append(p)
    return good, bad


def refuse_if_bad(name, good, bad):
    total = len(good) + len(bad)
    if not total:
        raise Refused("no photos found")
    if len(good) < 3 or len(bad) > 0.5 * total:
        why = Counter(re.sub(r": .*", "", r) for _, r in bad).most_common()
        text = "; ".join(f"{n} x {r}" for r, n in why) or "at least 3 are needed"
        raise Refused(f"{name}: only {len(good)} of {total} photos are usable ({text})")


def refuse_low_overlap(name, best):
    typical = float(np.median(best))
    if typical < MIN_OVERLAP:
        raise Refused(
            f"{name}: too little overlap. The typical photo shares {typical:.0%} of its ground "
            f"with its best neighbour; at least {MIN_OVERLAP:.0%} is needed, and 75% along and "
            "65% across the flight lines is recommended")
    return typical


def project_crs(photos):
    """One CRS for the whole site, so all mosaics share it."""
    return utm_crs(float(np.median([p.lat for p in photos])),
                   float(np.median([p.lon for p in photos])))


def set_priors(cam, crs, heights, gps_sigma=None):
    """Starting pose and trust in it for each photo. heights: metres above ground."""
    ps = cam.photos
    x, y = to_map(crs, [p.lon for p in ps], [p.lat for p in ps])
    turn = grid_convergence(crs, float(np.mean([p.lon for p in ps])), float(np.mean([p.lat for p in ps])))
    cam.prior = np.column_stack([
        x, y, heights, np.radians([p.yaw - turn for p in ps]),
        np.radians([p.tilt for p in ps]), np.radians([p.roll or 0 for p in ps])])
    xy = np.array([gps_sigma or max(p.sigma_xy or GPS_SIGMA, 0.02) for p in ps])
    # A barometer is steady from photo to photo; RTK heights are as good as their positions.
    z = np.array([max(2 * s, 0.05) if p.rtk else 0.5 for p, s in zip(ps, xy)])
    # A gimbal holds its angle to about a degree; a camera fixed in a wing does not.
    tilt = np.array([1.0 if "sensefly" not in p.angle_source else 3.0 for p in ps])
    cam.sigma = np.column_stack([xy, xy, z,
                                 np.full(len(ps), np.radians(3.0)), np.radians(tilt), np.radians(tilt)])
    cam.focal = float(np.median([p.focal_px for p in ps]))


def rtk_share(photos):
    return sum(p.rtk for p in photos) / len(photos)


def read_points(path, crs):
    """Ground points in OpenDroneMap's gcp_list.txt layout.

    Returns {name: (x, y, [(photo name, px, py)])} in the site's CRS.
    """
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    head = lines[0]
    m = re.match(r"WGS84 UTM (\d+)([NS])", head, re.I)
    src = (CRS.from_epsg((32600 if m[2].upper() == "N" else 32700) + int(m[1])) if m
           else CRS.from_user_input(head))
    tf = Transformer.from_crs(src, crs, always_xy=True)
    points = {}
    for ln in lines[1:]:
        c = ln.split()
        gx, gy = tf.transform(float(c[0]), float(c[1]))
        name = c[6] if len(c) > 6 else f"{c[0]},{c[1]}"
        points.setdefault(name, (gx, gy, []))[2].append((c[5], float(c[3]), float(c[4])))
    if not points:
        raise ValueError(f"no points in {path}")
    return points
