"""Quick mode: geotag placement, matching, global adjustment, blending. No Docker."""
import math
import os

import numpy as np

from . import Refused
from .adjust import adjust, groups
from .geometry import pixel_to_ground
from .match import _fit, choose_pairs, features, gated_matches, match_all, work_scale
from .mosaic import Mosaic, solve_gains
from .prepare import refuse_low_overlap, rtk_share, set_priors


def heights_above_ground(cam, crs, opts, reader, cache, log):
    """Metres above ground for each photo, and where the number came from."""
    ps = cam.photos
    if opts.ground_elevation is not None and all(p.gps_alt is not None for p in ps):
        h, source = [p.gps_alt - opts.ground_elevation for p in ps], "gps altitude - ground elevation"
    elif all(p.rel_alt is not None for p in ps):
        h, source = np.array([p.rel_alt for p in ps]), "relative altitude"
        if rtk_share(ps) == 1 and all(p.gps_alt is not None for p in ps):
            # RTK measures height differences far better than the barometer.
            alt = np.array([p.gps_alt for p in ps])
            h, source = alt - np.median(alt - h), "RTK altitude, levelled to relative altitude"
    elif all(p.gps_alt is not None for p in ps):
        ground = _find_ground(cam, crs, reader, cache)
        h, source = [p.gps_alt - ground for p in ps], "estimated from photo pairs"
        log(f"  no relative altitude: ground found at {ground:.1f} m in the photos' own height system")
    else:
        raise Refused(f"{cam.name}: photos have no altitude")
    h = np.array(h, float)
    if np.median(h) < 5 or h.min() <= 1:
        raise Refused(f"{cam.name}: height above ground comes out as {np.median(h):.0f} m. State "
                      "the terrain height with --ground-elevation")
    return h, source


def _find_ground(cam, crs, reader, cache):
    """Compare how far the ground moved in the picture with how far the drone flew."""
    ps = cam.photos
    alt = np.array([p.gps_alt for p in ps])
    set_priors(cam, crs, np.full(len(ps), 100.0))
    os.makedirs(cache, exist_ok=True)
    step = max(1, (len(ps) - 1) // 24)
    found = []
    lens = np.array([cam.focal, 0, 0])
    for i in range(0, len(ps) - 1, step):
        j = i + 1
        base = math.dist(cam.prior[i, :2], cam.prior[j, :2])
        if base < 3 or abs(alt[i] - alt[j]) > 0.2 * base:
            continue
        a, b = np.load(features(ps[i], reader, cache)), np.load(features(ps[j], reader, cache))
        # At a made-up height of 100 m, with both photos in the same place, the ground
        # shift is baseline * 100 / true height.
        pa, pb = cam.prior[i].copy(), cam.prior[j].copy()
        pa[:2] = pb[:2] = 0
        ga = pixel_to_ground(pa, lens, cam.size, a["xy"].astype(float))
        gb = pixel_to_ground(pb, lens, cam.size, b["xy"].astype(float))
        m = gated_matches(ga, a["desc"], gb, b["desc"], 1e6, 0.7, 0.3)
        fit = _fit(ga[m[:, 0]], gb[m[:, 1]], 0.5) if len(m) else None
        if fit:
            k = m[fit[1]]
            moved = np.linalg.norm(np.median(gb[k[:, 1]] - ga[k[:, 0]], 0))
            if moved > 1:
                found.append((alt[i] + alt[j]) / 2 - base * 100 / moved)
    if len(found) < 5:
        raise Refused(f"{cam.name}: photos have no height above ground and it could not be worked "
                      "out from the pictures. State the terrain height with --ground-elevation")
    return float(np.median(found))


def run_camera(cam, reader, crs, out, work, opts, points, log):
    """Build one mosaic. Returns its section of the report."""
    cache = os.path.join(work, cam.name)
    h, h_source = heights_above_ground(cam, crs, opts, reader, cache, log)
    set_priors(cam, crs, h, opts.gps_accuracy)
    lens0 = np.array([cam.focal, 0.0, 0.0])
    pairs, best = choose_pairs(cam.prior, lens0, cam.size)
    overlap = refuse_low_overlap(cam.name, best)

    # How far apart the geotags may put the same point: three sigma plus angle errors.
    s = cam.sigma[:, 0]
    typical = float(np.median(h))
    radius = {(i, j): float(np.clip(3 * math.hypot(s[i], s[j]) + 0.05 * typical, 1.0, 15.0))
              for i, j in pairs}
    log(f"  matching {len(pairs)} overlapping pairs")
    results, found = match_all(cam.photos, reader, cam.prior, lens0, cam.size, pairs,
                               _Lookup(radius), cache, opts.threads, log)
    index = {os.path.basename(p.name): i for i, p in enumerate(cam.photos)}
    # Survey heights are in another height system, so only their map position is used.
    gcps = [((x, y, np.nan), [(index[n], (px, py)) for n, px, py in seen if n in index])
            for x, y, seen in points.values()]
    gcps = [q for q in gcps if q[1]]
    solve = lambda gcps: adjust(cam.prior, cam.sigma, cam.focal, cam.size, results, found, gcps,
                                1 / work_scale(cam.size), log)
    fit, spread = solve([]), None
    if gcps:
        # All geotags share one error. A few control points cannot pull hundreds of photos away
        # from it, so first everything is moved by what the points show, then all is solved again.
        off = gcp_offsets(gcps, fit, cam.size)
        spread = left_out_error(off)
        cam.prior[:, :2] -= off.mean(0)
        log(f"  control points: moving the site by {np.hypot(*off.mean(0)):.2f} m")
        fit = solve(gcps)
    poses, lens, ties, linked = fit["poses"], fit["lens"], fit["pairs"], fit["linked"]
    lab = groups(len(poses), [t[:2] for t in ties])
    parts = [int((lab == k).sum()) for k in np.unique(lab[linked])] if linked.any() else []

    gsd = opts.gsd or float(np.median((poses[:, 2] - fit["surface"].at(poses[:, :2])) / lens[0]))
    gains = None
    if cam.photos[0].kind == "rgb" and ties:
        gains = _gains(cam, cache, found, ties)
    mosaic = Mosaic(cam.photos, reader, poses, lens, fit["surface"], crs, gsd, gains, pick_one=reader.radiometric)
    log(f"  drawing {mosaic.width} x {mosaic.height} pixels at {gsd * 100:.1f} cm")
    tags = dict(RADIOMETRIC="YES" if reader.radiometric else "NO", MODE="quick", CAMERA=cam.name,
                SOFTWARE="drone_ortho")
    if reader.radiometric:
        tags["UNITS"] = "degC"
    if cam.photos[0].kind == "rgb":
        del tags["RADIOMETRIC"]
    mosaic.write(out, tags, opts.max_memory_gb, opts.threads, log)

    moved = np.linalg.norm(poses[:, :2] - cam.prior[:, :2], axis=1)
    err, z = fit["pair_error"], fit["surface"].z
    res = fit["residual_px"] * gsd
    return dict(
        gsd_m=round(gsd, 4), size_px=[mosaic.width, mosaic.height],
        height_above_ground_m=round(typical, 1), height_source=h_source,
        focal_px=round(float(lens[0]), 1), focal_source=cam.photos[0].focal_source,
        typical_overlap=round(overlap, 2),
        matching=dict(pairs_tried=len(pairs), pairs_used=len(ties),
                      pairs_failed=sum(not r["options"] for r in results),
                      pairs_ambiguous=fit["ambiguous"],
                      pairs_rejected_as_inconsistent=fit["dropped"],
                      separate_blocks=parts),
        could_be_one_panel_off=[p.name for p, u in zip(cam.photos, fit["unsure"]) if u],
        placed_by_geotag_only=[p.name for p, ok in zip(cam.photos, linked) if not ok],
        geotag_scatter_m=None if fit["scatter"] is None else round(fit["scatter"], 2),
        moved_from_geotag_median_m=round(float(np.median(moved)), 3),
        neighbour_mismatch_median_m=round(float(np.median(err)), 3) if len(err) else None,
        neighbour_mismatch_p95_m=round(float(np.percentile(err, 95)), 3) if len(err) else None,
        tie_point_residual_median_m=round(float(np.median(res)), 4) if len(res) else None,
        ground_height_range_m=[round(float(z.min()), 1), round(float(z.max()), 1)],
        control_points_used=len(gcps),
        control_point_error_m=None if spread is None else round(spread, 3),
    ), poses, lens, fit["surface"]


class _Lookup:
    """Lets match_all read radius[i, j] from a dictionary."""
    ndim = 2

    def __init__(self, d):
        self.d = d

    def __getitem__(self, key):
        return self.d[key]


def _gains(cam, cache, found, ties):
    """Brightness of the same matched points in both photos of a pair."""
    small = {}

    def level(i, px):
        if i not in small:
            with np.load(os.path.join(cache, cam.photos[i].name.replace(os.sep, "__") + ".npz")) as d:
                small[i] = d["small"]
        s = small[i]
        k = s.shape[1] / cam.size[0]
        x = np.clip((px[:, 0] * k).astype(int), 0, s.shape[1] - 1)
        y = np.clip((px[:, 1] * k).astype(int), 0, s.shape[0] - 1)
        return float(s[y, x].mean())
    levels = [(level(i, found[i][m[:, 0]]), level(j, found[j][m[:, 1]])) for i, j, m in ties]
    return solve_gains(cam.prior.shape[0], [t[:2] for t in ties], levels)


def gcp_offsets(gcps, fit, size):
    """Where the photos put each control point, minus where it was surveyed."""
    return np.array([np.mean([fit["surface"].locate(fit["poses"][i], fit["lens"], size, np.array(q, float))
                              for i, q in seen], axis=0) - (x, y) for (x, y, _), seen in gcps])


def left_out_error(off):
    """RMS error in placing each control point from the others alone. None below 2 points."""
    n = len(off)
    if n < 2:
        return None
    others = (off.sum(0) - off) / (n - 1)
    return float(np.sqrt(((off - others) ** 2).sum(1).mean()))


def slip_likely(section):
    """True when geotags are too scattered to say which of many equal-looking panels is right.

    Seen on synthetic sites with 1.05 m panels all alike: no photo slipped at 0.7 m scatter,
    19 of 60 did at 1.0 m, and few of those were flagged one by one.
    """
    m = section["matching"]
    return bool(m["pairs_ambiguous"] > 0.5 * m["pairs_tried"] and (section["geotag_scatter_m"] or 0) > 0.8)


def estimated_error(cam, section):
    """What to expect on the ground. An estimate from the inputs, not a measurement."""
    share = rtk_share(cam.photos)
    s = float(np.median(cam.sigma[:, 0])) if cam.sigma is not None else 1.5
    inner = section.get("neighbour_mismatch_median_m") or 0.0
    if section.get("control_point_error_m") is not None:
        basis = "how well each ground control point is predicted by the others"
        absolute = math.hypot(section["control_point_error_m"], inner)
    elif share > 0.9:
        basis, absolute = "RTK geotags", math.hypot(max(s, 0.03) * math.sqrt(2), inner)
    else:
        basis = "ordinary GPS geotags; their errors are shared by the whole flight and do not average out"
        absolute = math.hypot(s * math.sqrt(2), inner)
    if section.get("dome"):      # zero in the middle of the site, largest at its edge
        absolute = math.hypot(absolute, 0.5 * section["dome"]["error_at_edge_m"])
    return dict(horizontal_1sigma_m=round(absolute, 2), basis=basis, measured=False)
