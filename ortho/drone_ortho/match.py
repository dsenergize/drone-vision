"""Find the same ground points in overlapping photos.

Solar rows repeat, so a perfect-looking match can be one panel or one row off. Three guards:
1. a point may only match within the distance the geotags allow;
2. inside that distance a point must be clearly better than every other candidate, which
   drops points that look the same on every panel and keeps the ones that do not;
3. the overlap is then compared as a picture at every shift the geotags allow. If another
   shift fits about as well, the pair is marked ambiguous and the global adjustment decides.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.spatial import cKDTree

from .geometry import ground_size, ground_to_pixel, outline, pixel_to_ground

WORK_SIDE = 1600        # longest side used for matching
MAX_POINTS = 2500       # per photo
KEEP_POINTS = 200       # per pair, after checking
MAX_STEP_UP = 2.5       # metres panels may stand above the ground
MIN_INLIERS = 12
ALIKE = 280.0           # SIFT distance; unrelated points are typically 400 to 550 apart
AMBIGUOUS_MARGIN = 0.08


def overlap_fraction(a, b):
    area, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return area / max(1e-9, min(cv2.contourArea(a.astype(np.float32)),
                                cv2.contourArea(b.astype(np.float32))))


def choose_pairs(poses, lens, size, min_overlap=0.2, per_sector=2):
    """Neighbours in every direction, not just the closest, so strips get tied together."""
    n = len(poses)
    mid = poses[:, :2].mean(0)
    local = poses.copy()
    local[:, :2] -= mid  # float32 polygons need small numbers
    polys = [outline(local[i], lens, size) for i in range(n)]
    centres = np.array([p.mean(0) for p in polys])
    reach = max(np.linalg.norm(p - c, axis=1).max() for p, c in zip(polys, centres))
    tree = cKDTree(centres)
    pairs, best = {}, np.zeros(n)
    for i in range(n):
        sectors = {}
        for j in tree.query_ball_point(centres[i], 2 * reach):
            if j == i:
                continue
            o = overlap_fraction(polys[i], polys[j])
            best[i] = max(best[i], o)
            if o >= min_overlap:
                d = centres[j] - centres[i]
                sectors.setdefault(int(math.atan2(d[1], d[0]) // (math.pi / 4)), []).append((o, j))
        for group in sectors.values():
            for o, j in sorted(group, reverse=True)[:per_sector]:
                pairs[(min(i, j), max(i, j))] = o
    return sorted(pairs), best


def to_gray(img, celsius_range=None):
    if img.ndim == 3:
        return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
    lo, hi = celsius_range or np.percentile(img[::3, ::3], [1, 99])
    return np.clip((img - lo) / max(hi - lo, 0.5) * 255, 0, 255).astype(np.uint8)


def work_scale(size):
    return min(1.0, WORK_SIDE / max(size))


def features(photo, reader, cache):
    """SIFT points in full-resolution pixel coordinates; kept on disk for a restart."""
    out = os.path.join(cache, photo.name.replace(os.sep, "__") + ".npz")
    if os.path.exists(out):
        return out
    size = (photo.width, photo.height)
    s = work_scale(size)
    reduce = 2 if s <= 0.5 else 1
    gray = to_gray(reader.load(photo, reduce))
    ws = (round(size[0] * s), round(size[1] * s))
    if (gray.shape[1], gray.shape[0]) != ws:
        gray = cv2.resize(gray, ws, interpolation=cv2.INTER_AREA)
    if photo.kind == "thermal":
        detail = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        sift = cv2.SIFT_create(MAX_POINTS, contrastThreshold=0.015)
    else:
        detail, sift = gray, cv2.SIFT_create(MAX_POINTS, contrastThreshold=0.02)
    kp, desc = sift.detectAndCompute(detail, None)
    if desc is None:
        kp, desc = [], np.zeros((0, 128), np.float32)
    order = np.argsort([-k.response for k in kp], kind="stable")[:MAX_POINTS]
    kp, desc = [kp[i] for i in order], desc[order]
    xy = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    xy = (xy + 0.5) * (np.array(size) / ws) - 0.5
    small = cv2.resize(gray, None, fx=min(1, 640 / max(ws)), fy=min(1, 640 / max(ws)),
                       interpolation=cv2.INTER_AREA)
    tmp = out[:-4] + ".tmp.npz"
    np.savez(tmp, xy=xy.astype(np.float32), desc=desc.astype(np.uint8), small=small)
    os.replace(tmp, out)
    return out


def gated_matches(ga, da, gb, db, radius, ratio=0.8, same=0.0):
    """Mutual best matches whose ground positions agree within `radius` metres.

    Ambiguous points are dropped: the second-best candidate inside the radius must be clearly
    worse. Candidates closer than `same` metres to the best one count as the same point.
    """
    if len(ga) < 2 or len(gb) < 2:
        return np.zeros((0, 2), int)
    area = float(np.prod(np.maximum(np.ptp(gb, axis=0), 1e-3)))
    if math.pi * radius**2 < 0.05 * area:
        return _near_matches(ga, da, gb, db, radius, ratio, same)
    da, db = da.astype(np.float32), db.astype(np.float32)
    ga32, gb32 = ga.astype(np.float32), gb.astype(np.float32)
    # Only points that have any candidate at all.
    lo, hi = gb32.min(0) - radius, gb32.max(0) + radius
    ia = np.flatnonzero(((ga32 >= lo) & (ga32 <= hi)).all(1))
    lo, hi = ga32.min(0) - radius, ga32.max(0) + radius
    ib = np.flatnonzero(((gb32 >= lo) & (gb32 <= hi)).all(1))
    if len(ia) < 2 or len(ib) < 2:
        return np.zeros((0, 2), int)
    da, db, ga32, gb32 = da[ia], db[ib], ga32[ia], gb32[ib]
    d = da @ db.T
    d *= -2
    d += (da * da).sum(1)[:, None]
    d += (db * db).sum(1)[None]
    far = (ga32[:, None, 0] - gb32[None, :, 0]) ** 2
    far += (ga32[:, None, 1] - gb32[None, :, 1]) ** 2
    d[far > radius * radius] = 1e12
    best = d.argmin(1)
    rows = np.arange(len(ia))
    first = d[rows, best]
    ok = np.flatnonzero((first < 1e11) & (d.argmin(0)[best] == rows))
    q = d[ok]
    at = gb32[best[ok]]
    q[(gb32[None, :, 0] - at[:, None, 0]) ** 2 + (gb32[None, :, 1] - at[:, None, 1]) ** 2
      <= same * same] = 1e12
    good = first[ok] < ratio * ratio * q.min(1)
    return np.column_stack([ia[ok[good]], ib[best[ok[good]]]])


def _near_matches(ga, da, gb, db, radius, ratio, same):
    """gated_matches for a small radius: looks only at the few candidates near each point."""
    lists = cKDTree(gb).query_ball_point(ga, radius)
    count = np.array([len(x) for x in lists])
    if not count.any():
        return np.zeros((0, 2), int)
    ia = np.repeat(np.arange(len(ga)), count)
    ib = np.concatenate([x for x in lists if x]).astype(int)
    diff = da[ia].astype(np.float32) - db[ib].astype(np.float32)
    d = np.einsum("ij,ij->i", diff, diff)
    order = np.lexsort((d, ia))
    top = order[np.concatenate([[True], np.diff(ia[order]) > 0])]    # best for each a
    best = np.full(len(ga), -1)
    best[ia[top]] = ib[top]
    order = np.lexsort((d, ib))
    back = order[np.concatenate([[True], np.diff(ib[order]) > 0])]   # best for each b
    partner = np.full(len(gb), -1)
    partner[ib[back]] = ia[back]
    second = np.full(len(ga), np.inf)
    other = np.linalg.norm(gb[ib] - gb[best[ia]], axis=1) > same
    np.minimum.at(second, ia[other], d[other])
    a, b = ia[top], ib[top]
    good = (partner[b] == a) & (d[top] < ratio * ratio * second[a])
    return np.column_stack([a[good], b[good]])


def masked_ncc(a, ma, b, mb, reach, min_part=0.4):
    """Correlation of two pictures at every shift up to `reach` pixels, ignoring empty areas.

    Result[reach + dy, reach + dx] is the score when b is read at (x + dx, y + dy).
    """
    h, w = a.shape
    fs = (next_fast_len(h + 2 * reach + 1, real=True), next_fast_len(w + 2 * reach + 1, real=True))
    a, b = a * ma, b * mb
    F = lambda v: rfft2(v, fs)
    fa, fb, fma, fmb, fa2, fb2 = F(a), F(b), F(ma), F(mb), F(a * a), F(b * b)

    def corr(p, q):
        c = irfft2(np.conj(p) * q, fs)
        c = np.roll(c, (reach, reach), (0, 1))
        return c[:2 * reach + 1, :2 * reach + 1]

    n = np.maximum(corr(fma, fmb), 1e-3)
    sa, sb = corr(fa, fmb), corr(fma, fb)
    va = corr(fa2, fmb) - sa * sa / n
    vb = corr(fma, fb2) - sb * sb / n
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (corr(fa, fb) - sa * sb / n) / np.sqrt(np.maximum(va, 1e-6) * np.maximum(vb, 1e-6))
    score[n < min_part * n.max()] = -1
    return np.nan_to_num(score, nan=-1)


def _high_pass(img, sigma):
    img = img.astype(np.float32)
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


class PairView:
    """Both photos drawn on one small map grid, to compare whole overlaps."""

    def __init__(self, sa, sb, pose_a, pose_b, lens, size, reach_m):
        self.lens, self.size = lens, size
        gsd = float(ground_size(pose_a, lens)) * size[0] / sa.shape[1]
        oa, ob = outline(pose_a, lens, size), outline(pose_b, lens, size)
        lo = np.maximum(oa.min(0), ob.min(0)) - reach_m
        hi = np.minimum(oa.max(0), ob.max(0)) + reach_m
        self.gsd = max(gsd, float((hi - lo).max()) / 700, reach_m / 100)
        w, h = np.maximum(np.ceil((hi - lo) / self.gsd).astype(int), 2)
        x, y = np.meshgrid(lo[0] + np.arange(w) * self.gsd, hi[1] - np.arange(h) * self.gsd)
        self.grid = np.stack([x, y], -1)
        self.reach = int(math.ceil(reach_m / self.gsd))
        self.a, self.ma = self._draw(sa, pose_a)
        self.sb, self.pose_b = sb, pose_b

    def _draw(self, small, pose, move=None):
        g = self.grid if move is None else cv2.perspectiveTransform(
            self.grid.reshape(1, -1, 2), move).reshape(self.grid.shape)
        px = ground_to_pixel(pose, self.lens, self.size, g)
        k = small.shape[1] / self.size[0]
        px = ((px + 0.5) * k - 0.5).astype(np.float32)
        shrink = max(1.0, self.gsd / (float(ground_size(pose, self.lens)) / k))
        src = _high_pass(small, 12)
        if shrink > 1.3:
            src = cv2.GaussianBlur(src, (0, 0), 0.4 * shrink)
        img = cv2.remap(src, px[..., 0], px[..., 1], cv2.INTER_LINEAR)
        ok = ((px[..., 0] > 1) & (px[..., 1] > 1) & (px[..., 0] < small.shape[1] - 2)
              & (px[..., 1] < small.shape[0] - 2)).astype(np.float32)
        return img, ok

    def scores(self, move=None):
        b, mb = self._draw(self.sb, self.pose_b, move)
        if min(self.ma.sum(), mb.sum()) < 400:
            return None
        return masked_ncc(self.a, self.ma, b, mb, self.reach)

    def peaks(self, score, near_m=0.4):
        """[(score, dx, dy)] in metres on the map, best first, distinct shifts only."""
        s, r, out = score.copy(), self.reach, []
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        s[(xx**2 + yy**2) > r * r] = -1
        gap = max(3.0, near_m / self.gsd)
        top = cv2.dilate(s.astype(np.float32), np.ones((3, 3)))
        s[s < top - 1e-6] = -1  # keep local maxima only
        for _ in range(7):
            i = int(s.argmax())
            y, x = divmod(i, 2 * r + 1)
            if s[y, x] <= 0:
                break
            out.append((float(s[y, x]), (x - r) * self.gsd, -(y - r) * self.gsd))
            s[(yy - (y - r)) ** 2 + (xx - (x - r)) ** 2 <= gap * gap] = -1
        return out


def _fit(ga, gb, tol):
    """Homography from a's map positions to b's. Refuses shapes no drone photo pair has."""
    if len(ga) < MIN_INLIERS:
        return None
    c = ga.mean(0)
    H, inl = cv2.findHomography(ga - c, gb - c, cv2.RANSAC, tol, maxIters=3000, confidence=0.999)
    if H is None or inl.sum() < MIN_INLIERS:
        return None
    J = H[:2, :2] / H[2, 2]
    scale = np.linalg.svd(J)[1]
    turn = math.degrees(math.atan2(J[1, 0], J[0, 0]))
    if scale[0] > 1.15 or scale[1] < 0.87 or abs(turn) > 12:
        return None
    T = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
    return T @ H @ np.linalg.inv(T), inl.ravel().astype(bool)


def match_pair(fa, fb, pose_a, pose_b, lens, size, radius):
    """Returns candidate matches as index pairs (best first) and what the check found."""
    xa, xb = fa["xy"], fb["xy"]
    origin = pose_a[:2].copy()
    pose_a, pose_b = pose_a.copy(), pose_b.copy()
    pose_a[:2] -= origin
    pose_b[:2] -= origin
    ga = pixel_to_ground(pose_a, lens, size, xa.astype(float))
    gb = pixel_to_ground(pose_b, lens, size, xb.astype(float))
    work_px = float(ground_size(pose_a, lens)) / work_scale(size)
    view = PairView(fa["small"], fb["small"], pose_a, pose_b, lens, size, radius)
    tol = 3 * work_px
    # Things above the ground slide along the line between the two cameras.
    base = pose_b[:2] - pose_a[:2]
    length = float(np.linalg.norm(base))
    along = base / max(length, 1e-6)
    play = MAX_STEP_UP * length / float(pose_a[2])

    def by_height(dx, dy, slack):
        """Is this shift only what a different height would cause?"""
        t = dx * along[0] + dy * along[1]
        return (np.abs(t) <= play + slack) & (np.abs(dx * along[1] - dy * along[0]) <= slack)

    def tight(move, r):
        """Match again, only close to where `move` says each point should be."""
        moved = cv2.perspectiveTransform(ga[None], move)[0]
        m = gated_matches(moved, fa["desc"], gb, fb["desc"], r + play, 0.85, 2 * work_px)
        if len(m) < MIN_INLIERS:
            return None
        d = gb[m[:, 1]] - moved[m[:, 0]]
        # The plane found first may be the ground or the panels; keep points of both.
        # So close together almost anything passes the ratio test, so also ask that the two
        # descriptors are truly alike.
        diff = fa["desc"][m[:, 0]].astype(np.float32) - fb["desc"][m[:, 1]].astype(np.float32)
        m = m[by_height(d[:, 0], d[:, 1], r) & ((diff**2).sum(1) < ALIKE**2)]
        return m if len(m) >= MIN_INLIERS else None

    def shift(dx, dy):
        return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])

    m = gated_matches(ga, fa["desc"], gb, fb["desc"], radius, 0.8, 2 * work_px)
    fit = _fit(ga[m[:, 0]], gb[m[:, 1]], tol) if len(m) else None
    move = fit[0] if fit is not None else None
    if move is None:   # too few distinctive points: let the whole picture suggest the shift
        s = view.scores()
        for _, dx, dy in (view.peaks(s) if s is not None else [])[:3]:
            t = shift(dx, dy)
            moved = cv2.perspectiveTransform(ga[None], t)[0]
            m = gated_matches(moved, fa["desc"], gb, fb["desc"], max(0.35, 6 * work_px), 0.85,
                              2 * work_px)
            fit = _fit(moved[m[:, 0]], gb[m[:, 1]], tol) if len(m) else None
            if fit is not None:
                move = fit[0] @ t
                break
    matches = tight(move, tol) if move is not None else None
    if matches is None:
        return [], {"reason": "no reliable match"}

    # Compare with every other shift the geotags allow.
    s = view.scores(move)
    if s is None:
        return [], {"reason": "overlap too small to check"}
    r = view.reach
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * view.gsd
    same = by_height(xx, -yy, max(0.25, 2.5 * view.gsd))
    here = float(s[same].max())
    others = [p for p in view.peaks(np.where(same, -1, s))]
    info = {"score": round(here, 3), "other": round(others[0][0], 3) if others else None}
    rivals = [p for p in others if p[0] > here - AMBIGUOUS_MARGIN]
    if here < 0.1 and len(matches) < 40:
        return [], {"reason": "overlap does not look the same"}
    options = [(here, matches)]
    for score, dx, dy in rivals[:5]:
        hit = tight(shift(dx, dy) @ move, tol)
        if hit is not None:
            options.append((score, hit))
    options.sort(key=lambda o: -o[0])
    info["ambiguous"] = bool(rivals)
    info["scores"] = [o[0] for o in options]
    info["support"] = [len(o[1]) for o in options]
    # Points come strongest first, so the same ones survive in every pair and form tracks.
    return [mm[np.argsort(mm[:, 0] + mm[:, 1], kind="stable")[:KEEP_POINTS]].astype(np.int32)
            for _, mm in options], info


def match_all(photos, reader, poses, lens, size, pairs, radius, cache, threads, log=print):
    """Match every pair. Each result is saved, so a stopped run continues where it was."""
    os.makedirs(cache, exist_ok=True)
    with ThreadPoolExecutor(threads) as pool:
        files = []
        for k, f in enumerate(pool.map(lambda p: features(p, reader, cache), photos)):
            files.append(f)
            if (k + 1) % 50 == 0:
                log(f"  features: {k + 1}/{len(photos)} photos")

        def one(pair):
            i, j = pair
            out = os.path.join(cache, f"pair_{i}_{j}.npz")
            if not os.path.exists(out):
                with np.load(files[i]) as a, np.load(files[j]) as b:
                    options, info = match_pair(dict(a), dict(b), poses[i], poses[j], lens, size,
                                               radius[i, j] if np.ndim(radius) else radius)
                tmp = out[:-4] + ".tmp.npz"
                np.savez(tmp, n=len(options), ambiguous=info.get("ambiguous", False),
                         scores=np.array(info.get("scores", [])),
                         support=np.array(info.get("support", [])), reason=info.get("reason", ""),
                         **{f"m{k}": o for k, o in enumerate(options)})
                os.replace(tmp, out)
            with np.load(out) as d:
                return dict(pair=pair, options=[d[f"m{k}"] for k in range(int(d["n"]))],
                            ambiguous=bool(d["ambiguous"]), scores=d["scores"], support=d["support"],
                            reason=str(d["reason"]))
        results = []
        for k, r in enumerate(pool.map(one, pairs)):
            results.append(r)
            if (k + 1) % 200 == 0:
                log(f"  matching: {k + 1}/{len(pairs)} pairs")
        points = []
        for f in files:
            with np.load(f) as d:
                points.append(d["xy"])
    return results, points
