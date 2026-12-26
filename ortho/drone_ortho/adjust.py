"""Bundle adjustment: camera poses, one lens and 3D tie points, held in place by geotags.

Points are solved in 3D because panels stand above the ground: between two neighbouring
photos they shift against the ground by decimetres, which a flat model would smear into
the camera positions.
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

from .geometry import _rotate, ground_to_pixel, lens_rays
from .settle import settle
from .surface import Surface

POSE_STEP = np.array([0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5])
LENS_STEP = np.array([1e-5, 1e-5, 1e-5])
LENS_SIGMA = np.array([0.02, 0.05, 0.05])   # log focal length, k1, k2
HEIGHT_SIGMA = 15.0                         # metres, weak hold on tie-point heights
UNSURE_MARGIN = 4.0                         # see settle(); below this, one panel off is possible
CELLS = 8                                   # tie points kept per photo: best of each 8 x 8 cell


def lens_from(focal, g):
    return np.array([focal * np.exp(g[0]), g[1], g[2]])


def groups(n, ties):
    """Label photos that are tied together. Returns an array of labels."""
    parent = np.arange(n)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j in ties:
        parent[root(i)] = root(j)
    return np.array([root(i) for i in range(n)])


def build_tracks(pairs, points, size, thin=True):
    """Join pair matches into tracks. pairs: [(i, j, index array (m, 2))].

    Returns observations (track, photo, x, y). A track seen twice in one photo is wrong.
    """
    start = np.concatenate([[0], np.cumsum([len(p) for p in points])])
    a = np.concatenate([start[i] + m[:, 0] for i, j, m in pairs])
    b = np.concatenate([start[j] + m[:, 1] for i, j, m in pairs])
    n = start[-1]
    from scipy.sparse.csgraph import connected_components
    _, label = connected_components(csr_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    used = np.unique(np.concatenate([a, b]))
    photo = np.searchsorted(start, used, side="right") - 1
    track = label[used]
    order = np.lexsort((photo, track))
    used, photo, track = used[order], photo[order], track[order]
    twice = np.flatnonzero((track[1:] == track[:-1]) & (photo[1:] == photo[:-1]))
    keep = ~np.isin(track, track[twice])
    used, photo, track = used[keep], photo[keep], track[keep]
    _, track, length = np.unique(track, return_inverse=True, return_counts=True)
    xy = np.concatenate(points)[used]
    if not thin:
        return track, photo, xy.astype(float)
    # Longest tracks first in every cell of every photo; a chosen track is kept everywhere.
    cell = (np.clip(xy[:, 0] / size[0] * CELLS, 0, CELLS - 1).astype(int)
            + CELLS * np.clip(xy[:, 1] / size[1] * CELLS, 0, CELLS - 1).astype(int))
    key = photo.astype(np.int64) * CELLS * CELLS + cell
    order = np.lexsort((track, -length[track], key))
    k = key[order]
    first = np.concatenate([[True], k[1:] != k[:-1]])
    second = np.concatenate([[False], first[:-1]]) & ~first
    chosen = np.zeros(track.max() + 1, bool)
    chosen[track[order[first | second]]] = True
    keep = chosen[track]
    _, track = np.unique(track[keep], return_inverse=True)
    return track, photo[keep], xy[keep].astype(float)


class Bundle:
    def __init__(self, prior, sigma, focal, size, sigma_px, gcps=()):
        self.prior, self.sigma, self.focal, self.size = prior, sigma, focal, size
        self.sigma_px, self.gcps = sigma_px, list(gcps)
        self.fixed = np.zeros((0, 3))

    def set_points(self, track, photo, xy):
        """GCPs join as points whose position is known."""
        n = track.max() + 1 if len(track) else 0
        t = [n + k for k, (_, seen) in enumerate(self.gcps) for _ in seen]
        p = [i for _, seen in self.gcps for i, _ in seen]
        x = [q for _, seen in self.gcps for _, q in seen]
        self.track = np.concatenate([track, np.array(t, int)]).astype(int)
        self.photo = np.concatenate([photo, np.array(p, int)]).astype(int)
        self.xy = np.concatenate([xy.reshape(-1, 2), np.array(x, float).reshape(-1, 2)])
        self.n_free = n
        self.fixed = np.array([g for g, _ in self.gcps], float).reshape(-1, 3)
        self.n = n + len(self.fixed)

    def triangulate(self, poses, g):
        """Point nearest to all its viewing rays."""
        lens = lens_from(self.focal, g)
        P = poses[self.photo]
        d = np.stack(_rotate(P, lens_rays(lens, self.size, self.xy)), -1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        M = np.eye(3) - d[:, :, None] * d[:, None, :]
        A = np.zeros((self.n, 3, 3))
        b = np.zeros((self.n, 3))
        mid = poses[:, :3].mean(0) * [1, 1, 0]
        np.add.at(A, self.track, M)
        np.add.at(b, self.track, np.einsum("nij,nj->ni", M, P[:, :3] - mid))
        A += np.diag([1e-9, 1e-9, 1e-3])
        X = np.linalg.solve(A, b[..., None])[..., 0] + mid
        X[self.n_free:, :2] = self.fixed[:, :2]
        free_z = np.isfinite(self.fixed[:, 2])
        X[self.n_free:, 2][free_z] = self.fixed[free_z, 2]
        return X

    def residual(self, poses, g, X):
        return ground_to_pixel(poses[self.photo], lens_from(self.focal, g), self.size,
                               X[self.track, :2], X[self.track, 2]) - self.xy

    def _cost(self, poses, g, X, scale):
        r2 = (self.residual(poses, g, X) ** 2).sum(1) / self.sigma_px**2
        c = float((scale**2 * np.log1p(r2 / scale**2)).sum())
        c += float((((poses - self.prior) / self.sigma) ** 2).sum() + ((g / LENS_SIGMA) ** 2).sum())
        return c + float(((X[:self.n_free, 2] / HEIGHT_SIGMA) ** 2).sum())

    def _system(self, poses, g, X, scale):
        P, G, Q = poses[self.photo].copy(), np.tile(g, (len(self.xy), 1)), X[self.track].copy()
        f = lambda: ground_to_pixel(
            P, np.stack([self.focal * np.exp(G[:, 0]), G[:, 1], G[:, 2]], -1), self.size,
            Q[:, :2], Q[:, 2]) - self.xy
        r = f()
        blocks = []
        for arr, steps in ((P, POSE_STEP), (G, LENS_STEP), (Q, np.full(3, 0.01))):
            J = np.empty((len(r), 2, len(steps)))
            for k, h in enumerate(steps):
                old = arr[:, k].copy()
                arr[:, k] = old + h
                J[:, :, k] = (f() - r) / h
                arr[:, k] = old
            blocks.append(J)
        w = np.sqrt(1 / self.sigma_px**2 / (1 + (r**2).sum(1) / (self.sigma_px * scale) ** 2))
        Jc = np.concatenate(blocks[:2], 2) * w[:, None, None]
        Jp = blocks[2] * w[:, None, None]
        Jp[self.track >= self.n_free] = 0      # control points do not move
        unknown = (self.track >= self.n_free) & ~np.isfinite(np.concatenate(
            [np.zeros(self.n_free), self.fixed[:, 2]]))[self.track]
        Jp[unknown, :, 2] = (blocks[2] * w[:, None, None])[unknown, :, 2]
        return r * w[:, None], Jc, Jp

    def solve(self, poses, g, X, scales, rounds=12):
        n, size = len(poses), 6 * len(poses) + 3
        m = len(self.xy)
        cols_c = np.concatenate([6 * self.photo[:, None] + np.arange(6),
                                 np.tile(6 * n + np.arange(3), (m, 1))], 1)
        cols_p = 3 * self.track[:, None] + np.arange(3)
        row = 2 * np.arange(m)[:, None, None] + np.arange(2)[None, :, None]
        spread = lambda J, c, width: csr_matrix((J.ravel(), (
            np.broadcast_to(row, J.shape).ravel(),
            np.broadcast_to(c[:, None, :], J.shape).ravel())), (2 * m, width))
        w_c = np.concatenate([1 / self.sigma.ravel() ** 2, 1 / LENS_SIGMA**2])
        damp = 1e-3
        for scale in scales:
            cost = self._cost(poses, g, X, scale)
            for _ in range(rounds):
                r, Jc, Jp = self._system(poses, g, X, scale)
                C, r = spread(Jc, cols_c, size), r.ravel()
                U = (C.T @ C).tocsc() + diags(w_c)
                bc = C.T @ r + w_c * np.concatenate([(poses - self.prior).ravel(), g])
                V = np.zeros((self.n, 3, 3))
                np.add.at(V, self.track, np.einsum("nri,nrj->nij", Jp, Jp))
                V[:, 2, 2] += 1 / HEIGHT_SIGMA**2
                V += np.eye(3) * 1e-9
                P = spread(Jp, cols_p, 3 * self.n)
                bp = P.T @ r
                bp[2:3 * self.n_free:3] += X[:self.n_free, 2] / HEIGHT_SIGMA**2
                W = (C.T @ P).tocsr()
                better = False
                for _ in range(8):
                    Vd = V.copy()
                    Vd[:, range(3), range(3)] *= 1 + damp
                    inv = np.linalg.inv(Vd)
                    at = 3 * np.arange(self.n)[:, None, None]
                    Vi = csr_matrix((inv.ravel(), (
                        np.broadcast_to(at + np.arange(3)[None, :, None], inv.shape).ravel(),
                        np.broadcast_to(at + np.arange(3)[None, None, :], inv.shape).ravel())))
                    WV = W @ Vi
                    S = (U + diags(U.diagonal() * damp) - WV @ W.T).tocsc()
                    try:
                        dc = -splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                                   options=dict(SymmetricMode=True)).solve(bc - WV @ bp)
                    except RuntimeError:      # singular: damp more
                        damp = max(damp, 1e-6) * 10
                        continue
                    dp = -(Vi @ (bp + W.T @ dc)).reshape(-1, 3)
                    trial = poses + dc[:-3].reshape(-1, 6), g + dc[-3:], X + dp
                    c2 = self._cost(*trial, scale)
                    if c2 < cost:
                        better = cost - c2 > 1e-4 * cost
                        poses, g, X = trial
                        cost, damp = c2, max(damp / 10, 1e-9)
                        break
                    damp = max(damp, 1e-6) * 10
                if not better:
                    break
        return poses, g, X


def dense_surface(prior, sigma, focal, size, work_px, pairs, points, poses, g):
    """Height map from every matched point, with the cameras already solved."""
    b = Bundle(prior, sigma, focal, size, sigma_px=work_px)
    b.set_points(*build_tracks(pairs, points, size, thin=False))
    X = b.triangulate(poses, g)
    r = np.linalg.norm(b.residual(poses, g, X), axis=1)
    worst = np.zeros(b.n)
    np.maximum.at(worst, b.track, r)
    # A height needs the two viewing directions to differ enough.
    lo, hi = np.full((b.n, 2), np.inf), np.full((b.n, 2), -np.inf)
    np.minimum.at(lo, b.track, poses[b.photo, :2])
    np.maximum.at(hi, b.track, poses[b.photo, :2])
    wide = np.linalg.norm(hi - lo, axis=1) > 0.12 * float(np.median(prior[:, 2]))
    ok = (worst < 3 * work_px) & wide & np.isfinite(X).all(1)
    return Surface.from_points(X[ok]) if ok.sum() >= 30 else None


def pair_errors(poses, lens, size, surface, pairs, points, height_play=1.2):
    """How far each pair's matches disagree on the ground, in metres, beyond what a height
    of `height_play` metres above or below the surface explains."""
    out = []
    for i, j, m in pairs:
        a = surface.locate(poses[i], lens, size, points[i][m[:, 0]].astype(float))
        b = surface.locate(poses[j], lens, size, points[j][m[:, 1]].astype(float))
        d = np.median(b - a, axis=0)
        base = poses[j, :2] - poses[i, :2]
        length = np.linalg.norm(base)
        if length > 0.1:
            along = float(d @ base) / length
            play = height_play * length / poses[i, 2]
            d = d - base / length * np.clip(along, -play, play)
        out.append(float(np.linalg.norm(d)))
    return np.array(out)


def adjust(prior, sigma, focal, size, results, points, gcps=(), work_px=1.0, log=print):
    """Solve everything together. Returns a dictionary; see the end of this function."""
    n = len(prior)
    poses, g = prior.copy(), np.zeros(3)
    height = float(np.median(prior[:, 2]))
    gsd = height / focal
    # Position errors here include what a wrong angle does on the ground.
    loose = np.hypot(np.minimum(sigma[:, 0], 1.0), height * sigma[:, 4])
    chosen, margin, scatter = settle(prior, lens_from(focal, g), size, results, points, loose)
    if scatter is not None:   # the shared part of the GPS error cannot be seen or removed here
        sigma = sigma.copy()
        sigma[:, :2] = np.minimum(sigma[:, :2], max(scatter, 0.05))
    pairs = [(*r["pair"], r["options"][k]) for r, k in zip(results, chosen) if k >= 0]
    dropped = sum(bool(r["options"]) for r in results) - len(pairs)
    surface, X = Surface.flat(), None

    def run(pairs, poses, g, first):
        b = Bundle(prior, sigma, focal, size, sigma_px=1.0 * work_px, gcps=gcps)
        if not pairs and not len(gcps):
            return poses, g, None, Surface.flat(), None
        obs = (build_tracks(pairs, points, size) if pairs
               else (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))))
        b.set_points(*obs)
        X = b.triangulate(poses, g)
        poses, g, X = b.solve(poses, g, X, (200, 30, 5) if first else (10, 3))
        # Throw out single wrong observations, then finish on what is left.
        bad = np.linalg.norm(b.residual(poses, g, X), axis=1) > 6 * work_px
        track, photo, xy = (v[~bad & (b.track < b.n_free)] for v in (b.track, b.photo, b.xy))
        many = np.bincount(track, minlength=b.n_free)[track] >= 2
        if many.any():
            _, t = np.unique(track[many], return_inverse=True)
            b.set_points(t, photo[many], xy[many])
            poses, g, X = b.solve(poses, g, b.triangulate(poses, g), (3,))
        free = X[:b.n_free]
        surf = Surface.from_points(free) if len(free) >= 10 else Surface.flat()
        return poses, g, X, surf, b

    log(f"  adjusting {n} photos together")
    limit = max(0.4, 8 * gsd)    # metres; less than half a panel
    e = np.zeros(0)
    for step in range(5):
        poses, g, X, surface, bundle = run(pairs, poses, g, step == 0)
        if not pairs:
            break
        e = pair_errors(poses, lens_from(focal, g), size, surface, pairs, points,
                        max(1.2, 2.0 * surface.roughness))
        if not (e > limit).any() or step == 4:
            break
        # The worst first: one wrong pair pulls its neighbours off as well.
        cut = max(limit, 0.4 * e.max()) if step < 3 else limit
        dropped += int((e > cut).sum())
        pairs = [p for p, v in zip(pairs, e) if v <= cut]
    if pairs and X is not None:
        surface = dense_surface(prior, sigma, focal, size, work_px, pairs, points, poses, g) or surface
    log(f"  adjustment: {len(pairs)} pairs used, {dropped} set aside")
    seen = bundle is not None and X is not None
    res = np.linalg.norm(bundle.residual(poses, g, X), axis=1) if seen else np.zeros(0)
    linked = np.zeros(n, bool)
    if seen:
        linked[bundle.photo] = True
    return dict(poses=poses, lens=lens_from(focal, g), surface=surface, pairs=pairs, pair_error=e,
                linked=linked, residual_px=res, scatter=scatter, dropped=dropped,
                unsure=linked & (margin < UNSURE_MARGIN),
                ambiguous=sum(r["ambiguous"] for r in results))
