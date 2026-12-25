"""Choose between shifts that look equally good, for all photo pairs at once.

On a solar field most overlaps fit at several shifts, one panel apart. A single pair cannot
tell which is right. But every photo takes part in many pairs, and each geotag says roughly
where its photo belongs, so one small correction per photo is sought that agrees with some
candidate shift of every pair while staying close to the geotags.
"""
import numpy as np

from .geometry import pixel_to_ground

FIT_M = 0.25            # how well a correct shift is expected to agree
STEP_UP_M = 0.8          # half the usual height of panels above ground, see _whiten
SCORE_SCALE = 0.04      # difference in picture score worth one unit
SUPPORT_WEIGHT = 6.0     # cost of a shift that hardly any matched points support
WORST = 9.0             # one pair can never cost more than this, so a wrong pair cannot rule


def shifts(poses, lens, size, results, points):
    """For each pair, the correction each candidate asks for: c_i - c_j = shift."""
    out = []
    for r in results:
        i, j = r["pair"]
        out.append(np.array([np.median(
            pixel_to_ground(poses[j], lens, size, points[j][m[:, 1]].astype(float))
            - pixel_to_ground(poses[i], lens, size, points[i][m[:, 0]].astype(float)), axis=0)
            for m in r["options"]]).reshape(-1, 2))
    return out


def _whiten(poses, ij):
    """Per pair, the 2x2 matrix that turns a shift into units of its expected error.

    A pair may have matched the panels or the ground between them. The two differ by a shift
    along the line between the cameras, so agreement counts for less in that direction.
    """
    base = poses[ij[:, 1], :2] - poses[ij[:, 0], :2]
    length = np.linalg.norm(base, axis=1)
    u = base / np.maximum(length, 1e-6)[:, None]
    along = 1 / (FIT_M + 0.5 * STEP_UP_M * length / poses[ij[:, 0], 2])
    uu = u[:, :, None] * u[:, None, :]
    return along[:, None, None] * uu + (np.eye(2) - uu) / FIT_M


def settle(poses, lens, size, results, points, sigma_m, sweeps=25):
    """Returns (chosen option per pair or -1, margin per photo, scatter of the geotags in metres).

    Done twice: the first pass shows how much the geotags of this flight really scatter,
    which is usually far less than their stated error because most of that is shared.

    The margin is how much worse the next-best different place for a photo fits. Near zero
    means the photo could as well sit one panel further along.
    """
    n = len(poses)
    res = [r for r in results if r["options"]]
    v = shifts(poses, lens, size, res, points)
    most = max((len(x) for x in v), default=1)
    V = np.full((len(res), most, 2), 1e6)
    S = np.zeros((len(res), most))
    for k, (x, r) in enumerate(zip(v, res)):
        V[k, :len(x)] = x
        s = np.array(r["scores"][:len(x)])
        n_pts = np.array(r["support"][:len(x)], float)
        S[k, :len(x)] = (s.max() - s) / SCORE_SCALE + SUPPORT_WEIGHT * (1 - n_pts / n_pts.max())
    ij = np.array([r["pair"] for r in res]).reshape(-1, 2)
    A = _whiten(poses, ij)
    links = [[] for _ in range(n)]
    for k, (i, j) in enumerate(ij):
        links[i].append((k, j, 1.0))
        links[j].append((k, i, -1.0))
    active = [i for i in range(n) if links[i]]
    c, margin = _search(n, active, links, V, S, A, sigma_m, sweeps)
    scatter = None
    if len(active) >= 8:
        a = c[active] - np.median(c[active], axis=0)
        scatter = 1.4826 * float(np.median(np.abs(a)))
        c, margin = _search(n, active, links, V, S, A, np.minimum(sigma_m, max(2 * scatter, 0.3)), sweeps)
    d = c[ij[:, 0]][:, None] - c[ij[:, 1]][:, None] - V
    d = np.linalg.norm(np.einsum("kab,kob->koa", A, d), axis=2)
    pick = (d**2 + S).argmin(1)
    far = d[np.arange(len(res)), pick] > 2.5
    chosen = iter(np.where(far, -1, pick))
    return [int(next(chosen)) if r["options"] else -1 for r in results], margin, scatter


def _search(n, active, links, V, S, A, sigma_m, sweeps):
    """Move one photo at a time to its cheapest place until nothing changes."""
    c, margin = np.zeros((n, 2)), np.full(n, np.inf)

    def costs(i, places):
        """Cost of putting photo i at each place, given the others."""
        ks = np.array([a[0] for a in links[i]])
        other = c[[a[1] for a in links[i]]]
        sign = np.array([a[2] for a in links[i]])
        want = other[:, None] + sign[:, None, None] * V[ks]        # pair, option, 2
        d = np.einsum("kab,pkob->pkoa", A[ks], places[:, None, None] - want[None])
        e = np.minimum((d**2).sum(-1) + S[ks][None], WORST)
        best = e.argmin(-1)
        return e.min(-1).sum(-1) + (places**2).sum(-1) / sigma_m[i] ** 2, want, best, e

    for sweep in range(sweeps):
        moved = 0.0
        for i in active if sweep % 2 == 0 else active[::-1]:
            ks = [a[0] for a in links[i]]
            want = (c[[a[1] for a in links[i]]][:, None]
                    + np.array([a[2] for a in links[i]])[:, None, None] * V[ks]).reshape(-1, 2)
            want = want[np.abs(want).max(1) < 1e4]
            places = np.concatenate([c[i:i + 1], want])
            ks = np.array(ks)
            for _ in range(3):       # refine every place to the mean of what agrees with it
                _, w, best, e = costs(i, places)
                pick = np.take_along_axis(w[None], best[..., None, None], 2)[..., 0, :]
                W = A[ks] @ A[ks] * (e.min(-1) < WORST)[..., None, None]
                H = W.sum(1) + np.eye(2) / sigma_m[i] ** 2
                places = np.linalg.solve(H, np.einsum("pkab,pkb->pa", W, pick)[..., None])[..., 0]
            cost = costs(i, places)[0]
            b = int(cost.argmin())
            far = np.linalg.norm(places - places[b], axis=1) > 0.4
            margin[i] = float((cost[far] - cost[b]).min()) if far.any() else np.inf
            moved = max(moved, float(np.linalg.norm(places[b] - c[i])))
            c[i] = places[b]
        if moved < 0.01:
            break
    return c, margin
