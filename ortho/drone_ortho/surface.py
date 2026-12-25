"""A coarse height map of the site, from the points matched between photos."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import pixel_to_ground


class Surface:
    def __init__(self, x0, y1, cell, z):
        self.x0, self.y1, self.cell, self.z = x0, y1, cell, z.astype(np.float32)
        self.roughness = 0.0    # usual height difference between points and this surface

    @classmethod
    def flat(cls, z=0.0):
        return cls(0.0, 0.0, 1.0, np.full((1, 1), z))

    @classmethod
    def from_points(cls, pts, cell=3.0, margin=40.0):
        """Height of the taller points near each cell, smoothed; holes take the nearest value.

        Taller, because the panels are what must be in the right place, not the grass below.
        """
        lo, hi = pts[:, :2].min(0) - margin, pts[:, :2].max(0) + margin
        cell = max(cell, float((hi - lo).max()) / 1500)
        w, h = np.ceil((hi - lo) / cell).astype(int) + 1
        gx, gy = np.meshgrid(lo[0] + np.arange(w) * cell, hi[1] - np.arange(h) * cell)
        # Drop points far from their neighbours: wrong matches and birds.
        k = min(12, len(pts))
        tree = cKDTree(pts[:, :2])
        near = pts[tree.query(pts[:, :2], k=k)[1].reshape(len(pts), k), 2]
        mid = np.median(near, axis=1)
        spread = np.maximum(np.median(np.abs(near - mid[:, None]), axis=1), 0.3)
        good = np.abs(pts[:, 2] - mid) <= 4 * spread
        pts = pts[good] if good.sum() >= 10 else pts
        k = min(15, len(pts))
        d, idx = cKDTree(pts[:, :2]).query(np.c_[gx.ravel(), gy.ravel()], k=k)
        z = np.quantile(pts[idx.reshape(len(d), k), 2], 0.75, axis=1).reshape(h, w)
        z = cv2.GaussianBlur(z.astype(np.float32), (0, 0), 1.0)
        out = cls(lo[0], hi[1], cell, z)
        out.roughness = 1.4826 * float(np.median(np.abs(pts[:, 2] - out.at(pts[:, :2]))))
        return out

    def at(self, xy):
        """Height at map positions, bilinear, flat beyond the edge."""
        shape = xy.shape[:-1]
        c = np.clip((xy[..., 0] - self.x0) / self.cell, 0, self.z.shape[1] - 1).ravel()
        r = np.clip((self.y1 - xy[..., 1]) / self.cell, 0, self.z.shape[0] - 1).ravel()
        c0 = np.minimum(c.astype(int), max(self.z.shape[1] - 2, 0))
        r0 = np.minimum(r.astype(int), max(self.z.shape[0] - 2, 0))
        c1, r1 = np.minimum(c0 + 1, self.z.shape[1] - 1), np.minimum(r0 + 1, self.z.shape[0] - 1)
        fc, fr = c - c0, r - r0
        z = self.z
        out = ((z[r0, c0] * (1 - fc) + z[r0, c1] * fc) * (1 - fr)
               + (z[r1, c0] * (1 - fc) + z[r1, c1] * fc) * fr)
        return out.reshape(shape)

    def locate(self, pose, lens, size, px, rounds=4):
        """Pixel to map position on this surface."""
        z = np.zeros(np.broadcast_shapes(px.shape[:-1], np.shape(pose[..., 0])))
        for _ in range(rounds):
            xy = pixel_to_ground(pose, lens, size, px, z)
            z = self.at(xy)
        return pixel_to_ground(pose, lens, size, px, z)
