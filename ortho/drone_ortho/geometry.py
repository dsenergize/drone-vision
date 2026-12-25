"""Camera and map maths. All functions work on arrays.

World: x = easting, y = northing, z = height above the take-off level, metres.
Pose columns: x, y, z, yaw, tilt, roll (radians).
Lens: focal length in pixels, k1, k2 (OpenCV's radial model), centre of the image.
"""
import numpy as np
from pyproj import CRS, Proj, Transformer


def utm_crs(lat, lon):
    zone = min(60, int((lon + 180) // 6) + 1)
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def to_map(crs, lon, lat):
    return Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)


def grid_convergence(crs, lon, lat):
    """Degrees from true north to grid north. Subtract from a true azimuth."""
    return Proj(crs).get_factors(lon, lat).meridian_convergence


def _rotate(pose, v):
    """Camera-levelled frame (x right, y up in the image, z up) to world."""
    x, y, z = v
    r, t, a = pose[..., 5], pose[..., 4], pose[..., 3]
    x, z = x * np.cos(r) + z * np.sin(r), -x * np.sin(r) + z * np.cos(r)
    y, z = y * np.cos(t) - z * np.sin(t), y * np.sin(t) + z * np.cos(t)
    return x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a), z


def _unrotate(pose, v):
    x, y, z = v
    r, t, a = pose[..., 5], pose[..., 4], pose[..., 3]
    x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    y, z = y * np.cos(t) + z * np.sin(t), -y * np.sin(t) + z * np.cos(t)
    return x * np.cos(r) - z * np.sin(r), y, x * np.sin(r) + z * np.cos(r)


def lens_rays(lens, size, px):
    """Pixel to viewing direction in the camera-levelled frame, lens distortion removed."""
    f, k1, k2 = lens[..., 0], lens[..., 1], lens[..., 2]
    xd = (px[..., 0] - (size[0] - 1) / 2) / f
    yd = (px[..., 1] - (size[1] - 1) / 2) / f
    x, y = xd, yd
    for _ in range(8):
        r2 = np.minimum(x * x + y * y, 4.0)
        s = np.maximum(1 + r2 * (k1 + r2 * k2), 0.2)
        x, y = xd / s, yd / s
    return x, -y, -np.ones_like(x)


def pixel_to_ground(pose, lens, size, px, height=0.0):
    """Pixel (x, y) to map position on the plane `height` metres above the ground."""
    dx, dy, dz = _rotate(pose, lens_rays(lens, size, px))
    s = (pose[..., 2] - height) / np.maximum(-dz, 1e-3)
    return np.stack([pose[..., 0] + s * dx, pose[..., 1] + s * dy], -1)


def ground_to_pixel(pose, lens, size, xy, height=0.0):
    f, k1, k2 = lens[..., 0], lens[..., 1], lens[..., 2]
    z = np.broadcast_to(np.asarray(height - pose[..., 2]), np.shape(xy[..., 0]))
    x, y, z = _unrotate(pose, (xy[..., 0] - pose[..., 0], xy[..., 1] - pose[..., 1], z))
    d = np.maximum(-z, 1e-6)
    x, y = x / d, -y / d
    r2 = np.minimum(x * x + y * y, 4.0)
    s = 1 + r2 * (k1 + r2 * k2)
    return np.stack([f * x * s + (size[0] - 1) / 2, f * y * s + (size[1] - 1) / 2], -1)


def corners(size):
    w, h = size
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def edge_pixels(size, n=1):
    """Pixels along the edge of the photo, n per side."""
    c = corners(size)
    t = np.arange(n)[:, None] / n
    return np.concatenate([c[i] * (1 - t) + c[(i + 1) % 4] * t for i in range(4)])


def outline(pose, lens, size, n=1):
    """Map positions of the edge of the photo on flat ground."""
    return pixel_to_ground(pose, lens, size, edge_pixels(size, n))


def ground_size(pose, lens):
    """Metres on the ground covered by one pixel at the centre of each photo."""
    return pose[..., 2] / lens[..., 0]
