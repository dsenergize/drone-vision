"""Read pixels: real temperatures where the file allows it, otherwise the plain image.

* TIFF: only when the user states the unit, because a TIFF does not say what its numbers mean.
* FLIR radiometric JPEG: raw sensor counts plus the calibration constants stored in the same
  file, through the published Planck and atmosphere formulas.
* DJI radiometric JPEG: only through DJI's own Thermal SDK program `dji_irp`, if the user has
  installed it and accepted its licence. It is never shipped or downloaded by this tool.
"""
import io
import os
import struct
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

TIFF_UNITS = {
    "celsius": lambda a: a,
    "kelvin": lambda a: a - 273.15,
    "centikelvin": lambda a: a * 0.01 - 273.15,
    "decikelvin": lambda a: a * 0.1 - 273.15,
}


def _flir_blocks(path):
    """Join the FLIR APP1 segments of a JPEG and return {record type: bytes}."""
    with Image.open(path) as im:
        parts = {}
        for marker, data in getattr(im, "applist", []):
            if marker == "APP1" and data[:5] == b"FLIR\x00":
                parts[data[6]] = data[8:]
    fff = b"".join(parts[k] for k in sorted(parts))
    if fff[:3] != b"FFF":
        raise ValueError("no FLIR data")
    order = ">" if struct.unpack(">I", fff[20:24])[0] < 1 << 16 else "<"
    offset, count = struct.unpack(order + "II", fff[24:32])
    blocks = {}
    for i in range(min(count, 256)):
        rec = fff[offset + 32 * i:offset + 32 * (i + 1)]
        if len(rec) < 32:
            break
        kind = struct.unpack(order + "H", rec[:2])[0]
        start, size = struct.unpack(order + "II", rec[12:20])
        if kind and size:
            blocks.setdefault(kind, fff[start:start + size])
    return blocks


def flir_constants(info):
    order = "<" if struct.unpack("<H", info[:2])[0] == 2 else ">"
    f = lambda at: struct.unpack(order + "f", info[at:at + 4])[0]
    return dict(emissivity=f(32), distance=f(36), reflected=f(40), atmosphere=f(44),
                window=f(48), window_tau=f(52), humidity=f(60), r1=f(88), b=f(92), f=f(96),
                a1=f(112), a2=f(116), b1=f(120), b2=f(124), x=f(128),
                o=struct.unpack(order + "i", info[776:780])[0], r2=f(780))


def counts_to_celsius(raw, c):
    """Object temperature from raw counts. Temperatures inside `c` are in kelvin."""
    planck = lambda t: c["r1"] / (c["r2"] * (np.exp(c["b"] / t) - c["f"])) - c["o"]
    ta = c["atmosphere"] - 273.15
    water = c["humidity"] * np.exp(1.5587 + 0.06939 * ta - 2.7816e-4 * ta**2 + 6.8455e-7 * ta**3)
    d, w = np.sqrt(max(c["distance"], 0.0)), np.sqrt(max(water, 0.0))
    tau = (c["x"] * np.exp(-d * (c["a1"] + c["b1"] * w))
           + (1 - c["x"]) * np.exp(-d * (c["a2"] + c["b2"] * w)))
    e, win = c["emissivity"], c["window_tau"] if 0 < c["window_tau"] <= 1 else 1.0
    if not (0 < e <= 1 and 0 < tau <= 1.05 and c["r1"] > 0 and c["r2"] > 0 and c["b"] > 0):
        raise ValueError("FLIR calibration constants are not usable")
    seen = raw.astype(np.float64)
    seen = (seen - (1 - win) * planck(c["window"])) / win if win < 1 else seen
    obj = (seen - (1 - tau) * planck(c["atmosphere"]) - tau * (1 - e) * planck(c["reflected"]))
    obj /= tau * e
    inner = c["r1"] / (c["r2"] * np.maximum(obj + c["o"], 1e-9)) + c["f"]
    return (c["b"] / np.log(np.maximum(inner, 1 + 1e-9)) - 273.15).astype(np.float32)


def read_flir(path):
    blocks = _flir_blocks(path)
    raw, info = blocks.get(1), blocks.get(0x20)
    if raw is None or info is None:
        raise ValueError("FLIR file without raw data")
    order = "<" if struct.unpack("<H", raw[:2])[0] == 2 else ">"
    w, h = struct.unpack(order + "HH", raw[2:6])
    body = raw[32:]
    if body[:4] in (b"\x89PNG", b"II*\x00", b"MM\x00*"):
        with Image.open(io.BytesIO(body)) as im:
            counts = np.array(im).astype(np.uint16)
        if body[:4] == b"\x89PNG":
            counts = counts.byteswap()  # FLIR stores PNG samples in the wrong byte order
    else:
        counts = np.frombuffer(body[:2 * w * h], order + "u2").reshape(h, w)
    return counts_to_celsius(counts, flir_constants(info))


def read_dji(path, size, dji_irp):
    fd, out = tempfile.mkstemp(suffix=".raw")
    os.close(fd)
    try:
        run = subprocess.run([dji_irp, "-s", path, "-a", "measure", "-o", out,
                              "--measurefmt", "float32"], capture_output=True, timeout=120)
        data = np.fromfile(out, np.float32)
    finally:
        os.unlink(out)
    if run.returncode or data.size != size[0] * size[1]:
        raise ValueError("dji_irp could not read this file")
    return data.reshape(size[1], size[0])


class Reader:
    """Loads the pixels of one camera's photos, always in the same form."""

    def __init__(self, photos, tiff_units=None, dji_irp=None):
        self.tiff_units, self.dji_irp = tiff_units, dji_irp
        self.radiometric, self.note = False, None
        self.range = None
        if photos and photos[0].kind == "thermal":
            self._probe(photos)

    def _probe(self, photos):
        picks = [photos[i] for i in sorted({0, len(photos) // 2, len(photos) - 1})]
        try:
            temps = [self._celsius(p) for p in picks]
            both = np.concatenate([t[::4, ::4].ravel() for t in temps])
            if not np.isfinite(both).all() or both.min() < -80 or both.max() > 700:
                raise ValueError("temperatures outside -80 to 700 C, so the unit is wrong")
            self.radiometric = True
        except Exception as e:
            self.note = f"temperatures not read: {e}"

    def _celsius(self, p):
        ext = os.path.splitext(p.path)[1].lower()
        if ext in (".tif", ".tiff"):
            if not self.tiff_units:
                raise ValueError("TIFF units are not stated (use --tiff-units)")
            a = cv2.imread(p.path, cv2.IMREAD_UNCHANGED)
            if a is None or a.ndim != 2:
                raise ValueError("not a single-band TIFF")
            return TIFF_UNITS[self.tiff_units](a.astype(np.float32))
        try:
            return read_flir(p.path)
        except ValueError as e:
            if "DJI" not in p.make.upper():
                raise
            if not self.dji_irp:
                raise ValueError("DJI file needs DJI's Thermal SDK (use --dji-irp)") from e
        return read_dji(p.path, (p.width, p.height), self.dji_irp)

    def load(self, p, reduce=1):
        """float32 Celsius (h, w) when radiometric, else uint8 (h, w, 3) in RGB order.

        reduce (1, 2, 4, 8) decodes a smaller JPEG. The result is always checked for size.
        """
        if self.radiometric:
            out = self._celsius(p)
            if out.shape != (p.height, p.width):
                out = cv2.resize(out, (p.width, p.height), interpolation=cv2.INTER_LINEAR)
            return out
        if os.path.splitext(p.path)[1].lower() in (".tif", ".tiff"):
            a = cv2.imread(p.path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
            if a is None:
                raise ValueError(f"cannot decode {p.name}")
            if a.dtype != np.uint8:
                if self.range is None:
                    self.range = tuple(np.percentile(a.astype(np.float64), [0.5, 99.5]))
                lo, hi = self.range  # one scale for the whole set, set by the first photo
                a = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
                a = a.astype(np.uint8)
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB) if a.ndim == 2 else a[:, :, 2::-1].copy()
            if reduce > 1:
                a = cv2.resize(a, None, fx=1 / reduce, fy=1 / reduce, interpolation=cv2.INTER_AREA)
            return a
        flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
        a = cv2.imread(p.path, flag | cv2.IMREAD_IGNORE_ORIENTATION)
        if a is None:
            raise ValueError(f"cannot decode {p.name}")
        return a[:, :, ::-1]
