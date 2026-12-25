"""Read position, angles and lens from EXIF and from DJI-style or senseFly XMP."""
import math
import os
import re
from dataclasses import dataclass, field

from PIL import Image

EXTENSIONS = {".jpg", ".jpeg", ".tif", ".tiff"}
FULL_FRAME_DIAGONAL_MM = 43.2666
# Published sensor figures, used only when the photo itself does not give enough.
SENSOR_WIDTH_MM = {"DSC-WX220": 6.17, "FC300X": 6.17, "FC330": 6.17, "FC6310": 13.2, "FC220": 6.17}
THERMAL_PIXEL_PITCH_MM = {"XT2": 0.017, "XT ": 0.017, "FLIR": 0.017}
THERMAL_PIXEL_PITCH_DEFAULT_MM = 0.012  # DJI H20T, H30T, M30T, M3T and Mavic 2 Enterprise Advanced
THERMAL_SIZES = {(640, 512), (512, 640), (640, 480), (336, 256), (160, 120), (1280, 1024)}


@dataclass
class Photo:
    path: str
    name: str
    width: int = 0
    height: int = 0
    make: str = ""
    model: str = ""
    kind: str = "rgb"                 # "rgb" or "thermal"
    lat: float | None = None
    lon: float | None = None
    gps_alt: float | None = None
    rel_alt: float | None = None      # height above the take-off point
    yaw: float | None = None          # degrees clockwise from true north, top of the image
    tilt: float | None = None         # degrees away from straight down, towards the top of the image
    roll: float | None = None         # degrees, positive looks to the left of the image
    angle_source: str = ""
    focal_px: float | None = None
    focal_source: str | None = None
    focal_mm: float | None = None
    sigma_xy: float | None = None     # metres, when the photo records its own accuracy
    sigma_z: float | None = None
    rtk: bool = False
    time: str = ""
    problems: list = field(default_factory=list)

    @property
    def off_nadir(self):
        """Angle between the viewing direction and straight down, in degrees."""
        if self.tilt is None:
            return None
        t, r = math.radians(self.tilt), math.radians(self.roll or 0)
        return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(t) * math.cos(r)))))


def parse_xmp(text):
    """Return {'prefix:Key': 'value'} for both ways XMP writes simple values."""
    out = {}
    for key, value in re.findall(r"<([\w.-]+:[\w.-]+)>([^<]*)</\1>", text):
        out[key] = value.strip()
    for key, _, value in re.findall(r"""([\w.-]+:[\w.-]+)\s*=\s*(["'])(.*?)\2""", text, re.S):
        out[key] = value.strip()
    return out


def _find(xmp, *names):
    """Look a value up by local name, ignoring which prefix the maker chose."""
    for name in names:
        for key, value in xmp.items():
            if key.split(":", 1)[1] == name:
                return value
    return None


def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def dms_to_degrees(dms, ref):
    d, m, s = (float(v) for v in dms)
    deg = d + m / 60 + s / 3600
    return -deg if str(ref).strip("\x00 ").upper() in ("S", "W") else deg


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def gimbal_to_angles(yaw, pitch, roll):
    """DJI gimbal angles (pitch -90 = straight down) to (yaw, tilt, roll).

    Near straight down some aircraft write roll 180 with yaw reversed; that is the
    same camera direction as roll 0, so it is folded back here.
    """
    roll = wrap180(roll or 0.0)
    if abs(roll) > 90:
        yaw, pitch, roll = yaw + 180, -180 - pitch, wrap180(roll + 180)
    return yaw % 360, pitch + 90.0, roll


def _raw_xmp(im, path):
    xmp = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
    if xmp is None and im.format == "TIFF":
        xmp = im.tag_v2.get(700)
    if xmp is None and im.format == "JPEG":
        with open(path, "rb") as f:
            head = f.read(1 << 20)
        a, b = head.find(b"<x:xmpmeta"), head.find(b"</x:xmpmeta>")
        xmp = head[a:b] if 0 <= a < b else b""
    if isinstance(xmp, str):
        return xmp
    return bytes(xmp or b"").decode("utf-8", "replace")


def _focal(p, exif, xmp):
    diag = math.hypot(p.width, p.height)
    focal_mm = p.focal_mm = _num(exif.get(37386)) or None
    f35 = _num(exif.get(41989))
    options = []
    calibrated = _num(_find(xmp, "CalibratedFocalLength"))
    if calibrated:
        options.append((calibrated, "xmp-calibrated"))
    res, unit = _num(exif.get(41486)), exif.get(41488)
    if focal_mm and res and unit in (2, 3):
        options.append((focal_mm * res / (25.4 if unit == 2 else 10.0), "exif-focal-plane"))
    if f35:
        options.append((f35 * diag / FULL_FRAME_DIAGONAL_MM, "exif-35mm"))
    if focal_mm and p.kind == "thermal":
        pitch = next((v for k, v in THERMAL_PIXEL_PITCH_MM.items()
                      if k in f"{p.make} {p.model} "), THERMAL_PIXEL_PITCH_DEFAULT_MM)
        options.append((focal_mm / pitch, "thermal-pixel-pitch"))
    if focal_mm and p.model in SENSOR_WIDTH_MM:
        options.append((focal_mm * max(p.width, p.height) / SENSOR_WIDTH_MM[p.model],
                        "sensor-table"))
    # A lens between 8 and 150 degrees diagonal; anything else is a broken tag.
    options = [(f, s) for f, s in options if 0.13 * diag < f < 7.2 * diag]
    if len(options) > 1 and options[0][1] == "xmp-calibrated":
        # DJI thermal files can carry the calibration of another sensor: distrust an outlier.
        if abs(math.log(options[0][0] / options[1][0])) > 0.15:
            p.problems.append("calibrated focal length disagrees with EXIF; EXIF used")
            options.pop(0)
    if options:
        p.focal_px, p.focal_source = options[0]


def _has_flir(im):
    return any(m == "APP1" and d[:5] == b"FLIR\x00" for m, d in getattr(im, "applist", []))


def read_photo(path, root=None):
    """Read one file. Missing values stay None; `problems` lists what looked wrong."""
    p = Photo(path=path, name=os.path.relpath(path, root) if root else os.path.basename(path))
    with Image.open(path) as im:
        p.width, p.height = im.size
        base = im.getexif()
        exif, gps = base.get_ifd(0x8769), base.get_ifd(0x8825)
        xmp = parse_xmp(_raw_xmp(im, path))
        mode, flir = im.mode, _has_flir(im)
    clean = lambda v: str(v or "").replace("\x00", "").strip()
    p.make, p.model = clean(base.get(271)), clean(base.get(272))
    p.time = clean(exif.get(36867) or base.get(306))

    source = (_find(xmp, "ImageSource") or "").lower()
    stem = os.path.splitext(os.path.basename(path))[0].upper()
    single_band_tiff = mode in ("F", "I", "I;16", "I;16B")
    size_says = (p.width, p.height) in THERMAL_SIZES
    if ("infrared" in source or "thermal" in source or flir or single_band_tiff
            or (size_says and (stem.endswith(("_T", "_IR")) or "DJI" in p.make.upper()
                               or "FLIR" in p.make.upper() or mode == "L"))):
        p.kind = "thermal"

    try:
        p.lat = dms_to_degrees(gps[2], gps[1])
        p.lon = dms_to_degrees(gps[4], gps[3])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        p.lat = p.lon = None
    lat = _num(_find(xmp, "GpsLatitude"))
    lon = _num(_find(xmp, "GpsLongitude", "GpsLongtitude"))  # DJI really wrote "Longtitude"
    if lat and lon:                   # more decimals than EXIF on DJI RTK aircraft
        if p.lat is None or math.hypot(lat - p.lat, lon - p.lon) < 1e-4:
            p.lat, p.lon = lat, lon
    if p.lat is not None and (not math.isfinite(p.lat + p.lon) or abs(p.lat) > 84
                              or abs(p.lon) > 180 or (p.lat == 0 and p.lon == 0)):
        p.lat = p.lon = None
    p.gps_alt = _num(gps.get(6))
    if p.gps_alt is not None and gps.get(5) in (b"\x01", 1):
        p.gps_alt = -p.gps_alt
    p.gps_alt = _num(_find(xmp, "AbsoluteAltitude")) if p.gps_alt is None else p.gps_alt
    p.rel_alt = _num(_find(xmp, "RelativeAltitude"))

    pitch = _num(_find(xmp, "GimbalPitchDegree"))
    yaw = _num(_find(xmp, "GimbalYawDegree"))
    if pitch is not None and yaw is not None:
        p.yaw, p.tilt, p.roll = gimbal_to_angles(yaw, pitch, _num(_find(xmp, "GimbalRollDegree")))
        p.angle_source = "gimbal"
    elif "sensefly" in " ".join(xmp).lower() or "Camera:Yaw" in xmp:
        # senseFly and Pix4D-style tags: pitch 0 is straight down.
        yaw, pitch = _num(_find(xmp, "Yaw")), _num(_find(xmp, "Pitch"))
        if yaw is not None and pitch is not None:
            p.yaw, p.tilt, p.roll = yaw % 360, pitch, _num(_find(xmp, "Roll")) or 0.0
            p.angle_source = "sensefly"

    std = [_num(_find(xmp, k)) for k in ("RtkStdLat", "RtkStdLon", "RtkStdHgt")]
    flag = _find(xmp, "RtkFlag")
    p.rtk = flag is not None and flag.strip() == "50"   # 50 is a fixed solution
    if flag is not None and _num(flag) and None not in std and max(std) > 0:
        p.sigma_xy, p.sigma_z = max(std[:2]), std[2]
    else:
        p.sigma_xy = _num(_find(xmp, "GPSXYAccuracy"))
        p.sigma_z = _num(_find(xmp, "GPSZAccuracy"))
    _focal(p, exif, xmp)
    return p


def scan(folder):
    """Read every photo below `folder`. Returns (photos, [(name, reason)])."""
    photos, rejected = [], []
    for base, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in EXTENSIONS:
                continue
            path = os.path.join(base, f)
            try:
                photos.append(read_photo(path, folder))
            except Exception as e:  # a damaged file must not stop the others
                rejected.append((os.path.relpath(path, folder), f"cannot be read: {e}"))
    return photos, rejected
