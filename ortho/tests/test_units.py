"""Metadata parsing, map maths, temperatures and file checks. Fast."""
import io
import math
import os
import stat
import struct

import cv2
import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

import synth
from drone_ortho import Refused, metadata, odm, radiometry
from drone_ortho.geometry import (grid_convergence, ground_size, ground_to_pixel, pixel_to_ground,
                                  to_map, utm_crs)
from drone_ortho.match import choose_pairs, gated_matches, masked_ncc
from drone_ortho.metadata import dms_to_degrees, gimbal_to_angles, parse_xmp, read_photo
from drone_ortho.mosaic import check_cog, finish_cog
from drone_ortho.prepare import group_cameras, read_points, refuse_if_bad, refuse_low_overlap, reject
from drone_ortho.surface import Surface


def photo(tmp_path, name="DJI_0001_T.jpg", lat=47.0, lon=9.7, pitch=-90.0, yaw=30.0, size=(640, 512),
          source="InfraredCamera", rtk=None, f35=40):
    path = str(tmp_path / name)
    meta = synth.xmp(yaw, pitch, 35.0, lat or 0, lon or 0, source, rtk)
    synth.save_photo(path, np.zeros((size[1], size[0], 3), np.uint8), lat, lon, 435.0, f35, 9.1,
                     "2026:06:01 10:00:00", meta)
    return read_photo(path)


# --- metadata ---

def test_xmp_attribute_and_element_forms():
    x = parse_xmp("<a drone-dji:GimbalYawDegree=\"+12.5\" b:C='x'/><drone-dji:Alt>+3</drone-dji:Alt>")
    assert x["drone-dji:GimbalYawDegree"] == "+12.5" and x["b:C"] == "x" and x["drone-dji:Alt"] == "+3"


def test_dms_south_and_west_are_negative():
    assert dms_to_degrees((10, 30, 36), "N") == pytest.approx(10.51)
    assert dms_to_degrees((10, 30, 36), "S") == pytest.approx(-10.51)
    assert dms_to_degrees((10, 30, 36), "W\x00") == pytest.approx(-10.51)


def test_gimbal_angles():
    assert gimbal_to_angles(-90, -90, 0) == (270, 0, 0)
    assert gimbal_to_angles(10, -60, 0) == (10, 30, 0)       # looks 30 degrees ahead
    yaw, tilt, roll = gimbal_to_angles(10, -90, 180)         # gimbal flipped over
    assert (yaw, tilt, roll) == (190, 0, 0)


def test_reads_dji_photo(tmp_path):
    p = photo(tmp_path)
    assert p.kind == "thermal" and (p.width, p.height) == (640, 512)
    assert p.lat == pytest.approx(47.0, abs=1e-8) and p.lon == pytest.approx(9.7, abs=1e-8)
    assert p.rel_alt == 35 and p.yaw == 30 and p.tilt == 0 and not p.rtk
    # 40 mm on full frame is a 56.8 degree diagonal.
    assert 2 * math.degrees(math.atan(math.hypot(640, 512) / 2 / p.focal_px)) == pytest.approx(56.8, abs=0.1)


def test_rtk_accuracy_is_read(tmp_path):
    p = photo(tmp_path, rtk=0.014)
    assert p.rtk and p.sigma_xy == 0.014 and p.sigma_z == 0.028


def test_float_tiff_keeps_exif(tmp_path):
    path = str(tmp_path / "a_T.tif")
    synth.save_photo(path, np.full((512, 640), 21.5, np.float32), 47.0, 9.7, 435, 40, 9.1,
                     "2026:06:01 10:00:00", synth.xmp(0, -90, 35, 47.0, 9.7, "InfraredCamera"))
    p = read_photo(path)
    assert p.kind == "thermal" and p.focal_px and p.rel_alt == 35


def test_photo_without_gps_is_rejected(tmp_path):
    p = photo(tmp_path, lat=None)
    good, bad = reject([p], True)
    assert not good and bad[0][1] == "no GPS position"


def test_oblique_is_rejected_and_set_refused(tmp_path):
    ps = [photo(tmp_path, f"DJI_{i}_T.jpg", pitch=-45.0) for i in range(4)]
    good, bad = reject(ps, True)
    assert not good and "45 degrees" in bad[0][1]
    with pytest.raises(Refused, match="4 x oblique view"):
        refuse_if_bad("site", good, bad)


def test_thermal_and_rgb_never_share_a_group(tmp_path):
    a = [photo(tmp_path, f"DJI_{i}_T.jpg") for i in range(2)]
    b = [photo(tmp_path, f"DJI_{i}_W.jpg", size=(1200, 900), source="WideCamera", f35=24) for i in range(3)]
    c = [photo(tmp_path, f"DJI_{i}_Z.jpg", size=(1200, 900), source="ZoomCamera", f35=162) for i in range(2)]
    cams = group_cameras(a + b + c)
    assert [(x.name, len(x.photos)) for x in cams] == [("rgb", 3), ("rgb-2", 2), ("thermal", 2)]


def test_wrong_calibrated_focal_length_is_ignored():
    p = metadata.Photo("x", "x", 640, 512, kind="thermal")
    metadata._focal(p, {41989: 40}, {"d:CalibratedFocalLength": "3666.0"})
    assert p.focal_source == "exif-35mm" and p.problems


# --- map maths ---

def test_utm_zone_and_convergence():
    assert utm_crs(47, 9.7).to_epsg() == 32632 and utm_crs(-33, 18.4).to_epsg() == 32734
    crs = utm_crs(47, 9.7)
    x0, y0 = to_map(crs, 9.7, 47.0)
    x1, y1 = to_map(crs, 9.7, 47.001)            # true north
    assert math.degrees(math.atan2(x1 - x0, y1 - y0)) == pytest.approx(
        -grid_convergence(crs, 9.7, 47.0), abs=1e-3)


def test_directions_on_the_ground():
    lens, size = np.array([500.0, 0, 0]), (641, 513)
    centre, top, right = np.array([320.0, 256]), np.array([320.0, 156]), np.array([420.0, 256])
    north = np.array([100.0, 200, 50, 0, 0, 0])
    np.testing.assert_allclose(pixel_to_ground(north, lens, size, centre), [100, 200])
    np.testing.assert_allclose(pixel_to_ground(north, lens, size, top), [100, 210])
    np.testing.assert_allclose(pixel_to_ground(north, lens, size, right), [110, 200])
    east = north + [0, 0, 0, math.pi / 2, 0, 0]
    np.testing.assert_allclose(pixel_to_ground(east, lens, size, top), [110, 200], atol=1e-9)
    ahead = north + [0, 0, 0, 0, math.radians(10), 0]
    np.testing.assert_allclose(pixel_to_ground(ahead, lens, size, centre),
                               [100, 200 + 50 * math.tan(math.radians(10))])


def test_projection_round_trip():
    rng = np.random.default_rng(0)
    pose = np.array([5e5, 5.2e6, 40, 1.1, 0.1, -0.07])
    lens, size = np.array([800.0, -0.05, 0.02]), (1200, 900)
    px = rng.uniform([0, 0], size, (200, 2))
    for h in (0.0, 1.5):
        back = ground_to_pixel(pose, lens, size, pixel_to_ground(pose, lens, size, px, h), h)
        np.testing.assert_allclose(back, px, atol=0.01)
    assert ground_size(pose, lens) == pytest.approx(0.05)


def test_surface_places_pixels_on_a_slope():
    x, y = np.meshgrid(np.arange(0, 100, 2.0), np.arange(0, 100, 2.0))
    pts = np.c_[x.ravel(), y.ravel(), 0.1 * x.ravel()]
    s = Surface.from_points(pts)
    at = np.array([[50.0, 50.0]])
    assert s.at(at)[0] == pytest.approx(5.0, abs=0.35)
    pose, lens = np.array([50.0, 50, 60, 0, 0, 0]), np.array([800.0, 0, 0])
    g = s.locate(pose, lens, (1200, 900), np.array([[900.0, 300.0]]))
    np.testing.assert_allclose(ground_to_pixel(pose, lens, (1200, 900), g, s.at(g)), [[900, 300]], atol=0.05)


def test_gcp_file(tmp_path):
    f = tmp_path / "gcp.txt"
    f.write_text("EPSG:4326\n9.7 47.0 400 10 20 a.jpg P1\n9.7 47.0 400 30 40 b.jpg P1\n")
    x, y, seen = read_points(str(f), utm_crs(47, 9.7))["P1"]
    assert (x, y) == pytest.approx(to_map(utm_crs(47, 9.7), 9.7, 47.0)) and len(seen) == 2


# --- matching guards ---

def test_no_match_beyond_what_geotags_allow():
    d = np.eye(20, 128, dtype=np.float32) * 200
    g = np.c_[np.arange(20) * 5.0, np.zeros(20)]
    assert len(gated_matches(g, d, g + [0.5, 0], d, radius=1.0)) == 20
    assert len(gated_matches(g, d, g + [3.0, 0], d, radius=1.0)) == 0


def test_repeated_points_are_dropped_but_unique_ones_kept():
    d = np.zeros((10, 128), np.float32)
    d[:, 0] = 200                      # nine identical panels ...
    d[4] = 0
    d[4, 7] = 200                      # ... and one that differs
    g = np.c_[np.arange(10) * 1.0, np.zeros(10)]
    m = gated_matches(g, d, g, d, radius=3.0, same=0.1)
    assert m.tolist() == [[4, 4]]


def test_masked_ncc_finds_shift():
    rng = np.random.default_rng(1)
    big = cv2.GaussianBlur(rng.normal(size=(140, 160)).astype(np.float32), (0, 0), 1.5)
    a, b = big[20:120, 20:140], big[13:113, 25:145]   # b shows the same thing 7 lower, 5 to the left
    m = np.ones_like(a)
    m[:, :30] = 0
    s = masked_ncc(a, m, b, np.ones_like(b), 12)
    dy, dx = np.array(np.unravel_index(s.argmax(), s.shape)) - 12
    assert (dx, dy) == (-5, 7) and s.max() > 0.99


def test_low_overlap_is_refused():
    poses = np.array([[x, 0, 30, 0, 0, 0] for x in np.arange(0, 200, 25.0)])
    _, best = choose_pairs(poses, np.array([800.0, 0, 0]), (640, 512))
    with pytest.raises(Refused, match="too little overlap"):
        refuse_low_overlap("thermal", best)


# --- temperatures ---

CONST = dict(emissivity=0.95, distance=20.0, reflected=253.15, atmosphere=295.15, window=295.15,
             window_tau=1.0, humidity=0.5, r1=17096.453, b=1428.0, f=1.0, a1=0.006569, a2=0.01262,
             b1=-0.002276, b2=-0.00667, x=1.9, o=-342, r2=0.046642166)


def flir_file(path, counts):
    info = bytearray(1000)
    info[:2] = struct.pack("<H", 2)
    for key, at in dict(emissivity=32, distance=36, reflected=40, atmosphere=44, window=48, window_tau=52,
                        humidity=60, r1=88, b=92, f=96, a1=112, a2=116, b1=120, b2=124, x=128, r2=780).items():
        info[at:at + 4] = struct.pack("<f", CONST[key])
    info[776:780] = struct.pack("<i", CONST["o"])
    h, w = counts.shape
    raw = struct.pack("<HHH", 2, w, h).ljust(32, b"\0") + counts.astype("<u2").tobytes()
    head = b"FFF\0".ljust(20, b"\0") + struct.pack(">III", 100, 64, 2)
    rec = lambda kind, start, size: struct.pack(">HHIIIIIII", kind, 0, 0, 0, start, size, 0, 0, 0)[:32]
    body = head.ljust(64, b"\0") + rec(1, 128, len(raw)) + rec(0x20, 128 + len(raw), len(info)) + raw + info
    jpg = io.BytesIO()
    Image.new("L", (w, h)).save(jpg, "JPEG")
    jpg = jpg.getvalue()
    parts = [body[i:i + 60000] for i in range(0, len(body), 60000)]
    seg = b"".join(b"\xff\xe1" + struct.pack(">H", len(p) + 10) + b"FLIR\0\1" + bytes([i, len(parts) - 1]) + p
                   for i, p in enumerate(parts))
    path.write_bytes(jpg[:2] + seg + jpg[2:])


def test_flir_file_gives_the_temperature_that_made_it(tmp_path):
    truth = np.linspace(-10, 120, 320 * 256).reshape(256, 320)
    c = dict(CONST)
    planck = lambda t: c["r1"] / (c["r2"] * (np.exp(c["b"] / (t + 273.15)) - c["f"])) - c["o"]
    # Transmission written out independently of the reader.
    ta = c["atmosphere"] - 273.15
    w = math.sqrt(c["humidity"] * math.exp(1.5587 + .06939 * ta - 2.7816e-4 * ta**2 + 6.8455e-7 * ta**3))
    tau = (c["x"] * math.exp(-math.sqrt(20) * (c["a1"] + c["b1"] * w))
           + (1 - c["x"]) * math.exp(-math.sqrt(20) * (c["a2"] + c["b2"] * w)))
    counts = tau * .95 * planck(truth) + tau * .05 * planck(-20.0) + (1 - tau) * planck(22.0)
    f = tmp_path / "flir.jpg"
    flir_file(f, np.round(counts))
    np.testing.assert_allclose(radiometry.read_flir(str(f)), truth, atol=0.05)


def test_dji_needs_the_users_own_sdk(tmp_path):
    p = photo(tmp_path)
    r = radiometry.Reader([p])
    assert not r.radiometric and "Thermal SDK" in r.note
    assert r.load(p).dtype == np.uint8
    # A stand-in for DJI's program, with the same command line.
    tool = tmp_path / "dji_irp"
    tool.write_text("#!/bin/sh\nhead -c 1310720 /dev/zero > \"$6\"\n")
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    r = radiometry.Reader([p], dji_irp=str(tool))
    assert r.radiometric and r.load(p).shape == (512, 640)


def test_tiff_unit_must_be_stated_and_plausible(tmp_path):
    path = str(tmp_path / "a_T.tif")
    synth.save_photo(path, np.full((512, 640), 300.0, np.float32), 47.0, 9.7, 435, 40, 9.1,
                     "2026:06:01 10:00:00", synth.xmp(0, -90, 35, 47.0, 9.7, "InfraredCamera"))
    p = read_photo(path)
    assert not radiometry.Reader([p]).radiometric
    r = radiometry.Reader([p], "kelvin")
    assert r.radiometric and r.load(p)[0, 0] == pytest.approx(26.85, abs=1e-3)
    assert not radiometry.Reader([p], "centikelvin").radiometric      # would be -270 C


# --- output files and OpenDroneMap wrapper ---

def test_cog_check(tmp_path):
    src, out = str(tmp_path / "a.tif"), str(tmp_path / "b.tif")
    with rasterio.open(src, "w", driver="GTiff", width=1500, height=1200, count=1, dtype="float32",
                       nodata=-9999, crs="EPSG:32632", transform=from_origin(5e5, 5e6, .05, .05)) as d:
        d.write(np.random.default_rng(0).normal(30, 5, (1, 1200, 1500)).astype(np.float32))
    assert check_cog(src)
    finish_cog(src, out, {"RADIOMETRIC": "YES"}, 1, 1)
    assert check_cog(out) == []
    from rio_cogeo.cogeo import cog_validate
    assert cog_validate(out)[0]
    with rasterio.open(out) as d:
        assert d.tags()["RADIOMETRIC"] == "YES" and d.nodata == -9999


def test_odm_parts_hold_with_their_overlap():
    x, y = np.meshgrid(np.arange(20) * 10.0, np.arange(15) * 10.0)
    xy = np.column_stack([x.ravel(), y.ravel()])
    most = odm.most_photos(4, 20)
    split, overlap = odm.split_size(xy, most, 40.0)
    assert 10 < split < most and overlap < 25
    # A square part of `split` photos in the middle, with everything within the overlap.
    half = 5.0 * np.sqrt(split)
    d = np.linalg.norm(np.maximum(np.abs(xy - [95, 75]) - half, 0), axis=1)
    assert (d <= overlap).sum() <= 1.15 * most
    assert odm.split_size(xy[:50], most, 40.0)[0] == 50                # small sites stay whole
    assert odm.most_photos(8, 20) == 2 * most


def test_odm_solver_and_options(tmp_path):
    import argparse
    cam, = group_cameras([photo(tmp_path, f"DJI_{i}_T.jpg") for i in range(3)])
    o = argparse.Namespace(split=1, max_memory_gb=4.0, threads=3, solver="auto")
    args, split = odm.options(cam, utm_crs(47, 9.7), 0.05, o, 30.2, True, False)
    assert split == 1 and args[args.index("--split") + 1] == "1"
    assert args[args.index("--max-concurrency") + 1] == "1"
    assert args[args.index("--sfm-algorithm") + 1] == odm.pick_solver(cam) == "planar"
    assert "--texturing-skip-global-seam-leveling" in args            # keeps temperatures
    cam.photos[0].tilt = 15.0
    assert odm.pick_solver(cam) == "incremental"


@pytest.mark.parametrize("bend", [0.0, -0.03])
def test_a_bent_site_is_noticed(tmp_path, bend):
    """Cameras in the right place whose tilt grows away from the middle, as in a dome."""
    import json
    names = [f"DJI_{i}_T.jpg" for i in range(30)]
    cam, = group_cameras([photo(tmp_path, n) for n in names])
    x, y = np.meshgrid(np.arange(6) * 10.0, np.arange(5) * 10.0)
    cam.prior = np.column_stack([x.ravel(), y.ravel(), np.full(30, 35.0), np.zeros((30, 3))])
    cam.focal, shots = 760.0, {}
    for p, pose in zip(cam.photos, cam.prior):
        axis = np.array([*(bend * (pose[:2] - [25, 20]) / 35), -1.0])
        axis /= np.linalg.norm(axis)
        right = np.cross([0, -1.0, 0], axis)
        right /= np.linalg.norm(right)
        R = np.array([right, np.cross(axis, right), axis])
        t = -R @ np.array([pose[0], pose[1], 435.0])
        shots[p.name] = dict(rotation=cv2.Rodrigues(R)[0].ravel().tolist(), translation=t.tolist())
    os.makedirs(tmp_path / "p" / "opensfm")
    with open(tmp_path / "p" / "opensfm" / "reconstruction.json", "w") as f:
        json.dump([dict(shots=shots, points={"1": dict(coordinates=[0, 0, 400.0])})], f)
    found = odm.dome_check(cam, str(tmp_path / "p"))
    assert found["stretch_percent"] == pytest.approx(100 * bend, abs=0.1)


def test_odm_gets_temperatures_without_loss(tmp_path):
    path = str(tmp_path / "a_T.tif")
    t = np.random.default_rng(0).uniform(-20, 150, (512, 640)).astype(np.float32)
    synth.save_photo(path, t, 47.0, 9.7, 435, 40, 9.1, "2026:06:01 10:00:00",
                     synth.xmp(0, -90, 35, 47.0, 9.7, "InfraredCamera"))
    cam, = group_cameras([read_photo(path)])
    odm.stage(cam, radiometry.Reader(cam.photos, "celsius"), str(tmp_path / "p"))
    got = cv2.imread(str(tmp_path / "p" / "images" / "a_T.tif"), cv2.IMREAD_UNCHANGED)
    assert got.dtype == np.uint16
    np.testing.assert_allclose(got * 0.01 - 273.15, t, atol=0.0051)
    with Image.open(tmp_path / "p" / "images" / "a_T.tif") as im:
        f35 = im.getexif().get_ifd(0x8769)[41989]
    # ODM reads this tag as focal length / 36 mm x image width.
    assert f35 / 36 * 640 == pytest.approx(cam.photos[0].focal_px, rel=0.02)
    assert os.path.exists(tmp_path / "p" / "geo.txt")
