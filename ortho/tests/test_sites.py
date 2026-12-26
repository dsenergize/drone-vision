"""Whole runs on synthetic solar sites whose true positions are known exactly. Minutes, not seconds."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import rasterio

from drone_ortho.mosaic import check_cog
from measure import run_quick, summary
from drone_ortho.geometry import ground_to_pixel
from synth import PANEL_HEIGHT, Site, fly, mosaic_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cli(*args):
    env = {**os.environ, "PYTHONPATH": ROOT}
    return subprocess.run([sys.executable, "-m", "drone_ortho", *map(str, args)], env=env,
                          capture_output=True, text=True)


@pytest.mark.parametrize("uniform", [False, True], ids=["real-looking", "every panel alike"])
def test_repeating_rows_stay_in_place(tmp_path, uniform):
    """Geotags scatter by 0.3 m on top of a shared 1.5 m error; panels are 1.05 m wide."""
    site = Site((70, 50), seed=3, uniform=uniform)
    truth, lens = fly(site, tmp_path / "in", "thermal", forward=0.75, side=0.65, bias=(1.2, -0.9))
    _, err, before = run_quick(str(tmp_path / "in"), str(tmp_path / "out"), truth, lens)
    a, b = summary(err), summary(before)
    assert a["photos_off_by_half_a_panel"] == 0
    assert a["internal_median_m"] < 0.3 and a["internal_median_m"] < 0.6 * b["internal_median_m"]
    # The shared GPS error is still there: nothing in the photos can reveal it.
    assert a["shared_shift_m"] == pytest.approx(1.5, abs=0.25)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Thermal and RGB of one site, each with its own GPS error, run from the command line."""
    tmp = tmp_path_factory.mktemp("pair")
    site = Site((70, 50), seed=4)
    fly(site, tmp / "in" / "t", "thermal", forward=0.75, side=0.65, bias=(0.9, 0.4), seed=1)
    fly(site, tmp / "in" / "v", "rgb", height=30, forward=0.75, side=0.65, bias=(-0.6, -0.5), seed=2)
    run = cli("quick", tmp / "in", tmp / "out", "--tiff-units", "celsius")
    assert run.returncode == 0, run.stderr + run.stdout
    with open(tmp / "out" / "report.json") as f:
        return site, tmp / "out", json.load(f)


def test_thermal_lands_on_rgb(pair):
    site, out, report = pair
    r = report["thermal_to_rgb"]
    assert not r["ambiguous"]
    t = mosaic_error(site, out / "thermal.tif", "thermal")
    v = mosaic_error(site, out / "rgb.tif", "rgb")
    ok = (t[:, 2] > 0.6) & (v[:, 2] > 0.6)
    assert ok.mean() > 0.8
    gap = np.linalg.norm(t[ok, :2] - v[ok, :2], axis=1)
    print("true thermal-to-RGB offset: median", np.median(gap), "p95", np.percentile(gap, 95), r)
    assert np.median(gap) < 0.12
    assert r["offset_before_m"] == pytest.approx(np.hypot(1.5, 0.9), abs=0.35)
    # What the tool reports must agree with the truth.
    assert abs(r["remaining_median_m"] - np.median(gap)) < 0.08


def test_files_keep_the_shared_format(pair):
    from rio_cogeo.cogeo import cog_validate
    site, out, report = pair
    for name in ("rgb.tif", "thermal.tif"):
        assert check_cog(str(out / name)) == [] and cog_validate(str(out / name))[0]
    with rasterio.open(out / "thermal.tif") as d:
        assert d.count == 1 and d.dtypes[0] == "float32" and d.nodata is not None
        assert d.tags()["RADIOMETRIC"] == "YES"
        a = d.read(1, masked=True).compressed()
    assert abs(np.percentile(a, 50) - np.percentile(site.temp, 50)) < 2
    assert a.max() > np.percentile(site.temp, 99.9)          # hot cells survive
    with rasterio.open(out / "rgb.tif") as d:
        assert d.count == 4 and d.colorinterp[3].name == "alpha"
    assert set(report["mosaics"]) == {"rgb", "thermal"}
    assert report["resources"]["peak_memory_gb"] < 4
    assert not (out / ".work").exists()


def test_a_stopped_run_continues(tmp_path):
    import signal
    import time
    site = Site((60, 40), seed=5)
    fly(site, tmp_path / "in", "thermal", forward=0.7, side=0.6)
    args = [sys.executable, "-m", "drone_ortho", "quick", str(tmp_path / "in"), str(tmp_path / "out"),
            "--tiff-units", "celsius"]
    p = subprocess.Popen(args, env={**os.environ, "PYTHONPATH": ROOT}, stdout=subprocess.PIPE)
    work = tmp_path / "out" / ".work"
    end = time.time() + 100
    while time.time() < end and len(list(work.glob("*/thermal/pair_*.npz"))) < 15:
        time.sleep(0.1)
    p.send_signal(signal.SIGKILL)
    p.wait()
    first = {f: f.stat().st_mtime_ns for f in work.glob("*/thermal/pair_*.npz") if ".tmp" not in f.name}
    assert len(first) >= 15 and not (tmp_path / "out" / "thermal.tif").exists()
    run = cli(*args[3:], "--keep-work")
    assert run.returncode == 0, run.stderr
    assert all(f.stat().st_mtime_ns == t for f, t in first.items())   # finished work was reused
    assert check_cog(str(tmp_path / "out" / "thermal.tif")) == []


def test_clear_refusals(tmp_path):
    site = Site((60, 40), seed=6)
    fly(site, tmp_path / "tilted", "thermal", tilt=40, max_photos=6)
    run = cli("quick", tmp_path / "tilted", tmp_path / "o1")
    assert run.returncode == 2 and "oblique" in run.stderr
    fly(site, tmp_path / "sparse", "thermal", forward=0.2, side=0.1)
    run = cli("quick", tmp_path / "sparse", tmp_path / "o2")
    assert run.returncode == 2 and "too little overlap" in run.stderr
    (tmp_path / "empty").mkdir()
    assert "no photos" in cli("quick", tmp_path / "empty", tmp_path / "o3").stderr


def test_not_radiometric_is_tagged(tmp_path):
    site = Site((50, 40), seed=7)
    fly(site, tmp_path / "in", "thermal", forward=0.7, side=0.6, radiometric=False)
    run = cli("quick", tmp_path / "in", tmp_path / "out")
    assert run.returncode == 0, run.stderr
    with rasterio.open(tmp_path / "out" / "thermal.tif") as d:
        assert d.tags()["RADIOMETRIC"] == "NO" and d.dtypes[0] == "uint8" and d.count == 4


def test_control_points_remove_the_shared_error(tmp_path):
    """All geotags are 2.5 m off. Four control points must fix that; three others check it."""
    site = Site((70, 50), seed=6)
    truth, lens = fly(site, tmp_path / "in", "thermal", forward=0.75, side=0.65, bias=(2.0, -1.5))
    size, c = (640, 512), np.array(site.centres)[:, :2]
    corner = lambda x, y: c[np.linalg.norm(c - [site.x0 + x, site.y1 - y], axis=1).argmin()]

    def write(path, places):
        lines = ["EPSG:32632"]
        for k, (x, y) in places.items():
            g, n = corner(x, y), 0
            for name, pose in truth.items():
                px = ground_to_pixel(pose, lens, size, g, PANEL_HEIGHT)
                if (px > 20).all() and (px < np.array(size) - 20).all() and n < 6:
                    lines.append(f"{g[0]:.3f} {g[1]:.3f} 401.5 {px[0]:.2f} {px[1]:.2f} {name} {k}")
                    n += 1
        path.write_text("\n".join(lines) + "\n")
    write(tmp_path / "gcp.txt", dict(a=(10, 10), b=(60, 10), c=(10, 40), d=(60, 40)))
    write(tmp_path / "check.txt", dict(e=(35, 25), f=(20, 30), g=(50, 15)))
    run = cli("quick", tmp_path / "in", tmp_path / "out", "--tiff-units", "celsius",
              "--gcp", tmp_path / "gcp.txt", "--check-points", tmp_path / "check.txt")
    assert run.returncode == 0, run.stderr + run.stdout
    with open(tmp_path / "out" / "report.json") as f:
        m = json.load(f)["mosaics"]["thermal"]
    e = m["position_error"]
    assert m["control_points_used"] == 4 and e["measured"]
    assert e["check_points"]["camera_rmse_m"] < 0.25
    assert e["horizontal_1sigma_m"] < 0.6          # the estimate comes from the points themselves
