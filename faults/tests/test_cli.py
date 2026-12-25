import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image

from faults.__main__ import main
from faults.tests.synth import site

REPO = Path(__file__).resolve().parents[2]
FAULTS = {(0, 0, 4): "hot_cell", (1, 1, 7): "hot_cells_multiple", (2, 0, 3): "bypass_diode", (3, 1, 9): "module_offline",
          (4, 0, 5): "vegetation", (5, 0, 5): "white_patch"}


def go(tmp, p, *extra, rgb=True):
    out = tmp / "faults.geojson"
    a = ["--thermal", str(p["thermal"]), "--panels", str(p["panels"]), "--out", str(out)]
    main(a + (["--rgb", str(p["rgb"])] if rgb else []) + list(extra))
    fs = json.loads(out.read_text())["features"]
    rows = {r["panel_id"]: r for r in csv.DictReader(open(tmp / "faults.panels.csv"))}
    return fs, rows, json.loads((tmp / "faults.summary.json").read_text())


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    t = tmp_path_factory.mktemp("site")
    p = site(t, FAULTS)
    return t, p, go(t, p)


def name(k):
    return "T%d-R%d-C%d" % k


def test_made_faults_are_found(result):
    fs, rows, _ = result[2]
    got = {(f["properties"]["panel_id"], f["properties"]["source"]): f["properties"] for f in fs}
    for k in list(FAULTS)[:4]:
        assert got[name(k), "thermal"]["fault_type"] == FAULTS[k]
        assert rows[name(k)]["status"] == "fault"
    assert 3 < got[name((2, 0, 3)), "thermal"]["delta_t_c"] < 7
    assert got[name((4, 0, 5)), "rgb"]["fault_type"] == "vegetation"
    assert got[name((5, 0, 5)), "rgb"]["fault_type"] == "visual_anomaly"
    assert all(f["properties"]["needs_review"] for f in fs if f["properties"]["source"] == "rgb")


def test_format_follows_the_project_readme(result):
    fs, rows, summary = result[2]
    keys = {"panel_id", "fault_type", "source", "confidence", "delta_t_c", "severity", "needs_review"}
    for f in fs:
        assert set(f["properties"]) == keys
        ring = f["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1] and all(-180 <= x <= 180 and -90 <= y <= 90 for x, y in ring)
    assert len(rows) == 144 == summary["panels"]
    assert "electroluminescence" in summary["never_reported"]


def test_hot_cell_box_lies_inside_its_panel(result):
    _, p, (fs, _, _) = result
    ring = next(np.array(f["geometry"]["coordinates"][0]) for f in json.loads(p["panels"].read_text())["features"]
                if f["properties"]["panel_id"] == name((0, 0, 4)))
    box = next(np.array(f["geometry"]["coordinates"][0]) for f in fs if f["properties"]["panel_id"] == name((0, 0, 4)))
    assert (box.min(0) >= ring.min(0) - 1e-7).all() and (box.max(0) <= ring.max(0) + 1e-7).all()
    assert np.prod(np.ptp(box, axis=0)) < 0.3 * np.prod(np.ptp(ring, axis=0))


def test_temporary_files_are_removed(result):
    assert not list(result[0].glob("*.work")) and not list(result[0].glob("*.part"))


def test_not_radiometric_gives_null_temperature(tmp_path):
    fs, _, s = go(tmp_path, site(tmp_path, {(0, 0, 4): "hot_cell"}, radiometric=False, with_rgb=False), rgb=False)
    assert any(f["properties"]["panel_id"] == name((0, 0, 4)) for f in fs)
    assert all(f["properties"]["delta_t_c"] is None for f in fs)
    assert any("not radiometric" in w for w in s["warnings"])


def test_hot_table_is_reported_as_string(tmp_path):
    fs, _, _ = go(tmp_path, site(tmp_path, hot_table=2, with_rgb=False), rgb=False)
    kinds = {f["properties"]["fault_type"] for f in fs if f["properties"]["panel_id"].startswith("T2-")}
    assert "string_offline" in kinds


def test_coarse_mosaic_warns(tmp_path):
    _, _, s = go(tmp_path, site(tmp_path, gsd=0.06))
    assert any("too coarse for hot_cell " in w for w in s["warnings"])
    assert any("too coarse for snail_trail" in w for w in s["warnings"])


def test_panel_outside_the_mosaic_is_not_called_normal(tmp_path):
    p = site(tmp_path, with_rgb=False)
    with rasterio.open(p["thermal"], "r+") as d:
        a = d.read(1)
        a[:, : a.shape[1] // 4] = -9999
        d.write(a, 1)
    _, rows, _ = go(tmp_path, p, rgb=False)
    assert rows["T0-R0-C0"]["status"] == "not_checked"


def test_geographic_crs_is_refused(tmp_path):
    p = site(tmp_path, with_rgb=False)
    with rasterio.open(p["thermal"], "r+") as d:
        d.crs = "EPSG:4326"
    with pytest.raises(SystemExit, match="projected"):
        go(tmp_path, p, rgb=False)


def test_crops_folder(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "crops"
    d.mkdir()
    for i in range(3):
        a = 150 + rng.normal(0, 6, (60, 36))
        if i == 1:
            a[20:27, 10:17] += 90
        Image.fromarray(np.clip(a, 0, 255).astype("u1")).save(d / f"{i}.png")
    (d / "bad.png").write_bytes(b"not an image")
    out = tmp_path / "f.geojson"
    main(["--crops", str(d), "--out", str(out)])
    rows = {r["panel_id"]: r["status"] for r in csv.DictReader(open(tmp_path / "f.panels.csv"))}
    assert rows["bad.png"] == "not_checked" and rows["1.png"] in ("fault", "unsure") and len(rows) == 4
    assert all(f["geometry"] is None for f in json.loads(out.read_text())["features"])


def test_stop_and_resume_gives_the_same_answer(tmp_path):
    p = site(tmp_path, FAULTS, with_rgb=False)
    base = go(tmp_path, p, rgb=False)[0]
    out = tmp_path / "again.geojson"
    cmd = [sys.executable, "-m", "faults", "--thermal", str(p["thermal"]), "--panels", str(p["panels"]), "--out", str(out)]
    pr = subprocess.Popen(cmd, cwd=REPO, stderr=subprocess.DEVNULL)
    work = tmp_path / "again.geojson.work"
    for _ in range(400):
        if list(work.glob("*.npz")) or pr.poll() is not None:
            break
        time.sleep(.02)
    if pr.poll() is None:
        os.kill(pr.pid, signal.SIGKILL)
    pr.wait()
    subprocess.run(cmd, cwd=REPO, check=True, stderr=subprocess.DEVNULL)
    assert json.loads(out.read_text())["features"] == base
    assert not work.exists()
