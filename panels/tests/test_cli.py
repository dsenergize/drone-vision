"""The whole tool on synthetic GeoTIFFs with the shipped model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import helpers as H
import metrics as M
from panelfinder import cli
from panelfinder.synth import make_scene

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not cli.MODEL.exists(), reason="no model file")
KEYS = {"panel_id", "table_id", "row", "col", "confidence", "needs_review"}


def to_px(gj, tif):
    """GeoJSON outlines back to pixels of the GeoTIFF."""
    import rasterio
    from rasterio.warp import transform
    out = []
    with rasterio.open(tif) as f:
        inv = ~f.transform
        for x in gj["features"]:
            c = np.array(x["geometry"]["coordinates"][0])
            assert c.shape == (5, 2) and (c[0] == c[4]).all()
            e, n = transform("EPSG:4326", f.crs, c[:4, 0], c[:4, 1])
            out.append(np.array([inv @ p for p in zip(e, n)]))
    return out


def run(tif, out, *extra):
    assert cli.main([str(tif), "-o", str(out), "--threads", "2", *extra]) == 0
    return json.loads(Path(out).read_text()), json.loads(Path(out).with_suffix(".report.json").read_text())


def score(gj, tif, mods, w, h, k=1.0):
    P = to_px(gj, tif)
    T = [m.poly * k for m in mods if m.present and (m.poly.mean(0) > 0).all() and m.poly[:, 0].mean() * k < w and m.poly[:, 1].mean() * k < h]
    return len(M.match(P, T)), len(T), len(P)


@pytest.mark.parametrize("kind,scale", [("thermal", 1.0), ("rgb", 2.0), ("thermal", 0.7)])
def test_site_end_to_end(tmp_path, kind, scale):
    sc = make_scene(11, 1100, 900, kind=kind, style="fixed", angle=0.15, missing=0.0, hard=False)
    tif = H.write_tif(tmp_path / "m.tif", sc, scale=scale)
    gj, rep = run(tif, tmp_path / "panels.geojson")
    hit, n, p = score(gj, tif, sc.modules, 1100 * scale, 900 * scale, scale)
    assert hit / n > 0.97 and (p - hit) / p < 0.03
    for f in gj["features"]:
        q = f["properties"]
        assert KEYS <= set(q) and 0 <= q["confidence"] <= 1 and q["row"] >= 1 and q["col"] >= 1
        assert isinstance(q["needs_review"], bool) and bool(q["review_reason"]) == q["needs_review"]
        r = np.array(f["geometry"]["coordinates"][0])
        r = r - r[0]                                    # counter-clockwise, as RFC 7946 asks
        assert (r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]).sum() > 0
    ids = [f["properties"]["panel_id"] for f in gj["features"]]
    assert len(ids) == len(set(ids)) == rep["panels"]
    assert rep["peak_memory_gb"] < 4
    assert not [x for x in os.listdir(tmp_path) if "work" in x]      # temporary files are gone


def test_repeat_is_identical_and_tile_borders_leave_no_duplicates(tmp_path):
    sc = make_scene(4, 1300, 700, kind="thermal", style="tracker", angle=0.02, missing=0.0, hard=False)
    tif = H.write_tif(tmp_path / "m.tif", sc)
    a, _ = run(tif, tmp_path / "a.geojson")
    b, _ = run(tif, tmp_path / "b.geojson")
    assert a == b
    P = to_px(a, tif)
    from scipy.spatial import cKDTree
    d = cKDTree([p.mean(0) for p in P]).query([p.mean(0) for p in P], k=2)[0][:, 1]
    assert d.min() > 12


def test_nodata_is_respected(tmp_path):
    sc = make_scene(8, 900, 900, kind="thermal", style="fixed", angle=0.1, missing=0.0, hard=False, nodata=True)
    tif = H.write_tif(tmp_path / "m.tif", sc)
    gj, _ = run(tif, tmp_path / "p.geojson")
    for q, f in zip(to_px(gj, tif), gj["features"]):
        c = np.clip(q.mean(0).astype(int), 0, 899)
        i = np.clip(q.astype(int), 0, 899)
        assert sc.valid[c[1], c[0]] or f["properties"]["needs_review"]
        if not sc.valid[i[:, 1], i[:, 0]].any():
            assert f["properties"]["needs_review"]


def test_empty_ground(tmp_path):
    sc = make_scene(3, 600, 600, kind="rgb", hard=False)
    sc.image[:] = 120 + np.random.default_rng(0).normal(0, 5, sc.image.shape)
    gj, rep = run(H.write_tif(tmp_path / "m.tif", sc), tmp_path / "p.geojson")
    assert gj["features"] == [] and rep["panels"] == 0


def test_stop_and_resume_gives_the_same_answer(tmp_path, monkeypatch, capsys):
    sc = make_scene(4, 700, 1300, kind="thermal", style="fixed", missing=0.0, hard=False)
    tif = H.write_tif(tmp_path / "m.tif", sc)
    full, _ = run(tif, tmp_path / "full.geojson")
    real = cli.detect.run_tile

    def stop_in_third_row(*a, **k):
        if len(list(tmp_path.glob(".p.geojson.work-*/tiles/0*.npy"))) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)
    out = tmp_path / "p.geojson"
    monkeypatch.setattr(cli.detect, "run_tile", stop_in_third_row)
    assert cli.main([str(tif), "-o", str(out)]) == 130 and not out.exists()
    monkeypatch.setattr(cli.detect, "run_tile", real)
    capsys.readouterr()
    again, _ = run(tif, out)
    assert "resuming" in capsys.readouterr().out
    assert again == full


def test_new_flight_keeps_ids(tmp_path):
    sc = make_scene(21, 1000, 900, kind="thermal", style="fixed", angle=0.1, missing=0.0, hard=False)
    a, _ = run(H.write_tif(tmp_path / "a.tif", sc), tmp_path / "a.geojson")
    sc2 = make_scene(21, 1000, 900, kind="thermal", style="fixed", angle=0.1, missing=0.0, hard=False)
    sc2.image = sc2.image + np.random.default_rng(1).normal(0, 0.1, sc2.image.shape).astype(np.float32)
    sc2.image[:250] = -9999                              # the second flight did not cover the north
    sc2.valid[:250] = False
    tif = H.write_tif(tmp_path / "b.tif", sc2, shift=(1.7, -0.9))
    b, rep = run(tif, tmp_path / "b.geojson", "--previous", str(tmp_path / "a.geojson"))
    assert np.allclose(rep["previous"]["shift_m"], [-1.7, -0.9], atol=0.15) and rep["previous"]["agreement"] > 0.9
    pa = {f["properties"]["panel_id"]: np.mean(f["geometry"]["coordinates"][0][:4], 0) for f in a["features"]}
    same = tot = 0
    for f in b["features"]:
        i = f["properties"]["panel_id"]
        if i in pa:
            tot += 1
            d = (np.mean(f["geometry"]["coordinates"][0][:4], 0) - pa[i]) * [104000, 110700] - [1.7, -0.9]
            same += np.hypot(*d) < 0.4
    assert tot > 0.9 * len(b["features"]) and same / tot > 0.99


def test_runs_without_pytorch(tmp_path):
    sc = make_scene(1, 400, 400, kind="thermal", hard=False)
    tif = H.write_tif(tmp_path / "m.tif", sc)
    code = ("import sys; sys.modules['torch'] = None\n"
            "from panelfinder.cli import main; sys.exit(main(sys.argv[1:]))")
    r = subprocess.run([sys.executable, "-c", code, str(tif), "-o", str(tmp_path / "p.geojson")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_clear_error_without_georeference(tmp_path):
    import rasterio
    with rasterio.open(tmp_path / "x.tif", "w", driver="GTiff", width=64, height=64, count=1, dtype="uint8") as f:
        f.write(np.zeros((1, 64, 64), np.uint8))
    with pytest.raises(SystemExit, match="coordinate system"):
        cli.main([str(tmp_path / "x.tif"), "-o", str(tmp_path / "p.geojson")])


def test_model_is_small():
    assert cli.MODEL.stat().st_size < 25e6
