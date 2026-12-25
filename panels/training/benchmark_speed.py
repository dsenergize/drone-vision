"""Time and peak memory on a large synthetic mosaic.

python training/benchmark_speed.py WORK_DIR [--kind thermal] [--repeat 8x6] [--threads 3] [--max-memory-gb 4]

A 2048 px synthetic site at 5 cm is repeated to make the mosaic, so the size can be set freely.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panelfinder.synth import make_scene  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("--kind", default="thermal", choices=["thermal", "rgb"])
ap.add_argument("--repeat", default="8x6")
ap.add_argument("--threads", default="3")
ap.add_argument("--max-memory-gb", default="4")
a = ap.parse_args()
nx, ny = map(int, a.repeat.split("x"))
work = Path(a.work)
work.mkdir(parents=True, exist_ok=True)
tif, N = work / f"big_{a.kind}_{a.repeat}.tif", 2048
sc = make_scene(2, N, N, kind=a.kind, style="fixed", angle=0.1)
img = sc.image if a.kind == "rgb" else sc.image[..., None]
img = np.moveaxis(np.clip(img, 0, 255).astype(np.uint8) if a.kind == "rgb" else img.astype(np.float32), -1, 0)
truth = nx * ny * int(sum(m.present and 0 < m.poly[:, 0].mean() < N and 0 < m.poly[:, 1].mean() < N for m in sc.modules))
prof = dict(driver="GTiff", width=nx * N, height=ny * N, count=len(img), dtype=img.dtype, crs="EPSG:32634", tiled=True,
            blockxsize=512, blockysize=512, compress="deflate", transform=Affine(0.05, 0, 6e5, 0, -0.05, 4.5e6), BIGTIFF="YES")
with rasterio.open(tif, "w", **prof) as f:
    for j in range(ny):
        for i in range(nx):
            f.write(img, window=Window(i * N, j * N, N, N))
del img, sc
out = work / "big.geojson"
subprocess.run([sys.executable, "-m", "panelfinder", str(tif.resolve()), "-o", str(out.resolve()), "--threads", a.threads,
                "--max-memory-gb", a.max_memory_gb], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
r = json.loads(out.with_suffix(".report.json").read_text())
t = sum(r["seconds"].values())
print(json.dumps({"mosaic_px": [nx * N, ny * N], "area_ha": r["area_ha"], "modules_true": truth, "modules_found": r["panels"],
                  "seconds": r["seconds"], "seconds_per_ha": round(t / r["area_ha"], 2),
                  "seconds_per_1000_modules": round(1000 * t / max(1, r["panels"]), 2), "peak_memory_gb": r["peak_memory_gb"],
                  "threads": r["threads"]}))
for p in (tif, out, out.with_suffix(".report.json")):
    p.unlink()
