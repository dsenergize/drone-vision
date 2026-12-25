"""Run quick mode on one synthetic photo set and compare every photo with its true pose."""
import argparse
import math
import os

import numpy as np

from drone_ortho.metadata import scan
from drone_ortho.prepare import group_cameras, project_crs
from drone_ortho.quick import run_camera
from drone_ortho.radiometry import Reader
from drone_ortho.surface import Surface


def options(**kw):
    base = dict(max_memory_gb=4.0, threads=3, gsd=None, gps_accuracy=None, ground_elevation=None)
    return argparse.Namespace(**{**base, **kw})


def run_quick(folder, out, truth, lens_true, tiff_units="celsius", log=print, **kw):
    """Returns the report section and errors in metres (photo, sample point, east/north)."""
    from synth import pose_error
    photos, bad = scan(folder)
    assert not bad, bad
    cam, = group_cameras(photos)
    reader = Reader(cam.photos, tiff_units)
    os.makedirs(out, exist_ok=True)
    section, poses, lens, surface = run_camera(cam, reader, project_crs(photos), os.path.join(out, "m.tif"),
                                      os.path.join(out, "work"), options(**kw), {}, log)
    names = [p.name for p in cam.photos]
    err = pose_error(truth, lens_true, names, poses, lens, surface, cam.size)
    before = pose_error(truth, lens_true, names, cam.prior, np.array([cam.focal, 0, 0]),
                        Surface.flat(), cam.size)
    return section, err, before


def summary(err):
    """Absolute error, and what is left once the shift shared by the whole site is removed."""
    size = np.linalg.norm(err, axis=2)
    shared = np.median(err.reshape(-1, 2), axis=0)
    rest = np.linalg.norm(err - shared, axis=2)
    per_photo = np.median(rest, axis=1)
    return dict(absolute_median_m=float(np.median(size)), shared_shift_m=float(math.hypot(*shared)),
                internal_median_m=float(np.median(rest)), internal_p95_m=float(np.percentile(rest, 95)),
                photos_off_by_half_a_panel=int((per_photo > 0.5).sum()), photos=len(err))
