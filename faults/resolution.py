"""Ground resolution each fault needs, and warnings when a mosaic is too coarse.

`basis` says where the number comes from: 'literature' (a published figure) or
'derived' (object size divided by the pixels needed to see it, our estimate).
"""
from __future__ import annotations

# fault -> (coarsest usable cm per pixel, basis, explanation)
THERMAL = {
    "module_offline": (15.0, "derived", "about 6 pixels across a 1 m panel"),
    "string_offline": (15.0, "derived", "as module_offline, over several panels"),
    "bypass_diode": (8.0, "derived", "a 33 cm substring needs about 4 pixels"),
    "bypass_diode_multiple": (8.0, "derived", "as bypass_diode"),
    "shading": (5.0, "derived", "half-cell shadow edges, about 2 pixels per 10 cm"),
    "vegetation": (5.0, "derived", "leaves and stems in bunches of about 10 cm"),
    "soiling": (5.0, "derived", "dirt bands of about 10 cm"),
    "hot_cell": (3.0, "literature", "IEC TS 62446-3: at most 3 cm per pixel"),
    "hot_cells_multiple": (3.0, "literature", "IEC TS 62446-3: at most 3 cm per pixel"),
    "hot_spot": (1.5, "derived", "a 3 to 5 cm spot needs 2 to 3 pixels"),
    "hot_spots_multiple": (1.5, "derived", "a 3 to 5 cm spot needs 2 to 3 pixels"),
    "possible_broken_module": (3.0, "derived", "heat pattern at cell scale"),
}
RGB = {
    "snail_trail": (0.125, "literature", "8 to 10 pixels per cm (secondary source, UAV visual inspection)"),
    "visible_crack_or_broken_glass": (0.2, "derived", "shattered glass texture of about 5 mm; a single crack line needs finer"),
    "soiling": (0.33, "literature", "3 to 5 pixels per cm (secondary source); heavy even dirt shows when coarser"),
    "bird_dropping": (0.5, "derived", "a 2 cm dropping needs about 4 pixels"),
    "discolouration": (0.5, "literature", "2 to 3 pixels per cm (secondary source)"),
    "vegetation": (3.0, "derived", "leaves in bunches of about 10 cm"),
}
NEVER = ("Fine cell cracks need electroluminescence imaging. They are not visible in "
         "drone thermal or RGB photos and are never reported.")


def too_coarse(kind: str, gsd_cm: float) -> dict[str, tuple]:
    table = THERMAL if kind == "thermal" else RGB
    return {f: v for f, v in table.items() if gsd_cm > v[0] * 1.02}


def warnings(kind: str, gsd_cm: float) -> list[str]:
    return [f"{kind} mosaic is {gsd_cm:.2f} cm per pixel: too coarse for {f} "
            f"(needs {v[0]:g} cm or finer, {v[1]}: {v[2]})"
            for f, v in too_coarse(kind, gsd_cm).items()]
