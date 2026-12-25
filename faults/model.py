"""The thermal classifier: an ONNX file plus a JSON file with its settings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent / "models"
# dataset class -> name used in faults.geojson
FAULT_NAMES = {
    "Cell": "hot_cell", "Cell-Multi": "hot_cells_multiple",
    "Cracking": "possible_broken_module", "Diode": "bypass_diode",
    "Diode-Multi": "bypass_diode_multiple", "Hot-Spot": "hot_spot",
    "Hot-Spot-Multi": "hot_spots_multiple", "Offline-Module": "module_offline",
    "Shadowing": "shading", "Soiling": "soiling", "Vegetation": "vegetation",
}
FAMILY = {"hot_cell": "cell", "hot_cells_multiple": "cell", "hot_spot": "cell", "hot_spots_multiple": "cell",
          "bypass_diode": "substring", "bypass_diode_multiple": "substring",
          "module_offline": "module", "string_offline": "module"}


NOISE = 7.4      # typical noise inside a normal InfraredSolarModules crop, in grey levels


def to_grey(crops, ref, noise):
    """Temperatures or raw greys -> the scale used in training: reference level
    at 155 and the noise of a typical panel of this mosaic at NOISE."""
    ref = np.asarray(ref, "f4").reshape(-1, 1, 1)
    return np.clip(155 + (np.asarray(crops, "f4") - ref) * (NOISE / max(float(noise), 1e-3)), 0, 2000)


class ThermalModel:
    def __init__(self, name="open-thermal", threads=3, gpu=False):
        import onnxruntime as ort
        path = Path(name) if str(name).endswith(".onnx") else MODELS / f"{name}.onnx"
        if not path.exists():
            raise SystemExit(f"model not found: {path}")
        self.meta = json.loads(path.with_suffix(".json").read_text())
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")   # leave the cores to other services
        have = ort.get_available_providers()
        prov = ["CPUExecutionProvider"]
        if gpu and "CUDAExecutionProvider" in have:
            prov.insert(0, ("CUDAExecutionProvider", {"gpu_mem_limit": int(3.0 * 2**30)}))
        self.s = ort.InferenceSession(str(path), o, providers=prov)
        self.classes = self.meta["classes"]
        self.names = [FAULT_NAMES.get(c) for c in self.classes]

    def __call__(self, grey, batch=256):
        """grey: (N, 40, 24), any contrast. Returns class probabilities (N, classes)."""
        if not len(grey):
            return np.zeros((0, len(self.classes)), "f4")
        x = np.asarray(grey, "f4")[:, None]
        return np.concatenate([self.s.run(None, {"crops": x[i:i + batch]})[0] for i in range(0, len(x), batch)])


def at_fault_rate(p_fault, rate, trained_rate):
    """Shift a probability from the fault rate seen in training to the expected one."""
    p = np.clip(np.asarray(p_fault, float), 1e-7, 1 - 1e-7)
    a = p * rate / trained_rate
    b = (1 - p) * (1 - rate) / (1 - trained_rate)
    return a / (a + b)
