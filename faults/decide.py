"""Turn the classifier and the neighbour check into one answer per panel."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FAMILY, at_fault_rate


@dataclass
class Decision:
    status: str                      # normal | fault | unsure | not_checked
    fault_type: str | None = None
    confidence: float | None = None
    delta: float | None = None
    box: tuple | None = None
    needs_review: bool = False
    reason: str = ""


def severity(fault_type, delta_k):
    """high / medium / low. Uses the temperature step when there is one."""
    if fault_type in ("module_offline", "string_offline"):
        return "high"
    if fault_type in ("bypass_diode", "bypass_diode_multiple", "possible_broken_module"):
        return "medium"
    if delta_k is not None and fault_type and FAMILY.get(fault_type) == "cell":
        return "high" if delta_k >= 40 else "medium" if delta_k >= 10 else "low"
    if fault_type and FAMILY.get(fault_type) == "cell":
        return "medium"
    return "low"


def decide(probs, model, finding, used, too_coarse, rate, crops_only=False):
    """probs: (classes,). finding: neighbours.Finding or None."""
    t = model.meta["thresholds" if crops_only else "thresholds_mosaic"]
    normal = model.classes.index("No-Anomaly")
    p_fault = float(1 - probs[normal])
    conf = float(at_fault_rate(p_fault, rate, model.meta["trained_fault_rate"]))
    rest = np.array(probs, float)
    rest[normal] = 0
    k = int(rest.argmax())
    kind = model.names[k]
    share = float(rest[k] / max(rest.sum(), 1e-9))
    why = []
    few = not crops_only and used < 5
    if few:
        why.append("fewer than 5 neighbours to compare with")

    if finding is None and p_fault <= t["normal_below"]:
        if few:
            return Decision("unsure", "unknown_anomaly", conf, needs_review=True,
                            reason="looks normal, but " + why[0])
        return Decision("normal", confidence=1 - conf)
    d = Decision("fault", kind, conf, None if finding is None else finding.delta,
                 None if finding is None else finding.box)
    if finding is None:
        if p_fault < t["fault_above"]:
            d.status = "unsure"
            why.append("classifier is not sure")
        elif not crops_only:
            why.append("neighbour check saw nothing")
        if share < t["type_above"]:
            why.append("fault type is not certain")
    else:
        fam = FAMILY.get(finding.fault_type)
        agree = p_fault >= t["fault_above"] and fam is not None and fam == FAMILY.get(kind)
        if fam in ("module", "substring") or FAMILY.get(kind) != fam or share < t["type_above"]:
            d.fault_type = finding.fault_type       # measured temperature step beats the guess
        if fam == "module" and finding.sure:
            agree = True                            # one crop cannot show this, the neighbours can
        d.confidence = max(conf, 0.5) if not agree else max(conf, 0.9)
        if not agree:
            why.append("classifier and neighbour check disagree")
        if not finding.sure:
            why.append("small temperature step")
    if d.fault_type in too_coarse:
        why.append("mosaic too coarse for this fault")
    if d.fault_type in ("possible_broken_module", "unknown_anomaly"):
        why.append("cannot be confirmed from thermal alone")
    d.needs_review = bool(why) or d.status == "unsure"
    d.reason = "; ".join(why)
    return d
