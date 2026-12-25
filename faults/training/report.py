"""Print the README result tables from results-*.json files.

  python -m faults.training.report results-open.json results-research.json
"""
import json
import sys


def s(d, digits=1):
    if d is None or d.get("value") is None:
        return "–"
    lo, hi = d["ci95"]
    return f"{100 * d['value']:.{digits}f}% ({d['k']:,}/{d['n']:,}; {100 * lo:.{digits}f}–{100 * hi:.{digits}f})"


def line(*c):
    print("| " + " | ".join(str(x) for x in c) + " |")


def head(*c):
    line(*c)
    line(*["---"] * len(c))


def main():
    R = [json.load(open(f)) for f in sys.argv[1:]]
    names = [r["model"].split("-")[0] for r in R]
    sets = [("ism_test", "InfraredSolarModules test", lambda v: v), ("tn19_test", "Plant TN19, separate area", lambda v: v["classifier_alone"]),
            ("new_plants_together", "Three new plants", lambda v: v["classifier_alone"]),
            ("other_source_suas", "Other source (sUAS), without evenly hot modules", lambda v: v["without_evenly_hot_modules"])]
    print("### Faulty or normal, classifier alone\n")
    head("Test set", "Track", "Accuracy at 0.5", "Faults caught", "False alarms", "AUC", "False alarms at the limit meant to catch 99.5%", "Faults caught there")
    for key, title, get in sets:
        for n, r in zip(names, R):
            if key in r:
                b = get(r[key])
                h, k = b["at_0.5"], b["catch_99.5%_of_faults"]
                line(title, n, s(h["accuracy"]), s(h["recall"]), s(h["false_alarm_rate"]), b["auc"], s(k["false_alarm_rate"]), s(k["recall"]))
    print("\n### With the answer \"unsure\" (limits chosen on validation)\n")
    head("Test set", "Track", "Decided without a person", "Accuracy of those", "Faults called normal", "Normals called faulty")
    for key, title, get in sets:
        for n, r in zip(names, R):
            if key in r:
                u = get(r[key])["with_unsure"]
                line(title, n, s(u["decided"]), s(u["accuracy_of_decided"], 2), u["faults_called_normal"], u["normals_called_fault"])
    print("\n### At a real fault rate (classifier at 0.5)\n")
    head("Test set", "Track", "Fault rate", "Precision", "Accuracy", "Always \"normal\" would score", "Alarms per 1,000 panels", "Missed per 1,000 panels")
    for key, title, get in sets:
        for n, r in zip(names, R):
            if key in r:
                for q in get(r[key])["at_0.5"]["at_fault_rate"]:
                    line(title, n, f"{q['fault_rate']:.0%}", f"{100 * q['precision']:.0f}%", f"{100 * q['accuracy']:.1f}%",
                         f"{100 * q['always_normal_accuracy']:.0f}%", q["alarms_per_1000_panels"], q["missed_faults_per_1000_panels"])
    print("\n### Whole tool on plants never used for training (classifier plus neighbour check)\n")
    head("Plant", "Track", "Frames / panels / faulty", "Faults flagged", "Normal panels flagged", "Decided without a person", "Accuracy of those", "Range over frames")
    for key, title in (("new_plant_TT", "TT"), ("new_plant_BIM2", "BIM2 (other camera)"), ("new_plant_TNDL", "TNDL"), ("new_plants_together", "All three")):
        for n, r in zip(names, R):
            if key in r:
                v, t = r[key], r[key]["tool"]
                rg = t["accuracy_of_decided_by_frame"]
                line(title, n, f"{v['frames']} / {v['panels']:,} / {v['panels'] - v['labels']['normal']}", s(t["faults_flagged"]), s(t["normals_flagged"]),
                     s(t["decided_without_a_person"]), s(t["accuracy_of_decided"], 2), "–" if not rg else f"{100 * rg[0]:.2f}–{100 * rg[1]:.2f}%")
    print("\n### Faults caught by temperature step, three new plants\n")
    head("Step against neighbours", "Track", "Classifier at 0.5", "Neighbour check", "Whole tool")
    for n, r in zip(names, R):
        for k, v in r.get("new_plants_together", {}).get("recall_by_temperature_step", {}).items():
            line(k, n, s(v["classifier_at_0.5"]), s(v["neighbour_check"]), s(v["tool_flags_it"]))
    print("\n### Per class, InfraredSolarModules test\n")
    head("Class", *[f"{n} {w}" for n in names for w in ("precision", "recall")])
    for c in R[0]["ism_test"]["classes"]["per_class"]:
        line(c, *[s(r["ism_test"]["classes"]["per_class"].get(c, {}).get(w)) for r in R for w in ("precision", "recall")])
    line("**All 12 classes, accuracy**", *[x for r in R for x in (s(r["ism_test"]["classes"]["accuracy"]), f"mean recall {100 * r['ism_test']['classes']['mean_recall']:.1f}%")])
    print("\n### Other source (sUAS): share flagged at 0.5, per class\n")
    head("Class", *names)
    for c in R[0].get("other_source_suas", {}).get("flagged_at_0.5_per_class", {}):
        line(c, *[s(r["other_source_suas"]["flagged_at_0.5_per_class"][c]) for r in R])


if __name__ == "__main__":
    main()
