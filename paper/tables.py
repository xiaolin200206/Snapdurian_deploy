"""Supplementary tables, computed from the released result files. Every cell is formatted from data; only table S1's descriptions are typed."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C
import main_figures as M
import supplementary_figures as S

R = C.ROOT
NAMES = {24: "Cattle", 32: "African bush elephant", 36: "Impala", 48: "Plains zebra", 49: "Giraffe", 52: "Günther’s dik-dik", 115: "L’Hoest’s monkey", 116: "Black-fronted duiker"}
n3 = lambda x: f"{x:.3f}".replace("-", "−")
s3 = lambda x: f"{x:+.3f}".replace("-", "−")
s4 = lambda x: f"{x:+.4f}".replace("-", "−")
def ci(lo, hi, k=3):
    f = lambda x: f"{x:.{k}f}" if f"{x:.{k}f}" != f"-{0:.{k}f}" else f"{x:.{k + 1}f}"
    return f"[{f(lo)}, {f(hi)}]".replace("-", "−")

P = lambda p: "< 0.0001" if p < 1e-4 else f"{p:.4f}" if p < 1e-3 else f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"


def report(path, row):
    """Mean and interval of one row of a released report, as '| name | mean [low, high] | n |'."""
    for line in (R / path).read_text("utf-8").split("\n"):
        if line.startswith(f"| {row} |"):
            m = re.search(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| (\d+)", line)
            return tuple(float(x) for x in m.groups()[:3]) + (int(m.group(4)),)
    raise KeyError(row)


def two(path, row):
    """Mean and the two intervals of one row of a released report."""
    for line in (R / path).read_text("utf-8").split("\n"):
        if line.startswith(f"| {row}"):
            return [float(x) for x in re.findall(r"[+-][\d.]+", line.split("|", 2)[2])[:5]]
    raise KeyError(row)


def tabS1():
    F = json.loads((R / "paper/results/facts.json").read_text("utf-8"))
    t = lambda k: f"{F[k]['mean']:+.4f} [{F[k]['low']:.4f}, {F[k]['high']:.4f}]".replace("-", "−")
    j = lambda k: f"{F[k]['mean']:+.4f} [{F[k]['jack_low']:.4f}, {F[k]['jack_high']:.4f}]".replace("-", "−")
    q = lambda k: f"*t*_{{{F[k]['df']}}} = {F[k]['t']:.1f}, *P* {'' if F[k]['p'] < 1e-4 else '= '}{P(F[k]['p'])}".replace("-", "−")
    qj = lambda k: f"*t*_{{22}} = {F[k]['jack_t']:.1f}, *P* {'' if F[k]['jack_p'] < 1e-4 else '= '}{P(F[k]['jack_p'])}"
    sp = "iwildcam/results_species/species_control_report.md"
    a = report(sp, "new_site - old_same")
    head = ["Test", "Commit, time", "Registered criterion", "Outcome"]
    rows = [
        ("New place against the same animals from known places (fig. S3A)", "73a8e3c\n24 Dec 21:58", "95% interval above zero", f"Confirmed: {a[0]:+.4f} [{a[1]:.4f}, {a[2]:.4f}], *P* = 0.009"),
        ("The same at untouched locations, main group (fig. S3B)", "67be04c\n24 Dec 22:28", "97.5% interval above zero", "Confirmed: +0.0210 [0.0090, 0.0339], *P* < 0.001"),
        ("Source chosen from five photographs of the target against a random source", "67be04c", "97.5% interval above zero", "Not confirmed: +0.0072 [−0.0007, 0.0152], *t*_{31} = 2.1, *P* = 0.04"),
        ("Narrow archive: new place against known places (Fig. 1C)", "f33b640\n24 Dec 23:19", "Two 97.5% intervals above zero", f"Confirmed: {t('H3a ResNet-50')}, {q('H3a ResNet-50')}"),
        ("That advantage, narrow minus wide archive (Fig. 1C)", "f33b640", "Two 97.5% intervals above zero", f"Confirmed: {t('H3b ResNet-50')}, {q('H3b ResNet-50')}"),
        ("Both with a second image model (fig. S1)", "e956f59\n25 Dec 02:38", "Two 97.5% intervals above zero", f"Confirmed: {t('H3a ViT-B/16')}, {q('H3a ViT-B/16')}; {t('H3b ViT-B/16')}, {q('H3b ViT-B/16')}"),
        ("Land use F1: archive of 3 countries, new country against return visit (fig. S7A)", "b5965f3\n25 Dec 02:45", "Two 98.3% intervals above zero", f"Confirmed, below 0.01: {t('F1 ResNet-50')}, {q('F1 ResNet-50')}. ViT confirmed: {t('F1 ViT-B/16')}, {q('F1 ViT-B/16')}"),
        ("Land use F2: that advantage, 3 minus 15 countries", "b5965f3", "Two 98.3% intervals above zero", f"Confirmed: {t('F2 ResNet-50')}, {q('F2 ResNet-50')}. ViT confirmed: {t('F2 ViT-B/16')}, {q('F2 ViT-B/16')}"),
        ("Land use F3: the schedule of the camera traps (more than a third of the first advantage left at 3 countries, less than a third at 15)", "b5965f3", "Both parts with two 98.3% intervals above zero", "Not confirmed with either image model: second part +0.0007 [−0.0033, 0.0046]; ViT +0.0050 [−0.0029, 0.0129]"),
        ("Land use S1: as F1, with 90 images of each category (fig. S7C)", "ff7e0f4\n25 Dec 07:28", "Two 97.5% intervals above zero", f"Confirmed, below 0.01: {t('S1 ResNet-50')}, {q('S1 ResNet-50')}. ViT confirmed: {t('S1 ViT-B/16')}, {q('S1 ViT-B/16')}"),
        ("Land use S2: as F2, with 90 images", "ff7e0f4", "Two 97.5% intervals above zero", f"Confirmed: {t('S2 ResNet-50')}, {q('S2 ResNet-50')}. ViT not confirmed: {t('S2 ViT-B/16')}, {q('S2 ViT-B/16')}"),
        ("Villages P1: archive of 1 country, new country against known country (Fig. 2)", "3c20119\n25 Dec 08:00; amended c280abf 12:06", "Two 97.5% intervals above zero", f"Confirmed, above 0.01: {j('villages P1 ResNet-50')}, {qj('villages P1 ResNet-50')}. ViT confirmed: {j('villages P1 ViT-B/16')}, {qj('villages P1 ViT-B/16')}"),
        ("Villages P2: that advantage, 1 minus 12 countries", "3c20119, c280abf", "Two 97.5% intervals above zero", f"Confirmed: {j('villages P2 ResNet-50')}, {qj('villages P2 ResNet-50')}. ViT confirmed: {j('villages P2 ViT-B/16')}, {qj('villages P2 ViT-B/16')}"),
    ]
    V, H = "ViT-B/16", "7477f25"

    def L(key, digits=4):
        out = []
        for m, lab in (("ResNet-50", ""), (V, "ViT ")):
            r = F[f"locked {key} {m}"]
            wide = max(((r["low"], r["high"]), (r["low2"], r["high2"])), key=lambda x: x[1] - x[0])
            word = "confirmed" if min(r["low"], r["low2"]) > 0 else "not confirmed"
            out.append(f"{lab + word if lab else word.capitalize()}: predicted {r['predicted']:+.4f}, measured {r['mean']:+.4f} [{wide[0]:.4f}, {wide[1]:.4f}]")
        return ". ".join(out).replace("-", "−")

    a = [F[f"locked advantages {m}"] for m in C.MODELS]
    four, two_ = "Two 98.75% intervals above zero", "Two 97.5% intervals above zero"
    rows += [
        ("V1: archive of 126 + 63 + 21 villages, return to the country with 21 against return to that with 126", H + "\n25 Dec 16:35", four, L("V1")),
        ("V2: archive of 3 countries (70 + 70 + 70) against 5 (170 + 4 × 10)", H, four, L("V2")),
        ("V3: size of the 20 advantages in villages (Fig. 4C)", H, "*R*^{2} at least 0.5 and slope from 0.67 to 1.5", f"Not confirmed with either image model: *R*^{{2}} = {a[0]['R2']:.2f}, slope {a[0]['slope']:.2f}; ViT {a[1]['R2']:.2f}, {a[1]['slope']:.2f}".replace("-", "−")),
        ("V4: equal cost, 5 countries with 86 villages against 1 with 700 (Fig. 4A)", H, four, L("V4")),
        ("V5: equal cost, 5 countries with 86 villages against 10 with 9 (Fig. 4A)", H, four, L("V5")),
        ("C1: camera traps, return to the place with 2 bursts against return to that with 9 (Fig. 4B)", H, two_, L("C1")),
        ("W1: narrow archive, new place against known places, all weights trained (Fig. 1D)", H, two_, f"Confirmed: predicted {F['network account']['predicted_narrow']:+.4f}, measured {t('W1')}, {q('W1')}"),
        ("W2: that advantage, narrow minus wide archive (Fig. 1D)", H, two_, f"Confirmed: {t('W2')}, {q('W2')}"),
    ]

    def hospital(name):
        out = []
        for m, lab in (("ResNet-50", ""), (V, "ViT ")):
            r = C.hospital_test(m, name)
            wide = max(((r["low"], r["high"]), (r["site_low"], r["site_high"])), key=lambda x: x[1] - x[0])
            word = r["verdict"].lower()
            out.append(f"{lab + word if lab else word.capitalize()}: predicted {r['forecast']:+.4f}, measured {r['mean']:+.4f} [{wide[0]:.4f}, {wide[1]:.4f}]")
        return ". ".join(out).replace("-", "−")

    three = "Two 98.3% intervals above zero"
    rows += [
        ("H1: hospitals, archive of 1: 6 patients of a new hospital against 6 more of the known one (Fig. 5B)", "5b26590\n29 Dec 01:31; forecast 024b0ab 02:06", three, hospital("H1")),
        ("H2: that advantage, 1 minus 8 hospitals (Fig. 5B)", "5b26590, 024b0ab", three, hospital("H2")),
        ("H3: 15 patients of 8 hospitals against 21 patients of 1 (Fig. 5C)", "5b26590, 024b0ab", "Two 98.3% intervals on the side of zero that was predicted", hospital("H3")),
    ]
    return head, rows, [2.05, 0.95, 1.25, 2.25]


def tabS4():
    sp, oo = "iwildcam/results_species/species_control_report.md", "iwildcam/results_ood/ood_report.md"
    head = ["Images that replace archive images", "30 locations (fig. S3A), 444 pairs", "Untouched, main group (fig. S3B), 252 pairs", "Untouched, other groups, 73 pairs"]
    f = lambda x: f"{x[0]:+.4f} {ci(x[1], x[2], 4)}".replace("-", "−")
    rows = [("New location", f(report(sp, "new_site")), f(report(oo, "new_site, main group")), f(report(oo, "new_site, other groups"))),
            ("Same animals, known locations", f(report(sp, "old_same")), f(report(oo, "old_same, main group")), f(report(oo, "old_same, other groups"))),
            ("Random images, known locations", f(report(sp, "old_random")), "–", "–"),
            ("New location minus same animals, known locations", f(report(sp, "new_site - old_same")), f(report(oo, "new_site - old_same, main group")), f(report(oo, "new_site - old_same, other groups")))]
    return head, rows, [1.7, 1.6, 1.6, 1.6]


def tabS2():
    head = ["Animal (class)", "Places in the wide archive", "Test locations", "Narrow, new", "Narrow, known", "Wide, new", "Wide, known", "ViT, narrow, new", "ViT, narrow, known", "ViT, wide, new", "ViT, wide, known"]
    t = C.read(C.PLACES["ResNet-50"])
    d = json.loads((R / "iwildcam/design_places/design_places.json").read_text("utf-8"))
    wide = pd.DataFrame([(a["animal"], a["n_many_places"]) for q in d["draws"] for a in q["animals"]], columns=["a", "n"]).groupby("a").n.agg(["min", "max"])
    a, b = C.places("ResNet-50"), C.places("ViT-B/16")
    g = lambda p, i, base, k: s3(p.loc[i, k] - p.loc[i, base])
    ks = [("narrow", "narrow + new place"), ("narrow", "narrow + known places"), ("wide", "wide + new place"), ("wide", "wide + known places")]
    rows = [(f"{NAMES[i]} ({i})", f"{wide.loc[i, 'min']}–{wide.loc[i, 'max']}" if wide.loc[i, "min"] < wide.loc[i, "max"] else str(wide.loc[i, "min"]), str(t[t.animal == i].target.nunique()), *[g(a, i, *k) for k in ks], *[g(b, i, *k) for k in ks]) for i in a.index]
    rows.append(("**Mean**", "", "", *[s3((p[k] - p[base]).mean()) for p in (a, b) for base, k in ks]))
    return head, rows, [1.35, 0.65, 0.6, 0.49, 0.49, 0.49, 0.49, 0.485, 0.485, 0.485, 0.485]


def tabS3():
    head = ["Image model", "Places", "Recall before", "Gain, new place", "Gain, return visit", "Advantage [95% interval]", "Above zero", "Advantage, same tests"]
    rows = []
    for m in C.MODELS:
        c, same = C.curve(m), C.matched_curve(m)[0]
        for p in (1, 2, 3, 5, 8, 15):
            x = c.xs(p, level="places")
            r, k = C.t_interval(x.advantage), C.t_interval(same.xs(p, level="places").advantage)
            rows.append((m if p == 1 else "", str(p), n3(x.base.mean()), s3(x["new"].mean()), s3(x["return"].mean()), f"{s3(r['mean'])} {ci(r['low'], r['high'])}", f"{r['positive']} of 6", f"{s3(k['mean'])} {ci(k['low'], k['high'])}"))
    return head, rows, [0.8, 0.5, 0.6, 0.7, 0.75, 1.35, 0.5, 1.3]


def tabS5():
    head = ["Country", "Villages", "ResNet-50: 1", "3", "12", "ViT-B/16: 1", "3", "12"]
    a, b = C.Villages("ResNet-50"), C.Villages("ViT-B/16")
    adv = lambda v: [v.means(i, 1) - v.means(i, 2) for i in (0, 2, 5)]
    x, y = adv(a), adv(b)
    rows = [(M.NAMES.get(c, c.capitalize()), str(a.size[c]), *[s3(k[i]) for k in x], *[s3(k[i]) for k in y]) for i, c in enumerate(a.countries)]
    rows.append(("**All**", f"{a.size.sum()}", *[s3(k.mean()) for k in x], *[s3(k.mean()) for k in y]))
    return head, rows, [1.4, 0.8, 0.8, 0.7, 0.7, 0.8, 0.65, 0.65]


def tabS6():
    head = ["Image model", "Countries", "Before", "Gain, new country", "Gain, known country", "Advantage", "Interval over targets", "Jackknife interval"]
    rows = []
    for m in C.MODELS:
        v = C.Villages(m)
        for i, p in enumerate(C.LEVELS):
            r = v.estimate([(1, i, 1), (-1, i, 2)])
            assert r["positive"] == 23
            b = v.means(i, 0).mean()
            rows.append((m if p == 1 else "", str(p), n3(b), s4(v.means(i, 1).mean() - b), s4(v.means(i, 2).mean() - b), s4(r["mean"]), ci(r["low"], r["high"], 4), ci(r["jack_low"], r["jack_high"], 4)))
    return head, rows, [0.85, 0.7, 0.55, 0.8, 0.85, 0.75, 1.0, 1.0]


def tabS7():
    t = M.account_points()
    L = [1, 2, 3, 5, 8, 12, 15]
    head = ["Data", "Model", "*f*", "*B*", *[str(p) for p in L], "Slope"]
    rows = []
    short = {"Land use, 30 images": "Land use, 30 images, first test", "Land use, 30 images (second test)": "Land use, 30 images, second test", "Land use, 90 images": "Land use, 90 images, second test"}
    for name in t.data.unique():
        for m in C.MODELS:
            g = t[(t.data == name) & (t.model == m)].set_index("places")
            cell = lambda p: f"{g.predicted_advantage[p]:.4f}\n{g.measured_advantage[p]:.4f}".replace("-", "−") if p in g.index else "–"
            slope = (g.measured_advantage @ g.predicted_advantage) / (g.predicted_advantage ** 2).sum()
            rows.append((short.get(name, name) if m == "ResNet-50" else "", "ResNet" if m == "ResNet-50" else "ViT", f"{g.units_in_visit.iloc[0] / (g.units_in_visit.iloc[0] + g.units_in_archive.iloc[0]):.3f}", n3(g.B.iloc[0]), *[cell(p) for p in L], f"{slope:.2f}"))
    return head, rows, [1.1, 0.55, 0.45, 0.45, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.45]


def tabS8():
    head = ["Test, images", "Model", "Countries", "Recall before", "Gain, new", "Gain, return", "Advantage", "Over categories", "Over countries"]
    rows = []
    for label, path, size in (("First, 30", "satellite/results_fmow/fmow_report_{}.md", None), ("Second, 30", "satellite/results_size/size_report_{}.md", 30), ("Second, 90", "satellite/results_size/size_report_{}.md", 90)):
        for m, b in C.MODELS.items():
            g = C.land(m) if size is None else C.land(m, size, 2)
            text = (R / path.format(b)).read_text("utf-8")
            part = text.split("## The curve")[1].split("## Line")[0] if size is None else text.split("## All categories")[1].split("| Images | Change")[0]
            first = True
            for p in sorted(g.index.get_level_values("places").unique()):
                x = g.xs(p, level="places")
                a = C.t_interval(x.advantage)
                line = next(q for q in part.split("\n") if q.startswith(f"| {p} |" if size is None else f"| {size} | {p} |"))
                iv = re.findall(r"\[([+-][\d.]+), ([+-][\d.]+)\]", line)
                assert abs(float(iv[0][0]) - a["low"]) < 6e-5 and abs(float(iv[0][1]) - a["high"]) < 6e-5
                rows.append((label if first and m == "ResNet-50" else "", ("ResNet-50" if m == "ResNet-50" else m) if first else "", str(p), n3(x.base.mean()), s3((x["new"] - x.base).mean()), s3((x["return"] - x.base).mean()), s4(a["mean"]), ci(a["low"], a["high"], 4), ci(float(iv[1][0]), float(iv[1][1]), 4)))
                first = False
    return head, rows, [0.75, 0.75, 0.65, 0.6, 0.6, 0.6, 0.65, 0.95, 0.95]


def tabS9():
    head = ["Archive (villages)", "Visit", "Return to", "ResNet-50: count", "Predicted", "Measured", "95% interval", "ViT-B/16: predicted", "Measured", "95% interval"]
    a, b, rows, last = C.locked_advantages("ResNet-50"), C.locked_advantages("ViT-B/16"), [], None
    assert (a.training_set == b.training_set).all()
    for x, y in zip(a.itertuples(), b.itertuples()):
        shares = C.SHARES[x.archive]
        label = f"5 × 42" if x.archive == "42x5" else " + ".join(map(str, shares)) if len(shares) <= 3 else f"{shares[0]} + 4 × {shares[1]}"
        rows.append((label if (x.archive, x.visit) != last else "", str(x.visit), str(x.country_has), f"{x.if_only_number_counted:.4f}", f"{x.predicted:.4f}", f"{x.measured:.4f}", ci(x.low_95, x.high_95, 4), f"{y.predicted:.4f}", f"{y.measured:.4f}", ci(y.low_95, y.high_95, 4)))
        last = (x.archive, x.visit)
    return head, rows, [0.85, 0.38, 0.47, 0.58, 0.58, 0.58, 0.95, 0.58, 0.58, 0.95]


def tabS10():
    F = json.loads((R / "paper/results/facts.json").read_text("utf-8"))
    head = ["Image model", "Countries", "Villages in each", "Predicted", "Measured", "95% interval", "Lead of five countries"]
    rows = []
    for m in C.MODELS:
        for k, r in C.locked_budget(m).iterrows():
            e = F.get(f"locked budget, 5 minus {k} countries, {m}") if k != 5 else None
            rows.append((m if k == 1 else "", str(k), str(int(r.villages_each)), n3(r.predicted), n3(r.measured), ci(r.low_95, r.high_95), "–" if e is None else f"{e['mean']:.3f} {ci(e['jack_low'], e['jack_high'])}"))
    return head, rows, [0.9, 0.75, 0.75, 0.75, 0.75, 1.1, 1.5]


def tabS11():
    head = ["Experiment", "Quantity", "Predicted", "Measured", "Over animals", "Over locations", "Above zero"]
    rows = []
    names = [("new place minus place with 9", "New place minus return to the place with 9"), ("new place minus place with 2", "New place minus return to the place with 2"), ("archive 5+5+5 minus archive 9+4+2", "Archive of 5 + 5 + 5 minus archive of 9 + 4 + 2")]
    for m in C.MODELS:
        for i, (k, lab) in enumerate(names):
            r = C.locked_test(m, k)
            rows.append((f"Unequal shares (9, 4 and 2 bursts), {m}" if i == 0 else "", lab, s3(r["predicted"]), s3(r["mean"]), ci(r["low"], r["high"]), ci(r["low2"], r["high2"]), r["above"]))
    F = json.loads((R / "paper/results/facts.json").read_text("utf-8"))["network account"]
    text = (R / "locked/results_network/places_report.md").read_text("utf-8").split("\n")
    for i, (k, lab, p) in enumerate((("narrow archive (3 places) + images from a new place", "Archive of 3 places, gain from a new place", None), ("narrow archive + images from its places", "Archive of 3 places, gain from known places", None), ("wide archive + the same images from a new place", "Archive of 7 to 15 places, gain from a new place", None),
                                     ("wide archive + the same images from those 3 places", "Archive of 7 to 15 places, gain from known places", None), ("wide archive, new place - same places", "Archive of 7 to 15 places, new minus known places", F["predicted_wide"]))):
        c = [x.strip() for x in next(q for q in text if q.startswith(f"| {k} |")).strip("|").split("|")]
        iv = [tuple(float(z) for z in x.strip("[]").split(",")) for x in c[2:4]]
        rows.append(("All weights trained, ResNet-50" if i == 0 else "", lab, "–" if p is None else s3(p), s3(float(c[1])), ci(*iv[0]), ci(*iv[1]), c[4]))
    return head, rows, [1.15, 1.75, 0.6, 0.6, 0.95, 0.95, 0.5]


def tabS12():
    head = ["Image model", "Hospitals", "Recall before", "Gain, new: predicted", "Measured", "Gain, return: predicted", "Measured", "Advantage: predicted", "Measured", "Over cancers", "Over hospitals", "Above zero"]
    rows = []
    for m in C.MODELS:
        for n, r in C.hospital_curve(m).iterrows():
            rows.append((m if n == 1 else "", str(n), n3(r.recall), s3(r.forecast_new), s3(r.gain_new), s3(r.forecast_return), s3(r.gain_return), s3(r.forecast), s3(r["mean"]), ci(r.low, r.high), ci(r.site_low, r.site_high), f"{int(r.positive)} of {int(r.n)}"))
    return head, rows, [0.54, 0.5, 0.42, 0.49, 0.53, 0.49, 0.53, 0.55, 0.53, 0.74, 0.74, 0.44]


def tabS13():
    head = ["Cancer", "Patients", "Hospitals", "Tested at", "ResNet: 15 of 1", "15 of 8", "21 of 1", "New − known, 1", "New − known, 8", "ViT: 15 of 1", "15 of 8", "21 of 1", "New − known, 1", "New − known, 8"]
    p = C.read("paper/results/patients_by_hospital.csv")
    n = p.groupby("cancer").agg(patients=("patients", "sum"), hospitals=("hospital", "nunique"))
    m, t = [C.hospital_means(k) for k in C.MODELS], C.hospital_rows("ResNet-50").groupby("cancer").target.nunique()
    g = lambda x, c, k, a: x.loc[(c, k), a]
    d3 = lambda x: "0.000" if abs(x) < 0.0005 else s3(x)
    cells = lambda x, c: [n3(g(x, c, 1, "base")), n3(g(x, c, 8, "base")), n3(g(x, c, 1, "return")), d3(g(x, c, 1, "new") - g(x, c, 1, "return")), d3(g(x, c, 8, "new") - g(x, c, 8, "return"))]
    rows = [(C.CANCERS[c], str(n.patients[c]), str(n.hospitals[c]), str(t[c]), *cells(m[0], c), *cells(m[1], c)) for c in sorted(C.CANCERS, key=lambda c: C.CANCERS[c])]
    mean = [x.groupby("hospitals").mean().assign(cancer="all").set_index("cancer", append=True).swaplevel() for x in m]
    rows.append(("**Mean**", "", "", "", *cells(mean[0], "all"), *cells(mean[1], "all")))
    return head, rows, [1.15, 0.47, 0.5, 0.4, 0.4, 0.38, 0.38, 0.41, 0.41, 0.4, 0.38, 0.38, 0.42, 0.42]


ALL = {k: globals()[k] for k in ("tabS1", "tabS2", "tabS3", "tabS4", "tabS5", "tabS6", "tabS7", "tabS8", "tabS9", "tabS10", "tabS11", "tabS12", "tabS13")}
if __name__ == "__main__":
    for k, f in ALL.items():
        h, r, w = f()
        print(f"\n{k} widths {sum(w):.2f}\n", " | ".join(h))
        for x in r:
            assert len(x) == len(h) == len(w), (k, x)
            print("  ", " | ".join(str(c).replace("\n", " / ") for c in x))
