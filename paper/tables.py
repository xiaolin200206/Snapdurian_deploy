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
    pair, sp, oo = "iwildcam/results_pairs/pairs_report.md", "iwildcam/results_species/species_control_report.md", "iwildcam/results_ood/ood_report.md"
    a = report(sp, "new_site - old_same")
    head = ["Test", "Commit, time", "Registered criterion", "Outcome"]
    rows = [
        ("Farms H1: each redeployed model beats its predecessor on the next farm", "a44d965\n28 Oct 21:27", "Mean of the three differences above zero", "Supported: +0.107 (+0.147, +0.096, +0.078)"),
        ("Farms H2: fewer corrections per photograph at the last farm than at the first", "a44d965", "Lower rate", "Supported: 5.5 against 11.7"),
        ("Farms H3: models with the newest farm swapped in beat models that keep the archive (Fig. 1A)", "a44d965", "Higher mean of three seeds at two of three steps", "Supported at three of three: +0.104, +0.041, +0.028"),
        ("Farms H4: the model’s predictions anchor the annotator", "a44d965", "More boxes match when predictions are shown", "Dropped before any of its data were locked"),
        ("870 pairs of camera locations (fig. S2)", "197a218\n13 Dec 11:32", "None; mean effect with 95% interval, and rules for choosing the source", "+0.0118 [0.0063, 0.0181]; source sharing most classes +0.0342 [0.0226, 0.0461]"),
        ("New place against the same animals from known places (Fig. 1C)", "73a8e3c\n24 Dec 21:58", "95% interval above zero", f"Confirmed: {a[0]:+.4f} [{a[1]:.4f}, {a[2]:.4f}], *P* = 0.009"),
        ("The same at untouched locations, main group (Fig. 1D)", "67be04c\n24 Dec 22:28", "97.5% interval above zero", "Confirmed: +0.0210 [0.0090, 0.0339], *P* < 0.001"),
        ("Source chosen from five photographs of the target against a random source", "67be04c", "97.5% interval above zero", "Not confirmed: +0.0072 [−0.0007, 0.0152], *t*_{31} = 2.1, *P* = 0.04"),
        ("Narrow archive: new place against known places (Fig. 2B)", "f33b640\n24 Dec 23:19", "Two 97.5% intervals above zero", f"Confirmed: {t('H3a ResNet-50')}, {q('H3a ResNet-50')}"),
        ("That advantage, narrow minus wide archive (Fig. 2B)", "f33b640", "Two 97.5% intervals above zero", f"Confirmed: {t('H3b ResNet-50')}, {q('H3b ResNet-50')}"),
        ("Both with a second image model (fig. S3)", "e956f59\n25 Dec 02:38", "Two 97.5% intervals above zero", f"Confirmed: {t('H3a ViT-B/16')}, {q('H3a ViT-B/16')}; {t('H3b ViT-B/16')}, {q('H3b ViT-B/16')}"),
        ("Land use F1: archive of 3 countries, new country against return visit (fig. S8A)", "b5965f3\n25 Dec 02:45", "Two 98.3% intervals above zero", f"Confirmed, below 0.01: {t('F1 ResNet-50')}, {q('F1 ResNet-50')}. ViT confirmed: {t('F1 ViT-B/16')}, {q('F1 ViT-B/16')}"),
        ("Land use F2: that advantage, 3 minus 15 countries", "b5965f3", "Two 98.3% intervals above zero", f"Confirmed: {t('F2 ResNet-50')}, {q('F2 ResNet-50')}. ViT confirmed: {t('F2 ViT-B/16')}, {q('F2 ViT-B/16')}"),
        ("Land use F3: the schedule of the camera traps (more than a third of the first advantage left at 3 countries, less than a third at 15)", "b5965f3", "Both parts with two 98.3% intervals above zero", "Not confirmed with either image model: second part +0.0007 [−0.0033, 0.0046]; ViT +0.0050 [−0.0029, 0.0129]"),
        ("Land use S1: as F1, with 90 images of each category (fig. S8C)", "ff7e0f4\n25 Dec 07:28", "Two 97.5% intervals above zero", f"Confirmed, below 0.01: {t('S1 ResNet-50')}, {q('S1 ResNet-50')}. ViT confirmed: {t('S1 ViT-B/16')}, {q('S1 ViT-B/16')}"),
        ("Land use S2: as F2, with 90 images", "ff7e0f4", "Two 97.5% intervals above zero", f"Confirmed: {t('S2 ResNet-50')}, {q('S2 ResNet-50')}. ViT not confirmed: {t('S2 ViT-B/16')}, {q('S2 ViT-B/16')}"),
        ("Villages P1: archive of 1 country, new country against known country (Fig. 3)", "3c20119\n25 Dec 08:00; amended c280abf 12:06", "Two 97.5% intervals above zero", f"Confirmed, above 0.01: {j('villages P1 ResNet-50')}, {qj('villages P1 ResNet-50')}. ViT confirmed: {j('villages P1 ViT-B/16')}, {qj('villages P1 ViT-B/16')}"),
        ("Villages P2: that advantage, 1 minus 12 countries", "3c20119, c280abf", "Two 97.5% intervals above zero", f"Confirmed: {j('villages P2 ResNet-50')}, {qj('villages P2 ResNet-50')}. ViT confirmed: {j('villages P2 ViT-B/16')}, {qj('villages P2 ViT-B/16')}"),
    ]
    return head, rows, [2.05, 0.95, 1.25, 2.25]


def tabS2():
    head, rows = ["Farm", "District, state", "Date (2026)", "Trees", "Photographs", "Boxes", "Deployed model, training photographs"], []
    place = {"pahang": ("1", "Bentong, Pahang", "30 October", "v0, 1589"), "penang": ("2", "Barat Daya, Penang", "6 November", "v1, 1909"), "johor": ("3", "Tangkak, Johor", "19 November", "v2, 2018"), "labis": ("4", "Segamat, Johor (Labis)", "27 November", "v3, 2209")}
    for s, (i, d, when, v) in place.items():
        r = json.loads((R / f"sites/{s}/lock.json").read_text("utf-8"))["split_report"]
        test, every = [sum(int(x) for x in re.findall(r"=(\d+)", line)) for line in r.split("\n") if line.startswith("boxes")]
        a, b, t = re.search(r"all trees (\d+), even-tree test set (\d+) \((\d+) trees", r).groups()
        rows.append((i, d, when, f"{len(pd.read_csv(R / f'sites/{s}/trees.csv'))} ({t})", f"{a} ({b})", f"{every} ({test})", v))
    return head, rows, [0.45, 1.45, 0.95, 0.75, 1.0, 1.0, 0.9]


def tabS3():
    head = ["Training photographs", "Farm 2, Penang", "Farm 3, Johor", "Farm 4, Labis"]
    f = lambda v: f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})"
    t, rows = C.farm_swap(), [("**Swap test (Fig. 1A)**", "", "", "")]
    farms = list(t.scored_on.unique())
    for arm, lab in (("archive kept", "Archive kept (1589, 1909, 2018 photographs)"), ("newest farm swapped in", "Newest farm swapped in (same numbers)")):
        rows.append((lab, *[f(t[(t.scored_on == s) & (t.training_set == arm)].mAP50) for s in farms]))
    p = C.farm_photos()
    rows.append(("**More of the archive against a new farm (Fig. 1B)**", "", "", ""))
    for a, b in ((400, 0), (800, 0), (1269, 0), (1589, 0), (1269, 80), (1269, 160), (1269, 320)):
        rows.append((f"{a} of the archive" + (f" + {b} of farm 1" if b else ""), *[f(p[(p.scored_on == s) & (p.archive_photographs == a) & (p.photographs_of_farm_1 == b)].mAP50) for s in farms]))
    r = json.loads((R / "results/exploratory/public_replication.json").read_text("utf-8"))["scores"]
    g = lambda s, m: f([r[f"{s}|{m}|{i}"] for i in range(3)]) if f"{s}|{m}|0" in r else "–"
    rows.append(("**Field photographs alone, without the archive**", "", "", ""))
    for m, lab in (("M1", "320 of farm 1"), ("S2", "211 of farm 1 + 109 of farm 2"), ("M2", "320 of farm 1 + 109 of farm 2"), ("S3", "238 of farms 1 and 2 + 191 of farm 3"), ("M3", "All 620 of farms 1 to 3")):
        rows.append((lab, *[g(s, m) for s in ("penang", "johor", "labis")]))
    return head, rows, [2.6, 1.3, 1.3, 1.3]


def tabS4():
    sp, oo = "iwildcam/results_species/species_control_report.md", "iwildcam/results_ood/ood_report.md"
    head = ["Images that replace archive images", "30 locations (Fig. 1C), 444 pairs", "Untouched, main group (Fig. 1D), 252 pairs", "Untouched, other groups, 73 pairs"]
    f = lambda x: f"{x[0]:+.4f} {ci(x[1], x[2], 4)}".replace("-", "−")
    rows = [("New location", f(report(sp, "new_site")), f(report(oo, "new_site, main group")), f(report(oo, "new_site, other groups"))),
            ("Same animals, known locations", f(report(sp, "old_same")), f(report(oo, "old_same, main group")), f(report(oo, "old_same, other groups"))),
            ("Random images, known locations", f(report(sp, "old_random")), "–", "–"),
            ("New location minus same animals, known locations", f(report(sp, "new_site - old_same")), f(report(oo, "new_site - old_same, main group")), f(report(oo, "new_site - old_same, other groups")))]
    return head, rows, [1.7, 1.6, 1.6, 1.6]


def tabS5():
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


def tabS6():
    head = ["Image model", "Places", "Recall before", "Gain, new place", "Gain, return visit", "Advantage [95% interval]", "Above zero"]
    rows = []
    for m in C.MODELS:
        c = C.curve(m)
        for p in (1, 2, 3, 5, 8, 15):
            x = c.xs(p, level="places")
            r = C.t_interval(x.advantage)
            rows.append((m if p == 1 else "", str(p), n3(x.base.mean()), s3(x["new"].mean()), s3(x["return"].mean()), f"{s3(r['mean'])} {ci(r['low'], r['high'])}", f"{r['positive']} of 6"))
    return head, rows, [1.0, 0.6, 0.9, 1.0, 1.0, 1.4, 0.6]


def tabS7():
    head = ["Country", "Villages", "ResNet-50: 1", "3", "12", "ViT-B/16: 1", "3", "12"]
    a, b = C.Villages("ResNet-50"), C.Villages("ViT-B/16")
    adv = lambda v: [v.means(i, 1) - v.means(i, 2) for i in (0, 2, 5)]
    x, y = adv(a), adv(b)
    rows = [(M.NAMES.get(c, c.capitalize()), str(a.size[c]), *[s3(k[i]) for k in x], *[s3(k[i]) for k in y]) for i, c in enumerate(a.countries)]
    rows.append(("**All**", f"{a.size.sum()}", *[s3(k.mean()) for k in x], *[s3(k.mean()) for k in y]))
    return head, rows, [1.4, 0.8, 0.8, 0.7, 0.7, 0.8, 0.65, 0.65]


def tabS8():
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


def tabS9():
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


def tabS10():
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


ALL = {k: globals()[k] for k in ("tabS1", "tabS2", "tabS3", "tabS4", "tabS5", "tabS6", "tabS7", "tabS8", "tabS9", "tabS10")}
if __name__ == "__main__":
    for k, f in ALL.items():
        h, r, w = f()
        print(f"\n{k} widths {sum(w):.2f}\n", " | ".join(h))
        for x in r:
            assert len(x) == len(h) == len(w), (k, x)
            print("  ", " | ".join(str(c).replace("\n", " / ") for c in x))
