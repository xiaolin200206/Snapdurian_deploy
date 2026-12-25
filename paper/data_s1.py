"""Data S1: the values behind every figure, with the statistics of the tests. All cells are results of released code, so they are values and not formulas."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy import stats
import common as C, main_figures as M, supplementary_figures as S, tables as T
NAMES = {1: "white-lipped peccary", 2: "Central American agouti", 4: "cougar", 6: "collared peccary", 8: "ocelot", 15: "jaguar", 17: "great tinamou", 24: "cattle", 28: "olive baboon", 32: "African bush elephant", 33: "Gambian pouched rat",
         36: "impala", 47: "African buffalo", 48: "plains zebra", 49: "giraffe", 52: "Günther's dik-dik", 96: "Grevy's zebra", 114: "handsome spurfowl", 115: "L'Hoest's monkey", 116: "black-fronted duiker", 145: "gray fox", 146: "ocellated turkey",
         147: "great curassow", 148: "lowland paca", 149: "Baird's tapir", 152: "gray-headed dove", 153: "Central American red brocket"}
F = json.loads((C.ROOT / "paper/results/facts.json").read_text("utf-8")); sheets = []
add = lambda name, about, df, note="": sheets.append((name, about, df.reset_index(drop=True), note))

rows = []
def test(name, fig, level, d, second="", jack=False):
    rows.append(dict(test=name, figure=fig, estimate=d["mean"], interval_level=level, low=d["jack_low"] if jack else d["low"], high=d["jack_high"] if jack else d["high"], statistic="t" if "t" in d else "two-way bootstrap", value=(d["jack_t"] if jack else d.get("t")), degrees_of_freedom=d.get("df"), P_two_sided=d["jack_p"] if jack else d["p"], N=d["n"], note=second))
c = C.control(); test("Same animals: new place", "1A", .95, dict(mean=.0279, low=.0190, high=.0367, p=C.two_way(c, "new_site")["p"], n=444), "registered intervals, 2000 replicates; P from 20,000 replicates")
test("Same animals: known places", "1A", .95, dict(mean=.0121, low=.0059, high=.0217, p=C.two_way(c, "old_same")["p"], n=444)); test("Same animals: random images from known places", "1A", .95, dict(mean=.0004, low=-.0011, high=.0019, p=C.two_way(c, "old_random")["p"], n=444))
test("Same animals: new place minus known places (registered)", "1A", .95, dict(mean=.0158, low=.0055, high=.0255, p=C.two_way(c, "new_minus_same")["p"], n=444)); u = C.untouched(); test("Untouched locations, main group: new place minus known places (registered)", "1B", .975, dict(mean=.0210, low=.0090, high=.0339, p=C.two_way(u, "new_minus_same", .975)["p"], n=252))
for k, n in (("untouched", "at untouched locations"), ("30", "at the 30 locations")):
    q = F[f"gain by animal, {k} locations"]; rows.append(dict(test=f"Gain from a new place and number of places at which the archive shows the animal, {n}", figure="1C" if k == "untouched" else "", estimate=q["rank_correlation"], statistic="Spearman rank correlation", P_two_sided=q["p"], N=q["with_five_pairs"], note="exploratory, over animals with at least five pairs"))
for m in C.MODELS:
    fig = "2B" if m == "ResNet-50" else "S1B"
    test(f"Archive of 3 places: new minus known places, {m} (registered)", fig, .975, F[f"H3a {m}"], "over 8 animals"); test(f"That advantage, 3 minus 7 to 15 places, {m} (registered)", fig, .975, F[f"H3b {m}"], "over 8 animals"); test(f"Archive of 7 to 15 places: new minus known places, {m}", fig, .95, F[f"wide adv {m}"], "over 8 animals")
    test(f"30 images of 7 to 15 places minus 42 images of 3 places, {m}", "2A" if fig == "2B" else "S1A", .95, F[f"wide30-narrow42known {m}"], "exploratory, over 8 animals"); test(f"False alarms per 1000: new minus known, archive of 3 places, {m}", "S2A", .95, F[f"alarm {m}"], "over 8 animals"); test(f"F1: new minus known, archive of 3 places, {m}", "S2B", .95, F[f"f1 {m}"], "over 8 animals")
for m in C.MODELS:
    fig = "3" if m == "ResNet-50" else "S3A"
    test(f"Villages, archive of 1 country: new minus known country, {m} (registered)", fig, .975, F[f"villages P1 {m}"], "jackknife over 23 countries in all roles", True); test(f"Villages: that advantage, 1 minus 12 countries, {m} (registered)", fig, .975, F[f"villages P2 {m}"], "jackknife", True); test(f"210 villages of 2 countries minus 294 of 1 country, {m}", fig, .95, F[f"villages 210 of 2 - 294 of 1 {m}"], "exploratory, jackknife", True)
for m in C.MODELS:
    w = C.Villages(m).estimate([(1, 5, 0), (-1, 4, 2)]); test(f"210 villages of 12 countries minus 294 of 8 countries, {m}", "3" if m == "ResNet-50" else "S3A", .95, w, "exploratory, jackknife", True)
for m in C.MODELS:
    for k, n, l in (("F1", "Land use, 30 images, archive of 3 countries: new minus return (registered)", 1 - .05 / 3), ("F2", "Land use, 30 images: that advantage, 3 minus 15 countries (registered)", 1 - .05 / 3), ("S1", "Land use, 90 images, archive of 3 countries: new minus return (registered)", .975), ("S2", "Land use, 90 images: that advantage, 3 minus 15 countries (registered)", .975)): test(f"{n}, {m}", "S6A" if k[0] == "F" else "S6C", round(l, 4), F[f"{k} {m}"], "over categories")
for m in C.MODELS:
    for r, name, fig in (("V1", "Fixed in advance, V1: 84 villages from the country with 21 minus from that with 126", ""), ("V2", "Fixed in advance, V2: archive 70+70+70 minus archive 170+10+10+10+10", ""), ("V4", "Fixed in advance, V4: 5 countries with 86 villages minus 1 with 700", "5B"), ("V5", "Fixed in advance, V5: 5 countries with 86 villages minus 10 with 9", "5B")):
        q = F[f"locked {r} {m}"]; se = (q["high2"] - q["mean"]) / stats.t.ppf(.99375, 22); rows.append(dict(test=f"{name}, {m} (registered)", figure=fig, estimate=q["mean"], interval_level=.9875, low=q["low2"], high=q["high2"], statistic="t", value=q["mean"] / se, degrees_of_freedom=22, P_two_sided=2 * stats.t.sf(q["mean"] / se, 22), N=23, note=f"jackknife over 23 countries in all roles; predicted {q['predicted']:.4f}; t and P from the rounded interval"))
    q = F[f"locked cameras {m}"]["C1"]; test(f"Fixed in advance, C1: 6 bursts from the place with 2 minus from the place with 9, {m} (registered)", "5C" if m == "ResNet-50" else "", .975, q, f"over 8 animals; predicted {F[f'locked C1 {m}']['predicted']:.4f}")
test("Fixed in advance, W1: archive of 3 places, new minus known places, all weights trained (registered)", "5D", .975, F["W1"], f"over 8 animals; predicted {F['network account']['predicted_narrow']:.4f}"); test("Fixed in advance, W2: that advantage, 3 minus 7 to 15 places, all weights trained (registered)", "5D", .975, F["W2"], "over 8 animals"); test("Archive of 7 to 15 places: new minus known places, all weights trained", "5D", .95, F["network wide"], "over 8 animals")
add("Tests", "Statistics and P values of the tests", pd.DataFrame(rows), "Two-sided P values. Table S1 gives the registered criteria and both intervals of each test.")
pair = dict(new_site="gain_new_place", old_same="gain_same_animals_from_known_places", old_random="gain_random_images_from_known_places", new_minus_same="new_place_minus_same_animals")
add("Fig 1A", "Gain in recall for 444 pairs of camera locations (location numbers of iWildCam)", c.rename(columns=pair)); add("Fig 1B", "Gain in recall for 252 pairs at 12 untouched locations (location numbers of iWildCam)", u.rename(columns=pair))
add("Fig 1C", "Gain in recall of each animal, and the number of places and images with which the archive shows it", pd.concat([C.by_animal(k).reset_index().assign(test_locations=n) for k, n in ((True, "untouched"), (False, "the 30 locations"))]).assign(animal=lambda t: t.animal.map(lambda k: f"{NAMES[k]} ({k})")), "Pairs whose new location supplies at least ten images of the animal. Figure 1C shows the animals with at least five pairs at the untouched locations.")
long = lambda f: pd.concat([f(m).reset_index().assign(model=m) for m in C.MODELS])
named = lambda t: t.assign(animal=t.animal.map(lambda k: f"{NAMES[k]} ({k})"))
add("Figs 2AB S1AB", "Recall of eight animals for six training sets, two image models", named(long(C.places))); add("Figs 2C S1C", "Camera curve: recall before a visit, gains and advantage for six animals", named(long(C.curve)).rename(columns={"base": "recall_of_archive", "new": "gain_new_place", "return": "gain_return_visit"}))
v = {m: C.Villages(m) for m in C.MODELS}; r = []
for m, x in v.items():
    for i, p in enumerate(C.LEVELS):
        g = [x.estimate([(1, i, a), (-1, i, 0)]) for a in (1, 2)]; a = x.estimate([(1, i, 1), (-1, i, 2)]); r.append(dict(model=m, countries=p, correlation_archive=x.means(i, 0).mean(), correlation_with_new_country=x.means(i, 1).mean(), correlation_with_known_country=x.means(i, 2).mean(), gain_new=g[0]["mean"], gain_new_low=g[0]["jack_low"], gain_new_high=g[0]["jack_high"], gain_known=g[1]["mean"], gain_known_low=g[1]["jack_low"], gain_known_high=g[1]["jack_high"], advantage=a["mean"], advantage_low=a["jack_low"], advantage_high=a["jack_high"]))
add("Figs 3AB 4C S3A", "Village wealth by the number of countries in the archive (95% jackknife intervals)", pd.DataFrame(r))
add("Fig 3C", "Correlation and advantage at each target country", pd.concat([pd.DataFrame({"model": m, "country": [M.NAMES.get(c, c.capitalize()) for c in x.countries], "villages": [int(x.size[c]) for c in x.countries], **{f"advantage_{p}": x.means(i, 1) - x.means(i, 2) for i, p in enumerate(C.LEVELS)}, **{f"archive_{p}": x.means(i, 0) for i, p in enumerate(C.LEVELS)}}) for m, x in v.items()]))
k, fits = C.collapse(); k["training_set"] = k.arm.map({0: "archive", 1: "with new place", 2: "with return visit"}); add("Figs 4A S4", "Scores of all training sets against the concentration of their data", k.drop(columns="arm").rename(columns={"units": "records (bursts or villages)"}), "Least-squares fits, score = a + b x concentration + c / records: " + "; ".join(f"{q[0]}, {q[1]}: a = {b[0][0]:.4f}, b = {b[0][1]:.4f}, c = {b[0][2]:.4f}, R2 = {b[1]:.4f}" for q, b in fits.items()))
add("Figs 4BCD S6ABC", "Advantage predicted from the archives alone and measured, 56 comparisons", M.account_points(), "Share of the visit f = units_in_visit / (units_in_visit + units_in_archive); predicted advantage = 2 f (1 - f) B / places. Intervals: Student's t over animals or categories, jackknife over countries for village wealth.")
add("Forecasts", "Advantage predicted with B from archives of at most p places only, and measured (46 comparisons)", M.forecasts(M.account_points()), "See Forecasts from the places in hand, in Materials and Methods.")
add("Fig 5A", "Villages, unequal shares: 20 advantages of a new country, predicted before the experiment and measured (95% jackknife intervals)", long(C.locked_advantages).drop(columns=["index", "training_set", "share"], errors="ignore")[["model", "archive", "visit", "country_has", "predicted", "if_only_number_counted", "measured", "low_95", "high_95"]].rename(columns={"visit": "villages_added", "country_has": "return_visit_to_the_country_with", "if_only_number_counted": "predicted_if_only_the_number_of_countries_counted"}))
add("Fig 5B", "Six archives of equal cost: correlation predicted before the experiment and measured (95% jackknife intervals)", long(C.locked_budget))
add("Fig 5C", "Camera traps, unequal shares: recall before a visit and gain from six more bursts, for each animal", named(long(C.locked_cameras)).rename(columns=dict(graded="recall_of_archive_9_4_2", equal="recall_of_archive_5_5_5", new="gain_new_place", large="gain_return_to_place_with_9", small="gain_return_to_place_with_2")))
add("Fig 5D", "All weights trained: recall of eight animals for six training sets", named(C.places("whole network").reset_index()))
al = pd.concat([C.read(f"iwildcam/results_overnight/false_alarms_places_{b}.csv").assign(model=m) for m, b in C.MODELS.items()]); al["archive"] = al.archive.map({"few": "3 places", "many": "7 to 15 places"}); al["arm"] = al.arm.map({"base": "archive alone", "new": "with new place", "same": "with known places"}); al["alarm"] *= 1000; add("Fig S2", "False alarms per 1000 other images and F1 for eight animals", named(al).rename(columns={"alarm": "false_alarms_per_1000"}))
r = []
for metric, lab in (("within", "differences within countries"), ("published", "wealth as published"), ("urban", "urban villages, as published"), ("rural", "rural villages, as published")):
    for m in C.MODELS: a = C.Villages(m, metric).estimate([(1, 0, 1), (-1, 0, 2)]); r.append(dict(outcome=lab, model=m, advantage=a["mean"], low=a["jack_low"], high=a["jack_high"], t=a["jack_t"], P_two_sided=a["jack_p"], targets_above_zero=a["positive"]))
add("Fig S3B", "Advantage of a new country for other outcomes, archive of 1 country (95% jackknife intervals)", pd.DataFrame(r)); add("Fig S3C", "Gain from each new country at each target, archive of 3 countries, and likeness", long(lambda m: S.likeness(m).set_index("target")).rename(columns={"target": "target_country", "source": "new_country", "gain": "gain_in_correlation", "similarity": "likeness"}))
add("Fig S5", "Invented data: mean scores, advantage (standard error over 600 draws) and prediction", S.simulation().rename(columns={"base": "score_of_archive", "new": "score_with_new_country", "return": "score_with_known_country", "se": "standard_error", "predicted": "predicted_advantage"})); g = pd.concat([C.land(m, n, 2).reset_index().assign(model=m, images=n) for m in C.MODELS for n in (30, 90)] + [C.land(m).reset_index().assign(model=m, images=30, test="first") for m in C.MODELS]); g["test"] = g["test"].fillna("second"); add("Fig S6", "Land use: recall before a visit and after it, for each category", g.assign(category=g.category.map(dict(enumerate(json.loads((C.ROOT / "satellite/design_fmow/design_fmow.json").read_text("utf-8"))["categories"])))).rename(columns={"places": "countries", "base": "recall_of_archive", "new": "recall_with_new_country", "return": "recall_with_known_country"}))

wb = Workbook(); ws = wb.active; ws.title = "Contents"; head = PatternFill("solid", fgColor="E8EEF7"); font = lambda **k: Font(name="Arial", size=10, **k)
ws.append(["Data S1. Values shown in the figures of: The value of new data depends on how many places a model has already seen"]); ws["A1"].font = Font(name="Arial", size=12, bold=True); ws.append(["Every value is computed by the code in the folder paper of https://github.com/xiaolin200206/Snapdurian_deploy from the released results. Recall, F1 and correlations are fractions. Numbers in parentheses after animals are the class numbers of iWildCam 2.0."]); ws["A2"].font = font(); ws.append([]); ws.append(["Sheet", "Contents", "Rows"])
for name, about, df, note in sheets:
    ws.append([name, about, len(df)]); ws.cell(ws.max_row, 1).hyperlink = f"#'{name}'!A1"
    s = wb.create_sheet(name); s.append([about]); s["A1"].font = font(bold=True); s.append([note]); s["A2"].font = font(italic=True); s.append([str(x).replace("_", " ") for x in df.columns])
    for q in df.astype(object).where(df.notna(), None).itertuples(index=False): s.append([x.item() if isinstance(x, np.generic) else x for x in q])
    for i, col in enumerate(df.columns, 1):
        cell = s.cell(3, i); cell.font = font(bold=True); cell.fill = head; cell.alignment = Alignment(wrap_text=True, vertical="top"); num = pd.api.types.is_float_dtype(df[col]) or col in ("P_two_sided", "value", "low", "high", "estimate"); w = max(9, min(60 if name == "Tests" and i == 1 else 34, int(df[col].astype(str).str.len().quantile(.98)) + 2 if not num else 11)); s.column_dimensions[get_column_letter(i)].width = w
        for y in range(4, 4 + len(df)):
            q = s.cell(y, i); q.font = font()
            if isinstance(q.value, float): q.number_format = "0.0E+00" if col.startswith("P_") and q.value < 1e-3 else "0.0000"
            elif isinstance(q.value, str) and name == "Tests": q.alignment = Alignment(wrap_text=True, vertical="top")
    s.freeze_panes = "A4"; s.auto_filter.ref = f"A3:{get_column_letter(len(df.columns))}{3 + len(df)}"
for i, w in ((1, 20), (2, 92), (3, 9)): ws.column_dimensions[get_column_letter(i)].width = w
for row in ws.iter_rows(min_row=4, max_row=ws.max_row):
    for q in row: q.font = font(bold=q.row == 4, color="1F4E9E" if q.column == 1 and q.row > 4 else None, underline="single" if q.column == 1 and q.row > 4 else None); q.fill = head if q.row == 4 else PatternFill()
wb.properties.creator = "Lin Ding Shan"; wb.properties.title = "Data S1"; wb.save(C.ROOT / "paper/results/Data_S1.xlsx"); print([(n, len(d)) for n, _, d, _ in sheets])
