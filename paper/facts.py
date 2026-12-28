"""Every number that the manuscript states, computed from the released result files (independent of the figure code where possible)."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
import common as C, main_figures as M, supplementary_figures as S
F = {}
# cameras
c = C.control(); F["control"] = [len(c), c.source.nunique(), c.target.nunique(), c.new_site.mean(), c.old_same.mean(), c.old_random.mean(), c.new_minus_same.mean(), c.new_minus_same.mean() / c.new_site.mean(), C.two_way(c, "new_minus_same")["p"]]
u = C.untouched(); F["untouched"] = [len(u), u.source.nunique(), u.target.nunique(), u.new_minus_same.mean(), int((u.groupby("target").new_minus_same.mean() > 0).sum()), C.two_way(u, "new_minus_same", 0.975)["p"]]
for k, late in (("untouched", True), ("30", False)):
    h = C.by_animal(late); q = h[h.pairs >= 5]; r = stats.spearmanr(q.places_in_archive, q.gain_new_place); F[f"gain by animal, {k} locations"] = dict(animals=len(h), with_five_pairs=len(q), rank_correlation=r[0], p=r[1], with_images=stats.spearmanr(q.images_in_archive, q.gain_new_place)[0], advantage=stats.spearmanr(q.places_in_archive, q.gain_new_place - q.gain_known_places)[0], low_places=int(q.places_in_archive.min()), high_places=int(q.places_in_archive.max()))
o = C.untouched(False); F["untouched other"] = [len(o), o.source.nunique(), o.target.nunique(), o.new_minus_same.mean(), o.new_site.mean(), o.old_same.mean()]
for m in C.MODELS:
    q = C.places(m); F[f"places {m}"] = q.mean().round(4).to_dict()
    adv = q["narrow + new place"] - q["narrow + known places"]; wide = q["wide + new place"] - q["wide + known places"]
    F[f"H3a {m}"] = C.t_interval(adv, .975); F[f"H3b {m}"] = C.t_interval(adv - wide, .975); F[f"wide adv {m}"] = C.t_interval(wide); F[f"wide30-narrow42known {m}"] = C.t_interval(q["wide"] - q["narrow + known places"]); F[f"wide30-narrow42new {m}"] = C.t_interval(q["wide"] - q["narrow + new place"])
    for k in ("alarm", "f1"):
        a = S.alarms(m)[k]; F[f"{k} {m}"] = C.t_interval((a["few", "new"] - a["few", "same"]) * (1000 if k == "alarm" else 1))
    k = C.curve(m); b = k.groupby("places")[["base", "new", "return", "advantage"]].mean(); F[f"curve {m}"] = b.round(4).to_dict("index"); F[f"share of rise by 5 places {m}"] = (b.base[5] - b.base[1]) / (b.base[15] - b.base[1]); F[f"ratio at 1 {m}"] = b["new"][1] / b["return"][1]
# villages
for m in C.MODELS:
    v = C.Villages(m); b = pd.DataFrame({a: [v.means(i, k).mean() for i in range(6)] for k, a in enumerate(("base", "new", "return"))}, index=C.LEVELS)
    F[f"villages {m}"] = b.round(4).to_dict("index"); F[f"village ratio {m}"] = (b.new[1] - b.base[1]) / (b["return"][1] - b.base[1])
    for nm, terms, l in (("P1", [(1, 0, 1), (-1, 0, 2)], .975), ("P2", [(1, 0, 1), (-1, 0, 2), (-1, 5, 1), (1, 5, 2)], .975), ("210 of 2 - 294 of 1", [(1, 1, 0), (-1, 0, 2)], .95), ("advantage at 12", [(1, 5, 1), (-1, 5, 2)], .95)):
        F[f"villages {nm} {m}"] = {k: x for k, x in v.estimate(terms, l).items() if k != "values"}
    F[f"share of rise by 5 countries {m}"] = (b.base[5] - b.base[1]) / (b.base[12] - b.base[1])
# land use
for m in C.MODELS:
    a = C.land(m).advantage.unstack(); F[f"F1 {m}"] = C.t_interval(a[3].dropna(), 1 - .05 / 3); F[f"F2 {m}"] = C.t_interval((a[3] - a[15]).dropna(), 1 - .05 / 3)
    a = C.land(m, 90, 2); q = a.advantage.unstack(); F[f"S1 {m}"] = C.t_interval(q[3], .975); F[f"S2 {m}"] = C.t_interval(q[3] - q[15], .975); F[f"land base 90 {m}"] = a.base.groupby("places").mean().round(4).to_dict(); F[f"land base 30 {m}"] = C.land(m, 30, 2).base.groupby("places").mean().round(4).to_dict()
# account
T = M.account_points(); F["account all"] = M.agreement(T); W = M.forecasts(T); F["forecasts all"] = M.agreement(W)
group = lambda t: t.data.where(~t.data.str.startswith("Land"), "Land use")
for n, q in T.groupby(group(T)): F[f"account {n}"] = {**M.agreement(q), "largest": q.measured_advantage.max()}
for n, q in T[T.data.str.startswith("Land")].groupby("data"): F[f"account {n}"] = M.agreement(q)
for n, q in W.groupby(group(W)): F[f"forecasts {n}"] = M.agreement(q)
for (n, m), q in T.groupby(["data", "model"]): F[f"account {n} {m}"] = dict(B=q.B.iloc[0], slope=(q.measured_advantage @ q.predicted_advantage) / (q.predicted_advantage ** 2).sum(), predicted=q.predicted_advantage.round(4).tolist(), measured=q.measured_advantage.round(4).tolist())
_, fits = C.collapse(); F["collapse"] = {str(k): float(v[1]) for k, v in fits.items()}
Z = S.simulation(); F["simulation"] = {str(k): [float(np.corrcoef(q.predicted, q.advantage)[0, 1]), float(((q.advantage - q.predicted).abs()).max())] for k, q in Z.groupby("strength")}
q = Z[Z.strength > 0]; F["simulation agreement"] = float(1 - ((q.advantage - q.predicted) ** 2).sum() / ((q.advantage - q.advantage.mean()) ** 2).sum())
# account on the registered narrow/wide experiment
A = C.read("iwildcam/design_places/members_places.csv").merge(C.read("iwildcam/design_places/images_places.csv")[["sample_id", "location"]], on="sample_id"); H = lambda x: float(((x.location.value_counts() / len(x)) ** 2).sum()); rows = []
for (dr, an), q in A[A.animal > 0].groupby(["draw", "animal"]):
    n, w = q[q.role == "few"], q[q.role == "many"]
    if len(n):
        for k in range(6):
            a, b = q[(q.role == "new") & (q.replicate == k)], q[(q.role == "same") & (q.replicate == k)]
            rows.append((an, H(n), H(w), H(pd.concat([n, b])) - H(pd.concat([n, a])), H(pd.concat([w, b])) - H(pd.concat([w, a]))))
Q = pd.DataFrame(rows, columns=["animal", "narrow", "wide", "dn", "dw"]).groupby("animal").mean()
for m in C.MODELS:
    q = C.places(m); B = (q["wide"] - q["narrow"]).mean() / (Q.narrow - Q.wide).mean(); F[f"account on H3 {m}"] = dict(B=B, predicted_narrow=B * Q.dn.mean(), measured_narrow=(q["narrow + new place"] - q["narrow + known places"]).mean(), predicted_wide=B * Q.dw.mean(), measured_wide=(q["wide + new place"] - q["wide + known places"]).mean())
# predictions fixed before the experiment
sys.path.insert(0, str(C.ROOT / "locked")); import villages_shares as W
for m, b in C.MODELS.items():
    t = C.locked_advantages(m); p, x = t.predicted.to_numpy(), t.measured.to_numpy(); even = t.archive.isin(["105+105", "70+70+70", "42x5"])
    F[f"locked advantages {m}"] = dict(R2=1 - ((x - p) ** 2).sum() / ((x - x.mean()) ** 2).sum(), slope=(x @ p) / (p @ p), correlation=np.corrcoef(x, p)[0, 1], rank_correlation=stats.spearmanr(x, p)[0], mean_ratio=x.mean() / p.mean(), mean_abs=abs(x - p).mean(), slope_even=(x[even] @ p[even]) / (p[even] @ p[even]), slope_uneven=(x[~even] @ p[~even]) / (p[~even] @ p[~even]), smallest=x.min(), largest=x.max(), R2_count=1 - ((x - t.if_only_number_counted) ** 2).sum() / ((x - x.mean()) ** 2).sum(), correlation_count=np.corrcoef(x, t.if_only_number_counted)[0, 1])
    q = C.locked_budget(m); F[f"locked budget {m}"] = dict(predicted=q.predicted.round(4).to_dict(), measured=q.measured.round(4).to_dict(), mean_abs=(q.measured - q.predicted).abs().mean(), correlation=np.corrcoef(q.measured, q.predicted)[0, 1])
    v, d = sorted(C.read("poverty/design_poverty/villages.csv").country.unique()), C.read("locked/villages/draws_budget.csv")
    G = W.Scores(np.load(C.ROOT / f"locked/results_villages/scores_budget_{b}.npz")["scores"], d, v, list(W.BUDGET))
    for k in (1, 2, 3, 8, 10): F[f"locked budget, 5 minus {k} countries, {m}"] = {a: z for a, z in G.estimate([(1, 5), (-1, k)], 95).items() if a != "values"}
    F[f"locked budget, first country {m}"] = dict(countries=int(d.archive.str.split().str[0].nunique()))
    s = C.read(f"locked/results_villages/sets_{b}.csv"); F[f"locked scores {m}"] = dict(R2=1 - ((s.measured - s.predicted) ** 2).sum() / ((s.measured - s.measured.mean()) ** 2).sum(), mean_abs=(s.measured - s.predicted).abs().mean())
    c = C.locked_cameras(m); F[f"locked cameras {m}"] = {**c.mean().round(4).to_dict(), "C1": C.t_interval(c.small - c.large, .975), "new - large": C.t_interval(c.new - c.large), "new - small": C.t_interval(c.new - c.small), "even - uneven": C.t_interval(c.equal - c.graded)}
    for r in ("V1", "V2", "V4", "V5", "archive of two"): F[f"locked {r} {m}"] = C.locked_test(m, r)
    F[f"locked C1 {m}"] = C.locked_test(m, "C1")
q = C.places("whole network"); adv, wide = q["narrow + new place"] - q["narrow + known places"], q["wide + new place"] - q["wide + known places"]
F["network"] = q.mean().round(4).to_dict(); F["W1"] = C.t_interval(adv, .975); F["W2"] = C.t_interval(adv - wide, .975); F["network wide"] = C.t_interval(wide); F["network wide30-narrow42known"] = C.t_interval(q["wide"] - q["narrow + known places"])
K = json.loads((C.ROOT / "locked/parameters.json").read_text("utf-8"))["network"]; B = (q["wide"] - q["narrow"]).mean() / (K["narrow"] - K["wide"]); F["network account"] = dict(B=B, predicted_narrow=B * K["narrow_drop"], predicted_wide=B * K["wide_drop"])
# analyses added after the results
for m in C.PLACES: F[f"one left out {m}"] = C.leave_one_out(m)
for m in C.MODELS:
    a, n, k = C.matched_curve(m); q = a.advantage.unstack(); F[f"curve, same tests {m}"] = dict(tests=n, test_locations=k, advantage=q.mean().round(4).to_dict(), animals_with_more_at_3_than_at_15=int((q[3] > q[15]).sum()))
    F[f"small against large {m}"] = C.small_against_large(m).round(5).to_dict("records"); F[f"gain from 42 of a new country {m}"] = C.locked_visits(m, "105+105", (42, -1), (0, None)); F[f"gain from 168 of a known country {m}"] = C.locked_visits(m, "105+105", (168, 0), (0, None))
# hospitals
F["hospital agreement"] = {}
for m in C.MODELS:
    T = C.hospital_curve(m); f = C.hospital_forecast(m); H = C.hospital_code(); F[f"hospital forecast {m}"] = f; F[f"hospital curve {m}"] = T.round(6).to_dict("index")
    for k in H.TESTS: F[f"hospital {k} {m}"] = {a: b for a, b in C.hospital_test(m, k).items() if a != "values"}
    u = C.hospital_means(m).unstack(); q = u["return"][1]; F[f"hospital recall {m}"] = dict(patients21_of_1=q.mean(), patients15_of_8=u["base"][8].mean(), archives_rise_in=int((u["base"][8] > u["base"][1]).sum()), cancers=len(u))
    F["hospital agreement"][m] = dict(advantages=H.agreement(pd.DataFrame(dict(predicted=T.forecast, measured=T["mean"]))), gains=H.agreement(pd.DataFrame(dict(predicted=[*T.forecast_new, *T.forecast_return], measured=[*T.gain_new, *T.gain_return]))))
Z = pd.concat([C.hospital_curve(m) for m in C.MODELS]); F["hospital agreement"]["both"] = dict(advantages=H.agreement(pd.DataFrame(dict(predicted=Z.forecast, measured=Z["mean"]))), gains=H.agreement(pd.DataFrame(dict(predicted=[*Z.forecast_new, *Z.forecast_return], measured=[*Z.gain_new, *Z.gain_return]))))
q = C.hospital_in_hand(); F["hospitals in hand"] = dict(both=H.agreement(q.rename(columns=dict(predicted_advantage="predicted", measured_advantage="measured"))), rows=q.round(6).to_dict("records"))
for m in C.MODELS: F[f"hospital one cancer left out {m}"] = C.hospital_leave_one_out(m)
n = C.read("paper/results/fmow_images_by_country.csv").images; F["effective number of countries, land use"] = dict(images=int(n.sum()), countries=len(n), effective=C.effective_number(n), half_from=int((n.sort_values(ascending=False).cumsum() / n.sum() < .5).sum() + 1))
t = C.animals_in_places(); F["animals counted in places"] = dict(animals=len(t), images=int(t.images.sum()), below_six=int((t.effective < 6).sum()), median=t.effective.median(), below_six_by_sequences=int((t.effective_by_sequences < 6).sum()), median_by_sequences=t.effective_by_sequences.median(), median_places=t.places.median(), buffalo=t.loc[47].to_dict())
json.dump(F, open(C.ROOT / "paper/results/facts.json", "w"), default=float, indent=1)
for k, v in F.items(): print(k, "|", json.dumps(v, default=lambda x: round(float(x), 5))[:420])
