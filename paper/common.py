"""Reads the released result files and returns the tables behind every figure. Run from the root of the repository."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"ResNet-50": "resnet50", "ViT-B/16": "vit"}
SIX = [24, 32, 36, 48, 49, 52]  # animals that the archive can show at every number of places
CURVE = {"ResNet-50": "iwildcam/results_curve/curve_rows.csv", "ViT-B/16": "iwildcam/results_overnight/curve_vit/curve_rows.csv"}
PLACES = {"ResNet-50": "iwildcam/results_places/places_rows.csv", "ViT-B/16": "iwildcam/results_overnight/places_vit/places_rows.csv",
          "whole network": "locked/results_network/places_rows.csv"}


def read(p):
    return pd.read_csv(ROOT / p)


def t_interval(x, level=0.95):
    """Mean, interval, t, degrees of freedom and two-sided P of a one-sample t test."""
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    s = x.std(ddof=1) / n ** 0.5
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(mean=m, low=m - q * s, high=m + q * s, t=m / s, df=n - 1, p=2 * stats.t.sf(abs(m / s), n - 1), n=n, positive=int((x > 0).sum()))


def two_way(e, col, level=0.95, n_boot=20000, seed=1):
    """Two-way (pigeonhole) bootstrap: sources and targets are resampled independently."""
    p = e.pivot(index="source", columns="target", values=col)
    W, V, r = p.notna().to_numpy(float), p.fillna(0).to_numpy(), np.random.default_rng(seed)
    a, b = (r.multinomial(k, [1 / k] * k, n_boot).astype(float) for k in p.shape)
    x = ((a @ V) * b).sum(1) / ((a @ W) * b).sum(1)
    lo, hi = np.percentile(x, [50 * (1 - level), 50 * (1 + level)])
    return dict(mean=e[col].mean(), low=lo, high=hi, p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 1 / n_boot), n=len(e))


# ------------------------------------------------------------------------------------------------ camera traps
def control():
    c = read("iwildcam/results_species/species_control_effects.csv")
    c = c[(c.metric == "animals") & c.shares_animal & c.in_primary].copy()
    c["new_minus_same"] = c.new_site - c.old_same
    return c[["source", "target", "new_site", "old_same", "old_random", "new_minus_same"]]


def untouched(main=True):
    o = read("iwildcam/results_ood/ood_effects.csv")
    o = o[(o.main_group == main) & o.shares_animal].copy()
    o["new_minus_same"] = o.new_site - o.old_same
    return o[["source", "target", "new_site", "old_same", "new_minus_same"]]


def by_animal(untouched_locations=True):
    """Gain in recall of each animal from images of a new location and from as many images of it from known ones, with the number of places at which
    the archive shows it. Pairs whose source supplies at least ten images of the animal (iwildcam/code/iwildcam_explore_places.py)."""
    d = ROOT / "iwildcam"
    pairs = json.loads((d / "design_pairs/design_pairs.json").read_text("utf-8"))
    archive = pd.read_csv(d / "design_pairs/universe_pairs.csv", low_memory=False).query("role == 'corpus_train'").groupby("y")
    added = pd.read_csv(d / "design_species/members_species.csv").query("arm == 'new_site'").groupby(["source", "y"]).size()
    if untouched_locations:
        z = np.load(d / "results_ood/predictions_ood.npz")
        common = {t["location"]: t["core_animals"] for t in json.loads((d / "design_ood/design_ood.json").read_text("utf-8"))["targets"]}
    else:
        z = np.load(d / "results_species/predictions_species.npz")
        common = {s["location"]: [y for y in s["covered_core_labels"] if y] for s in pairs["sites"]}
    at, rows = {str(m): i for i, m in enumerate(z["models"])}, []
    for target, animals in common.items():
        y, pred = z[f"y_{target}"], z[f"pred_{target}"]
        for a in animals:
            r = (pred[:, :, y == a] == a).mean((1, 2))
            rows += [(a, target, r[at["baseline"]], r[at[f"new_site_{s}"]] - r[at["baseline"]], r[at[f"old_same_{s}"]] - r[at["baseline"]])
                     for s in pairs["pool"] if s != target and added.get((s, a), 0) >= 10]
    g = pd.DataFrame(rows, columns=["animal", "target", "recall_of_archive", "gain_new_place", "gain_known_places"]).groupby("animal")
    h = g[["recall_of_archive", "gain_new_place", "gain_known_places"]].mean()
    h.insert(0, "places_in_archive", archive.location.nunique().reindex(h.index))
    h.insert(1, "images_in_archive", archive.size().reindex(h.index))
    h.insert(2, "pairs", g.size())
    h.insert(3, "targets", g.target.nunique())
    return h.sort_values(["places_in_archive", "images_in_archive"])


def places(model):
    """Recall of eight animals for six training sets; every draw, repetition and target location counts equally within an animal."""
    names = dict(few_base="narrow", few_same="narrow + known places", few_new="narrow + new place", many_base="wide", many_same="wide + known places", many_new="wide + new place")
    return read(PLACES[model]).groupby("animal")[list(names)].mean().rename(columns=names)


def archive_places(draw, animal):
    """Image sequences (bursts) of one animal by place in one pair of archives, and in the first of the visits that both receive."""
    d = "iwildcam/design_places/"
    t = read(d + "members_places.csv").merge(read(d + "images_places.csv")[["sample_id", "location", "sequence"]], on="sample_id")
    t = t[(t.draw == draw) & (t.animal == animal) & (t.replicate <= 0)].drop_duplicates(["role", "sequence"])
    return {k: g.groupby("location").size() for k, g in t.groupby("role") if k in ("few", "many", "new", "same")}


def curve(model):
    t = read(CURVE[model]).groupby(["animal", "places"])[["base", "new", "return"]].mean()
    return t.loc[SIX].assign(advantage=lambda x: x["new"] - x["return"])


# ------------------------------------------------------------------------------------------------ villages
LEVELS = [1, 2, 3, 5, 8, 12]


class Villages:
    """Correlations of all models of the village test, with the two intervals of the registered plan."""

    def __init__(self, model, metric="within"):
        d = ROOT / "poverty"
        self.draws, v = pd.read_csv(d / "design_poverty/draws.csv"), pd.read_csv(d / "design_poverty/villages.csv")
        self.countries = sorted(v.country.unique())
        self.size = v.country.value_counts()
        at = {c: i for i, c in enumerate(self.countries)}
        self.T = np.array([[at[c] for c in x.split()] for x in self.draws.targets])
        z = np.load(d / f"results_poverty/scores_{MODELS[model]}.npz")
        self.S = z["scores"].astype(float)[..., {"within": 4, "published": 0, "urban": 1, "rural": 2, "rmse": 3}[metric]]
        arch, new = [x.split() for x in self.draws.archive], self.draws.new.to_numpy()
        self.uses = {(i, li): np.array([c in a[:p] for a in arch]) | (new == c) for i, c in enumerate(self.countries) for li, p in enumerate(LEVELS)}

    def means(self, li, arm, mask=None, leave=None):
        """Mean correlation in each target country. arm: 0 archive alone, 1 with a new country, 2 with a return visit."""
        mask = np.ones(len(self.T), bool) if mask is None else mask
        num, den = np.zeros(23), np.zeros(23)
        np.add.at(num, self.T[mask], self.S[mask, li, arm])
        np.add.at(den, self.T[mask], 1.0)
        x = num / np.where(den > 0, den, np.nan)
        if leave is not None:
            x[leave] = np.nan
        return x

    def estimate(self, terms, level=0.95):
        """terms: (weight, index of the number of countries, arm). Interval over targets, and jackknife over countries in all roles."""
        val = sum(w * self.means(li, a) for w, li, a in terms)
        left = np.array([np.nanmean(sum(w * self.means(li, a, ~self.uses[c, li], c) for w, li, a in terms)) for c in range(23)])
        r, q, s = t_interval(val, level), stats.t.ppf(0.5 + level / 2, 22), np.sqrt(22 / 23 * ((left - left.mean()) ** 2).sum())
        r.update(jack_low=r["mean"] - q * s, jack_high=r["mean"] + q * s, jack_t=r["mean"] / s, jack_p=2 * stats.t.sf(abs(r["mean"] / s), 22), values=val)
        return r


# ------------------------------------------------------------------------------------------------ land use
def land(model, images=30, test=1):
    if test == 1:
        t = read(f"satellite/results_fmow/fmow_rows_{MODELS[model]}.csv")
    else:
        t = read(f"satellite/results_size/size_rows_{MODELS[model]}.csv")
        t = t[t["size"] == images // 2]
    g = t.groupby(["category", "places"])[["base", "new", "return"]].mean()
    return g.assign(advantage=g["new"] - g["return"])


def every_level(g):
    n = g.groupby("category").size()
    return g.loc[n[n == n.max()].index]


# ------------------------------------------------------------------------------------------------ the sampling account
def account(levels, base, archive, visit):
    """B from the scores of the archives alone, and the advantage of a new place that follows: 2 f (1 - f) B / p."""
    x, f = 1 / np.asarray(levels, float), visit / (archive + visit)
    B = -np.polyfit(x, base, 1)[0]
    return B, 2 * f * (1 - f) * B * x


def concentration(p, n, v, arm):
    """Sum of the squared shares of the places. n records spread over p places; arm 0 alone, 1 with v records of a new place, 2 with v of a known one."""
    b = np.array([n // p + (i < n % p) for i in range(p)], float)
    if arm == 0:
        return (b ** 2).sum() / n ** 2
    if arm == 1:
        return ((b ** 2).sum() + v ** 2) / (n + v) ** 2
    return np.mean([((b ** 2).sum() + 2 * b[i] * v + v ** 2) / (n + v) ** 2 for i in range(p)])


def collapse():
    """Scores of all 18 training sets of the curves against their concentration, with a least-squares fit on concentration and 1/N."""
    rows = []
    for model in MODELS:
        c, v = curve(model).groupby("places")[["base", "new", "return"]].mean(), Villages(model)
        for i, p in enumerate([1, 2, 3, 5, 8, 15]):
            for arm, y in ((0, c.base[p]), (1, c.base[p] + c["new"][p]), (2, c.base[p] + c["return"][p])):
                rows.append(("Camera traps", model, p, arm, concentration(p, 15, 6, arm), 15 if arm == 0 else 21, y))
        for i, p in enumerate(LEVELS):
            for arm in range(3):
                rows.append(("Village wealth", model, p, arm, concentration(p, 210, 84, arm), 210 if arm == 0 else 294, v.means(i, arm).mean()))
    t = pd.DataFrame(rows, columns=["data", "model", "places", "arm", "concentration", "units", "score"])
    fits = {}
    for k, g in t.groupby(["data", "model"]):
        X = np.c_[np.ones(len(g)), g.concentration, 1 / g.units]
        b = np.linalg.lstsq(X, g.score, rcond=None)[0]
        fits[k] = (b, 1 - ((g.score - X @ b) ** 2).sum() / ((g.score - g.score.mean()) ** 2).sum())
    return t, fits


# ------------------------------------------------------------------------------------------------ predictions fixed before the experiment (folder locked)
SHARES = {"105+105": (105, 105), "168+42": (168, 42), "70+70+70": (70, 70, 70), "126+63+21": (126, 63, 21), "168+21+21": (168, 21, 21), "42x5": (42,) * 5, "126+21x4": (126, 21, 21, 21, 21), "170+10x4": (170, 10, 10, 10, 10)}


def locked_advantages(model):
    """The 20 advantages of a new country over a return visit, predicted before and measured, with 95% jackknife intervals."""
    t = read(f"locked/results_villages/advantages_{MODELS[model]}.csv")
    a, n, w = zip(*[x.split("|") for x in t.training_set])
    return t.assign(archive=a, visit=[int(x) for x in n], country_has=[SHARES[k][int(j) - 1] for k, j in zip(a, w)]).assign(share=lambda x: x.country_has / 210)


def locked_budget(model):
    return read(f"locked/results_villages/budget_{MODELS[model]}.csv").set_index("countries")


def locked_test(model, row):
    """One registered row of a report in the folder locked: predicted, measured, the two intervals and the number of targets or animals above zero."""
    for line in "".join((ROOT / f"locked/results_{k}/report_{MODELS[model]}.md").read_text("utf-8") for k in ("villages", "cameras")).split("\n"):
        if line.startswith(f"| {row}"):
            c = [x.strip() for x in line.strip("|").split("|")]
            iv = [tuple(float(y) for y in x.strip("[]").split(",")) for x in c[3:5]]
            return dict(predicted=float(c[1]), mean=float(c[2]), low=iv[0][0], high=iv[0][1], low2=iv[1][0], high2=iv[1][1], above=c[5])
    raise KeyError(row)


def locked_cameras(model):
    """Recall of the archive with 9, 4 and 2 bursts and of the even one, and gains from a new place and from returns to the largest and the smallest one."""
    return read(f"locked/results_cameras/rows_{MODELS[model]}.csv").groupby("animal")[["graded", "equal", "new", "large", "small"]].mean()


def effective_number(counts):
    s = np.asarray(counts, float) / np.sum(counts)
    return 1 / (s ** 2).sum()


NOT_ANIMALS = {0: "empty", 82: "unknown bird", 172: "motorcycle"}  # classes of iWildCam with at least 100 training images that are no kind of animal


def animals_in_places(least=100):
    """Animals with at least `least` images in the training part of iWildCam: images, places that supplied them, and places that they are worth."""
    t = read("paper/results/camera_images_by_place.csv")
    t = t[(t.split == "training") & ~t["class"].isin(NOT_ANIMALS)]
    g = t.groupby("class").images.agg(images="sum", places="count", effective=effective_number)
    return g.assign(effective_by_sequences=t.groupby("class").sequences.agg(effective_number))[g.images >= least]
