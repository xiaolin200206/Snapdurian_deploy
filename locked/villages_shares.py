"""Village wealth from archives of unequal shares (PLAN.md, part 1). Every predicted value stands in predictions.csv, which was committed before the run.

  python villages_shares.py prepare --root ROOT                               names of countries only, no wealth, no images
  python villages_shares.py train|analyze --root ROOT --backbone resnet50|vit

It needs poverty/code/poverty_places.py and the features of the first village test (ROOT/features_poverty/poverty.npz).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "poverty" / "code"), str(HERE)]
import poverty_places as V

TAG, N_ARCHIVE, N_DRAWS, N_COUNTRIES = "locked-villages-v1", 210, 6000, 5
ARCHIVES = {"105+105": (105, 105), "168+42": (168, 42), "70+70+70": (70, 70, 70), "126+63+21": (126, 63, 21), "168+21+21": (168, 21, 21),
            "42x5": (42,) * 5, "126+21x4": (126, 21, 21, 21, 21), "170+10x4": (170, 10, 10, 10, 10)}
WHERE = {"105+105": (0,), "168+42": (0, 1), "70+70+70": (0,), "126+63+21": (0, 1, 2), "168+21+21": (0, 2), "42x5": (0,), "126+21x4": (0, 4), "170+10x4": (0, 4)}  # countries of the return visits
SIZES = {84: WHERE, 42: {"105+105": (0,), "126+63+21": (0, 2)}, 168: {"105+105": (0,), "126+63+21": (0, 2)}}
# a training set = (archive, villages added, where from): None nothing, -1 a new country, j the j-th country of the archive
SETS = [(a, 0, None) for a in ARCHIVES] + [(a, n, w) for n, by in SIZES.items() for a, js in by.items() for w in (-1, *js)]
ADVANTAGES = [(a, n, w) for a, n, w in SETS if w is not None and w >= 0]
at = {s: i for i, s in enumerate(SETS)}

# The same money, spent in six ways. Published costs: technical assistance for one national survey, and one household interview in Africa (Kilic and others,
# World Bank Policy Research Working Paper 7951, 2017, tables 1 to 3), with 25 households in a village.
COUNTRY_COST, VILLAGE_COST, FIRST = 540_000, 25 * 323, 700
MONEY = COUNTRY_COST + FIRST * VILLAGE_COST
BUDGET = {k: int((MONEY / k - COUNTRY_COST) // VILLAGE_COST) for k in (1, 2, 3, 5, 8, 10)}  # countries: villages in each
N_BUDGET_DRAWS = 3000
LEVEL = 98.75  # four tests with intervals: V1, V2, V4 and V5


def paths(root: Path) -> dict[str, Path]:
    d = HERE / "villages"
    return {"dir": d, "draws": d / "draws.csv", "design": d / "design.json", "budget": d / "draws_budget.csv", "results": root / "results_locked_villages"}


def concentration(s) -> float:
    """Sum of the squared shares of the countries in a training set."""
    a, n, w = s
    x = list(ARCHIVES[a]) + ([n] if w == -1 else [])
    if w is not None and w >= 0:
        x[w] += n
    return float(sum(v * v for v in x) / sum(x) ** 2)


def size(s) -> int:
    return N_ARCHIVE + s[1]


def command_prepare(args) -> None:
    D = paths(Path(args.root))
    if D["design"].exists():
        print(f"Frozen design exists ({V.sha256(D['design'])}); keeping it.")
        return
    villages = pd.read_csv(V.paths(HERE.parent / "poverty")["villages"])
    countries, count = sorted(villages.country.unique()), villages.country.value_counts()
    need = max(ARCHIVES[a][w] + n for a, n, w in ADVANTAGES)
    assert len(countries) == 23 and count.min() >= need, (count.min(), need)
    rows = []
    for d in range(N_DRAWS):
        order = [countries[i] for i in np.random.default_rng([20261226, d]).permutation(len(countries))]
        rows.append(dict(draw=d, archive=" ".join(order[:N_COUNTRIES]), new=order[N_COUNTRIES], targets=" ".join(order[N_COUNTRIES + 1:])))
    D["dir"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(D["draws"], index=False, lineterminator="\n")
    rows, most = [], max(BUDGET)
    for d in range(N_BUDGET_DRAWS):  # the first countries must have enough villages for the archives of one and of two countries
        rng = np.random.default_rng([20261227, d])
        left = list(countries)
        order = []
        for k in (1, 2):
            order.append(str(rng.choice([c for c in left if count[c] >= BUDGET[k]])))
            left.remove(order[-1])
        order += [left[i] for i in rng.permutation(len(left))]
        rows.append(dict(draw=d, archive=" ".join(order[:most]), new="-", targets=" ".join(order[most:])))
    pd.DataFrame(rows).to_csv(D["budget"], index=False, lineterminator="\n")
    D["design"].write_text(json.dumps(dict(version=TAG, archives=ARCHIVES, training_sets=[list(s) for s in SETS], n_draws=N_DRAWS, alphas=V.ALPHAS.tolist(), draws_sha256=V.sha256(D["draws"]), budget_sha256=V.sha256(D["budget"]),
        budget={str(k): n for k, n in BUDGET.items()}, costs=dict(country=COUNTRY_COST, village=VILLAGE_COST, money=MONEY),
        first_design_sha256=V.sha256(V.paths(HERE.parent / "poverty")["design"])), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (D["dir"] / "DESIGN_SHA256.txt").write_text(f"{V.sha256(D['design'])}  design.json\n", encoding="utf-8")
    print(f"{N_DRAWS} draws, {len(SETS)} training sets each, {len(ADVANTAGES)} advantages\nDesign SHA-256: {V.sha256(D['design'])}")


def load(root: Path):
    D = paths(root)
    design = json.loads(D["design"].read_text("utf-8"))
    if design["draws_sha256"] != V.sha256(D["draws"]) or design["budget_sha256"] != V.sha256(D["budget"]) or [tuple(s) for s in design["training_sets"]] != SETS:
        raise RuntimeError("The draws or the training sets were changed after the design was frozen")
    return design, pd.read_csv(D["draws"]), pd.read_csv(D["budget"])


def fit(train: np.ndarray) -> np.ndarray:
    """Weights of the model of differences within countries, as in the first test."""
    X, y, _, country = DATA
    Xr, yr, own = X[train].astype(np.float64), y[train].copy(), np.zeros(len(train))
    for c in np.unique(country[train]):
        m = country[train] == c
        Xr[m] -= Xr[m].mean(0)
        yr[m] -= yr[m].mean()
        own[m] = 1 / m.sum()
    return V.ridge(Xr, yr, own)[0].astype(np.float32)


def score(W: np.ndarray, targets: list[str]) -> np.ndarray:
    """Correlation of each model (rows) in each target country (columns)."""
    X, y, rows_of, _ = DATA
    out = np.zeros((W.shape[1], len(targets)), np.float32)
    for k, c in enumerate(targets):
        p, t = X[rows_of[c]] @ W, y[rows_of[c]]
        p, t = p - p.mean(0), t - t.mean()
        out[:, k] = (t @ p) / np.sqrt((p ** 2).sum(0) * (t ** 2).sum() + 1e-30)
    return np.round(out, 5)


def one_draw(draw) -> np.ndarray:
    rows_of = DATA[2]
    names, archive = sorted(rows_of), draw["archive"].split()
    order = {c: np.random.default_rng([8, int(draw["draw"]), names.index(c)]).permutation(rows_of[c]) for c in (*archive, draw["new"])}
    W = []
    for a, n, w in SETS:
        part = [order[c][:s] for c, s in zip(archive, ARCHIVES[a])]
        if w == -1:
            part.append(order[draw["new"]][:n])
        elif w is not None:  # further villages of that country, none of which is in the archive
            part.append(order[archive[w]][ARCHIVES[a][w]:ARCHIVES[a][w] + n])
        train = np.concatenate(part)
        assert len(set(train)) == len(train) == size((a, n, w))
        W.append(fit(train))
    return score(np.stack(W, 1), draw["targets"].split())


def one_budget(draw) -> np.ndarray:
    rows_of = DATA[2]
    names, archive = sorted(rows_of), draw["archive"].split()
    order = {c: np.random.default_rng([9, int(draw["draw"]), names.index(c)]).permutation(rows_of[c]) for c in archive}
    W = []
    for k, n in BUDGET.items():
        train = np.concatenate([order[c][:n] for c in archive[:k]])
        assert len(set(train)) == len(train) == k * n
        W.append(fit(train))
    return score(np.stack(W, 1), draw["targets"].split())


def command_train(args) -> None:
    global DATA
    root, F = Path(args.root), V.paths(Path(args.root))["features"] / "poverty.npz"
    D = paths(root)
    design, draws, budget = load(root)
    f = np.load(F)
    if str(f["design_sha256"]) != design["first_design_sha256"]:
        raise RuntimeError("The feature file does not belong to the first village test")
    country = f["country"]
    DATA = f[args.backbone].astype(np.float32), f["wealth"], {c: np.flatnonzero(country == c) for c in np.unique(country)}, country
    D["results"].mkdir(parents=True, exist_ok=True)
    for kind, table, work in (("budget", budget, one_budget), ("shares", draws, one_draw)):
        out = D["results"] / f"scores_{kind}_{args.backbone}.npz"
        if out.exists():
            print(f"{kind}, {args.backbone}: this test has already been run. It is run once.")
            continue
        workers, start, scores = min(args.workers, os.cpu_count() or 1), time.time(), []
        print(f"{kind}, {args.backbone}: {len(table)} draws on {workers} processors.", flush=True)
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for i, x in enumerate(pool.imap(work, table.to_dict("records"), chunksize=4)):
                scores.append(x)
                if i % 500 == 499:
                    print(f"draw {i + 1}/{len(table)}  about {(time.time() - start) / (i + 1) * (len(table) - i - 1) / 60:.0f} min left", flush=True)
        np.savez_compressed(out, scores=np.stack(scores), draws=table["draw"].to_numpy())


class Scores:
    """Means over draws, with the two intervals of the plan: Student's t over target countries, and a jackknife over countries in all roles."""

    def __init__(self, S, draws, countries, keys=None):
        self.S, self.countries = S.astype(float), list(countries)
        self.at, self.places = (at, {s: len(ARCHIVES[s[0]]) for s in SETS}) if keys is None else ({k: i for i, k in enumerate(keys)}, {k: k for k in keys})
        where = {c: i for i, c in enumerate(self.countries)}
        self.T = np.array([[where[c] for c in x.split()] for x in draws.targets])
        archive = [x.split() for x in draws.archive]
        self.member = {n: np.array([[c in a[:n] or c == w for c in self.countries] for a, w in zip(archive, draws.new)]) for n in set(self.places.values())}

    def by_target(self, i, mask):
        num, den = np.zeros(len(self.countries)), np.zeros(len(self.countries))
        np.add.at(num, self.T[mask], self.S[mask, i])
        np.add.at(den, self.T[mask], 1.0)
        return num / np.where(den > 0, den, np.nan)

    def contrast(self, terms, mask=None):
        mask = np.ones(len(self.T), bool) if mask is None else mask
        return sum(w * self.by_target(self.at[s], mask) for w, s in terms)

    def left_out(self, terms):
        n = max(self.places[s] for _, s in terms)
        out = []
        for c in range(len(self.countries)):
            x = self.contrast(terms, ~self.member[n][:, c])
            x[c] = np.nan
            out.append(np.nanmean(x))
        return np.array(out)

    def estimate(self, terms, level):
        from scipy.stats import t as student
        x, left, N = self.contrast(terms), self.left_out(terms), len(self.countries)
        q, m = student.ppf(0.5 + level / 200, N - 1), x.mean()
        a, b = q * x.std(ddof=1) / N ** 0.5, q * np.sqrt((N - 1) / N * ((left - left.mean()) ** 2).sum())
        return dict(mean=m, low=m - a, high=m + a, jack_low=m - b, jack_high=m + b, positive=int((x > 0).sum()), n=N)


def advantage(s):
    a, n, _ = s
    return [(1, (a, n, -1)), (-1, s)]


V1 = [(1, ("126+63+21", 84, 2)), (-1, ("126+63+21", 84, 0))]  # return to the country with the smallest share, minus return to the one with the largest
V2 = [(1, ("70+70+70", 0, None)), (-1, ("170+10x4", 0, None))]  # three countries in equal shares, minus five of which one holds 81%
V2_TWO = [(1, ("105+105", 0, None)), (-1, ("170+10x4", 0, None))]  # the same with two countries; reported without a test
V4, V5 = [(1, 5), (-1, 1)], [(1, 5), (-1, 10)]  # the same money: five countries minus one, and five minus ten


def agreement(measured, predicted) -> tuple[float, float]:
    m, p = np.asarray(measured), np.asarray(predicted)
    return 1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum(), float(m @ p / (p @ p))


def command_analyze(args) -> None:
    root = Path(args.root)
    D = paths(root)
    _, draws, budget = load(root)
    z = np.load(D["results"] / f"scores_shares_{args.backbone}.npz")
    countries = sorted(pd.read_csv(V.paths(HERE.parent / "poverty")["villages"]).country.unique())
    Z = Scores(z["scores"], draws, countries)
    G = Scores(np.load(D["results"] / f"scores_budget_{args.backbone}.npz")["scores"], budget, countries, list(BUDGET))
    L = pd.read_csv(HERE / "predictions.csv").query("data == 'villages' and model == @args.backbone").set_index(["kind", "training_set"]).predicted
    name = lambda s: f"{s[0]}|{s[1]}|{'' if s[2] is None else 'new' if s[2] < 0 else s[2] + 1}"
    line = lambda k, v, p: f"| {k} | {p:+.4f} | {v['mean']:+.4f} | [{v['low']:+.4f}, {v['high']:+.4f}] | [{v['jack_low']:+.4f}, {v['jack_high']:+.4f}] | {v['positive']} of {v['n']} |"
    head = ["| Quantity | Predicted before | Measured | Interval over target countries | Interval over countries in all roles | Targets above zero |", "|---|---|---|---|---|---|"]
    verdict = lambda v: "CONFIRMED" if min(v["low"], v["jack_low"]) > 0 else "REFUTED" if max(v["high"], v["jack_high"]) < 0 else "NOT CONFIRMED"
    one, two, four, five = Z.estimate(V1, LEVEL), Z.estimate(V2, LEVEL), G.estimate(V4, LEVEL), G.estimate(V5, LEVEL)
    A = [Z.estimate(advantage(s), 95) for s in ADVANTAGES]
    pred, meas = np.array([L["advantage", name(s)] for s in ADVANTAGES]), np.array([a["mean"] for a in A])
    count = np.array([L["advantage if only the number of countries counted", name(s)] for s in ADVANTAGES])
    r2, slope = agreement(meas, pred)
    left = np.stack([Z.left_out(advantage(s)) for s in ADVANTAGES])  # advantage x country left out
    slopes = left.T @ pred / (pred @ pred)
    from scipy.stats import t as student
    half = student.ppf(0.975, 22) * np.sqrt(22 / 23 * ((slopes - slopes.mean()) ** 2).sum())
    holds = r2 >= 0.5 and 2 / 3 <= slope <= 1.5
    out = [f"# Villages, unequal shares, {args.backbone}", "", f"Design SHA-256: {V.sha256(D['design'])}. Predictions SHA-256: {V.sha256(HERE / 'predictions.csv')}. {len(draws)} draws, 23 countries.", "",
           f"## Registered tests ({LEVEL}% intervals, because there are four; both must lie above zero)", "", *head,
           line("V1: archive 126+63+21, 84 more villages from the country with 21 minus from the country with 126", one, L["test", "V1"]), line("V2: archive of three countries 70+70+70 minus archive of five 170+10+10+10+10", two, L["test", "V2"]),
           line(f"V4: the same money, 5 countries with {BUDGET[5]} villages minus 1 country with {BUDGET[1]}", four, L["test", "V4"]), line(f"V5: the same money, 5 countries with {BUDGET[5]} villages minus 10 countries with {BUDGET[10]}", five, L["test", "V5"]), "",
           f"**V1 {verdict(one)}**", "", f"**V2 {verdict(two)}**", "", f"**V4 {verdict(four)}**", "", f"**V5 {verdict(five)}**", "",
           f"V3: the {len(pred)} predicted advantages explain {100 * r2:.0f}% of the variance of the measured ones (R2 = {r2:.3f}, at least 0.5 required); slope {slope:.2f} [{slope - half:.2f}, {slope + half:.2f}] (0.67 to 1.5 required).", "",
           f"**V3 {'CONFIRMED' if holds else 'NOT CONFIRMED'}**", "",
           f"If only the number of countries counted: R2 = {agreement(meas, count)[0]:.3f}.", "",
           "Without a test (95% intervals):", "", *head, line("archive of two countries 105+105 minus archive of five 170+10+10+10+10", Z.estimate(V2_TWO, 95), L["archives", "105+105 - 170+10x4"]), "",
           "## Every advantage of the new country (95% intervals)", "", *head]
    out += [line(f"{a}, {n} villages, new minus return to the country with {ARCHIVES[a][w]}", v, p) for (a, n, w), v, p in zip(ADVANTAGES, A, pred)]
    out += ["", f"## The same money, US${MONEY / 1e6:.2f} million (95% intervals)", "", "| Countries | Villages in each | Predicted before | Measured | Interval over countries in all roles |", "|---|---|---|---|---|"]
    rows = []
    for k, n in BUDGET.items():
        v = G.estimate([(1, k)], 95)
        rows.append(dict(countries=k, villages_each=n, predicted=L["budget", f"{k}x{n}"], measured=v["mean"], low_95=v["jack_low"], high_95=v["jack_high"]))
        out.append(f"| {k} | {n} | {L['budget', f'{k}x{n}']:.4f} | {v['mean']:.4f} | [{v['jack_low']:.4f}, {v['jack_high']:.4f}] |")
    pd.DataFrame(rows).to_csv(D["results"] / f"budget_{args.backbone}.csv", index=False)
    score = np.array([Z.contrast([(1, s)]).mean() for s in SETS])
    p = np.array([L["score", name(s)] for s in SETS])
    out += ["", "## Every training set", "", f"Scores predicted before by the line fitted to the first test: R2 = {agreement(score, p)[0]:.3f}, mean absolute error {np.abs(score - p).mean():.4f}.", "",
            "| Archive | Added | Concentration | Villages | Predicted before | Measured |", "|---|---|---|---|---|---|"]
    out += [f"| {s[0]} | {'' if s[2] is None else f'{s[1]} new' if s[2] < 0 else f'{s[1]} to the country with {ARCHIVES[s[0]][s[2]]}'} | {concentration(s):.3f} | {size(s)} | {a:.4f} | {b:.4f} |" for s, a, b in zip(SETS, p, score)]
    (D["results"] / f"report_{args.backbone}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.DataFrame(dict(training_set=[name(s) for s in SETS], concentration=[concentration(s) for s in SETS], villages=[size(s) for s in SETS], predicted=p, measured=score)).to_csv(D["results"] / f"sets_{args.backbone}.csv", index=False)
    pd.DataFrame(dict(training_set=[name(s) for s in ADVANTAGES], predicted=pred, if_only_number_counted=count, measured=meas, low_95=[a["jack_low"] for a in A], high_95=[a["jack_high"] for a in A])).to_csv(D["results"] / f"advantages_{args.backbone}.csv", index=False)
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "train", "analyze"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--backbone", choices=["resnet50", "vit"], default="resnet50")
    a = ap.parse_args()
    {"prepare": command_prepare, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
