"""Trials with invented villages before the tests of PLAN.md, part 1.   python locked/simulate_shares.py --root .   writes locked/simulation_shares.csv

The invented worlds are those of paper/simulate_places.py. B, a and W come from the archives and training sets of the first village test in the same world,
as they do for the real villages, and are not fitted again."""
import argparse, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "paper")]
import common as C
import simulate_places as P
import villages_shares as W


def one(args):
    kind, a, draw = args
    X, y = WORLDS[a]
    W.DATA = X, y, ROWS, COUNTRY
    return kind, a, (W.one_draw if kind == "shares" else W.one_budget)(draw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=2)
    o = ap.parse_args()
    root = Path(o.root)
    villages, draws, budget = pd.read_csv(root / "poverty/design_poverty/villages.csv"), pd.read_csv(HERE / "villages/draws.csv").head(600), pd.read_csv(HERE / "villages/draws_budget.csv").head(300)
    COUNTRY = villages.country.to_numpy()
    ROWS = {c: np.flatnonzero(COUNTRY == c) for c in np.unique(COUNTRY)}
    WORLDS = {s: P.world(COUNTRY, s) for s in (0.0, 1.0, 1.5)}
    jobs = [(k, s, x) for s in WORLDS for k, t in (("shares", draws), ("budget", budget)) for x in t.to_dict("records")]
    got = {(k, s): [] for k, s, _ in jobs}
    with multiprocessing.get_context("fork").Pool(o.workers) as pool:
        for k, s, r in pool.imap(one, jobs, chunksize=4):
            got[k, s].append(r)
    first = pd.read_csv(root / "paper/results/simulation.csv").groupby(["strength", "countries"])[["base", "new", "return"]].mean()
    rows = []
    for s in WORLDS:
        x, Z = first.loc[s], W.Scores(np.stack(got["shares", s]), draws, sorted(ROWS))
        G = W.Scores(np.stack(got["budget", s]), budget, sorted(ROWS), list(W.BUDGET))
        B = -np.polyfit(1 / x.index.to_numpy(float), x.base.to_numpy(), 1)[0]
        sets = [(C.concentration(p, 210, 84, arm), 210 if arm == 0 else 294, x[c][p]) for p in x.index for arm, c in ((0, "base"), (1, "new"), (2, "return"))]
        c, n, r = map(np.array, zip(*sets))
        line = np.linalg.lstsq(np.c_[np.ones(len(c)), c, 1 / n], r, rcond=None)[0]
        f = lambda n: 2 * n * W.N_ARCHIVE / (n + W.N_ARCHIVE) ** 2
        for a, n, w in W.ADVANTAGES:
            v = Z.estimate(W.advantage((a, n, w)), 95)
            rows.append(dict(strength=s, quantity="advantage", training_set=f"{a}, {n} added, return to {W.ARCHIVES[a][w]}", predicted=f(n) * B * W.ARCHIVES[a][w] / W.N_ARCHIVE, if_only_number_counted=f(n) * B / len(W.ARCHIVES[a]), measured=v["mean"], low=v["jack_low"], high=v["jack_high"]))
        money = {k: line[0] + line[1] / k + line[2] / (k * n) for k, n in W.BUDGET.items()}
        for k, n in W.BUDGET.items():
            v = G.estimate([(1, k)], 95)
            rows.append(dict(strength=s, quantity="same money", training_set=f"{k} x {n}", predicted=money[k], measured=v["mean"], low=v["jack_low"], high=v["jack_high"]))
        t = pd.DataFrame([q for q in rows if q["strength"] == s and q["quantity"] == "advantage"])
        print(f"strength {s}: B = {B:.4f}, line {np.round(line, 4)}; advantages R2 {W.agreement(t.measured, t.predicted)[0]:.3f}, slope {W.agreement(t.measured, t.predicted)[1]:.2f}; if only the number counted R2 {W.agreement(t.measured, t.if_only_number_counted)[0]:.3f}")
        V2 = B * (W.concentration(("170+10x4", 0, None)) - 1 / 3)
        for name, pred, v in (("V1", f(84) * B / 2, Z.estimate(W.V1)), ("V2", V2, Z.estimate(W.V2)), ("two against five", B * (W.concentration(("170+10x4", 0, None)) - .5), Z.estimate(W.V2_TWO)), ("V4", money[5] - money[1], G.estimate(W.V4)), ("V5", money[5] - money[10], G.estimate(W.V5))):
            print(f"   {name}: predicted {pred:.4f}, measured {v['mean']:.4f} [{v['jack_low']:.4f}, {v['jack_high']:.4f}] [{v['low']:.4f}, {v['high']:.4f}]")
        print("   same money, predicted " + " ".join(f"{k}x{n}:{money[k]:.3f}" for k, n in W.BUDGET.items()) + "\n   same money, measured  " + " ".join(f"{k}x{n}:{G.contrast([(1, k)]).mean():.3f}" for k, n in W.BUDGET.items()))
    pd.DataFrame(rows).to_csv(HERE / "simulation_shares.csv", index=False, float_format="%.5f")
