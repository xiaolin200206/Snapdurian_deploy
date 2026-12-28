"""Simulated data for the sampling account (fig. S6).

A world has 23 countries. The image features of a village depend on its wealth through a link that all countries share and,
with strength a, through a link of the country's own. With a = 0 nothing about the link depends on the country.
The design, the ridge regression and the scoring are those of the registered village test (poverty/code/poverty_places.py).

  python paper/simulate_places.py --root .        writes paper/results/simulation.csv
"""
import argparse, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd

STRENGTHS, N_DRAWS, SHARED, NOISE = (0.0, 0.5, 1.0, 1.5), 600, 128, 384


def world(country, a, seed=1):
    rng = np.random.default_rng([seed, int(a * 100)])
    n, c = len(country), pd.factorize(country)[0]
    wealth = rng.normal(size=n)
    link, own = rng.normal(size=SHARED), rng.normal(size=(23, SHARED))
    X = 0.12 * wealth[:, None] * (link + a * own[c]) + rng.normal(size=(n, SHARED))
    return np.concatenate([X, rng.normal(size=(n, NOISE))], 1).astype(np.float32), wealth


def one(args):
    a, draw = args
    X, y = WORLDS[a]
    P.DATA = X, y, URBAN, ROWS, COUNTRY
    return a, draw["draw"], P.one_draw(draw)[..., 4]  # correlation of the models of differences within countries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    root = Path(a.root)
    sys.path.insert(0, str(root / "poverty" / "code"))
    import poverty_places as P

    design = root / "poverty" / "design_poverty"
    villages, draws = pd.read_csv(design / "villages.csv"), pd.read_csv(design / "draws.csv").head(N_DRAWS)
    COUNTRY = villages.country.to_numpy()
    ROWS = {c: np.flatnonzero(COUNTRY == c) for c in np.unique(COUNTRY)}
    URBAN = np.arange(len(COUNTRY)) % 2 == 0  # not used
    WORLDS = {s: world(COUNTRY, s) for s in STRENGTHS}
    rows = []
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for s, d, r in pool.imap_unordered(one, [(s, x) for x in draws.to_dict("records") for s in STRENGTHS], chunksize=4):
            for i, p in enumerate(P.LEVELS):
                rows.append((s, d, p, *r[i].mean(1)))
    out = root / "paper" / "results"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows, columns=["strength", "draw", "countries", "base", "new", "return"]).sort_values(["strength", "draw", "countries"])
    t.to_csv(out / "simulation.csv", index=False, float_format="%.5f")
    g = t.groupby(["strength", "countries"])[["base", "new", "return"]].mean()
    print(g.assign(advantage=g["new"] - g["return"]).round(4).to_string())
