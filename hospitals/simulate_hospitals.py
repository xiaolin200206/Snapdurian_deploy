"""Trials of the whole procedure with invented features and the real lists, before anything real was computed:   python simulate_hospitals.py   ->  simulation.csv

Every image gets 64 invented features: a signature of its cancer, plus STRENGTH times (a deviation of this cancer at its hospital + a deviation of the hospital),
plus a deviation of the patient, plus noise. The archives, the forecast, the visits and the tests are those of hospitals.py. To run on a processor, the heads are
trained with one seed and 12 epochs.
"""
import argparse
import contextlib
import inspect
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import hospitals as H

DIM, EPOCHS = 64, 12
for f in (H.R.train_linear_head, H.R.predict_linear):  # the same recipe without a graphics card
    exec(inspect.getsource(f).replace('"cuda"', '"cpu"'), H.R.__dict__)


def world(strength: float, seed: int) -> dict:
    torch.set_num_threads(1)
    design, M, I = LISTS
    H.load = lambda: (dict(design, seeds=[0]), M, I)
    r, root = np.random.default_rng(seed), Path(tempfile.mkdtemp())
    n = len(design["hospitals"])
    cancer, here, place = r.normal(size=(31, DIM)), r.normal(size=(31, n, DIM)), r.normal(size=(n, DIM))
    code = pd.factorize(I.patient)[0]
    patient = r.normal(size=(code.max() + 1, DIM))
    X = 0.5 * cancer[I.y] + strength * (0.8 * here[I.y, I.hospital] + 0.6 * place[I.hospital]) + 0.6 * patient[code] + 1.2 * r.normal(size=(len(I), DIM))
    (root / "features_hospitals").mkdir()
    a = argparse.Namespace(root=root, backbone="resnet50", epochs=EPOCHS)
    torch.save(dict(features=torch.tensor(X, dtype=torch.float16), backbone="resnet50", design_sha256=H.R.sha256_file(H.DESIGN / "design.json")), root / "features_hospitals" / "resnet50.pt")
    with contextlib.redirect_stdout(io.StringIO()):
        H.train(a, visits=False)
        f = H.forecast(H.scores(root, "resnet50", False))
        H.train(a, visits=True)
    T = H.scores(root, "resnet50", True)
    shutil.rmtree(root)
    out = dict(strength=strength, seed=seed, recall_1=f["recall_of_archives"]["1"], recall_8=f["recall_of_archives"]["8"], B=f["B"], W=f["W"], r2_of_line=f["r2_of_line"])
    for k in H.TESTS:
        v = H.estimate(T, H.TESTS[k][1], 100 - 5 / 3)
        out.update({f"{k}_forecast": f[k], f"{k}_measured": v["mean"], f"{k}_low": min(v["low"], v["site_low"]), f"{k}_high": max(v["high"], v["site_high"]), f"{k}_verdict": H.verdict(k, v, f[k])})
    m = T.groupby(["cancer", "hospitals"])[["base", "new", "return"]].mean().groupby("hospitals").mean()
    q = pd.DataFrame(dict(predicted=[f["advantage"][str(n)] for n in H.LEVELS], measured=m["new"] - m["return"]))
    g = pd.DataFrame(dict(predicted=[f[k][str(n)] for k in ("gain_new", "gain_return") for n in H.LEVELS], measured=[*(m["new"] - m.base), *(m["return"] - m.base)]))
    return dict(out, R2_advantages=H.agreement(q)[0], slope_advantages=H.agreement(q)[1], R2_gains=H.agreement(g)[0], slope_gains=H.agreement(g)[1])


LISTS = H.load()
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    jobs = [(s, k) for s in (0.0, 0.25, 0.5) for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2)]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        t = pd.DataFrame(pool.map(world, *zip(*jobs)))
    t.to_csv(H.HERE / "simulation.csv", index=False, float_format="%.5f", lineterminator="\n")
    print(t.T.to_string())
