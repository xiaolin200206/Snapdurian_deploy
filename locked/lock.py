"""Writes every prediction before the runs (PLAN.md):  python locked/lock.py   ->  locked/parameters.json, locked/predictions.csv

B, a and W come only from results that were published in this repository before this folder was made. Nothing is fitted afterwards.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "paper"), str(HERE)]
import common as C
import main_figures as M
import villages_shares as W

KEY = {"ResNet-50": "resnet50", "ViT-B/16": "vit"}
points, (_, fits) = M.account_points(), C.collapse()
B = {(d, KEY[m]): float(v) for (d, m), v in points.groupby(["data", "model"]).B.first().items()}  # slope of the archives' scores on 1/places, first tests
visit = lambda n, archive: 2 * (n / (n + archive)) * (archive / (n + archive))  # 2 f (1 - f)

# concentrations of the narrow and wide archives of the camera test, from the lists of images: used for the networks trained in full
A = C.read("iwildcam/design_places/members_places.csv").merge(C.read("iwildcam/design_places/images_places.csv")[["sample_id", "location"]], on="sample_id")
H = lambda x: float(((x.location.value_counts() / len(x)) ** 2).sum())
rows = []
for (_, animal), q in A[A.animal > 0].groupby(["draw", "animal"]):
    n, w = q[q.role == "few"], q[q.role == "many"]
    for k in range(6):
        a, b = q[(q.role == "new") & (q.replicate == k)], q[(q.role == "same") & (q.replicate == k)]
        rows.append((animal, H(n), H(w), H(pd.concat([n, b])) - H(pd.concat([n, a])), H(pd.concat([w, b])) - H(pd.concat([w, a]))))
Q = pd.DataFrame(rows, columns=["animal", "narrow", "wide", "narrow_drop", "wide_drop"]).groupby("animal").mean().mean()

par = dict(villages={}, cameras={}, network={k: round(float(v), 6) for k, v in Q.items()})
out = []
add = lambda *x: out.append(dict(zip(("data", "model", "kind", "training_set", "predicted"), x)))
name = lambda s: f"{s[0]}|{s[1]}|{'' if s[2] is None else 'new' if s[2] < 0 else s[2] + 1}"
for m, b in KEY.items():
    beta, (line, _) = B["Village wealth", b], fits["Village wealth", m]
    par["villages"][b] = dict(B=round(beta, 6), line=dict(a=round(float(line[0]), 6), B=round(float(-line[1]), 6), W=round(float(-line[2]), 6)))
    for s in W.ADVANTAGES:
        a, n, w = s
        add("villages", b, "advantage", name(s), visit(n, W.N_ARCHIVE) * beta * W.ARCHIVES[a][w] / W.N_ARCHIVE)
        add("villages", b, "advantage if only the number of countries counted", name(s), visit(n, W.N_ARCHIVE) * beta / len(W.ARCHIVES[a]))
    for s in W.SETS:
        add("villages", b, "score", name(s), line[0] + line[1] * W.concentration(s) + line[2] / W.size(s))
    add("villages", b, "test", "V1", visit(84, W.N_ARCHIVE) * beta * (126 - 21) / W.N_ARCHIVE)
    add("villages", b, "test", "V2", beta * (W.concentration(("170+10x4", 0, None)) - W.concentration(("70+70+70", 0, None))))
    add("villages", b, "archives", "105+105 - 170+10x4", beta * (W.concentration(("170+10x4", 0, None)) - W.concentration(("105+105", 0, None))))
    money = {k: line[0] + line[1] / k + line[2] / (k * n) for k, n in W.BUDGET.items()}
    for k, n in W.BUDGET.items():
        add("villages", b, "budget", f"{k}x{n}", money[k])
    add("villages", b, "test", "V4", money[5] - money[1])
    add("villages", b, "test", "V5", money[5] - money[10])
    beta = B["Camera traps", b]
    par["cameras"][b] = dict(B=round(beta, 6))
    add("cameras", b, "advantage", "graded|large", visit(6, 15) * beta * 9 / 15)
    add("cameras", b, "advantage", "graded|small", visit(6, 15) * beta * 2 / 15)
    add("cameras", b, "archives", "equal - graded", beta * ((81 + 16 + 4) / 225 - 1 / 3))
    add("cameras", b, "test", "C1", visit(6, 15) * beta * 7 / 15)
(HERE / "parameters.json").write_text(json.dumps(par, indent=1) + "\n", encoding="utf-8")
pd.DataFrame(out).to_csv(HERE / "predictions.csv", index=False, float_format="%.6f", lineterminator="\n")
print(json.dumps(par, indent=1))
print(pd.DataFrame(out).query("kind in ('test', 'archives', 'budget') or (kind == 'advantage' and data == 'cameras')").to_string(index=False))
