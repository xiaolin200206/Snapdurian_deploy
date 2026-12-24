"""Registered sensitivity analysis of the species control (SPECIES_CONTROL_PLAN.md, last section).

Repeats the primary analysis with only the sources in which at most 15% of the old same-species images share a burst
with the corpus. Run from anywhere:  python iwildcam_species_sensitivity.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
E = pd.read_csv(ROOT / "results_species" / "species_control_effects.csv")
sources = json.loads((ROOT / "design_species" / "design_species.json").read_text("utf-8"))["sources"]
pool = json.loads((ROOT / "design_pairs" / "design_pairs.json").read_text("utf-8"))["pool"]
clean = {x["location"] for x in sources if x["n_burst_in_corpus"]["old_same"] / x["n_matched"] <= 0.15}
rng = np.random.default_rng(0)
n = len(pool)
draws = [(np.bincount(rng.integers(0, n, n), minlength=n), np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(2000)]


def interval(g):
    V = g.pivot(index="source", columns="target", values="d").reindex(index=pool, columns=pool).to_numpy()
    mask = np.isfinite(V)
    V = np.where(mask, V, 0.0)
    reps = [a @ V @ b / (a @ mask @ b) for a, b in draws if a @ mask @ b]
    return f"{V.sum() / mask.sum():+.4f} [{np.percentile(reps, 2.5):+.4f}, {np.percentile(reps, 97.5):+.4f}] | {mask.sum()}"


g = E[(E.metric == "animals") & E.shares_animal & E.in_primary].assign(d=lambda x: x.new_site - x.old_same)
lines = ["# Species control: registered sensitivity analysis", "",
         f"{len(clean)} of {n} sources have at most 15% of their old same-species images in a burst shared with the corpus.", "",
         "| new_site - old_same, pairs that share an animal | Mean [95% interval] | Pairs |", "|---|---|---|",
         f"| all sources (primary analysis) | {interval(g)} |", f"| sources with few shared bursts | {interval(g[g.source.isin(clean)])} |", ""]
(ROOT / "results_species" / "sensitivity_shared_bursts.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
