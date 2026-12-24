"""Exploratory, after the results were known: which animals gain from a new location?

For every animal that a source supplies with at least ten images, the change in its recall at the targets is set against
the number of places at which the corpus shows it. Source of the table in PLACES_TEST_PLAN.md.
Run from anywhere:  python iwildcam_explore_places.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
pairs = json.loads((ROOT / "design_pairs" / "design_pairs.json").read_text("utf-8"))
ood = json.loads((ROOT / "design_ood" / "design_ood.json").read_text("utf-8"))
corpus = pd.read_csv(ROOT / "design_pairs" / "universe_pairs.csv").query("role == 'corpus_train'")
added = pd.read_csv(ROOT / "design_species" / "members_species.csv").query("arm == 'new_site'").groupby(["source", "y"]).size()
n_images, n_places = corpus.groupby("y").size(), corpus.groupby("y")["location"].nunique()
sets = [("Earlier 30 targets", "results_species/predictions_species.npz",
         {s["location"]: [y for y in s["covered_core_labels"] if y] for s in pairs["sites"]}),
        ("Later 32 targets", "results_ood/predictions_ood.npz", {t["location"]: t["core_animals"] for t in ood["targets"]})]
lines = ["# Exploration: gain by the number of places in the corpus", "",
         "Change in recall of an animal when the 12,000-image corpus receives images of it from a new location (new) or from old",
         "locations (old). Pairs whose source supplies at least ten images of the animal. Not registered.", ""]
for title, file, core in sets:
    z = np.load(ROOT / file)
    at = {str(m): i for i, m in enumerate(z["models"])}
    rows = []
    for t, animals in core.items():
        y, pred = z[f"y_{t}"], z[f"pred_{t}"]
        for a in animals:
            r = (pred[:, :, y == a] == a).mean((1, 2))
            for s in pairs["pool"]:
                if s != t and added.get((s, a), 0) >= 10:
                    rows.append((a, t, r[at["baseline"]], r[at[f"new_site_{s}"]] - r[at["baseline"]], r[at[f"old_same_{s}"]] - r[at["baseline"]]))
    g = pd.DataFrame(rows, columns=["animal", "target", "base", "new", "old"]).groupby("animal").agg(
        pairs=("new", "size"), targets=("target", "nunique"), base=("base", "mean"), new=("new", "mean"), old=("old", "mean"))
    g.insert(0, "images", n_images.reindex(g.index))
    g.insert(1, "places", n_places.reindex(g.index))
    g = g.sort_values(["places", "images"])
    lines += [f"## {title}", "", "| Animal (class) | Corpus images | Corpus places | Pairs | Targets | Recall before | New | Old |", "|" + "---|" * 8]
    lines += [f"| {a} | {x.images:.0f} | {x.places:.0f} | {x.pairs:.0f} | {x.targets:.0f} | {x.base:.3f} | {x.new:+.3f} | {x.old:+.3f} |" for a, x in g.iterrows()]
    lines.append("")
    for label, m in (("2 to 5 places", g.places <= 5), ("6 to 15 places", (g.places > 5) & (g.places <= 15)), ("16 or more places", g.places > 15)):
        lines.append(f"- {label}: {m.sum()} animals, mean of the animals new {g.new[m].mean():+.3f}, old {g.old[m].mean():+.3f}")
    h = g[g.pairs >= 5]
    lines += [f"- Rank correlation with the new-location gain over the {len(h)} animals with at least five pairs: "
              f"places {spearmanr(h.places, h.new)[0]:+.2f}, images {spearmanr(h.images, h.new)[0]:+.2f}", ""]
(ROOT / "results_ood" / "explore_places.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
