"""Recompute the iWildCam numbers reported in the paper from the control summaries.

For each training setting it reports, for the main design (swap with the preceding location) and for the
other-chain locations: transitions with a positive mean, positive site-transition pairs, the mean effect,
and a 95% interval for the mean over transitions.

The interval combines the per-transition sequence-bootstrap intervals in controls_edge_summary_*.csv
(standard error = interval width / 3.92). Transitions are independent because their target locations differ.
The four other-chain locations at a transition share one target, so their standard errors are averaged
(perfect correlation), which can only widen the interval.

Usage: python summarize_controls.py [RESULTS_DIR]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results"
rows = []
for tag, label in [("_e100_b1024", "100 epochs, batch 1024 (main text)"),
                   ("_e100_b512", "100 epochs, batch 512"),
                   ("_e30_b512", "30 epochs, batch 512")]:
    path = results / f"controls_edge_summary{tag}.csv"
    if not path.exists():
        continue
    s = pd.read_csv(path)
    s["se"] = (s.ci_high - s.ci_low) / 3.92
    src = s[s.condition == "swap_source"]
    oth = s[s.condition != "swap_source"]
    oth_edge = oth.groupby(["chain", "step"]).agg(m=("mean_difference", "mean"), se=("se", "mean"))
    for name, m, se, n_pos_edges, n_pairs in [
        ("preceding location", src.mean_difference, src.se, int((src.mean_difference > 0).sum()), None),
        ("other-chain locations", oth_edge.m, oth_edge.se, int((oth_edge.m > 0).sum()),
         f"{int((oth.mean_difference > 0).sum())}/{len(oth)}"),
    ]:
        mean = float(m.mean())
        half = 1.96 * float(np.sqrt((se ** 2).sum())) / len(m)
        rows.append({"setting": label, "swap": name, "positive_transitions": f"{n_pos_edges}/{len(m)}",
                     "positive_pairs": n_pairs or "", "mean": round(mean, 4),
                     "ci_low": round(mean - half, 4), "ci_high": round(mean + half, 4)})
    r = np.corrcoef(s.species_overlap_with_target.astype(float), s.mean_difference)[0, 1]
    rows.append({"setting": label, "swap": "Pearson r, overlap vs effect (30 swaps)", "mean": round(float(r), 2)})

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(results / "controls_pooled_summary.csv", index=False)
