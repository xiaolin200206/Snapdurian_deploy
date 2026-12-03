"""Controls for the iWildCam sequential swap replication (linear stage, frozen features).

Question: the chains were chosen to maximise species overlap between the source site's adaptation images and the
target site's core species. Does the swap gain come from *that particular* new site (species-matched to the target),
or from new-site images in general?

For every one of the 6 frozen edges (chain c, step s -> target site s+1) this script trains, with the same frozen
ResNet-50 features, the same 200-image corpus removal and the same 3 seeds:

  baseline        corpus + earlier sites of the chain                   (as in the main run)
  swap_source     baseline - 200 corpus + 200 images of site s          (as in the main run)
  swap_other_p    baseline - 200 corpus + 200 images of position p of the OTHER chain, p = 0..3
                  (new camera locations that were never chosen for this edge; their species overlap with the target
                  is reported alongside)

Nothing in the design is changed: design.json, universe.csv and the feature file are only read, and their hashes are
checked. No new images, no new features.

Run after the main pipeline:
  python iwildcam_controls.py --task-root "$TASK_ROOT" --seeds 0 1 2 --epochs 30 --bootstrap 2000
Outputs: results/controls_results.csv, results/controls_edge_summary.csv, results/controls_report.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_replication as R


def other_chain_adapt(universe, design, chain, position):
    other = 1 - chain
    return R.ids_for(universe, "adapt", other, position), R.site_record(design, other, position)


def overlap(labels_a, core_b):
    return len(set(int(x) for x in labels_a) & set(int(x) for x in core_b))


def paired_bootstrap(frame, core, cond, n_boot, seed=0):
    """95% interval of the seed-mean (swap - baseline) target-core macro recall, resampling target camera sequences."""
    rng = np.random.default_rng(seed)
    seqs = np.sort(frame["sequence"].unique())
    sidx = {s: i for i, s in enumerate(seqs)}
    seeds = sorted(frame["seed"].unique())
    core = [int(c) for c in core]
    # tot[seq, class] and hit[cond, seed, seq, class]
    tot = np.zeros((len(seqs), len(core)))
    one = frame[(frame.condition == "baseline") & (frame.seed == seeds[0])]
    for c_i, c in enumerate(core):
        np.add.at(tot[:, c_i], [sidx[s] for s in one.loc[one.y == c, "sequence"]], 1)
    hit = np.zeros((2, len(seeds), len(seqs), len(core)))
    for k, cname in enumerate(["baseline", cond]):
        for si, sd in enumerate(seeds):
            g = frame[(frame.condition == cname) & (frame.seed == sd)]
            for c_i, c in enumerate(core):
                m = g[(g.y == c) & (g.pred == c)]
                np.add.at(hit[k, si, :, c_i], [sidx[s] for s in m.sequence], 1)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(seqs), len(seqs)), minlength=len(seqs)).astype(float)
        t = w @ tot
        ok = t > 0
        rec = (np.einsum("q,ksqc->ksc", w, hit)[:, :, ok] / t[ok]).mean(axis=2)   # [cond, seed]
        out.append(float((rec[1] - rec[0]).mean()))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _e100")
    args = ap.parse_args()
    tag = args.tag

    import torch

    layout = R.Layout(Path(args.task_root))
    design, universe = R.load_design_and_universe(layout)
    design_sha = R.sha256_file(layout.design_json)
    payload = torch.load(layout.features_dir / "resnet50_imagenet_v2_448.pt", map_location="cpu", weights_only=False)
    if payload.get("design_sha256") != design_sha:
        raise RuntimeError("Feature file does not belong to the frozen design")
    lookup, features, labels = R.feature_lookup(payload)
    val_x, val_y = R.select_feature_rows(R.ids_for(universe, "corpus_val"), lookup, features, labels)
    meta = universe.set_index("sample_id")

    cache, rows, preds = {}, [], []
    for chain in range(len(design["chains"])):
        for step in range(3):
            baseline, swap, target, removal = R.recipe_ids(universe, design, chain, step)
            removal_set = set(removal)
            kept = [x for x in baseline if x not in removal_set]
            tx, ty = R.select_feature_rows(target, lookup, features, labels)
            src = R.site_record(design, chain, step)
            tgt = R.site_record(design, chain, step + 1)
            core = tgt["core_labels"]
            recipes = [("baseline", baseline, None), ("swap_source", swap, src)]
            for p in range(4):
                ids, rec = other_chain_adapt(universe, design, chain, p)
                recipes.append((f"swap_other_{p}", kept + ids, rec))
            for cond, ids, rec in recipes:
                if len(ids) != len(baseline):
                    raise AssertionError("recipes must have equal size")
                h = R.sha256_ids(ids)
                for seed in args.seeds:
                    key = (h, seed)
                    if key not in cache:
                        x, y = R.select_feature_rows(ids, lookup, features, labels)
                        head, be, bl = R.train_linear_head(x, y, val_x, val_y, seed, args.epochs, args.batch_size, args.lr)
                        cache[key] = (head, be, bl)
                    head, be, bl = cache[key]
                    pred = R.predict_linear(head, tx)
                    m = R.metrics_from_predictions(ty, pred, core)
                    rows.append({"chain": chain, "step": step, "target_location": tgt["location"],
                                 "condition": cond, "seed": seed,
                                 "added_location": None if rec is None else rec["location"],
                                 "species_overlap_with_target": None if rec is None else overlap(rec["adapt_labels"], core),
                                 "best_epoch": int(be), "best_val_loss": float(bl),
                                 "epochs": args.epochs, "batch_size": args.batch_size,
                                 **m})
                    for sid, yt, yp in zip(target, ty, pred):
                        preds.append({"chain": chain, "step": step, "condition": cond, "seed": seed,
                                      "sequence": int(meta.loc[int(sid)].sequence), "y": int(yt), "pred": int(yp)})
                print(f"chain {chain} step {step} {cond:<13} done", flush=True)

    res = pd.DataFrame(rows)
    pr = pd.DataFrame(preds)
    res.to_csv(layout.results_dir / f"controls_results{tag}.csv", index=False)

    summary = []
    for (chain, step), g in res.groupby(["chain", "step"]):
        base = g[g.condition == "baseline"].groupby("seed").target_core_macro_recall.mean()
        core = R.site_record(design, chain, step + 1)["core_labels"]
        for cond, gc in g[g.condition != "baseline"].groupby("condition"):
            d = (gc.groupby("seed").target_core_macro_recall.mean() - base)
            sub = pr[(pr.chain == chain) & (pr.step == step) & pr.condition.isin(["baseline", cond])]
            lo, hi = paired_bootstrap(sub, core, cond, args.bootstrap)
            summary.append({"chain": chain, "step": step, "condition": cond,
                            "added_location": gc.added_location.iloc[0],
                            "species_overlap_with_target": gc.species_overlap_with_target.iloc[0],
                            "n_core_labels": len(core),
                            "mean_difference": float(d.mean()), "min_seed": float(d.min()), "max_seed": float(d.max()),
                            "ci_low": lo, "ci_high": hi})
    s = pd.DataFrame(summary)
    s.to_csv(layout.results_dir / f"controls_edge_summary{tag}.csv", index=False)

    src = s[s.condition == "swap_source"]
    oth = s[s.condition.str.startswith("swap_other")]
    oth_edge = oth.groupby(["chain", "step"]).mean_difference.mean()
    corr = np.corrcoef(s.species_overlap_with_target.astype(float), s.mean_difference)[0, 1]
    lines = [
        "# iWildCam controls (linear, frozen features)", "",
        f"Design SHA-256: `{design_sha}` (unchanged).", "",
        f"- Source-site swap (as in the main run): positive at **{int((src.mean_difference > 0).sum())}/{len(src)}** edges, "
        f"mean **{src.mean_difference.mean():+.4f}**.",
        f"- Other-chain sites (new locations not chosen for the edge), averaged over the 4 per edge: positive at "
        f"**{int((oth_edge > 0).sum())}/{len(oth_edge)}** edges, mean **{oth_edge.mean():+.4f}**; individually positive in "
        f"**{int((oth.mean_difference > 0).sum())}/{len(oth)}** site-edge pairs.",
        f"- Correlation between species overlap with the target and the swap effect (all {len(s)} swaps): **{corr:+.2f}**.",
        "",
        "Reading: if other new sites help about as much as the chosen source site, the gain is not an artefact of choosing "
        "species-matched chains; if they help less, part of the gain comes from species overlap.",
    ]
    (layout.results_dir / f"controls_report{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
