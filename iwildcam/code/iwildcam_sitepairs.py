"""iWildCam site-pair extension of the site-swap replication (see SITEPAIRS_ANALYSIS_PLAN.md).

Over every ordered pair (s, t) of eligible camera locations: does replacing 200 corpus images with 200 images of
location s change recall at location t, and which pair properties predict the change?

Commands (run in order; commit design_pairs/ and the plan before `train`):
  python iwildcam_sitepairs.py prepare  --task-root "$TASK_ROOT"
  python iwildcam_sitepairs.py extract  --task-root "$TASK_ROOT"
  python iwildcam_sitepairs.py train    --task-root "$TASK_ROOT"
  python iwildcam_sitepairs.py analyze  --task-root "$TASK_ROOT"

Reuses the main script's helpers (iwildcam_replication.py) so that splits, eligibility, features and the
linear-head recipe are identical to the main design. Features already extracted for the main design are reused;
only images not yet embedded are passed through ResNet-50.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_replication as R

BUDGET = 200


# --------------------------------------------------------------------------------------------- layout
def pair_paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_pairs"
    return {
        "dir": d,
        "design": d / "design_pairs.json",
        "universe": d / "universe_pairs.csv",
        "sha": d / "DESIGN_PAIRS_SHA256.txt",
        "features": layout.features_dir / "resnet50_imagenet_v2_448_pairs.pt",
        "results": layout.root / "results_pairs",
    }


# --------------------------------------------------------------------------------------------- prepare
def command_prepare(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    P = pair_paths(layout)
    P["dir"].mkdir(parents=True, exist_ok=True)
    if P["design"].exists() and P["universe"].exists() and not args.force:
        print(f"Frozen pair design exists ({R.sha256_file(P['design'])}); keeping it.")
        return

    df = R.read_metadata(layout)
    id_df = df[df["split"].isin(R.ID_SPLITS)].copy()

    site_info: dict[int, dict] = {}
    for loc, loc_df in id_df.groupby("location"):
        loc = int(loc)
        adapt, evaluation = R.split_location_by_sequence(loc_df, f"site-split-v1|location={loc}")
        adapt_labels = R.frequent_labels(adapt, min_images=10, min_sequences=2)
        core_labels = R.frequent_labels(evaluation, min_images=20, min_sequences=3)
        if len(core_labels) < 2:
            core_labels = R.frequent_labels(evaluation, min_images=10, min_sequences=2)
        site_info[loc] = dict(adapt=adapt, evaluation=evaluation, n_adapt=len(adapt), n_eval=len(evaluation),
                              n_sequences=int(loc_df["sequence"].nunique()),
                              adapt_labels=adapt_labels, core_labels=core_labels)

    eligible = [loc for loc, x in site_info.items()
                if x["n_adapt"] >= BUDGET and x["n_eval"] >= max(200, BUDGET) and x["n_sequences"] >= 10
                and len(x["adapt_labels"]) >= 2 and len(x["core_labels"]) >= 2]
    eligible.sort(key=lambda loc: (-min(site_info[loc]["n_adapt"], site_info[loc]["n_eval"]),
                                   -site_info[loc]["n_sequences"], loc))
    pool = eligible[: args.max_pool]
    print(f"{len(eligible)} eligible locations; pool keeps {len(pool)}: {pool}")

    corpus_pool = id_df[~id_df["location"].isin(set(pool))].copy()
    val_seq = corpus_pool["sequence"].map(lambda x: R.stable_int("corpus-sequence-split-v1", int(x), modulo=10) == 0)
    corpus_val_pool, corpus_train_pool = corpus_pool[val_seq].copy(), corpus_pool[~val_seq].copy()
    corpus_train = R.deterministic_sort(corpus_train_pool, "pairs-corpus-train-v2").head(args.corpus_size)
    corpus_val = R.deterministic_sort(corpus_val_pool, "pairs-corpus-val-v2").head(args.val_size)

    required = set()
    for loc in pool:
        required |= set(site_info[loc]["core_labels"])
    available = Counter(int(y) for y in corpus_train_pool["y"])
    enforceable = {y for y in required if available[y] >= args.min_corpus_per_core}
    corpus_train = R.enforce_required_labels(corpus_train, corpus_train_pool, enforceable,
                                             args.min_corpus_per_core, "pairs-corpus-required-v2")
    counts = Counter(int(y) for y in corpus_train["y"])

    parts = []

    def add(part, role, location=-1):
        k = part[["sample_id", "filename", "y", "split", "location", "sequence"]].copy()
        k["role"], k["pool_location"] = role, location
        parts.append(k)

    add(corpus_train, "corpus_train")
    add(corpus_val, "corpus_val")
    sites = []
    for loc in pool:
        info = site_info[loc]
        adapt = R.deterministic_sort(info["adapt"], f"pairs-v2|location={loc}|adapt").head(BUDGET)
        add(adapt, "adapt", loc)
        add(info["evaluation"], "evaluation", loc)
        core = sorted(int(y) for y in info["core_labels"])
        sites.append(dict(location=int(loc), n_adapt=int(len(adapt)), n_evaluation=int(len(info["evaluation"])),
                          n_eval_sequences=int(info["evaluation"]["sequence"].nunique()),
                          adapt_labels=sorted(int(y) for y in info["adapt_labels"]), core_labels=core,
                          covered_core_labels=[y for y in core if counts[y] >= args.min_corpus_per_core]))
    universe = pd.concat(parts, ignore_index=True)
    dup = universe[universe.duplicated("sample_id", keep=False)]
    if not dup.empty:
        raise RuntimeError(f"Duplicate sample IDs across roles: {dup['sample_id'].head().tolist()}")
    universe.sort_values("sample_id").to_csv(P["universe"], index=False)

    design = dict(design_version="iwildcam-sitepairs-v2", created_unix=int(time.time()),
                  dataset="WILDS-iWildCam v2.0", metadata_sha256=R.sha256_file(layout.metadata),
                  eligible_splits=sorted(R.ID_SPLITS), excluded_official_ood_splits=["val", "test"],
                  budget=BUDGET, corpus_size=int(len(corpus_train)), corpus_val_size=int(len(corpus_val)),
                  min_corpus_per_core=args.min_corpus_per_core, n_eligible=len(eligible), pool=[int(x) for x in pool],
                  uncovered_core_labels={str(y): int(counts[y]) for y in sorted(required)
                                         if counts[y] < args.min_corpus_per_core},
                  selection_uses_model_results=False, primary_metric="covered_core_macro_recall",
                  secondary_metric="core_macro_recall", seeds=[0, 1, 2], sites=sites)
    P["design"].write_text(json.dumps(design, indent=2, sort_keys=True), encoding="utf-8")
    digest = R.sha256_file(P["design"])
    P["sha"].write_text(f"{digest}  design_pairs.json\n", encoding="utf-8")
    print(f"Universe: {len(universe)} rows; pairs: {len(pool) * (len(pool) - 1)}")
    print(f"Design SHA-256: {digest}\nCommit design_pairs/ and the analysis plan before running train.")


# --------------------------------------------------------------------------------------------- extract
def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    P = pair_paths(layout)
    design_sha = R.sha256_file(P["design"])
    if P["features"].exists() and not args.force:
        if torch.load(P["features"], map_location="cpu", weights_only=False).get("design_sha256") == design_sha:
            print("Pair features already extracted for this design.")
            return
    universe = pd.read_csv(P["universe"]).drop_duplicates("sample_id").sort_values("sample_id")

    have_x, have_ids = [], []
    main_feat = layout.features_dir / "resnet50_imagenet_v2_448.pt"
    if main_feat.exists():  # same backbone, same transform: reuse embeddings of images already processed
        m = torch.load(main_feat, map_location="cpu", weights_only=False)
        keep = np.isin(m["sample_ids"].numpy(), universe["sample_id"].to_numpy())
        have_x.append(m["features"][keep]); have_ids.append(m["sample_ids"][keep])
    done = set(int(i) for i in torch.cat(have_ids).tolist()) if have_ids else set()
    todo = universe[~universe["sample_id"].isin(done)]
    print(f"Reusing {len(done)} embeddings; extracting {len(todo)} new images.")

    if len(todo):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        loader = DataLoader(R.ImageRowsDataset(todo, layout.data_dir, R.eval_transform()),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
        model = model.cuda().eval()
        with torch.inference_mode():
            for i, (x, _, sid) in enumerate(loader):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    z = model(x.cuda(non_blocking=True))
                have_x.append(z.cpu().to(torch.float16)); have_ids.append(sid.cpu().to(torch.int64))
                if i % 50 == 0:
                    print(f"  batch {i}/{len(loader)}", flush=True)

    ids = torch.cat(have_ids)
    order = torch.argsort(ids)
    lab = universe.set_index("sample_id").loc[ids[order].numpy(), "y"].to_numpy()
    payload = dict(features=torch.cat(have_x)[order], sample_ids=ids[order], labels=torch.as_tensor(lab),
                   backbone="torchvision-resnet50-IMAGENET1K_V2", image_size=R.IMAGE_SIZE, design_sha256=design_sha)
    torch.save(payload, P["features"])
    print(f"Saved {tuple(payload['features'].shape)} to {P['features']} (SHA-256 {R.sha256_file(P['features'])})")


# --------------------------------------------------------------------------------------------- train
def removal_for(corpus_ids: list[int], source: int) -> set[int]:
    return set(sorted(corpus_ids, key=lambda sid: (R.stable_int("pairs-removal-v2", source, sid), sid))[:BUDGET])


def command_train(args: argparse.Namespace) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    P = pair_paths(layout)
    design = json.loads(P["design"].read_text(encoding="utf-8"))
    payload = torch.load(P["features"], map_location="cpu", weights_only=False)
    if payload.get("design_sha256") != R.sha256_file(P["design"]):
        raise RuntimeError("Feature file does not belong to the frozen pair design")
    lookup, X, Y = R.feature_lookup(payload)
    U = pd.read_csv(P["universe"])
    corpus = U.loc[U.role == "corpus_train", "sample_id"].astype(int).tolist()
    vx, vy = R.select_feature_rows(U.loc[U.role == "corpus_val", "sample_id"].astype(int).tolist(), lookup, X, Y)
    pool = [int(x) for x in design["pool"]]
    adapt = {loc: U.loc[(U.role == "adapt") & (U.pool_location == loc), "sample_id"].astype(int).tolist() for loc in pool}
    evals = {loc: U.loc[(U.role == "evaluation") & (U.pool_location == loc)].sort_values("sample_id") for loc in pool}
    eval_x = {loc: R.select_feature_rows(evals[loc]["sample_id"].astype(int).tolist(), lookup, X, Y)[0] for loc in pool}

    recipes = {"baseline": corpus}
    for s in pool:
        rm = removal_for(corpus, s)
        ids = [i for i in corpus if i not in rm] + adapt[s]
        if len(ids) != len(corpus):
            raise AssertionError(f"swap({s}) has {len(ids)} images, expected {len(corpus)}")
        recipes[f"swap_{s}"] = ids
    names = list(recipes)
    preds = {loc: np.full((len(names), len(args.seeds), len(evals[loc])), -1, dtype=np.int16) for loc in pool}
    log = []
    for mi, name in enumerate(names):
        tx, ty = R.select_feature_rows(recipes[name], lookup, X, Y)
        for si, seed in enumerate(args.seeds):
            head, be, bl = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, args.batch_size, args.lr)
            log.append(dict(model=name, seed=int(seed), best_epoch=int(be), best_val_loss=float(bl),
                            recipe_sha=R.sha256_ids(recipes[name])))
            for loc in pool:
                preds[loc][mi, si] = R.predict_linear(head, eval_x[loc])
            print(f"[{mi + 1}/{len(names)}] {name} seed={seed} best_epoch={be} val_loss={bl:.4f}", flush=True)

    out = P["results"]; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions_pairs.npz", models=np.array(names), seeds=np.array(args.seeds),
                        **{f"pred_{loc}": preds[loc] for loc in pool},
                        **{f"y_{loc}": evals[loc]["y"].to_numpy(dtype=np.int16) for loc in pool},
                        **{f"seq_{loc}": evals[loc]["sequence"].to_numpy(dtype=np.int64) for loc in pool})
    pd.DataFrame(log).to_csv(out / "heads_pairs.csv", index=False)

    # pair predictors from features only (no labels of the target)
    def mean_unit(ids):
        m = R.select_feature_rows(ids, lookup, X, Y)[0].astype(np.float64).mean(0)
        return m / np.linalg.norm(m)
    corpus_mu = mean_unit(corpus)
    src_mu = {s: mean_unit(adapt[s]) for s in pool}
    tgt_mu = {t: (lambda m: m / np.linalg.norm(m))(eval_x[t].astype(np.float64).mean(0)) for t in pool}
    site = {d["location"]: d for d in design["sites"]}
    rows = []
    for s in pool:
        for t in pool:
            if s == t:
                continue
            core = set(site[t]["core_labels"])
            rows.append(dict(source=s, target=t,
                             overlap=len(core & set(site[s]["adapt_labels"])) / len(core),
                             visual_similarity=float(src_mu[s] @ tgt_mu[t]),
                             novelty=float(1 - src_mu[s] @ corpus_mu),
                             n_species_s=len(site[s]["adapt_labels"])))
    pd.DataFrame(rows).to_csv(out / "pair_predictors.csv", index=False)
    print(f"Saved predictions and predictors to {out}")


# --------------------------------------------------------------------------------------------- analyze
def per_seq_counts(y, pred, seq, labels):
    """hits[model, seed, seq, class] and tot[seq, class] for macro recall under sequence resampling."""
    useq, inv = np.unique(seq, return_inverse=True)
    tot = np.zeros((len(useq), len(labels)))
    hits = np.zeros(pred.shape[:2] + (len(useq), len(labels)))
    for ci, c in enumerate(labels):
        m = y == c
        np.add.at(tot[:, ci], inv[m], 1)
        for a in range(pred.shape[0]):
            for b in range(pred.shape[1]):
                np.add.at(hits[a, b, :, ci], inv[m & (pred[a, b] == c)], 1)
    return hits, tot


def macro_recall(hits, tot, w=None):
    if w is None:
        w = np.ones(tot.shape[0])
    t = w @ tot
    ok = t > 0
    return (np.einsum("q,...qc->...c", w, hits)[..., ok] / t[ok]).mean(-1)


def command_analyze(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    P = pair_paths(layout)
    out = P["results"]
    design = json.loads(P["design"].read_text(encoding="utf-8"))
    site = {d["location"]: d for d in design["sites"]}
    pool = [int(x) for x in design["pool"]]
    z = np.load(out / "predictions_pairs.npz")
    names = list(z["models"])
    rng = np.random.default_rng(0)

    rows = []
    for metric, key in (("covered", "covered_core_labels"), ("all", "core_labels")):
        for t in pool:
            labels = site[t][key]
            if len(labels) == 0:
                continue
            hits, tot = per_seq_counts(z[f"y_{t}"], z[f"pred_{t}"], z[f"seq_{t}"], labels)
            rec = macro_recall(hits, tot).mean(1)  # seed mean per model
            base = rec[names.index("baseline")]
            for s in pool:
                if s != t:
                    rows.append(dict(metric=metric, source=s, target=t, baseline=base,
                                     swap=rec[names.index(f"swap_{s}")], effect=rec[names.index(f"swap_{s}")] - base))
    eff = pd.DataFrame(rows).merge(pd.read_csv(out / "pair_predictors.csv"), on=["source", "target"])
    eff.to_csv(out / "pair_effects.csv", index=False)

    def two_way(df, stat, B=args.bootstrap):
        S, T = sorted(df.source.unique()), sorted(df.target.unique())
        vals = []
        for _ in range(B):
            ss, tt = rng.choice(S, len(S)), rng.choice(T, len(T))
            ws, wt = Counter(ss), Counter(tt)
            w = df.source.map(ws).fillna(0).to_numpy() * df.target.map(wt).fillna(0).to_numpy()
            if w.sum() > 0:
                vals.append(stat(df, w))
        return np.percentile(vals, [2.5, 97.5], axis=0)

    preds_cols = ["overlap", "visual_similarity", "novelty", "n_species_s"]
    lines = ["# iWildCam site-pair extension: results", "",
             f"Pool: {len(pool)} locations ({design['n_eligible']} eligible); ordered pairs: {len(pool) * (len(pool) - 1)}. "
             f"Design SHA-256: {R.sha256_file(P['design'])}.", ""]
    summary = []
    for metric in ("covered", "all"):
        d = eff[eff.metric == metric].reset_index(drop=True)
        mean = d.effect.mean()
        lo, hi = two_way(d, lambda df, w: np.average(df.effect, weights=w))
        tgt_mean = d.groupby("target").effect.mean()
        # regression with target fixed effects on standardized predictors
        Xs = (d[preds_cols] - d[preds_cols].mean()) / d[preds_cols].std(ddof=0)

        def coefs(df, w, Xs=Xs):
            keep = np.asarray(w) > 0  # targets or sources left out of a bootstrap replicate
            df, w, Xs = df[keep], np.asarray(w)[keep], Xs[keep]
            Xd, yd = Xs.copy(), df.effect.copy()
            for col in list(Xd.columns) + ["_y"]:
                v = yd if col == "_y" else Xd[col]
                gm = (v * w).groupby(df.target).sum() / pd.Series(w, index=df.index).groupby(df.target).sum()
                dm = v - df.target.map(gm)
                if col == "_y":
                    yd = dm
                else:
                    Xd[col] = dm
            sw = np.sqrt(w)
            return np.linalg.lstsq(Xd.to_numpy() * sw[:, None], yd.to_numpy() * sw, rcond=None)[0]
        b = coefs(d, np.ones(len(d)))
        bci = two_way(d, coefs)
        from scipy.stats import spearmanr
        rho = {c: spearmanr(d[c], d.effect).statistic for c in preds_cols}
        # site-selection rules
        rules = {}
        for t, g in d.groupby("target"):
            rules.setdefault("random", []).append(g.effect.mean())
            for c in ("overlap", "visual_similarity", "novelty"):
                rules.setdefault(c, []).append(g.loc[g[c] == g[c].max(), "effect"].mean())
            rules.setdefault("oracle", []).append(g.effect.max())
        R_ = pd.DataFrame(rules)
        def tboot(v):
            v = np.asarray(v); return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(args.bootstrap)], [2.5, 97.5])
        lines += [f"## Metric: {metric} core species", "",
                  f"- Mean effect over {len(d)} pairs: {mean:+.4f} (95% two-way cluster bootstrap {lo:+.4f} to {hi:+.4f})",
                  f"- Pairs with a positive effect: {(d.effect > 0).sum()} of {len(d)} ({(d.effect > 0).mean():.0%})",
                  f"- Targets whose mean effect over sources is positive: {(tgt_mean > 0).sum()} of {len(tgt_mean)}", "",
                  "| Predictor (standardized) | Coefficient, target fixed effects [95%] | Spearman rho |", "|---|---|---|"]
        lines += [f"| {c} | {b[i]:+.4f} [{bci[0][i]:+.4f}, {bci[1][i]:+.4f}] | {rho[c]:+.2f} |" for i, c in enumerate(preds_cols)]
        lines += ["", "| Site-selection rule | Mean effect over targets [95%] | Difference from random [95%] |", "|---|---|---|"]
        for c in R_.columns:
            ci = tboot(R_[c]); dci = tboot(R_[c] - R_["random"])
            lines.append(f"| {c} | {R_[c].mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                         f"{(R_[c] - R_['random']).mean():+.4f} [{dci[0]:+.4f}, {dci[1]:+.4f}] |")
            summary.append(dict(metric=metric, rule=c, mean=R_[c].mean(), lo=ci[0], hi=ci[1]))
        lines.append("")
        summary.append(dict(metric=metric, rule="all_pairs", mean=mean, lo=lo, hi=hi))
    pd.DataFrame(summary).to_csv(out / "pairs_summary.csv", index=False)
    (out / "pairs_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = eff[eff.metric == "covered"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].hist(d.effect, bins=40, color="#257de0"); ax[0].axvline(0, color="#555555", ls="--", lw=1)
        ax[0].set_xlabel("Effect of swapping in a new location (macro recall)"); ax[0].set_ylabel("Ordered pairs")
        ax[0].set_title("A   All location pairs", loc="left", fontweight="bold")
        s = pd.DataFrame(summary); s = s[(s.metric == "covered") & (s.rule != "all_pairs")]
        ax[1].barh(s.rule, s["mean"], xerr=[s["mean"] - s.lo, s.hi - s["mean"]], color="#257de0")
        ax[1].axvline(0, color="#555555", ls="--", lw=1); ax[1].set_xlabel("Mean effect over targets")
        ax[1].set_title("B   Site-selection rules", loc="left", fontweight="bold")
        for a in ax:
            for sp in ("top", "right"): a.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "pairs_figure.png", dpi=220); fig.savefig(out / "pairs_figure.pdf")
    except Exception as exc:  # figure is a convenience; the report above is the result
        print(f"Figure skipped: {exc}")


# --------------------------------------------------------------------------------------------- cli
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = argparse.ArgumentParser(add_help=False)
    c.add_argument("--task-root", required=True)
    p = sub.add_parser("prepare", parents=[c])
    p.add_argument("--max-pool", type=int, default=30)
    p.add_argument("--corpus-size", type=int, default=12000)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--min-corpus-per-core", type=int, default=50)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_prepare)
    p = sub.add_parser("extract", parents=[c])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_extract)
    p = sub.add_parser("train", parents=[c])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.set_defaults(func=command_train)
    p = sub.add_parser("analyze", parents=[c])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.set_defaults(func=command_analyze)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
