"""Species-matched control for the iWildCam site pairs (see SPECIES_CONTROL_PLAN.md).

Question: does a new camera location help because it is NEW, or only because it supplies more images of the
species found at the target? For every source location s of the frozen pair design, three arms add the same
number of images and remove the same corpus images:

  new_site    images of s
  old_same    unused images from old (corpus) locations with exactly the same number per class as new_site
  old_random  unused images from old locations drawn at random

Commands (commit design_species/ and the plan before `train`):
  python iwildcam_species_control.py prepare --task-root "$TASK_ROOT"
  python iwildcam_species_control.py extract --task-root "$TASK_ROOT"
  python iwildcam_species_control.py train   --task-root "$TASK_ROOT"
  python iwildcam_species_control.py analyze --task-root "$TASK_ROOT"

Splits, features, removal order and the linear-head recipe come from iwildcam_replication.py and
iwildcam_sitepairs.py unchanged. The official out-of-distribution locations are never read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_replication as R
import iwildcam_sitepairs as S

ARMS = ("new_site", "old_same", "old_random")
EMPTY = 0  # class 0 of WILDS-iWildCam is "empty", not a species
MIN_MATCHED = 100
TAG = "species-control-v1"


def control_paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_species"
    return {"dir": d, "design": d / "design_species.json", "members": d / "members_species.csv",
            "sha": d / "DESIGN_SPECIES_SHA256.txt",
            "features": layout.features_dir / "resnet50_imagenet_v2_448_species.pt",
            "results": layout.root / "results_species"}


def load_pair_design(layout: R.Layout) -> tuple[dict, pd.DataFrame, str]:
    P = S.pair_paths(layout)
    for key in ("design", "universe"):
        if not P[key].exists():
            raise FileNotFoundError(f"Missing {P[key]}. Copy design_pairs/ from the repository to {P['dir']}.")
    return json.loads(P["design"].read_text(encoding="utf-8")), pd.read_csv(P["universe"]), R.sha256_file(P["design"])


# --------------------------------------------------------------------------------------------- prepare
def command_prepare(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    C = control_paths(layout)
    if C["design"].exists() and not args.force:
        print(f"Frozen control design exists ({R.sha256_file(C['design'])}); keeping it.")
        return
    design, U, pair_sha = load_pair_design(layout)
    if R.sha256_file(layout.metadata) != design["metadata_sha256"]:
        raise RuntimeError("metadata.csv differs from the one used for the pair design")
    pool = [int(x) for x in design["pool"]]

    df = R.read_metadata(layout)
    old = df[df["split"].isin(R.ID_SPLITS) & ~df["location"].isin(set(pool))]
    # keep validation sequences and every image of the pair design out of the control arms
    is_val = old["sequence"].map(lambda q: R.stable_int("corpus-sequence-split-v1", int(q), modulo=10) == 0)
    old = old[~is_val & ~old["sample_id"].isin(set(U["sample_id"]))]
    print(f"Unused images at old locations: {len(old)} from {old['location'].nunique()} locations")
    # images from a burst that is already in the corpus are near-duplicates: use them only when nothing else is left
    corpus_sequences = set(U.loc[U.role == "corpus_train", "sequence"])
    old = old.assign(burst_in_corpus=old["sequence"].isin(corpus_sequences))
    print(f"  {int((~old['burst_in_corpus']).sum())} of them from bursts that are not in the corpus")
    by_class = {int(y): g for y, g in old.groupby("y")}

    def pick_old(frame: pd.DataFrame, namespace: str, k: int) -> pd.DataFrame:
        return R.deterministic_sort(frame, namespace).sort_values("burst_in_corpus", kind="stable").head(k)

    columns = ["sample_id", "filename", "y", "location", "sequence"]
    parts, sources = [], []
    for s in pool:
        site = U[(U.role == "adapt") & (U.pool_location == s)]
        new_parts, same_parts, wanted = [], [], {}
        for y, g in site.groupby("y"):
            y = int(y)
            available = by_class.get(y)
            k = min(len(g), 0 if available is None else len(available))
            wanted[y] = [int(len(g)), int(k)]
            if k:
                new_parts.append(R.deterministic_sort(g, f"{TAG}|source={s}|new|y={y}").head(k))
                same_parts.append(pick_old(available, f"{TAG}|source={s}|same|y={y}", k))
        n = sum(k for _, k in wanted.values())
        if n == 0:
            raise RuntimeError(f"No class of location {s} can be matched")
        chosen = {"new_site": pd.concat(new_parts), "old_same": pd.concat(same_parts),
                  "old_random": pick_old(old, f"{TAG}|source={s}|random", n)}
        if not (chosen["new_site"]["y"].value_counts().sort_index()
                .equals(chosen["old_same"]["y"].value_counts().sort_index())):
            raise AssertionError(f"Class counts differ for location {s}")
        for arm, g in chosen.items():
            if len(g) != n or g["sample_id"].duplicated().any():
                raise AssertionError(f"{arm} of location {s} has {len(g)} images, expected {n} unique")
            parts.append(g[columns].assign(source=s, arm=arm))
        sources.append(dict(location=s, n_matched=int(n), in_primary=bool(n >= MIN_MATCHED),
                            classes={str(y): v for y, v in sorted(wanted.items())},
                            n_burst_in_corpus={a: int(chosen[a]["burst_in_corpus"].sum()) for a in ARMS[1:]},
                            n_sequences={a: int(g["sequence"].nunique()) for a, g in chosen.items()},
                            n_locations={a: int(g["location"].nunique()) for a, g in chosen.items()}))
        print(f"  location {s}: {n} of {len(site)} images matched by class; "
              f"{int(chosen['old_same']['burst_in_corpus'].sum())} old ones share a burst with the corpus")
    C["dir"].mkdir(parents=True, exist_ok=True)
    members = pd.concat(parts, ignore_index=True).sort_values(["source", "arm", "sample_id"])
    members.to_csv(C["members"], index=False)
    C["design"].write_text(json.dumps(dict(
        design_version=TAG, created_unix=int(time.time()), pair_design_sha256=pair_sha,
        members_sha256=R.sha256_file(C["members"]), min_matched=MIN_MATCHED, arms=list(ARMS), seeds=[0, 1, 2],
        excluded_official_ood_splits=["val", "test"], selection_uses_model_results=False,
        sources=sources), indent=2, sort_keys=True), encoding="utf-8")
    digest = R.sha256_file(C["design"])
    C["sha"].write_text(f"{digest}  design_species.json\n", encoding="utf-8")
    print(f"{sum(x['in_primary'] for x in sources)} of {len(pool)} sources have at least {MIN_MATCHED} matched images")
    print(f"Design SHA-256: {digest}\nCommit design_species/ and SPECIES_CONTROL_PLAN.md before running train.")


# --------------------------------------------------------------------------------------------- extract
def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    C = control_paths(layout)
    design_sha = R.sha256_file(C["design"])
    if C["features"].exists() and not args.force:
        if torch.load(C["features"], map_location="cpu", weights_only=False).get("design_sha256") == design_sha:
            print("Control features already extracted for this design.")
            return
    pair_file = S.pair_paths(layout)["features"]
    if not pair_file.exists():
        raise FileNotFoundError(f"Missing {pair_file}. Run: python iwildcam_sitepairs.py extract --task-root {layout.root}")
    have = set(torch.load(pair_file, map_location="cpu", weights_only=False)["sample_ids"].tolist())
    members = pd.read_csv(C["members"]).drop_duplicates("sample_id").sort_values("sample_id")
    todo = members[~members["sample_id"].isin(have)]
    missing = [f for f in todo["filename"] if not (layout.data_dir / "train" / str(f)).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not on disk, for example {missing[0]}")
    print(f"Extracting {len(todo)} new images.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    loader = DataLoader(R.ImageRowsDataset(todo, layout.data_dir, R.eval_transform()), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=True)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model = model.cuda().eval()
    xs, ys, ids = [], [], []
    with torch.inference_mode():
        for i, (x, y, sid) in enumerate(loader):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z = model(x.cuda(non_blocking=True))
            xs.append(z.cpu().to(torch.float16)); ys.append(y); ids.append(sid.to(torch.int64))
            if i % 20 == 0:
                print(f"  batch {i}/{len(loader)}", flush=True)
    torch.save(dict(features=torch.cat(xs), labels=torch.cat(ys), sample_ids=torch.cat(ids),
                    backbone="torchvision-resnet50-IMAGENET1K_V2", image_size=R.IMAGE_SIZE,
                    design_sha256=design_sha), C["features"])
    print(f"Saved {len(todo)} embeddings to {C['features']}")


# --------------------------------------------------------------------------------------------- train
def command_train(args: argparse.Namespace) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    C = control_paths(layout)
    design, U, pair_sha = load_pair_design(layout)
    control = json.loads(C["design"].read_text(encoding="utf-8"))
    if control["pair_design_sha256"] != pair_sha or control["members_sha256"] != R.sha256_file(C["members"]):
        raise RuntimeError("Control design does not match the pair design or the member list")
    pair = torch.load(S.pair_paths(layout)["features"], map_location="cpu", weights_only=False)
    extra = torch.load(C["features"], map_location="cpu", weights_only=False)
    if pair["design_sha256"] != pair_sha or extra["design_sha256"] != R.sha256_file(C["design"]):
        raise RuntimeError("A feature file does not belong to its frozen design")
    lookup, X, Y = R.feature_lookup({k: torch.cat([pair[k], extra[k]]) for k in ("features", "labels", "sample_ids")})

    pool = [int(x) for x in design["pool"]]
    corpus = U.loc[U.role == "corpus_train", "sample_id"].astype(int).tolist()
    vx, vy = R.select_feature_rows(U.loc[U.role == "corpus_val", "sample_id"].astype(int).tolist(), lookup, X, Y)
    evals = {t: U[(U.role == "evaluation") & (U.pool_location == t)].sort_values("sample_id") for t in pool}
    eval_x = {t: R.select_feature_rows(evals[t]["sample_id"].astype(int).tolist(), lookup, X, Y)[0] for t in pool}
    members = pd.read_csv(C["members"])

    recipes = {"baseline": corpus}
    for s in pool:
        order = sorted(corpus, key=lambda sid: (R.stable_int("pairs-removal-v2", s, sid), sid))
        for arm in ARMS:
            add = members.loc[(members.source == s) & (members.arm == arm), "sample_id"].astype(int).tolist()
            gone = set(order[: len(add)])  # the same corpus images leave in all three arms
            recipes[f"{arm}_{s}"] = [i for i in corpus if i not in gone] + add
            if len(set(recipes[f"{arm}_{s}"])) != len(corpus):
                raise AssertionError(f"{arm}_{s} does not keep the training-set size")
    names = list(recipes)
    preds = {t: np.full((len(names), len(args.seeds), len(evals[t])), -1, dtype=np.int16) for t in pool}
    log, start = [], time.time()
    for mi, name in enumerate(names):
        tx, ty = R.select_feature_rows(recipes[name], lookup, X, Y)
        for si, seed in enumerate(args.seeds):
            head, be, bl = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, args.batch_size, args.lr)
            log.append(dict(model=name, seed=int(seed), best_epoch=int(be), best_val_loss=float(bl),
                            recipe_sha=R.sha256_ids(recipes[name])))
            for t in pool:
                preds[t][mi, si] = R.predict_linear(head, eval_x[t])
        left = (time.time() - start) / (mi + 1) * (len(names) - mi - 1) / 60
        print(f"[{mi + 1}/{len(names)}] {name} val_loss={bl:.4f}  about {left:.0f} min left", flush=True)
    out = C["results"]; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions_species.npz", models=np.array(names), seeds=np.array(args.seeds),
                        **{f"pred_{t}": preds[t] for t in pool},
                        **{f"y_{t}": evals[t]["y"].to_numpy(dtype=np.int16) for t in pool},
                        **{f"seq_{t}": evals[t]["sequence"].to_numpy(dtype=np.int64) for t in pool})
    pd.DataFrame(log).to_csv(out / "heads_species.csv", index=False)
    print(f"Saved predictions to {out}")


# --------------------------------------------------------------------------------------------- analyze
def command_analyze(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    C = control_paths(layout)
    out = C["results"]
    design, _, _ = load_pair_design(layout)
    control = {x["location"]: x for x in json.loads(C["design"].read_text(encoding="utf-8"))["sources"]}
    site = {d["location"]: d for d in design["sites"]}
    pool = [int(x) for x in design["pool"]]
    n = len(pool)
    z = np.load(out / "predictions_species.npz")
    names = [str(x) for x in z["models"]]
    animals = [set(site[p]["adapt_labels"]) - {EMPTY} for p in pool]
    shared = np.array([[i != j and bool(animals[i] & animals[j]) for j in range(n)] for i in range(n)])
    enough = np.array([control[p]["in_primary"] for p in pool])[:, None]
    other = ~np.eye(n, dtype=bool)

    effect = {}  # effect[metric][arm][source, target]
    for metric, drop in (("animals", {EMPTY}), ("paper", set())):
        effect[metric] = {a: np.full((n, n), np.nan) for a in ARMS}
        for j, t in enumerate(pool):
            labels = [y for y in site[t]["covered_core_labels"] if y not in drop]
            if not labels:
                continue
            hits, tot = S.per_seq_counts(z[f"y_{t}"], z[f"pred_{t}"], z[f"seq_{t}"], labels)
            recall = S.macro_recall(hits, tot).mean(1)
            for i, s in enumerate(pool):
                if s != t:
                    for a in ARMS:
                        effect[metric][a][i, j] = recall[names.index(f"{a}_{s}")] - recall[names.index("baseline")]
    rows = [dict(metric=m, source=pool[i], target=pool[j], shares_animal=bool(shared[i, j]),
                 in_primary=bool(enough[i, 0]), **{a: effect[m][a][i, j] for a in ARMS})
            for m in effect for i in range(n) for j in range(n) if i != j and np.isfinite(effect[m]["new_site"][i, j])]
    pd.DataFrame(rows).to_csv(out / "species_control_effects.csv", index=False)

    rng = np.random.default_rng(0)
    weights = [(np.bincount(rng.integers(0, n, n), minlength=n), np.bincount(rng.integers(0, n, n), minlength=n))
               for _ in range(args.bootstrap)]

    def estimate(M, mask):
        """Mean over the pairs in mask, with a two-way (source and target) cluster bootstrap interval."""
        mask = mask & np.isfinite(M)
        V = np.where(mask, M, 0.0)
        reps = []
        for ws, wt in weights:
            total = ws @ mask @ wt
            if total:
                reps.append(ws @ V @ wt / total)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        return V.sum() / mask.sum(), lo, hi, int(mask.sum())

    lines = ["# Species-matched control: results", "",
             f"Control design SHA-256: {R.sha256_file(C['design'])}.", ""]
    keep = None
    for metric, title in (("animals", "animals only (primary)"), ("paper", "as in the paper, empty class included")):
        E = effect[metric]
        for label, mask in (("pairs that share an animal", shared & enough), ("all pairs", other & enough)):
            lines += [f"## Recall over covered core classes, {title}; {label}", "",
                      "| Quantity | Mean [95% interval] | Pairs |", "|---|---|---|"]
            got = {a: estimate(E[a], mask) for a in ARMS}
            got["new_site - old_same"] = estimate(E["new_site"] - E["old_same"], mask)
            got["old_same - old_random"] = estimate(E["old_same"] - E["old_random"], mask)
            lines += [f"| {k} | {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] | {v[3]} |" for k, v in got.items()] + [""]
            if keep is None:
                keep = got
    gain, (diff, lo, hi, _) = keep["new_site"][0], keep["new_site - old_same"]
    if lo > 0:
        verdict = "NEW SITE MATTERS: images from a new location beat old images of the same species."
    elif hi < gain / 2:
        verdict = "MOSTLY SPECIES: old images of the same species keep more than half of the gain."
    else:
        verdict = "UNCLEAR: the interval allows both readings. Do not claim either."
    if keep["new_site"][1] <= 0:
        verdict = "NO GAIN TO EXPLAIN: the new-site arm itself is not above the baseline. Check the run first."
    lines += ["## Pre-specified reading", "", f"**{verdict}**", "",
              f"New-site gain {gain:+.4f}; same-species old images {keep['old_same'][0]:+.4f}; "
              f"difference {diff:+.4f} [{lo:+.4f}, {hi:+.4f}].", ""]
    (out / "species_control_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task-root", required=True)
    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_prepare)
    p = sub.add_parser("extract", parents=[common])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_extract)
    p = sub.add_parser("train", parents=[common])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.set_defaults(func=command_train)
    p = sub.add_parser("analyze", parents=[common])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.set_defaults(func=command_analyze)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
