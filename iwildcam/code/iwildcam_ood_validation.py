"""One-time validation on the official out-of-distribution iWildCam locations (see OOD_VALIDATION_PLAN.md).

These 80 locations (WILDS splits "val" and "test") were not used in any earlier step. Two claims are tested:
  H1  images from a new location beat old images of the same species (repeats the species control), tested for
      targets of the main animal group, where the species control found the effect;
  H2  naming the animals in five photographs of the target tells which location's images to add.

Commands (commit design_ood/ and the plan before `train`):
  python iwildcam_ood_validation.py prepare|extract|train|analyze --task-root "$TASK_ROOT"

Training recipes, features, seeds and the linear-head recipe are those of the frozen pair and species designs.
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
import iwildcam_species_control as K

TAG = "ood-validation-v1"
ARMS = ("swap", "new_site", "old_same")  # swap: all 200 images of the source, as in the pair design
EMPTY = 0
N_PREVIEW, MAX_EVAL, MIN_SPECIES, MIN_BURSTS = 5, 4000, 2, 3
MIN_IMAGES, FALLBACK_IMAGES, WANTED_TARGETS = 20, 10, 20
MAX_SHARED_BURST = 0.15
BEST_SOURCE_BEFORE = 2  # the source with the highest mean gain over the 30 earlier targets
N_CHECK = 64


def paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_ood"
    return {"dir": d, "design": d / "design_ood.json", "members": d / "members_ood.csv",
            "sha": d / "DESIGN_OOD_SHA256.txt",
            "features": layout.features_dir / "resnet50_imagenet_v2_448_ood.pt", "results": layout.root / "results_ood"}


def load_designs(layout: R.Layout):
    P, C = S.pair_paths(layout), K.control_paths(layout)
    pair, species = json.loads(P["design"].read_text("utf-8")), json.loads(C["design"].read_text("utf-8"))
    if species["pair_design_sha256"] != R.sha256_file(P["design"]) or species["members_sha256"] != R.sha256_file(C["members"]):
        raise RuntimeError("The species design does not match the pair design or its member list")
    return pair, species, pd.read_csv(P["universe"]), pd.read_csv(C["members"])


def load_ood_design(layout: R.Layout) -> tuple[dict, pd.DataFrame]:
    O = paths(layout)
    design = json.loads(O["design"].read_text("utf-8"))
    if design["members_sha256"] != R.sha256_file(O["members"]):
        raise RuntimeError("members_ood.csv was changed after the design was frozen")
    for key, file in (("pair_design_sha256", S.pair_paths(layout)["design"]),
                      ("species_design_sha256", K.control_paths(layout)["design"])):
        if design[key] != R.sha256_file(file):
            raise RuntimeError(f"{file.name} was changed after the design was frozen")
    return design, pd.read_csv(O["members"])


# --------------------------------------------------------------------------------------------- prepare
def command_prepare(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    O = paths(layout)
    if O["design"].exists() and not args.force:
        print(f"Frozen design exists ({R.sha256_file(O['design'])}); keeping it.")
        return
    pair, _, U, _ = load_designs(layout)
    if R.sha256_file(layout.metadata) != pair["metadata_sha256"]:
        raise RuntimeError("metadata.csv differs from the one used for the pair design")
    df = R.read_metadata(layout)
    ood = df[df["split"].isin(["val", "test"])]
    if set(ood["location"]) & set(df.loc[df["split"].isin(R.ID_SPLITS), "location"]) or ood["sample_id"].isin(U["sample_id"]).any():
        raise AssertionError("Out-of-distribution locations overlap with locations used before")
    corpus = U.loc[U.role == "corpus_train", "y"].value_counts()

    chosen = {}
    for loc, g in ood.groupby("location"):
        loc = int(loc)
        bursts = sorted((int(q) for q in g.loc[g.y != EMPTY, "sequence"].unique()),
                        key=lambda q: (R.stable_int(TAG, "preview", loc, q), q))[:N_PREVIEW]
        if len(bursts) < N_PREVIEW:
            continue
        preview = pd.concat([R.deterministic_sort(g[(g.sequence == q) & (g.y != EMPTY)], f"{TAG}|preview").head(1) for q in bursts])
        rest = g[~g.sequence.isin(bursts)]
        size = rest.groupby("sequence").size()
        order = sorted((int(q) for q in size.index), key=lambda q: (R.stable_int(TAG, "evaluation", loc, q), q))
        keep = [q for q, total in zip(order, np.cumsum([size[q] for q in order])) if total <= MAX_EVAL]
        chosen[loc] = (preview, rest[rest.sequence.isin(keep)])

    def targets(min_images: int) -> dict[int, list[int]]:
        out = {}
        for loc, (_, ev) in chosen.items():
            n, q = ev.groupby("y").size(), ev.groupby("y")["sequence"].nunique()
            core = [int(y) for y in n.index if y != EMPTY and n[y] >= min_images and q[y] >= MIN_BURSTS
                    and corpus.get(y, 0) >= pair["min_corpus_per_core"]]
            if len(core) >= MIN_SPECIES:
                out[loc] = core
        return out

    used = MIN_IMAGES
    core = targets(used)
    print(f"Targets with at least {MIN_SPECIES} species of {used} images: {len(core)} of {ood['location'].nunique()} locations")
    if len(core) < WANTED_TARGETS:
        used = FALLBACK_IMAGES
        core = targets(used)
        print(f"Fewer than {WANTED_TARGETS}; with {used} images per species: {len(core)}")
    cols = ["sample_id", "filename", "y", "split", "location", "sequence"]
    members = pd.concat([part[cols].assign(role=role) for loc in sorted(core)
                         for role, part in zip(("preview", "evaluation"), chosen[loc])]).sort_values(["location", "role", "sample_id"])
    if members["sample_id"].duplicated().any():
        raise AssertionError("Duplicate images")
    O["dir"].mkdir(parents=True, exist_ok=True)
    members.to_csv(O["members"], index=False)
    info = [dict(location=loc, split=str(chosen[loc][0]["split"].iloc[0]), core_animals=core[loc],
                 preview_animals=[int(y) for y in chosen[loc][0]["y"]], n_evaluation=int(len(chosen[loc][1])),
                 n_bursts=int(chosen[loc][1]["sequence"].nunique())) for loc in sorted(core)]
    O["design"].write_text(json.dumps(dict(
        design_version=TAG, created_unix=int(time.time()), targets=info, sources=pair["pool"], arms=list(ARMS), seeds=[0, 1, 2],
        n_preview=N_PREVIEW, min_images_per_species=used, min_bursts_per_species=MIN_BURSTS, min_species=MIN_SPECIES,
        max_evaluation_images=MAX_EVAL, pair_design_sha256=R.sha256_file(S.pair_paths(layout)["design"]),
        species_design_sha256=R.sha256_file(K.control_paths(layout)["design"]), members_sha256=R.sha256_file(O["members"]),
        selection_uses_model_results=False), indent=2, sort_keys=True), encoding="utf-8")
    digest = R.sha256_file(O["design"])
    O["sha"].write_text(f"{digest}  design_ood.json\n", encoding="utf-8")
    for x in info:
        print(f"  location {x['location']} ({x['split']}): {len(x['core_animals'])} species, {x['n_evaluation']} images, "
              f"{x['n_bursts']} bursts, preview {x['preview_animals']}")
    print(f"{len(info)} targets, {len(members)} images\nDesign SHA-256: {digest}")
    print("Commit design_ood/ and OOD_VALIDATION_PLAN.md before running train.")


# --------------------------------------------------------------------------------------------- extract
def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    O = paths(layout)
    _, members = load_ood_design(layout)
    design_sha = R.sha256_file(O["design"])
    if O["features"].exists() and not args.force:
        if torch.load(O["features"], map_location="cpu", weights_only=False).get("design_sha256") == design_sha:
            print("Features already extracted for this design.")
            return
    U = pd.read_csv(S.pair_paths(layout)["universe"])
    check = R.deterministic_sort(U[U.role == "adapt"], f"{TAG}|check").head(N_CHECK)
    todo = pd.concat([check[["sample_id", "filename", "y"]], members[["sample_id", "filename", "y"]]])
    missing = [f for f in todo["filename"] if not (layout.data_dir / "train" / str(f)).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not on disk, for example {missing[0]}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    print(f"Extracting {len(members)} new images and {len(check)} check images.")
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
            if i % 50 == 0:
                print(f"  batch {i}/{len(loader)}", flush=True)
    x, y, ids = torch.cat(xs), torch.cat(ys), torch.cat(ids)
    lookup, X, Y = R.feature_lookup(torch.load(S.pair_paths(layout)["features"], map_location="cpu", weights_only=False))
    a = R.select_feature_rows(check["sample_id"].astype(int).tolist(), lookup, X, Y)[0].astype(np.float64)
    b = x[:len(check)].numpy().astype(np.float64)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"Agreement with the existing features: lowest cosine {cosine.min():.5f}")
    if cosine.min() < 0.995:
        raise RuntimeError("This machine does not reproduce the existing features. Nothing was saved.")
    k = len(check)
    torch.save(dict(features=x[k:], labels=y[k:], sample_ids=ids[k:], backbone="torchvision-resnet50-IMAGENET1K_V2",
                    image_size=R.IMAGE_SIZE, design_sha256=design_sha), O["features"])
    print(f"Saved {len(members)} embeddings to {O['features']}")


# --------------------------------------------------------------------------------------------- train
def build_recipes(pool: list[int], U: pd.DataFrame, species_members: pd.DataFrame) -> dict[str, list[int]]:
    corpus = U.loc[U.role == "corpus_train", "sample_id"].astype(int).tolist()
    recipes = {"baseline": corpus}
    for s in pool:
        order = sorted(corpus, key=lambda sid: (R.stable_int("pairs-removal-v2", s, sid), sid))
        for arm in ARMS:
            rows = U[(U.role == "adapt") & (U.pool_location == s)] if arm == "swap" else \
                species_members[(species_members.source == s) & (species_members.arm == arm)]
            add = rows["sample_id"].astype(int).tolist()
            gone = set(order[:len(add)])
            recipes[f"{arm}_{s}"] = [i for i in corpus if i not in gone] + add
            if len(set(recipes[f"{arm}_{s}"])) != len(corpus):
                raise AssertionError(f"{arm}_{s} does not keep the training-set size")
    return recipes


def command_train(args: argparse.Namespace) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    O = paths(layout)
    out = O["results"]
    if (out / "predictions_ood.npz").exists():
        raise RuntimeError("These locations have already been scored. They are scored once.")
    design, members = load_ood_design(layout)
    pair, _, U, SM = load_designs(layout)
    files = [(S.pair_paths(layout), "design"), (K.control_paths(layout), "design"), (O, "design")]
    payloads = []
    for p, key in files:
        payloads.append(torch.load(p["features"], map_location="cpu", weights_only=False))
        if payloads[-1]["design_sha256"] != R.sha256_file(p[key]):
            raise RuntimeError(f"{p['features'].name} does not belong to its frozen design")
    lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
    rows = lambda ids: R.select_feature_rows([int(i) for i in ids], lookup, X, Y)

    pool = [int(x) for x in pair["pool"]]
    recipes = build_recipes(pool, U, SM)
    vx, vy = rows(U.loc[U.role == "corpus_val", "sample_id"])
    T = [t["location"] for t in design["targets"]]
    ev = {t: members[(members.location == t) & (members.role == "evaluation")] for t in T}
    ex = {t: rows(ev[t]["sample_id"])[0] for t in T}
    names = list(recipes)
    preds = {t: np.full((len(names), len(args.seeds), len(ev[t])), -1, dtype=np.int16) for t in T}
    log, start = [], time.time()
    for mi, name in enumerate(names):
        tx, ty = rows(recipes[name])
        for si, seed in enumerate(args.seeds):
            head, be, bl = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, args.batch_size, args.lr)
            log.append(dict(model=name, seed=int(seed), best_epoch=int(be), best_val_loss=float(bl), recipe_sha=R.sha256_ids(recipes[name])))
            for t in T:
                preds[t][mi, si] = R.predict_linear(head, ex[t])
        left = (time.time() - start) / (mi + 1) * (len(names) - mi - 1) / 60
        print(f"[{mi + 1}/{len(names)}] {name} val_loss={bl:.4f}  about {left:.0f} min left", flush=True)

    unit = lambda ids: (lambda m: m / np.linalg.norm(m))(rows(ids)[0].astype(np.float64).mean(0))
    src = np.stack([unit(U.loc[(U.role == "adapt") & (U.pool_location == s), "sample_id"]) for s in pool])
    tgt = np.stack([unit(members.loc[(members.location == t) & (members.role == "preview"), "sample_id"]) for t in T])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out / "heads_ood.csv", index=False)
    np.savez_compressed(out / "predictions_ood.npz", models=np.array(names), seeds=np.array(args.seeds), visual=src @ tgt.T,
                        **{f"pred_{t}": preds[t] for t in T}, **{f"y_{t}": ev[t]["y"].to_numpy(np.int16) for t in T},
                        **{f"seq_{t}": ev[t]["sequence"].to_numpy(np.int64) for t in T})
    print(f"Saved predictions to {out}")


# --------------------------------------------------------------------------------------------- analyze
def animal_groups(animals: dict[int, set[int]]) -> list[set[int]]:
    """Locations connected through shared animals form a group. Returns the locations of each group, largest first."""
    groups: list[set[int]] = []
    for s in animals:
        linked = [g for g in groups if any(animals[s] & animals[q] for q in g)]
        groups = [g for g in groups if g not in linked] + [set().union({s}, *linked)]
    return sorted(groups, key=lambda g: (-len(g), min(g)))


def command_analyze(args: argparse.Namespace) -> None:
    from scipy.stats import t as student

    layout = R.Layout(Path(args.task_root))
    O = paths(layout)
    out = O["results"]
    design, _ = load_ood_design(layout)
    pair, species, _, _ = load_designs(layout)
    pool, T = [int(x) for x in pair["pool"]], design["targets"]
    ns, nt = len(pool), len(T)
    z = np.load(out / "predictions_ood.npz")
    names = {str(x): i for i, x in enumerate(z["models"])}
    E = {a: np.full((ns, nt), np.nan) for a in ARMS}
    for j, t in enumerate(T):
        loc = t["location"]
        hits, tot = S.per_seq_counts(z[f"y_{loc}"], z[f"pred_{loc}"], z[f"seq_{loc}"], t["core_animals"])
        recall = S.macro_recall(hits, tot).mean(1)
        for a in ARMS:
            E[a][:, j] = [recall[names[f"{a}_{s}"]] - recall[names["baseline"]] for s in pool]

    animals = {d["location"]: set(d["adapt_labels"]) - {EMPTY} for d in pair["sites"]}
    shared = np.array([[bool(animals[s] & set(t["core_animals"])) for t in T] for s in pool])
    groups = animal_groups({s: animals[s] for s in pool})
    fauna = [set().union(*(animals[s] for s in g)) for g in groups]
    seen = np.array([[bool(f & set(t["preview_animals"])) for t in T] for f in fauna])  # group x target, from the previews
    main = seen[0]
    same_group = np.array([seen[[s in g for g in groups].index(True)] for s in pool])   # source x target
    info = {x["location"]: x for x in species["sources"]}
    clean = np.array([info[s]["n_burst_in_corpus"]["old_same"] / info[s]["n_matched"] <= MAX_SHARED_BURST for s in pool])
    visual = z["visual"]
    named = np.array([[np.mean([y in animals[s] for y in t["preview_animals"]]) for t in T] for s in pool])
    full = np.array([[np.mean([y in animals[s] for y in t["core_animals"]]) for t in T] for s in pool])

    rng = np.random.default_rng(0)
    draws = [(np.bincount(rng.integers(0, ns, ns), minlength=ns), np.bincount(rng.integers(0, nt, nt), minlength=nt))
             for _ in range(args.bootstrap)]

    def pairs(M, mask, level):
        """Mean over pairs with a two-way (source and target) cluster bootstrap interval."""
        V = np.where(mask, M, 0.0)
        reps = [ws @ V @ wt / (ws @ mask @ wt) for ws, wt in draws if ws @ mask @ wt]
        if not reps:
            return np.nan, np.nan, np.nan, "0 pairs"
        lo, hi = np.percentile(reps, [50 - level / 2, 50 + level / 2])
        return V.sum() / mask.sum(), lo, hi, f"{int(mask.sum())} pairs"

    def over_targets(x, level):
        half = student.ppf(0.5 + level / 200, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - half, x.mean() + half, f"{len(x)} targets"

    def pick(score):  # gain of the highest-scoring source; ties are averaged
        return np.array([E["swap"][score[:, j] >= score[:, j].max() - 1e-9, j].mean() for j in range(nt)])

    everything = np.ones((ns, nt), bool)
    random_source = E["swap"].mean(0)
    rule = pick(named)
    fixed = E["swap"][pool.index(BEST_SOURCE_BEFORE)]
    diff = E["new_site"] - E["old_same"]
    H1 = pairs(diff, shared & main, 97.5)
    choice = same_group.sum(0) >= 2  # targets with at least two sources of their animal group
    within = np.array([rule[j] - E["swap"][same_group[:, j], j].mean() if choice[j] else np.nan for j in range(nt)])[choice]
    without = [np.where(shared & main & (np.arange(nt) != j), diff, 0).sum() / (shared & main & (np.arange(nt) != j)).sum()
               for j in np.where(main)[0]]
    H2 = over_targets(rule - random_source, 97.5)
    cell = lambda k, v: f"| {k} | {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] | {v[3]} |"
    head = ["| Quantity | Mean [interval] | Over |", "|---|---|---|"]
    test = np.array([t["split"] == "test" for t in T])
    informative = named.max(0) > 0
    lines = ["# Validation on the official out-of-distribution locations", "",
             f"Design SHA-256: {R.sha256_file(O['design'])}. {nt} targets, {ns} sources.", "",
             "## Primary tests (97.5% intervals, because there are two)", "", *head,
             cell("H1: new_site - old_same, main animal group", H1),
             cell("H2: source chosen from five named photographs - random source", H2), "",
             f"Main animal group: {len(groups[0])} sources and {int(main.sum())} targets "
             f"({', '.join(str(t['location']) for t, m in zip(T, main) if m)}).",
             f"H1 with any one target left out: {min(without):+.4f} to {max(without):+.4f}.", "",
             "## Behind H1 (95% intervals; pairs that share an animal unless stated)", "", *head]
    for label, mask in (("main group", shared & main), ("other groups", shared & ~main), ("all targets", shared),
                        ("all targets, every pair", everything)):
        lines += [cell(f"{a}, {label}", pairs(E[a], mask, 95)) for a in ARMS]
        lines.append(cell(f"new_site - old_same, {label}", pairs(diff, mask, 95)))
    lines += [cell("new_site - old_same, main group, sources with few shared bursts", pairs(diff, shared & main & clean[:, None], 95)), "",
              "## Behind H2 (95% intervals)", "", *head,
              cell("random source", over_targets(random_source, 95)), cell("five named photographs", over_targets(rule, 95)),
              cell("five photographs, visual similarity only", over_targets(pick(visual), 95)),
              cell("all core animals of the target known", over_targets(pick(full), 95)),
              cell(f"always location {BEST_SOURCE_BEFORE}", over_targets(fixed, 95)),
              cell("best source in hindsight", over_targets(E["swap"].max(0), 95)),
              cell("five named photographs - random source of the same animal group", over_targets(within, 95)),
              cell("visual similarity - random", over_targets(pick(visual) - random_source, 95)),
              cell(f"five named photographs - always location {BEST_SOURCE_BEFORE}", over_targets(rule - fixed, 95))]
    for label, m in (("H2 in the main group", main), ("H2 in the other groups", ~main), ("H2 on split val", ~test),
                     ("H2 on split test", test), ("H2 where a source has a previewed animal", informative)):
        if m.sum() > 2:
            lines.append(cell(label, over_targets((rule - random_source)[m], 95)))
    lines += ["", "## Pre-specified reading", ""]
    for name, v, yes in (("H1", H1, "images from a new location beat old images of the same species in the main animal group"),
                         ("H2", H2, "five named photographs choose a better source than chance")):
        verdict = f"CONFIRMED: {yes}." if v[1] > 0 else ("REFUTED: the effect goes the other way." if v[2] < 0 else "NOT CONFIRMED: the interval includes zero.")
        lines.append(f"**{name} {verdict}**\n")
    if H2[1] > 0:
        lines.append("Limit of H2: " + ("the rule also beats a random source of the same animal group." if over_targets(within, 95)[1] > 0 else
                     "the rule finds a source with the right animals; it is not shown to choose among sources that share them.") + "\n")
    pd.DataFrame([dict(source=pool[i], target=T[j]["location"], split=T[j]["split"], shares_animal=bool(shared[i, j]),
                       main_group=bool(main[j]), same_group=bool(same_group[i, j]),
                       few_shared_bursts=bool(clean[i]), named_score=named[i, j], full_score=full[i, j], visual=visual[i, j],
                       **{a: E[a][i, j] for a in ARMS}) for i in range(ns) for j in range(nt)]).to_csv(out / "ood_effects.csv", index=False)
    (out / "ood_report.md").write_text("\n".join(lines), encoding="utf-8")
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
    p.add_argument("--workers", type=int, default=12)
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
