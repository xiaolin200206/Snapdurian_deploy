"""Does an archive that shows an animal at few places gain more from a new place? (see PLACES_TEST_PLAN.md)

The number of archive images per animal is fixed (30 images, two from each of 15 bursts). Only the places change:
  few    30 images from 3 places
  many   30 images from as many places as possible, those 3 included
Both archives then receive the same 12 images per animal (two from each of 6 bursts), in one of two ways:
  new    from one place that is in neither archive
  same   from the 3 places that both archives have
Everything else in the 12,000-image archive is identical. Recall is scored at locations that no archive contains.

Commands (commit design_places/ and the plan before `train`):
  python iwildcam_places_test.py prepare|extract|train|analyze --task-root "$TASK_ROOT"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_ood_validation as V
import iwildcam_replication as R
import iwildcam_sitepairs as S
import iwildcam_species_control as K

TAG = "places-test-v2"
FEW, PER_PLACE, EXTRA, PER_BURST = 3, 5, 2, 2  # places, bursts per place, more bursts per place to add, images per burst
RICH, N_BURSTS, N_ADD_BURSTS = PER_PLACE + EXTRA, FEW * PER_PLACE, FEW * EXTRA
MIN_PLACES, MIN_TARGETS, EVAL_IMAGES, EVAL_BURSTS, MAX_EVAL = 7, 2, 20, 3, 200
ARCHIVE_SIZE, N_SPLITS, N_CANDIDATE_SPLITS, N_REPLICATES, N_CHECK = 12000, 4, 400, 6, 64
VARIANTS = ("few", "many")
SMALL = 0.01  # a smaller advantage is reported but called too small to matter


def paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_places"
    return {"dir": d, "design": d / "design_places.json", "members": d / "members_places.csv",
            "images": d / "images_places.csv", "sha": d / "DESIGN_PLACES_SHA256.txt",
            "features": layout.features_dir / "resnet50_imagenet_v2_448_places.pt",
            "results": layout.root / "results_places"}


def load_design(layout: R.Layout) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    D = paths(layout)
    design = json.loads(D["design"].read_text("utf-8"))
    for key, file in (("members_sha256", D["members"]), ("images_sha256", D["images"]),
                      ("pair_design_sha256", S.pair_paths(layout)["design"]), ("ood_design_sha256", V.paths(layout)["design"])):
        if design[key] != R.sha256_file(file):
            raise RuntimeError(f"{file.name} was changed after the design was frozen")
    return design, pd.read_csv(D["members"]), pd.read_csv(D["images"])


# --------------------------------------------------------------------------------------------- prepare
def round_robin(lists: list[list[int]], n: int) -> list[tuple[int, int]]:
    """Take one item from each list in turn until n are taken. Returns (list index, item)."""
    out, r = [], 0
    while len(out) < n and any(r < len(x) for x in lists):
        out += [(i, x[r]) for i, x in enumerate(lists) if r < len(x)]
        r += 1
    return out[:n]


def command_prepare(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    if D["design"].exists() and not args.force:
        print(f"Frozen design exists ({R.sha256_file(D['design'])}); keeping it.")
        return
    pair, _, U, _ = V.load_designs(layout)
    _, ood = V.load_ood_design(layout)
    if R.sha256_file(layout.metadata) != pair["metadata_sha256"]:
        raise RuntimeError("metadata.csv differs from the one used for the pair design")
    cols = ["sample_id", "filename", "y", "location", "sequence"]
    df = R.read_metadata(layout)
    old = df[df["split"].isin(R.ID_SPLITS) & ~df["location"].isin(set(pair["pool"]))]
    old = old[~old["sequence"].map(lambda q: R.stable_int("corpus-sequence-split-v1", int(q), modulo=10) == 0)][cols]
    outside = pd.concat([U[U.role.isin(["adapt", "evaluation"])][cols], ood[cols]]).drop_duplicates("sample_id")
    if set(old["location"]) & set(outside["location"]):
        raise AssertionError("Old and outside locations overlap")

    # two photographs from every burst that has them, for every animal and place
    def bursts(frame: pd.DataFrame) -> dict[tuple[int, int], list[tuple[int, ...]]]:
        out: dict[tuple[int, int], list[tuple[int, ...]]] = {}
        for (y, p, _), g in R.deterministic_sort(frame[frame.y != 0], f"{TAG}|burst").groupby(["y", "location", "sequence"]):
            if len(g) >= PER_BURST:
                out.setdefault((int(y), int(p)), []).append(tuple(int(i) for i in g["sample_id"].head(PER_BURST)))
        return out
    B_old, B_out = bursts(old), bursts(outside)
    places, rich, fresh, targets = {}, {}, {}, {}
    for (y, p), b in B_old.items():
        places.setdefault(y, set()).add(p)
        rich.setdefault(y, set()).update({p} if len(b) >= RICH else ())
    for (y, p), b in [*B_old.items(), *B_out.items()]:  # places that can supply the images of a new place
        fresh.setdefault(y, set()).update({p} if len(b) >= N_ADD_BURSTS else ())
    for (y, p), g in old[old.y != 0].groupby(["y", "location"]):
        if len(g) >= EVAL_IMAGES and g["sequence"].nunique() >= EVAL_BURSTS:
            targets.setdefault(int(y), set()).add(int(p))
    locations = sorted(int(x) for x in old["location"].unique())
    animals = sorted(y for y in places if len(rich[y]) >= 2 * FEW and len(places[y]) >= 2 * MIN_PLACES)

    def testable(archive: set[int]) -> list[int]:
        return [y for y in animals if len(rich[y] & archive) >= FEW and len(places[y] & archive) >= MIN_PLACES
                and len(targets.get(y, set()) - archive) >= MIN_TARGETS and len(fresh[y] - archive) >= 2]
    halves = [{p for p in locations if R.stable_int(TAG, "split", j, p, modulo=2) == 0} for j in range(N_CANDIDATE_SPLITS)]
    scored = sorted(range(N_CANDIDATE_SPLITS), key=lambda j: (
        -len(testable(halves[j])) - len(testable(set(locations) - halves[j])), j))[:N_SPLITS]
    draws = [(j, side, halves[j] if side == 0 else set(locations) - halves[j]) for j in scored for side in (0, 1)]
    print(f"{len(animals)} animals qualify: {animals}")

    members, info = [], []
    add = lambda d, role, y, k, ids: members.extend((d, role, y, k, int(i)) for i in ids)
    flat = lambda chosen: [i for burst in chosen for i in burst]
    n_archive, n_add = N_BURSTS * PER_BURST, N_ADD_BURSTS * PER_BURST
    where = pd.concat([old, outside]).drop_duplicates("sample_id").set_index("sample_id")
    val = U[U.role == "corpus_val"]
    h = lambda *a: R.stable_int(TAG, *a)

    def archives(d: int, y: int, archive: set[int]):
        """The three places of the narrow archive, the bursts of every place in order, and the wide archive."""
        order = sorted(places[y] & archive, key=lambda p: (h("place", d, y, p), p))
        L = {p: sorted(B_old[(y, p)], key=lambda i: (h("order", d, i), i)) for p in order}
        few_places = [p for p in order if p in rich[y]][:FEW]
        order = few_places + [p for p in order if p not in few_places]  # the wide archive has the narrow one's places
        return few_places, L, round_robin([L[p] for p in order], N_BURSTS)

    for d, (j, side, archive) in enumerate(draws):
        chosen = {y: archives(d, y, archive) for y in testable(archive)}
        # a wide archive that is still filled mostly from the three places would not be a contrast
        tested = [y for y, (_, _, many) in chosen.items() if sum(q < FEW for q, _ in many) <= N_BURSTS / 2]
        rows = []
        for y in tested:
            few_places, L, many = chosen[y]
            add(d, "few", y, -1, flat(b for p in few_places for b in L[p][:PER_PLACE]))
            add(d, "many", y, -1, flat(b for _, b in many))
            candidates = sorted(fresh[y] - archive, key=lambda p: (h("new", d, y, p), p))
            for k in range(N_REPLICATES):
                again = lambda ids: sorted(ids, key=lambda i: (h("same", d, k, i), i))
                add(d, "same", y, k, flat(b for p in few_places for b in again(L[p][PER_PLACE:])[:EXTRA]))
                p = candidates[k % len(candidates)]
                add(d, "new", y, k, flat(again(B_old.get((y, p)) or B_out[(y, p)])[:N_ADD_BURSTS]))
            goals = sorted(targets[y] - archive)
            for t in goals:
                add(d, "eval", y, -1, R.deterministic_sort(old[(old.location == t) & (old.y == y)], f"{TAG}|eval").head(MAX_EVAL)["sample_id"])
            rows.append(dict(animal=y, few_places=few_places, n_many_places=len({q for q, _ in many}),
                             n_bursts_from_few_places=sum(q < FEW for q, _ in many), n_targets=len(goals),
                             new_places=[candidates[k % len(candidates)] for k in range(N_REPLICATES)]))
        base = old[old.location.isin(archive) & ~old.y.isin(tested)]
        n = ARCHIVE_SIZE - n_archive * len(tested)
        if len(base) < n:
            raise RuntimeError(f"Draw {d}: only {len(base)} other images in the archive half, {n} needed")
        add(d, "common", -1, -1, R.deterministic_sort(base, f"{TAG}|common|{d}").head(n)["sample_id"])
        add(d, "val", -1, -1, val[val.location.isin(archive)]["sample_id"])
        info.append(dict(draw=d, split=j, side=side, n_archive_locations=len(archive), animals=rows))
        print(f"  draw {d}: {len(tested)} animals; places in the wide archive "
              f"{[r['n_many_places'] for r in rows]}, bursts from the three narrow places "
              f"{[r['n_bursts_from_few_places'] for r in rows]}; targets {[r['n_targets'] for r in rows]}")

    M = pd.DataFrame(members, columns=["draw", "role", "animal", "replicate", "sample_id"])
    # checks: sizes, one image per burst, places, and no archive or added place among the targets it is scored on
    loc, seq = where["location"], where["sequence"]
    for (d, y), g in M[M.animal >= 0].groupby(["draw", "animal"]):
        few, many = g[g.role == "few"].sample_id, g[g.role == "many"].sample_id
        distinct = lambda ids: len(set(zip(loc[ids], seq[ids])))
        ok = len(set(few)) == len(set(many)) == n_archive and distinct(few) == distinct(many) == N_BURSTS
        ok &= loc[few].nunique() == FEW and loc[many].nunique() >= MIN_PLACES and set(loc[few]) <= set(loc[many])
        for k in range(N_REPLICATES):
            same, new = (g[(g.role == r) & (g.replicate == k)].sample_id for r in ("same", "new"))
            ok &= len(set(same)) == len(set(new)) == n_add and distinct(same) == distinct(new) == N_ADD_BURSTS
            ok &= set(loc[same]) == set(loc[few]) and not set(seq[same]) & (set(seq[few]) | set(seq[many]))
            ok &= loc[new].nunique() == 1 and not set(loc[new]) & draws[d][2]
        ok &= not set(loc[g[g.role == "eval"].sample_id]) & draws[d][2]
        if not ok:
            raise AssertionError(f"Draw {d}, animal {y}: the selection breaks a rule of the design")
    images = pd.concat([old, outside, val[cols]]).drop_duplicates("sample_id")
    images = images[images.sample_id.isin(set(M.sample_id))].sort_values("sample_id")[cols]
    D["dir"].mkdir(parents=True, exist_ok=True)
    M.to_csv(D["members"], index=False)
    images.to_csv(D["images"], index=False)
    D["design"].write_text(json.dumps(dict(
        design_version=TAG, draws=info, n_archive=n_archive, n_add=n_add, few=FEW, rich_bursts=RICH, images_per_burst=PER_BURST, archive_size=ARCHIVE_SIZE,
        n_replicates=N_REPLICATES, seeds=[0, 1, 2], min_places=MIN_PLACES, eval_images=EVAL_IMAGES, eval_bursts=EVAL_BURSTS,
        max_eval=MAX_EVAL, members_sha256=R.sha256_file(D["members"]), images_sha256=R.sha256_file(D["images"]),
        pair_design_sha256=R.sha256_file(S.pair_paths(layout)["design"]), ood_design_sha256=R.sha256_file(V.paths(layout)["design"]),
        selection_uses_model_results=False), indent=1, sort_keys=True), encoding="utf-8")
    digest = R.sha256_file(D["design"])
    D["sha"].write_text(f"{digest}  design_places.json\n", encoding="utf-8")
    E = M[M.role == "eval"]
    print(f"{E.animal.nunique()} animals ({sorted(E.animal.unique().tolist())}), {loc[E.sample_id].nunique()} target locations, "
          f"{len(images)} images\nDesign SHA-256: {digest}")
    print("Commit design_places/ and PLACES_TEST_PLAN.md before running train.")


# --------------------------------------------------------------------------------------------- extract
def known_features(layout: R.Layout) -> list[dict]:
    import torch
    out = []
    for p in (S.pair_paths(layout), K.control_paths(layout), V.paths(layout)):
        q = torch.load(p["features"], map_location="cpu", weights_only=False)
        if q["design_sha256"] != R.sha256_file(p["design"]):
            raise RuntimeError(f"{p['features'].name} does not belong to its frozen design")
        out.append(q)
    return out


def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    _, _, images = load_design(layout)
    design_sha = R.sha256_file(D["design"])
    if D["features"].exists() and not args.force:
        if torch.load(D["features"], map_location="cpu", weights_only=False).get("design_sha256") == design_sha:
            print("Features already extracted for this design.")
            return
    payloads = known_features(layout)
    have = set(int(i) for q in payloads for i in q["sample_ids"].tolist())
    new = images[~images.sample_id.isin(have)]
    check = R.deterministic_sort(images[images.sample_id.isin(have)], f"{TAG}|check").head(N_CHECK)
    todo = pd.concat([check, new])
    missing = [f for f in todo["filename"] if not (layout.data_dir / "train" / str(f)).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not on disk, for example {missing[0]}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    print(f"Extracting {len(new)} new images and {len(check)} check images.")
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
    lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
    a = R.select_feature_rows(check["sample_id"].astype(int).tolist(), lookup, X, Y)[0].astype(np.float64)
    b = x[:len(check)].numpy().astype(np.float64)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"Agreement with the existing features: lowest cosine {cosine.min():.5f}")
    if cosine.min() < 0.995:
        raise RuntimeError("This machine does not reproduce the existing features. Nothing was saved.")
    k = len(check)
    torch.save(dict(features=x[k:], labels=y[k:], sample_ids=ids[k:], backbone="torchvision-resnet50-IMAGENET1K_V2",
                    image_size=R.IMAGE_SIZE, design_sha256=design_sha), D["features"])
    print(f"Saved {len(new)} embeddings to {D['features']}")


# --------------------------------------------------------------------------------------------- train
def draw_recipes(M: pd.DataFrame, d: int) -> dict[str, list[int]]:
    g = M[M.draw == d]
    get = lambda role, k=-1: g[(g.role == role) & (g.replicate == k)]["sample_id"].astype(int).tolist()
    common = get("common")
    recipes = {}
    for v in VARIANTS:
        archive = get(v)
        recipes[f"{v}|base"] = common + archive
        for k in range(N_REPLICATES):
            order = sorted(common, key=lambda i: (R.stable_int(TAG, "removal", d, k, i), i))
            for arm, added in (("new", get("new", k)), ("same", get("same", k))):
                gone = set(order[:len(added)])  # the same common images leave in all four cells
                recipes[f"{v}|{arm}|{k}"] = [i for i in common if i not in gone] + archive + added
    if any(len(set(r)) != ARCHIVE_SIZE for r in recipes.values()):
        raise AssertionError(f"Draw {d}: a recipe does not keep the archive size")
    return recipes


def command_train(args: argparse.Namespace) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    out = D["results"]
    if (out / "predictions_places.npz").exists():
        raise RuntimeError("This test has already been run. It is run once.")
    design, M, _ = load_design(layout)
    extra = torch.load(D["features"], map_location="cpu", weights_only=False)
    if extra["design_sha256"] != R.sha256_file(D["design"]):
        raise RuntimeError("The feature file does not belong to the frozen design")
    payloads = known_features(layout) + [extra]
    lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
    rows = lambda ids: R.select_feature_rows([int(i) for i in ids], lookup, X, Y)
    saved, log, start, done = {}, [], time.time(), 0
    total = len(design["draws"]) * len(VARIANTS) * (1 + 2 * N_REPLICATES)
    for d in range(len(design["draws"])):
        recipes = draw_recipes(M, d)
        vx, vy = rows(M[(M.draw == d) & (M.role == "val")]["sample_id"])
        ex = rows(M[(M.draw == d) & (M.role == "eval")]["sample_id"])[0]
        preds = np.full((len(recipes), len(args.seeds), len(ex)), -1, dtype=np.int16)
        for mi, (name, ids) in enumerate(recipes.items()):
            tx, ty = rows(ids)
            for si, seed in enumerate(args.seeds):
                head, be, bl = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, args.batch_size, args.lr)
                preds[mi, si] = R.predict_linear(head, ex)
                log.append(dict(draw=d, model=name, seed=int(seed), best_epoch=int(be), best_val_loss=float(bl), recipe_sha=R.sha256_ids(ids)))
            done += 1
            print(f"[{done}/{total}] draw {d} {name} val_loss={bl:.4f}  about {(time.time() - start) / done * (total - done) / 60:.0f} min left", flush=True)
        saved[f"models_{d}"], saved[f"pred_{d}"] = np.array(list(recipes)), preds
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out / "heads_places.csv", index=False)
    np.savez_compressed(out / "predictions_places.npz", seeds=np.array(args.seeds), **saved)
    print(f"Saved predictions to {out}")


# --------------------------------------------------------------------------------------------- analyze
def command_analyze(args: argparse.Namespace) -> None:
    from scipy.stats import t as student

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    out = D["results"]
    design, M, images = load_design(layout)
    loc = images.set_index("sample_id")["location"]
    z = np.load(out / "predictions_places.npz")
    rows = []
    for info in design["draws"]:
        d = info["draw"]
        e = M[(M.draw == d) & (M.role == "eval")]
        animal, place = e["animal"].to_numpy(), loc[e["sample_id"]].to_numpy()
        names = {str(m): i for i, m in enumerate(z[f"models_{d}"])}
        hit = (z[f"pred_{d}"] == animal).mean(1)  # share of seeds that name the animal, recipe x image
        cell = {(int(y), int(t)): hit[:, (animal == y) & (place == t)].mean(1) for y, t in set(zip(animal, place))}
        new_places = {a["animal"]: a["new_places"] for a in info["animals"]}
        for k in range(N_REPLICATES):
            used = {p[k] for p in new_places.values()}  # places that supply images in this replicate are not scored
            for (y, t), r in cell.items():
                if t not in used:
                    rows.append(dict(draw=d, replicate=k, animal=y, target=t, new_place=new_places[y][k],
                                     **{f"{v}_base": r[names[f"{v}|base"]] for v in VARIANTS},
                                     **{f"{v}_{arm}": r[names[f"{v}|{arm}|{k}"]] for v in VARIANTS for arm in ("new", "same")}))
    T = pd.DataFrame(rows)
    T.to_csv(out / "places_rows.csv", index=False)
    for v in VARIANTS:
        T[f"{v}: new place"] = T[f"{v}_new"] - T[f"{v}_base"]
        T[f"{v}: same places"] = T[f"{v}_same"] - T[f"{v}_base"]
        T[f"{v}: new - same"] = T[f"{v}_new"] - T[f"{v}_same"]
    T["H3b"] = T["few: new - same"] - T["many: new - same"]
    T["new place, few - many"] = T["few: new place"] - T["many: new place"]
    T["wide - narrow archive"] = T["many_base"] - T["few_base"]

    animals, sites = sorted(T.animal.unique()), sorted(T.target.unique())
    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(sites), np.ones(len(sites)) / len(sites), args.bootstrap)

    def estimate(column: str, level: float):
        """Each animal counts once. Student's t interval over animals, and a bootstrap over target locations."""
        cells = T.groupby(["animal", "target"])[column].agg(["sum", "size"])
        s = cells["sum"].unstack(fill_value=0).reindex(index=animals, columns=sites, fill_value=0).to_numpy()
        n = cells["size"].unstack(fill_value=0).reindex(index=animals, columns=sites, fill_value=0).to_numpy()
        x = s.sum(1) / n.sum(1)
        half = student.ppf(0.5 + level / 200, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = np.nanmean((weights @ s.T) / (weights @ n.T), axis=1)
        lo, hi = np.percentile(reps, [50 - level / 2, 50 + level / 2])
        return x.mean(), x.mean() - half, x.mean() + half, lo, hi, x

    line = lambda k, v: f"| {k} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |"
    head = ["| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |", "|---|---|---|---|---|"]
    H = {"H3a": estimate("few: new - same", 97.5), "H3b": estimate("H3b", 97.5)}
    lines = ["# Few places against many places: results", "", f"Design SHA-256: {R.sha256_file(D['design'])}. "
             f"{len(animals)} animals, {len(sites)} target locations, {len(design['draws'])} archives of each kind; "
             f"{design['n_archive']} images per animal, {design['n_add']} added.", "",
             "## Primary tests (97.5% intervals; both must lie above zero)", "", *head,
             line("H3a: narrow archive, new place - same places", H["H3a"]),
             line("H3b: that advantage, narrow - wide archive", H["H3b"]), "", "## Behind them (95% intervals)", "", *head]
    for label, column in (("narrow archive (3 places) + images from a new place", "few: new place"),
                          ("narrow archive + images from its places", "few: same places"),
                          ("wide archive + the same images from a new place", "many: new place"),
                          ("wide archive + the same images from those 3 places", "many: same places"),
                          ("wide archive, new place - same places", "many: new - same"),
                          ("gain from a new place, narrow - wide archive", "new place, few - many"),
                          ("recall before adding, wide - narrow archive", "wide - narrow archive")):
        lines.append(line(label, estimate(column, 95)))
    lines += ["", f"Recall before adding: narrow {T.groupby('animal')['few_base'].mean().mean():.3f}, wide {T.groupby('animal')['many_base'].mean().mean():.3f}."]
    for name in H:
        x = H[name][5]
        lines.append(f"{name} with any one animal left out: {min(np.delete(x, i).mean() for i in range(len(x))):+.4f} to {max(np.delete(x, i).mean() for i in range(len(x))):+.4f}.")
    wide = {a["animal"]: [] for i in design["draws"] for a in i["animals"]}
    for i in design["draws"]:
        for a in i["animals"]:
            wide[a["animal"]].append(a["n_many_places"])
    lines += ["", "## By animal", "", "| Animal | Places, wide archive | Targets | Narrow: new | Narrow: same | Wide: new | Wide: same | H3a | H3b |", "|" + "---|" * 9]
    for y, g in T.groupby("animal"):
        lines.append(f"| {y} | {np.mean(wide[y]):.0f} | {g.target.nunique()} | " + " | ".join(f"{g[c].mean():+.3f}" for c in (
            "few: new place", "few: same places", "many: new place", "many: same places", "few: new - same", "H3b")) + " |")
    lines += ["", "## Pre-specified reading", ""]
    for name, yes in (("H3a", "when the archive shows an animal at three places, a new place is worth more than more images from those places"),
                      ("H3b", "this advantage is larger for the narrow archive than for the wide one, at equal image counts")):
        v = H[name]
        verdict = f"CONFIRMED: {yes}." if min(v[1], v[3]) > 0 else ("REFUTED: the effect goes the other way." if max(v[2], v[4]) < 0 else "NOT CONFIRMED: an interval includes zero.")
        if verdict.startswith("CONFIRMED") and v[0] < SMALL:
            verdict += f" But the estimate is below {SMALL}, too small to matter in practice."
        lines.append(f"**{name} {verdict}**\n")
    (out / "places_report.md").write_text("\n".join(lines), encoding="utf-8")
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
    p.add_argument("--bootstrap", type=int, default=5000)
    p.set_defaults(func=command_analyze)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
