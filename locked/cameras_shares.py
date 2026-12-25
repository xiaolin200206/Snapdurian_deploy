"""Camera traps: archives of unequal shares (PLAN.md, part 2). Every predicted value stands in predictions.csv, which was committed before the run.

The archive has 30 images of each animal (15 bursts, two images each) from the same three places in two ways:
  graded   9, 4 and 2 bursts          equal   5, 5 and 5 bursts
The graded archive then receives 6 more bursts (12 images) of each animal: from a new place, from the place with 9 bursts, or from the place with 2.
Draws, halves, targets, validation images and all other images are those of the narrow and wide archives (design_places/).

  python cameras_shares.py prepare|extract|train|analyze --task-root "$TASK_ROOT"

It needs the scripts in iwildcam/code on the Python path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iwildcam" / "code"))
import iwildcam_places_test as P
import iwildcam_replication as R
import iwildcam_sitepairs as S

TAG = "locked-cameras-v1"
GRADED, EQUAL, N_VISIT, PER_BURST, N_REPLICATES = (9, 4, 2), (5, 5, 5), 6, 2, 6
ARMS = ("new", "large", "small")


def paths(layout: R.Layout) -> dict[str, Path]:
    d = HERE / "cameras"
    return {"dir": d, "design": d / "design.json", "members": d / "members.csv", "images": d / "images.csv", "results": layout.root / "results_locked_cameras",
            "resnet50": layout.features_dir / "locked_resnet50_448.pt", "vit": layout.features_dir / "locked_vit_b16_swag_224.pt"}


def load(layout: R.Layout):
    D = paths(layout)
    design = json.loads(D["design"].read_text("utf-8"))
    if design["members_sha256"] != R.sha256_file(D["members"]) or design["places_design_sha256"] != R.sha256_file(P.paths(layout)["design"]):
        raise RuntimeError("The lists were changed after the design was frozen")
    return design, pd.read_csv(D["members"]), pd.read_csv(P.paths(layout)["members"])


# --------------------------------------------------------------------------------------------- prepare (metadata only)
def command_prepare(args) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    if D["design"].exists():
        print(f"Frozen design exists ({R.sha256_file(D['design'])}); keeping it.")
        return
    places_design, _, _ = P.load_design(layout)
    pair = json.loads(S.pair_paths(layout)["design"].read_text("utf-8"))
    df = R.read_metadata(layout)
    cols = ["sample_id", "filename", "y", "location", "sequence"]
    old = df[df["split"].isin(R.ID_SPLITS) & ~df["location"].isin(set(pair["pool"]))]
    old = old[~old["sequence"].map(lambda q: R.stable_int("corpus-sequence-split-v1", int(q), modulo=10) == 0)][cols]
    animals = sorted({a["animal"] for d in places_design["draws"] for a in d["animals"]})
    B: dict[tuple[int, int], list[tuple[int, ...]]] = {}
    for (y, p, _), g in R.deterministic_sort(old[old.y.isin(animals)], f"{TAG}|burst").groupby(["y", "location", "sequence"]):
        if len(g) >= PER_BURST:
            B.setdefault((int(y), int(p)), []).append(tuple(int(i) for i in g["sample_id"].head(PER_BURST)))
    h = lambda *a: R.stable_int(TAG, *a)
    flat = lambda bursts: [i for b in bursts for i in b]
    locations, members, info = sorted(int(x) for x in old["location"].unique()), [], []
    for q in places_design["draws"]:
        d = q["draw"]
        half = {p for p in locations if R.stable_int(P.TAG, "split", q["split"], p, modulo=2) == 0}
        archive, rows = (half if q["side"] == 0 else set(locations) - half), []
        for y in (a["animal"] for a in q["animals"]):
            L = {p: sorted(b, key=lambda i: (h("order", d, i), i)) for (a, p), b in B.items() if a == y}
            inside = sorted((p for p in L if p in archive), key=lambda p: (h("place", d, y, p), p))
            fresh = sorted((p for p in L if p not in archive and len(L[p]) >= N_VISIT), key=lambda p: (h("new", d, y, p), p))
            chosen = None
            for large in (p for p in inside if len(L[p]) >= GRADED[0] + N_VISIT):
                for small in (p for p in inside if p != large and len(L[p]) >= GRADED[2] + N_VISIT):
                    middle = [p for p in inside if p not in (large, small) and len(L[p]) >= EQUAL[1]]
                    if middle:
                        chosen = (large, middle[0], small)
                        break
                if chosen:
                    break
            scored = chosen is not None and len(fresh) > 0
            if not scored:  # this animal is not scored in this draw; its images of the narrow archive keep the class counts equal
                rows.append(dict(animal=y, scored=False))
                continue
            for role, shares in (("graded", GRADED), ("equal", EQUAL)):
                members += [(d, role, y, -1, i) for p, n in zip(chosen, shares) for i in flat(L[p][:n])]
            for k in range(N_REPLICATES):
                pick = lambda p, skip: flat(sorted(L[p][skip:], key=lambda b: (h("visit", d, k, b), b))[:N_VISIT])
                members += [(d, "new", y, k, i) for i in pick(fresh[k % len(fresh)], 0)]
                members += [(d, "large", y, k, i) for i in pick(chosen[0], GRADED[0])]
                members += [(d, "small", y, k, i) for i in pick(chosen[2], GRADED[2])]
            rows.append(dict(animal=y, scored=True, places=list(chosen), new_places=[fresh[k % len(fresh)] for k in range(N_REPLICATES)]))
        info.append(dict(draw=d, animals=rows))
    M = pd.DataFrame(members, columns=["draw", "role", "animal", "replicate", "sample_id"])
    where = old.set_index("sample_id")
    M["place"], M["burst"] = where.loc[M.sample_id, "location"].to_numpy(), where.loc[M.sample_id, "sequence"].to_numpy()
    for (d, y), g in M.groupby(["draw", "animal"]):  # the rules of the design
        counts = lambda x: tuple(sorted((x.drop_duplicates("burst").groupby("place").size()), reverse=True))
        a, e = g[g.role == "graded"], g[g.role == "equal"]
        ok = counts(a) == GRADED and counts(e) == EQUAL and len(a) == len(e) == 30 and a.sample_id.is_unique and set(a.place) == set(e.place)
        by = a.drop_duplicates("burst").groupby("place").size()
        for k in range(N_REPLICATES):
            v = {r: g[(g.role == r) & (g.replicate == k)] for r in ARMS}
            ok &= all(len(x) == 12 and x.sample_id.is_unique and x.place.nunique() == 1 and x.burst.nunique() == N_VISIT and not set(x.burst) & set(a.burst) for x in v.values())
            ok &= by[v["large"].place.iloc[0]] == GRADED[0] and by[v["small"].place.iloc[0]] == GRADED[2] and v["new"].place.iloc[0] not in set(a.place)
        if not ok:
            raise AssertionError(f"Draw {d}, animal {y}: the selection breaks a rule")
    D["dir"].mkdir(parents=True, exist_ok=True)
    M.drop(columns=["place", "burst"]).to_csv(D["members"], index=False, lineterminator="\n")
    old[old.sample_id.isin(set(M.sample_id))].sort_values("sample_id").to_csv(D["images"], index=False, lineterminator="\n")
    D["design"].write_text(json.dumps(dict(version=TAG, draws=info, graded=GRADED, equal=EQUAL, n_visit_bursts=N_VISIT, images_per_burst=PER_BURST, n_replicates=N_REPLICATES, seeds=[0, 1, 2],
        members_sha256=R.sha256_file(D["members"]), images_sha256=R.sha256_file(D["images"]), places_design_sha256=R.sha256_file(P.paths(layout)["design"])), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (D["dir"] / "DESIGN_SHA256.txt").write_text(f"{R.sha256_file(D['design'])}  design.json\n", encoding="utf-8")
    n = pd.Series([a["animal"] for i in info for a in i["animals"] if a["scored"]]).value_counts().sort_index()
    print(f"Draws in which each animal is scored: {n.to_dict()}\n{M.sample_id.nunique()} images\nDesign SHA-256: {R.sha256_file(D['design'])}")


# --------------------------------------------------------------------------------------------- recipes
def recipes(M: pd.DataFrame, PM: pd.DataFrame, design: dict, d: int) -> dict[str, list[int]]:
    """Training images of the 20 models of one draw. Animals that are not scored keep the images of the narrow archive, and nothing is added for them."""
    g, q = M[M.draw == d], PM[PM.draw == d]
    skip = [a["animal"] for i in design["draws"] if i["draw"] == d for a in i["animals"] if not a["scored"]]
    common = q[q.role == "common"].sample_id.astype(int).tolist()
    rest = q[(q.role == "few") & q.animal.isin(skip)].sample_id.astype(int).tolist()
    get = lambda role, k=-1: g[(g.role == role) & (g.replicate == k)].sample_id.astype(int).tolist()
    out = {"graded": common + rest + get("graded"), "equal": common + rest + get("equal")}
    for k in range(N_REPLICATES):
        order = sorted(common, key=lambda i: (R.stable_int(TAG, "removal", d, k, i), i))
        for arm in ARMS:
            added = get(arm, k)
            gone = set(order[:len(added)])  # the same common images leave in all arms
            out[f"{arm}|{k}"] = [i for i in common if i not in gone] + rest + get("graded") + added
    if {len(set(r)) for r in out.values()} != {P.ARCHIVE_SIZE}:
        raise AssertionError(f"Draw {d}: a recipe does not keep the archive size")
    return out


def needed(design, M, PM) -> list[int]:
    ids = set(PM[PM.role.isin(["common", "val", "eval", "few"])].sample_id.astype(int)) | set(M.sample_id.astype(int))
    return sorted(ids)


# --------------------------------------------------------------------------------------------- extract
def command_extract(args) -> None:
    import torch
    from torchvision import transforms
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16
    import iwildcam_overnight as N

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    design, M, PM = load(layout)
    frame = R.read_metadata(layout).set_index("sample_id", drop=False)
    small = transforms.Compose([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    layout.features_dir.mkdir(parents=True, exist_ok=True)
    for name in ("resnet50", "vit"):
        if D[name].exists():
            print(f"{name}: features are there.")
            continue
        old = [f for f in sorted(layout.features_dir.glob("*.pt")) if ("vit" in f.name) == (name == "vit") and ("448" in f.name or name == "vit") and not f.name.startswith("locked")]
        have, parts = set(), []
        for f in old:  # features of the earlier tests, made by the same code
            q = torch.load(f, map_location="cpu", weights_only=False)
            if q["features"].shape[1] == (768 if name == "vit" else 2048):
                parts.append({k: q[k] for k in ("features", "labels", "sample_ids")})
                have |= {int(i) for i in q["sample_ids"].tolist()}
        want = needed(design, M, PM)
        todo = [i for i in want if i not in have]
        known = [i for i in want if i in have]
        check = sorted(known, key=lambda i: R.stable_int(TAG, "check", i))[:64]
        print(f"{name}: {len(known)} images have features, extracting {len(todo)}.", flush=True)
        if name == "vit":
            model, t = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1), small
            model.heads = torch.nn.Identity()
        else:
            model, t = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2), R.eval_transform()
            model.fc = torch.nn.Identity()
        new = N.embed(model, frame.loc[check + todo], layout, t, args.workers)
        lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in parts] + [new[k][len(check):]]) for k in ("features", "labels", "sample_ids")})
        if check:
            a, b = R.select_feature_rows(check, lookup, X, Y)[0].astype(np.float64), new["features"][:len(check)].numpy().astype(np.float64)
            cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            print(f"  agreement with the earlier features: lowest cosine {cosine.min():.5f}")
            if cosine.min() < 0.995:
                raise RuntimeError("This machine does not reproduce the earlier features. Nothing was saved.")
        x, y = R.select_feature_rows(want, lookup, X, Y)
        torch.save(dict(features=torch.from_numpy(x), labels=torch.from_numpy(y), sample_ids=torch.tensor(want), design_sha256=R.sha256_file(D["design"])), D[name])
    print("=== CAMERA FEATURES DONE ===")


# --------------------------------------------------------------------------------------------- train
def command_train(args) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    design, M, PM = load(layout)
    D["results"].mkdir(parents=True, exist_ok=True)
    for name in ("resnet50", "vit"):
        out = D["results"] / f"predictions_{name}.npz"
        if out.exists():
            print(f"{name}: this test has already been run. It is run once.")
            continue
        q = torch.load(D[name], map_location="cpu", weights_only=False)
        if q["design_sha256"] != R.sha256_file(D["design"]):
            raise RuntimeError("The feature file does not belong to the frozen design")
        lookup, X, Y = R.feature_lookup(q)
        rows = lambda ids: R.select_feature_rows([int(i) for i in ids], lookup, X, Y)
        saved, start, done, total = {}, time.time(), 0, len(design["draws"]) * (2 + 3 * N_REPLICATES)
        for d in range(len(design["draws"])):
            of = lambda role: PM[(PM.draw == d) & (PM.role == role)]["sample_id"]
            r, (vx, vy), ex = recipes(M, PM, design, d), rows(of("val")), rows(of("eval"))[0]
            preds = np.full((len(r), len(design["seeds"]), len(ex)), -1, dtype=np.int16)
            for mi, ids in enumerate(r.values()):
                tx, ty = rows(ids)
                for si, seed in enumerate(design["seeds"]):
                    head, _, _ = R.train_linear_head(tx, ty, vx, vy, int(seed), 100, 1024, 1e-3)
                    preds[mi, si] = R.predict_linear(head, ex)
                done += 1
            saved[f"models_{d}"], saved[f"pred_{d}"] = np.array(list(r)), preds
            print(f"{name}: draw {d + 1}/{len(design['draws'])}  about {(time.time() - start) / done * (total - done) / 60:.0f} min left in this part", flush=True)
        np.savez_compressed(out, seeds=np.array(design["seeds"]), **saved)


# --------------------------------------------------------------------------------------------- analyze
def intervals(T: pd.DataFrame, column: str, level: float = 97.5, n_boot: int = 5000):
    """Each animal counts once. Student's t interval over animals, and a bootstrap over target locations (as in the registered test of the narrow and wide archives)."""
    from scipy.stats import t as student
    animals, sites = sorted(T.animal.unique()), sorted(T.target.unique())
    weights = np.random.default_rng(0).multinomial(len(sites), np.ones(len(sites)) / len(sites), n_boot)
    cells = T.groupby(["animal", "target"])[column].agg(["sum", "size"])
    s = cells["sum"].unstack(fill_value=0).reindex(index=animals, columns=sites, fill_value=0).to_numpy()
    n = cells["size"].unstack(fill_value=0).reindex(index=animals, columns=sites, fill_value=0).to_numpy()
    x = s.sum(1) / n.sum(1)
    half = student.ppf(0.5 + level / 200, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.nanmean((weights @ s.T) / (weights @ n.T), axis=1)
    lo, hi = np.percentile(reps, [50 - level / 2, 50 + level / 2])
    return dict(mean=x.mean(), low=x.mean() - half, high=x.mean() + half, site_low=lo, site_high=hi, positive=int((x > 0).sum()), n=len(x))


def table(layout: R.Layout, file: Path) -> pd.DataFrame:
    D = paths(layout)
    design, _, PM = load(layout)
    loc = pd.read_csv(P.paths(layout)["images"]).set_index("sample_id")["location"]
    z, rows = np.load(file), []
    for info in design["draws"]:
        d = info["draw"]
        e = PM[(PM.draw == d) & (PM.role == "eval")]
        animal, place = e["animal"].to_numpy(), loc[e["sample_id"]].to_numpy()
        at, hit = {str(m): i for i, m in enumerate(z[f"models_{d}"])}, (z[f"pred_{d}"] == animal).mean(1)
        by = {a["animal"]: a for a in info["animals"] if a["scored"]}
        for y, t in sorted(set(zip(animal.tolist(), place.tolist()))):
            if y not in by:
                continue
            r = hit[:, (animal == y) & (place == t)].mean(1)
            for k in range(N_REPLICATES):
                if t in {a["new_places"][k] for a in by.values()}:
                    continue  # this place supplies new images in this repetition
                b = r[at["graded"]]
                rows.append((d, k, y, t, b, r[at["equal"]], *[r[at[f"{arm}|{k}"]] - b for arm in ARMS]))
    return pd.DataFrame(rows, columns=["draw", "replicate", "animal", "target", "graded", "equal", *ARMS])


def command_analyze(args) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    for name in ("resnet50", "vit"):
        T = table(layout, D["results"] / f"predictions_{name}.npz")
        T.to_csv(D["results"] / f"rows_{name}.csv", index=False)
        T["small - large"], T["new - large"], T["new - small"], T["equal - graded"] = T.small - T.large, T.new - T.large, T.new - T.small, T.equal - T.graded
        L = pd.read_csv(HERE / "predictions.csv").query("data == 'cameras' and model == @name").set_index(["kind", "training_set"]).predicted
        line = lambda k, v, p: f"| {k} | {p:+.4f} | {v['mean']:+.4f} | [{v['low']:+.4f}, {v['high']:+.4f}] | [{v['site_low']:+.4f}, {v['site_high']:+.4f}] | {v['positive']} of {v['n']} |"
        head = ["| Quantity | Predicted before | Measured | Interval over animals | Interval over target locations | Animals above zero |", "|---|---|---|---|---|---|"]
        c = intervals(T, "small - large")
        verdict = "CONFIRMED" if min(c["low"], c["site_low"]) > 0 else "REFUTED" if max(c["high"], c["site_high"]) < 0 else "NOT CONFIRMED"
        mean = T.groupby("animal")[["graded", "equal", *ARMS]].mean().mean()
        out = [f"# Camera traps, unequal shares, {name}", "", f"Design SHA-256: {R.sha256_file(D['design'])}. Predictions SHA-256: {R.sha256_file(HERE / 'predictions.csv')}. {T.animal.nunique()} animals, {T.target.nunique()} target locations.", "",
               "## Registered test (97.5% intervals; both must lie above zero)", "", *head, line("C1: 6 more bursts from the place with 2, minus from the place with 9", c, L["test", "C1"]), "", f"**C1 {verdict}**", "",
               "## The other predictions (95% intervals, no test)", "", *head, line("new place minus place with 9", intervals(T, "new - large", 95), L["advantage", "graded|large"]), line("new place minus place with 2", intervals(T, "new - small", 95), L["advantage", "graded|small"]),
               line("archive 5+5+5 minus archive 9+4+2", intervals(T, "equal - graded", 95), L["archives", "equal - graded"]), "",
               "Recall before a visit: " + f"{mean['graded']:.3f} (9+4+2), {mean['equal']:.3f} (5+5+5). Gain: new place {mean['new']:+.4f}, place with 9 {mean['large']:+.4f}, place with 2 {mean['small']:+.4f}.", ""]
        (D["results"] / f"report_{name}.md").write_text("\n".join(out), encoding="utf-8")
        print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "extract", "train", "analyze"])
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"prepare": command_prepare, "extract": command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
