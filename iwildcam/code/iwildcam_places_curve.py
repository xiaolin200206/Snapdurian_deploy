"""Calibration: how does the worth of a new place fall with the number of places already in the archive?

Not a test. It runs on locations that were scored before, and it is used to fix a rule that is then tested on other data.
The archive has 30 images of each animal (15 bursts, two images each) from p places, for p in LEVELS. One more visit adds
12 images (6 bursts) from ONE place: a new place, or a place that the archive already has. Splits, targets, validation
images and all other images are those of the places test (design_places/).

  python iwildcam_places_curve.py prepare|extract|train|analyze --task-root "$TASK_ROOT"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_places_test as P
import iwildcam_replication as R
import iwildcam_sitepairs as S

TAG = "places-curve-v1"
LEVELS, N_ARCHIVE, N_VISIT, PER_BURST, N_REPLICATES, N_CHECK = (1, 2, 3, 5, 8, 15), 15, 6, 2, 4, 64


def paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_curve"
    return {"dir": d, "design": d / "design_curve.json", "members": d / "members_curve.csv", "images": d / "images_curve.csv",
            "features": layout.features_dir / "resnet50_imagenet_v2_448_curve.pt", "results": layout.root / "results_curve"}


def load(layout: R.Layout):
    D = paths(layout)
    design = json.loads(D["design"].read_text("utf-8"))
    if design["members_sha256"] != R.sha256_file(D["members"]) or design["places_design_sha256"] != R.sha256_file(P.paths(layout)["design"]):
        raise RuntimeError("The curve design does not match its member list or the places design")
    return design, pd.read_csv(D["members"]), pd.read_csv(D["images"]), pd.read_csv(P.paths(layout)["members"])


def command_prepare(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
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
    members, info = [], []
    locations = sorted(int(x) for x in old["location"].unique())
    for q in places_design["draws"]:
        d = q["draw"]
        half = {p for p in locations if R.stable_int(P.TAG, "split", q["split"], p, modulo=2) == 0}
        archive = half if q["side"] == 0 else set(locations) - half
        rows = []
        for y in (a["animal"] for a in q["animals"]):
            L = {p: sorted(b, key=lambda i: (h("order", d, i), i)) for (a, p), b in B.items() if a == y}
            new_places = sorted((p for p in L if p not in archive and len(L[p]) >= N_VISIT), key=lambda p: (h("new", d, y, p), p))
            built = {}
            for n in LEVELS:
                need = -(-N_ARCHIVE // n)
                enough = sorted((p for p in L if p in archive and len(L[p]) >= need), key=lambda p: (h("place", d, n, y, p), p))
                again = [p for p in enough if len(L[p]) >= need + N_VISIT]
                if len(enough) >= n and again:
                    chosen = again[:1] + [p for p in enough if p != again[0]][:n - 1]
                    built[n] = (chosen, P.round_robin([L[p] for p in chosen], N_ARCHIVE), [p for p in chosen if p in again])
            if not built or not new_places:
                raise RuntimeError(f"Animal {y} cannot be used in draw {d}")
            for k in range(N_REPLICATES):
                p = new_places[k % len(new_places)]
                members += [(d, "new", 0, y, k, i) for i in flat(sorted(L[p], key=lambda b: (h("visit", d, k, b), b))[:N_VISIT])]
            for n in LEVELS:
                m = min(built, key=lambda v: (abs(v - n), v))  # keeps the class counts equal; only levels that exist are scored
                chosen, taken, again = built[m]
                members += [(d, "archive", n, y, -1, i) for i in flat(b for _, b in taken)]
                used = {b for _, b in taken}
                again = sorted(again, key=lambda p: (h("return", d, n, y, p), p))
                for k in range(N_REPLICATES):
                    rest = sorted((b for b in L[again[k % len(again)]] if b not in used), key=lambda b: (h("visit", d, k, b), b))
                    members += [(d, "return", n, y, k, i) for i in flat(rest[:N_VISIT])]
            rows.append(dict(animal=y, levels=sorted(built), new_places=[new_places[k % len(new_places)] for k in range(N_REPLICATES)]))
        info.append(dict(draw=d, animals=rows))
    M = pd.DataFrame(members, columns=["draw", "role", "level", "animal", "replicate", "sample_id"])
    where = old.set_index("sample_id")
    M["place"], M["burst"] = where.loc[M.sample_id, "location"].to_numpy(), where.loc[M.sample_id, "sequence"].to_numpy()
    for (d, y), g in M.groupby(["draw", "animal"]):
        levels = next(a["levels"] for a in info[d]["animals"] if a["animal"] == y)
        for n in LEVELS:
            a = g[(g.role == "archive") & (g.level == n)]
            ok = a.sample_id.nunique() == len(a) == N_ARCHIVE * PER_BURST and a[["place", "burst"]].drop_duplicates().shape[0] == N_ARCHIVE
            ok &= n not in levels or a.place.nunique() == n
            for k in range(N_REPLICATES):
                r = g[(g.role == "return") & (g.level == n) & (g.replicate == k)]
                ok &= r.sample_id.nunique() == len(r) == N_VISIT * PER_BURST and r.place.nunique() == 1 and set(r.place) <= set(a.place)
                ok &= not set(r.burst) & set(a.burst)
                v = g[(g.role == "new") & (g.replicate == k)]
                ok &= v.sample_id.nunique() == len(v) == N_VISIT * PER_BURST and v.place.nunique() == 1 and not set(v.place) & set(a.place)
            if not ok:
                raise AssertionError(f"Draw {d}, animal {y}, level {n}: the selection breaks a rule")
    D["dir"].mkdir(parents=True, exist_ok=True)
    M.drop(columns=["place", "burst"]).to_csv(D["members"], index=False)
    old[old.sample_id.isin(set(M.sample_id))].sort_values("sample_id").to_csv(D["images"], index=False)
    D["design"].write_text(json.dumps(dict(version=TAG, levels=LEVELS, draws=info, n_archive_bursts=N_ARCHIVE, n_visit_bursts=N_VISIT,
        images_per_burst=PER_BURST, n_replicates=N_REPLICATES, members_sha256=R.sha256_file(D["members"]),
        places_design_sha256=R.sha256_file(P.paths(layout)["design"])), indent=1, sort_keys=True), encoding="utf-8")
    counts = pd.DataFrame([(a["animal"], n) for d in info for a in d["animals"] for n in a["levels"]], columns=["animal", "places"])
    print("Draws in which each animal is scored, by number of places in the archive:")
    print(pd.crosstab(counts.animal, counts.places).to_string())
    print(f"Design SHA-256: {R.sha256_file(D['design'])}")


def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    _, _, images, _ = load(layout)
    payloads = P.known_features(layout) + [torch.load(P.paths(layout)["features"], map_location="cpu", weights_only=False)]
    have = {int(i) for q in payloads for i in q["sample_ids"].tolist()}
    new, known = images[~images.sample_id.isin(have)], images[images.sample_id.isin(have)]
    check = R.deterministic_sort(known, f"{TAG}|check").head(N_CHECK)
    todo = pd.concat([check, new])
    print(f"Extracting {len(new)} new images and {len(check)} check images.")
    loader = DataLoader(R.ImageRowsDataset(todo, layout.data_dir, R.eval_transform()), batch_size=64, num_workers=args.workers, pin_memory=True)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model = model.cuda().eval()
    xs, ys, ids = [], [], []
    with torch.inference_mode():
        for x, y, sid in loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z = model(x.cuda(non_blocking=True))
            xs.append(z.cpu().to(torch.float16)); ys.append(y); ids.append(sid.to(torch.int64))
    x, y, ids = torch.cat(xs), torch.cat(ys), torch.cat(ids)
    lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
    a, b = R.select_feature_rows(check["sample_id"].astype(int).tolist(), lookup, X, Y)[0].astype(np.float64), x[:len(check)].numpy().astype(np.float64)
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"Agreement with the existing features: lowest cosine {cosine.min():.5f}")
    if cosine.min() < 0.995:
        raise RuntimeError("This machine does not reproduce the existing features. Nothing was saved.")
    k = len(check)
    torch.save(dict(features=x[k:], labels=y[k:], sample_ids=ids[k:], design_sha256=R.sha256_file(D["design"])), D["features"])


def draw_recipes(M: pd.DataFrame, common: list[int], d: int) -> dict[str, list[int]]:
    g = M[M.draw == d]
    get = lambda role, n, k: g[(g.role == role) & (g.level == n) & (g.replicate == k)]["sample_id"].astype(int).tolist()
    orders = [sorted(common, key=lambda i: (R.stable_int(TAG, "removal", d, k, i), i)) for k in range(N_REPLICATES)]
    out = {}
    for n in LEVELS:
        archive = get("archive", n, -1)
        out[f"{n}|base"] = common + archive
        for k in range(N_REPLICATES):
            for arm, added in (("new", get("new", 0, k)), ("return", get("return", n, k))):
                gone = set(orders[k][:len(added)])
                out[f"{n}|{arm}|{k}"] = [i for i in common if i not in gone] + archive + added
    if len({len(set(r)) for r in out.values()}) != 1:
        raise AssertionError("The archives differ in size")
    return out


def command_train(args: argparse.Namespace) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    design, M, _, PM = load(layout)
    extra = [torch.load(f, map_location="cpu", weights_only=False) for f in (P.paths(layout)["features"], D["features"])]
    if extra[1]["design_sha256"] != R.sha256_file(D["design"]):
        raise RuntimeError("The feature file does not belong to the design")
    payloads = P.known_features(layout) + extra
    lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
    rows = lambda ids: R.select_feature_rows([int(i) for i in ids], lookup, X, Y)
    saved, start, done, total = {}, time.time(), 0, len(design["draws"]) * len(LEVELS) * (1 + 2 * N_REPLICATES)
    for d in range(len(design["draws"])):
        of = lambda role: PM[(PM.draw == d) & (PM.role == role)]["sample_id"].astype(int).tolist()
        recipes = draw_recipes(M, of("common"), d)
        vx, vy = rows(of("val"))
        ex = rows(of("eval"))[0]
        preds = np.full((len(recipes), len(args.seeds), len(ex)), -1, dtype=np.int16)
        for mi, (name, ids) in enumerate(recipes.items()):
            tx, ty = rows(ids)
            for si, seed in enumerate(args.seeds):
                head, _, loss = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, 1024, 1e-3)
                preds[mi, si] = R.predict_linear(head, ex)
            done += 1
            print(f"[{done}/{total}] draw {d} {name} val_loss={loss:.4f}  about {(time.time() - start) / done * (total - done) / 60:.0f} min left", flush=True)
        saved[f"models_{d}"], saved[f"pred_{d}"] = np.array(list(recipes)), preds
    D["results"].mkdir(parents=True, exist_ok=True)
    np.savez_compressed(D["results"] / "predictions_curve.npz", seeds=np.array(args.seeds), **saved)


def command_analyze(args: argparse.Namespace) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    design, _, _, PM = load(layout)
    loc = pd.read_csv(P.paths(layout)["images"]).set_index("sample_id")["location"]
    z = np.load(D["results"] / "predictions_curve.npz")
    rows = []
    for info in design["draws"]:
        d = info["draw"]
        e = PM[(PM.draw == d) & (PM.role == "eval")]
        animal, place = e["animal"].to_numpy(), loc[e["sample_id"]].to_numpy()
        at = {str(m): i for i, m in enumerate(z[f"models_{d}"])}
        hit = (z[f"pred_{d}"] == animal).mean(1)
        by = {a["animal"]: a for a in info["animals"]}
        for y, t in sorted(set(zip(animal.tolist(), place.tolist()))):
            r = hit[:, (animal == y) & (place == t)].mean(1)
            for k in range(N_REPLICATES):
                if t in {a["new_places"][k] for a in info["animals"]}:
                    continue  # this place supplies new images in this repetition
                for n in by[y]["levels"]:
                    b = r[at[f"{n}|base"]]
                    rows.append((d, k, y, t, n, b, r[at[f"{n}|new|{k}"]] - b, r[at[f"{n}|return|{k}"]] - b))
    T = pd.DataFrame(rows, columns=["draw", "replicate", "animal", "target", "places", "base", "new", "return"])
    T["advantage"] = T["new"] - T["return"]
    T.to_csv(D["results"] / "curve_rows.csv", index=False)
    A = T.groupby(["animal", "places"])[["base", "new", "return", "advantage"]].mean()
    full = [y for y, g in A.groupby("animal") if len(g) == len(LEVELS)]
    lines = ["# Calibration: worth of one visit by the number of places in the archive", "",
             f"Design SHA-256: {R.sha256_file(D['design'])}. Each animal counts once. +/- is the standard error over animals.", ""]
    for title, keep in ((f"Animals that have every level ({len(full)}: {full})", full), ("All animals, levels differ in animals", sorted(T.animal.unique()))):
        lines += [f"## {title}", "", "| Places | Animals | Recall before | New place | Return visit | New - return | Animals above zero |", "|" + "---|" * 7]
        for n in LEVELS:
            g = A[A.index.get_level_values("places") == n]
            g = g[g.index.get_level_values("animal").isin(keep)]
            if len(g):
                cell = lambda c: f"{g[c].mean():+.3f} +/- {g[c].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan:.3f}"
                lines.append(f"| {n} | {len(g)} | {g.base.mean():.3f} | {cell('new')} | {cell('return')} | {cell('advantage')} | {(g.advantage > 0).sum()} |")
        lines.append("")
    lines += ["## New - return, by animal", "", "| Animal | " + " | ".join(map(str, LEVELS)) + " |", "|" + "---|" * (len(LEVELS) + 1)]
    for y, g in A.groupby("animal"):
        v = g.advantage.droplevel("animal")
        lines.append(f"| {y} | " + " | ".join(f"{v[n]:+.3f}" if n in v else "" for n in LEVELS) + " |")
    (D["results"] / "curve_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "extract", "train", "analyze"])
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    {"prepare": command_prepare, "extract": command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
