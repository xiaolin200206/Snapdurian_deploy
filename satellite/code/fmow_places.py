"""Places against pictures in satellite images (FMoW). See FMOW_PLAN.md.

Place = country, burst = one object on the ground (photographed several times), class = land-use category.
In each draw 31 of the 62 categories are scarce: the archive has 30 images of each (15 objects, two images each) from p
countries, for p in LEVELS. One more visit adds 12 images (6 objects) of each from ONE country: a new country, or one that
the archive already has. The other 31 categories fill the archive to 12,000 images and are the same in every arm.
Archive, visit and target countries are three separate groups.

  python fmow_places.py prepare|extract|train|analyze --root ROOT [--backbone resnet50|vit]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_replication as R  # hashing helpers and the linear-head recipe of the camera experiments

TAG = "fmow-places-v1"
LEVELS, N_ARCHIVE, N_VISIT, PER_OBJECT, N_REPLICATES = (1, 2, 3, 5, 8, 15), 15, 6, 2, 4
SMALL = 0.01
CAMERA = ("-0.022", "4.5 [3.8, 5.7]", "20 [14, 32]", "0.98")  # the calibration on camera traps, places-curve-v1: slope, half, zero, R2
ARCHIVE_SIZE, N_DRAWS, N_CANDIDATES, N_VAL, EVAL_OBJECTS, MAX_EVAL = 12000, 8, 400, 2000, 10, 60


def paths(root: Path) -> dict[str, Path]:
    d = root / "design_fmow"
    return {"data": root / "fmow", "dir": d, "design": d / "design_fmow.json", "members": d / "members_fmow.csv",
            "images": d / "images_fmow.csv", "sha": d / "DESIGN_FMOW_SHA256.txt", "features": root / "features_fmow", "results": root / "results_fmow"}


def load(root: Path):
    D = paths(root)
    design = json.loads(D["design"].read_text("utf-8"))
    for key in ("members", "images"):
        if design[f"{key}_sha256"] != R.sha256_file(D[key]):
            raise RuntimeError(f"{D[key].name} was changed after the design was frozen")
    return design, pd.read_csv(D["members"]), pd.read_csv(D["images"])


def round_robin(lists, n):
    out, r = [], 0
    while len(out) < n and any(r < len(x) for x in lists):
        out += [x[r] for x in lists if r < len(x)]
        r += 1
    return out[:n]


# --------------------------------------------------------------------------------------------- prepare
def command_prepare(args) -> None:
    D = paths(Path(args.root))
    if D["design"].exists() and not args.force:
        print(f"Frozen design exists ({R.sha256_file(D['design'])}); keeping it.")
        return
    file = next(iter(sorted(Path(args.metadata or D["data"]).rglob("rgb_metadata.csv"))))
    m = pd.read_csv(file, usecols=["split", "img_path", "category", "country_code"])
    m["row"] = np.arange(len(m))  # the image is images/rgb_img_{row}.png
    m = m[m["split"] != "seq"].copy()  # the sequestered images are left out, as in WILDS
    m["object"] = m["img_path"].str.rsplit("/", n=1).str[0]
    names = sorted(m["category"].unique())
    m["y"] = m["category"].map({c: i for i, c in enumerate(names)})
    hashed = {o: R.stable_int(TAG, "object", o) for o in m["object"].unique()}
    m["h"] = m["object"].map(hashed)
    m["reserved"] = m["h"] % 10 == 0  # validation objects, used for nothing else
    m = m.sort_values(["h", "object", "row"]).reset_index(drop=True)
    use = m[~m.reserved]
    objects = use.groupby("object", sort=False).agg(y=("y", "first"), country=("country_code", "first"), rows=("row", list))
    pairs: dict[tuple[int, str], list[tuple[int, int]]] = {}
    ones: dict[tuple[int, str], list[int]] = {}
    for o in objects.itertuples():
        ones.setdefault((o.y, o.country), []).append(o.rows[0])
        if len(o.rows) >= PER_OBJECT:
            pairs.setdefault((o.y, o.country), []).append((o.rows[0], o.rows[-1]))  # the two images farthest apart in the list
    countries = sorted(m["country_code"].unique())
    N = pd.Series({k: len(v) for k, v in pairs.items()}).unstack(fill_value=0).reindex(columns=countries, fill_value=0).reindex(range(len(names)), fill_value=0).to_numpy()
    E = pd.Series({k: len(v) for k, v in ones.items()}).unstack(fill_value=0).reindex(columns=countries, fill_value=0).reindex(range(len(names)), fill_value=0).to_numpy()
    need = {n: -(-N_ARCHIVE // n) for n in LEVELS}

    def groups(j):  # 40% archive, 20% visits, 40% targets
        u = np.array([R.stable_int(TAG, "country", j, c, modulo=10) for c in countries])
        return u < 4, (u >= 4) & (u < 6), u >= 6

    def usable(j):  # category x level
        a, v, t = groups(j)
        base = ((N[:, v] >= N_VISIT).sum(1) >= 2) & ((E[:, t] >= EVAL_OBJECTS).sum(1) >= 2)
        return np.stack([base & ((N[:, a] >= need[n]).sum(1) >= n) & ((N[:, a] >= need[n] + N_VISIT).sum(1) >= 1) for n in LEVELS], 1)
    order = sorted(range(len(names)), key=lambda y: R.stable_int(TAG, "category", names[y]))
    halves = [set(order[: len(order) // 2]), set(order[len(order) // 2:])]
    ok = [usable(j) for j in range(N_CANDIDATES)]
    chosen: list[tuple[int, int]] = []
    for d in range(N_DRAWS):  # the partitions with the most testable categories, for each half of the categories in turn
        side, taken = d % 2, {j for j, _ in chosen}
        chosen.append((max((j for j in range(N_CANDIDATES) if j not in taken), key=lambda j: (ok[j][sorted(halves[side])].sum(), -j)), side))

    members, info = [], []
    flat = lambda chosen_objects: [i for o in chosen_objects for i in o]
    for d, (j, side) in enumerate(chosen):
        h = lambda *a: R.stable_int(TAG, d, *a)
        a, v, t = ([c for c, x in zip(countries, g) if x] for g in groups(j))
        rows = []
        tested = [y for y in sorted(halves[side]) if ok[j][y].any()]
        for y in tested:
            L = {c: sorted(pairs.get((y, c), []), key=lambda o: h("order", o[0])) for c in countries}
            fresh = sorted((c for c in v if len(L[c]) >= N_VISIT), key=lambda c: h("new", y, c))
            built = {}
            for n in LEVELS:
                enough = sorted((c for c in a if len(L[c]) >= need[n]), key=lambda c: h("place", n, y, c))
                again = [c for c in enough if len(L[c]) >= need[n] + N_VISIT]
                if len(enough) >= n and again:
                    places = again[:1] + [c for c in enough if c != again[0]][:n - 1]
                    built[n] = (places, round_robin([L[c] for c in places], N_ARCHIVE), sorted((c for c in places if c in again), key=lambda c: h("return", n, y, c)))
            for k in range(N_REPLICATES):
                visit = lambda objs: sorted(objs, key=lambda o: h("visit", k, o[0]))[:N_VISIT]
                members += [(d, "new", 0, y, k, i) for i in flat(visit(L[fresh[k % len(fresh)]]))]
                for n in LEVELS:
                    places, taken_objects, again = built[min(built, key=lambda q: (abs(q - n), q))]  # equal class counts; only real levels are scored
                    left = [o for o in L[again[k % len(again)]] if o not in set(taken_objects)]
                    members += [(d, "return", n, y, k, i) for i in flat(visit(left))]
            for n in LEVELS:
                members += [(d, "archive", n, y, -1, i) for i in flat(built[min(built, key=lambda q: (abs(q - n), q))][1])]
            goals = [c for c in t if len(ones.get((y, c), [])) >= EVAL_OBJECTS]
            members += [(d, "eval", 0, y, -1, i) for c in goals for i in sorted(ones[(y, c)], key=lambda i: h("eval", i))[:MAX_EVAL]]
            rows.append(dict(category=y, levels=sorted(built), new_countries=[fresh[k % len(fresh)] for k in range(N_REPLICATES)], n_targets=len(goals)))
        inside = m[m.country_code.isin(set(a))]
        common = inside[~inside.reserved & ~inside.y.isin(tested)]
        size = ARCHIVE_SIZE - N_ARCHIVE * PER_OBJECT * len(tested)
        pick = lambda frame, what, n: sorted(frame["row"].tolist(), key=lambda i: h(what, i))[:n]
        members += [(d, "common", 0, -1, -1, i) for i in pick(common, "common", size)]
        members += [(d, "val", 0, -1, -1, i) for i in pick(inside[inside.reserved], "val", N_VAL)]
        info.append(dict(draw=d, partition=j, archive=a, visit=v, target=t, categories=rows))
        print(f"  draw {d}: {len(tested)} scarce categories, {len(a)}/{len(v)}/{len(t)} archive/visit/target countries, "
              f"scored at {[sum(n in r['levels'] for r in rows) for n in LEVELS]}")

    M = pd.DataFrame(members, columns=["draw", "role", "level", "category", "replicate", "row"])
    at = m.set_index("row")
    M["c"], M["o"], M["y"] = (at.loc[M.row, k].to_numpy() for k in ("country_code", "object", "y"))
    for d, g in M.groupby("draw"):
        A, V, T = (set(info[d][k]) for k in ("archive", "visit", "target"))
        assert set(g[g.role.isin(["archive", "return", "common", "val"])].c) <= A and set(g[g.role == "new"].c) <= V and set(g[g.role == "eval"].c) <= T
        assert (g.role == "common").sum() == ARCHIVE_SIZE - 30 * len(info[d]["categories"]) and not A & V and not (A | V) & T
        assert not set(g[g.role == "val"].o) & set(g[g.role != "val"].o)
        s = g[g.category >= 0]
        assert (s.y == s.category).all() and not set(g[g.role == "common"].y) & set(s.category)
        for r in info[d]["categories"]:
            q = s[s.category == r["category"]]
            for n in LEVELS:
                a = q[(q.role == "archive") & (q.level == n)]
                assert a.row.nunique() == len(a) == 30 and a.o.nunique() == 15 and (n not in r["levels"] or a.c.nunique() == n)
                for k in range(N_REPLICATES):
                    b, v = q[(q.role == "return") & (q.level == n) & (q.replicate == k)], q[(q.role == "new") & (q.replicate == k)]
                    assert b.row.nunique() == len(b) == v.row.nunique() == len(v) == 12 and b.o.nunique() == v.o.nunique() == 6
                    assert b.c.nunique() == v.c.nunique() == 1 and set(b.c) <= set(a.c) and not set(b.o) & set(a.o)
    D["dir"].mkdir(parents=True, exist_ok=True)
    M.drop(columns=["c", "o", "y"]).to_csv(D["members"], index=False)
    at.loc[sorted(set(M.row)), ["y", "country_code", "object"]].reset_index().to_csv(D["images"], index=False)
    D["design"].write_text(json.dumps(dict(version=TAG, categories=names, levels=LEVELS, draws=info, archive_size=ARCHIVE_SIZE,
        n_archive_objects=N_ARCHIVE, n_visit_objects=N_VISIT, images_per_object=PER_OBJECT, n_replicates=N_REPLICATES, seeds=[0, 1, 2],
        eval_objects=EVAL_OBJECTS, max_eval=MAX_EVAL, metadata_sha256=R.sha256_file(file), members_sha256=R.sha256_file(D["members"]),
        images_sha256=R.sha256_file(D["images"])), indent=1, sort_keys=True), encoding="utf-8")
    digest = R.sha256_file(D["design"])
    D["sha"].write_text(f"{digest}  design_fmow.json\n", encoding="utf-8")
    full = {r["category"] for x in info for r in x["categories"] if set(r["levels"]) >= {3, 15}}
    print(f"{len({r['category'] for x in info for r in x['categories']})} categories, {len(full)} scored at 3 and 15 countries, "
          f"{M[M.role == 'eval'].c.nunique()} target countries, {M.row.nunique()} images\nDesign SHA-256: {digest}")


# --------------------------------------------------------------------------------------------- extract
def command_extract(args) -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    D = paths(Path(args.root))
    _, _, images = load(Path(args.root))
    out = D["features"] / f"{args.backbone}.pt"
    sha = R.sha256_file(D["design"])
    if out.exists() and torch.load(out, map_location="cpu", weights_only=False)["design_sha256"] == sha:
        print("Features already extracted for this design.")
        return
    folder = next(p for p in D["data"].rglob("images") if p.is_dir())
    missing = [i for i in images["row"] if not (folder / f"rgb_img_{i}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not on disk, for example rgb_img_{missing[0]}.png. Has the archive finished unpacking?")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ids = images["row"].tolist()

    class Rows(Dataset):
        def __len__(self): return len(ids)
        def __getitem__(self, i):
            with Image.open(folder / f"rgb_img_{ids[i]}.png") as image:
                return transform(image.convert("RGB"))
    if args.backbone == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
    else:
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)
        model.heads = torch.nn.Identity()
    model = model.cuda().eval()
    loader = DataLoader(Rows(), batch_size=256, num_workers=args.workers, pin_memory=True)
    print(f"Extracting {len(ids)} images with {args.backbone}.")
    xs = []
    with torch.inference_mode():
        for i, x in enumerate(loader):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                xs.append(model(x.cuda(non_blocking=True)).cpu().to(torch.float16))
            if i % 50 == 0:
                print(f"  batch {i}/{len(loader)}", flush=True)
    X = torch.cat(xs)
    if not torch.isfinite(X).all():
        raise RuntimeError("Some features are not finite")
    D["features"].mkdir(parents=True, exist_ok=True)
    torch.save(dict(features=X, rows=torch.tensor(ids), backbone=args.backbone, design_sha256=sha), out)
    print(f"Saved {tuple(X.shape)} to {out}")


# --------------------------------------------------------------------------------------------- train
def draw_recipes(M: pd.DataFrame, d: int) -> dict[str, list[int]]:
    g = M[M.draw == d]
    get = lambda role, n=0, k=-1: g[(g.role == role) & (g.level == n) & (g.replicate == k)]["row"].tolist()
    common, out = get("common"), {}
    orders = [sorted(common, key=lambda i: R.stable_int(TAG, "removal", d, k, i)) for k in range(N_REPLICATES)]
    for n in LEVELS:
        archive = get("archive", n)
        out[f"{n}|base"] = common + archive
        for k in range(N_REPLICATES):
            for arm, added in (("new", get("new", 0, k)), ("return", get("return", n, k))):
                gone = set(orders[k][:len(added)])
                out[f"{n}|{arm}|{k}"] = [i for i in common if i not in gone] + archive + added
    if {len(set(r)) for r in out.values()} != {ARCHIVE_SIZE}:
        raise AssertionError("A recipe does not keep the archive size")
    return out


def command_train(args) -> None:
    import torch

    D = paths(Path(args.root))
    out = D["results"] / f"predictions_{args.backbone}.npz"
    if out.exists():
        raise RuntimeError("This test has already been run. It is run once.")
    design, M, images = load(Path(args.root))
    f = torch.load(D["features"] / f"{args.backbone}.pt", map_location="cpu", weights_only=False)
    if f["design_sha256"] != R.sha256_file(D["design"]):
        raise RuntimeError("The feature file does not belong to the frozen design")
    X, y = f["features"].numpy().astype(np.float32), images["y"].to_numpy(np.int64)
    at = {int(r): i for i, r in enumerate(f["rows"].tolist())}
    assert images["row"].tolist() == f["rows"].tolist()
    rows = lambda ids: (lambda i: (X[i], y[i]))([at[int(v)] for v in ids])
    saved, start, done, total = {}, time.time(), 0, N_DRAWS * len(LEVELS) * (1 + 2 * N_REPLICATES)
    for d in range(N_DRAWS):
        g = M[M.draw == d]
        vx, vy = rows(g[g.role == "val"]["row"])
        ex = rows(g[g.role == "eval"]["row"])[0]
        recipes = draw_recipes(M, d)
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
    np.savez_compressed(out, seeds=np.array(args.seeds), **saved)
    print(f"Saved {out}")


# --------------------------------------------------------------------------------------------- analyze
def command_analyze(args) -> None:
    from scipy.stats import t as student

    D = paths(Path(args.root))
    design, M, images = load(Path(args.root))
    country = images.set_index("row")["country_code"]
    z = np.load(D["results"] / f"predictions_{args.backbone}.npz")
    rows = []
    for info in design["draws"]:
        d = info["draw"]
        e = M[(M.draw == d) & (M.role == "eval")]
        y, c = e["category"].to_numpy(), country[e["row"]].to_numpy()
        at = {str(m): i for i, m in enumerate(z[f"models_{d}"])}
        hit = (z[f"pred_{d}"] == y).mean(1)
        levels = {r["category"]: r["levels"] for r in info["categories"]}
        for (cat, place), index in pd.DataFrame(dict(y=y, c=c)).groupby(["y", "c"]).indices.items():
            r = hit[:, index].mean(1)
            for n in levels[int(cat)]:
                mean = lambda arm: np.mean([r[at[f"{n}|{arm}|{k}"]] for k in range(N_REPLICATES)])
                rows.append((d, int(cat), place, n, r[at[f"{n}|base"]], mean("new"), mean("return")))
    T = pd.DataFrame(rows, columns=["draw", "category", "target", "places", "base", "new", "return"])
    T["advantage"] = T["new"] - T["return"]
    T["gain_new"], T["gain_return"] = T["new"] - T["base"], T["return"] - T["base"]
    T.to_csv(D["results"] / f"fmow_rows_{args.backbone}.csv", index=False)
    sites = sorted(T.target.unique())
    weights = np.random.default_rng(0).multinomial(len(sites), np.ones(len(sites)) / len(sites), args.bootstrap)
    level_of = 100 - 5 / 3  # three primary tests

    def estimate(column, use, level):
        """use = {places: weight}. Each category counts once; only categories scored at every level used are kept."""
        cells = T[T.places.isin(use)].groupby(["places", "category", "target"])[column].agg(["sum", "size"])
        cats = sorted(set.intersection(*(set(cells.loc[n].index.get_level_values(0)) for n in use)))
        value, reps = 0.0, 0.0
        for n, w in use.items():
            s, k = (cells.loc[n][v].unstack(fill_value=0).reindex(index=cats, columns=sites, fill_value=0).to_numpy() for v in ("sum", "size"))
            value = value + w * s.sum(1) / k.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = reps + w * (weights @ s.T) / (weights @ k.T)
        half = student.ppf(0.5 + level / 200, len(cats) - 1) * value.std(ddof=1) / np.sqrt(len(cats))
        lo, hi = np.percentile(np.nanmean(reps, 1), [50 - level / 2, 50 + level / 2])
        return value.mean(), value.mean() - half, value.mean() + half, lo, hi, value

    line = lambda k, v: f"| {k} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |"
    head = ["| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |", "|---|---|---|---|---|"]
    F1, F2 = estimate("advantage", {3: 1.0}, level_of), estimate("advantage", {3: 1.0, 15: -1.0}, level_of)
    F3a, F3b = estimate("advantage", {3: 1.0, 1: -1 / 3}, level_of), estimate("advantage", {1: 1 / 3, 15: -1.0}, level_of)
    up, down = (lambda v: min(v[1], v[3]) > 0), (lambda v: max(v[2], v[4]) < 0)
    verdict = lambda v: "CONFIRMED" if up(v) else "REFUTED" if down(v) else "NOT CONFIRMED"
    rule = "CONFIRMED" if up(F3a) and up(F3b) else "REFUTED" if down(F3a) or down(F3b) else "NOT CONFIRMED"
    small = f" The advantage is below {SMALL}, too small to matter in practice." if up(F1) and F1[0] < SMALL else ""

    # straight line of the advantage on log2(countries), over the categories scored at every level
    C = T.groupby(["category", "places"])["advantage"].mean().unstack().dropna()[list(LEVELS)].to_numpy()
    x = np.log2(LEVELS)

    def line_of(mean):
        slope, start = np.polyfit(x, mean, 1)
        return slope, start, 2 ** (-start / slope / 2), 2 ** (-start / slope)
    slope, start, half_at, zero_at = line_of(C.mean(0))
    fitted = 1 - ((C.mean(0) - start - slope * x) ** 2).sum() / ((C.mean(0) - C.mean()) ** 2).sum()
    rng = np.random.default_rng(1)
    boot = np.array([line_of(C[rng.integers(0, len(C), len(C))].mean(0)) for _ in range(args.bootstrap)])
    ci = lambda k: "[{:.3g}, {:.3g}]".format(*np.percentile(boot[:, k], [2.5, 97.5]))
    lines = [f"# Satellite images, {args.backbone}", "", f"Design SHA-256: {R.sha256_file(D['design'])}. {T.category.nunique()} categories, {len(sites)} target countries.", "",
             "## Primary tests (98.3% intervals, because there are three; both intervals count)", "", *head,
             line("F1: archive from 3 countries, new country - return visit", F1), line("F2: that advantage, 3 - 15 countries", F2),
             line("F3a: advantage at 3 countries - a third of that at 1", F3a), line("F3b: a third of the advantage at 1 - that at 15 countries", F3b), "",
             "## The curve (95% intervals)", "", "| Countries | Recall before | Gain, new country | Gain, return visit | New - return | Over categories | Over countries | Above zero |", "|" + "---|" * 8]
    for n in LEVELS:
        v = estimate("advantage", {n: 1.0}, 95)
        g = T[T.places == n].groupby("category")[["base", "gain_new", "gain_return"]].mean().mean()
        lines.append(f"| {n} | {g.base:.3f} | {g.gain_new:+.3f} | {g.gain_return:+.3f} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |")
    lines += ["", f"## Line on log2(countries), {len(C)} categories scored at every level (95% intervals over categories)", "",
              "| | Camera traps | Satellite |", "|---|---|---|", f"| Change per doubling | {CAMERA[0]} | {slope:+.4f} {ci(0)} |",
              f"| Half of the advantage is gone at | {CAMERA[1]} places | {half_at:.1f} {ci(2)} countries |",
              f"| Nothing is left at | {CAMERA[2]} places | {zero_at:.1f} {ci(3)} countries |", f"| R2 of the line | {CAMERA[3]} | {fitted:.3f} |",
              "", "## Pre-specified reading", "", f"**F1 {verdict(F1)}** (a new country beats a return visit when the archive has 3 countries).{small}\n",
              f"**F2 {verdict(F2)}** (that advantage is larger with 3 than with 15 countries)\n",
              f"**F3 {rule}** (the camera rule: more than a third of the first advantage is left at 3, less than a third at 15)\n"]
    (D["results"] / f"fmow_report_{args.backbone}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "extract", "train", "analyze"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--metadata")
    ap.add_argument("--backbone", choices=["resnet50", "vit"], default="resnet50")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()
    {"prepare": command_prepare, "extract": command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
