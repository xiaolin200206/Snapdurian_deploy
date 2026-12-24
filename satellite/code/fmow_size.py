"""Places against pictures in satellite images with a larger archive (see SIZE_PLAN.md).

As fmow_places.py, with two archive sizes: 15 or 45 objects (30 or 90 images) of each scarce category, from p countries.
The small archive is part of the large one and comes from the same countries. The visits, new or return, add exactly the
same images to both.

  python fmow_size.py prepare|extract|train|analyze --root ROOT
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import fmow_places as F
import iwildcam_replication as R

TAG = "fmow-size-v1"
SIZES, LEVELS, N_VISIT, N_REPLICATES, N_DRAWS, N_CANDIDATES = (15, 45), (2, 3, 5, 8, 15), 6, 3, 8, 400
ARCHIVE_SIZE, N_VAL, EVAL_OBJECTS, MAX_EVAL = 12000, 2000, 10, 60
RECOGNISED = 0.10  # secondary analysis: categories that the model recognises at all


def paths(root: Path) -> dict[str, Path]:
    d = root / "design_size"
    return {"data": root / "fmow", "dir": d, "design": d / "design_size.json", "members": d / "members_size.csv",
            "images": d / "images_size.csv", "features": root / "features_size", "results": root / "results_size", "sha": d / "DESIGN_SIZE_SHA256.txt"}


F.paths = paths  # the loading and extraction steps are those of the registered test


def command_prepare(args) -> None:
    D = paths(Path(args.root))
    if D["design"].exists():
        print(f"Frozen design exists ({R.sha256_file(D['design'])}); keeping it.")
        return
    file = next(iter(sorted(Path(args.metadata or D["data"]).rglob("rgb_metadata.csv"))))
    m = pd.read_csv(file, usecols=["split", "img_path", "category", "country_code"])
    m["row"] = np.arange(len(m))
    m = m[m["split"] != "seq"].copy()
    m["object"] = m["img_path"].str.rsplit("/", n=1).str[0]
    names = sorted(m["category"].unique())
    m["y"] = m["category"].map({c: i for i, c in enumerate(names)})
    m["h"] = m["object"].map({o: R.stable_int(F.TAG, "object", o) for o in m["object"].unique()})
    m["reserved"] = m["h"] % 10 == 0
    m = m.sort_values(["h", "object", "row"]).reset_index(drop=True)
    objects = m[~m.reserved].groupby("object", sort=False).agg(y=("y", "first"), country=("country_code", "first"), rows=("row", list))
    pairs, ones = {}, {}
    for o in objects.itertuples():
        ones.setdefault((o.y, o.country), []).append(o.rows[0])
        if len(o.rows) >= 2:
            pairs.setdefault((o.y, o.country), []).append((o.rows[0], o.rows[-1]))
    countries = sorted(m["country_code"].unique())
    N, E = (np.array([[len(t.get((y, c), [])) for c in countries] for y in range(len(names))]) for t in (pairs, ones))
    big = max(SIZES)
    need = {n: -(-big // n) for n in LEVELS}

    def groups(j):
        u = np.array([R.stable_int(TAG, "country", j, c, modulo=10) for c in countries])
        return u < 4, (u >= 4) & (u < 6), u >= 6

    def usable(j):  # every level must exist, so that all points of the curves have the same categories
        a, v, t = groups(j)
        ok = ((N[:, v] >= N_VISIT).sum(axis=1) >= 2) & ((E[:, t] >= EVAL_OBJECTS).sum(axis=1) >= 2)
        for n in LEVELS:
            ok &= ((N[:, a] >= need[n]).sum(axis=1) >= n) & ((N[:, a] >= need[n] + N_VISIT).sum(axis=1) >= 1)
        return ok
    order = sorted(range(len(names)), key=lambda y: R.stable_int(TAG, "category", names[y]))
    halves = [sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])]
    ok, chosen = [usable(j) for j in range(N_CANDIDATES)], []
    for d in range(N_DRAWS):
        side = d % 2
        chosen.append((max((j for j in range(N_CANDIDATES) if j not in {q for q, _ in chosen}), key=lambda j: (ok[j][halves[side]].sum(), -j)), side))

    members, info = [], []
    flat = lambda objs: [i for o in objs for i in o]
    for d, (j, side) in enumerate(chosen):
        h = lambda *a: R.stable_int(TAG, d, *a)
        a, v, t = ([c for c, x in zip(countries, g) if x] for g in groups(j))
        tested = [y for y in halves[side] if ok[j][y]]
        for y in tested:
            L = {c: sorted(pairs.get((y, c), []), key=lambda o: h("order", o[0])) for c in countries}
            visit = lambda objs, k: sorted(objs, key=lambda o: h("visit", k, o[0]))[:N_VISIT]
            fresh = sorted((c for c in v if len(L[c]) >= N_VISIT), key=lambda c: h("new", y, c))
            for k in range(N_REPLICATES):
                members += [(d, "new", 0, 0, y, k, i) for i in flat(visit(L[fresh[k % len(fresh)]], k))]
            for n in LEVELS:
                enough = sorted((c for c in a if len(L[c]) >= need[n]), key=lambda c: h("place", n, y, c))
                first = next(c for c in enough if len(L[c]) >= need[n] + N_VISIT)
                places = [first] + [c for c in enough if c != first][:n - 1]
                turn = sorted(places, key=lambda c: h("turn", n, y, c))
                taken = F.round_robin([L[c] for c in turn], big)
                for size in SIZES:
                    members += [(d, "archive", size, n, y, -1, i) for i in flat(taken[:size])]
                back = sorted((c for c in places if len(L[c]) >= need[n] + N_VISIT), key=lambda c: h("return", n, y, c))
                used = set(taken)
                for k in range(N_REPLICATES):
                    members += [(d, "return", 0, n, y, k, i) for i in flat(visit([o for o in L[back[k % len(back)]] if o not in used], k))]
            for c in t:
                if len(ones.get((y, c), [])) >= EVAL_OBJECTS:
                    members += [(d, "eval", 0, 0, y, -1, i) for i in sorted(ones[(y, c)], key=lambda i: h("eval", i))[:MAX_EVAL]]
        inside = m[m.country_code.isin(set(a))]
        pick = lambda frame, what, n: sorted(frame["row"].tolist(), key=lambda i: h(what, i))[:n]
        members += [(d, "common", 0, 0, -1, -1, i) for i in pick(inside[~inside.reserved & ~inside.y.isin(tested)], "common", ARCHIVE_SIZE - 2 * min(SIZES) * len(tested))]
        members += [(d, "val", 0, 0, -1, -1, i) for i in pick(inside[inside.reserved], "val", N_VAL)]
        info.append(dict(draw=d, partition=j, archive=a, visit=v, target=t, categories=tested))
        print(f"  draw {d}: {len(tested)} scarce categories")
    M = pd.DataFrame(members, columns=["draw", "role", "size", "level", "category", "replicate", "row"])
    at = m.set_index("row")
    M["c"], M["o"] = at.loc[M.row, "country_code"].to_numpy(), at.loc[M.row, "object"].to_numpy()
    for d, g in M.groupby("draw"):
        A, V, T = (set(info[d][k]) for k in ("archive", "visit", "target"))
        assert set(g[g.role.isin(["archive", "return", "common", "val"])].c) <= A and set(g[g.role == "new"].c) <= V and set(g[g.role == "eval"].c) <= T
        assert not A & V and not (A | V) & T and not set(g[g.role == "val"].o) & set(g[g.role != "val"].o)
        for y in info[d]["categories"]:
            q = g[g.category == y]
            for n in LEVELS:
                small, large = (q[(q.role == "archive") & (q.level == n) & (q["size"] == s)] for s in SIZES)
                assert set(small.row) < set(large.row) and small.c.nunique() == large.c.nunique() == n
                assert small.o.nunique() == 15 and large.o.nunique() == 45 and len(small) == 30 and len(large) == 90
                for k in range(N_REPLICATES):
                    b = q[(q.role == "return") & (q.level == n) & (q.replicate == k)]
                    w = q[(q.role == "new") & (q.replicate == k)]
                    assert b.o.nunique() == w.o.nunique() == 6 and b.c.nunique() == w.c.nunique() == 1 and set(b.c) <= set(small.c) and not set(b.o) & set(large.o)
    D["dir"].mkdir(parents=True, exist_ok=True)
    M.drop(columns=["c", "o"]).to_csv(D["members"], index=False)
    at.loc[sorted(set(M.row)), ["y", "country_code"]].reset_index().to_csv(D["images"], index=False)
    D["design"].write_text(json.dumps(dict(version=TAG, categories=names, sizes=SIZES, levels=LEVELS, draws=info, archive_size=ARCHIVE_SIZE,
        n_replicates=N_REPLICATES, seeds=[0, 1, 2], metadata_sha256=R.sha256_file(file), members_sha256=R.sha256_file(D["members"]), images_sha256=R.sha256_file(D["images"])), indent=1, sort_keys=True), encoding="utf-8")
    print(f"{len({y for x in info for y in x['categories']})} categories, {M[M.role == 'eval'].c.nunique()} target countries, {M.row.nunique()} images\n"
          f"Design SHA-256: {R.sha256_file(D['design'])}")
    D["sha"].write_text(f"{R.sha256_file(D['design'])}  design_size.json\n", encoding="utf-8")


def draw_recipes(M: pd.DataFrame, d: int) -> dict[str, list[int]]:
    g = M[M.draw == d]
    get = lambda role, size=0, n=0, k=-1: g[(g.role == role) & (g["size"] == size) & (g.level == n) & (g.replicate == k)]["row"].tolist()
    common, out = get("common"), {}
    fixed = sorted(common, key=lambda i: R.stable_int(TAG, "size", d, i))
    for size in SIZES:
        extra = len(get("archive", size, LEVELS[0])) - len(get("archive", min(SIZES), LEVELS[0]))
        base = fixed[extra:]  # the larger archive replaces common images, so every training set has the same size
        orders = [sorted(base, key=lambda i: R.stable_int(TAG, "removal", d, k, i)) for k in range(N_REPLICATES)]
        for n in LEVELS:
            archive = get("archive", size, n)
            out[f"{size}|{n}|base"] = base + archive
            for k in range(N_REPLICATES):
                for arm, added in (("new", get("new", k=k)), ("return", get("return", n=n, k=k))):
                    gone = set(orders[k][:len(added)])
                    out[f"{size}|{n}|{arm}|{k}"] = [i for i in base if i not in gone] + archive + added
    if {len(set(r)) for r in out.values()} != {ARCHIVE_SIZE}:
        raise AssertionError("A recipe does not keep the archive size")
    return out


def command_train(args) -> None:
    import torch

    D = paths(Path(args.root))
    out = D["results"] / f"predictions_{args.backbone}.npz"
    if out.exists():
        raise RuntimeError("This test has already been run. It is run once.")
    design, M, images = F.load(Path(args.root))
    f = torch.load(D["features"] / f"{args.backbone}.pt", map_location="cpu", weights_only=False)
    if f["design_sha256"] != R.sha256_file(D["design"]) or images["row"].tolist() != f["rows"].tolist():
        raise RuntimeError("The feature file does not belong to the frozen design")
    X, y = f["features"].numpy().astype(np.float32), images["y"].to_numpy(np.int64)
    at = {int(r): i for i, r in enumerate(images["row"])}
    rows = lambda ids: (lambda i: (X[i], y[i]))([at[int(v)] for v in ids])
    saved, start, done, total = {}, time.time(), 0, N_DRAWS * len(SIZES) * len(LEVELS) * (1 + 2 * N_REPLICATES)
    for d in range(N_DRAWS):
        g, recipes = M[M.draw == d], draw_recipes(M, d)
        vx, vy = rows(g[g.role == "val"]["row"])
        ex = rows(g[g.role == "eval"]["row"])[0]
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


def command_analyze(args) -> None:
    from scipy.stats import t as student

    D = paths(Path(args.root))
    design, M, images = F.load(Path(args.root))
    country = images.set_index("row")["country_code"]
    z, rows = np.load(D["results"] / f"predictions_{args.backbone}.npz"), []
    for d in range(N_DRAWS):
        e = M[(M.draw == d) & (M.role == "eval")]
        y, c = e["category"].to_numpy(), country[e["row"]].to_numpy()
        at = {str(m): i for i, m in enumerate(z[f"models_{d}"])}
        hit = (z[f"pred_{d}"] == y).mean(1)
        for (cat, place), index in pd.DataFrame(dict(y=y, c=c)).groupby(["y", "c"]).indices.items():
            r = hit[:, index].mean(1)
            for s in SIZES:
                for n in LEVELS:
                    mean = lambda arm: np.mean([r[at[f"{s}|{n}|{arm}|{k}"]] for k in range(N_REPLICATES)])
                    rows.append((d, int(cat), place, s, n, r[at[f"{s}|{n}|base"]], mean("new"), mean("return")))
    T = pd.DataFrame(rows, columns=["draw", "category", "target", "size", "places", "base", "new", "return"])
    T["advantage"] = T["new"] - T["return"]
    T.to_csv(D["results"] / f"size_rows_{args.backbone}.csv", index=False)
    cats, sites = sorted(T.category.unique()), sorted(T.target.unique())
    base = T.groupby(["size", "places", "category"])["base"].mean()
    known = np.array([base[max(SIZES)].xs(c, level="category").mean() >= RECOGNISED for c in cats])
    weights = np.random.default_rng(0).multinomial(len(sites), np.ones(len(sites)) / len(sites), args.bootstrap)
    value, reps = {}, {}  # advantage of each category, and of each category in each resample of the target countries
    for (s, n), g in T.groupby(["size", "places"]):
        g = g.groupby(["category", "target"])["advantage"].agg(["sum", "size"])
        total, count = (g[v].unstack(fill_value=0).reindex(index=cats, columns=sites, fill_value=0).to_numpy() for v in ("sum", "size"))
        value[s, n] = total.sum(1) / count.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps[s, n] = (weights @ total.T) / (weights @ count.T)

    def estimate(use, level, keep=slice(None)):
        """use = {(size, places): weight}. Each category counts once."""
        v = sum(w * value[k] for k, w in use.items())[keep]
        r = np.nanmean(sum(w * reps[k] for k, w in use.items())[:, keep], 1)
        half = student.ppf(0.5 + level / 200, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        return v.mean(), v.mean() - half, v.mean() + half, *np.percentile(r, [50 - level / 2, 50 + level / 2]), v

    line = lambda k, v: f"| {k} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |"
    small, big = SIZES
    S1, S2 = estimate({(big, 3): 1.0}, 97.5), estimate({(big, 3): 1.0, (big, 15): -1.0}, 97.5)
    verdict = lambda v: "CONFIRMED" if min(v[1], v[3]) > 0 else "REFUTED" if max(v[2], v[4]) < 0 else "NOT CONFIRMED"
    head = ["| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |", "|---|---|---|---|---|"]
    lines = [f"# Archive size, satellite images, {args.backbone}", "", f"Design SHA-256: {R.sha256_file(D['design'])}. {len(cats)} categories, {len(sites)} target countries.", "",
             "## Primary tests, archive with 90 images per category (97.5% intervals, because there are two; both intervals count)", "", *head,
             line("S1: archive from 3 countries, new country - return visit", S1), line("S2: that advantage, 3 - 15 countries", S2), "",
             f"**S1 {verdict(S1)}**" + (f". The advantage is {'at least' if S1[0] >= F.SMALL else 'below'} {F.SMALL}, the size set in advance as large enough to matter." if verdict(S1) == "CONFIRMED" else ""), "",
             f"**S2 {verdict(S2)}**", ""]
    x, rng = np.log2(LEVELS), np.random.default_rng(1)
    q = lambda v: "[{:.3g}, {:.3g}]".format(*np.nanpercentile(v, [2.5, 97.5]))
    for title, keep in (("All categories", np.ones(len(cats), bool)), (f"Categories that the model can recognise (mean recall before adding, 90 images, at least {RECOGNISED})", known)):
        k = np.flatnonzero(keep)
        if len(k) < 5:
            lines += [f"## {title}", "", f"Only {len(k)} categories.", ""]
            continue
        lines += [f"## {title}: {len(k)} (95% intervals)", "", "| Images | Countries | Recall before | New - return | Over categories | Over countries | Above zero |", "|" + "---|" * 7]
        for s in SIZES:
            for n in LEVELS:
                v = estimate({(s, n): 1.0}, 95, k)
                b = np.mean([base[s, n, cats[i]] for i in k])
                lines.append(f"| {2 * s} | {n} | {b:.3f} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(k)} |")
        V = {s: np.stack([value[s, n][k] for n in LEVELS], 1) for s in SIZES}
        pick = rng.integers(0, len(k), (args.bootstrap, len(k)))
        left = lambda m, n: m[..., LEVELS.index(n)] / m[..., :2].mean(-1)  # share of the advantage at 2 and 3 countries
        lines += ["", "| Images | Change per doubling of countries | Nothing is left at | Left at 8 | Left at 15 |", "|" + "---|" * 5]
        boots = {}
        for s in SIZES:
            m, boots[s] = V[s].mean(0), V[s][pick].mean(1)
            (slope, start), fits = np.polyfit(x, m, 1), np.polyfit(x, boots[s].T, 1)
            lines.append(f"| {2 * s} | {slope:+.4f} {q(fits[0])} | {2 ** (-start / slope):.0f} {q(2 ** (-fits[1] / fits[0]))} countries | "
                         f"{left(m, 8):.2f} {q(left(boots[s], 8))} | {left(m, 15):.2f} {q(left(boots[s], 15))} |")
        d8, d15 = (left(V[big].mean(0), n) - left(V[small].mean(0), n) for n in (8, 15))
        lines += ["", f"Share left, {2 * big} - {2 * small} images: at 8 countries {d8:+.2f} {q(left(boots[big], 8) - left(boots[small], 8))}, "
                  f"at 15 countries {d15:+.2f} {q(left(boots[big], 15) - left(boots[small], 15))}.", ""]
    (D["results"] / f"size_report_{args.backbone}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()
    {"prepare": command_prepare, "extract": F.command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
