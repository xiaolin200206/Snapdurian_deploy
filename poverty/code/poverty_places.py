"""Places against quantity when the answer is a number, not a class: village wealth from satellite images (POVERTY_PLAN.md).

  python poverty_places.py prepare --root ROOT --villages dhs_clusters.csv    (metadata only)
  python poverty_places.py extract|train|analyze --root ROOT [--backbone resnet50|vit]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

TAG = "poverty-places-v1"
LEVELS, N_ARCHIVE, N_VISIT, N_DRAWS = (1, 2, 3, 5, 8, 12), 210, 84, 6000
ALPHAS = 10.0 ** np.arange(-1, 7.01, 0.5)
MATTERS = 0.01
ARMS, METRICS = ("base", "new", "return"), ("r", "r_urban", "r_rural", "rmse", "r_relative")


def paths(root: Path) -> dict[str, Path]:
    d = root / "design_poverty"
    return {"data": root / "poverty", "dir": d, "villages": d / "villages.csv", "draws": d / "draws.csv", "design": d / "design_poverty.json",
            "sha": d / "DESIGN_POVERTY_SHA256.txt", "features": root / "features_poverty", "results": root / "results_poverty"}


def sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def key_of(lat, lon, year) -> list[str]:
    """Identifies a village without publishing where it is."""
    return [hashlib.sha256(f"{a:.5f}|{b:.5f}|{int(c)}".encode()).hexdigest()[:16] for a, b, c in zip(lat, lon, year)]


def match(m: pd.DataFrame, keys: set[str]) -> list[str]:
    """Design key of every image. The release stores positions in single precision, so the fifth decimal can be off by one."""
    out = key_of(m.lat, m.lon, m.year)
    for i, (key, a, b, c) in enumerate(zip(out, m.lat, m.lon, m.year)):
        if key not in keys:
            near = [(a + x, b + y) for x in (0, -4e-6, 4e-6) for y in (0, -4e-6, 4e-6)]  # the error is below 2e-6
            found = [k for k in key_of(*zip(*near), [c] * 9) if k in keys]
            out[i] = found[0] if len(set(found)) == 1 else key
    return out


def command_prepare(args) -> None:
    D = paths(Path(args.root))
    if D["design"].exists():
        print(f"Frozen design exists ({sha256(D['design'])}); keeping it.")
        return
    v = pd.read_csv(args.villages, usecols=["country", "year", "lat", "lon"])  # the wealth column is not read
    out = pd.DataFrame(dict(key=key_of(v.lat, v.lon, v.year), country=v.country)).sort_values(["country", "key"]).reset_index(drop=True)
    countries = sorted(out.country.unique())
    assert out.key.is_unique and len(countries) == 23 and out.country.value_counts().min() >= N_ARCHIVE + N_VISIT
    rows = []
    for d in range(N_DRAWS):
        rng = np.random.default_rng([20261225, d])
        order = [countries[i] for i in rng.permutation(len(countries))]
        rows.append(dict(draw=d, archive=" ".join(order[:max(LEVELS)]), new=order[max(LEVELS)], targets=" ".join(order[max(LEVELS) + 1:]),
                         **{f"return_{n}": order[int(rng.integers(n))] for n in LEVELS}))
    D["dir"].mkdir(parents=True, exist_ok=True)
    out.to_csv(D["villages"], index=False, lineterminator="\n")
    pd.DataFrame(rows).to_csv(D["draws"], index=False, lineterminator="\n")
    D["design"].write_text(json.dumps(dict(version=TAG, levels=LEVELS, n_archive=N_ARCHIVE, n_visit=N_VISIT, n_draws=N_DRAWS, alphas=ALPHAS.tolist(),
        countries=countries, villages_sha256=sha256(D["villages"]), draws_sha256=sha256(D["draws"])), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    D["sha"].write_text(f"{sha256(D['design'])}  design_poverty.json\n", encoding="utf-8")
    print(f"{len(out)} villages, {len(countries)} countries, {N_DRAWS} draws\nDesign SHA-256: {sha256(D['design'])}")


def load(root: Path):
    D = paths(root)
    design = json.loads(D["design"].read_text("utf-8"))
    for name in ("villages", "draws"):
        if design[f"{name}_sha256"] != sha256(D[name]):
            raise RuntimeError(f"{D[name].name} was changed after the design was frozen")
    return design, pd.read_csv(D["villages"]), pd.read_csv(D["draws"])


# --------------------------------------------------------------------------------------------- extract
def command_extract(args) -> None:
    import pyarrow.parquet as pq
    import torch
    from torchvision import models

    D = paths(Path(args.root))
    _, villages, _ = load(Path(args.root))
    out = D["features"] / "poverty.npz"
    if out.exists():
        print("Features already extracted.")
        return
    files = sorted(D["data"].rglob("*.parquet"))
    nets = {"resnet50": models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2), "vit": models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)}
    nets["resnet50"].fc = nets["vit"].heads = torch.nn.Identity()
    nets = {k: n.cuda().eval() for k, n in nets.items()}
    xs, meta = {k: [] for k in nets}, []
    print(f"Reading {len(files)} files.", flush=True)
    for i, file in enumerate(files):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
            column = batch.column(batch.schema.get_field_index("image"))
            column = getattr(column, "storage", column)
            shape = [len(column)]
            for _ in range(3):
                shape.append(len(column[0]))
                column = column.flatten()
            x = column.to_numpy(zero_copy_only=False).reshape(shape).astype(np.float32)
            x = x if x.shape[1] == 8 else np.moveaxis(x, -1, 1)
            if x.shape[1:] != (8, 224, 224):
                raise RuntimeError(f"Unexpected image shape {x.shape}")
            m = batch.select([c for c in batch.schema.names if c != "image"]).to_pandas()
            if np.abs(x[:, 7].mean((1, 2)) - m["nl_mean"]).max() > 0.01:  # the last band must be the night lights
                raise RuntimeError("The bands are not in the expected order")
            meta.append(m)
            rgb = torch.from_numpy(x[:, [2, 1, 0]].copy()).clamp(-3, 3).cuda()  # red, green, blue; the release has standardised the bands
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                for k, n in nets.items():
                    xs[k].append(n(rgb).cpu().numpy().astype(np.float16))
        print(f"  file {i + 1}/{len(files)}", flush=True)
    m = pd.concat(meta, ignore_index=True)
    m["key"] = match(m, set(villages.key))
    if m["key"].duplicated().any():
        raise RuntimeError("Two images match the same village")
    m["at"] = np.arange(len(m))
    j = villages.merge(m.drop(columns="country"), on="key", how="left")
    lost = int(j["at"].isna().sum())
    print(f"{len(m)} images read, {len(villages)} villages in the design, {lost} without an image.")
    if lost > 20:
        raise RuntimeError("Too many villages have no image")
    j = j[j["at"].notna()].reset_index(drop=True)
    at = j["at"].astype(int).to_numpy()
    X = {k: np.concatenate(v)[at] for k, v in xs.items()}
    assert all(np.isfinite(v).all() for v in X.values()) and j["wealthpooled"].notna().all()
    D["features"].mkdir(parents=True, exist_ok=True)
    np.savez(out, key=j["key"].to_numpy(str), country=j["country"].to_numpy(str), wealth=j["wealthpooled"].to_numpy(np.float64),
             urban=j["urban"].to_numpy(bool), design_sha256=sha256(D["design"]), **X)
    print(f"Saved {[v.shape for v in X.values()]}\n=== POVERTY FEATURES DONE ===")


# --------------------------------------------------------------------------------------------- train
def ridge(X: np.ndarray, y: np.ndarray, own=None):
    """Ridge regression with an intercept. The penalty is chosen by leave-one-out error on the training villages.
    own: share of each village in the average that was taken off (one over the size of its group)."""
    own = 1 / len(y) if own is None else own
    mean, scale = X.mean(0), X.std(0) + 1e-6
    Z, my = (X - mean) / scale, y.mean()
    values, Q = np.linalg.eigh(Z @ Z.T)
    values, q = np.clip(values, 0, None), Q.T @ (y - my)
    best = None
    for a in ALPHAS:
        fit, hat = Q @ (values / (values + a) * q), (Q ** 2) @ (values / (values + a)) + own
        error = np.mean(((y - my - fit) / np.maximum(1 - hat, 1e-6)) ** 2)
        if best is None or error < best[0]:
            best = (error, a)
    w = Z.T @ (Q @ (q / (values + best[1]))) / scale
    return w, my - mean @ w, best[1]


def samples(country_rows: dict[str, np.ndarray], draw) -> dict[str, np.ndarray]:
    """Villages of one draw. Within a country the order is random, and the visits never use villages of the archive."""
    names = sorted(country_rows)
    order = {c: np.random.default_rng([7, int(draw["draw"]), names.index(c)]).permutation(country_rows[c]) for c in names}
    out = {"new": order[draw["new"]][:N_VISIT]}
    for n in LEVELS:
        places = draw["archive"].split()[:n]
        share = [N_ARCHIVE // n + (i < N_ARCHIVE % n) for i in range(n)]
        out[f"archive_{n}"] = np.concatenate([order[c][:s] for c, s in zip(places, share)])
        out[f"return_{n}"] = order[draw[f"return_{n}"]][N_ARCHIVE:N_ARCHIVE + N_VISIT]
    return out


def one_draw(draw) -> np.ndarray:
    """Scores of all models of one draw: places x arm x target country x metric."""
    X, y, urban, rows_of, country = DATA
    S, targets = samples(rows_of, draw), draw["targets"].split()
    test = np.concatenate([rows_of[c] for c in targets])
    XT, ends = X[test], np.cumsum([0] + [len(rows_of[c]) for c in targets])
    out = np.zeros((len(LEVELS), len(ARMS), len(targets), len(METRICS)), np.float32)
    for i, n in enumerate(LEVELS):
        for j, extra in enumerate((np.array([], int), S["new"], S[f"return_{n}"])):
            train = np.concatenate([S[f"archive_{n}"], extra])
            assert len(set(train)) == len(train)
            w, b, _ = ridge(X[train].astype(np.float64), y[train])
            pred = XT @ w.astype(np.float32) + b
            Xr, yr, own = X[train].astype(np.float64), y[train].copy(), np.zeros(len(train))  # images and wealth relative to the average of the country
            for c in np.unique(country[train]):
                m = country[train] == c
                Xr[m] -= Xr[m].mean(0)
                yr[m] -= yr[m].mean()
                own[m] = 1 / m.sum()
            relative = XT @ ridge(Xr, yr, own)[0].astype(np.float32)
            for k, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
                p, q, t, u = pred[lo:hi], relative[lo:hi], y[test[lo:hi]], urban[test[lo:hi]]
                r = lambda m, p=p: np.corrcoef(p[m], t[m])[0, 1] if p[m].std() > 1e-9 else 0.0
                out[i, j, k] = r(slice(None)), r(u), r(~u), np.sqrt(np.mean((p - t) ** 2)), r(slice(None), q)
    return np.round(out, 5)


def command_train(args) -> None:
    global DATA
    D = paths(Path(args.root))
    out = D["results"] / f"scores_{args.backbone}.npz"
    if out.exists():
        raise RuntimeError("This test has already been run. It is run once.")
    _, villages, draws = load(Path(args.root))
    f = np.load(D["features"] / "poverty.npz")
    if str(f["design_sha256"]) != sha256(D["design"]):
        raise RuntimeError("The feature file does not belong to the frozen design")
    X, country = f[args.backbone].astype(np.float32), f["country"]
    rows_of = {c: np.flatnonzero(country == c) for c in np.unique(country)}
    DATA = X, f["wealth"], f["urban"], rows_of, country
    workers, start, scores = min(args.workers, os.cpu_count() or 1), time.time(), []
    print(f"{len(draws)} draws on {workers} processors.", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, x in enumerate(pool.imap(one_draw, draws.to_dict("records"), chunksize=4)):
            scores.append(x)
            if i % 200 == 199:
                print(f"draw {i + 1}/{len(draws)}  about {(time.time() - start) / (i + 1) * (len(draws) - i - 1) / 60:.0f} min left", flush=True)
    D["results"].mkdir(parents=True, exist_ok=True)
    similar = np.stack([X[rows_of[c]].mean(0) for c in sorted(rows_of)])  # unlabelled images only
    similar = (similar - similar.mean(0)) / (similar.std(0) + 1e-6)
    similar /= np.linalg.norm(similar, axis=1, keepdims=True)
    pd.DataFrame(similar @ similar.T, index=sorted(rows_of), columns=sorted(rows_of)).to_csv(D["results"] / f"similarity_{args.backbone}.csv", float_format="%.6f")
    np.savez_compressed(out, scores=np.stack(scores), draws=draws["draw"].to_numpy())


# --------------------------------------------------------------------------------------------- analyze
def command_analyze(args) -> None:
    from scipy.stats import spearmanr, t as student

    D = paths(Path(args.root))
    _, villages, draws = load(Path(args.root))
    z = np.load(D["results"] / f"scores_{args.backbone}.npz")
    d = draws.set_index("draw").loc[z["draws"]]
    countries = sorted(villages.country.unique())
    full = np.full((*z["scores"].shape[:3], len(countries), len(METRICS)), np.nan)  # draw, places, arm, target country, metric
    where = np.array([[countries.index(c) for c in t.split()] for t in d.targets])
    for i in range(len(LEVELS)):
        for j in range(len(ARMS)):
            for m in range(len(METRICS)):
                full[np.arange(len(d))[:, None], i, j, where, m] = z["scores"][:, i, j, :, m]
    member = {c: {n: np.array([c in a.split()[:n] or c == w for a, w in zip(d.archive, d.new)]) for n in LEVELS} for c in countries}

    def cells(metric, arms, n):  # draws x target countries
        x = [full[:, LEVELS.index(n), ARMS.index(a), :, METRICS.index(metric)] for a in arms]
        return x[0] - x[1] if len(arms) == 2 else x[0]

    def estimate(use, level, metric="r_relative", arms=("new", "return")):
        """use = {places: weight}. Each target country counts once.
        First interval: over target countries. Second: jackknife that leaves a country out in every role at once."""
        C = {n: cells(metric, arms, n) for n in use}
        value = sum(w * np.nanmean(C[n], 0) for n, w in use.items())
        left = []
        for i, c in enumerate(countries):
            keep = np.arange(len(countries)) != i
            left.append(np.mean(sum(w * np.nanmean(C[n][~member[c][n]][:, keep], 0) for n, w in use.items())))
        N, q = len(countries), student.ppf(0.5 + level / 200, len(countries) - 1)
        half = q * value.std(ddof=1) / np.sqrt(N)
        jack = q * np.sqrt((N - 1) / N * np.sum((np.array(left) - np.mean(left)) ** 2))
        return value.mean(), value.mean() - half, value.mean() + half, value.mean() - jack, value.mean() + jack, value

    line = lambda k, v: f"| {k} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |"
    P1, P2 = estimate({1: 1.0}, 97.5), estimate({1: 1.0, 12: -1.0}, 97.5)
    verdict = lambda v: "CONFIRMED" if min(v[1], v[3]) > 0 else "REFUTED" if max(v[2], v[4]) < 0 else "NOT CONFIRMED"
    head = ["| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |", "|---|---|---|---|---|"]
    lines = [f"# Village wealth, {args.backbone}", "", f"Design SHA-256: {sha256(D['design'])}. {len(countries)} countries, {len(d)} draws. Outcome: Pearson r between predicted and measured wealth within a target country.", "",
             "## Primary tests (97.5% intervals, because there are two; both intervals count)", "", *head,
             line("P1: archive from 1 country, new country - return visit", P1), line("P2: that advantage, 1 - 12 countries", P2), "",
             f"**P1 {verdict(P1)}**" + (f". The advantage is {'at least' if P1[0] >= MATTERS else 'below'} {MATTERS}, the size set in advance as large enough to matter." if verdict(P1) == "CONFIRMED" else ""), "",
             f"**P2 {verdict(P2)}**", "",
             "The models of the primary tests learn differences within countries. The same with wealth as published:", "", *head,
             line("archive from 1 country, new country - return visit", estimate({1: 1.0}, 97.5, "r")),
             line("that advantage, 1 - 12 countries", estimate({1: 1.0, 12: -1.0}, 97.5, "r"))]
    for metric, title in (("r_relative", "models of differences within countries"), ("r", "models of wealth as published")):
        lines += ["", f"## The curve, {title} (95% intervals)", "", "| Countries | r before | Gain, new country | Gain, return visit | New - return | Over target countries | Over countries in all roles | Above zero |", "|" + "---|" * 8]
        means = []
        for n in LEVELS:
            v = estimate({n: 1.0}, 95, metric)
            means.append(v[0])
            a = [np.nanmean(np.nanmean(cells(metric, k, n), 0)) for k in (("base",), ("new", "base"), ("return", "base"))]
            lines.append(f"| {n} | {a[0]:.3f} | {a[1]:+.4f} | {a[2]:+.4f} | {v[0]:+.4f} | [{v[1]:+.4f}, {v[2]:+.4f}] | [{v[3]:+.4f}, {v[4]:+.4f}] | {int((v[5] > 0).sum())} of {len(v[5])} |")
        slope, start = np.polyfit(np.log2(LEVELS), means, 1)
        lines += ["", f"Straight line on log2(countries): {slope:+.4f} per doubling" + (f", nothing left at {2 ** (-start / slope):.0f} countries." if slope < 0 < start else ".")]
    lines += ["", "## Other outcomes (95% intervals)", "", *head,
              line("differences within countries, 3 - 12 countries, as in the first satellite test (3 - 15)", estimate({3: 1.0, 12: -1.0}, 95))]
    for metric, name in (("r_urban", "as published, urban villages"), ("r_rural", "as published, rural villages"), ("rmse", "as published, error (RMSE; below zero = new country better)")):
        lines += [line(f"{name}: new - return at 1 country", estimate({1: 1.0}, 95, metric)), line(f"{name}: 1 - 12 countries", estimate({1: 1.0, 12: -1.0}, 95, metric))]
    S = pd.read_csv(D["results"] / f"similarity_{args.backbone}.csv", index_col=0)
    x = cells("r_relative", ("new", "base"), 3)
    g = pd.DataFrame([(countries[t], w, x[i, t]) for i, w in enumerate(d.new) for t in where[i]], columns=["target", "source", "gain"])
    g = g.groupby(["target", "source"])["gain"].mean().reset_index()
    g["similarity"] = [S.loc[a, b] for a, b in zip(g.target, g.source)]
    rho = g.groupby("target").apply(lambda x: spearmanr(x.similarity, x.gain)[0], include_groups=False)
    top = g.loc[g.groupby("target")["similarity"].idxmax()].set_index("target")["gain"] - g.groupby("target")["gain"].mean()
    ci = lambda x: f"{x.mean():+.4f} [{x.mean() - 2.074 * x.std(ddof=1) / len(x) ** 0.5:+.4f}, {x.mean() + 2.074 * x.std(ddof=1) / len(x) ** 0.5:+.4f}]"
    lines += ["", "## Which new country? (archive from 3 countries; 95% intervals over target countries)", "",
              f"- Rank correlation between a new country's likeness to the target, from unlabelled images, and its gain: {ci(rho)}",
              f"- Gain from the most similar new country, minus the average new country: {ci(top)}"]
    (D["results"] / f"poverty_report_{args.backbone}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "extract", "train", "analyze"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--villages")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--backbone", choices=["resnet50", "vit"], default="resnet50")
    a = ap.parse_args()
    {"prepare": command_prepare, "extract": command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
