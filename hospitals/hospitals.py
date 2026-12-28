"""Does the rule hold between hospitals? Tumors under the microscope (TCGA-UT). See PLAN.md.

Place = hospital that supplied the tissue, burst = patient, class = type of cancer.
In each draw the hospitals are divided into three separate groups: archive, visit and target. The archive has 15 patients (ten images each) of each scarce
cancer from p hospitals, for p in LEVELS. One more visit adds 6 patients of each from ONE hospital: a new one, or the home hospital, which is in every archive.
The new patients are the same for every p, and so are those of the return visit. The other cancers fill the archive to 12,000 images and are the same in every arm.
The models are scored at the target hospitals.

  python hospitals.py prepare  --list train_val_test_split.csv      metadata only; its output is in design/
  python hospitals.py download|extract                              images and frozen features
  python hospitals.py archives                                      the archives before any visit, and the forecast made from them
  python hospitals.py visits                                        the visits; starts only when the forecast is in the repository
  python hospitals.py analyze
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "iwildcam" / "code")]
import iwildcam_replication as R  # hashing helpers and the linear-head recipe of the camera experiments

TAG = "hospitals-v1"
LEVELS, N_ARCHIVE, N_VISIT, PER_PATIENT, N_REPLICATES = (1, 2, 3, 5, 8), 15, 6, 10, 3
COUNTS = {n: tuple(N_ARCHIVE // n + (k < N_ARCHIVE % n) for k in range(n)) for n in LEVELS}  # patients from each hospital of an archive, the home first
ARCHIVE_SIZE, N_DRAWS, N_CANDIDATES, N_VAL, EVAL_PATIENTS, MAX_EVAL = 12000, 12, 20000, 2000, 5, 20
SHARE = N_VISIT / (N_VISIT + N_ARCHIVE)
CONCENTRATION = {n: sum(x * x for x in COUNTS[n]) / N_ARCHIVE ** 2 for n in LEVELS}
HOME = {n: COUNTS[n][0] / N_ARCHIVE for n in LEVELS}  # share of the home hospital in the archive
N_SMALL, SMALL = 9, (1, 3)  # two smaller archives of the same shares, 9 patients of 1 or 3 hospitals: they show what a patient is worth
BACKBONES = {"resnet50": "ResNet-50", "vit": "ViT-B/16"}
DATASET, REVISION = "dakomura/tcga-ut", "f4efeeb1ecea223311b844706b35ffd33645b7b2"
DESIGN, FORECAST = HERE / "design", HERE / "forecast.json"


def paths(root) -> dict[str, Path]:
    root = Path(root)
    return {"data": root / "tcga_ut", "features": root / "features_hospitals", "results": root / "results_hospitals"}


def load():
    design = json.loads((DESIGN / "design.json").read_text("utf-8"))
    for key in ("members", "images"):
        if design[f"{key}_sha256"] != R.sha256_file(DESIGN / f"{key}.csv.gz"):
            raise RuntimeError(f"{key}.csv.gz was changed after the design was frozen")
    return design, pd.read_csv(DESIGN / "members.csv.gz"), pd.read_csv(DESIGN / "images.csv.gz")


# --------------------------------------------------------------------------------------------- download
def command_download(args) -> None:
    """The shards of the internal split hold every image once (6 GB). Two addresses are tried in turn, and every file is checked against its SHA-256."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    data = paths(args.root)["data"]
    data.mkdir(parents=True, exist_ok=True)
    turbo = subprocess.run(["bash", "-c", "source /etc/network_turbo >/dev/null 2>&1; echo $https_proxy"], capture_output=True, text=True).stdout.strip()  # the helper of the rented machine, if it has one
    hosts = [("https://hf-mirror.com", {}), ("https://huggingface.co", dict(http=turbo, https=turbo) if turbo else None)]

    def ask(host, address, **headers):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(host[1]))
        return opener.open(urllib.request.Request(host[0] + address, headers={"User-Agent": "Wget/1.21", **headers}), timeout=45)
    listing = data / "files.json"
    for attempt in range(20):
        if listing.exists():
            break
        for host in hosts:
            try:
                with ask(host, f"/api/datasets/{DATASET}/tree/{REVISION}/data") as r:
                    files = [dict(name=Path(x["path"]).name, size=x["size"], sha256=x.get("lfs", {}).get("oid")) for x in json.load(r) if "internal" in x["path"]]
                assert files
                listing.write_text(json.dumps(files, indent=1))
                break
            except Exception as e:
                print(f"  {host[0]}: {e}")
                time.sleep(3)
    files = json.loads(listing.read_text())
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB")

    def digest(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def fetch(f):
        p, part = data / f["name"], data / (f["name"] + ".part")
        if p.exists() and p.stat().st_size == f["size"]:
            return None
        for attempt in range(40):
            host = hosts[attempt % 2]
            try:
                have = part.stat().st_size if part.exists() else 0
                if have > f["size"]:
                    part.unlink()
                    have = 0
                if have < f["size"]:
                    begin, n = time.time(), 0
                    with ask(host, f"/datasets/{DATASET}/resolve/{REVISION}/data/{f['name']}", **({"Range": f"bytes={have}-"} if have else {})) as r, part.open("ab" if have and r.status == 206 else "wb") as out:
                        while chunk := r.read(1 << 18):
                            out.write(chunk)
                            n += len(chunk)
                            if time.time() - begin > 60 and n / (time.time() - begin) < 1.5e5:
                                raise TimeoutError(f"slow at {host[0]}, trying the other address")
                if part.stat().st_size == f["size"] and (not f["sha256"] or digest(part) == f["sha256"]):
                    part.rename(p)
                    return f["name"]
                if part.stat().st_size >= f["size"]:
                    part.unlink()
            except Exception as e:
                if attempt % 5 == 4:
                    print(f"  {f['name']}: {e}", flush=True)
                time.sleep(2)
        raise RuntimeError(f"{f['name']} could not be downloaded")
    start, got = time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for i, name in enumerate(pool.map(fetch, files), 1):
            got += files[i - 1]["size"] if name else 0
            print(f"  {i}/{len(files)} files  {got / 1e9:.1f} GB in {(time.time() - start) / 60:.0f} min", flush=True)
    print("=== DOWNLOAD OK ===")


# --------------------------------------------------------------------------------------------- extract
def command_extract(args) -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    D = paths(args.root)
    design, _, images = load()
    sha = R.sha256_file(DESIGN / "design.json")
    index = D["data"] / "index.csv"
    if not index.exists():
        rows = []
        for tar in sorted(D["data"].glob("*.tar")):
            with tarfile.open(tar) as t:
                labels, found = {}, []
                for m in t:
                    key, ext = os.path.splitext(m.name)
                    if ext == ".json":
                        labels[key] = json.loads(t.extractfile(m).read())["label"]
                    elif ext == ".jpg":
                        found.append((key, tar.name, m.offset_data, m.size))
                rows += [(*x, labels[x[0]]) for x in found]
            print(f"  {tar.name}: {len(found)} images", flush=True)
        pd.DataFrame(rows, columns=["key", "file", "offset", "size", "label"]).to_csv(index, index=False)
    F = pd.read_csv(index).set_index("key")
    print(f"{len(F)} images in the files, {len(images)} in the design")
    F = F.loc[images["key"]]
    if not (F["label"].to_numpy() == np.array(design["cancers"])[images["y"]]).all():
        raise RuntimeError("The labels in the files differ from those in the design")
    normal = [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    small = [transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)]
    items = list(zip(F["file"], F["offset"].astype(int), F["size"].astype(int)))

    class Rows(Dataset):
        def __init__(self, transform):
            self.transform, self.open = transform, {}

        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            name, offset, size = items[i]
            if name not in self.open:
                self.open[name] = (D["data"] / name).open("rb")
            f = self.open[name]
            f.seek(offset)
            with Image.open(io.BytesIO(f.read(size))) as image:
                return self.transform(image.convert("RGB"))
    D["features"].mkdir(parents=True, exist_ok=True)
    for b in args.backbones:
        out = D["features"] / f"{b}.pt"
        if out.exists() and torch.load(out, map_location="cpu", weights_only=False)["design_sha256"] == sha:
            print(f"{b}: features are there.")
            continue
        if b == "resnet50":
            model, t = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2), transforms.Compose(normal)
            model.fc = torch.nn.Identity()
        else:
            model, t = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1), transforms.Compose(small + normal)
            model.heads = torch.nn.Identity()
        model, xs = model.cuda().eval(), []
        loader = DataLoader(Rows(t), batch_size=256, num_workers=args.workers, pin_memory=True)
        print(f"{b}: {len(items)} images", flush=True)
        with torch.inference_mode():
            for i, x in enumerate(loader):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    xs.append(model(x.cuda(non_blocking=True)).cpu().to(torch.float16))
                if i % 50 == 0:
                    print(f"  batch {i}/{len(loader)}", flush=True)
        X = torch.cat(xs)
        if not torch.isfinite(X).all():
            raise RuntimeError("Some features are not finite")
        torch.save(dict(features=X, backbone=b, design_sha256=sha), out)
        print(f"  saved {tuple(X.shape)}")
    print("=== FEATURES OK ===")


# --------------------------------------------------------------------------------------------- train
def recipes(M: pd.DataFrame, d: int, visits: bool) -> dict[str, list[int]]:
    """Training images of the models of one draw: the archives, or the archives after a visit."""
    g = M[M.draw == d]
    get = lambda role, n=0, k=-1: g[(g.role == role) & (g.level == n) & (g.replicate == k)]["image"].tolist()
    common, out = get("common"), {}
    if not visits:
        out = {f"{n}|base": common + get("archive", n) for n in LEVELS}
        out.update({f"{n}|small": common + get("filler") + get("small", n) for n in SMALL})
    else:
        for k in range(N_REPLICATES):
            order = sorted(common, key=lambda i: R.stable_int(TAG, "removal", d, k, i))
            for n in LEVELS:
                for arm, added in (("new", get("new", 0, k)), ("return", get("return", 0, k))):
                    gone = set(order[:len(added)])  # the same common images leave in both arms
                    out[f"{n}|{arm}|{k}"] = [i for i in common if i not in gone] + get("archive", n) + added
    if {len(set(r)) for r in out.values()} != {ARCHIVE_SIZE}:
        raise AssertionError("A recipe does not keep the archive size")
    return out


def train(args, visits: bool) -> None:
    import torch

    D = paths(args.root)
    out = D["results"] / f"{'visits' if visits else 'archives'}_{args.backbone}.npz"
    if out.exists():
        print(f"{out.name} exists. Each part is run once.")
        return
    design, M, images = load()
    f = torch.load(D["features"] / f"{args.backbone}.pt", map_location="cpu", weights_only=False)
    if f["design_sha256"] != R.sha256_file(DESIGN / "design.json"):
        raise RuntimeError("The feature file does not belong to the frozen design")
    X, y = f["features"].numpy().astype(np.float32), images["y"].to_numpy(np.int64)
    saved, start, done = {}, time.time(), 0
    total = len(design["draws"]) * (len(LEVELS) * 2 * N_REPLICATES if visits else len(LEVELS) + len(SMALL))
    for d in range(len(design["draws"])):
        g = M[M.draw == d]
        v, e = g[g.role == "val"]["image"].to_numpy(), g[g.role == "eval"]["image"].to_numpy()
        r = recipes(M, d, visits)
        preds = np.full((len(r), len(design["seeds"]), len(e)), -1, dtype=np.int16)
        for mi, (name, ids) in enumerate(r.items()):
            for si, seed in enumerate(design["seeds"]):
                head, _, loss = R.train_linear_head(X[ids], y[ids], X[v], y[v], int(seed), args.epochs, 1024, 1e-3)
                preds[mi, si] = R.predict_linear(head, X[e])
            done += 1
            print(f"[{done}/{total}] {args.backbone} draw {d} {name} val_loss={loss:.4f}  about {(time.time() - start) / done * (total - done) / 60:.0f} min left", flush=True)
        saved[f"models_{d}"], saved[f"pred_{d}"] = np.array(list(r)), preds
    D["results"].mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, seeds=np.array(design["seeds"]), **saved)
    print(f"Saved {out}")


# --------------------------------------------------------------------------------------------- scores
def scores(root, backbone: str, visits: bool) -> pd.DataFrame:
    """Recall of every scarce cancer at every target hospital of every draw. A cancer is scored in a draw only if it can be shown at all numbers of hospitals."""
    design, M, images = load()
    D, hospital = paths(root), images["hospital"].to_numpy()
    files = [np.load(D["results"] / f"{k}_{backbone}.npz") for k in (["archives", "visits"] if visits else ["archives"])]
    rows = []
    for d in range(len(design["draws"])):
        e = M[(M.draw == d) & (M.role == "eval")]
        y, h, hit = e["cancer"].to_numpy(), hospital[e["image"]], {}
        for z in files:
            for name, p in zip(z[f"models_{d}"], z[f"pred_{d}"]):
                hit[str(name)] = (p == y).mean(0)
        for (c, t), at in pd.DataFrame(dict(y=y, h=h)).groupby(["y", "h"]).indices.items():
            for n in LEVELS:
                row = dict(draw=d, cancer=design["cancers"][int(c)], target=int(t), hospitals=n, base=hit[f"{n}|base"][at].mean(), small=hit[f"{n}|small"][at].mean() if n in SMALL else np.nan)
                if visits:
                    row.update({arm: np.mean([hit[f"{n}|{arm}|{k}"][at].mean() for k in range(N_REPLICATES)]) for arm in ("new", "return")})
                rows.append(row)
    return pd.DataFrame(rows)


def by_cancer(T: pd.DataFrame, column: str) -> pd.DataFrame:
    """Cancers x numbers of hospitals: mean over draws and target hospitals."""
    return T.groupby(["cancer", "hospitals"])[column].mean().unstack()


def line_of(means: pd.Series):
    """B: the loss of recall for each unit of concentration, from the archives alone (least squares)."""
    x = np.array([CONCENTRATION[n] for n in means.index])
    slope, start = np.polyfit(x, means.to_numpy(), 1)
    fitted = start + slope * x
    return -slope, 1 - ((means - fitted) ** 2).sum() / ((means - means.mean()) ** 2).sum()


# --------------------------------------------------------------------------------------------- forecast
def command_archives(args) -> None:
    train(args, visits=False)


def forecast(T: pd.DataFrame) -> dict:
    """Everything that the account S = a - B C - W / N predicts for the visits, from the archives alone."""
    m, small = by_cancer(T, "base"), by_cancer(T[T.hospitals.isin(SMALL)], "small")
    B, r2 = line_of(m.mean())
    W = np.mean([m[n].mean() - small[n].mean() for n in SMALL]) / (1 / N_SMALL - 1 / N_ARCHIVE)
    more, f = W * (1 / N_ARCHIVE - 1 / (N_ARCHIVE + N_VISIT)), SHARE
    new = {n: B * (CONCENTRATION[n] - (1 - f) ** 2 * CONCENTRATION[n] - f * f) + more for n in LEVELS}
    back = {n: new[n] - 2 * f * (1 - f) * B * HOME[n] for n in LEVELS}
    A = {n: new[n] - back[n] for n in LEVELS}
    named = lambda q: {str(n): round(float(v), 6) for n, v in q.items()}
    return dict(cancers=len(m), recall_of_archives=named(m.mean()), recall_of_small_archives=named(small.mean()), B=round(float(B), 6), W=round(float(W), 6), r2_of_line=round(float(r2), 4), advantage=named(A),
                gain_new=named(new), gain_return=named(back), H1=round(float(A[1]), 6), H2=round(float(A[1] - A[8]), 6), H3=round(float(B * (CONCENTRATION[1] - CONCENTRATION[8]) - more), 6))


def command_forecast(args) -> None:
    D = paths(args.root)
    if list(D["results"].glob("visits_*.npz")):
        raise RuntimeError("Visits have already been trained: a forecast can no longer be made")
    out = dict(version=TAG, design_sha256=R.sha256_file(DESIGN / "design.json"), models={b: dict(archives_sha256=R.sha256_file(D["results"] / f"archives_{b}.npz"), **forecast(scores(args.root, b, False))) for b in BACKBONES})
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    (D["results"] / "forecast.json").write_text(text, encoding="utf-8")
    print(text)
    print(f"SHA-256 of forecast.json: {hashlib.sha256(text.encode()).hexdigest()}")


def command_visits(args) -> None:
    mine = paths(args.root)["results"] / "forecast.json"
    if not FORECAST.exists() or R.sha256_file(FORECAST) != R.sha256_file(mine):
        raise SystemExit("=== The forecast is not in the repository yet. Push it from your computer, run git pull here, and start again. ===")
    train(args, visits=True)


# --------------------------------------------------------------------------------------------- analyze
def estimate(T: pd.DataFrame, terms, level: float, n_boot: int = 5000):
    """terms = [(weight, column, hospitals)]. Each cancer counts once. Student's t interval over cancers, and a bootstrap over target hospitals."""
    from scipy.stats import t as student
    cancers, sites = sorted(T.cancer.unique()), sorted(T.target.unique())
    w = np.random.default_rng(0).multinomial(len(sites), np.ones(len(sites)) / len(sites), n_boot)
    x, reps = 0.0, 0.0
    for a, column, n in terms:
        c = T[T.hospitals == n].groupby(["cancer", "target"])[column].agg(["sum", "size"])
        s, k = (c[v].unstack(fill_value=0).reindex(index=cancers, columns=sites, fill_value=0).to_numpy(float) for v in ("sum", "size"))
        x = x + a * s.sum(1) / k.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = reps + a * (w @ s.T) / (w @ k.T)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = student.ppf(0.5 + level / 200, len(x) - 1)
    lo, hi = np.percentile(np.nanmean(reps, 1), [50 - level / 2, 50 + level / 2])
    return dict(mean=m, low=m - q * se, high=m + q * se, site_low=lo, site_high=hi, t=m / se, p=2 * student.sf(abs(m / se), len(x) - 1), positive=int((x > 0).sum()), n=len(x), values=dict(zip(cancers, x)))


ADVANTAGE = lambda n, w=1.0: [(w, "new", n), (-w, "return", n)]
TESTS = {"H1": ("archive of 1 hospital: 6 patients of a new hospital - 6 more of the known one", ADVANTAGE(1)),
         "H2": ("that advantage, 1 - 8 hospitals", ADVANTAGE(1) + ADVANTAGE(8, -1.0)),
         "H3": ("15 patients of 8 hospitals - 21 patients of 1", [(1.0, "base", 8), (-1.0, "return", 1)])}  # confirmed on the side of zero that was forecast


def verdict(key: str, v: dict, predicted: float) -> str:
    """H1 and H2: both intervals above zero. H3: both intervals on the side of zero that was forecast."""
    side = np.sign(predicted) if key == "H3" else 1
    low, high = sorted((side * min(v["low"], v["site_low"]), side * max(v["high"], v["site_high"])))
    return "CONFIRMED" if low > 0 else "REFUTED" if high < 0 else "NOT CONFIRMED"


def command_analyze(args) -> None:
    D = paths(args.root)
    F = json.loads((D["results"] / "forecast.json").read_text("utf-8"))
    level = 100 - 5 / 3  # three registered tests
    points = []
    for b, name in BACKBONES.items():
        T, f = scores(args.root, b, True), F["models"][b]
        T.to_csv(D["results"] / f"rows_{b}.csv", index=False)
        line = lambda k, v, p: f"| {k} | {p:+.4f} | {v['mean']:+.4f} | [{v['low']:+.4f}, {v['high']:+.4f}] | [{v['site_low']:+.4f}, {v['site_high']:+.4f}] | {v['positive']} of {v['n']} |"
        out = [f"# Hospitals, {name}", "", f"Design SHA-256: {R.sha256_file(DESIGN / 'design.json')}. Forecast SHA-256: {R.sha256_file(D['results'] / 'forecast.json')}. {T.cancer.nunique()} cancers, {T.target.nunique()} target hospitals.", "",
               "## Registered tests (98.3% intervals; both count)", "", "| Quantity | Forecast | Measured | Interval over cancers | Interval over hospitals | Cancers above zero |", "|---|---|---|---|---|---|"]
        verdicts = []
        for k, (label, terms) in TESTS.items():
            v = estimate(T, terms, level)
            out.append(line(f"{k}: {label}", v, f[k]))
            verdicts.append(f"**{k} {verdict(k, v, f[k])}** (t = {v['t']:.2f}, P = {v['p']:.2g})\n")
        out += ["", *verdicts, "## The curve (95% intervals)", "", "| Hospitals | Recall before | Gain, new hospital: forecast | measured | Gain, return visit: forecast | measured | Advantage: forecast | measured | Over cancers | Over hospitals | Above zero |", "|" + "---|" * 11]
        for n in LEVELS:
            v, g = estimate(T, ADVANTAGE(n), 95), T[T.hospitals == n].groupby("cancer")[["base", "new", "return"]].mean().mean()
            q = {k: f[k][str(n)] for k in ("gain_new", "gain_return", "advantage")}
            points += [(b, n, "advantage", q["advantage"], v["mean"]), (b, n, "gain_new", q["gain_new"], g["new"] - g.base), (b, n, "gain_return", q["gain_return"], g["return"] - g.base)]
            out.append(f"| {n} | {g.base:.3f} | {q['gain_new']:+.3f} | {g['new'] - g.base:+.3f} | {q['gain_return']:+.3f} | {g['return'] - g.base:+.3f} | {q['advantage']:+.4f} | {v['mean']:+.4f} | [{v['low']:+.4f}, {v['high']:+.4f}] | [{v['site_low']:+.4f}, {v['site_high']:+.4f}] | {v['positive']} of {v['n']} |")
        (D["results"] / f"report_{b}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        print("\n".join(out))
    P = pd.DataFrame(points, columns=["model", "hospitals", "quantity", "predicted", "measured"])
    P.to_csv(D["results"] / "predicted_and_measured.csv", index=False)
    text = ["", "## Forecast and measured", ""]
    for label, use in (("five advantages", P.quantity == "advantage"), ("ten gains", P.quantity != "advantage")):
        text += [f"- {label}, {name}: R2 against the line of equality {agreement(q)[0]:.2f}, slope through the origin {agreement(q)[1]:.2f}" for name, q in [*((BACKBONES[b], q) for b, q in P[use].groupby("model")), ("both image models", P[use])]]
    (D["results"] / "agreement.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


def agreement(q: pd.DataFrame):
    p, m = q.predicted.to_numpy(), q.measured.to_numpy()
    return 1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum(), (p @ m) / (p @ p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "download", "extract", "archives", "forecast", "visits", "analyze"])
    ap.add_argument("--root", default="/root/autodl-tmp")
    ap.add_argument("--list")
    ap.add_argument("--backbone", choices=list(BACKBONES), default="resnet50")
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.command == "prepare":
        import hospitals_design
        return hospitals_design.prepare(a)
    {"download": command_download, "extract": command_extract, "archives": command_archives, "forecast": command_forecast, "visits": command_visits, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
