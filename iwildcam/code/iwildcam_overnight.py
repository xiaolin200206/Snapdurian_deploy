"""Two robustness checks of the camera results (see OVERNIGHT_PLAN.md).

  1. False alarms: the places test is trained again with the same features, lists and seeds, and also scored on a natural
     sample of images from the held-out locations, to see how often other images are called the animal.
  2. Another image model: the places test and the places curve are repeated with a ViT-B/16 trained on other data.

  python iwildcam_overnight.py weights|extract|train|analyze --task-root "$TASK_ROOT"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import iwildcam_places_curve as Q
import iwildcam_places_test as P
import iwildcam_replication as R

RUNS = ("places_resnet50", "places_vit", "curve_vit")
P_PATHS, Q_PATHS = P.paths, Q.paths


def paths(layout: R.Layout) -> dict[str, Path]:
    d = layout.root / "design_overnight"
    return {"design": d / "design_overnight.json", "negatives": d / "negatives.csv", "images": d / "images_overnight.csv",
            "results": layout.root / "results_overnight", "resnet50": layout.features_dir / "resnet50_448_overnight.pt",
            "vit": layout.features_dir / "vit_b16_swag_224_overnight.pt"}


def load(layout: R.Layout):
    D = paths(layout)
    design = json.loads(D["design"].read_text("utf-8"))
    for key, file in (("negatives_sha256", D["negatives"]), ("images_sha256", D["images"]),
                      ("places_design_sha256", P_PATHS(layout)["design"]), ("curve_design_sha256", Q_PATHS(layout)["design"])):
        if design[key] != R.sha256_file(file):
            raise RuntimeError(f"{file.name} was changed after the design was frozen")
    return design, pd.read_csv(D["negatives"]), pd.read_csv(D["images"])


def vit():
    from torchvision.models import ViT_B_16_Weights, vit_b_16
    return vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)


def command_weights(args) -> None:
    for attempt in range(40):
        try:
            vit()
            print("=== ViT WEIGHTS OK ===", flush=True)
            return
        except Exception as error:  # a slow connection: try again
            print(f"Download attempt {attempt + 1} failed: {error}", flush=True)
            time.sleep(15)
    raise RuntimeError("The ViT weights could not be downloaded")


def embed(model, frame: pd.DataFrame, layout: R.Layout, transform, workers: int):
    import torch
    from torch.utils.data import DataLoader

    model = model.cuda().eval()
    loader = DataLoader(R.ImageRowsDataset(frame, layout.data_dir, transform), batch_size=128, num_workers=workers, pin_memory=True)
    xs, ys, ids = [], [], []
    with torch.inference_mode():
        for i, (x, y, sid) in enumerate(loader):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                xs.append(model(x.cuda(non_blocking=True)).cpu().to(torch.float16))
            ys.append(y); ids.append(sid.to(torch.int64))
            if i % 50 == 0:
                print(f"  batch {i}/{len(loader)}", flush=True)
    return dict(features=torch.cat(xs), labels=torch.cat(ys), sample_ids=torch.cat(ids))


def resnet_payloads(layout: R.Layout) -> list[dict]:
    import torch
    return P.known_features(layout) + [torch.load(p(layout)["features"], map_location="cpu", weights_only=False) for p in (P_PATHS, Q_PATHS)]


def command_extract(args) -> None:
    import torch
    from torchvision import transforms
    from torchvision.models import ResNet50_Weights, resnet50

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    _, _, images = load(layout)
    sha = R.sha256_file(D["design"])
    if not D["resnet50"].exists():
        have = {int(i) for q in resnet_payloads(layout) for i in q["sample_ids"].tolist()}
        new = images[~images.sample_id.isin(have)]
        print(f"Extracting {len(new)} images with ResNet-50.")
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
        torch.save(dict(embed(model, new, layout, R.eval_transform(), args.workers), design_sha256=sha), D["resnet50"])
    if not D["vit"].exists():
        print(f"Extracting {len(images)} images with ViT-B/16.")
        model = vit()
        model.heads = torch.nn.Identity()
        small = transforms.Compose([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                                    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        torch.save(dict(embed(model, images, layout, small, args.workers), design_sha256=sha), D["vit"])
    print("Features saved.")


def command_train(args) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    _, negatives, _ = load(layout)
    places, PM, _ = P.load_design(layout)
    _, QM, _, _ = Q.load(layout)
    sha = R.sha256_file(D["design"])
    night = {b: torch.load(D[b], map_location="cpu", weights_only=False) for b in ("resnet50", "vit")}
    if any(q["design_sha256"] != sha for q in night.values()):
        raise RuntimeError("A feature file does not belong to the frozen design")
    D["results"].mkdir(parents=True, exist_ok=True)
    of = lambda d, role: PM[(PM.draw == d) & (PM.role == role)]["sample_id"].astype(int).tolist()
    n_draws = len(places["draws"])
    for run in RUNS:
        out = D["results"] / f"predictions_{run}.npz"
        if out.exists():
            print(f"{run} is already done.")
            continue
        payloads = resnet_payloads(layout) + [night["resnet50"]] if run.endswith("resnet50") else [night["vit"]]
        lookup, X, Y = R.feature_lookup({k: torch.cat([q[k] for q in payloads]) for k in ("features", "labels", "sample_ids")})
        rows = lambda ids: R.select_feature_rows([int(i) for i in ids], lookup, X, Y)
        saved, start = {}, time.time()
        for d in range(n_draws):
            recipes = P.draw_recipes(PM, d) if run.startswith("places") else Q.draw_recipes(QM, of(d, "common"), d)
            vx, vy = rows(of(d, "val"))
            ex = rows(of(d, "eval"))[0]
            nx = rows(negatives[negatives.draw == d]["sample_id"])[0]
            score = {"pred": ex, "negative": nx} if run.startswith("places") else {"pred": ex}
            preds = {k: np.full((len(recipes), len(args.seeds), len(x)), -1, dtype=np.int16) for k, x in score.items()}
            for mi, ids in enumerate(recipes.values()):
                tx, ty = rows(ids)
                for si, seed in enumerate(args.seeds):
                    head, _, _ = R.train_linear_head(tx, ty, vx, vy, int(seed), args.epochs, 1024, 1e-3)
                    for k, x in score.items():
                        preds[k][mi, si] = R.predict_linear(head, x)
            saved[f"models_{d}"] = np.array(list(recipes))
            saved.update({f"{k}_{d}": v for k, v in preds.items()})
            print(f"{run}: draw {d + 1}/{n_draws}  about {(time.time() - start) / (d + 1) * (n_draws - d - 1) / 60:.0f} min left in this part", flush=True)
        np.savez_compressed(out, seeds=np.array(args.seeds), **saved)
        del X, Y, lookup


def false_alarms(layout: R.Layout, run: str) -> list[str]:
    """Recall, false alarms and F1 at the natural mix of images. Each animal counts once; +/- is the standard error over animals."""
    D = paths(layout)
    design, negatives, images = load(layout)
    places, PM, _ = P.load_design(layout)
    info = images.set_index("sample_id")
    z = np.load(D["results"] / f"predictions_{run}.npz")
    rows = []
    for q in places["draws"]:
        d = q["draw"]
        at = {str(m): i for i, m in enumerate(z[f"models_{d}"])}
        e, n = PM[(PM.draw == d) & (PM.role == "eval")], negatives[negatives.draw == d]
        ea, ep = e["animal"].to_numpy(), info.loc[e["sample_id"], "location"].to_numpy()
        ny, np_ = info.loc[n["sample_id"], "y"].to_numpy(), info.loc[n["sample_id"], "location"].to_numpy()
        for k in range(P.N_REPLICATES):
            used = [a["new_places"][k] for a in q["animals"]]
            ke, kn = ~np.isin(ep, used), ~np.isin(np_, used)
            for a in q["animals"]:
                y = a["animal"]
                share = design["natural_share"][str(d)][str(y)]
                me, mn = ke & (ea == y), kn & (ny != y)
                for v in P.VARIANTS:
                    for arm in ("base", "new", "same"):
                        m = at[f"{v}|base"] if arm == "base" else at[f"{v}|{arm}|{k}"]
                        hit = pd.Series((z[f"pred_{d}"][m][:, me] == y).mean(0)).groupby(ep[me]).mean().mean()
                        alarm = (z[f"negative_{d}"][m][:, mn] == y).mean()
                        found = share * hit
                        rows.append((y, v, arm, hit, alarm, 2 * found / max(found + (1 - share) * alarm + share, 1e-12)))
    T = pd.DataFrame(rows, columns=["animal", "archive", "arm", "recall", "alarm", "f1"]).groupby(["archive", "arm", "animal"]).mean()
    T.reset_index().to_csv(D["results"] / f"false_alarms_{run}.csv", index=False)
    lines = [f"## False alarms, {run}", "", "| Archive | Added | Recall | False alarms per 1,000 other images | F1 at the natural mix |", "|---|---|---|---|---|"]
    for v, label in (("few", "3 places"), ("many", "many places")):
        for arm, name in (("base", "nothing"), ("new", "new place"), ("same", "same places")):
            g = T.loc[(v, arm)]
            lines.append(f"| {label} | {name} | {g.recall.mean():.3f} | {1000 * g.alarm.mean():.2f} | {g.f1.mean():.3f} |")
    lines.append("")
    for column, scale, unit in (("recall", 1, ""), ("alarm", 1000, " per 1,000"), ("f1", 1, "")):
        few = (T.loc[("few", "new"), column] - T.loc[("few", "same"), column]) * scale
        gap = few - (T.loc[("many", "new"), column] - T.loc[("many", "same"), column]) * scale
        for name, x in (("new - same with 3 places", few), ("that difference, 3 places - many places", gap)):
            lines.append(f"- {column}: {name} {x.mean():+.3f}{unit} +/- {x.std(ddof=1) / np.sqrt(len(x)):.3f}, above zero for {(x > 0).sum()} of {len(x)}")
    return lines + [""]


def command_analyze(args) -> None:
    import contextlib
    import io

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    report = [f"# Robustness checks\n\nDesign SHA-256: {R.sha256_file(D['design'])}.\n"]
    old = P_PATHS(layout)["results"] / "predictions_places.npz"
    if old.exists():
        a, b = np.load(old), np.load(D["results"] / "predictions_places_resnet50.npz")
        same = np.mean([(a[f"pred_{d}"] == b[f"pred_{d}"]).mean() for d in range(sum(k.startswith("pred_") for k in a.files))])
        report.append(f"The repeated ResNet-50 run gives the same answer as the registered run for {100 * same:.2f}% of the predictions.\n")
    for run, module, original, name in (("places_vit", P, P_PATHS, "predictions_places.npz"), ("curve_vit", Q, Q_PATHS, "predictions_curve.npz")):
        folder = D["results"] / run
        folder.mkdir(exist_ok=True)
        (folder / name).write_bytes((D["results"] / f"predictions_{run}.npz").read_bytes())
        if module is P:
            P.paths = lambda l, o=original, f=folder: {**o(l), "results": f}
        else:
            Q.paths = lambda l, o=original, f=folder: {**o(l), "results": f}
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            module.command_analyze(argparse.Namespace(task_root=args.task_root, bootstrap=5000))
        P.paths, Q.paths = P_PATHS, Q_PATHS
        (folder / name).unlink()
        report.append(f"\n---\n\n# REPEATED WITH ViT-B/16: {run}\n\n" + text.getvalue())
    report.append("\n---\n")
    for run in ("places_resnet50", "places_vit"):
        report += false_alarms(layout, run)
    (D["results"] / "overnight_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["weights", "extract", "train", "analyze"])
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    {"weights": command_weights, "extract": command_extract, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
