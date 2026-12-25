"""Camera traps: the registered test of the narrow and wide archives with the whole network trained (PLAN.md, part 3).

Image lists, draws, targets and the two tests are those of design_places/ (iwildcam/code/PLACES_TEST_PLAN.md). Instead of a linear classifier on frozen
features, all weights of a ResNet-50 are trained from the ImageNet weights for every one of the 208 training sets.

  python cameras_network.py pixels|train|analyze --task-root "$TASK_ROOT"

It can be stopped and started again: finished draws are kept, and no model is trained twice.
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

SIDE, CROP, EPOCHS, BATCH, LR, DECAY, SEED = 256, 224, 8, 64, 2e-4, 1e-4, 0
PLACES_PATHS = P.paths


def paths(layout: R.Layout) -> dict[str, Path]:
    return {"pixels": layout.features_dir / f"pixels_places_{SIDE}.npy", "results": layout.root / "results_locked_network"}


def command_pixels(args) -> None:
    """All images of the test, resized once to 256 x 256 and kept as bytes."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    images = P.load_design(layout)[2]
    if D["pixels"].exists():
        print("The images are already resized.")
        return
    layout.features_dir.mkdir(parents=True, exist_ok=True)
    part = D["pixels"].with_suffix(".part.npy")
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(images), SIDE, SIDE, 3))
    files = [layout.data_dir / "train" / str(f) for f in images["filename"]]

    def one(i: int) -> None:
        with Image.open(files[i]) as im:
            im.draft("RGB", (2 * SIDE, 2 * SIDE))
            out[i] = np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC))

    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(one, range(len(files)), chunksize=32)):
            if i % 10000 == 9999:
                print(f"  image {i + 1}/{len(files)}  about {(time.time() - start) / (i + 1) * (len(files) - i - 1) / 60:.0f} min left", flush=True)
    out.flush()
    del out
    part.rename(D["pixels"])
    print("=== IMAGES RESIZED ===")


def train_network(x, y, train, val, epochs: int, make):
    """x: all images of the draw as bytes; train, val: rows of x. Returns the network of the epoch with the lowest loss on the validation images, the rule of
    the other camera models."""
    import torch
    from torch.nn.functional import cross_entropy

    device, amp = x.device, x.device.type == "cuda"
    R.set_reproducible_seed(SEED)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    net = make().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    steps, crop = -(-len(train) // BATCH), x.shape[2] * CROP // SIDE
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    g = torch.Generator().manual_seed(SEED)
    best = (float("inf"), -1, None)
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(train), generator=g).split(BATCH):
            i, j = (int(v) for v in torch.randint(0, x.shape[2] - crop + 1, (2,), generator=g))
            flip = torch.rand(len(ids), generator=g) < 0.5
            rows = train[ids.to(device)]
            b = x[rows][:, :, i:i + crop, j:j + crop]
            b = normalize(torch.where(flip.to(device)[:, None, None, None], b.flip(3), b))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = cross_entropy(net(b), y[rows])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        value = float(cross_entropy(logits(net, x, val), y[val]))
        if not np.isfinite(value):
            raise RuntimeError("The training diverged")
        if value < best[0]:
            best = (value, epoch, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    return net, best[0], best[1]


def normalize(b):
    import torch
    mean, std = (torch.tensor(v, device=b.device)[None, :, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return ((b.float() / 255 - mean) / std).contiguous(memory_format=torch.channels_last)


def logits(net, x, rows):
    import torch
    net.eval()
    with torch.inference_mode(), torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return torch.cat([net(normalize(x[r])).float() for r in rows.split(256)])


def resnet():
    import torch
    from torchvision.models import ResNet50_Weights, resnet50
    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Linear(net.fc.in_features, R.N_CLASSES)
    return net


def command_train(args) -> None:
    import torch

    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    design, M, images = P.load_design(layout)
    pixels = np.load(D["pixels"], mmap_mode="r")
    row, label = {int(s): i for i, s in enumerate(images["sample_id"])}, images["y"].to_numpy()
    D["results"].mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    start, done, total = time.time(), 0, 0
    todo = [d for d in range(len(design["draws"])) if not (D["results"] / f"draw_{d}.npz").exists()]
    for d in todo:
        r = P.draw_recipes(M, d)
        total = total or len(r) * len(todo)
        of = lambda role: M[(M.draw == d) & (M.role == role)]["sample_id"].astype(int).tolist()
        ids = sorted({i for v in r.values() for i in v} | set(of("val")) | set(of("eval")))
        where = {i: k for k, i in enumerate(ids)}
        x = torch.from_numpy(pixels[[row[i] for i in ids]]).permute(0, 3, 1, 2).contiguous().to(device)  # bytes
        y = torch.from_numpy(label[[row[i] for i in ids]].astype(np.int64)).to(device)
        at = lambda v: torch.tensor([where[i] for i in v], device=device)
        v, e = at(of("val")), at(of("eval"))
        preds, log = np.full((len(r), 1, len(e)), -1, dtype=np.int16), []
        for m, (name, members) in enumerate(r.items()):
            net, loss, epoch = train_network(x, y, at(members), v, args.epochs, resnet)
            preds[m, 0] = logits(net, x, e).argmax(1).cpu().numpy()
            log.append((name, loss, epoch))
            done += 1
            print(f"[{done}/{total}] draw {d} {name} val_loss={loss:.4f} epoch={epoch + 1}  about {(time.time() - start) / done * (total - done) / 60:.0f} min left", flush=True)
        part = D["results"] / f"draw_{d}.part.npz"
        np.savez_compressed(part, models=np.array(list(r)), pred=preds, val_loss=np.array([q[1] for q in log]), epoch=np.array([q[2] for q in log]))
        part.rename(D["results"] / f"draw_{d}.npz")
        del x, y
    saved = {}
    for d in range(len(design["draws"])):
        z = np.load(D["results"] / f"draw_{d}.npz")
        saved[f"models_{d}"], saved[f"pred_{d}"] = z["models"], z["pred"]
    np.savez_compressed(D["results"] / "predictions_places.npz", seeds=np.array([SEED]), **saved)
    print("=== NETWORKS DONE ===")


def command_analyze(args) -> None:
    layout = R.Layout(Path(args.task_root))
    D = paths(layout)
    P.paths = lambda l: {**PLACES_PATHS(l), "results": D["results"]}
    P.command_analyze(argparse.Namespace(task_root=args.task_root, bootstrap=5000))
    T = pd.read_csv(D["results"] / "places_rows.csv").groupby("animal").mean(numeric_only=True)
    c = json.loads((HERE / "parameters.json").read_text("utf-8"))["network"]
    narrow, wide = T.few_base.mean(), T.many_base.mean()
    B = (wide - narrow) / (c["narrow"] - c["wide"])
    lines = ["", "## The account of the paper, by the rule fixed in PLAN.md", "", f"B from the two archives alone: {B:.4f} (recall {narrow:.3f} and {wide:.3f}).", "",
             "| Archive | Predicted advantage of the new place | Measured |", "|---|---|---|",
             f"| narrow | {B * c['narrow_drop']:+.4f} | {(T.few_new - T.few_same).mean():+.4f} |", f"| wide | {B * c['wide_drop']:+.4f} | {(T.many_new - T.many_same).mean():+.4f} |", ""]
    with open(D["results"] / "places_report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pixels", "train", "analyze"])
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"pixels": command_pixels, "train": command_train, "analyze": command_analyze}[a.command](a)


if __name__ == "__main__":
    main()
