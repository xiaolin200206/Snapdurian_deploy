#!/usr/bin/env python3
"""Sequential cross-location replication on WILDS-iWildCam v2.0.

The design mirrors an equal-size acquisition comparison:

    previous recipe  vs.  previous recipe - B corpus images + B current-site images

Both models are evaluated only on the next camera location. Camera sequences are
kept intact across adaptation/evaluation splits and are the bootstrap unit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


ID_SPLITS = {"train", "id_val", "id_test"}
N_CLASSES = 182
IMAGE_SIZE = 448


def stable_int(*parts: object, modulo: int = 2**63 - 1) -> int:
    text = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big") % modulo


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: Sequence[int]) -> str:
    a = np.asarray(sorted(int(x) for x in ids), dtype=np.int64)
    return hashlib.sha256(a.tobytes()).hexdigest()[:20]


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / "iwildcam_v2.0"

    @property
    def metadata(self) -> Path:
        return self.data_dir / "metadata.csv"

    @property
    def design_dir(self) -> Path:
        return self.root / "design"

    @property
    def features_dir(self) -> Path:
        return self.root / "features"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def universe_csv(self) -> Path:
        return self.design_dir / "universe.csv"

    @property
    def design_json(self) -> Path:
        return self.design_dir / "design.json"

    def ensure_output_dirs(self) -> None:
        for p in (
            self.design_dir,
            self.features_dir,
            self.models_dir,
            self.results_dir,
            self.logs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


def read_metadata(layout: Layout) -> pd.DataFrame:
    if not layout.metadata.exists():
        raise FileNotFoundError(
            f"Missing {layout.metadata}. Extract iWildCam v2.0 first."
        )
    df = pd.read_csv(layout.metadata)
    required = {
        "filename",
        "y",
        "split",
        "location_remapped",
        "sequence_remapped",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv missing columns: {sorted(missing)}")
    df = df.reset_index().rename(columns={"index": "sample_id"})
    df["sample_id"] = df["sample_id"].astype(int)
    df["y"] = df["y"].astype(int)
    df["location"] = df["location_remapped"].astype(int)
    df["sequence"] = df["sequence_remapped"].astype(int)
    return df


def deterministic_sort(df: pd.DataFrame, namespace: str) -> pd.DataFrame:
    keys = [
        stable_int(namespace, int(sid), str(filename))
        for sid, filename in zip(df["sample_id"], df["filename"])
    ]
    out = df.assign(_hash=keys).sort_values(["_hash", "sample_id"])
    return out.drop(columns="_hash")


def split_location_by_sequence(
    loc_df: pd.DataFrame, namespace: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seqs = sorted(
        (int(x) for x in loc_df["sequence"].unique()),
        key=lambda x: (stable_int(namespace, x), x),
    )
    if len(seqs) < 2:
        return loc_df.iloc[0:0].copy(), loc_df.copy()
    cut = len(seqs) // 2
    adapt_seqs = set(seqs[:cut])
    adapt = loc_df[loc_df["sequence"].isin(adapt_seqs)].copy()
    evaluation = loc_df[~loc_df["sequence"].isin(adapt_seqs)].copy()
    return adapt, evaluation


def frequent_labels(df: pd.DataFrame, min_images: int, min_sequences: int) -> set[int]:
    if df.empty:
        return set()
    stats = df.groupby("y").agg(
        n_images=("sample_id", "size"), n_sequences=("sequence", "nunique")
    )
    keep = stats[
        (stats["n_images"] >= min_images)
        & (stats["n_sequences"] >= min_sequences)
    ]
    return set(int(x) for x in keep.index)


def enumerate_paths(
    locations: Sequence[int],
    site_info: dict[int, dict],
    min_shared: int,
) -> list[tuple[tuple, tuple[int, int, int, int]]]:
    found: list[tuple[tuple, tuple[int, int, int, int]]] = []
    for path in itertools.permutations(locations, 4):
        overlaps = []
        valid = True
        for a, b in zip(path[:-1], path[1:]):
            shared = site_info[a]["adapt_labels"] & site_info[b]["core_labels"]
            n = len(shared)
            if n < min_shared:
                valid = False
                break
            overlaps.append(n)
        if not valid:
            continue
        min_eval = min(site_info[x]["n_eval"] for x in path[1:])
        min_adapt = min(site_info[x]["n_adapt"] for x in path[:-1])
        score = (min(overlaps), sum(overlaps), min_eval, min_adapt)
        found.append((score, tuple(int(x) for x in path)))
    found.sort(key=lambda z: (-z[0][0], -z[0][1], -z[0][2], -z[0][3], z[1]))
    return found


def select_two_paths(
    candidate_locations: Sequence[int],
    site_info: dict[int, dict],
    global_label_counts: Counter,
    location_label_counts: dict[int, Counter],
    min_corpus_per_core: int,
) -> tuple[list[tuple[int, int, int, int]], int]:
    for min_shared in (2, 1):
        paths = enumerate_paths(candidate_locations, site_info, min_shared)
        if not paths:
            continue
        # Jointly choose two disjoint high-ranked paths. Restricting to the best
        # 3,000 is deterministic and keeps the pair search cheap.
        paths = paths[:3000]
        best = None
        for i, (score_a, path_a) in enumerate(paths):
            set_a = set(path_a)
            for score_b, path_b in paths[i + 1 :]:
                if set_a.isdisjoint(path_b):
                    selected = set_a | set(path_b)
                    required = set()
                    for path in (path_a, path_b):
                        for loc in path[1:]:
                            required |= site_info[loc]["core_labels"]
                    coverage_ok = all(
                        global_label_counts[y]
                        - sum(location_label_counts.get(loc, Counter())[y] for loc in selected)
                        >= min_corpus_per_core
                        for y in required
                    )
                    if not coverage_ok:
                        continue
                    joint = (
                        min(score_a[0], score_b[0]),
                        score_a[1] + score_b[1],
                        min(score_a[2], score_b[2]),
                        min(score_a[3], score_b[3]),
                    )
                    record = (joint, tuple(sorted((path_a, path_b))))
                    if best is None:
                        best = record
                    else:
                        old_joint, old_paths = best
                        if joint > old_joint or (joint == old_joint and record[1] < old_paths):
                            best = record
                    break
        if best is not None:
            return [tuple(x) for x in best[1]], min_shared
    raise RuntimeError(
        "Could not form two disjoint four-location paths. "
        "Try --budget 100 or inspect design/location_summary.csv."
    )


def enforce_required_labels(
    selected: pd.DataFrame,
    pool: pd.DataFrame,
    required_labels: set[int],
    min_per_label: int,
    namespace: str,
) -> pd.DataFrame:
    target_size = len(selected)
    selected_ids = set(int(x) for x in selected["sample_id"])
    extras = []
    counts = Counter(int(x) for x in selected["y"])
    for y in sorted(required_labels):
        need = max(0, min_per_label - counts[y])
        if need == 0:
            continue
        candidates = pool[(pool["y"] == y) & (~pool["sample_id"].isin(selected_ids))]
        candidates = deterministic_sort(candidates, f"{namespace}|label={y}").head(need)
        extras.append(candidates)
        selected_ids.update(int(x) for x in candidates["sample_id"])
    if extras:
        selected = pd.concat([selected, *extras], ignore_index=True)
    selected = selected.drop_duplicates("sample_id")

    # Keep the corpus at exactly the requested size. First lock the required
    # quota for every target-core label, then fill all remaining slots by the
    # original deterministic corpus ordering.
    protected_parts = []
    for y in sorted(required_labels):
        protected_parts.append(
            deterministic_sort(
                selected[selected["y"] == y], f"{namespace}|protect={y}"
            ).head(min_per_label)
        )
    protected = (
        pd.concat(protected_parts, ignore_index=True)
        if protected_parts
        else selected.iloc[0:0].copy()
    ).drop_duplicates("sample_id")
    if len(protected) > target_size:
        raise RuntimeError(
            "Required core-label quotas exceed the requested corpus size"
        )
    protected_ids = set(int(x) for x in protected["sample_id"])
    remaining = selected[~selected["sample_id"].isin(protected_ids)]
    remaining = deterministic_sort(remaining, f"{namespace}|fill").head(
        target_size - len(protected)
    )
    final = pd.concat([protected, remaining], ignore_index=True).drop_duplicates(
        "sample_id"
    )
    if len(final) != target_size:
        raise RuntimeError(
            f"Corpus quota enforcement returned {len(final)} rows, expected {target_size}"
        )
    return final


def command_prepare(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.task_root))
    layout.ensure_output_dirs()
    if layout.design_json.exists() and layout.universe_csv.exists() and not args.force:
        print(f"Existing frozen design found at {layout.design_json}; keeping it unchanged.")
        print(f"Design SHA-256: {sha256_file(layout.design_json)}")
        return
    df = read_metadata(layout)

    id_df = df[df["split"].isin(ID_SPLITS)].copy()
    if id_df.empty:
        raise RuntimeError("No train/id_val/id_test rows found")

    location_summary = (
        id_df.groupby("location")
        .agg(
            n_images=("sample_id", "size"),
            n_sequences=("sequence", "nunique"),
            n_classes=("y", "nunique"),
        )
        .reset_index()
        .sort_values(["n_images", "location"], ascending=[False, True])
    )
    location_summary.to_csv(layout.design_dir / "location_summary.csv", index=False)

    site_info: dict[int, dict] = {}
    for loc, loc_df in id_df.groupby("location"):
        loc = int(loc)
        adapt, evaluation = split_location_by_sequence(
            loc_df, f"site-split-v1|location={loc}"
        )
        adapt_labels = frequent_labels(adapt, min_images=10, min_sequences=2)
        core_labels = frequent_labels(evaluation, min_images=20, min_sequences=3)
        if len(core_labels) < 2:
            core_labels = frequent_labels(evaluation, min_images=10, min_sequences=2)
        site_info[loc] = {
            "adapt": adapt,
            "evaluation": evaluation,
            "n_adapt": len(adapt),
            "n_eval": len(evaluation),
            "n_sequences": int(loc_df["sequence"].nunique()),
            "adapt_labels": adapt_labels,
            "core_labels": core_labels,
        }

    candidates = [
        loc
        for loc, x in site_info.items()
        if x["n_adapt"] >= args.budget
        and x["n_eval"] >= max(200, args.budget)
        and x["n_sequences"] >= 10
        and len(x["adapt_labels"]) >= 2
        and len(x["core_labels"]) >= 2
    ]
    candidates.sort(
        key=lambda loc: (
            -min(site_info[loc]["n_adapt"], site_info[loc]["n_eval"]),
            -site_info[loc]["n_sequences"],
            loc,
        )
    )
    candidates = candidates[: args.max_candidates]
    if len(candidates) < 8:
        raise RuntimeError(
            f"Only {len(candidates)} eligible locations. Try --budget 100."
        )

    train_eligible_mask = ~id_df["sequence"].map(
        lambda x: stable_int("corpus-sequence-split-v1", int(x), modulo=10) == 0
    )
    coverage_df = id_df[train_eligible_mask]
    global_label_counts = Counter(int(x) for x in coverage_df["y"])
    location_label_counts = {
        int(loc): Counter(int(x) for x in loc_df["y"])
        for loc, loc_df in coverage_df.groupby("location")
    }
    chains, min_shared = select_two_paths(
        candidates,
        site_info,
        global_label_counts,
        location_label_counts,
        args.min_corpus_per_core,
    )
    selected_locations = set(itertools.chain.from_iterable(chains))

    # Corpus is restricted to the same original ID family, excludes every chain
    # site, and is split by full camera sequence before any image sampling.
    corpus_pool = id_df[~id_df["location"].isin(selected_locations)].copy()
    val_sequence = corpus_pool["sequence"].map(
        lambda x: stable_int("corpus-sequence-split-v1", int(x), modulo=10) == 0
    )
    corpus_val_pool = corpus_pool[val_sequence].copy()
    corpus_train_pool = corpus_pool[~val_sequence].copy()
    corpus_train = deterministic_sort(corpus_train_pool, "corpus-train-v1").head(
        args.corpus_size
    )
    corpus_val = deterministic_sort(corpus_val_pool, "corpus-val-v1").head(
        args.val_size
    )

    required_labels = set()
    for chain in chains:
        for loc in chain[1:]:
            required_labels |= site_info[loc]["core_labels"]
    corpus_train = enforce_required_labels(
        corpus_train,
        corpus_train_pool,
        required_labels,
        args.min_corpus_per_core,
        "corpus-required-v1",
    )
    final_corpus_counts = Counter(int(x) for x in corpus_train["y"])
    undercovered = {
        int(y): int(final_corpus_counts[y])
        for y in required_labels
        if final_corpus_counts[y] < args.min_corpus_per_core
    }
    if undercovered:
        raise RuntimeError(
            "Core labels are underrepresented in the frozen corpus: "
            + json.dumps(undercovered, sort_keys=True)
        )

    universe_parts = []

    def add_part(part: pd.DataFrame, role: str, chain: int = -1, position: int = -1):
        keep = part[
            ["sample_id", "filename", "y", "split", "location", "sequence"]
        ].copy()
        keep["role"] = role
        keep["chain"] = chain
        keep["position"] = position
        universe_parts.append(keep)

    add_part(corpus_train, "corpus_train")
    add_part(corpus_val, "corpus_val")

    chain_records = []
    for chain_idx, chain in enumerate(chains):
        sites = []
        for pos, loc in enumerate(chain):
            info = site_info[loc]
            adapt = deterministic_sort(
                info["adapt"], f"chain={chain_idx}|position={pos}|adapt-v1"
            ).head(args.budget)
            evaluation = info["evaluation"].copy()
            add_part(adapt, "adapt", chain_idx, pos)
            add_part(evaluation, "evaluation", chain_idx, pos)
            sites.append(
                {
                    "position": pos,
                    "location": int(loc),
                    "n_adapt": int(len(adapt)),
                    "n_evaluation": int(len(evaluation)),
                    "n_eval_sequences": int(evaluation["sequence"].nunique()),
                    "adapt_labels": sorted(int(x) for x in info["adapt_labels"]),
                    "core_labels": sorted(int(x) for x in info["core_labels"]),
                }
            )
        chain_records.append({"chain": chain_idx, "sites": sites})

    universe = pd.concat(universe_parts, ignore_index=True)
    duplicate_ids = universe[universe.duplicated("sample_id", keep=False)]
    if not duplicate_ids.empty:
        # A sample can only occur twice if metadata itself is malformed or a site
        # accidentally crossed roles. Fail rather than silently deduplicate.
        raise RuntimeError(
            "Duplicate sample IDs across frozen roles: "
            + str(duplicate_ids["sample_id"].head(10).tolist())
        )
    universe = universe.sort_values("sample_id").reset_index(drop=True)
    universe.to_csv(layout.universe_csv, index=False)

    design = {
        "design_version": "iwildcam-sequential-swap-v1",
        "created_unix": int(time.time()),
        "dataset": "WILDS-iWildCam v2.0",
        "metadata_sha256": sha256_file(layout.metadata),
        "metadata_rows": int(len(df)),
        "eligible_splits": sorted(ID_SPLITS),
        "excluded_official_ood_splits": ["val", "test"],
        "image_size": IMAGE_SIZE,
        "n_classes": N_CLASSES,
        "budget": int(args.budget),
        "nominal_corpus_size": int(args.corpus_size),
        "actual_corpus_size": int(len(corpus_train)),
        "corpus_val_size": int(len(corpus_val)),
        "min_shared_frequent_labels": int(min_shared),
        "selection_uses_model_results": False,
        "primary_metric": "target_core_macro_recall",
        "seeds": [0, 1, 2],
        "chains": chain_records,
    }
    layout.design_json.write_text(
        json.dumps(design, indent=2, sort_keys=True), encoding="utf-8"
    )
    digest = sha256_file(layout.design_json)
    (layout.design_dir / "DESIGN_SHA256.txt").write_text(
        f"{digest}  design.json\n", encoding="utf-8"
    )

    print(json.dumps(design, indent=2))
    print(f"\nFrozen universe: {layout.universe_csv} ({len(universe)} rows)")
    print(f"Design SHA-256: {digest}")
    print("Do not rerun prepare after inspecting model results.")


class ImageRowsDataset:
    def __init__(self, frame: pd.DataFrame, data_dir: Path, transform):
        from PIL import ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        self.frame = frame.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        from PIL import Image

        row = self.frame.iloc[idx]
        path = self.data_dir / "train" / str(row.filename)
        with Image.open(path) as image:
            image = image.convert("RGB")
            x = self.transform(image)
        return x, int(row.y), int(row.sample_id)


def eval_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )


def train_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )


def command_extract(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50
    from tqdm import tqdm

    layout = Layout(Path(args.task_root))
    layout.ensure_output_dirs()
    if not layout.universe_csv.exists() or not layout.design_json.exists():
        raise FileNotFoundError("Run prepare first")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    out = layout.features_dir / "resnet50_imagenet_v2_448.pt"
    if out.exists() and not args.force:
        existing = torch.load(out, map_location="cpu", weights_only=False)
        if existing.get("design_sha256") != sha256_file(layout.design_json):
            raise RuntimeError(
                "Existing feature file belongs to a different design; "
                "move it aside or rerun extract with --force."
            )
        print(f"Existing matching feature file found at {out}; skipping extraction.")
        return

    universe = pd.read_csv(layout.universe_csv).sort_values("sample_id")
    ds = ImageRowsDataset(universe, layout.data_dir, eval_transform())
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.cuda().eval()

    all_x, all_y, all_ids = [], [], []
    with torch.inference_mode():
        for x, y, sample_id in tqdm(loader, desc="Extracting ResNet-50 features"):
            x = x.cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z = model(x)
            all_x.append(z.cpu().to(torch.float16))
            all_y.append(y.cpu().to(torch.int64))
            all_ids.append(sample_id.cpu().to(torch.int64))

    payload = {
        "features": torch.cat(all_x),
        "labels": torch.cat(all_y),
        "sample_ids": torch.cat(all_ids),
        "backbone": "torchvision-resnet50-IMAGENET1K_V2",
        "image_size": IMAGE_SIZE,
        "design_sha256": sha256_file(layout.design_json),
    }
    torch.save(payload, out)
    print(f"Saved {payload['features'].shape} features to {out}")
    print(f"File SHA-256: {sha256_file(out)}")


def load_design_and_universe(layout: Layout) -> tuple[dict, pd.DataFrame]:
    design = json.loads(layout.design_json.read_text(encoding="utf-8"))
    universe = pd.read_csv(layout.universe_csv)
    return design, universe


def ids_for(
    universe: pd.DataFrame,
    role: str,
    chain: int | None = None,
    position: int | None = None,
) -> list[int]:
    x = universe[universe["role"] == role]
    if chain is not None:
        x = x[x["chain"] == chain]
    if position is not None:
        x = x[x["position"] == position]
    return [int(v) for v in x["sample_id"]]


def recipe_ids(
    universe: pd.DataFrame, design: dict, chain: int, step: int
) -> tuple[list[int], list[int], list[int], list[int]]:
    budget = int(design["budget"])
    corpus = ids_for(universe, "corpus_train")
    baseline = list(corpus)
    for previous_position in range(step):
        baseline.extend(ids_for(universe, "adapt", chain, previous_position))

    removal = sorted(
        corpus,
        key=lambda sid: (
            stable_int("corpus-removal-v1", chain, step, sid),
            sid,
        ),
    )[:budget]
    removal_set = set(removal)
    current_adapt = ids_for(universe, "adapt", chain, step)
    if len(current_adapt) != budget:
        raise RuntimeError(
            f"Chain {chain} step {step}: expected {budget} adaptation images, "
            f"found {len(current_adapt)}"
        )
    swap = [x for x in baseline if x not in removal_set] + current_adapt
    target = ids_for(universe, "evaluation", chain, step + 1)
    if len(baseline) != len(swap):
        raise AssertionError("Baseline and swap sizes differ")
    return baseline, swap, target, removal


def site_record(design: dict, chain: int, position: int) -> dict:
    return design["chains"][chain]["sites"][position]


def metrics_from_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, core_labels: Sequence[int]
) -> dict[str, float]:
    from sklearn.metrics import f1_score

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    core = [int(x) for x in core_labels]
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else float("nan")
    recalls = []
    for label in core:
        mask = y_true == label
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == label)))
    macro_recall = float(np.mean(recalls)) if recalls else float("nan")
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=core, average="macro", zero_division=0)
    )
    return {
        "accuracy": accuracy,
        "target_core_macro_recall": macro_recall,
        "target_core_macro_f1": macro_f1,
    }


def feature_lookup(payload: dict) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    ids = payload["sample_ids"].cpu().numpy().astype(int)
    lookup = {int(sid): i for i, sid in enumerate(ids)}
    x = payload["features"].cpu().numpy()
    y = payload["labels"].cpu().numpy().astype(int)
    return lookup, x, y


def select_feature_rows(
    ids: Sequence[int], lookup: dict[int, int], x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    try:
        rows = np.asarray([lookup[int(sid)] for sid in ids], dtype=int)
    except KeyError as exc:
        raise KeyError(f"Missing sample ID in feature file: {exc}") from exc
    return x[rows], y[rows]


def train_linear_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
):
    import torch

    set_reproducible_seed(seed)
    device = torch.device("cuda")
    tx = torch.from_numpy(train_x).to(device=device, dtype=torch.float32)
    ty = torch.from_numpy(train_y).to(device=device, dtype=torch.long)
    vx = torch.from_numpy(val_x).to(device=device, dtype=torch.float32)
    vy = torch.from_numpy(val_y).to(device=device, dtype=torch.long)

    head = torch.nn.Linear(tx.shape[1], N_CLASSES).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(tx), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(tx[idx])
            loss = criterion(logits, ty[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            total = 0.0
            count = 0
            for start in range(0, len(vx), 4096):
                logits = head(vx[start : start + 4096])
                loss = criterion(logits, vy[start : start + 4096])
                n = len(logits)
                total += float(loss) * n
                count += n
            val_loss = total / max(count, 1)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    return head, best_epoch, best_loss


def predict_linear(head, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    import torch

    device = torch.device("cuda")
    head.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).to(
                device=device, dtype=torch.float32
            )
            outputs.append(head(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs)


def command_linear(args: argparse.Namespace) -> None:
    import torch

    layout = Layout(Path(args.task_root))
    layout.ensure_output_dirs()
    design, universe = load_design_and_universe(layout)
    feature_path = layout.features_dir / "resnet50_imagenet_v2_448.pt"
    payload = torch.load(feature_path, map_location="cpu", weights_only=False)
    if payload.get("design_sha256") != sha256_file(layout.design_json):
        raise RuntimeError("Feature file was produced from a different design")
    lookup, features, labels = feature_lookup(payload)
    val_ids = ids_for(universe, "corpus_val")
    val_x, val_y = select_feature_rows(val_ids, lookup, features, labels)
    metadata_by_id = universe.set_index("sample_id")

    model_cache = {}
    result_rows = []
    prediction_rows = []
    model_dir = layout.models_dir / "linear"
    model_dir.mkdir(parents=True, exist_ok=True)

    for chain in range(len(design["chains"])):
        for step in range(3):
            baseline, swap, target, removal = recipe_ids(universe, design, chain, step)
            target_x, target_y = select_feature_rows(target, lookup, features, labels)
            core_labels = site_record(design, chain, step + 1)["core_labels"]
            for condition, train_ids in (("baseline", baseline), ("swap", swap)):
                recipe_hash = sha256_ids(train_ids)
                for seed in args.seeds:
                    cache_key = (recipe_hash, int(seed))
                    if cache_key not in model_cache:
                        checkpoint = model_dir / f"{recipe_hash}_seed{seed}.pt"
                        if checkpoint.exists():
                            ckpt = torch.load(
                                checkpoint, map_location="cpu", weights_only=False
                            )
                            head = torch.nn.Linear(features.shape[1], N_CLASSES).cuda()
                            head.load_state_dict(ckpt["state_dict"])
                            best_epoch = int(ckpt["best_epoch"])
                            best_loss = float(ckpt["best_val_loss"])
                            print(f"Loading cached {checkpoint}", flush=True)
                        else:
                            train_x, train_y = select_feature_rows(
                                train_ids, lookup, features, labels
                            )
                            print(
                                f"Training linear {condition}: chain={chain} step={step} "
                                f"seed={seed} n={len(train_ids)} recipe={recipe_hash}",
                                flush=True,
                            )
                            head, best_epoch, best_loss = train_linear_head(
                                train_x,
                                train_y,
                                val_x,
                                val_y,
                                int(seed),
                                args.epochs,
                                args.batch_size,
                                args.lr,
                            )
                            state = {
                                k: v.detach().cpu() for k, v in head.state_dict().items()
                            }
                            torch.save(
                                {
                                    "state_dict": state,
                                    "recipe_hash": recipe_hash,
                                    "seed": int(seed),
                                    "best_epoch": int(best_epoch),
                                    "best_val_loss": float(best_loss),
                                    "design_sha256": sha256_file(layout.design_json),
                                },
                                checkpoint,
                            )
                        model_cache[cache_key] = (head, best_epoch, best_loss)
                    head, best_epoch, best_loss = model_cache[cache_key]
                    pred = predict_linear(head, target_x)
                    scores = metrics_from_predictions(target_y, pred, core_labels)
                    target_location = site_record(design, chain, step + 1)["location"]
                    result_rows.append(
                        {
                            "stage": "linear",
                            "chain": chain,
                            "step": step,
                            "source_location": site_record(design, chain, step)[
                                "location"
                            ],
                            "target_location": target_location,
                            "condition": condition,
                            "seed": int(seed),
                            "n_train": len(train_ids),
                            "n_target": len(target),
                            "n_core_labels": len(core_labels),
                            "recipe_hash": recipe_hash,
                            "best_epoch": int(best_epoch),
                            "best_val_loss": float(best_loss),
                            **scores,
                        }
                    )
                    for sid, yt, yp in zip(target, target_y, pred):
                        meta = metadata_by_id.loc[int(sid)]
                        prediction_rows.append(
                            {
                                "stage": "linear",
                                "chain": chain,
                                "step": step,
                                "source_location": site_record(design, chain, step)[
                                    "location"
                                ],
                                "target_location": target_location,
                                "condition": condition,
                                "seed": int(seed),
                                "sample_id": int(sid),
                                "sequence": int(meta.sequence),
                                "y": int(yt),
                                "pred": int(yp),
                            }
                        )

    results = pd.DataFrame(result_rows)
    predictions = pd.DataFrame(prediction_rows)
    results.to_csv(layout.results_dir / "linear_results.csv", index=False)
    predictions.to_csv(layout.results_dir / "linear_predictions.csv", index=False)
    print(results.to_string(index=False))


def make_image_loader(
    frame: pd.DataFrame,
    layout: Layout,
    transform,
    batch_size: int,
    workers: int,
    shuffle: bool,
    seed: int,
):
    import torch
    from torch.utils.data import DataLoader

    ds = ImageRowsDataset(frame, layout.data_dir, transform)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
    )


def train_finetune_model(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    layout: Layout,
    seed: int,
    epochs: int,
    batch_size: int,
    workers: int,
    lr: float,
):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    set_reproducible_seed(seed)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Linear(model.fc.in_features, N_CLASSES)
    model = model.cuda()
    train_loader = make_image_loader(
        train_frame,
        layout,
        train_transform(),
        batch_size,
        workers,
        True,
        seed,
    )
    val_loader = make_image_loader(
        val_frame,
        layout,
        eval_transform(),
        batch_size,
        workers,
        False,
        seed,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")
    best_loss = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        started = time.time()
        for x, y, _ in train_loader:
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss) * len(x)
            seen += len(x)
        scheduler.step()

        model.eval()
        val_total, val_seen = 0.0, 0
        with torch.inference_mode():
            for x, y, _ in val_loader:
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits, y)
                val_total += float(loss) * len(x)
                val_seen += len(x)
        train_loss = running / max(seen, 1)
        val_loss = val_total / max(val_seen, 1)
        elapsed = time.time() - started
        print(
            f"epoch={epoch + 1}/{epochs} train_loss={train_loss:.5f} "
            f"val_loss={val_loss:.5f} seconds={elapsed:.1f}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, best_loss


def predict_images(model, frame, layout, batch_size, workers):
    import torch

    loader = make_image_loader(
        frame,
        layout,
        eval_transform(),
        batch_size,
        workers,
        False,
        0,
    )
    model.eval()
    ids, ys, preds = [], [], []
    with torch.inference_mode():
        for x, y, sample_id in loader:
            x = x.cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                p = model(x).argmax(dim=1).cpu()
            ids.extend(int(v) for v in sample_id)
            ys.extend(int(v) for v in y)
            preds.extend(int(v) for v in p)
    return np.asarray(ids), np.asarray(ys), np.asarray(preds)


def command_finetune(args: argparse.Namespace) -> None:
    import torch
    from torchvision.models import resnet50

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    layout = Layout(Path(args.task_root))
    layout.ensure_output_dirs()
    design, universe = load_design_and_universe(layout)
    by_id = universe.set_index("sample_id", drop=False)
    val_ids = ids_for(universe, "corpus_val")
    val_frame = by_id.loc[val_ids].reset_index(drop=True)
    if args.steps == "first":
        steps = [0]
    elif args.steps == "all":
        steps = [0, 1, 2]
    else:
        steps = [int(x) for x in args.steps.split(",")]
    if any(x not in (0, 1, 2) for x in steps):
        raise ValueError("--steps must be first, all, or a comma list from 0,1,2")

    model_dir = layout.models_dir / "finetune"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_cache = {}
    result_rows = []
    prediction_rows = []

    for chain in range(len(design["chains"])):
        for step in steps:
            baseline, swap, target, _ = recipe_ids(universe, design, chain, step)
            target_frame = by_id.loc[target].reset_index(drop=True)
            core_labels = site_record(design, chain, step + 1)["core_labels"]
            target_location = site_record(design, chain, step + 1)["location"]
            for condition, train_ids in (("baseline", baseline), ("swap", swap)):
                recipe_hash = sha256_ids(train_ids)
                train_frame = by_id.loc[train_ids].reset_index(drop=True)
                for seed in args.seeds:
                    key = (recipe_hash, int(seed))
                    checkpoint = model_dir / f"{recipe_hash}_seed{seed}.pt"
                    if key not in model_cache:
                        if checkpoint.exists():
                            print(f"Loading cached {checkpoint}", flush=True)
                            ckpt = torch.load(
                                checkpoint, map_location="cpu", weights_only=False
                            )
                            model = resnet50(weights=None)
                            model.fc = torch.nn.Linear(model.fc.in_features, N_CLASSES)
                            model.load_state_dict(ckpt["state_dict"])
                            model = model.cuda()
                            best_epoch = int(ckpt["best_epoch"])
                            best_loss = float(ckpt["best_val_loss"])
                        else:
                            print(
                                f"Fine-tuning {condition}: chain={chain} step={step} "
                                f"seed={seed} n={len(train_ids)} recipe={recipe_hash}",
                                flush=True,
                            )
                            model, best_epoch, best_loss = train_finetune_model(
                                train_frame,
                                val_frame,
                                layout,
                                int(seed),
                                args.epochs,
                                args.batch_size,
                                args.workers,
                                args.lr,
                            )
                            torch.save(
                                {
                                    "state_dict": {
                                        k: v.detach().cpu()
                                        for k, v in model.state_dict().items()
                                    },
                                    "recipe_hash": recipe_hash,
                                    "seed": int(seed),
                                    "best_epoch": int(best_epoch),
                                    "best_val_loss": float(best_loss),
                                    "design_sha256": sha256_file(layout.design_json),
                                },
                                checkpoint,
                            )
                        model_cache[key] = (model, best_epoch, best_loss)
                    model, best_epoch, best_loss = model_cache[key]
                    sample_ids, yt, pred = predict_images(
                        model,
                        target_frame,
                        layout,
                        args.batch_size,
                        args.workers,
                    )
                    scores = metrics_from_predictions(yt, pred, core_labels)
                    result_rows.append(
                        {
                            "stage": "finetune",
                            "chain": chain,
                            "step": step,
                            "source_location": site_record(design, chain, step)[
                                "location"
                            ],
                            "target_location": target_location,
                            "condition": condition,
                            "seed": int(seed),
                            "n_train": len(train_ids),
                            "n_target": len(target),
                            "n_core_labels": len(core_labels),
                            "recipe_hash": recipe_hash,
                            "best_epoch": int(best_epoch),
                            "best_val_loss": float(best_loss),
                            **scores,
                        }
                    )
                    for sid, y, p in zip(sample_ids, yt, pred):
                        meta = by_id.loc[int(sid)]
                        prediction_rows.append(
                            {
                                "stage": "finetune",
                                "chain": chain,
                                "step": step,
                                "source_location": site_record(design, chain, step)[
                                    "location"
                                ],
                                "target_location": target_location,
                                "condition": condition,
                                "seed": int(seed),
                                "sample_id": int(sid),
                                "sequence": int(meta.sequence),
                                "y": int(y),
                                "pred": int(p),
                            }
                        )

    results = pd.DataFrame(result_rows)
    predictions = pd.DataFrame(prediction_rows)
    results.to_csv(layout.results_dir / "finetune_results.csv", index=False)
    predictions.to_csv(
        layout.results_dir / "finetune_predictions.csv", index=False
    )
    print(results.to_string(index=False))


def bootstrap_edge(
    edge_predictions: pd.DataFrame,
    core_labels: Sequence[int],
    n_bootstrap: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sequences = np.asarray(sorted(edge_predictions["sequence"].unique()), dtype=int)
    seeds = sorted(int(x) for x in edge_predictions["seed"].unique())
    prepared = {}
    for condition in ("baseline", "swap"):
        for model_seed in seeds:
            x = edge_predictions[
                (edge_predictions["condition"] == condition)
                & (edge_predictions["seed"] == model_seed)
            ]
            prepared[(condition, model_seed)] = {
                int(seq): (
                    g["y"].to_numpy(dtype=int),
                    g["pred"].to_numpy(dtype=int),
                )
                for seq, g in x.groupby("sequence")
            }

    diffs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled = rng.choice(sequences, size=len(sequences), replace=True)
        condition_scores = {}
        for condition in ("baseline", "swap"):
            seed_scores = []
            for model_seed in seeds:
                groups = prepared[(condition, model_seed)]
                y_parts, p_parts = [], []
                for seq in sampled:
                    y, p = groups[int(seq)]
                    y_parts.append(y)
                    p_parts.append(p)
                score = metrics_from_predictions(
                    np.concatenate(y_parts), np.concatenate(p_parts), core_labels
                )["target_core_macro_recall"]
                seed_scores.append(score)
            condition_scores[condition] = float(np.mean(seed_scores))
        diffs[b] = condition_scores["swap"] - condition_scores["baseline"]
    return diffs


def command_summarize(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    layout = Layout(Path(args.task_root))
    design, _ = load_design_and_universe(layout)
    results_path = layout.results_dir / f"{args.stage}_results.csv"
    predictions_path = layout.results_dir / f"{args.stage}_predictions.csv"
    if not results_path.exists() or not predictions_path.exists():
        raise FileNotFoundError(f"Missing {args.stage} results or predictions")
    results = pd.read_csv(results_path)
    predictions = pd.read_csv(predictions_path)

    metric = "target_core_macro_recall"
    rows = []
    all_boot = []
    for (chain, step), edge in results.groupby(["chain", "step"], sort=True):
        pivot = edge.pivot(index="seed", columns="condition", values=metric)
        if not {"baseline", "swap"}.issubset(pivot.columns):
            raise RuntimeError(f"Incomplete edge chain={chain} step={step}")
        seed_diffs = pivot["swap"] - pivot["baseline"]
        edge_pred = predictions[
            (predictions["chain"] == chain) & (predictions["step"] == step)
        ]
        core = site_record(design, int(chain), int(step) + 1)["core_labels"]
        boot = bootstrap_edge(
            edge_pred,
            core,
            args.bootstrap,
            stable_int("bootstrap-v1", args.stage, int(chain), int(step), modulo=2**32),
        )
        all_boot.append(boot)
        first = edge.iloc[0]
        rows.append(
            {
                "stage": args.stage,
                "chain": int(chain),
                "step": int(step),
                "source_location": int(first.source_location),
                "target_location": int(first.target_location),
                "baseline_mean": float(pivot["baseline"].mean()),
                "swap_mean": float(pivot["swap"].mean()),
                "mean_difference": float(seed_diffs.mean()),
                "min_seed_difference": float(seed_diffs.min()),
                "max_seed_difference": float(seed_diffs.max()),
                "bootstrap_ci_low": float(np.quantile(boot, 0.025)),
                "bootstrap_ci_high": float(np.quantile(boot, 0.975)),
                "swap_wins": bool(seed_diffs.mean() > 0),
            }
        )

    summary = pd.DataFrame(rows).sort_values(["chain", "step"])
    summary_path = layout.results_dir / f"{args.stage}_edge_summary.csv"
    summary.to_csv(summary_path, index=False)
    boot_matrix = np.stack(all_boot)
    pooled_boot = boot_matrix.mean(axis=0)
    pooled_mean = float(summary["mean_difference"].mean())
    pooled_low, pooled_high = np.quantile(pooled_boot, [0.025, 0.975])
    wins = int(summary["swap_wins"].sum())

    labels = [
        f"C{int(r.chain) + 1}.{int(r.step) + 1}: {int(r.source_location)}→{int(r.target_location)}"
        for r in summary.itertuples()
    ]
    y = np.arange(len(summary))
    values = summary["mean_difference"].to_numpy()
    low = summary["bootstrap_ci_low"].to_numpy()
    high = summary["bootstrap_ci_high"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.2, max(3.2, 0.55 * len(summary) + 1.4)))
    colors = np.where(values > 0, "#d97706", "#2563eb")
    ax.barh(y, values, color=colors, alpha=0.9)
    ax.errorbar(
        values,
        y,
        xerr=np.vstack(
            [np.maximum(0.0, values - low), np.maximum(0.0, high - values)]
        ),
        fmt="none",
        ecolor="#111827",
        capsize=3,
        linewidth=1.2,
    )
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Swap − baseline target-core macro recall")
    ax.set_title(f"iWildCam sequential location replication — {args.stage}")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig_path = layout.results_dir / f"{args.stage}_differences.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    report = f"""# iWildCam sequential replication — {args.stage}

- Primary metric: target-core macro recall.
- Edges with positive three-seed mean: **{wins}/{len(summary)}**.
- Mean effect across edges: **{pooled_mean:+.4f}**.
- Sequence-bootstrap 95% interval for the mean edge effect: **[{pooled_low:+.4f}, {pooled_high:+.4f}]**.
- Design SHA-256: `{sha256_file(layout.design_json)}`.

The interval resamples camera sequences within each target location and preserves paired baseline/swap predictions. It is descriptive for this locked set of locations; it is not a population-randomized estimate over all possible camera sites.
"""
    report_path = layout.results_dir / f"{args.stage}_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))
    print(report)
    print(f"Saved {summary_path}, {fig_path}, and {report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--task-root", default="/root/autodl-tmp/iwildcam_replication"
    )

    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--corpus-size", type=int, default=12000)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--min-corpus-per-core", type=int, default=50)
    p.add_argument("--max-candidates", type=int, default=24)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_prepare)

    p = sub.add_parser("extract", parents=[common])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=command_extract)

    p = sub.add_parser("linear", parents=[common])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.set_defaults(func=command_linear)

    p = sub.add_parser("finetune", parents=[common])
    p.add_argument("--steps", default="first")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.set_defaults(func=command_finetune)

    p = sub.add_parser("summarize", parents=[common])
    p.add_argument("--stage", choices=["linear", "finetune"], required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.set_defaults(func=command_summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

